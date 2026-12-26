//! Carrying one command-line operation out in the running product: the endpoint hands over a
//! [`CallRequest`] and gets back a [`CallReply`], run on the very tool an agent's assistant calls,
//! in the owner's own workspace and toolset. `read` (a folder, not a conversation), `ask` (one
//! model request, no tool behind it) and `chat` (the user's chat log, state and sending) are served
//! before the toolset is consulted.

use std::fmt::Write as _;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Instant;

use futures_util::FutureExt as _;
use tracing::Instrument as _;

use crate::db::ipc::{CallReply, CallRequest};
use crate::tools::ToolAnswer;
use crate::tools::custom::AccountTools;

/// Carry one command-line operation out in the running product. It may route into the message
/// pipeline, so it is never served before the instance has finished starting and never on a socket
/// another user could reach. The endpoint holds the registry guard that keeps a graceful drain from
/// ending while this is in flight — see [`hold_flight`].
pub(crate) async fn execute(call: CallRequest) -> CallReply {
    match crate::cli::wait_for_service().await {
        crate::cli::ServiceGate::Ready => {}
        crate::cli::ServiceGate::Unavailable => {
            return CallReply::unavailable(
                "the instance did not finish starting up, so it cannot serve command-line \
                 operations",
            );
        }
        crate::cli::ServiceGate::StillStarting => {
            return CallReply::unavailable(
                "the instance has not finished starting up, so it cannot serve command-line \
                 operations yet — nothing ran; try again once it is up",
            );
        }
        crate::cli::ServiceGate::NotAccepted => {
            return CallReply::not_accepted(
                "the instance is shutting down, so it did not take the operation on — nothing \
                 ran; try again once it is up",
            );
        }
    }

    // `ask` is not a tool: the command line is its only way in, so it is served before the toolset.
    if call.tool == crate::ask::OPERATION {
        return execute_ask(&call).await;
    }

    // `chat` is not a tool either: the command line is its only way in.
    if call.tool == "chat" {
        return execute_chat(&call).await;
    }

    // Only a tool a frontend publishes is served by name: the owner's whole toolset must not be
    // reachable.
    if !crate::cli::fronts_tool(&call.tool) {
        return unknown_tool_refusal(&call);
    }

    // The `read` family delivers into a folder rather than a conversation; the frontend resolves
    // the destination.
    if call.tool == "read" {
        return execute_read(&call).await;
    }

    // The owner's workspace and the admin Assistant's toolset.
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    let tools = crate::Role::Assistant.tools(
        &ws,
        &AccountTools::admin(),
        Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
    );
    let Some(tool) = crate::tools::find_tool(&tools, &call.tool) else {
        // Unreachable while the registry test holds — a refusal, never a panic.
        return unknown_tool_refusal(&call);
    };
    let tool_name = tool.name();

    // The task-locals are read SYNCHRONOUSLY, before the await: a read inside the awaited tool
    // would see nothing. The MARKER is what makes the call recognisable as the command line's.
    let user_name = crate::users::ADMIN_USER_NAME.to_string();
    let channel = crate::cli::channel_for_tool(&call.tool).to_string();
    let tracking = Some(crate::agent::registry::AgentTracking {
        role: "cli".to_string(),
        ticket: String::new(),
    });
    let agent_id = Some("cli".to_string());

    let args = call.args.clone();
    let started = Instant::now();
    // The destination the call's files go to, read through [`crate::agent::tool_output_dir`].
    let output_dir = call.output_dir.as_deref().map(std::path::PathBuf::from);
    let outcome = carry_out(&ws, async {
        crate::agent::CURRENT_TOOL_COMMAND_LINE
            .scope(true, async {
                crate::agent::CURRENT_TOOL_USER_NAME
                    .scope(user_name, async {
                        crate::agent::CURRENT_TOOL_CHANNEL
                            .scope(channel, async {
                                crate::agent::CURRENT_TOOL_AGENT_TRACKING
                                    .scope(tracking, async {
                                        crate::agent::CURRENT_TOOL_AGENT_ID
                                            .scope(agent_id, async {
                                                crate::agent::CURRENT_TOOL_OUTPUT_DIR
                                                    .scope(
                                                        output_dir,
                                                        tool.execute_answer(&ws, args),
                                                    )
                                                    .await
                                            })
                                            .await
                                    })
                                    .await
                            })
                            .await
                    })
                    .await
            })
            .await
    })
    .await;
    let duration_ms = crate::util::millis_i64(started.elapsed());

    // A credential-bearing call is recorded as the tool allows it.
    let recorded = tool.recorded_arguments(&call.args);
    record_operation(
        &call,
        tool_name,
        recorded.as_ref(),
        duration_ms,
        &outcome,
        &ws.path,
    );

    reply(outcome)
}

/// Serve `ask`: one model conversation on the worker slot, accounted in `llm_requests`, not
/// `tool_calls`.
async fn execute_ask(call: &CallRequest) -> CallReply {
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    match carry_out(&ws, crate::ask::run(&ws, &call.args)).await {
        Ok(crate::ask::Answer::Done(text)) => CallReply::done(text),
        Ok(crate::ask::Answer::Cut(text)) => CallReply::partial(text),
        Ok(crate::ask::Answer::Refused(text)) => CallReply::refused(text),
        Ok(crate::ask::Answer::Failed(reason)) | Err(reason) => CallReply::failed(reason),
    }
}

/// Serve `chat`: the user's visible log, its state, and sending as/to the user.
async fn execute_chat(call: &CallRequest) -> CallReply {
    match run_chat_call(&call.args).await {
        Ok(answer) => CallReply::done(answer),
        Err(e) => CallReply::refused(format!("{e:#}")),
    }
}

#[derive(serde::Deserialize)]
struct ChatCall {
    action: String,
    user: String,
    #[serde(default)]
    limit: Option<i64>,
    #[serde(default)]
    before: Option<i64>,
    #[serde(default)]
    after: Option<i64>,
    #[serde(default)]
    thread: Option<i64>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    reply_to: Option<i64>,
    #[serde(default)]
    idempotency_key: Option<String>,
}

async fn run_chat_call(args: &serde_json::Value) -> anyhow::Result<String> {
    let call: ChatCall = serde_json::from_value(args.clone())
        .map_err(|e| anyhow::anyhow!("the chat arguments could not be read: {e}"))?;
    let action = call.action.as_str();
    match action {
        "history" => {
            let messages = crate::chat::history(&crate::chat::HistoryQuery {
                user: call.user,
                limit: call.limit,
                before: call.before,
                after: call.after,
                thread: call.thread,
            })
            .await?;
            Ok(format_history(&messages))
        }
        "state" => {
            let state = crate::chat::state(&call.user).await?;
            Ok(format_state(&state))
        }
        "send_as" | "send_to" => {
            let text = call
                .text
                .ok_or_else(|| anyhow::anyhow!("the send carries no text"))?;
            let send = crate::chat::SendArgs {
                user: call.user,
                text,
                reply_to: call.reply_to,
                idempotency_key: call.idempotency_key,
            };
            let outcome = if action == "send_as" {
                crate::chat::send_as(&send).await?
            } else {
                crate::chat::send_to(&send).await?
            };
            Ok(match outcome {
                crate::chat::SendOutcome::Accepted { row_id } => {
                    format!("Sent — message id {row_id}.")
                }
                crate::chat::SendOutcome::Duplicate { row_id } => {
                    format!("Already accepted — message id {row_id}.")
                }
            })
        }
        other => anyhow::bail!("unknown chat action '{other}'"),
    }
}

fn format_history(messages: &[crate::chat::ChatMessage]) -> String {
    if messages.is_empty() {
        return "No messages.".to_string();
    }
    messages
        .iter()
        .map(|message| {
            let mut header = format!(
                "#{} {} {} channel={}",
                message.id, message.direction, message.created_at, message.channel
            );
            if message.direction == crate::chat::DIRECTION_USER {
                let _ = write!(header, " status={}", message.status);
            }
            if let Some(finished) = &message.finished_at {
                let _ = write!(header, " finished={finished}");
            }
            if let Some(reply_to) = message.reply_to {
                let _ = write!(header, " reply-to={reply_to}");
            }
            let _ = write!(header, " thread={}", message.thread);
            format!("{header}\n{}", crate::chat::human_text(&message.display))
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn format_state(state: &crate::chat::ChatState) -> String {
    let conversation = state.conversation.as_deref().unwrap_or("no chat yet");
    let turn = if state.turn_running {
        "running"
    } else {
        "idle"
    };
    let active_rows = if state.active_rows.is_empty() {
        "0".to_string()
    } else {
        let rows = state
            .active_rows
            .iter()
            .map(|row| format!("#{}:{}", row.id, row.status.as_str()))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{} ({rows})", state.active_rows.len())
    };
    let live_agents = if state.live { conversation } else { "none" };
    let last_activity = state.activity_at.as_deref().unwrap_or("none");
    format!(
        "chat: {}\nconversation: {conversation}\nturn: {turn}\nactive rows: {active_rows}\n\
         live agents: {live_agents}\nlast activity: {last_activity}\nmessages: {}\ntokens: {}\n\
         context block: {}",
        state.user, state.message_count, state.token_length, state.context_block_len
    )
}

/// Serve the `read` family: the read tool's reading, with the files it wrote as the answer.
async fn execute_read(call: &CallRequest) -> CallReply {
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    // The frontend resolves the destination first, so a call without one is malformed.
    let Some(destination) = call.output_dir.as_deref() else {
        return CallReply::refused(
            "the read family was sent with no destination directory, so nothing ran",
        );
    };
    let started = Instant::now();
    let outcome = carry_out(
        &ws,
        crate::tools::read_files::write_for_command_line(
            &ws,
            &call.args,
            std::path::Path::new(destination),
        ),
    )
    .await;
    record_operation(
        call,
        "read",
        // No tool stands behind this delivery, so no argument can carry a credential.
        None,
        crate::util::millis_i64(started.elapsed()),
        &outcome,
        &ws.path,
    );
    reply(outcome)
}

/// Run one operation as the instance always does: under the agent loop's span (so the logs bridge
/// attributes its rows to `cli`), a panic turned into its own message (the crate builds
/// `panic = "unwind"` on purpose), an error as the product's own wording with its context chain
/// kept.
async fn carry_out<T>(
    ws: &crate::Workspace,
    operation: impl std::future::Future<Output = anyhow::Result<T>>,
) -> Result<T, String> {
    let span = tracing::info_span!(
        "agent",
        agent_id = %"cli",
        role = %"cli",
        workspace = %ws.name
    );
    match AssertUnwindSafe(operation)
        .catch_unwind()
        .instrument(span)
        .await
    {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(e)) => Err(format!("{e:#}")),
        Err(payload) => Err(crate::util::panic_message(&*payload)),
    }
}

/// Hold the registry guard that keeps a graceful drain (or an update hand-off) from ending while
/// one operation is in flight, until its answer is written.
pub(crate) fn hold_flight() -> crate::agent::registry::NonAgentCallGuard {
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    crate::agent::registry::NON_AGENT_CALLS.register(
        crate::agent::registry::COMMAND_LINE_CALL,
        &ws.name,
        None,
        false,
    )
}

/// The answer for a tool this command line does not serve: [`Unavailable`](CallReply::unavailable),
/// NOT `Refused` — nothing ran.
fn unknown_tool_refusal(call: &CallRequest) -> CallReply {
    CallReply::unavailable(format!(
        "the running product's command line holds no tool named '{}' — nothing ran",
        call.tool
    ))
}

/// What a partly carried-out operation's row says, beside the unset `success`.
const PARTIAL_RECORD_REASON: &str = "the operation reported that part of it was not done";

/// Record the operation as the agent path records a call, with
/// [`CallSource::CommandLine`](crate::stats::CallSource::CommandLine). The `cli` agent id and role
/// are what tell a script's change from the assistant's; the row is otherwise the same shape, in
/// the same table.
fn record_operation(
    call: &CallRequest,
    tool_name: &str,
    recorded: Option<&serde_json::Value>,
    duration_ms: i64,
    outcome: &Result<ToolAnswer, String>,
    workspace_path: &str,
) {
    let record = operation_record(call, tool_name, recorded, duration_ms, outcome);
    // The row goes on the telemetry queue like the agent path's.
    crate::telemetry::enqueue(crate::telemetry::TelemetryRecord::ToolCalls(
        crate::telemetry::ToolCallBatch {
            source: crate::stats::CallSource::CommandLine,
            agent_id: "cli".to_string(),
            role: "cli".to_string(),
            workspace: workspace_path.to_string(),
            recorded_at: crate::db::now(),
            records: vec![record],
        },
    ));
}

/// The row a finished operation becomes: the reason keeps the agent path's `Error executing <tool>:
/// …` wrap, and a partial one is [`PARTIAL_RECORD_REASON`] with `success` unset.
fn operation_record(
    call: &CallRequest,
    tool_name: &str,
    recorded: Option<&serde_json::Value>,
    duration_ms: i64,
    outcome: &Result<ToolAnswer, String>,
) -> crate::ToolCallRecord {
    crate::ToolCallRecord {
        tool_name: tool_name.to_string(),
        // The DESTINATION is deliberately not among the arguments: it is this command line's
        // operand, and the answer names every produced file by absolute path.
        arguments: crate::stats::recorded_arguments(recorded.unwrap_or(&call.args)),
        duration_ms,
        success: matches!(outcome, Ok(answer) if !answer.partial),
        error_message: match outcome {
            Ok(answer) if answer.partial => Some(PARTIAL_RECORD_REASON.to_string()),
            Ok(_) => None,
            Err(reason) => {
                let reason = crate::tools::tool_failure_reason(tool_name, reason);
                (!reason.is_empty()).then_some(reason)
            }
        },
    }
}

/// The reply a finished execution becomes: the answer verbatim, a partial one marked as such.
fn reply(outcome: Result<ToolAnswer, String>) -> CallReply {
    match outcome {
        Ok(answer) => {
            let text = answer.text;
            if answer.partial {
                CallReply::partial(text)
            } else {
                CallReply::done(text)
            }
        }
        Err(reason) => CallReply::refused(reason),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::ipc::CallOutcome;

    /// The row says what the caller saw: a whole operation a success, a partial one a failure
    /// naming the shortfall, a refusal the tool's own reason.
    #[test]
    fn a_recorded_row_reports_a_partial_answer_as_a_failure() {
        let call = |args: serde_json::Value| CallRequest {
            tool: "edit".to_string(),
            args,
            output_dir: None,
        };

        let done = operation_record(
            &call(serde_json::json!({})),
            "edit",
            None,
            5,
            &Ok(ToolAnswer::done("a document was produced")),
        );
        assert!(done.success);
        assert_eq!(done.error_message, None);

        let partial = operation_record(
            &call(serde_json::json!({})),
            "edit",
            None,
            5,
            &Ok(ToolAnswer::partial("produced, but a placeholder stayed")),
        );
        assert!(!partial.success);
        assert_eq!(
            partial.error_message.as_deref(),
            Some(PARTIAL_RECORD_REASON)
        );

        let refused = operation_record(
            &call(serde_json::json!({ "path": "missing.docx" })),
            "edit",
            None,
            5,
            &Err("nothing named missing.docx".to_string()),
        );
        assert!(!refused.success);
        assert_eq!(
            refused.error_message.as_deref(),
            Some("Error executing edit: nothing named missing.docx")
        );
    }

    /// The `read` family end to end: the product's own reader runs and delivers into a folder under
    /// the destination.
    #[tokio::test]
    async fn execute_reads_a_file_into_a_folder_under_the_destination_the_caller_chose() {
        crate::util::test::init_test_stores().await;
        crate::cli::mark_ready();

        let destination = crate::util::test::test_root().join("cli-read-destination");
        let _ = tokio::fs::remove_dir_all(&destination).await;
        tokio::fs::create_dir_all(&destination)
            .await
            .expect("a destination of the caller's own");
        let source = destination.join("notes.txt");
        tokio::fs::write(&source, "first line\nsecond line\n")
            .await
            .expect("a file at hand");

        let reply = execute(CallRequest {
            tool: "read".to_string(),
            args: serde_json::json!({ "path": source.to_string_lossy() }),
            output_dir: Some(destination.to_string_lossy().into_owned()),
        })
        .await;
        assert_eq!(reply.outcome, CallOutcome::Done, "answer: {}", reply.answer);

        let file = reply
            .answer
            .split(crate::tools::document::FILE_MARKER)
            .nth(1)
            .and_then(|rest| rest.split(']').next())
            .map_or_else(
                || panic!("the reading names its file: {}", reply.answer),
                std::path::PathBuf::from,
            );
        let folder = file.parent().expect("the file is in a folder");
        assert!(
            folder.parent() == Some(destination.as_path()),
            "the reading lands in a folder of its own under the destination: {}",
            file.display()
        );
        let text = tokio::fs::read_to_string(&file)
            .await
            .expect("the reading's text");
        assert!(
            text.contains("first line") && text.contains("second line"),
            "the file's own text is written as the text: {text}"
        );
    }

    /// `--page` draws a document's page into the destination, the way the tool answers one.
    #[tokio::test]
    #[expect(clippy::case_sensitive_file_extension_comparisons)]
    async fn execute_draws_a_page_of_a_document_into_the_destination() {
        crate::util::test::init_test_stores().await;
        crate::cli::mark_ready();

        let destination = crate::util::test::test_root().join("cli-read-page");
        let _ = tokio::fs::remove_dir_all(&destination).await;
        tokio::fs::create_dir_all(&destination)
            .await
            .expect("a destination of the caller's own");
        let ws = crate::workspace::test_ws(&destination);
        crate::Tool::execute(
            &crate::tools::edit::EditTool::confined(),
            &ws,
            serde_json::json!({
                "action": "create",
                "path": "out/page.docx",
                "content": [{"type": "paragraph", "text": "DRAWN PAGE"}],
            }),
        )
        .await
        .expect("a document to draw a page of");

        let reply = execute(CallRequest {
            tool: "read".to_string(),
            args: serde_json::json!({
                "path": destination.join("out/page.docx").to_string_lossy(),
                "page": 1,
            }),
            output_dir: Some(destination.to_string_lossy().into_owned()),
        })
        .await;
        assert_eq!(reply.outcome, CallOutcome::Done, "answer: {}", reply.answer);
        assert!(
            reply.answer.contains("wrote 1 picture"),
            "the drawn page is a picture in the folder: {}",
            reply.answer
        );

        // A format converts the drawn page into the destination: the scratch PNG it was drawn as
        // must not be left beside the delivered JPEG.
        let reply = execute(CallRequest {
            tool: "read".to_string(),
            args: serde_json::json!({
                "path": destination.join("out/page.docx").to_string_lossy(),
                "page": 1,
                "format": "jpeg",
            }),
            output_dir: Some(destination.to_string_lossy().into_owned()),
        })
        .await;
        assert_eq!(reply.outcome, CallOutcome::Done, "answer: {}", reply.answer);
        let delivered = reply
            .answer
            .split("[FILE:")
            .filter_map(|rest| rest.split(']').next())
            .find(|path| path.ends_with(".jpg"))
            .expect("the delivered JPEG is named");
        let folder = std::path::Path::new(delivered)
            .parent()
            .expect("the picture has a folder");
        let names: Vec<String> = std::fs::read_dir(folder)
            .expect("the reading folder")
            .map(|entry| {
                entry
                    .expect("a directory entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert!(
            !names.iter().any(|name| name.ends_with(".png")),
            "the scratch PNG is not left beside the delivered picture: {names:?}"
        );
        assert!(
            names.iter().any(|name| name.ends_with(".jpg")),
            "the converted picture is delivered: {names:?}"
        );
    }
}
