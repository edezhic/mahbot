//! Carrying one command-line operation out in the running product: the instance side of the command
//! line. The endpoint hands over a [`CallRequest`] and gets back a [`CallReply`]. The operation
//! runs on the very tool an agent's assistant calls, in the owner's own workspace and with the
//! owner's own toolset, so the frontend has no rules of its own to keep in step with the product's.
//! Two commands are served apart: `read`'s answer is a folder, not a conversation
//! ([`crate::tools::read_files::write_for_command_line`]), and `ask` is one model request with no
//! tool behind it ([`crate::ask`]) — both run before the toolset is consulted.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Instant;

use futures_util::FutureExt as _;
use tracing::Instrument as _;

use crate::db::ipc::{CallReply, CallRequest};
use crate::tools::ToolAnswer;
use crate::tools::custom::AccountTools;

/// Carry one command-line operation out in the running product. An operation is a side effect that
/// may route into the message pipeline, so it is never served before the instance has finished
/// starting ([`crate::cli::mark_ready`]) and never on a socket another user could reach (the
/// endpoint's rule). The endpoint also holds the registry guard that keeps a graceful drain from
/// ending while this is in flight, across the writing of the answer too — see [`hold_flight`].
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

    // `ask` is not a tool: the command line is its only way in, so it is served on its own branch
    // before the toolset is consulted. The front end sends the protocol value this build added for
    // it, so an older product refuses the frame as an unknown store before reaching here.
    if call.tool == crate::ask::OPERATION {
        return execute_ask(&call).await;
    }

    // Only a tool a frontend publishes is served by name: the owner's whole toolset must not be
    // reachable through the channel, or a same-user socket would drive a surface neither reviewable
    // nor tied to the command line.
    if !crate::cli::fronts_tool(&call.tool) {
        return unknown_tool_refusal(&call);
    }

    // The `read` family runs the product's own READER on the tool an agent calls, but delivers its
    // answer to a folder rather than into a conversation: the whole text, and every picture the
    // requested range yields. The frontend resolves the destination before it sends anything.
    if call.tool == "read" {
        return execute_read(&call).await;
    }

    // The owner's workspace and the admin Assistant's own toolset: the command line exposes exactly
    // what the owner's own tools hold.
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    let tools = crate::Role::Assistant.tools(
        &ws,
        &AccountTools::admin(),
        Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
    );
    let Some(tool) = crate::tools::find_tool(&tools, &call.tool) else {
        // Unreachable while the registry test holds — but a refusal, never a panic, if the two
        // drift.
        return unknown_tool_refusal(&call);
    };
    let tool_name = tool.name();

    // Everything the tool's task-locals need is read SYNCHRONOUSLY, before the await — the
    // task-local contract: a read inside the awaited tool would see nothing. The command acts as
    // the machine's owner and sets no agent id (there is no agent session behind it). The channel
    // IS set to the command line's own, which attributes the operation to the shell rather than a
    // dashboard the owner typed into. The MARKER is what makes the call recognisable as the command
    // line's — the flag tool code reads to behave as the shell caller's — while the channel is set
    // for provenance and cannot stand in for it.
    let user_name = crate::users::ADMIN_USER_NAME.to_string();
    let channel = crate::cli::CHANNEL.to_string();
    let tracking = Some(crate::agent::registry::AgentTracking {
        role: "cli".to_string(),
        ticket: String::new(),
    });
    // The caller's id the tools attribute their own records to; a command line is one caller.
    let agent_id = Some("cli".to_string());

    let args = call.args.clone();
    let started = Instant::now();
    // The destination a command line chose for the files this call produces, as the producing tools
    // read it through [`crate::agent::tool_output_dir`]. Read here because nothing in the tools'
    // arguments carries it: a tool argument would be model input, while this is the caller's own
    // operand.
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

    // A call that carries a credential is recorded as the tool allows it, never as it was made.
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

/// Serve `ask`: one model request from the command line, on the worker model slot. No `tool_calls`
/// row is written — `ask` is not a tool, and its accounting is the `llm_requests` row the call
/// records.
async fn execute_ask(call: &CallRequest) -> CallReply {
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    match carry_out(&ws, crate::ask::run(&ws, &call.args)).await {
        Ok(crate::ask::Answer::Done(text)) => CallReply::done(text),
        Ok(crate::ask::Answer::Cut(text)) => CallReply::partial(text),
        Ok(crate::ask::Answer::Refused(text)) => CallReply::refused(text),
        Ok(crate::ask::Answer::Failed(reason)) | Err(reason) => CallReply::failed(reason),
    }
}

/// Serve the `read` family: the same reading the read tool does, with the caller's destination and
/// the files it wrote as the answer.
async fn execute_read(call: &CallRequest) -> CallReply {
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    // The frontend resolves the destination before it sends anything, so a call without one is
    // malformed, not retryable: there is nowhere to write.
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
        // No tool stands behind this delivery, so nothing can carry a credential in its arguments.
        None,
        crate::util::millis_i64(started.elapsed()),
        &outcome,
        &ws.path,
    );
    reply(outcome)
}

/// Run one command-line operation the way the instance carries every one out: under the span the
/// agent loop opens (so the logs bridge attributes its rows to `cli` as it does an agent's), with a
/// panic turned into its own message rather than a severed exchange (the crate builds with `panic =
/// "unwind"` on purpose), and an error returned as the product's own wording — unwrapped, because
/// the caller reads it as the answer and the `Error executing <tool>: …` envelope is worded for a
/// model, with any context chain kept since `Display` alone would hide the cause.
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
/// one command-line operation is in flight. Taken BEFORE the operation is served and held until the
/// answer is written, so an accepted operation is always finished and always reported. The
/// drain-watch fires the shutdown token only when `AGENT_REGISTRY` and `NON_AGENT_CALLS` are BOTH
/// empty.
pub(crate) fn hold_flight() -> crate::agent::registry::NonAgentCallGuard {
    let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
    crate::agent::registry::NON_AGENT_CALLS.register("cli_command", &ws.name, None, false, None)
}

/// The answer for a tool this command line does not serve — a name no family
/// publishes, or one the owner's toolset does not hold. The running product
/// cannot take this operation on (one shared command-line contract: see
/// [`crate::cli::FAMILIES`]), so it is [`Unavailable`](CallReply::unavailable),
/// NOT `Refused`.
///
/// The two callers are not the same kind of thing. A name no family fronts
/// ([`crate::cli::fronts_tool`]) is the safety net for a frontend whose family
/// this build does not know while the value it sends is one this build serves —
/// a build that added a family without bumping that value; the reading side
/// treats this class as the environment's, so the sentence carries the restart
/// advice. A tool a family DOES front that the owner's toolset does not hold is a
/// product-side inconsistency ([`crate::Role::Assistant`]'s own toolset is the
/// command line's whole tool surface), where nothing is implied about the build
/// and a restart is the wrong advice.
fn unknown_tool_refusal(call: &CallRequest) -> CallReply {
    let wording = if crate::cli::fronts_tool(&call.tool) {
        format!(
            "the running product's command line holds no tool named '{}' — nothing ran",
            call.tool
        )
    } else {
        format!(
            "the running product does not serve '{}' on its command line — it was built before \
             that command existed, so restart it from this build and try again; nothing ran",
            call.tool
        )
    };
    CallReply::unavailable(wording)
}

/// What a partly carried-out operation's row says: the tool's own text names the
/// part that did not happen, and this is the reason a reader sees beside the
/// unset `success`.
const PARTIAL_RECORD_REASON: &str = "the operation reported that part of it was not done";

/// Record the operation exactly as the agent path records a call, with
/// [`CallSource::CommandLine`](crate::stats::CallSource::CommandLine).
///
/// `agent_id`/`role`/`source` are what make a change a script made
/// distinguishable from one the assistant made — the row is otherwise the same
/// shape, in the same table, attributed to the owner's workspace path.
fn record_operation(
    call: &CallRequest,
    tool_name: &str,
    recorded: Option<&serde_json::Value>,
    duration_ms: i64,
    outcome: &Result<ToolAnswer, String>,
    workspace_path: &str,
) {
    let record = operation_record(call, tool_name, recorded, duration_ms, outcome);
    // The row goes on the telemetry queue like the agent path's: the operation's own answer is what
    // the caller is owed.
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

/// The row a finished operation becomes. The reason is recorded with the same
/// `Error executing <tool>: …` wrap the agent path uses, even though the caller
/// was answered with the tool's own words: the record is read as a tool failure,
/// not a human's answer. A partly carried-out operation is recorded as
/// [`PARTIAL_RECORD_REASON`] with `success` unset, so the caller's failed answer
/// and the row agree.
fn operation_record(
    call: &CallRequest,
    tool_name: &str,
    recorded: Option<&serde_json::Value>,
    duration_ms: i64,
    outcome: &Result<ToolAnswer, String>,
) -> crate::ToolCallRecord {
    crate::ToolCallRecord {
        tool_name: tool_name.to_string(),
        // The DESTINATION is deliberately not among the arguments: it is this command line's own
        // operand rather than an argument the tool was handed, and the answer already names every
        // produced file by absolute path. What a credential-bearing call may be recorded with is
        // the tool's own answer, passed in.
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

/// The reply one finished execution becomes. The product's answer is neither shortened nor
/// rewritten, and a partly carried-out operation is marked as such rather than dressed up.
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

    /// The recorded row says what the caller saw: a whole operation is a success with nothing to
    /// report, a partly carried-out one a failure naming the shortfall, and a refusal keeps the
    /// tool's own reason.
    #[test]
    fn a_recorded_row_reports_a_partial_answer_as_a_failure() {
        let call = |args: serde_json::Value| CallRequest {
            tool: "document".to_string(),
            args,
            output_dir: None,
        };

        let done = operation_record(
            &call(serde_json::json!({})),
            "document",
            None,
            5,
            &Ok(ToolAnswer::done("a document was produced")),
        );
        assert!(done.success);
        assert_eq!(done.error_message, None);

        let partial = operation_record(
            &call(serde_json::json!({})),
            "document",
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
            "document",
            None,
            5,
            &Err("nothing named missing.docx".to_string()),
        );
        assert!(!refused.success);
        assert_eq!(
            refused.error_message.as_deref(),
            Some("Error executing document: nothing named missing.docx")
        );
    }

    /// The `read` family, end to end through the instance: the product's own reader runs on the
    /// tool an agent calls, and what it delivers lands in a folder of its own under the
    /// destination the caller chose.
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
}
