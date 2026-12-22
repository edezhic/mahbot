//! `mahbot ask`: one conversation, one answer, from the command line.
//!
//! The caller supplies the turns — a role and either literal text or a file the product's reader
//! reads, sent in the order given — and the answer comes back: no session, no agent, no tool, no
//! transcript, just one call through the retry ladder ([`crate::retry::agent_chat`]) on the worker
//! model slot, with the shared bounded continuation when a reply carries only reasoning. An
//! optional schema turns the answer into JSON by the separate extraction call a handover makes
//! ([`crate::extract`]), and a failed extraction is a failure here rather than a forward of the
//! prose. This is the INSTANCE side for the `ask` front end ([`crate::cli::run_ask`]): not a tool,
//! so the command line is the only way in.

use serde_json::Value;

use crate::channels::{MediaMarkerKind, has_media_marker};
use crate::tools::read_files;
use crate::{ChatMessage, ChatRole, Role, Workspace};

/// The operation name the front end addresses and the instance serves by name; every row the
/// command's calls record carries it as its purpose. It is not a tool: [`crate::cli::instance`]
/// serves it on its own branch, before the toolset is consulted.
pub(crate) const OPERATION: &str = "ask";

/// The roles a turn may carry; `tool` is a message role but never a turn's.
pub(crate) const TURN_ROLES: &[(&str, ChatRole)] = &[
    ("system", ChatRole::System),
    ("user", ChatRole::User),
    ("assistant", ChatRole::Assistant),
];

/// The turns in order, and an optional schema the answer is extracted into.
#[derive(serde::Deserialize, serde::Serialize)]
pub(crate) struct AskArgs {
    pub(crate) turns: Vec<AskTurn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) extract: Option<String>,
}

/// A role, and exactly one of its literal text and the file it names.
#[derive(serde::Deserialize, serde::Serialize)]
pub(crate) struct AskTurn {
    pub(crate) role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) file: Option<String>,
}

/// The product's own picture limit, here a REFUSAL: silently dropping a picture the caller named is
/// the one thing this command must not do.
const MAX_PICTURES: usize = crate::session::SUMMARIZATION_IMAGE_COUNT;

pub(crate) enum Answer {
    /// The model's answer, or the document it was extracted into.
    Done(String),
    /// The model stopped at its output limit: the text is printed and the cut reported beside it.
    Cut(String),
    /// The product's own `usage:` refusal of the schema.
    Refused(String),
    /// The reason nothing could be answered: the diagnostic stream, nothing on the answer stream.
    Failed(String),
}

enum Body {
    Text(String),
    File(String),
}

struct Turn {
    role: ChatRole,
    body: Body,
}

/// The role a turn names, or `None` for one this command does not take.
pub(crate) fn turn_role(name: &str) -> Option<ChatRole> {
    TURN_ROLES
        .iter()
        .find(|(spelling, _)| *spelling == name)
        .map(|(_, role)| *role)
}

/// Carry one `ask` out. Every expected failure is an [`Answer::Failed`], except the schema's own
/// refusal, [`Answer::Refused`].
pub(crate) async fn run(ws: &Workspace, args: &Value) -> anyhow::Result<Answer> {
    let AskArgs { turns, extract } = match serde_json::from_value::<AskArgs>(args.clone()) {
        Ok(args) => args,
        Err(e) => {
            return Ok(Answer::Failed(format!(
                "the request does not carry the arguments this command sends: {e}"
            )));
        }
    };
    let turns = match turns_of(turns) {
        Ok(turns) => turns,
        Err(reason) => return Ok(Answer::Failed(reason)),
    };
    let extract = match extract {
        Some(text) => match crate::extract::Extract::from_text(&text) {
            Ok(extract) => Some(extract),
            Err(e) => return Ok(Answer::Refused(format!("{e:#}"))),
        },
        None => None,
    };
    let messages = match messages_of(ws, &turns).await {
        Ok(messages) => messages,
        Err(reason) => return Ok(Answer::Failed(reason)),
    };

    // The worker model slot, with no command-line way to another.
    let mut request = crate::agent::chat_request(Role::Worker, None, messages);
    let mut selection =
        crate::providers::selection::ProviderSelection::resolve(request.slot, &request.model, None);
    request.meta = Some(crate::ChatRequestMeta {
        purpose: OPERATION,
        agent_id: format!("ask_{}", crate::generate_suffix()),
        role: crate::cli::CHANNEL.to_string(),
        usage_role: None,
        usage_user: String::new(),
        workspace: ws.name.clone(),
        ticket_id: None,
    });
    let _visible =
        crate::agent::registry::NON_AGENT_CALLS.register(OPERATION, &ws.name, None, false);
    let response = match answer_of(&mut request, &mut selection).await {
        Ok(response) => response,
        Err(reason) => return Ok(Answer::Failed(reason)),
    };
    let answer = response.text_or_empty().to_string();
    // A cut answer is never presented as complete: with a schema it is a failure.
    let cut = response.finish_reason.as_deref() == Some("length");
    if cut {
        return Ok(if extract.is_some() {
            Answer::Failed(
                "the model stopped at its output limit, so the answer is cut and cannot be turned \
                 into JSON matching the schema"
                    .to_string(),
            )
        } else {
            Answer::Cut(answer)
        });
    }
    // Defensive guard after the shared continuation: a non-cut empty answer is still a failure.
    if answer.trim().is_empty() {
        return Ok(Answer::Failed(
            "the model returned no text — an empty answer is a failure".to_string(),
        ));
    }
    let Some(extract) = extract else {
        return Ok(Answer::Done(answer));
    };
    let step = crate::extract::StepContext {
        role: Role::Worker,
        usage_role: Some(crate::cli::CHANNEL),
        usage_user: None,
        workspace: &ws.name,
        conversation: None,
        parent: None,
    };
    // The extraction is STRICT here, unlike a handover's: a caller that asked for JSON must be told
    // it did not get it.
    match crate::extract::transform(&extract, &step, &answer).await {
        Ok(json) => Ok(Answer::Done(json)),
        Err(e) => Ok(Answer::Failed(format!(
            "the answer could not be turned into JSON matching the schema: {e:#}"
        ))),
    }
}

/// The answer: the initial call, and — for a reasoning-only reply — the shared bounded
/// continuation the agent loop also uses.
async fn answer_of(
    request: &mut crate::ChatRequest,
    selection: &mut crate::providers::selection::ProviderSelection,
) -> Result<crate::ChatResponse, String> {
    let response = chat(request, selection, &crate::retry::RetryPolicy::current()).await?;
    if !crate::agent::is_reasoning_only_stop(&response) {
        return Ok(response);
    }
    let mut host = AskContinuation {
        request: &*request,
        selection,
    };
    crate::agent::continuation::continue_reasoning_only_stop(&mut host, response)
        .await
        .map_err(|exhausted| match exhausted.final_class {
            crate::retry::FailureClass::NoResponse => format!(
                "the model kept producing no text after the continuation attempts: {}",
                exhausted.detail
            ),
            crate::retry::FailureClass::Shutdown => format!(
                "the model request was interrupted by shutdown: {}",
                exhausted.detail
            ),
            _ => format!("the model request did not go through: {}", exhausted.detail),
        })
}

/// Ask's view of the continuation: the base request with the tail appended and the selection's
/// current provider pinned.
struct AskContinuation<'a> {
    request: &'a crate::ChatRequest,
    selection: &'a mut crate::providers::selection::ProviderSelection,
}

impl crate::agent::continuation::ContinuationHost for AskContinuation<'_> {
    fn build_request(&mut self, tail: &[ChatMessage]) -> crate::ChatRequest {
        let mut request = self.request.clone();
        request.messages.extend(tail.iter().cloned());
        self.selection.pin(&mut request);
        request
    }

    fn selection(&mut self) -> &mut crate::providers::selection::ProviderSelection {
        self.selection
    }
}

/// One call through the retry ladder; the selection's current provider is pinned onto the request
/// first.
async fn chat(
    request: &mut crate::ChatRequest,
    selection: &mut crate::providers::selection::ProviderSelection,
    policy: &crate::retry::RetryPolicy,
) -> Result<crate::ChatResponse, String> {
    selection.pin(request);
    crate::retry::agent_chat(request.clone(), selection, policy)
        .await
        .map_err(|exhausted| format!("the model request did not go through: {}", exhausted.detail))
}

/// The messages in order: every file turn read, every picture accounted for.
async fn messages_of(ws: &Workspace, turns: &[Turn]) -> Result<Vec<ChatMessage>, String> {
    let reader = read_files::TurnReader::new();
    let messages = messages_in(ws, turns, &reader).await;
    reader.close().await;
    messages
}

/// A picture reaches the model as a picture only in a user turn — the message layer cannot attach
/// one to a system turn, and raw data as prose is worse than refusing. The picture count is taken
/// as turns are read.
async fn messages_in(
    ws: &Workspace,
    turns: &[Turn],
    reader: &read_files::TurnReader,
) -> Result<Vec<ChatMessage>, String> {
    let mut messages = Vec::with_capacity(turns.len());
    let mut pictures = 0usize;
    for turn in turns {
        let content = content_of(turn, ws, reader).await?;
        let message = ChatMessage {
            role: turn.role,
            content,
            turn_id: None,
            pending_job_id: None,
            round_job_id: None,
            note: false,
        };
        if turn.role != ChatRole::User && has_media_marker(&message.content, MediaMarkerKind::Image)
        {
            return Err(format!(
                "the `{}` turn carries a picture, and a picture can be attached only in a user \
                 turn — the message layer cannot attach one to a system or assistant turn",
                turn.role
            ));
        }
        pictures += crate::session::image_cap::count(std::slice::from_ref(&message));
        if pictures > MAX_PICTURES {
            return Err(format!(
                "the conversation would carry {pictures} pictures, and one request carries at most \
                 {MAX_PICTURES} — nothing was sent",
            ));
        }
        messages.push(message);
    }
    Ok(messages)
}

/// Its literal text, or its file's reading with every picture appended as the marker the message
/// layer promotes.
async fn content_of(
    turn: &Turn,
    ws: &Workspace,
    reader: &read_files::TurnReader,
) -> Result<String, String> {
    let path = match &turn.body {
        Body::Text(text) => return Ok(text.clone()),
        Body::File(path) => path,
    };
    if crate::util::http::address_of(path).is_some() {
        return Err(format!(
            "{path} is an address, and a turn's `@` names a file — an address is not a file"
        ));
    }
    let reading = reader
        .read(ws, std::path::Path::new(path))
        .await
        .map_err(|e| format!("{e:#}"))?;
    let mut content = reading.text;
    for picture in reading.pictures {
        content.push('\n');
        content.push_str("[IMAGE:");
        content.push_str(&picture.data_uri);
        content.push(']');
        // A video's frame grid names its frames; the note keeps that mapping with the picture.
        if let Some(note) = &picture.note {
            content.push('\n');
            content.push_str(note);
        }
    }
    Ok(content)
}

/// The turns a call carries, in order; a malformed set reaching here is refused, never a panic.
fn turns_of(turns: Vec<AskTurn>) -> Result<Vec<Turn>, String> {
    if turns.is_empty() {
        return Err("the request carries no turns, so nothing was sent".to_string());
    }
    turns
        .into_iter()
        .map(|turn| {
            let role = turn_role(&turn.role)
                .ok_or_else(|| "a turn names no role this command takes".to_string())?;
            let body = match (turn.text, turn.file) {
                (Some(text), None) => Body::Text(text),
                (None, Some(file)) => Body::File(file),
                _ => {
                    return Err(
                        "a turn must carry exactly one of its text and its file".to_string()
                    );
                }
            };
            Ok(Turn { role, body })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admin_ws() -> Workspace {
        crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME)
    }

    fn turn(role: &str, content: &str) -> AskTurn {
        AskTurn {
            role: role.to_string(),
            text: Some(content.to_string()),
            file: None,
        }
    }

    fn file_turn(role: &str, path: &std::path::Path) -> AskTurn {
        AskTurn {
            role: role.to_string(),
            text: None,
            file: Some(path.to_string_lossy().into_owned()),
        }
    }

    fn args_with(turns: Vec<AskTurn>, extract: Option<&str>) -> Value {
        serde_json::to_value(AskArgs {
            turns,
            extract: extract.map(str::to_string),
        })
        .expect("the arguments are JSON")
    }

    fn args(turns: Vec<AskTurn>) -> Value {
        args_with(turns, None)
    }

    fn provider(
        texts: &[(&str, Option<&str>)],
    ) -> (
        std::sync::Arc<crate::util::test::FakeProvider>,
        crate::util::test::FakeProviderGuard,
    ) {
        let mut fake = crate::util::test::FakeProvider::new();
        for (text, finish) in texts {
            fake = fake.ok_with_finish(text, *finish);
        }
        let fake = std::sync::Arc::new(fake);
        let guard = crate::util::test::install_fake_provider(fake.clone());
        (fake, guard)
    }

    fn shape(answer: &Answer) -> (&'static str, &str) {
        match answer {
            Answer::Done(text) => ("done", text),
            Answer::Cut(text) => ("cut", text),
            Answer::Refused(text) => ("refused", text),
            Answer::Failed(reason) => ("failed", reason),
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn the_turns_reach_the_model_in_the_order_given() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (fake, _guard) = provider(&[("the answer", None)]);
        let reply = run(
            &admin_ws(),
            &args(vec![
                turn("system", "be brief"),
                turn("user", "first"),
                turn("assistant", "second"),
                turn("user", "third"),
            ]),
        )
        .await
        .expect("the call runs");
        assert_eq!(shape(&reply), ("done", "the answer"));
        let sent = fake.request_messages.lock().unwrap();
        let sent = &sent[0];
        let order: Vec<usize> = ["be brief", "first", "second", "third"]
            .iter()
            .map(|needle| sent.find(needle).expect("every turn is sent"))
            .collect();
        assert!(
            order.windows(2).all(|pair| pair[0] < pair[1]),
            "the turns keep the order given: {sent}"
        );
        assert!(sent.contains("role: System"), "{sent}");
        assert!(sent.contains("role: Assistant"), "{sent}");
        assert_eq!(sent.matches("role: User").count(), 2, "{sent}");
    }

    /// A reasoning-only reply is continued the way the agent loop continues one.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_reasoning_only_reply_is_continued() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_reasoning_only("thinking it over", None)
                .ok("the answer"),
        );
        let _guard = crate::util::test::install_fake_provider(fake.clone());
        let reply = run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        assert_eq!(shape(&reply), ("done", "the answer"));
        let sent = fake.request_messages.lock().unwrap();
        assert_eq!(sent.len(), 2, "the call and its continuation: {sent:?}");
        assert!(
            sent[1].contains("thinking it over"),
            "the thinking turn is replayed into the continuation: {}",
            sent[1]
        );
    }

    /// Reasoning-only exhaustion is a clear failure, not the generic empty-answer path.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn reasoning_only_exhaustion_fails_clearly() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_reasoning_only("thinking 0", Some("stop"))
                .ok_reasoning_only("thinking 1", Some("stop"))
                .ok_reasoning_only("thinking 2", Some("stop"))
                .ok_reasoning_only("thinking 3", Some("stop")),
        );
        let _guard = crate::util::test::install_fake_provider(fake.clone());
        let reply = run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(reason.contains("kept producing no text"), "{reason}");
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            4,
            "the initial call plus three continuation attempts"
        );
    }

    /// Continuation makes at most three provider calls even when transport errors interleave with
    /// reasoning-only replies.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn continuation_is_bounded_to_three_provider_calls() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_reasoning_only("thinking 0", Some("stop"))
                .err(crate::retry::FailureClass::Transport, "connection reset")
                .err(crate::retry::FailureClass::Transport, "connection reset")
                .ok_reasoning_only("thinking 1", Some("stop"))
                .ok("must not be reached"),
        );
        let _guard = crate::util::test::install_fake_provider(fake.clone());
        let reply = run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        let (kind, _) = shape(&reply);
        assert_eq!(kind, "failed");
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            4,
            "one initial call plus at most three continuation attempts"
        );
    }

    /// A global drain stops continuation before the first continuation call.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_drain_stops_continuation_before_any_call() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok_reasoning_only("thinking it over", Some("stop"))
                .ok("must not be reached"),
        );
        let _guard = crate::util::test::install_fake_provider(fake.clone());
        let _drain = crate::util::test::DrainGuard::begin();
        let reply = run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(reason.contains("shutdown"), "{reason}");
        assert_eq!(fake.request_messages.lock().unwrap().len(), 1);
    }

    /// A turn's `@` is read by the product's own reader.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_turn_file_is_read_by_the_reader() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (dir, _ws) = crate::util::test::temp_workspace(&[("notes.md", b"first\nsecond\n")]);
        let path = dir.path().join("notes.md");
        let (fake, _guard) = provider(&[("the answer", None)]);
        run(&admin_ws(), &args(vec![file_turn("user", &path)]))
            .await
            .expect("the call runs");
        let sent = fake.request_messages.lock().unwrap();
        assert!(
            sent[0].contains("1: first") && sent[0].contains("2: second"),
            "the reader's own line-numbered text: {}",
            sent[0]
        );
    }

    /// A picture reaches the model only in a user turn; one in a system turn is refused.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_picture_outside_a_user_turn_is_refused() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let png = crate::util::test::solid_png(4, 4);
        let (dir, _ws) = crate::util::test::temp_workspace(&[("tiny.png", &png)]);
        let (_fake, _guard) = provider(&[]);
        let reply = run(
            &admin_ws(),
            &args(vec![file_turn("system", &dir.path().join("tiny.png"))]),
        )
        .await
        .expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(reason.contains("user turn"), "{reason}");

        let literal = format!("[IMAGE:{}]", crate::util::test::tiny_png_data_uri());
        let reply = run(&admin_ws(), &args(vec![turn("assistant", &literal)]))
            .await
            .expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(reason.contains("user turn"), "{reason}");
    }
}
