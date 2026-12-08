//! `mahbot ask`: one conversation, one answer, from the command line.
//!
//! The caller supplies the turns — each a role and either literal text or a file the product's own
//! reader reads — and the model's answer comes back. There is no session, no agent, no tool and no
//! transcript: the request is the turns, in the order given, and one call through the product's
//! ordinary retry ladder ([`crate::retry::agent_chat`]) on the worker model slot — with the
//! product's bounded continuation when a reply carries only reasoning. An optional schema turns the
//! finished answer into JSON by the same separate extraction call a handover makes
//! ([`crate::extract`]), but here a failed extraction is a failure rather than a forward of the
//! prose.
//!
//! This is the INSTANCE side — the work the running product does for the `ask` front end
//! ([`crate::cli::run_ask`]). It is not a tool: no role's toolset holds it, and the command line is
//! the only way in. The front end judges the command line's own syntax; everything here is the
//! product's judgement.

use serde_json::Value;

use crate::channels::{MediaMarkerKind, has_media_marker};
use crate::tools::read_files;
use crate::{ChatMessage, ChatRole, Role, Workspace};

/// The operation name the front end addresses and the instance serves by name; every row the
/// command's calls record carries it as its purpose. It is not a tool: [`crate::cli::instance`]
/// serves it on its own branch, before the toolset is consulted.
pub(crate) const OPERATION: &str = "ask";

/// The roles a turn may carry, with the message role each names. `tool` is a message role but never
/// a turn's: the caller supplies the conversation, and a tool result is not part of one.
pub(crate) const TURN_ROLES: &[(&str, ChatRole)] = &[
    ("system", ChatRole::System),
    ("user", ChatRole::User),
    ("assistant", ChatRole::Assistant),
];

/// The arguments the front end sends and this module reads: the turns in order, and an optional
/// schema the finished answer is extracted into.
#[derive(serde::Deserialize, serde::Serialize)]
pub(crate) struct AskArgs {
    pub(crate) turns: Vec<AskTurn>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) extract: Option<String>,
}

/// One turn as the front end sends it: a role, and exactly one of its literal text and the file it
/// names.
#[derive(serde::Deserialize, serde::Serialize)]
pub(crate) struct AskTurn {
    pub(crate) role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) file: Option<String>,
}

/// The request-wide picture limit: the product's own, and here a REFUSAL rather than the retirement
/// the ordinary path applies, because silently dropping a picture the caller named is the one thing
/// this command must not do.
const MAX_PICTURES: usize = crate::session::SUMMARIZATION_IMAGE_COUNT;

/// What one `ask` produced, before the command line's own vocabulary is applied to it.
pub(crate) enum Answer {
    /// The model's answer, or the document its answer was extracted into.
    Done(String),
    /// The model stopped at its output limit: the text is printed, and the cut is reported beside
    /// it — never presented as the whole answer.
    Cut(String),
    /// The product's own `usage:` refusal of the schema, printed the way a handover prints it.
    Refused(String),
    /// The reason nothing could be answered: the caller's diagnostic stream, and nothing on its
    /// answer stream.
    Failed(String),
}

/// One turn's content as the front end sent it.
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

/// Carry one `ask` out in the running product. Every expected failure is an [`Answer::Failed`] —
/// the reason on the caller's diagnostic stream, nothing on its answer stream. The one exception is
/// the schema's own refusal: it is [`Answer::Refused`] because it is the product's `usage:`
/// sentence, printed on the answer stream the way a handover prints it.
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

    // The worker model slot, with no command-line way to another; the ordinary retry ladder and
    // per-attempt idle timeout are the product's own.
    let mut request = crate::agent::chat_request(Role::Worker, None, messages);
    let mut selection =
        crate::providers::selection::ProviderSelection::resolve(&request.model, None);
    request.meta = Some(crate::ChatRequestMeta {
        purpose: OPERATION,
        agent_id: format!("ask_{}", crate::generate_suffix()),
        role: crate::cli::CHANNEL.to_string(),
        workspace: ws.name.clone(),
        ticket_id: None,
    });
    let _visible =
        crate::agent::registry::NON_AGENT_CALLS.register(OPERATION, &ws.name, None, false, None);
    let response = match answer_of(&mut request, &mut selection).await {
        Ok(response) => response,
        Err(reason) => return Ok(Answer::Failed(reason)),
    };
    let answer = response.text_or_empty().to_string();
    if answer.trim().is_empty() {
        return Ok(Answer::Failed(
            "the model returned no text — an empty answer is a failure".to_string(),
        ));
    }
    // A cut answer is never presented as complete: without a schema the text is printed and the
    // cut reported beside it; with one it cannot be a document, so it is a failure rather than
    // prose in the JSON's place.
    let cut = response.finish_reason.as_deref() == Some("length");

    let Some(extract) = extract else {
        return Ok(if cut {
            Answer::Cut(answer)
        } else {
            Answer::Done(answer)
        });
    };
    if cut {
        return Ok(Answer::Failed(
            "the model stopped at its output limit, so the answer is cut and cannot be turned \
             into JSON matching the schema"
                .to_string(),
        ));
    }
    let step = crate::extract::StepContext {
        role: Role::Worker,
        workspace: &ws.name,
        conversation: None,
        parent: None,
    };
    // The extraction is STRICT here, unlike a handover's: a caller that asked for JSON must be
    // told it did not get it, never handed the prose in its place.
    match crate::extract::transform(&extract, &step, &answer).await {
        Ok(json) => Ok(Answer::Done(json)),
        Err(e) => Ok(Answer::Failed(format!(
            "the answer could not be turned into JSON matching the schema: {e:#}"
        ))),
    }
}

/// The answer to the conversation: the call, and — when the reply carries only reasoning — the
/// bounded continuation the agent loop makes, so a thinking-only stop is never read as an empty
/// answer. The empty-answer failure stands only when the continuation is empty too.
async fn answer_of(
    request: &mut crate::ChatRequest,
    selection: &mut crate::providers::selection::ProviderSelection,
) -> Result<crate::ChatResponse, String> {
    let mut response = chat(request, selection, &crate::retry::RetryPolicy::current()).await?;
    if !crate::agent::is_reasoning_only_stop(&response) {
        return Ok(response);
    }
    // The agent loop's own continuation: the thinking turn replayed as the assistant's (empty)
    // content, the product's own nudge, and the continuation policy as the bound.
    let nudge = crate::prompt::load_prompt("resume_unfinished_turn.md")
        .trim()
        .to_string();
    let policy = crate::retry::RetryPolicy::continuation();
    for _ in 1..=policy.max_attempts {
        request.messages.push(ChatMessage::assistant(
            crate::providers::reasoning::assistant_replay_payload(
                None,
                &[],
                response.reasoning.as_ref(),
            )
            .to_string(),
        ));
        request.messages.push(ChatMessage::user(nudge.clone()));
        response = chat(request, selection, &policy).await?;
        if !crate::agent::is_reasoning_only_stop(&response) {
            break;
        }
    }
    // Still no answer: the caller's own empty-answer failure speaks for it.
    Ok(response)
}

/// One call through the product's own retry ladder, with its reason when the attempts ran out. The
/// selection's current provider is pinned onto the request first, so a provider a previous call
/// moved to is carried into this one — the ladder only ever moves its own copy of the request.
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

/// The conversation's messages, in the order given: every file turn read, every picture accounted
/// for. One scratch area and one browser session serve the whole conversation.
async fn messages_of(ws: &Workspace, turns: &[Turn]) -> Result<Vec<ChatMessage>, String> {
    let reader = read_files::TurnReader::new();
    let messages = messages_in(ws, turns, &reader).await;
    reader.close().await;
    messages
}

/// The messages themselves. A picture reaches the model as a picture only in a user turn — the
/// message layer cannot attach one to a system or assistant turn, and sending the raw data as
/// prose is worse than refusing. The product's own picture count is taken as the turns are read,
/// so a conversation over the limit stops before the rest of its files are.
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
        };
        if turn.role != ChatRole::User && has_media_marker(&message.content, MediaMarkerKind::Image)
        {
            return Err(format!(
                "the `{}` turn carries a picture, and a picture can be attached only in a user \
                 turn — the message layer cannot attach one to a system or assistant turn",
                turn.role
            ));
        }
        // The rule the product's own request builders apply, so the two cannot disagree about
        // what the same conversation carries.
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

/// One turn's content: its literal text, or the reading of its file with every picture the reading
/// yields appended as the marker the message layer promotes.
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
        // A video's frame grid names the frames it holds; the note is what keeps that mapping with
        // the picture.
        if let Some(note) = &picture.note {
            content.push('\n');
            content.push_str(note);
        }
    }
    Ok(content)
}

/// The turns a call carries, in order. The front end validates them; a malformed set reaching here
/// is the product refusing it, never a panic.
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
    use serde_json::json;

    fn admin_ws() -> Workspace {
        crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME)
    }

    /// One turn, as the front end writes it.
    fn turn(role: &str, content: &str) -> AskTurn {
        AskTurn {
            role: role.to_string(),
            text: Some(content.to_string()),
            file: None,
        }
    }

    /// A turn naming a file, as the front end resolves it.
    fn file_turn(role: &str, path: &std::path::Path) -> AskTurn {
        AskTurn {
            role: role.to_string(),
            text: None,
            file: Some(path.to_string_lossy().into_owned()),
        }
    }

    /// The arguments as the front end sends them: the turns, and a schema when one is given.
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

    /// A fake provider whose script is `texts`, in call order.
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

    /// The text an answer carries, and which of its four shapes it is.
    fn shape(answer: &Answer) -> (&'static str, &str) {
        match answer {
            Answer::Done(text) => ("done", text),
            Answer::Cut(text) => ("cut", text),
            Answer::Refused(text) => ("refused", text),
            Answer::Failed(reason) => ("failed", reason),
        }
    }

    /// The turns reach the model in the order given, each with its own role.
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

    /// Always the worker model slot, with no way to choose another.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn the_call_runs_on_the_worker_model_slot() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (fake, _guard) = provider(&[("the answer", None)]);
        run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        let sent = fake.sent.lock().unwrap();
        assert_eq!(sent[0].model, crate::config::CONFIG.worker_model());
    }

    /// An empty answer is a failure, not a success with nothing printed.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn an_empty_answer_is_a_failure() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        // The empty reply is the reasoning-only class, so it is continued first: one call and the
        // continuation policy's attempts, every one of them empty.
        let (_fake, _guard) = provider(&[("", None), ("", None), ("", None), ("", None)]);
        let reply = run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(reason.contains("no text"), "{reason}");
    }

    /// A reply that carries only reasoning is continued the way the agent loop continues one — the
    /// thinking turn replayed with the product's nudge — and the continuation's answer is the
    /// answer.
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

    /// A cut answer is printed, but reported as cut — never presented as complete.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_cut_answer_is_cut() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_fake, _guard) = provider(&[("cut text", Some("length"))]);
        let reply = run(&admin_ws(), &args(vec![turn("user", "hi")]))
            .await
            .expect("the call runs");
        assert_eq!(shape(&reply), ("cut", "cut text"));
    }

    /// `--extract` prints the JSON document, from the same separate call a handover makes.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn the_extraction_prints_the_document() {
        crate::util::test::init_management_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_fake, _guard) = provider(&[("the answer", None), (r#"{"a":"one"}"#, None)]);
        let schema = json!({ "type": "object", "properties": { "a": { "type": "string" } } });
        let args = args_with(vec![turn("user", "hi")], Some(&schema.to_string()));
        let reply = run(&admin_ws(), &args).await.expect("the call runs");
        assert_eq!(shape(&reply), ("done", r#"{"a":"one"}"#));
    }

    /// A failed extraction fails the command — never the prose in the JSON's place.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_failed_extraction_is_a_failure() {
        crate::util::test::init_management_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_fake, _guard) = provider(&[
            ("the answer", None),
            ("not json", None),
            ("not json", None),
            ("not json", None),
        ]);
        let schema = json!({
            "type": "object",
            "properties": { "a": { "type": "string" } },
            "required": ["a"]
        });
        let args = args_with(vec![turn("user", "hi")], Some(&schema.to_string()));
        let reply = run(&admin_ws(), &args).await.expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(reason.contains("JSON matching the schema"), "{reason}");
    }

    /// A schema the product refuses is its own `usage:` sentence.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_refused_schema_is_the_products_usage_sentence() {
        let (_fake, _guard) = provider(&[]);
        let schema = json!({ "type": "object", "allOf": [] });
        let args = args_with(vec![turn("user", "hi")], Some(&schema.to_string()));
        let reply = run(&admin_ws(), &args).await.expect("the call runs");
        let (kind, sentence) = shape(&reply);
        assert_eq!(kind, "refused");
        assert!(sentence.starts_with("usage:"), "{sentence}");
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

    /// A file a turn names that cannot be read is the product's refusal, and so is a folder.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn an_unreadable_turn_file_is_refused() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (dir, _ws) = crate::util::test::temp_workspace(&[]);
        let (_fake, _guard) = provider(&[]);
        let missing = run(
            &admin_ws(),
            &args(vec![file_turn("user", &dir.path().join("gone.txt"))]),
        )
        .await
        .expect("the call runs");
        assert_eq!(shape(&missing).0, "failed");
        let folder = run(&admin_ws(), &args(vec![file_turn("user", dir.path())]))
            .await
            .expect("the call runs");
        let (kind, reason) = shape(&folder);
        assert_eq!(kind, "failed");
        assert!(reason.contains("not a file"), "{reason}");
    }

    /// A picture reaches the model only in a user turn; one in a system turn is the product's
    /// refusal — a file-derived one and a literal marker alike.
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

    /// A picture in a user turn is attached as a native image part.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_user_turn_attaches_its_picture() {
        crate::util::test::init_test_stores().await;
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let png = crate::util::test::solid_png(4, 4);
        let (dir, _ws) = crate::util::test::temp_workspace(&[("tiny.png", &png)]);
        let (fake, _guard) = provider(&[("the answer", None)]);
        run(
            &admin_ws(),
            &args(vec![file_turn("user", &dir.path().join("tiny.png"))]),
        )
        .await
        .expect("the call runs");
        let sent = fake.request_messages.lock().unwrap();
        assert!(
            sent[0].contains("[IMAGE:data:image/"),
            "the picture is attached as a marker the message layer promotes: {}",
            sent[0]
        );
    }

    /// More than twenty pictures is a refusal naming the limit, never a retirement.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn more_than_twenty_pictures_is_a_refusal() {
        let _policy =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (_fake, _guard) = provider(&[]);
        let marker = format!("[IMAGE:{}]", crate::util::test::tiny_png_data_uri());
        let content = std::iter::repeat_n(marker.as_str(), MAX_PICTURES + 1)
            .collect::<Vec<_>>()
            .join(" ");
        let reply = run(&admin_ws(), &args(vec![turn("user", &content)]))
            .await
            .expect("the call runs");
        let (kind, reason) = shape(&reply);
        assert_eq!(kind, "failed");
        assert!(
            reason.contains(&MAX_PICTURES.to_string()),
            "the refusal names the limit: {reason}"
        );
    }

    /// `ask` is not a tool — no role holds it, and the channel does not serve it by name.
    #[test]
    fn ask_is_not_a_tool() {
        assert!(!crate::tools::registry::names().contains(&OPERATION));
        let ws = crate::workspace::test_ws("test");
        let tools = Role::Assistant.tools(
            &ws,
            &crate::tools::custom::AccountTools::admin(),
            std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
        );
        assert!(crate::tools::find_tool(&tools, OPERATION).is_none());
        assert!(!crate::cli::fronts_tool(OPERATION));
    }
}
