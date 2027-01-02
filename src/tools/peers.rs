//! Peer-to-peer messaging between the admin assistants of paired MahBot instances: invitation
//! pairing, the messaging right, messages, peer descriptions and the beacon address. One
//! implementation backs this tool and `mahbot peers` alike ([`crate::peers::api`]); the whole
//! field reference is `reference/peers.md`, served by the shared `reference` tool.

use super::string_property;
use crate::tools::ToolAnswer;
use crate::{Tool, Workspace};
use anyhow::anyhow;
use async_trait::async_trait;
use serde_json::json;

/// Where the accepted fields are listed: the shared `reference` tool's peers detail.
const REFERENCE_HINT: &str = "call `reference` with `tool: \"peers\"` for every action and field";

/// Every action this tool and `mahbot peers` accept: the schema's enum and the dispatch both
/// read this one list.
#[derive(Clone, Copy)]
enum Action {
    Invite,
    Accept,
    Confirm,
    Decline,
    Unlock,
    List,
    Describe,
    Grant,
    Revoke,
    Forget,
    Send,
    Beacon,
}

impl Action {
    const ALL: [Self; 12] = [
        Self::Invite,
        Self::Accept,
        Self::Confirm,
        Self::Decline,
        Self::Unlock,
        Self::List,
        Self::Describe,
        Self::Grant,
        Self::Revoke,
        Self::Forget,
        Self::Send,
        Self::Beacon,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Invite => "invite",
            Self::Accept => "accept",
            Self::Confirm => "confirm",
            Self::Decline => "decline",
            Self::Unlock => "unlock",
            Self::List => "list",
            Self::Describe => "describe",
            Self::Grant => "grant",
            Self::Revoke => "revoke",
            Self::Forget => "forget",
            Self::Send => "send",
            Self::Beacon => "beacon",
        }
    }

    fn parse(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|action| action.name() == word)
    }
}

/// This tool's schema, built once: handed out by copy and read by the guard.
fn schema() -> &'static serde_json::Value {
    static SCHEMA: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(build_schema);
    &SCHEMA
}

fn build_schema() -> serde_json::Value {
    super::tool_params_schema(
        &json!({
            "action": {
                "type": "string",
                "enum": Action::ALL.map(Action::name),
                "description": "Which action. Call `reference` with `tool: \"peers\"` for every \
                                action and field in full."
            },
            "peer": string_property(
                "(confirm / decline / unlock / describe / grant / revoke / forget / send) The \
                 peer's local name or fingerprint; on `confirm`, `decline` and `unlock` a \
                 fingerprint or a unique prefix, omitted to answer the pending or most recent \
                 attempt."
            ),
            "name": string_property(
                "(describe) The peer's new local name — short and unique on this machine."
            ),
            "description": string_property(
                "(describe) The peer's free-text description: who they are and the boundaries \
                 of communication."
            ),
            "text": string_property(
                "(send) Message text. Attachment markers (`[IMAGE:…]`, `[AUDIO:…]`, `[VIDEO:…]`, \
                 `[VOICE:…]`, `[FILE:…]`) name any existing readable regular file on the machine \
                 — never the product's live database files — and are sent as attachments; markers \
                 inside code blocks or inline code are ignored; a marker that cannot be attached \
                 is stripped and named in the result. Text plus accepted attachment kinds may be \
                 up to 4 MiB; files are limited by the peer library to 1 GiB each and 1 GiB in \
                 total."
            ),
            "invitation": string_property(
                "(accept) The whole `mahbot-invite:…` token the other owner sent you."
            ),
            "right": string_property(
                "(grant / revoke) the messaging right (messages and attachments); omit it — the \
                 only value is `messaging`."
            ),
            "address": string_property(
                "(beacon) The beacon document URL, or `default` to restore the built-in one; \
                 omit it to show the configured address and the listener's state."
            ),
            "fresh": {
                "type": "boolean",
                "description": "(invite) Drop the active invitation and create a fresh token \
                                instead of showing the current one."
            },
        }),
        &["action"],
    )
}

pub(crate) struct PeersTool;

#[async_trait]
impl Tool for PeersTool {
    fn name(&self) -> &'static str {
        "peers"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        schema().clone()
    }

    /// The invitation is the one credential this tool carries; whenever it is supplied it never
    /// lands verbatim in the recorded tool call.
    fn recorded_arguments(&self, args: &serde_json::Value) -> Option<serde_json::Value> {
        let mut redacted = args.as_object()?.clone();
        if redacted
            .get("invitation")
            .is_none_or(serde_json::Value::is_null)
        {
            return None;
        }
        redacted.insert("invitation".to_string(), json!("[redacted]"));
        Some(serde_json::Value::Object(redacted))
    }

    fn runs_as_a_check(&self) -> bool {
        false
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        Ok(self.answer(args).await?.text)
    }

    async fn execute_answer(
        &self,
        _ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<ToolAnswer> {
        self.answer(args).await
    }
}

impl PeersTool {
    /// The one dispatch both faces of the tool go through: `execute` renders it to its text and
    /// [`Tool::execute_answer`] hands it over to the command-line caller.
    async fn answer(&self, args: serde_json::Value) -> anyhow::Result<ToolAnswer> {
        super::refuse_unknown_fields(schema(), &args, REFERENCE_HINT)?;
        let peer = super::get_opt_str_strict(&args, "peer")?;
        let action_word = super::get_str(&args, "action")?;
        let Some(action) = Action::parse(action_word) else {
            return Err(anyhow!("unknown action '{action_word}' — {REFERENCE_HINT}"));
        };
        let api = crate::peers::api::Api::live();
        let answer = match action {
            Action::Invite => {
                let fresh = super::get_opt_bool(&args, "fresh")?.unwrap_or(false);
                api.invite(fresh).await?
            }
            Action::Accept => {
                let invitation = super::get_str(&args, "invitation")?;
                api.accept(invitation)?
            }
            Action::Confirm => api.confirm(peer)?,
            Action::Decline => api.decline(peer)?,
            Action::Unlock => api.unlock(peer).await?,
            Action::List => api.list().await?,
            Action::Describe => {
                let name = super::get_opt_str_strict(&args, "name")?;
                let description = super::get_opt_str_strict(&args, "description")?;
                api.describe(super::get_str(&args, "peer")?, name, description)
                    .await?
            }
            Action::Grant => {
                let right = super::get_opt_str_strict(&args, "right")?;
                api.grant(super::get_str(&args, "peer")?, right).await?
            }
            Action::Revoke => {
                let right = super::get_opt_str_strict(&args, "right")?;
                api.revoke(super::get_str(&args, "peer")?, right).await?
            }
            Action::Forget => api.forget(super::get_str(&args, "peer")?).await?,
            Action::Send => {
                let text = super::get_str(&args, "text")?;
                let context = super::tool_marker_context().await;
                api.send(super::get_str(&args, "peer")?, text, &context.rule())
                    .await?
            }
            Action::Beacon => {
                let address = super::get_opt_str_strict(&args, "address")?;
                api.beacon(address).await?
            }
        };
        Ok(ToolAnswer::done(answer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_ws;
    use serde_json::json;

    #[test]
    fn schema_declares_the_actions_and_no_attachment_field() {
        let schema = schema();
        let actions: Vec<&str> = schema["properties"]["action"]["enum"]
            .as_array()
            .expect("action is an enum")
            .iter()
            .map(|value| value.as_str().expect("action words are strings"))
            .collect();
        for action in [
            "invite", "accept", "confirm", "decline", "unlock", "list", "describe", "grant",
            "revoke", "forget", "send", "beacon",
        ] {
            assert!(actions.contains(&action), "schema lacks action '{action}'");
        }
        assert_eq!(schema["required"], json!(["action"]));
        for field in [
            "peer",
            "name",
            "description",
            "text",
            "invitation",
            "right",
            "address",
        ] {
            assert_eq!(schema["properties"][field]["type"], "string", "{field}");
        }
        assert!(
            schema["properties"].get("attachments").is_none(),
            "the peers tool carries attachments through text markers and declares no attachment \
             argument"
        );
        assert!(
            schema["properties"]["text"]["description"]
                .as_str()
                .is_some_and(|description| description.contains("[IMAGE:…]")
                    && description.contains("[FILE:…]")),
            "the text description names the attachment markers"
        );
    }

    #[test]
    fn an_accepted_invitation_is_redacted_from_recorded_arguments() {
        let tool = PeersTool;
        assert_eq!(
            tool.recorded_arguments(&json!({
                "action": "accept",
                "invitation": "mahbot-invite:secret-token"
            })),
            Some(json!({ "action": "accept", "invitation": "[redacted]" }))
        );
        assert_eq!(
            tool.recorded_arguments(&json!({ "action": "invite" })),
            None
        );
        assert_eq!(
            tool.recorded_arguments(&json!({ "action": "send", "peer": "alice", "text": "hi" })),
            None
        );
        assert_eq!(
            tool.recorded_arguments(&json!({
                "action": "send",
                "peer": "alice",
                "text": "hi",
                "invitation": "mahbot-invite:secret-token"
            })),
            Some(json!({
                "action": "send",
                "peer": "alice",
                "text": "hi",
                "invitation": "[redacted]"
            }))
        );
    }

    #[tokio::test]
    async fn an_unknown_action_is_refused_before_any_store_is_touched() {
        let tool = PeersTool;
        let ws = test_ws("/tmp/test_ws");
        let err = tool
            .execute(&ws, json!({ "action": "no_such_action" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown action 'no_such_action'"), "{err}");
        assert!(err.contains("reference"), "{err}");
    }
}
