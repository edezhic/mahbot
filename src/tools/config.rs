//! The product's own configuration surface — the admin's Assistant's one way to change it without a
//! window: the settings (`get` / `list` / `set`), the provider/Telegram/owner setup, web-search
//! setup, plus the two texts it serves whole. Accounts, grants and custom roles live in `users` and
//! `agents`; a managed workspace and its profile live in the `workspace` tool.
//!
//! The whole text is the `reference` asset, which `mahbot config reference` prints too, so the two
//! cannot drift; the Telegram policy lives in [`crate::users::telegram`].
use super::string_property;
use crate::config::{
    CONFIG_KEY_DEEPSEEK_KEY, CONFIG_KEY_EXA_KEY, CONFIG_KEY_TELEGRAM_BOT_TOKEN,
    CONFIG_KEY_WEB_SEARCH_PROVIDER,
};
use crate::{Tool, Workspace};
use anyhow::anyhow;
use async_trait::async_trait;
use serde_json::json;

fn err(msg: impl Into<String>) -> anyhow::Error {
    anyhow!(msg.into())
}

/// The arguments that carry a credential: each is a value the tool only writes, never reads back as
/// data. `value` is not among them — every `set`'s value is dropped whatever setting it names,
/// so no credential can ride along.
const SECRET_ARGUMENTS: &[&str] = &[
    "token",
    "key",
    "provider_key",
    "provider_endpoint_key",
    "telegram_token",
];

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
                "enum": [
                    "reference",
                    "about",
                    "get",
                    "list",
                    "set",
                    "setup",
                    "setup_telegram_bot",
                    "setup_web_search",
                ],
                "description": "Which action. Its `reference` action gives every action and field in full."
            },
            "setting": string_property(
                "(get / set) The setting's name; its `reference` action lists them."
            ),
            "value": string_property("(set) Its new value."),
            "provider_key": string_property("(setup) The OpenRouter key."),
            "provider_endpoint": string_property(
                "(setup) A custom OpenAI-compatible chat endpoint."
            ),
            "provider_endpoint_key": string_property("(setup) That endpoint's own key."),
            "clear_provider_endpoint": {
                "type": "boolean",
                "description": "(setup) Settle back to OpenRouter's own endpoint, dropping the custom key with it."
            },
            "telegram_token": string_property("(setup) The Telegram bot token."),
            "owner": string_property("(setup) The owner's Telegram @username or numeric id."),
            "unbind_owner": {
                "type": "boolean",
                "description": "(setup) Remove the owner's Telegram binding."
            },
            "token": string_property("(setup_telegram_bot) The bot token from BotFather."),
            "provider": string_property("(setup_web_search) `deepseek` or `exa`."),
            "key": string_property("(setup_web_search) That backend's key.")
        }),
        &["action"],
    )
}

pub(crate) struct ConfigTool;

#[async_trait]
impl Tool for ConfigTool {
    fn name(&self) -> &'static str {
        "config"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        schema().clone()
    }

    /// Every `set` is recorded as the setting's name alone: the value may be a credential.
    fn recorded_arguments(&self, args: &serde_json::Value) -> Option<serde_json::Value> {
        let action = super::get_opt_str(args, "action");
        if action == Some("set") {
            return Some(match super::get_opt_str(args, "setting") {
                Some(setting) => json!({ "action": "set", "setting": setting }),
                None => json!({ "action": "set" }),
            });
        }
        if !SECRET_ARGUMENTS
            .iter()
            .any(|secret| args.get(*secret).is_some())
        {
            return None;
        }
        Some(match action {
            Some(action) => json!({ "action": action }),
            None => json!({}),
        })
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        super::refuse_unknown_fields(schema(), &args, super::REFERENCE_ACTION_HINT)?;
        match super::get_str(&args, "action")? {
            "reference" => Ok(crate::settings::config_reference().to_string()),
            "about" => Ok(crate::settings::about().to_string()),
            "get" => crate::settings::get(super::get_str(&args, "setting")?).await,
            "list" => Ok(crate::settings::list().await),
            "set" => {
                crate::settings::set(
                    super::get_str(&args, "setting")?,
                    super::get_str(&args, "value")?,
                )
                .await
            }
            crate::setup::ACTION => crate::setup::run(&args).await,
            "setup_telegram_bot" => self.exec_setup_telegram_bot(args).await,
            "setup_web_search" => self.exec_setup_web_search(args).await,
            other => Err(err(format!(
                "unknown action '{other}' — call the `reference` action (`mahbot config \
                 reference`) for every action and field"
            ))),
        }
    }

    /// The reference and the README are served whole — the ~5000-character budget would cut them.
    async fn execute_with_payloads(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<crate::tools::ToolOutput> {
        let preserve_text = matches!(
            super::get_opt_str(&args, "action"),
            Some("reference" | "about")
        );
        let text = self.execute(ws, args.clone()).await?;
        let mut output = crate::tools::with_image_payload(self, text, ws, &args).await;
        output.preserve_text = preserve_text;
        Ok(output)
    }
}

impl ConfigTool {
    async fn exec_setup_telegram_bot(&self, args: serde_json::Value) -> anyhow::Result<String> {
        let token = super::get_str(&args, "token")?;
        crate::config::persist_settled_string_field(CONFIG_KEY_TELEGRAM_BOT_TOKEN, token).await?;
        Ok(
            "Telegram bot token saved — the Telegram listener hot-reloads it immediately. \
             Next, send `/start` to your bot in Telegram, then use the `users` tool's \
             `bind_telegram` action (or `mahbot users bind-telegram`) to bind your Telegram \
             account — your @username or your numeric id — so messages are routed to you."
                .to_string(),
        )
    }

    async fn exec_setup_web_search(&self, args: serde_json::Value) -> anyhow::Result<String> {
        use crate::tools::web_search::WebSearchBackend;
        let provider = super::get_str(&args, "provider")?;
        let provider = provider.to_ascii_lowercase();
        let deepseek = provider == WebSearchBackend::DEEPSEEK;
        if !deepseek && provider != WebSearchBackend::EXA {
            return Err(err(format!(
                "provider must be '{}' or '{}'",
                WebSearchBackend::DEEPSEEK,
                WebSearchBackend::EXA
            )));
        }
        let key = super::get_str(&args, "key")?;

        crate::config::persist_settled_string_field(CONFIG_KEY_WEB_SEARCH_PROVIDER, &provider)
            .await?;
        crate::config::persist_settled_string_field(
            if deepseek {
                CONFIG_KEY_DEEPSEEK_KEY
            } else {
                CONFIG_KEY_EXA_KEY
            },
            key,
        )
        .await?;

        Ok(format!(
            "Web-search backend registered: {provider}. Agents can now use `web_search`."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_ws;
    use serde_json::json;

    /// The reference and README arrive whole; every other answer keeps the budget.
    #[tokio::test]
    async fn the_static_texts_arrive_whole_and_other_answers_do_not() {
        let tool = ConfigTool;
        let ws = test_ws("/tmp/test_ws");

        let reference = tool
            .execute_with_payloads(&ws, json!({ "action": "reference" }))
            .await
            .expect("the reference touches no store");
        assert!(
            reference.preserve_text,
            "a cut reference is worse than none"
        );

        // The README is read back from the tree, so a hand-copied replacement fails here.
        let about = tool
            .execute_with_payloads(&ws, json!({ "action": "about" }))
            .await
            .expect("the README touches no store");
        assert!(about.preserve_text, "a cut README is worse than none");
        assert_eq!(
            about.text,
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md"))
                .expect("the README this product ships"),
            "`about` answers with the shipped README, not a copy of it"
        );
        assert!(
            about.text.chars().count() > crate::util::TOOL_OUTPUT_BUDGET_CHARS,
            "the README is longer than an ordinary answer, so the flag is what delivers it"
        );
        // Embedded as the repository holds it: `.gitattributes` pins this one to LF.
        assert!(
            !about.text.contains('\r'),
            "the embedded README carries no carriage return"
        );

        let single = tool
            .execute_with_payloads(&ws, json!({ "action": "get", "setting": "manager_model" }))
            .await
            .expect("reading one setting touches no store");
        assert!(
            !single.preserve_text,
            "every other answer keeps the framework's budget"
        );
    }

    /// Every credential is kept out of the record: the row is a log kept for hours.
    #[test]
    fn a_call_is_recorded_without_its_credentials() {
        let tool = ConfigTool;
        let args = json!({
            "action": "setup",
            "provider_key": "sk-or-v1-secret",
            "provider_endpoint_key": "local-secret",
            "telegram_token": "123:ABC",
            "token": "456:DEF",
            "key": "exa-secret",
            "owner": "12345",
        });
        let recorded = tool
            .recorded_arguments(&args)
            .expect("this call takes credentials");
        assert_eq!(recorded, json!({ "action": "setup" }));

        // A call that carries no credential is not copied at all.
        assert_eq!(tool.recorded_arguments(&json!({ "action": "list" })), None);
        assert_eq!(
            crate::tools::shell::ShellTool::new(crate::tools::shell::ShellMode::Full)
                .recorded_arguments(&json!({ "command": "ls" })),
            None
        );

        // A credential can arrive without a usable action and is still not recorded.
        for args in [
            json!({ "provider_key": "sk-or-v1-secret" }),
            json!({ "action": 7, "token": "456:DEF" }),
        ] {
            assert_eq!(
                tool.recorded_arguments(&args),
                Some(json!({})),
                "a credential with no action must still be kept out: {args}"
            );
        }

        // The rule is the credential, not the action.
        for (action, secret) in [("setup_telegram_bot", "token"), ("setup_web_search", "key")] {
            let args = json!({ "action": action, secret: "secret-value", "other": "kept" });
            assert_eq!(
                tool.recorded_arguments(&args),
                Some(json!({ "action": action })),
                "'{action}' takes a credential and must not be recorded with it"
            );
        }
        assert_eq!(tool.recorded_arguments(&json!({ "action": "about" })), None);

        // Every `set` is recorded as the setting's name alone.
        for args in [
            json!({ "action": "set", "setting": "provider_key", "value": "sk-or-v1-0123456789" }),
            json!({ "action": "set", "setting": "manager_model", "value": "acme/model" }),
            // A misspelt, missing and non-string name are the same call.
            json!({ "action": "set", "setting": "provider_ky", "value": "sk-or-v1-0123456789" }),
            json!({ "action": "set", "value": "sk-or-v1-0123456789" }),
            json!({ "action": "set", "setting": 7, "value": "sk-or-v1-0123456789" }),
        ] {
            let recorded = tool
                .recorded_arguments(&args)
                .unwrap_or_else(|| panic!("a set is always recorded: {args}"));
            assert!(
                recorded.get("value").is_none(),
                "a set's value never reaches the log row: {recorded}"
            );
            let named = args.get("setting").and_then(serde_json::Value::as_str);
            assert_eq!(
                recorded.get("setting").and_then(serde_json::Value::as_str),
                named,
                "the record keeps the setting's name exactly when there is one: {recorded}"
            );
        }
    }
}
