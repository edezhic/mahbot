//! Onboarding: the provider picker's choices and the Assistant kickoff that follows them.
//!
//! [`apply_provider_choice`] settles a confirmed choice; [`kickoff_onboarding`] settles `Finished`,
//! arms the guide bridge and routes one "hi mah bot" message through the pipeline in one
//! transaction, whose session gets the guide over the pending-guide bridge.
//!
//! The terminal setup closes the state through [`finish_onboarding`] with no greeting.

use crate::config::CONFIG_KEY_ONBOARDING_STATE;
use crate::config::OnboardingState;

/// The durable config key arming the onboarding guide for the next admin Assistant context build.
const GREETING_GUIDE_PENDING_KV_KEY: &str = "onboarding_greeting_guide_pending";

/// Consume it; true exactly once per kickoff.
pub async fn take_greeting_guide_pending() -> bool {
    let Some(store) = crate::config_db::CONFIG_STORE.get() else {
        return false;
    };
    let armed = store
        .get_kv(GREETING_GUIDE_PENDING_KV_KEY)
        .await
        .ok()
        .flatten()
        .is_some_and(|value| value == "1");
    if armed {
        let _ = store.delete_kv(GREETING_GUIDE_PENDING_KV_KEY).await;
    }
    armed
}

/// The three providers the picker offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderChoice {
    /// OpenRouter: its account key and the product's default chat model in both slots.
    OpenRouter { key: String },
    /// OpenCode's inference API: its key and the plan's model in both slots. `deepseek` needs the
    /// console's global region on.
    OpenCode { key: String, deepseek: bool },
    /// Any OpenAI-compatible endpoint: the URL, an optional key (keyless local servers work) and
    /// the model both slots take.
    Custom {
        endpoint: String,
        key: String,
        model: String,
    },
}

/// OpenCode's pay-as-you-go chat base: the product appends `/chat/completions`, so it carries
/// `/openai/v1` (the bare root 404s). The Go plan has its own base and key type.
const OPENCODE_ENDPOINT: &str = "https://opencode.ai/inference/openai/v1";

/// OpenCode's chat models: DeepSeek needs the console's global region switched on; GLM does not.
const OPENCODE_DEEPSEEK_MODEL: &str = "deepseek-v4.1-flash";
const OPENCODE_GLM_MODEL: &str = "glm-5.3-flash";

/// Store a confirmed choice — endpoint, credential and both model slots, all or nothing; warmup
/// runs in the background.
pub async fn apply_provider_choice(choice: &ProviderChoice) -> anyhow::Result<()> {
    let config = match choice {
        ProviderChoice::OpenRouter { key } => crate::config::ProviderConfig {
            endpoint: None,
            provider_key: Some(key),
            manager_model: crate::config::DEFAULT_MANAGER_MODEL,
            worker_model: crate::config::DEFAULT_WORKER_MODEL,
        },
        ProviderChoice::OpenCode { key, deepseek } => {
            let model = if *deepseek {
                OPENCODE_DEEPSEEK_MODEL
            } else {
                OPENCODE_GLM_MODEL
            };
            crate::config::ProviderConfig {
                endpoint: Some((OPENCODE_ENDPOINT, key)),
                provider_key: None,
                manager_model: model,
                worker_model: model,
            }
        }
        ProviderChoice::Custom {
            endpoint,
            key,
            model,
        } => crate::config::ProviderConfig {
            endpoint: Some((endpoint, key)),
            provider_key: None,
            manager_model: model,
            worker_model: model,
        },
    };
    crate::config::persist_provider_choice(config).await
}

/// Close the desktop flow: persist [`OnboardingState::Finished`] and nothing else; the greeting is
/// [`kickoff_onboarding`]'s.
pub async fn finish_onboarding() -> anyhow::Result<()> {
    crate::config::persist_settled_string_field(
        CONFIG_KEY_ONBOARDING_STATE,
        OnboardingState::Finished.as_str(),
    )
    .await?;
    Ok(())
}

/// Second step: with the state `Init` and a provider configured, persist `Finished`, arm the guide
/// bridge and place one greeting note (`sender = system`, `is_request = false`) into the admin
/// Assistant's conversation, all in one transaction. The persisted `Finished` state is the durable
/// one-shot guard.
pub async fn kickoff_onboarding(user_name: &str) -> anyhow::Result<()> {
    if crate::config::CONFIG.onboarding_stage() != OnboardingState::Init {
        return Ok(());
    }
    if !crate::config::provider_configured() {
        return Ok(());
    }
    // Admin-only, before any state is touched: a guest can never consume it.
    if !crate::users::is_admin(user_name).await {
        return Ok(());
    }
    let conn = &crate::session::store().conn;
    let account = user_name.to_string();
    let conv_id = crate::db::write_tx(conn, move |tx| {
        let account = account.clone();
        Box::pin(async move {
            // The durable state is the one-shot guard: re-check it under the write lock so two
            // concurrent callers cannot both place the greeting.
            let current = crate::config_db::get_kv_in_tx(tx, CONFIG_KEY_ONBOARDING_STATE).await?;
            if OnboardingState::from_raw(current.as_deref()) != OnboardingState::Init {
                return Ok::<Option<String>, anyhow::Error>(None);
            }
            crate::config_db::set_kv_in_tx(
                tx,
                CONFIG_KEY_ONBOARDING_STATE,
                OnboardingState::Finished.as_str(),
            )
            .await?;
            crate::config_db::set_kv_in_tx(tx, GREETING_GUIDE_PENDING_KV_KEY, "1").await?;
            let assistant = crate::conversations::ensure_named_tx(
                tx,
                &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                    .account(account.as_str()),
            )
            .await?;
            let message = crate::agent_messages::NewMessage::new(
                assistant.id.clone(),
                crate::agent_messages::SYSTEM,
                "hi mah bot",
            )
            .request(false)
            .workspace(assistant.folder())
            .account(account.as_str());
            crate::agent_messages::insert_tx(tx, &message).await?;
            Ok(Some(assistant.id))
        })
    })
    .await?;
    let Some(conv_id) = conv_id else {
        return Ok(());
    };
    let _ = crate::config::CONFIG.set_string_field(
        CONFIG_KEY_ONBOARDING_STATE,
        OnboardingState::Finished.as_str(),
    );
    crate::agent_messages::wake(&conv_id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each choice stores the rows it promises; the account key row survives off OpenRouter's own.
    #[tokio::test]
    #[serial_test::serial(config_persist, provider)]
    async fn each_choice_stores_the_rows_it_names() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        let _provider = crate::util::test::ProviderSnapshot::take();
        let _config = crate::util::test::ConfigFixture::snapshot();
        // The rows are put back even when an assertion below fails.
        crate::util::test::with_config_rows(
            &[
                "provider_key",
                "provider_endpoint",
                "provider_endpoint_key",
                "manager_model",
                "worker_model",
            ],
            async {
                // Another provider's rows first, so OpenRouter's reset is pinned rather than
                // trivially true.
                for (key, value) in [
                    ("provider_key", "stale-account-key"),
                    ("provider_endpoint", "http://127.0.0.1:8080/v1"),
                    ("provider_endpoint_key", "stale-endpoint-key"),
                    ("manager_model", "stale-manager-model"),
                    ("worker_model", "stale-worker-model"),
                ] {
                    store.set_kv(key, value).await.unwrap();
                }

                let openrouter = ProviderChoice::OpenRouter {
                    key: "sk-or-v1-abc".to_string(),
                };
                apply_provider_choice(&openrouter).await.unwrap();
                assert_eq!(
                    store.get_kv("provider_key").await.unwrap().as_deref(),
                    Some("sk-or-v1-abc")
                );
                assert_eq!(store.get_kv("provider_endpoint").await.unwrap(), None);
                assert_eq!(
                    store.get_kv("provider_endpoint_key").await.unwrap(),
                    None,
                    "OpenRouter's own stores no custom-endpoint credential"
                );
                for (slot, default) in [
                    ("manager_model", crate::config::DEFAULT_MANAGER_MODEL),
                    ("worker_model", crate::config::DEFAULT_WORKER_MODEL),
                ] {
                    assert_eq!(
                        store.get_kv(slot).await.unwrap().as_deref(),
                        Some(default),
                        "OpenRouter keeps the product's default model"
                    );
                }

                for (deepseek, model) in
                    [(true, OPENCODE_DEEPSEEK_MODEL), (false, OPENCODE_GLM_MODEL)]
                {
                    let opencode = ProviderChoice::OpenCode {
                        key: "oc-key".to_string(),
                        deepseek,
                    };
                    apply_provider_choice(&opencode).await.unwrap();
                    assert_eq!(
                        store.get_kv("provider_endpoint").await.unwrap().as_deref(),
                        Some(OPENCODE_ENDPOINT),
                        "deepseek = {deepseek}"
                    );
                    assert_eq!(
                        store
                            .get_kv("provider_endpoint_key")
                            .await
                            .unwrap()
                            .as_deref(),
                        Some("oc-key")
                    );
                    for slot in ["manager_model", "worker_model"] {
                        assert_eq!(
                            store.get_kv(slot).await.unwrap().as_deref(),
                            Some(model),
                            "deepseek = {deepseek}"
                        );
                    }
                    assert_eq!(
                        store.get_kv("provider_key").await.unwrap().as_deref(),
                        Some("sk-or-v1-abc"),
                        "the account key row is left alone off OpenRouter's own"
                    );
                }

                let custom = ProviderChoice::Custom {
                    endpoint: "http://127.0.0.1:8080/v1".to_string(),
                    key: String::new(),
                    model: "qwen3.8-27b".to_string(),
                };
                apply_provider_choice(&custom).await.unwrap();
                assert_eq!(
                    store.get_kv("provider_endpoint").await.unwrap().as_deref(),
                    Some("http://127.0.0.1:8080/v1")
                );
                assert_eq!(
                    store.get_kv("provider_endpoint_key").await.unwrap(),
                    None,
                    "a keyless endpoint stores no credential"
                );
                for slot in ["manager_model", "worker_model"] {
                    assert_eq!(
                        store.get_kv(slot).await.unwrap().as_deref(),
                        Some("qwen3.8-27b")
                    );
                }
            },
        )
        .await;
    }
}
