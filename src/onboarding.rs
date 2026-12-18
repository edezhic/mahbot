//! Onboarding: the provider picker's choices and the Assistant kickoff that follows them.
//!
//! [`apply_provider_choice`] settles a confirmed choice; [`kickoff_onboarding`] persists `Finished`
//! and routes one "hi mah bot" message through the pipeline, whose session gets the guide over the
//! pending-guide bridge.
//!
//! The terminal setup closes the state through [`finish_onboarding`] with no greeting.

use crate::config::CONFIG_KEY_ONBOARDING_STATE;
use crate::config::OnboardingState;
use std::sync::atomic::{AtomicBool, Ordering};

/// CAS guard: one `kickoff_onboarding` per process, reset on a persist failure; the persisted
/// `Finished` is the durable guard.
static KICKOFF_FIRED: AtomicBool = AtomicBool::new(false);

/// Bridge over the greeting race: `Finished` is persisted before the pipeline builds the greeting
/// session, so the guide rides this flag into the next admin Assistant session.
static GREETING_GUIDE_PENDING: AtomicBool = AtomicBool::new(false);

/// Arm the bridge (see [`GREETING_GUIDE_PENDING`]).
pub fn mark_greeting_guide_pending() {
    GREETING_GUIDE_PENDING.store(true, Ordering::SeqCst);
}

/// Consume it; true exactly once per kickoff.
pub fn take_greeting_guide_pending() -> bool {
    GREETING_GUIDE_PENDING.swap(false, Ordering::SeqCst)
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

/// Second step: with the state `Init` and a provider configured, persist `Finished` and auto-send
/// one "hi mah bot" message through the GUI pipeline. One-shot: the `== Init` gate plus the
/// `KICKOFF_FIRED` CAS make a re-trigger impossible.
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
    // One attempt per process; reset on a persist failure so a later attempt retries.
    if KICKOFF_FIRED.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    // Persist `Finished` first: on failure nothing was sent and the CAS is reset; on success the
    // durable guard precedes any side effect.
    if let Err(e) = finish_onboarding().await {
        KICKOFF_FIRED.store(false, Ordering::SeqCst);
        return Err(e);
    }
    // The greeting session is built hops later, so arm the bridge now to reach it.
    mark_greeting_guide_pending();
    let mut msg = crate::channels::ChannelMessage::new(user_name, "gui", "hi mah bot");
    msg.reply_target = user_name.to_string();
    msg.workspace = crate::users::personal_workspace_name(user_name);
    if let Err(e) = crate::channels::inbound::accept(&mut msg).await {
        tracing::warn!(%e, "kickoff: could not record the greeting message");
    }
    if let Some(tx) = crate::GUI_MESSAGE_TX.get()
        && let Err(e) = tx.send(msg)
    {
        // Best-effort: the next admin Assistant session gets the guide instead.
        tracing::error!("kickoff: failed to send 'hi mah bot' via GUI_MESSAGE_TX: {e}");
    }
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
