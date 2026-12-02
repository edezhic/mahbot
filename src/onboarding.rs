//! Onboarding: the provider picker's choices and the Assistant kickoff that follows them.
//!
//! The desktop app opens on the provider picker (`crate::gui::provider_picker`) while no LLM
//! provider is configured; [`apply_provider_choice`] is what a confirmed choice settles — the
//! endpoint, its credential and both chat model slots — and it closes the flow's first step. The
//! second step fires once a provider is configured and the onboarding state is `Init` for an
//! admin: [`kickoff_onboarding`] persists `OnboardingState::Finished` and routes a single real
//! "hi mah bot" user message through the normal pipeline. The Assistant drives onboarding from
//! there; the guide reaches the greeting session through the pending-guide bridge, not the
//! onboarding state.
//!
//! The state has two writers, and only the closing half is shared: the desktop kickoff and the
//! terminal setup (`crate::setup`), which closes the flow through [`finish_onboarding`] and sends
//! no greeting — nothing is listening in a window it never opened.

use crate::config::CONFIG_KEY_ONBOARDING_STATE;
use crate::config::OnboardingState;
use std::sync::atomic::{AtomicBool, Ordering};

/// Process-local CAS guard ensuring only one `kickoff_onboarding` attempt is in flight per process;
/// reset on a persist failure so a later attempt can retry. The persisted `Finished` state is the
/// durable guard across restarts.
static KICKOFF_FIRED: AtomicBool = AtomicBool::new(false);

/// Bridge over the greeting race: `kickoff_onboarding` persists `Finished` BEFORE the async
/// pipeline builds the session that handles the greeting (the greeting crosses many channel hops;
/// the persist is one fast `config_kv` upsert), so `build_context_messages` cannot rely on
/// `onboarding_stage() != Finished` alone to inject the guide. The kickoff arms this flag; the
/// first Assistant session built for the admin afterwards consumes it — in practice the greeting
/// session. If the greeting send fails, the next admin Assistant session receives the guide
/// instead.
static GREETING_GUIDE_PENDING: AtomicBool = AtomicBool::new(false);

/// Arm the pending-guide bridge (see [`GREETING_GUIDE_PENDING`]).
pub fn mark_greeting_guide_pending() {
    GREETING_GUIDE_PENDING.store(true, Ordering::SeqCst);
}

/// Consume the pending-guide bridge; true exactly once per kickoff.
pub fn take_greeting_guide_pending() -> bool {
    GREETING_GUIDE_PENDING.swap(false, Ordering::SeqCst)
}

/// The three providers the picker offers, with the values that choice settles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderChoice {
    /// OpenRouter itself: its account key, the default endpoint and the product's default chat
    /// model in both slots.
    OpenRouter { key: String },
    /// OpenCode's inference API: the key is that endpoint's own credential, and the two models are
    /// the plan's chat models. `deepseek` picks DeepSeek (the console's global region must be on)
    /// over GLM, which needs no extra account setup.
    OpenCode { key: String, deepseek: bool },
    /// Any OpenAI-compatible endpoint: the URL, its optional key (keyless local servers are a
    /// supported install) and the model both slots take.
    Custom {
        endpoint: String,
        key: String,
        model: String,
    },
}

/// OpenCode's OpenAI-compatible chat base — the pay-as-you-go plan's. The product appends
/// `/chat/completions` to whatever is stored, so the base carries the `/openai/v1` path; the bare
/// service root (`https://opencode.ai/inference`) answers 404. The Go plan has its own base
/// (`.../inference/go/openai/v1`) and its own key type, and is not what the picker targets.
const OPENCODE_ENDPOINT: &str = "https://opencode.ai/inference/openai/v1";

/// OpenCode's chat models: DeepSeek is served only with the console's global region switched on;
/// GLM needs no extra account setup.
const OPENCODE_DEEPSEEK_MODEL: &str = "deepseek-v4.1-flash";
const OPENCODE_GLM_MODEL: &str = "glm-5.3-flash";

/// Store a confirmed picker choice: the endpoint, its credential and both chat model slots, all
/// or nothing ([`crate::config::persist_provider_choice`]). The provider is usable immediately —
/// its warmup runs in the background.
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

/// Close the desktop onboarding flow: persist [`OnboardingState::Finished`] and nothing else. The
/// greeting and the pending guide belong to [`kickoff_onboarding`]; the terminal setup has no
/// window to greet in, so it calls this alone.
pub async fn finish_onboarding() -> anyhow::Result<()> {
    crate::config::persist_settled_string_field(
        CONFIG_KEY_ONBOARDING_STATE,
        OnboardingState::Finished.as_str(),
    )
    .await?;
    Ok(())
}

/// The second onboarding step: if the onboarding state is `Init` and a provider is configured,
/// persist `OnboardingState::Finished` and auto-send a single real "hi mah bot" user message
/// through the normal GUI pipeline. No-op when the state is not `Init`, no provider is configured, or the user
/// is not an admin. Onboarding is strictly one-shot: the `== Init` gate plus the `KICKOFF_FIRED`
/// CAS make a re-trigger impossible, even after a provider reconnection or a second workspace — the
/// state only moves `Init` → `Finished`. A guest never triggers onboarding: the `is_admin` gate
/// fails closed. This is the desktop route, and the greeting is its own: the terminal setup command
/// closes the same state through [`finish_onboarding`] without one.
pub async fn kickoff_onboarding(user_name: &str) -> anyhow::Result<()> {
    if crate::config::CONFIG.onboarding_stage() != OnboardingState::Init {
        return Ok(());
    }
    if !crate::config::provider_configured() {
        return Ok(());
    }
    // The onboarding flow is admin-only: bail before touching the global state when the
    // triggering user is not an admin (fails closed), so a guest account added by the
    // assistant or the command line can never consume the onboarding state or emit the
    // auto-message.
    if !crate::users::is_admin(user_name).await {
        return Ok(());
    }
    // Compare-and-set: one kickoff attempt per process; reset below on a persist failure so a later
    // attempt retries.
    if KICKOFF_FIRED.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    // Persist `Finished` FIRST: if it fails, nothing has been sent and the
    // CAS is reset, so the next kickoff attempt (the Home path re-fires it on
    // a later HistoryLoaded render) retries cleanly — no duplicate greeting
    // is possible. On success the durable one-shot guard is in place before
    // any side effect.
    if let Err(e) = finish_onboarding().await {
        KICKOFF_FIRED.store(false, Ordering::SeqCst);
        return Err(e);
    }
    // The greeting session is built only after several async hops, by which
    // time the `Finished` write above is long since visible — arm the pending
    // bridge so `Session::build_context_messages` still injects the onboarding
    // guide into exactly that session.
    mark_greeting_guide_pending();
    let mut msg = crate::channels::ChannelMessage::new(user_name, "gui", "hi mah bot");
    msg.reply_target = user_name.to_string();
    msg.workspace = crate::users::personal_workspace_name(user_name);
    if let Some(tx) = crate::GUI_MESSAGE_TX.get()
        && let Err(e) = tx.send(msg)
    {
        // Best-effort: the onboarding state is already `Finished`, so a later
        // kickoff cannot re-send; the next admin Assistant session simply
        // receives the guide instead.
        tracing::error!("kickoff: failed to send 'hi mah bot' via GUI_MESSAGE_TX: {e}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each choice stores exactly the rows the picker promises: OpenRouter's own endpoint and
    /// default model with the account key; OpenCode's OpenAI-compatible base with its own key and
    /// the model the checkbox names; a custom endpoint with its optional key and the model the
    /// person typed. The account key row is left alone off OpenRouter's own rather than erased.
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
                // trivially true on a clean store.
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

    /// The OpenCode base is the one the product's own URL builder completes: the service root the
    /// vendor calls the plan's base answers 404 once `/chat/completions` is appended, so the stored
    /// value must already carry `/openai/v1`.
    #[test]
    fn the_opencode_base_is_the_one_the_product_completes() {
        assert_eq!(
            crate::providers::ensure_chat_completions_url(OPENCODE_ENDPOINT),
            "https://opencode.ai/inference/openai/v1/chat/completions"
        );
    }
}
