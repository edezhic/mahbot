//! Provider subsystem for model inference backends; only OpenAI-compatible providers exist, and the
//! outer retry orchestration is [`crate::retry`].
//!
//! [`chat_scoped`] is the single outbound chat boundary: every retry loop goes through it, so it is
//! also where provider availability is learned — a provider-side failure starts that provider's
//! outage clock and a success clears it ([`selection`]). Which provider a call goes to is decided
//! by [`selection`] too: the product owns the per-slot, per-model priority list and holds one
//! provider per conversation instead of handing the router an ordered preference to walk.

pub(crate) mod compatible;
pub(crate) mod error_class;
pub(crate) mod reasoning;
pub(crate) mod selection;

pub(crate) use reasoning::plaintext_for_display;

use crate::config::{CONFIG, normalize_endpoint_url, trimmed_or_none};
use crate::util::UnwrapPoison;
use crate::{ChatRequest, ChatResponse, Provider};

#[cfg(test)]
use crate::ChatMessage;

#[cfg(test)]
pub(crate) fn test_request(
    messages: Vec<ChatMessage>,
    tools: Option<Vec<crate::ToolSpec>>,
) -> ChatRequest {
    ChatRequest {
        messages,
        tools,
        model: "test".to_string(),
        slot: crate::config::ModelSlot::Worker,
        max_tokens: None,
        reasoning_effort: None,
        provider: None,
        meta: None,
    }
}

use std::sync::{Arc, RwLock};

use crate::retry::{FailureClass, RetryFailureRecord};
use compatible::OpenAiCompatibleProvider;

#[derive(Debug)]
pub(crate) struct ScopedCallError {
    pub inner: anyhow::Error,
    pub record: RetryFailureRecord,
    pub class: FailureClass,
}

impl ScopedCallError {
    #[must_use]
    pub(crate) fn new(
        inner: anyhow::Error,
        record: RetryFailureRecord,
        class: FailureClass,
    ) -> Self {
        Self {
            inner,
            record,
            class,
        }
    }
}

impl std::fmt::Display for ScopedCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.inner)
    }
}

impl std::error::Error for ScopedCallError {}

/// Terminal reasons keep their identity so the trail says why a request was abandoned; the router's
/// no-provider answer ([`FailureClass::Unavailable`]) is treated like [`FailureClass::Transport`]
/// by every predicate. A truncated response envelope refines to
/// [`FailureClass::TruncatedEnvelope`].
#[must_use]
pub(crate) fn failure_class(class: error_class::ErrorClass, truncated: bool) -> FailureClass {
    match class {
        error_class::ErrorClass::InvalidRequest => FailureClass::InvalidRequest,
        error_class::ErrorClass::ContentRejection => FailureClass::ContentRejection,
        error_class::ErrorClass::Guardrail => FailureClass::Guardrail,
        error_class::ErrorClass::Unavailable => FailureClass::Unavailable,
        error_class::ErrorClass::Retryable if truncated => FailureClass::TruncatedEnvelope,
        error_class::ErrorClass::Retryable => FailureClass::Transport,
    }
}

pub(crate) fn ensure_chat_completions_url(url: &str) -> String {
    format!("{}/chat/completions", normalize_endpoint_url(url))
}

/// The complement of [`ensure_chat_completions_url`]: it undoes the `/chat/completions` addition so
/// a sibling API path can be appended — image generation uses the dedicated `/images` API and video
/// generation the async `/videos` API, both under the same base. Normalization and edge-case
/// behaviour: see [`crate::config::normalize_endpoint_url`].
pub(crate) fn ensure_base_url(url: &str) -> String {
    normalize_endpoint_url(url)
}

/// One-entry pin for `order`, so the router is never handed a list to walk; `None` for an empty
/// slug. `allow_fallbacks` is explicitly `false`: a pinned provider that cannot serve the call is a
/// failure the retry layer handles, not a silent re-route.
pub(crate) fn provider_routing_json(provider: &str) -> Option<serde_json::Value> {
    let provider = provider.trim();
    if provider.is_empty() {
        return None;
    }
    Some(serde_json::json!({
        "order": [provider],
        "allow_fallbacks": false,
    }))
}

/// The same pin as [`provider_routing_json`], as the `/videos` API's exclusive `only` allow-list
/// (that API has no `allow_fallbacks`), so a refusal is reported rather than silently re-routed.
pub(crate) fn media_provider_json(provider: &str) -> Option<serde_json::Value> {
    let provider = provider.trim();
    if provider.is_empty() {
        return None;
    }
    Some(serde_json::json!({ "only": [provider] }))
}

/// `Arc` so the lock is dropped before awaiting; recreated when config changes at runtime.
static PROVIDER: RwLock<Option<Arc<dyn Provider>>> = RwLock::new(None);

/// A test build must never open a socket to a provider endpoint, and nothing in a test observes a
/// pre-warmed pool.
const WARMUP_ENABLED: bool = !cfg!(test);

fn spawn_warmup(provider: Arc<dyn Provider>, config: &crate::config::ConfigData) {
    if !WARMUP_ENABLED {
        return;
    }
    let endpoint_str = crate::config::effective_chat_endpoint(config);
    tokio::spawn(async move {
        if let Err(e) = provider.warmup().await {
            tracing::warn!(endpoint = %endpoint_str, "Provider warmup failed (non-fatal): {e}");
        }
    });
}

/// Synchronous, no I/O; both the boot path ([`init_global`]) and the config-save path
/// ([`recreate_all`]) build the singleton here.
fn build_provider(config: &crate::config::ConfigData) -> Arc<dyn Provider> {
    // A persisted custom endpoint uses its own key; the OpenRouter key is never sent to it.
    let endpoint = crate::config::effective_chat_endpoint(config);
    let credential = crate::config::chat_credential(config);
    create_provider(credential.as_deref(), &endpoint).into()
}

/// Non-blocking by design: the global is swapped in BEFORE the warmup round-trip, so boot never
/// waits on an endpoint that may be blackholed for minutes, and `chat_scoped` never observes an
/// unset [`PROVIDER`]. The local speech recogniser is not initialized here either — it loads on
/// first use.
pub fn init_global() -> anyhow::Result<()> {
    let config = CONFIG.snapshot();
    let provider = build_provider(&config);

    *PROVIDER.write().unwrap_poison() = Some(provider.clone());

    spawn_warmup(provider, &config);

    Ok(())
}

/// Probe a provider from a config snapshot without swapping the global.
///
/// Best-effort reachability: the persist path warns on failure instead of rejecting the save, so a
/// self-hosted endpoint can be configured before it is reachable.
pub(crate) async fn warmup_provider_from_config(
    config: &crate::config::ConfigData,
) -> anyhow::Result<()> {
    // The effective endpoint (a persisted custom value is honored) and the credential it would use.
    let endpoint = crate::config::effective_chat_endpoint(config);
    let credential = crate::config::chat_credential(config);
    let provider = create_provider(credential.as_deref(), &endpoint);
    provider.warmup().await?;
    Ok(())
}

/// Recreate the provider singleton after a GUI config save, so key, endpoint and model changes take
/// effect without a restart.
///
/// The runtime MUST switch to the newly saved endpoint even when it is unreachable, so the swap
/// happens BEFORE the warmup, which then runs as a non-fatal background task (mirroring
/// [`init_global`]) unless `background_warmup` is false.
///
/// `background_warmup`: the endpoint persist arm warms up in the foreground to surface the
/// custom-endpoint warning, so it passes `false` to avoid a duplicate call; the key arm passes
/// `true` for a saved value and `false` for a clear, which has no credential to warm.
pub(crate) fn recreate_all(config: &crate::config::ConfigData, background_warmup: bool) {
    let provider = build_provider(config);

    *PROVIDER.write().unwrap_poison() = Some(provider.clone());
    tracing::info!("Provider singleton recreated");

    if background_warmup {
        // The new endpoint may be unreachable right now (a self-hosted server not yet up); retries
        // happen at request time and the saved value stands regardless.
        spawn_warmup(provider, config);
    }
}

/// Single-attempt scoped chat for the outer retry loops ([`crate::retry`]): provider-internal
/// retries are suppressed and idle-timeout semantics apply. Availability is learned here, from our
/// own calls.
pub(crate) async fn chat_scoped(request: ChatRequest) -> Result<ChatResponse, ScopedCallError> {
    let provider = PROVIDER
        .read()
        .unwrap_poison()
        .clone()
        .expect("PROVIDER not initialized");
    let pinned = request.provider.clone();
    let model = request.model.clone();
    let meta = request.meta.clone();
    let result = provider.chat_scoped(request).await;
    if let Some(pinned) = pinned {
        match &result {
            Ok(_) => selection::note_success(&model, &pinned),
            Err(e) if e.class.provider_unavailable() => selection::note_failure(&model, &pinned),
            Err(_) => {}
        }
    }
    // Every successful provider response counts on its own, even when the caller later rejects or
    // retries it — and before any caller-side timeout can cancel the accounting write.
    if let (Ok(response), Some(meta)) = (&result, meta.as_ref()) {
        crate::usage::record_llm(&model, meta, response.usage.as_ref()).await;
    }
    result
}

#[cfg(test)]
pub(crate) fn swap_provider_for_test(provider: Arc<dyn Provider>) -> Option<Arc<dyn Provider>> {
    let mut guard = PROVIDER.write().unwrap_poison();
    let previous = guard.clone();
    *guard = Some(provider);
    previous
}

#[cfg(test)]
pub(crate) fn restore_provider_for_test(previous: Option<Arc<dyn Provider>>) {
    *PROVIDER.write().unwrap_poison() = previous;
}

/// Restore ONLY if the current provider is still the one this guard installed: a concurrent test
/// may have swapped a newer fake in, and clobbering it would unset the provider under that test
/// (the intermittent "PROVIDER not initialized" panic).
#[cfg(test)]
pub(crate) fn restore_provider_for_test_if(
    installed: &Arc<dyn Provider>,
    previous: Option<Arc<dyn Provider>>,
) {
    let mut guard = PROVIDER.write().unwrap_poison();
    if guard
        .as_ref()
        .is_some_and(|cur| Arc::ptr_eq(cur, installed))
    {
        *guard = previous;
    }
}

#[cfg(test)]
pub(crate) fn snapshot_provider_for_test() -> Option<Arc<dyn Provider>> {
    PROVIDER.read().unwrap_poison().clone()
}

/// Identity headers (`X-Title`, `HTTP-Referrer`) are sent unconditionally (most providers ignore
/// them). The display name follows the endpoint — "Custom endpoint" off the default — so
/// custom-endpoint errors never falsely say "OpenRouter".
pub(crate) fn create_provider(api_key: Option<&str>, endpoint: &str) -> Box<dyn Provider> {
    let key_owned = api_key.and_then(trimmed_or_none);
    let resolved_key = key_owned.as_deref();
    let base_url = trimmed_or_none(endpoint)
        .unwrap_or_else(|| crate::config::DEFAULT_PROVIDER_ENDPOINT.to_string());

    let mut headers = std::collections::HashMap::new();
    headers.insert("X-Title".to_string(), "MahBot".to_string());
    headers.insert(
        "HTTP-Referrer".to_string(),
        "https://github.com/edezhic/mahbot".to_string(),
    );
    let name = if crate::config::is_default_endpoint(&base_url) {
        "OpenRouter"
    } else {
        "Custom endpoint"
    };
    let base = OpenAiCompatibleProvider::new(name, base_url.as_str(), resolved_key)
        .with_extra_headers(headers);

    Box::new(base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    #[serial_test::serial(provider)] // serializes the process-global fake provider (PROVIDER)
    async fn availability_is_learned_from_our_own_calls() {
        use crate::providers::selection;

        let model = "providers/availability";
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .err(crate::retry::FailureClass::Transport, "connection reset")
                .ok("served")
                .err(crate::retry::FailureClass::Parse, "unparsable answer"),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let request = || ChatRequest {
            model: model.to_string(),
            provider: Some("pinned".to_string()),
            ..test_request(vec![ChatMessage::user("hi")], None)
        };

        assert!(chat_scoped(request()).await.is_err());
        assert!(
            selection::is_failing(model, "pinned"),
            "a provider-side failure starts the clock"
        );

        assert!(chat_scoped(request()).await.is_ok());
        assert!(
            !selection::is_failing(model, "pinned"),
            "a success clears the clock"
        );

        assert!(chat_scoped(request()).await.is_err());
        assert!(
            !selection::is_failing(model, "pinned"),
            "an unparsable answer is the model's fault, not the provider's"
        );
    }

    /// Every successful provider response with usage is accounted; a failed attempt is not.
    #[tokio::test]
    #[serial_test::serial(provider, log_surface)]
    async fn a_successful_response_is_accounted_while_a_failure_is_not() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        let model = "providers/accounting";
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .err(crate::retry::FailureClass::Transport, "reset")
                .ok_with_usage("served", 11, 7),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let request = || ChatRequest {
            model: model.to_string(),
            meta: Some(crate::ChatRequestMeta {
                purpose: "agent",
                agent_id: "usage-provider-test".to_string(),
                role: "assistant".to_string(),
                usage_role: None,
                usage_user: "guest".to_string(),
                workspace: "ws".to_string(),
                ticket_id: None,
            }),
            ..test_request(vec![ChatMessage::user("hi")], None)
        };

        assert!(chat_scoped(request()).await.is_err());
        let count = |store: crate::logs::LogStore| async move {
            store
                .conn
                .query(
                    "SELECT COUNT(*) FROM usage_daily WHERE model = ?1",
                    crate::db::params![model],
                )
                .await
                .unwrap()[0]
                .get::<i64>(0)
                .unwrap()
        };
        assert_eq!(
            count(store.clone()).await,
            0,
            "a failed attempt is not counted"
        );

        assert!(chat_scoped(request()).await.is_ok());
        let rows = store
            .conn
            .query(
                "SELECT role, user_name, input_tokens, output_tokens FROM usage_daily \
                 WHERE model = ?1",
                crate::db::params![model],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<String>(0).unwrap(), "assistant");
        assert_eq!(rows[0].get::<String>(1).unwrap(), "guest");
        assert_eq!(rows[0].get::<i64>(2).unwrap(), 11);
        assert_eq!(rows[0].get::<i64>(3).unwrap(), 7);
    }
}
