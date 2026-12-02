//! Provider subsystem for model inference backends.
//!
//! This module implements the factory pattern for AI model providers. Each provider
//! implements the [`Provider`] trait. Currently only OpenAI-compatible providers
//! are supported; the outer retry orchestration lives in [`crate::retry`].
//!
//! [`chat_scoped`] is the single outbound chat boundary: every retry loop goes through it, so it is
//! also where provider availability is learned — a provider-side failure starts that provider's
//! outage clock and a success clears it ([`selection`]). Which provider a call goes to is decided
//! by [`selection`] too: the product owns the per-model priority list and holds one provider per
//! conversation instead of handing the router an ordered preference to walk.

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

/// Helper for tests that constructs a `ChatRequest` with sensible defaults.
/// Callers override specific fields via struct update syntax: ```ignore
/// let req = ChatRequest { model: "test-model".into(), ..test_request(messages, None) }; ```
#[cfg(test)]
pub(crate) fn test_request(
    messages: Vec<ChatMessage>,
    tools: Option<Vec<crate::ToolSpec>>,
) -> ChatRequest {
    ChatRequest {
        messages,
        tools,
        model: "test".to_string(),
        max_tokens: None,
        reasoning_effort: None,
        provider: None,
        meta: None,
    }
}

use std::sync::{Arc, RwLock};

use crate::retry::{FailureClass, RetryFailureRecord};
use compatible::OpenAiCompatibleProvider;

/// Error from a scoped (single-attempt) provider call.
///
/// Carries the underlying error, a granular [`FailureClass`], and the
/// per-attempt diagnostics [`RetryFailureRecord`] so the outer retry loop can
/// classify and build human-readable failure trails without re-stringifying.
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

/// Map a provider [`ErrorClass`] to a granular [`FailureClass`]. The terminal reasons keep their
/// identity (`invalid_request` / `content_rejection` / `guardrail`) so the failure trail says why a
/// request was abandoned instead of collapsing every refusal into one label; the router's
/// no-provider answer keeps its own [`FailureClass::Unavailable`], which labels that trail — every
/// predicate ([`FailureClass::provider_unavailable`], `is_retryable`, `is_deterministic`) treats it
/// exactly like [`FailureClass::Transport`]. Retryable errors refine to
/// [`FailureClass::TruncatedEnvelope`] when the response envelope was truncated mid-read (the
/// defect class this hardening targets), and stay [`FailureClass::Transport`] otherwise — overload
/// and timeouts included.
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

/// Ensure a base URL includes the `/chat/completions` path segment.
/// Normalization and edge-case behavior: see
/// [`crate::config::normalize_endpoint_url`].
pub(crate) fn ensure_chat_completions_url(url: &str) -> String {
    format!("{}/chat/completions", normalize_endpoint_url(url))
}

/// Strip the `/chat/completions` suffix from an endpoint URL to obtain the API base URL.
///
/// This is the complement of [`ensure_chat_completions_url`] — it undoes the addition
/// of `/chat/completions` so that sibling API paths (e.g. `/images` or `/videos`)
/// can be appended. Image generation uses the dedicated `/images` Image API while
/// video generation uses the async `/videos` API, both under the same API base.
///
/// Normalization and edge-case behavior: see [`crate::config::normalize_endpoint_url`].
pub(crate) fn ensure_base_url(url: &str) -> String {
    normalize_endpoint_url(url)
}

/// Build a `provider` routing JSON value for an OpenAI-compatible request — chat completions and
/// the `/images` API, both of which take `order` with `allow_fallbacks`.
///
/// The product pins exactly one provider — one entry of the model's priority list (see
/// [`selection`]) — so the router is never handed a list to walk. Returns `None` for an
/// empty/whitespace-only slug, so callers can skip inserting the routing block entirely
/// (matching the behaviour of the OpenAI-compatible request builder).
///
/// Fallbacks are explicitly pinned to `false` in the emitted JSON — the Allow Fallbacks
/// option was removed from the settings and the runtime: a pinned provider that cannot serve
/// the call is a failure the retry layer handles, not a silent re-route.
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

/// The `provider` block of a media call: the same one-entry pin as
/// [`provider_routing_json`], expressed as the `/videos` API's allow-list. That API documents
/// `order`, `only` and `ignore` and no `allow_fallbacks`, and `only` is what makes the pin
/// exclusive there — every provider outside the list is excluded, so a refusal is a failure the
/// caller reports rather than a silent re-route. Returns `None` for an empty slug.
pub(crate) fn media_provider_json(provider: &str) -> Option<serde_json::Value> {
    let provider = provider.trim();
    if provider.is_empty() {
        return None;
    }
    Some(serde_json::json!({ "only": [provider] }))
}

// Global singletons (recreatable via RwLock)

/// Global provider instance. Recreatable when config changes at runtime.
/// Wrapped in `Arc` so we can clone-and-drop the lock before awaiting.
static PROVIDER: RwLock<Option<Arc<dyn Provider>>> = RwLock::new(None);

/// Whether the detached warm-up runs in this build. A test build must never open a socket to a
/// provider endpoint, and nothing in a test observes a pre-warmed pool; the product keeps it.
const WARMUP_ENABLED: bool = !cfg!(test);

/// Spawn a non-fatal background provider warmup.
///
/// The provider is Arc-cloned so the task outlives the caller; the endpoint
/// string is captured for the failure log. The endpoint is the effective
/// chat endpoint — a persisted custom value is honored.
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

/// Build the provider from config (synchronous, no I/O).
///
/// Extracted from the shared setup logic so both the boot path ([`init_global`])
/// and the config-save path ([`recreate_all`]) construct the singleton once
/// and differ only in warmup handling.
fn build_provider(config: &crate::config::ConfigData) -> Arc<dyn Provider> {
    // The effective endpoint + credential come from config: a custom
    // chat-completions endpoint when one is persisted, else the
    // default OpenRouter endpoint + OpenRouter key. The custom endpoint's own
    // key (if any) is used only for the custom endpoint — never the OpenRouter key.
    let endpoint = crate::config::effective_chat_endpoint(config);
    let credential = crate::config::chat_credential(config);
    create_provider(credential.as_deref(), Some(&endpoint)).into()
}

/// Initialize the global provider singleton from CONFIG.
///
/// Non-blocking by design: the global is swapped in
/// BEFORE the warmup HTTP round-trip so boot never waits on it (worst case the
/// endpoint is blackholed for minutes — a failure is non-fatal, retries happen
/// at request time). The warmup runs as a detached background task and only
/// pre-warms the connection pool; `chat_scoped` must never observe an unset
/// [`PROVIDER`], hence the swap-before-warmup ordering.
///
/// The local speech recogniser is not initialized here either: the model is
/// loaded on first use — the voice stack's own demand
/// ([`crate::speech::spawn_listening_init`]) or the first transcription, which
/// waits for that load — so boot never preloads it.
pub fn init_global() -> anyhow::Result<()> {
    let config = CONFIG.snapshot();
    let provider = build_provider(&config);

    // Swap the global now — warmup is a pool pre-warm, not a readiness gate.
    *PROVIDER.write().unwrap_poison() = Some(provider.clone());

    // Background warmup (non-fatal).
    spawn_warmup(provider, &config);

    Ok(())
}

/// Warm up a provider from a config snapshot without swapping the global.
///
/// Returns `Ok(())` if the new API key, endpoint, and models are valid
/// (the provider responds to a warmup request). Does **not** modify the
/// global `PROVIDER`.
///
/// Best-effort reachability probe: the persist path
/// ([`crate::config::persist_settled_string_field`]) warns on failure
/// instead of rejecting the save, so a self-hosted endpoint can be
/// configured before it is reachable.
pub(crate) async fn warmup_provider_from_config(
    config: &crate::config::ConfigData,
) -> anyhow::Result<()> {
    // Warm up against the effective endpoint — a persisted custom value is
    // honored — with the credential that endpoint would use.
    let endpoint = crate::config::effective_chat_endpoint(config);
    let credential = crate::config::chat_credential(config);
    let provider = create_provider(credential.as_deref(), Some(&endpoint));
    provider.warmup().await?;
    Ok(())
}

/// Recreate the provider singleton from the given config.
///
/// Called after a GUI-driven config save to make provider key/endpoint/model
/// changes take effect without restart.
///
/// The runtime MUST switch to the newly saved endpoint even when it is
/// unreachable: the singleton is swapped in BEFORE the
/// warmup, which then runs as a non-fatal background task (mirroring
/// [`init_global`]) unless `background_warmup` is false. A failed warmup
/// never leaves the old provider live — only structural validation and DB
/// writes can fail a save now, so this function cannot fail and returns `()`.
///
/// `background_warmup`: the provider-endpoint persist arm performs its own
/// foreground warmup to surface the custom-endpoint warning (or deliberately skips
/// it when reverting to the default), so it passes `false` to avoid a
/// duplicate network call; the provider-key persist arm passes `true` for a saved
/// value so the new credential's pool is pre-warmed, and `false` for a clear,
/// which has no credential to warm.
///
/// The local speech recogniser is deliberately not touched here: the model loads on
/// first use (a voice message, the composer's microphone, or the voice stack's demand
/// to listen), and a save that turns the setting on has its own load in the Settings
/// toggle.
pub(crate) fn recreate_all(config: &crate::config::ConfigData, background_warmup: bool) {
    let provider = build_provider(config);

    // Config-save path: swap the global FIRST so the runtime switches to the
    // new endpoint even when it is unreachable. The warmup is
    // then a non-fatal background pool pre-warm, exactly like boot.
    *PROVIDER.write().unwrap_poison() = Some(provider.clone());
    tracing::info!("Provider singleton recreated");

    if background_warmup {
        // The new provider may be unreachable right now (self-hosted endpoint
        // configured before its server is up) — retries happen at request
        // time, and the saved value stands regardless.
        spawn_warmup(provider, config);
    }
}

/// Single-attempt scoped chat for the outer retry loops (see [`crate::retry`]).
///
/// Suppresses provider-internal retries (the outer loop is the single retry authority) and applies
/// idle-timeout semantics. See [`Provider::chat_scoped`]; availability is learned here
/// (see [`selection`]).
pub(crate) async fn chat_scoped(request: ChatRequest) -> Result<ChatResponse, ScopedCallError> {
    let provider = PROVIDER
        .read()
        .unwrap_poison()
        .clone()
        .expect("PROVIDER not initialized");
    let pinned = request.provider.clone();
    let model = request.model.clone();
    let result = provider.chat_scoped(request).await;
    if let Some(pinned) = pinned {
        match &result {
            Ok(_) => selection::note_success(&model, &pinned),
            Err(e) if e.class.provider_unavailable() => selection::note_failure(&model, &pinned),
            Err(_) => {}
        }
    }
    result
}

/// Swap the global provider for tests, returning the previous value so the
/// caller can restore it (see `util::test::install_fake_provider`'s RAII
/// guard). Test doubles override [`Provider::chat_scoped`] to control failure
/// classes and request bytes without touching the network.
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

/// Restore the previous global provider ONLY if the current provider is still
/// the one this guard installed.
///
/// A concurrent test may have swapped a newer fake in over ours; clobbering it
/// back to a stale `previous` would unset the provider under that test (the
/// intermittent "PROVIDER not initialized" panic). If a newer provider is
/// present, this guard's restore is a no-op — the newer guard owns the slot.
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

/// Snapshot the current global provider for later restore (test isolation
/// — the persist path rebuilds the singleton; pairs with
/// [`restore_provider_for_test`]).
#[cfg(test)]
pub(crate) fn snapshot_provider_for_test() -> Option<Arc<dyn Provider>> {
    PROVIDER.read().unwrap_poison().clone()
}

/// Create a resilient OpenAI-compatible provider from flat config.
///
/// Identity headers (`X-Title`, `HTTP-Referrer`) are sent unconditionally
/// (most providers ignore them harmlessly). Upstream-provider attribution
/// needs no request-side opt-in: OpenRouter's top-level `provider` response
/// field — undocumented in the API reference, but read by OpenRouter's own
/// SDK — carries it.
///
/// The display name is derived from the endpoint: "OpenRouter"
/// for the default endpoint, "Custom endpoint" otherwise — so custom-endpoint
/// errors never falsely say "OpenRouter".
///
/// Returns a boxed [`Provider`]; retry orchestration lives in
/// [`crate::retry`].
pub(crate) fn create_provider(api_key: Option<&str>, endpoint: Option<&str>) -> Box<dyn Provider> {
    let key_owned = api_key.and_then(trimmed_or_none);
    let resolved_key = key_owned.as_deref();
    let base_url = endpoint
        .and_then(trimmed_or_none)
        .unwrap_or(crate::config::DEFAULT_PROVIDER_ENDPOINT.to_string());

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

    #[test]
    fn url_roundtrips() {
        // Cases exercise both ensure_chat_completions_url and ensure_base_url
        // on the same input (they are string-based inverses).
        struct Case {
            name: &'static str,
            input: &'static str,
            expected_chat: &'static str,
            expected_base: &'static str,
        }

        let cases = [
            Case {
                name: "already_has_suffix",
                input: "https://api.example.com/v1/chat/completions",
                expected_chat: "https://api.example.com/v1/chat/completions",
                expected_base: "https://api.example.com/v1",
            },
            Case {
                name: "no_suffix",
                input: "https://api.example.com/v1",
                expected_chat: "https://api.example.com/v1/chat/completions",
                expected_base: "https://api.example.com/v1",
            },
            Case {
                name: "trailing_slash",
                input: "https://api.example.com/v1/",
                expected_chat: "https://api.example.com/v1/chat/completions",
                expected_base: "https://api.example.com/v1",
            },
            Case {
                // Multiple trailing slashes are collapsed by trim_end_matches('/').
                name: "double_trailing_slash",
                input: "https://api.example.com/v1//",
                expected_chat: "https://api.example.com/v1/chat/completions",
                expected_base: "https://api.example.com/v1",
            },
            Case {
                name: "trailing_slash_before_suffix",
                input: "https://api.example.com/v1/chat/completions/",
                expected_chat: "https://api.example.com/v1/chat/completions",
                expected_base: "https://api.example.com/v1",
            },
            // Edge case: URL where /chat/completions appears in the domain, not a path segment.
            // This is a shared limitation of both helpers — they operate on strings, not URL
            // components.
            Case {
                name: "domain_containing_chat_completions",
                input: "https://chat.completions.com/api",
                expected_chat: "https://chat.completions.com/api/chat/completions",
                expected_base: "https://chat.completions.com/api",
            },
            // Regression: ensure_base_url must strip exactly one suffix, not all.
            // trim_end_matches would strip both; strip_suffix stops after one.
            Case {
                name: "repeated_suffix",
                input: "https://api.example.com/v1/chat/completions/chat/completions",
                expected_chat: "https://api.example.com/v1/chat/completions/chat/completions",
                expected_base: "https://api.example.com/v1/chat/completions",
            },
        ];

        for c in &cases {
            assert_eq!(
                ensure_chat_completions_url(c.input),
                c.expected_chat,
                "case '{}': ensure_chat_completions_url({:?})",
                c.name,
                c.input,
            );
            assert_eq!(
                ensure_base_url(c.input),
                c.expected_base,
                "case '{}': ensure_base_url({:?})",
                c.name,
                c.input,
            );
        }

        // Roundtrip property: base -> chat -> base and chat -> base -> chat
        // should both be identity.
        let roundtrip_inputs = &[
            "https://api.example.com/v1",
            "https://api.example.com/v1/",
            "https://api.example.com/v1/chat/completions",
            "https://api.example.com/v1/chat/completions/",
        ];
        for &url in roundtrip_inputs {
            let base = ensure_base_url(url);
            let chat = ensure_chat_completions_url(&base);
            let roundtripped = ensure_base_url(&chat);
            assert_eq!(
                roundtripped, base,
                "roundtrip(base->chat->base) should be identity for '{url}'",
            );

            let chat = ensure_chat_completions_url(url);
            let base = ensure_base_url(&chat);
            let roundtripped = ensure_chat_completions_url(&base);
            assert_eq!(
                roundtripped, chat,
                "roundtrip(chat->base->chat) should be identity for '{url}'",
            );
        }
    }

    #[test]
    fn provider_routing() {
        struct Case {
            name: &'static str,
            provider: &'static str,
            expected: Option<serde_json::Value>,
        }

        let cases = [
            Case {
                name: "single_provider",
                provider: "openai",
                expected: Some(serde_json::json!({
                    "order": ["openai"],
                    "allow_fallbacks": false,
                })),
            },
            Case {
                name: "whitespace_only_yields_none",
                provider: "   ",
                expected: None,
            },
            Case {
                name: "empty_string_yields_none",
                provider: "",
                expected: None,
            },
            Case {
                name: "leading_trailing_whitespace",
                provider: "  openai  ",
                expected: Some(serde_json::json!({
                    "order": ["openai"],
                    "allow_fallbacks": false,
                })),
            },
            // A slug is never split: the product pins exactly one provider, so a comma would be
            // part of the provider's own name rather than a list separator.
            Case {
                name: "a_comma_is_not_a_list_separator",
                provider: "a,b",
                expected: Some(serde_json::json!({
                    "order": ["a,b"],
                    "allow_fallbacks": false,
                })),
            },
        ];

        for c in &cases {
            assert_eq!(
                provider_routing_json(c.provider),
                c.expected,
                "case '{}': provider_routing_json({:?})",
                c.name,
                c.provider,
            );
        }
    }

    /// Availability is learned from our own calls — no probe, no health endpoint: a provider-side
    /// failure starts the pinned provider's outage clock, a success clears it, and a failure that
    /// is not provider-side (an unparsable answer) leaves it alone.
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
}
