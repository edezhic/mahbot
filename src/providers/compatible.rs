//! Generic OpenAI-compatible provider.
//! Most LLM APIs follow the same `/v1/chat/completions` format.
//! This module provides a single implementation that works for all of them.

use crate::providers::reasoning;
use crate::providers::{ScopedCallError, ensure_chat_completions_url, provider_routing_json};
use crate::retry::{FailureClass, RetryFailureRecord};
use crate::util::control_token;
use crate::util::error::{HttpError, retry_after_header};
use crate::util::json::try_repair_json;
use crate::{
    ChatMessage, ChatRequest as ProviderChatRequest, ChatResponse as ProviderChatResponse,
    ChatRole, Provider, ProviderUsage, Reasoning, ToolCall as ProviderToolCall, ToolSpec,
};
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::{
    Client, RequestBuilder,
    header::{HeaderMap, HeaderValue},
};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use std::time::Duration;

pub(crate) struct OpenAiCompatibleProvider {
    name: String,
    base_url: String,
    credential: Option<String>,

    extra_headers: std::collections::HashMap<String, String>,
    /// Cached HTTP client shared by warmup and scoped calls: NO total
    /// request timeout — the 600 s idle timeout is the only bound for chats.
    /// Initialized lazily on first `http_client()` call.
    http_client: OnceLock<Client>,
}

impl OpenAiCompatibleProvider {
    /// Total timeout for the warmup request ONLY. Chat requests have NO total
    /// timeout — the 600 s idle timeout (crate::retry::DEFAULT_IDLE_TIMEOUT)
    /// is their only bound; this constant exists so a warmup against an
    /// unreachable endpoint cannot hang the warmup indefinitely.
    const WARMUP_TOTAL_TIMEOUT: Duration = Duration::from_secs(120);

    #[must_use]
    pub fn new(name: &str, base_url: &str, credential: Option<&str>) -> Self {
        Self {
            name: name.to_string(),
            base_url: base_url.trim_end_matches('/').to_string(),
            credential: credential.map(ToString::to_string),
            extra_headers: std::collections::HashMap::new(),
            http_client: OnceLock::new(),
        }
    }

    #[must_use]
    pub fn with_extra_headers(
        mut self,
        headers: std::collections::HashMap<String, String>,
    ) -> Self {
        self.extra_headers = headers;
        self
    }

    /// Build the shared HTTP client: no total request timeout — the 600 s
    /// idle timeout is the only bound for chats. 10 s connect timeout, the caller's fixed headers
    /// and the product's own `User-Agent` as default headers.
    fn build_client(&self) -> Client {
        crate::util::http::install_ring_provider();
        Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .default_headers(self.default_headers())
            .build()
            .expect("Failed to build HTTP client — check TLS/network configuration")
    }

    /// The headers every request from this client carries: the product's [`USER_AGENT`] and the
    /// caller's fixed ones (the title and referrer OpenRouter reads). An unusable name or value in
    /// the caller's set is skipped rather than failing the client.
    ///
    /// [`USER_AGENT`]: crate::util::http::USER_AGENT
    fn default_headers(&self) -> HeaderMap {
        let mut headers = crate::util::http::identity_headers();
        for (key, value) in &self.extra_headers {
            match (
                reqwest::header::HeaderName::from_bytes(key.as_bytes()),
                HeaderValue::from_str(value),
            ) {
                (Ok(name), Ok(val)) => {
                    headers.insert(name, val);
                }
                _ => {
                    tracing::warn!(header = key, "Skipping invalid extra header name or value");
                }
            }
        }
        headers
    }

    /// Shared pool for warmup + scoped calls, no total timeout; warmup
    /// bounds itself per-request via [`Self::WARMUP_TOTAL_TIMEOUT`].
    fn http_client(&self) -> &Client {
        self.http_client.get_or_init(|| self.build_client())
    }
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest {
    model: String,
    messages: Vec<NativeMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<String>,
    /// Provider-specific fields merged at the top level of the JSON body.
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}
#[derive(Debug, Deserialize)]
struct ApiChatResponse {
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<UsageInfo>,
    /// Telemetry fields below are permissive (`opt_field`): a present-but-
    /// wrong-typed value yields NULL instead of failing the envelope parse —
    /// telemetry must never break the request path.
    #[serde(default, deserialize_with = "opt_field")]
    system_fingerprint: Option<String>,
    /// Serving upstream provider — OpenRouter's top-level response field
    /// (undocumented in the API reference; read by OpenRouter's own SDK) and
    /// present on cache hits too, where `openrouter_metadata` is stripped. NULL
    /// when the provider omits it.
    #[serde(default, deserialize_with = "opt_field")]
    provider: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UsageInfo {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
    /// OpenRouter-normalized shape: `usage.prompt_tokens_details.cached_tokens`.
    #[serde(default)]
    prompt_tokens_details: Option<PromptTokensDetails>,
    /// DeepSeek-native shape: `usage.prompt_cache_hit_tokens` /
    /// `usage.prompt_cache_miss_tokens` (sum equals `prompt_tokens`).
    #[serde(default)]
    prompt_cache_hit_tokens: Option<u64>,
    #[serde(default)]
    prompt_cache_miss_tokens: Option<u64>,
    /// Billed cost from `usage.cost` — the invoice amount (OpenRouter-only).
    #[serde(default, deserialize_with = "opt_field")]
    cost: Option<f64>,
    /// Raw cost breakdown (OpenRouter only); any JSON value is accepted.
    /// `opt_field`-protected: a pathological value (e.g. `1e999`, which
    /// serde_json rejects as out of range) must not fail the envelope parse.
    #[serde(default, deserialize_with = "opt_field")]
    cost_details: Option<serde_json::Value>,
}

/// Permissive deserializer for optional telemetry fields: a present value of
/// the wrong type (provider shape drift) yields `None` instead of failing the
/// whole envelope parse. Missing and `null` also yield `None`.
#[allow(
    clippy::unnecessary_wraps,
    reason = "Result is the deserialize_with contract"
)]
fn opt_field<'de, D, T>(de: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    Ok(serde_json::Value::deserialize(de)
        .ok()
        .and_then(|v| serde_json::from_value(v).ok()))
}

#[derive(Debug, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct Choice {
    message: ResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<String>,
    /// Reasoning/thinking models (e.g. Qwen3, GLM-4) may return their output
    /// in `reasoning_content` instead of `content`. Preserved on the response
    /// for replay/display — never promoted into visible text (see
    /// [`effective_content_optional`](Self::effective_content_optional)).
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    reasoning_details: Option<serde_json::Value>,
    #[serde(default)]
    tool_calls: Option<Vec<ApiToolCall>>,
}

impl ResponseMessage {
    /// Extract the model's visible text content, stripping `<think>...</think>`
    /// blocks that some models (e.g. `MiniMax`) embed inline in `content`.
    ///
    /// There is NO reasoning fallback here: a reasoning-only response (empty
    /// content, no tool calls) stays empty so the agent loop can classify the
    /// class early and recover via bounded continuation (see
    /// [`crate::agent::Agent::recover_reasoning_only_stop`]) instead of
    /// surfacing chain-of-thought as the visible answer. Reasoning fields are
    /// preserved separately on the response for replay and display.
    fn effective_content_optional(&self) -> Option<String> {
        self.content
            .as_ref()
            .filter(|c| !c.is_empty())
            .and_then(|c| crate::providers::reasoning::strip_think_tags(c))
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct ApiToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type")]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    function: Option<ApiToolCallFunction>,

    // Compatibility: Some providers (e.g., older GLM) may use 'name' directly
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,

    // Compatibility: DeepSeek sometimes wraps arguments differently
    #[serde(
        rename = "parameters",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    parameters: Option<serde_json::Value>,
}

/// Resolve tool-call name from `function.name` or top-level `name`.
/// Returns the first non-empty name, or `None` if both are absent/empty.
#[must_use]
fn resolve_tool_call_name(
    function_name: Option<&str>,
    direct_name: Option<&str>,
) -> Option<String> {
    function_name
        .filter(|n| !n.is_empty())
        .or_else(|| direct_name.filter(|n| !n.is_empty()))
        .map(String::from)
}

/// Resolve tool-call arguments from `function.arguments`, top-level `arguments`,
/// or the `parameters` field (DeepSeek compatibility where arguments arrive as an object).
/// Returns the first non-empty arguments string, or `None` if all are absent/empty.
#[must_use]
fn resolve_tool_call_arguments(
    function_arguments: Option<&str>,
    direct_arguments: Option<&str>,
    parameters: Option<&serde_json::Value>,
) -> Option<String> {
    if let Some(args) = function_arguments.filter(|a| !a.is_empty()) {
        return Some(args.to_string());
    }
    if let Some(args) = direct_arguments.filter(|a| !a.is_empty()) {
        return Some(args.to_string());
    }
    // Compatibility: Some providers return parameters as object instead of string
    parameters.and_then(|params| serde_json::to_string(params).ok())
}

impl ApiToolCall {
    /// Extract function name with fallback logic for various provider formats
    fn function_name(&self) -> Option<String> {
        resolve_tool_call_name(
            self.function.as_ref().and_then(|f| f.name.as_deref()),
            self.name.as_deref(),
        )
    }

    /// Extract arguments with fallback logic and type conversion
    fn function_arguments(&self) -> Option<String> {
        resolve_tool_call_arguments(
            self.function.as_ref().and_then(|f| f.arguments.as_deref()),
            self.arguments.as_deref(),
            self.parameters.as_ref(),
        )
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct ApiToolCallFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Serialize)]
struct NativeMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<MessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ApiToolCall>>,
    /// Raw reasoning content from thinking models; pass-through for providers
    /// that require it in assistant tool-call history messages.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_details: Option<serde_json::Value>,
}

impl NativeMessage {
    /// Rewrite every text channel this message can carry, so a model control token that reached
    /// the session history — a reply, a tool result, replayed reasoning — never leaves the product.
    ///
    /// `ImageUrl` payloads are deliberately untouched: they are base64 data URIs, not text a model
    /// can inject a token into. A tool call's `arguments` is a JSON *string*; the replacement is
    /// plain ASCII, so rewriting inside it leaves the string valid JSON.
    fn neutralize(&mut self) {
        match &mut self.content {
            Some(MessageContent::Text(text)) => control_token::neutralize_in_place(text),
            Some(MessageContent::Parts(parts)) => {
                for part in parts {
                    if let MessagePart::Text { text } = part {
                        control_token::neutralize_in_place(text);
                    }
                }
            }
            Some(MessageContent::Null) | None => {}
        }

        if let Some(tool_calls) = &mut self.tool_calls {
            for call in tool_calls {
                if let Some(arguments) = call
                    .function
                    .as_mut()
                    .and_then(|function| function.arguments.as_mut())
                {
                    control_token::neutralize_in_place(arguments);
                }
            }
        }

        for text in [&mut self.reasoning_content, &mut self.reasoning]
            .into_iter()
            .flatten()
        {
            control_token::neutralize_in_place(text);
        }
        if let Some(details) = &mut self.reasoning_details {
            control_token::neutralize_json(details);
        }
    }
}

impl ChatCompletionRequest {
    /// Neutralize every free-text channel in the outbound body: message content, tool-call
    /// arguments, replayed reasoning, and the whole tool catalogue. The catalogue goes through
    /// [`control_token::neutralize_json`] rather than a per-field walk, so a tool `description`
    /// and every string in its `parameters` schema are covered even when the schema shape drifts.
    ///
    /// `model`, `tool_choice` and the flattened `extra` map are deliberately untouched: they are
    /// config-derived identifiers and enum values, never text a model wrote.
    #[must_use]
    fn neutralized(mut self) -> Self {
        for message in &mut self.messages {
            message.neutralize();
        }
        if let Some(tools) = &mut self.tools {
            for tool in tools {
                control_token::neutralize_json(tool);
            }
        }
        self
    }
}

/// Parse `[IMAGE:…]` markers from content, returning cleaned text and extracted
/// native image payloads.
///
/// Uses the shared [`MEDIA_MARKER_RE`](crate::channels::MEDIA_MARKER_RE) to find markers.
/// Only data-URI payloads that decode to a jpeg/png/webp raster are extracted
/// (and stripped from the cleaned text) — those become [`MessagePart::ImageUrl`].
/// The decode-validated
/// [`is_native_data_uri`](crate::channels::contract::media_target::is_native_data_uri) gate is
/// used directly rather than the shared
/// [`classify_media_image_target`](crate::channels::contract::media_target::classify_media_image_target)
/// because that classifier would read a local file during request serialization,
/// whereas here an inline data-URI raster is the only accepted payload and a
/// local path / remote-URL marker must stay as prose text.
/// Remote-URL IMAGE markers are NOT extracted (the provider cannot reliably
/// download them, so they are never sent as an image part); they stay as inert
/// literal text in the cleaned output, exactly like non-native IMAGE markers
/// (local paths, prose, placeholders). Fake/truncated data URIs, empty
/// `[IMAGE:]`, and non‑IMAGE markers (e.g. `[AUDIO:…]`) are likewise left
/// untouched in the cleaned text.
#[must_use]
fn parse_image_markers(content: &str) -> (String, Vec<String>) {
    let mut refs: Vec<String> = Vec::new();

    let cleaned = crate::channels::MEDIA_MARKER_RE
        .replace_all(content, |caps: &regex::Captures| {
            let (kind, path) = crate::channels::parse_media_marker(caps);
            let path = path.trim();

            if kind == crate::channels::MediaMarkerKind::Image
                && crate::channels::contract::media_target::is_native_data_uri(path)
            {
                refs.push(path.to_string());
                // Native IMAGE payloads are stripped — they become image parts.
                String::new()
            } else {
                // Non-native IMAGE markers, and every AUDIO/VIDEO/FILE marker,
                // stay verbatim.
                caps.get_match().as_str().to_string()
            }
        })
        .to_string();

    (cleaned.trim().to_string(), refs)
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Parts(Vec<MessagePart>),
    Null,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum MessagePart {
    Text { text: String },
    ImageUrl { image_url: ImageUrlPart },
}

#[derive(Debug, Serialize)]
struct ImageUrlPart {
    url: String,
}

/// Convert a role+content pair into the appropriate [`MessageContent`] variant.
///
/// Only [`ChatRole::User`] content gets native image payloads (data URIs that
/// decode to a real jpeg/png/webp raster) parsed into
/// [`MessagePart::ImageUrl`] entries alongside the cleaned text; every other
/// role is returned as [`MessageContent::Text`] verbatim. Remote http(s) IMAGE
/// markers are never injected (they stay as literal text); prose/path markers
/// and fake/truncated data URIs also stay in the text.
///
/// This conversion is the only place marker parsing lives.
fn to_message_content(role: ChatRole, content: &str) -> MessageContent {
    if role != ChatRole::User {
        return MessageContent::Text(content.to_string());
    }

    // Fast path: avoid regex work when there is no IMAGE marker at all.
    if !crate::channels::has_media_marker(content, crate::channels::MediaMarkerKind::Image) {
        return MessageContent::Text(content.to_string());
    }

    let (cleaned_text, image_refs) = parse_image_markers(content);
    if image_refs.is_empty() {
        return MessageContent::Text(content.to_string());
    }

    let mut parts = Vec::with_capacity(image_refs.len() + 1);
    if !cleaned_text.is_empty() {
        parts.push(MessagePart::Text { text: cleaned_text });
    }

    for image_ref in image_refs {
        parts.push(MessagePart::ImageUrl {
            image_url: ImageUrlPart { url: image_ref },
        });
    }

    MessageContent::Parts(parts)
}

impl OpenAiCompatibleProvider {
    fn convert_tool_specs(tools: Option<&[ToolSpec]>) -> Option<Vec<serde_json::Value>> {
        let items = tools?;
        let converted: Vec<_> = items
            .iter()
            .map(|tool| {
                let params = tool.parameters.clone();
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": params,
                    }
                })
            })
            .collect();
        if converted.is_empty() {
            None
        } else {
            Some(converted)
        }
    }

    fn convert_messages_for_native(messages: &[ChatMessage]) -> Vec<NativeMessage> {
        messages
            .iter()
            .map(|message| {
                // Shared fields extracted from a `DecodedNativeHistoryMessage` used
                // to build provider-native message types.
                // Tool calls are returned as `Vec<ToolCall>` so each provider can convert them
                // to its own tool-call type.
                let decoded = crate::session::decode_native_history_message(message);
                let Some((role, content, tool_call_id, tool_calls, reasoning)) =
                    decoded.map(|msg| match msg {
                        crate::session::DecodedNativeHistoryMessage::Assistant {
                            content,
                            tool_calls,
                            reasoning,
                        } => (
                            ChatRole::Assistant.to_string(),
                            content,
                            None, // tool_call_id
                            tool_calls,
                            reasoning,
                        ),
                        crate::session::DecodedNativeHistoryMessage::ToolResult {
                            tool_call_id,
                            content,
                        } => (
                            ChatRole::Tool.to_string(),
                            Some(content),
                            Some(tool_call_id),
                            None, // tool_calls
                            None, // reasoning
                        ),
                    })
                else {
                    return NativeMessage {
                        role: message.role.to_string(),
                        content: Some(to_message_content(message.role, &message.content)),
                        tool_call_id: None,
                        tool_calls: None,
                        reasoning: None,
                        reasoning_content: None,
                        reasoning_details: None,
                    };
                };
                let has_tool_calls = tool_calls.as_ref().is_some_and(|c| !c.is_empty());
                let (r_reasoning, r_content, r_details) =
                    reasoning::native_reasoning_triple_for_replay(
                        reasoning.as_ref(),
                        has_tool_calls,
                    );
                let tool_calls = tool_calls.map(|tc| {
                    tc.into_iter()
                        .map(|tc| ApiToolCall {
                            id: Some(tc.id),
                            kind: Some("function".to_string()),
                            function: Some(ApiToolCallFunction {
                                name: Some(tc.name),
                                arguments: Some(
                                    serde_json::to_string(&tc.arguments)
                                        .unwrap_or_else(|_| "{}".into()),
                                ),
                            }),
                            name: None,
                            arguments: None,
                            parameters: None,
                        })
                        .collect()
                });
                let has_reasoning =
                    r_content.is_some() || r_reasoning.is_some() || r_details.is_some();
                let content = match (&content, has_reasoning, has_tool_calls) {
                    (Some(s), _, _) => Some(MessageContent::Text(s.clone())),
                    (None, true, true) => Some(MessageContent::Null),
                    // Backstop: a tool-call-less assistant turn must always
                    // carry string content — an omitted field 400s on some providers.
                    (None, _, false) => Some(MessageContent::Text(String::new())),
                    // Tool-call frames keep today's wire shape (null with
                    // reasoning, omitted without).
                    (None, false, true) => None,
                };
                NativeMessage {
                    role,
                    content,
                    tool_call_id,
                    tool_calls,
                    reasoning: r_reasoning,
                    reasoning_content: r_content,
                    reasoning_details: r_details,
                }
            })
            .collect()
    }
}

/// Parse tool-call arguments JSON with repair fallback and fallback to empty object on parse failure.
#[must_use]
fn parse_tool_call_arguments(name: &str, arguments: &str) -> serde_json::Value {
    serde_json::from_str(arguments).unwrap_or_else(|parse_err| {
        if let Some(value) = try_repair_json::<serde_json::Value>(arguments) {
            tracing::debug!(
                function = %name,
                original_error = %parse_err,
                "Repaired malformed JSON in tool-call arguments"
            );
            return value;
        }
        tracing::debug!(
            function = %name,
            arguments = %arguments,
            error = %parse_err,
            "Invalid JSON in tool-call arguments, using empty object"
        );
        serde_json::json!({})
    })
}

/// Shared helper to build a [`ProviderToolCall`] from parsed API tool-call data.
///
/// Delegates argument parsing to [`parse_tool_call_arguments`], which handles
/// JSON parsing with repair fallback, and generates a fallback ID when none is provided.
#[must_use]
fn make_provider_tool_call(id: Option<String>, name: String, arguments: &str) -> ProviderToolCall {
    let arguments = parse_tool_call_arguments(&name, arguments);
    ProviderToolCall {
        id: id.unwrap_or_else(crate::generate_id),
        name,
        arguments,
    }
}

/// Normalize provider-reported cache tokens into `(cached, miss)`.
///
/// OpenRouter reports only the hit side (`prompt_tokens_details.cached_tokens`;
/// the miss side is computed as `prompt_tokens − cached`), while DeepSeek
/// reports both sides natively (`prompt_cache_hit_tokens` /
/// `prompt_cache_miss_tokens`). Native miss wins; otherwise the computed
/// miss is used when both operands are known.
#[must_use]
fn normalize_cache_tokens(
    cached_tokens: Option<u64>,
    hit_tokens: Option<u64>,
    miss_tokens: Option<u64>,
    prompt_tokens: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    let cached = cached_tokens.or(hit_tokens);
    let miss = miss_tokens.or_else(|| match (cached, prompt_tokens) {
        (Some(c), Some(p)) => p.checked_sub(c),
        _ => None,
    });
    (cached, miss)
}

impl OpenAiCompatibleProvider {
    /// `finish_reason`, `upstream_provider`, `system_fingerprint` are three
    /// consecutive `Option<String>`s — keep call sites in envelope order.
    fn parse_native_response(
        message: ResponseMessage,
        usage: Option<ProviderUsage>,
        finish_reason: Option<String>,
        upstream_provider: Option<String>,
        system_fingerprint: Option<String>,
    ) -> ProviderChatResponse {
        let text = message.effective_content_optional();
        let reasoning = Reasoning::from_optional_parts(
            message.reasoning,
            message.reasoning_content,
            message.reasoning_details,
        );
        let tool_calls = message
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .filter_map(|tc| {
                let name = tc.function_name()?;
                let arguments = tc.function_arguments().unwrap_or_default();
                Some(make_provider_tool_call(tc.id, name, &arguments))
            })
            .collect::<Vec<_>>();

        ProviderChatResponse {
            text,
            tool_calls,
            usage,
            reasoning,
            finish_reason,
            upstream_provider,
            system_fingerprint,
        }
    }

    /// Shared success tail of [`Provider::chat_scoped`]: usage mapping (incl.
    /// provider-reported cache tokens), first-choice extraction,
    /// native-response parsing, and the tool-turn debug log.
    fn finalize_response(
        &self,
        model: &str,
        native_response: ApiChatResponse,
    ) -> Result<ProviderChatResponse, ScopedCallError> {
        let usage = native_response.usage.map(|u| {
            let (cached, miss) = normalize_cache_tokens(
                u.prompt_tokens_details
                    .as_ref()
                    .and_then(|d| d.cached_tokens),
                u.prompt_cache_hit_tokens,
                u.prompt_cache_miss_tokens,
                u.prompt_tokens,
            );
            ProviderUsage {
                input_tokens: u.prompt_tokens,
                output_tokens: u.completion_tokens,
                cached_input_tokens: cached,
                cache_miss_tokens: miss,
                cost: u.cost,
                cost_details: u.cost_details,
            }
        });
        let upstream_provider = native_response.provider;
        let choice = native_response.choices.into_iter().next().ok_or_else(|| {
            scoped_simple_error(
                anyhow::anyhow!("No response from {}", self.name),
                FailureClass::NoResponse,
            )
        })?;
        let finish_reason = choice.finish_reason;
        let message = choice.message;

        let result = Self::parse_native_response(
            message,
            usage,
            finish_reason,
            upstream_provider,
            native_response.system_fingerprint,
        );

        if !result.tool_calls.is_empty() && result.reasoning.is_none() {
            tracing::debug!(
                provider = %self.name,
                model,
                "tool turn: parsed response has no reasoning fields",
            );
        }

        Ok(result)
    }

    /// Build the HTTP request for [`Provider::chat_scoped`].
    /// This function itself is synchronous; the caller sends the request asynchronously.
    ///
    /// The request payload is fixed; timeout semantics live with the caller
    /// (chat has no total timeout, warmup applies a per-request timeout).
    ///
    /// Every text channel passes through [`ChatCompletionRequest::neutralized`] here — the single
    /// outbound boundary. The substitution is deterministic and idempotent, so the retry ladder's
    /// byte-identical-prefix / prompt-cache guarantee (see the [`crate::retry`] module docs) holds.
    fn build_http_request_with_client(
        &self,
        client: &Client,
        request: &ProviderChatRequest,
    ) -> RequestBuilder {
        let native = Self::convert_messages_for_native(&request.messages);
        let tool_specs = Self::convert_tool_specs(request.tools.as_deref());

        let mut extra = serde_json::Map::new();

        // OpenRouter provider preferences — OpenRouter-only:
        // the block has no meaning outside OpenRouter, so it is never sent to
        // custom endpoints. It carries exactly the one provider this call is pinned to, with
        // fallbacks disabled, and is only assembled when one is set.
        if crate::config::is_default_endpoint(&self.base_url)
            && let Some(provider) = request.provider.as_deref().and_then(provider_routing_json)
        {
            extra.insert("provider".to_string(), provider);
        }

        // Reasoning effort — model-family-aware for custom endpoints.
        // The default OpenRouter endpoint stays byte-identical: the effort
        // passes through unchanged. OpenRouter silently ignores parameters
        // absent from a model's supported-parameters list (accepted but never
        // forwarded), so a model without `reasoning_effort` support simply
        // runs its own default — no per-model gating here, and requests can
        // never break on it. Custom endpoints get the family's
        // native field/value vocabulary (e.g. Ollama 400s on `xhigh`), so
        // reasoning works by default on self-hosted servers too.
        match reasoning_fields_for_request(
            &self.base_url,
            &request.model,
            request.reasoning_effort.as_deref(),
        ) {
            ReasoningFields::Effort(value) => {
                extra.insert("reasoning_effort".to_string(), serde_json::json!(value));
            }
            ReasoningFields::ThinkingEnabled => {
                extra.insert(
                    "thinking".to_string(),
                    serde_json::json!({ "type": "enabled" }),
                );
            }
            ReasoningFields::Omit => {}
        }

        let payload = ChatCompletionRequest {
            model: request.model.clone(),
            messages: native,
            max_tokens: request.max_tokens,
            tool_choice: tool_specs.as_ref().map(|_| "auto".to_string()),
            tools: tool_specs,
            extra,
        }
        .neutralized();

        let url = ensure_chat_completions_url(&self.base_url);
        let builder = client.post(url).json(&payload);
        let builder = self.attach_session_header(builder, request);
        self.attach_auth_header(builder)
    }

    /// Attach `x-opencode-session` when the request goes to the OpenCode gateway, carrying the
    /// conversation's stored identifier — the same value on every request of that conversation: the
    /// first, each retry, and the summarisation of it. A request with no metadata at all carries no
    /// header rather than an invented one.
    fn attach_session_header(
        &self,
        builder: RequestBuilder,
        request: &ProviderChatRequest,
    ) -> RequestBuilder {
        if !is_opencode_endpoint(&self.base_url) {
            return builder;
        }
        match request.meta.as_ref().map(|meta| meta.agent_id.as_str()) {
            Some(conversation) if !conversation.is_empty() => {
                builder.header(OPENCODE_SESSION_HEADER, session_header_value(conversation))
            }
            _ => builder,
        }
    }

    /// Attach the `Authorization: Bearer` header if a credential is configured.
    /// Returns the builder (with or without the header added) for chaining.
    fn attach_auth_header(&self, mut builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(ref credential) = self.credential {
            builder = builder.header("Authorization", format!("Bearer {credential}"));
        }
        builder
    }
}

// The OpenCode gateway's session header

/// The header the OpenCode gateway refuses a request without (HTTP 400, `MissingSessionID`). Its
/// value keys the gateway's caching and routing, so it must stay the same for one conversation and
/// differ between conversations.
const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// Whether an endpoint is the OpenCode gateway. Matched by host, never by path: the gateway's
/// documentation names several path shapes for one service — the pay-as-you-go base
/// (`/inference/openai/v1`), the Go base (`/inference/go/openai/v1`) and the older `/zen` paths —
/// so a path match would leave the header off for a shape this build does not know.
fn is_opencode_endpoint(endpoint: &str) -> bool {
    url::Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host == "opencode.ai" || host.ends_with(".opencode.ai"))
}

/// The conversation identity as an outbound header value: the stored bytes, unchanged.
///
/// A header value carries every byte above 0x1F except 0x7F, so a stored identifier — a non-ASCII
/// account name included — travels as itself. A control byte is the one thing a header cannot
/// carry, and it is percent-encoded rather than dropped: a reversible transport encoding, so the
/// identity on the wire is still the stored one.
fn session_header_value(conversation: &str) -> HeaderValue {
    let mut value = Vec::with_capacity(conversation.len());
    for byte in conversation.bytes() {
        if byte.is_ascii_control() && byte != b'\t' {
            value.extend_from_slice(format!("%{byte:02X}").as_bytes());
        } else {
            value.push(byte);
        }
    }
    HeaderValue::from_bytes(&value).expect("every byte but a control byte is representable")
}

// Model-family reasoning translation for custom endpoints

/// Reasoning-field outcome for a chat-completions request after
/// model-family translation.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ReasoningFields {
    /// Send `reasoning_effort: <value>`.
    Effort(String),
    /// Send `thinking: {"type": "enabled"}` and NO `reasoning_effort` (MiMo).
    ThinkingEnabled,
    /// Send neither `reasoning_effort` nor `thinking` (MiniMax, or no effort).
    Omit,
}

/// Pure, deterministic translation of a role's reasoning effort into the
/// request fields a chat-completions endpoint accepts. Computed at
/// request-build time so every retry attempt stays byte-identical.
///
/// - No effort (`None`/empty) → no reasoning fields, regardless of endpoint.
/// - Default OpenRouter endpoint → the effort passes through unchanged
///   (byte-identical behavior; OpenRouter normalizes the
///   value per model).
/// - Custom endpoint → [`translate_for_custom_endpoint`] applies the
///   model family's native field/value vocabulary.
#[must_use]
fn reasoning_fields_for_request(
    endpoint: &str,
    model: &str,
    effort: Option<&str>,
) -> ReasoningFields {
    let Some(effort) = effort.filter(|e| !e.is_empty()) else {
        return ReasoningFields::Omit;
    };
    if crate::config::is_default_endpoint(endpoint) {
        return ReasoningFields::Effort(effort.to_string());
    }
    translate_for_custom_endpoint(model, effort)
}

/// Per-model-family reasoning vocabulary for custom (non-OpenRouter)
/// endpoints: OpenRouter normalizes `reasoning_effort` per model, but each
/// self-hosted family has its own accepted values/field shapes (Ollama 400s
/// on `xhigh`; MiMo and MiniMax have no effort parameter at all).
///
/// Detection is a bare case-insensitive substring match, first-match-wins in
/// [`ReasoningFamily`] declaration order. NO version parsing: older siblings
/// that contain a family name (minimax-m2.x, gemini-3.1, deepseek-v3.x,
/// kimi-k2.x, glm-4.x, grok-4.5...) receive the latest-family vocabulary.
/// "No support for old versions" means no guarantee and no version-specific
/// code — NOT routing them to the fallback — so an older sibling may reject
/// the emitted value (accepted, documented limitation).
#[must_use]
fn translate_for_custom_endpoint(model: &str, effort: &str) -> ReasoningFields {
    let family = detect_family(model);
    match family {
        // MiMo: no reasoning_effort parameter — enable thinking via the
        // `thinking` object instead. The family's field shape dominates for
        // ANY present effort value (incl. theoretical medium/low/minimal/none):
        // there is no effort field to pass through on this family.
        ReasoningFamily::Mimo => ReasoningFields::ThinkingEnabled,
        // MiniMax M3: thinking is on by default on the OpenAI-compatible
        // endpoint, and the family has no reasoning_effort field, so both the
        // effort and the thinking object are omitted for every effort value.
        ReasoningFamily::MiniMax => ReasoningFields::Omit,
        _ => {
            let value = match (family, effort) {
                // hy3 (Tencent): xhigh→high, high→low — the mapped value must
                // be sent so reasoning is actually enabled/raised. Note:
                // Tencent silently raises low→high whenever tools are present
                // (i.e. on all mahbot agent calls), so the one-step-below-max
                // intent is defeated on the hot path — harmless, still below max.
                // gemini 3.7 Flash: xhigh→high, high→medium.
                (ReasoningFamily::Hy3 | ReasoningFamily::Gemini, "xhigh") => "high",
                (ReasoningFamily::Hy3, "high") => "low",
                (ReasoningFamily::Gemini, "high") => "medium",
                // deepseek v4 / kimi k3 / glm 5.x: max is the top level.
                // The fallback (any unknown family, incl. GPT models) shares
                // this shape. Accepted residual risk: `max` 400s on
                // OpenAI-native GPT-5.x and strict {low,medium,high}-only
                // servers (vLLM/LM Studio) — Ollama accepts it, so the common
                // self-hosted case is covered.
                (
                    ReasoningFamily::Deepseek
                    | ReasoningFamily::Kimi
                    | ReasoningFamily::Glm
                    | ReasoningFamily::Fallback,
                    "xhigh",
                ) => "max",
                // muse-spark / grok already accept xhigh; every unmapped
                // effort value (medium/low/minimal/none) passes through
                // unchanged for the effort-bearing families.
                _ => effort,
            };
            ReasoningFields::Effort(value.to_string())
        }
    }
}

/// Reasoning-effort vocabulary families. Declaration order is
/// the family-detection order: a case-insensitive substring match on the
/// model name, first-match-wins (deepseek, kimi, glm, hy3, muse-spark, grok,
/// gemini, mimo, minimax), then the fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningFamily {
    Deepseek,
    Kimi,
    Glm,
    Hy3,
    MuseSpark,
    Grok,
    Gemini,
    Mimo,
    MiniMax,
    Fallback,
}

#[must_use]
fn detect_family(model: &str) -> ReasoningFamily {
    let m = model.to_ascii_lowercase();
    if m.contains("deepseek") {
        ReasoningFamily::Deepseek
    } else if m.contains("kimi") {
        ReasoningFamily::Kimi
    } else if m.contains("glm") {
        ReasoningFamily::Glm
    } else if m.contains("hy3") {
        ReasoningFamily::Hy3
    } else if m.contains("muse-spark") {
        ReasoningFamily::MuseSpark
    } else if m.contains("grok") {
        ReasoningFamily::Grok
    } else if m.contains("gemini") {
        ReasoningFamily::Gemini
    } else if m.contains("mimo") {
        ReasoningFamily::Mimo
    } else if m.contains("minimax") {
        ReasoningFamily::MiniMax
    } else {
        ReasoningFamily::Fallback
    }
}

enum BodyReadOutcome {
    /// Body fully read.
    Complete(Vec<u8>),
    /// Read failed partway (transport / idle timeout / shutdown).
    /// Carries the partial bytes plus a message for the error trail.
    Failed {
        partial: Vec<u8>,
        message: String,
        class: FailureClass,
    },
}

/// Read a response body chunk-by-chunk with an idle timeout that resets while
/// data flows.
///
/// `idle_timeout` guards against a stalled connection mid-body — the
/// truncation signature this hardening targets. The read is shutdown-abortable
/// via [`crate::shutdown::race_shutdown`].
///
/// Every chunk wait is bounded by `idle_timeout`. A stalled chunk classifies as
/// [`FailureClass::TruncatedEnvelope`] (retryable) — there is no total request
/// timeout, so a body that keeps delivering bytes is never cut.
async fn read_body_idle(response: reqwest::Response, idle_timeout: Duration) -> BodyReadOutcome {
    let mut body = Vec::new();
    let mut stream = response.bytes_stream();
    loop {
        let next_chunk = crate::shutdown::race_shutdown(stream.next());
        let chunk = match tokio::time::timeout(idle_timeout, next_chunk).await {
            Err(_) => {
                return BodyReadOutcome::Failed {
                    partial: body,
                    message: format!(
                        "response body read idle timeout after {idle_timeout:?} \
                         with no data flowing"
                    ),
                    class: FailureClass::TruncatedEnvelope,
                };
            }
            Ok(Err(_)) => {
                return BodyReadOutcome::Failed {
                    partial: body,
                    message: "shutdown during response body read".to_string(),
                    class: FailureClass::Shutdown,
                };
            }
            Ok(Ok(Some(chunk))) => chunk,
            Ok(Ok(None)) => break,
        };
        match chunk {
            Ok(bytes) => body.extend_from_slice(&bytes),
            Err(e) => {
                return BodyReadOutcome::Failed {
                    partial: body,
                    message: format!("{e}"),
                    class: FailureClass::TruncatedEnvelope,
                };
            }
        }
    }
    BodyReadOutcome::Complete(body)
}

/// Best-effort extraction of `finish_reason` from the response body.
///
/// The typed `ApiChatResponse` parse is tried first. The `serde_json::Value`
/// fallback is a last resort: it may still read `/choices/0/finish_reason` when
/// a *complete* body's typed parse failed, since one field the typed shape
/// rejects does not invalidate the rest of the JSON. It cannot help a body cut
/// mid-JSON — that is not valid JSON, so the value parse fails as well.
fn envelope_telemetry(body: &str) -> Option<String> {
    if let Ok(native) = serde_json::from_str::<ApiChatResponse>(body) {
        return native.choices.first().and_then(|c| c.finish_reason.clone());
    }
    // Last resort: a complete body the typed parse rejected.
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        return value
            .pointer("/choices/0/finish_reason")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
    }
    None
}

#[async_trait]
impl Provider for OpenAiCompatibleProvider {
    async fn warmup(&self) -> anyhow::Result<()> {
        // Hit the chat completions URL with a GET to pre-warm the shared
        // connection pool (TLS/HTTP2). Per-request 120 s bound so an
        // unreachable endpoint cannot hang; the server will likely return
        // 405 Method Not Allowed, which is fine.
        let url = ensure_chat_completions_url(&self.base_url);
        let builder = self
            .http_client()
            .get(&url)
            .timeout(Self::WARMUP_TOTAL_TIMEOUT);
        let _ = self.attach_auth_header(builder).send().await?;
        Ok(())
    }

    /// Scoped single-attempt chat: one HTTP request, no
    /// provider-internal retries, idle-timeout body reads; no total request
    /// timeout — the 600 s idle timeout ([`crate::retry::DEFAULT_IDLE_TIMEOUT`])
    /// is the only stall bound.
    async fn chat_scoped(
        &self,
        request: ProviderChatRequest,
    ) -> Result<ProviderChatResponse, ScopedCallError> {
        let req_builder = self.build_http_request_with_client(self.http_client(), &request);
        let model = request.model;
        let idle_timeout = crate::retry::DEFAULT_IDLE_TIMEOUT;

        // Send — bounded by the idle timeout (TTFB)
        // A pre-header server stall must not consume an unbounded amount of
        // the retry budget on attempt 1 (burst-shaped recovery needs later
        // attempts), so the header wait is capped by `idle_timeout`.
        let send_fut = crate::shutdown::race_shutdown(req_builder.send());
        let response = match tokio::time::timeout(idle_timeout, send_fut).await {
            Err(_) => {
                let err = anyhow::anyhow!(
                    "{} request timed out waiting for response headers \
                     (idle timeout {idle_timeout:?})",
                    self.name
                );
                return Err(scoped_simple_error(err, FailureClass::Transport));
            }
            Ok(Err(_)) => {
                let err = anyhow::anyhow!("shutdown during request");
                return Err(scoped_simple_error(err, FailureClass::Shutdown));
            }
            Ok(Ok(Err(e))) => {
                let err = anyhow::Error::from(e).context(format!("{} transport error", self.name));
                return Err(scoped_simple_error(err, FailureClass::Transport));
            }
            Ok(Ok(Ok(resp))) => resp,
        };

        let content_length = response.content_length();

        if !response.status().is_success() {
            return Err(scoped_http_error(self, response, idle_timeout).await);
        }

        // Read before the body is consumed: a 429 delivered inside a 2xx body keeps its
        // Retry-After.
        let retry_after_ms = retry_after_header(response.headers());

        let (body_bytes, read_failure) = match read_body_idle(response, idle_timeout).await {
            BodyReadOutcome::Complete(bytes) => (bytes, None),
            BodyReadOutcome::Failed {
                partial,
                message,
                class,
            } => (partial, Some((message, class))),
        };
        let body_str = String::from_utf8_lossy(&body_bytes).into_owned();
        let actual_len = body_bytes.len();

        if let Some((read_msg, class)) = read_failure {
            let err = anyhow::anyhow!("{} error reading response body: {read_msg}", self.name);
            return Err(scoped_metadata_error(err, class, &body_str, None));
        }

        let native_response: ApiChatResponse = match serde_json::from_str(&body_str) {
            Ok(native) => native,
            Err(e) => {
                // A provider may report a failure in the body of a 2xx response (see
                // `provider_error_call`); that is a rejection, not a malformed envelope.
                if let Some(err) = provider_error_call(self, &body_str, retry_after_ms) {
                    return Err(err);
                }
                // Content-length vs actual comparison: equal ⇒ the server
                // finalized a short body; shorter ⇒ framing anomaly (truncated
                // envelope — the same defect class as body-read errors).
                let truncated = content_length.is_some_and(|cl| cl != actual_len as u64);
                let class = if truncated {
                    FailureClass::TruncatedEnvelope
                } else {
                    FailureClass::Parse
                };
                let err = anyhow::anyhow!(
                    "{} chat completions parse error: {e}; body ({}): {:.500}",
                    self.name,
                    body_str.len(),
                    // The preview is a provider body: mask it like every other refusal body.
                    control_token::neutralize(&body_str)
                );
                return Err(scoped_metadata_error(err, class, &body_str, None));
            }
        };

        // An envelope with an empty `choices` array can still carry the provider's error object;
        // classify it instead of falling through to `NoResponse`.
        if native_response.choices.is_empty()
            && let Some(err) = provider_error_call(self, &body_str, retry_after_ms)
        {
            return Err(err);
        }

        self.finalize_response(&model, native_response)
    }
}

/// Build a scoped-call error with no envelope telemetry (send-phase failures).
fn scoped_simple_error(err: anyhow::Error, class: FailureClass) -> ScopedCallError {
    let record = RetryFailureRecord::new_simple(class, &err, None);
    ScopedCallError::new(err, record, class)
}

/// Build a scoped-call error with envelope telemetry (finish_reason).
fn scoped_metadata_error(
    err: anyhow::Error,
    class: FailureClass,
    body: &str,
    retry_after_ms: Option<u64>,
) -> ScopedCallError {
    let record =
        RetryFailureRecord::with_metadata(class, &err, envelope_telemetry(body), retry_after_ms);
    ScopedCallError::new(err, record, class)
}

/// Build a [`ScopedCallError`] from an HTTP error response (non-2xx).
///
/// Reads the error body with idle-timeout semantics so a stalled error-body
/// read cannot hang the call, and classifies via the provider error classifier.
async fn scoped_http_error(
    provider: &OpenAiCompatibleProvider,
    response: reqwest::Response,
    idle_timeout: Duration,
) -> ScopedCallError {
    let status = response.status().as_u16();
    let retry_after_ms = retry_after_header(response.headers());
    let (body_bytes, message) = match read_body_idle(response, idle_timeout).await {
        BodyReadOutcome::Complete(bytes) => (bytes, None),
        BodyReadOutcome::Failed {
            partial, message, ..
        } => (partial, Some(message)),
    };
    let body = String::from_utf8_lossy(&body_bytes).into_owned();

    let http_err = HttpError::new(status, body.clone(), provider.name.clone());
    let inner = anyhow::Error::from(http_err);
    let body_read_failed = message.is_some();
    let inner = match message {
        None => inner,
        Some(read_msg) => inner.context(format!(
            "{} error reading response body: {read_msg}",
            provider.name
        )),
    };

    let class = crate::providers::failure_class(
        crate::providers::error_class::classify_err(&inner),
        body_read_failed,
    );
    scoped_metadata_error(inner, class, &body, retry_after_ms)
}

/// Recognize a provider error object carried inside a 2xx response body.
///
/// OpenRouter documents that once the provider has sent response headers, every later failure is
/// reported in the body with status 200 — e.g. `{"error":{"code":400,"message":"…"}}`. The typed
/// [`ApiChatResponse`] parse fails on that shape (it requires `choices`), so without this check the
/// failure becomes [`FailureClass::Parse`] and the retry ladder burns every attempt — roughly ten
/// minutes plus billing — on a rejection that can never succeed.
///
/// `None` when the body is not JSON or carries no non-null top-level `error`, which keeps the
/// existing truncation/parse/no-response classification for ordinary bodies.
#[must_use]
fn provider_error_call(
    provider: &OpenAiCompatibleProvider,
    body: &str,
    retry_after_ms: Option<u64>,
) -> Option<ScopedCallError> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let error = value.get("error").filter(|error| !error.is_null())?;

    // Prefer the provider's own numeric status; a code outside the HTTP error range (or a string
    // code) is not a status, so fall back to what the body's vocabulary implies.
    let status = error
        .get("code")
        .and_then(serde_json::Value::as_u64)
        .and_then(|code| u16::try_from(code).ok())
        .filter(|code| (400..=599).contains(code))
        .unwrap_or_else(|| crate::providers::error_class::implied_status(body));

    let inner = anyhow::Error::from(HttpError::new(
        status,
        body.to_string(),
        provider.name.clone(),
    ))
    .context(format!(
        "{} reported an error inside a successful (2xx) response body",
        provider.name
    ));
    let class =
        crate::providers::failure_class(crate::providers::error_class::classify_err(&inner), false);
    Some(scoped_metadata_error(inner, class, body, retry_after_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::test_request;
    use crate::util::test::tiny_png_data_uri;
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    #[tokio::test]
    async fn chat_without_key_attempts_request() {
        let p = OpenAiCompatibleProvider::new("Local", "http://127.0.0.1:1", None);
        let result = p
            .chat_scoped(test_request(vec![ChatMessage::user("hello")], None))
            .await;
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            !err_msg.contains("API key not set"),
            "should not get credential error, got: {err_msg}"
        );
    }

    /// Provider routing is OpenRouter-only: asserted on
    /// the serialized request body at the builder choke point — the block is
    /// sent for the default endpoint when a provider is pinned (exactly one,
    /// with fallbacks disabled), suppressed entirely when it is not, and
    /// suppressed for a custom endpoint,
    /// while `reasoning_effort` is sent unchanged to the default endpoint and
    /// translated per model family on custom endpoints.
    #[test]
    fn provider_routing_block_suppressed_for_custom_endpoint() {
        let mut request = test_request(vec![ChatMessage::user("hello")], None);
        request.provider = Some("deepseek".to_string());
        request.reasoning_effort = Some("xhigh".to_string());

        // Default endpoint → routing block present, reasoning_effort present.
        let or_provider = OpenAiCompatibleProvider::new(
            "OpenRouter",
            crate::config::DEFAULT_PROVIDER_ENDPOINT,
            Some("sk-or"),
        );
        let or_body = serialized_body(&or_provider, &request);
        assert!(
            or_body.contains("\"provider\""),
            "default endpoint must send the provider block: {or_body}"
        );
        assert!(
            or_body.contains("\"order\":[\"deepseek\"]"),
            "the pinned provider must be inside the block: {or_body}"
        );
        assert!(
            or_body.contains("xhigh"),
            "reasoning_effort must be sent to the default endpoint: {or_body}"
        );

        // Default endpoint without routing sends no provider block at all.
        let mut no_routing = test_request(vec![ChatMessage::user("hello")], None);
        no_routing.provider = None;
        let no_routing_body = serialized_body(&or_provider, &no_routing);
        assert!(
            !no_routing_body.contains("\"provider\""),
            "no provider block when no provider is pinned: {no_routing_body}"
        );

        // Custom endpoint → routing block suppressed; reasoning_effort is
        // translated for the custom endpoint's model family.
        // The 'test' model matches no family → fallback → xhigh→max.
        let custom_provider =
            OpenAiCompatibleProvider::new("Custom endpoint", "http://localhost:8080/v1", None);
        let custom_body = serialized_body(&custom_provider, &request);
        assert!(
            !custom_body.contains("\"provider\""),
            "custom endpoint must not receive the OpenRouter routing block: {custom_body}"
        );
        assert!(
            custom_body.contains("\"reasoning_effort\":\"max\""),
            "custom endpoints must receive the translated reasoning effort (fallback 'test' model: xhigh→max): {custom_body}"
        );
        assert!(
            !custom_body.contains("xhigh"),
            "custom endpoints must not receive the untranslated effort: {custom_body}"
        );
    }

    /// Serialize a chat request through the real builder, so assertions run on the exact bytes a
    /// provider would receive.
    fn serialized_body(
        provider: &OpenAiCompatibleProvider,
        request: &ProviderChatRequest,
    ) -> String {
        let req = built_request(provider, request);
        String::from_utf8(
            req.body()
                .expect("full body")
                .as_bytes()
                .expect("bytes")
                .to_vec(),
        )
        .expect("utf8 body")
    }

    /// The request the provider would actually send, headers included.
    fn built_request(
        provider: &OpenAiCompatibleProvider,
        request: &ProviderChatRequest,
    ) -> reqwest::Request {
        provider
            .build_http_request_with_client(provider.http_client(), request)
            .build()
            .expect("request builds")
    }

    /// A request belonging to the conversation `agent_id` names.
    fn conversation_request(agent_id: &str) -> ProviderChatRequest {
        let mut request = test_request(vec![ChatMessage::user("hello")], None);
        request.meta = Some(crate::ChatRequestMeta {
            purpose: "agent",
            agent_id: agent_id.to_string(),
            role: "assistant".to_string(),
            workspace: "personal".to_string(),
            ticket_id: None,
        });
        request
    }

    fn session_of(
        provider: &OpenAiCompatibleProvider,
        request: &ProviderChatRequest,
    ) -> Option<HeaderValue> {
        built_request(provider, request)
            .headers()
            .get(OPENCODE_SESSION_HEADER)
            .cloned()
    }

    fn gateway() -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new("OpenCode", "https://opencode.ai/zen/go/v1", None)
    }

    /// The gateway refuses a request with no `x-opencode-session` and keys its caching and routing
    /// on the value, so every request of one conversation carries that conversation's stored
    /// identifier and another conversation carries another value.
    #[test]
    fn the_opencode_session_header_is_the_conversations_stored_identity() {
        let gateway = gateway();
        let first = conversation_request("Виктория_personal:assistant");

        let value = session_of(&gateway, &first).expect("the gateway needs the header");
        assert_eq!(
            value.as_bytes(),
            "Виктория_personal:assistant".as_bytes(),
            "the stored identifier travels as itself, a non-ASCII account name included"
        );

        // Another request of the same conversation — a later turn, a retry, the summarisation of it
        // — carries the same stored identifier, whatever its own body says.
        let mut later_turn = conversation_request("Виктория_personal:assistant");
        later_turn.messages = vec![ChatMessage::user(
            "a later turn, after a retry and a compaction",
        )];
        assert_eq!(session_of(&gateway, &later_turn), Some(value.clone()));
        assert_eq!(
            session_of(&gateway, &conversation_request("admin_personal:assistant")),
            Some(HeaderValue::from_static("admin_personal:assistant")),
            "another conversation is another value"
        );
    }

    /// Only the gateway's host gets the header: its documentation names several path shapes for one
    /// service, so the match is on the host, and no other endpoint is sent a session it never asked
    /// for. The base the provider picker stores is the pay-as-you-go one.
    #[test]
    fn only_the_opencode_host_receives_the_session_header() {
        for endpoint in [
            "https://opencode.ai",
            "https://opencode.ai/inference/openai/v1",
            "https://opencode.ai/inference/go/openai/v1",
            "https://opencode.ai/zen/v1",
            "https://opencode.ai/zen/go/v1",
        ] {
            assert!(is_opencode_endpoint(endpoint), "{endpoint} is the gateway");
        }
        for endpoint in [
            "https://api.example.com/zen/go/v1",
            "https://opencode.ai.example.com/v1",
            "http://127.0.0.1:8080/v1",
            "not a url",
        ] {
            assert!(!is_opencode_endpoint(endpoint), "{endpoint} is not");
        }

        let openrouter = OpenAiCompatibleProvider::new(
            "OpenRouter",
            crate::config::DEFAULT_PROVIDER_ENDPOINT,
            None,
        );
        assert_eq!(
            session_of(
                &openrouter,
                &conversation_request("admin_personal:assistant")
            ),
            None,
            "a request to another provider carries no session header"
        );
    }

    /// The three requests that are not conversations (the warmup's GET, the model catalogue, the
    /// benchmark) have no identity of their own, and nothing is invented for them.
    #[test]
    fn a_request_without_a_conversation_invents_no_identity() {
        let gateway = gateway();
        let plain = test_request(vec![ChatMessage::user("hello")], None);
        assert_eq!(session_of(&gateway, &plain), None, "no metadata, no header");
        assert_eq!(
            session_of(&gateway, &conversation_request("")),
            None,
            "an empty value is refused by the gateway, so it is not sent"
        );
    }

    /// A stored identifier can hold a byte no header carries; it is percent-encoded rather than
    /// dropped, so the value is still the stored identity and a reversible decoding gets it back.
    #[test]
    fn a_control_byte_in_a_stored_identity_is_percent_encoded() {
        assert_eq!(session_header_value("a\nb").as_bytes(), b"a%0Ab");
        assert_eq!(
            session_header_value("admin_personal:assistant").as_bytes(),
            b"admin_personal:assistant"
        );
    }

    /// Every model request names the product and the version it is running, and the two fixed
    /// headers OpenRouter reads ride along untouched.
    #[test]
    fn the_client_presents_the_product_and_its_fixed_headers() {
        let fixed = std::collections::HashMap::from([
            ("X-Title".to_string(), "MahBot".to_string()),
            (
                "HTTP-Referrer".to_string(),
                "https://github.com/edezhic/mahbot".to_string(),
            ),
        ]);
        let provider = OpenAiCompatibleProvider::new(
            "OpenRouter",
            crate::config::DEFAULT_PROVIDER_ENDPOINT,
            None,
        )
        .with_extra_headers(fixed);

        let headers = provider.default_headers();
        assert_eq!(
            headers[reqwest::header::USER_AGENT],
            crate::util::http::USER_AGENT
        );
        assert_eq!(headers["X-Title"], "MahBot");
        assert_eq!(
            headers["HTTP-Referrer"],
            "https://github.com/edezhic/mahbot"
        );
    }

    /// A request whose every free-text channel carries a synthetic control token: user content,
    /// assistant content and replayed reasoning, tool-call arguments, a tool result, a tool
    /// description, and a nested parameter description.
    fn control_token_request() -> ProviderChatRequest {
        let assistant_frame = serde_json::json!({
            "content": "answer <|image|>",
            "reasoning_content": "thinking <|image|>",
            "tool_calls": [{
                "id": "call_1",
                "name": "probe",
                "arguments": { "note": "arg <|image|>" },
            }],
        })
        .to_string();
        let messages = vec![
            ChatMessage::user("hello <|image|>"),
            ChatMessage::assistant(assistant_frame),
            ChatMessage::tool_result("call_1", "result <|image|>"),
        ];
        let tools = vec![ToolSpec {
            name: "probe".to_string(),
            description: "desc <|image|>".to_string(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "note": { "type": "string", "description": "nested <|image|>" }
                }
            }),
        }];
        test_request(messages, Some(tools))
    }

    /// The builder is the single outbound boundary: no text channel may carry a control token, and
    /// the rewrite must leave the body valid JSON (the tool-call arguments string included).
    #[test]
    fn outbound_request_neutralizes_every_text_channel() {
        let provider =
            OpenAiCompatibleProvider::new("Test", "http://localhost:8080/v1", Some("sk-test"));
        let body = serialized_body(&provider, &control_token_request());

        assert!(
            !body.contains("<|"),
            "no control token may leave the product: {body}"
        );
        assert_eq!(
            body.matches(control_token::PLACEHOLDER).count(),
            7,
            "every text channel must be rewritten: {body}"
        );

        let parsed: serde_json::Value =
            serde_json::from_str(&body).expect("the neutralized body stays valid JSON");
        let arguments = parsed["messages"][1]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .expect("tool-call arguments are a JSON string");
        serde_json::from_str::<serde_json::Value>(arguments)
            .expect("neutralized arguments stay valid JSON");
    }

    /// The substitution is deterministic and idempotent, so rebuilding a request yields the same
    /// bytes (prompt-cache prefix) and re-neutralizing an already-neutralized body is a no-op.
    #[test]
    fn outbound_neutralization_is_idempotent_and_byte_stable() {
        let provider = OpenAiCompatibleProvider::new("Test", "http://localhost:8080/v1", None);
        let request = control_token_request();

        assert_eq!(
            serialized_body(&provider, &request),
            serialized_body(&provider, &request),
            "the retry ladder must re-send byte-identical bodies"
        );

        let payload = || ChatCompletionRequest {
            model: request.model.clone(),
            messages: OpenAiCompatibleProvider::convert_messages_for_native(&request.messages),
            max_tokens: request.max_tokens,
            tools: OpenAiCompatibleProvider::convert_tool_specs(request.tools.as_deref()),
            tool_choice: Some("auto".to_string()),
            extra: serde_json::Map::new(),
        };
        let once = serde_json::to_string(&payload().neutralized()).expect("serializes");
        let twice =
            serde_json::to_string(&payload().neutralized().neutralized()).expect("serializes");
        assert_eq!(
            once, twice,
            "neutralizing an already-neutralized body changes nothing"
        );
    }

    /// A provider error object inside a 2xx body is a rejection, not a malformed envelope: the
    /// class must be terminal for content refusals and retryable for upstream failures.
    #[test]
    fn provider_error_call_classifies_an_error_object_inside_a_2xx_body() {
        let provider = OpenAiCompatibleProvider::new("Test", "http://localhost:8080/v1", None);

        let content = provider_error_call(
            &provider,
            r#"{"error":{"code":400,"message":"image special token is not allowed"}}"#,
            None,
        )
        .expect("an in-body error is a call failure");
        assert_eq!(content.class, FailureClass::ContentRejection);

        let transport = provider_error_call(
            &provider,
            r#"{"error":{"code":503,"message":"upstream unavailable"}}"#,
            None,
        )
        .expect("an in-body error is a call failure");
        assert_eq!(transport.class, FailureClass::Transport);

        let guardrail = provider_error_call(
            &provider,
            r#"{"error":{"code":403,"message":"blocked by guardrail"}}"#,
            None,
        )
        .expect("an in-body error is a call failure");
        assert_eq!(guardrail.class, FailureClass::Guardrail);

        // No code of its own: only a content rejection is inferred from the wording, so a body that
        // merely names a guardrail is an output-production failure and keeps retrying.
        let uncoded = provider_error_call(
            &provider,
            r#"{"error":{"message":"blocked by guardrail"}}"#,
            None,
        )
        .expect("an in-body error is a call failure");
        assert_eq!(uncoded.class, FailureClass::Transport);

        assert!(
            provider_error_call(
                &provider,
                r#"{"choices":[{"message":{"content":"ok"}}]}"#,
                None
            )
            .is_none(),
            "a plain success body is not an error"
        );
        assert!(
            provider_error_call(&provider, "not json at all", None).is_none(),
            "a non-JSON body is not an error envelope"
        );
    }

    /// The error body is handed back into the failure trail, so [`HttpError::new`] masks a control
    /// token before the chain is built — and the Retry-After header survives an in-body 429.
    #[test]
    fn provider_error_call_masks_control_tokens_in_the_failure_trail() {
        let provider = OpenAiCompatibleProvider::new("Test", "http://localhost:8080/v1", None);
        let body = r#"{"error":{"code":400,"message":"image special token <|image|> rejected"}}"#;
        let rejection = provider_error_call(&provider, body, Some(5_000)).expect("in-body error");

        assert_eq!(rejection.class, FailureClass::ContentRejection);
        assert_eq!(rejection.record.retry_after_ms, Some(5_000));
        let chain = format!("{:#}", rejection.inner);
        assert!(
            !chain.contains("<|"),
            "the body is masked at HttpError construction: {chain}"
        );
        assert!(!rejection.record.error_chain.contains("<|"));
        assert!(chain.contains(control_token::PLACEHOLDER));
    }

    /// Full model-family × effort translation table for custom endpoints
    /// every family, the fallback, unmapped-effort passthrough,
    /// field-shape dominance for MiMo/MiniMax, family over-capture of older
    /// siblings, case-insensitivity, and first-match-wins ordering. Also
    /// asserts requirement 2: the OpenRouter path stays byte-identical
    /// ("xhigh"/"high" unchanged) for every case.
    #[expect(clippy::too_many_lines)] // exhaustive translation table fixture
    #[test]
    fn reasoning_translation_table_for_custom_endpoints() {
        use ReasoningFields::{Effort, Omit, ThinkingEnabled};

        // (label, model, effort, expected fields on a custom endpoint)
        let cases: &[(&str, &str, &str, ReasoningFields)] = &[
            // deepseek (v4): xhigh→max, high→high.
            (
                "deepseek v4 xhigh",
                "deepseek/deepseek-v4-pro-0813",
                "xhigh",
                Effort("max".into()),
            ),
            (
                "deepseek v4 high",
                "deepseek/deepseek-v4-pro-0813",
                "high",
                Effort("high".into()),
            ),
            // Older deepseek v3 still matches the family (documented
            // over-capture — no version-specific handling).
            (
                "deepseek v3 (older sibling, family match)",
                "deepseek/deepseek-v3",
                "xhigh",
                Effort("max".into()),
            ),
            // kimi (k3): xhigh→max, high→high.
            (
                "kimi k3 xhigh",
                "moonshotai/kimi-k3",
                "xhigh",
                Effort("max".into()),
            ),
            (
                "kimi k3 high",
                "moonshotai/kimi-k3",
                "high",
                Effort("high".into()),
            ),
            // glm (5.x): xhigh→max, high→high.
            (
                "glm 5.3 xhigh",
                "zai-org/glm-5.3",
                "xhigh",
                Effort("max".into()),
            ),
            (
                "glm 5.3 high",
                "zai-org/glm-5.3",
                "high",
                Effort("high".into()),
            ),
            // hy3 (Tencent): xhigh→high, high→low.
            (
                "hy3 xhigh",
                "tencent/hunyuan-hy3",
                "xhigh",
                Effort("high".into()),
            ),
            (
                "hy3 high",
                "tencent/hunyuan-hy3",
                "high",
                Effort("low".into()),
            ),
            // muse-spark: xhigh→xhigh, high→high.
            (
                "muse-spark xhigh",
                "meta/muse-spark-1.2",
                "xhigh",
                Effort("xhigh".into()),
            ),
            (
                "muse-spark high",
                "meta/muse-spark-1.2",
                "high",
                Effort("high".into()),
            ),
            // grok: xhigh→xhigh, high→high.
            (
                "grok xhigh",
                "x-ai/grok-4.6",
                "xhigh",
                Effort("xhigh".into()),
            ),
            ("grok high", "x-ai/grok-4.6", "high", Effort("high".into())),
            // gemini 3.7 Flash: xhigh→high, high→medium.
            (
                "gemini xhigh",
                "google/gemini-3.7-flash",
                "xhigh",
                Effort("high".into()),
            ),
            (
                "gemini high",
                "google/gemini-3.7-flash",
                "high",
                Effort("medium".into()),
            ),
            // MiMo: field-shape dominates — thinking:{type:enabled}, no
            // effort — for ANY present effort value (incl. theoretical
            // medium/low/minimal/none).
            ("mimo xhigh", "xiaomi/mimo", "xhigh", ThinkingEnabled),
            (
                "mimo medium (field-shape dominates)",
                "xiaomi/mimo-7b",
                "medium",
                ThinkingEnabled,
            ),
            // MiniMax: omit everything for ANY present effort value (M3
            // thinking is on by default on the OpenAI-compatible endpoint).
            ("minimax m3 xhigh", "minimax/minimax-m3", "xhigh", Omit),
            (
                "minimax m3 low (field-shape dominates)",
                "minimax/minimax-m3",
                "low",
                Omit,
            ),
            // Older minimax m2.x still matches the family (documented over-capture).
            (
                "minimax m2.1 (older sibling, family match)",
                "minimax/minimax-m2.1",
                "high",
                Omit,
            ),
            // Fallback (unknown families, incl. GPT models): xhigh→max,
            // high→high; unmapped values pass through unchanged.
            (
                "fallback gpt xhigh",
                "openai/gpt-5.6",
                "xhigh",
                Effort("max".into()),
            ),
            (
                "fallback high",
                "openai/gpt-4.1",
                "high",
                Effort("high".into()),
            ),
            (
                "fallback medium passes through",
                "openai/gpt-5.6",
                "medium",
                Effort("medium".into()),
            ),
            (
                "fallback none passes through",
                "openai/gpt-5.6",
                "none",
                Effort("none".into()),
            ),
            // Unmapped effort passes through for effort-bearing families too.
            (
                "deepseek medium passes through",
                "deepseek/deepseek-v4",
                "medium",
                Effort("medium".into()),
            ),
            (
                "gemini minimal passes through",
                "google/gemini-3.7-flash",
                "minimal",
                Effort("minimal".into()),
            ),
            // Case-insensitive family detection.
            (
                "DeepSeek case-insensitive",
                "DEEPSEEK/deepseek-v4",
                "xhigh",
                Effort("max".into()),
            ),
            // First-match-wins ordering: 'deepseek-hy3' matches deepseek
            // first (family declaration order).
            (
                "deepseek-hy3 first-match deepseek",
                "deepseek-hy3",
                "xhigh",
                Effort("max".into()),
            ),
        ];

        let custom_endpoint = "http://localhost:8080/v1";
        for (label, model, effort, expected) in cases {
            let actual = reasoning_fields_for_request(custom_endpoint, model, Some(effort));
            assert_eq!(&actual, expected, "{label}: model={model} effort={effort}");
        }

        // No effort (None or empty) → no reasoning fields on either endpoint.
        assert_eq!(
            reasoning_fields_for_request(custom_endpoint, "deepseek/deepseek-v4", None),
            Omit
        );
        assert_eq!(
            reasoning_fields_for_request(custom_endpoint, "deepseek/deepseek-v4", Some("")),
            Omit
        );
        assert_eq!(
            reasoning_fields_for_request(
                crate::config::DEFAULT_PROVIDER_ENDPOINT,
                "deepseek/deepseek-v4",
                None
            ),
            Omit
        );

        // The OpenRouter path stays byte-identical: every
        // family/effort passes through unchanged (no translation).
        let or_endpoint = crate::config::DEFAULT_PROVIDER_ENDPOINT;
        for (label, model, effort, _) in cases {
            assert_eq!(
                reasoning_fields_for_request(or_endpoint, model, Some(effort)),
                Effort(effort.to_string()),
                "OpenRouter must pass effort through unchanged: {label} model={model}"
            );
        }
    }

    #[test]
    #[expect(clippy::type_complexity)]
    fn resolve_tool_call_name_cases() {
        let cases: &[(&str, Option<&str>, Option<&str>, Option<&str>)] = &[
            (
                "function wins",
                Some("func_name"),
                Some("direct_name"),
                Some("func_name"),
            ),
            (
                "direct fallback",
                None,
                Some("direct_name"),
                Some("direct_name"),
            ),
            ("both none", None, None, None),
            (
                "empty function name",
                Some(""),
                Some("direct_name"),
                Some("direct_name"),
            ),
            (
                "empty direct name",
                Some("func_name"),
                Some(""),
                Some("func_name"),
            ),
            ("both empty", Some(""), Some(""), None),
        ];
        for (name, fn_name, direct_name, expected) in cases {
            assert_eq!(
                resolve_tool_call_name(*fn_name, *direct_name),
                expected.map(String::from),
                "{name}",
            );
        }
    }

    #[test]
    #[expect(clippy::type_complexity)]
    fn resolve_tool_call_arguments_cases() {
        let cases: &[(&str, Option<&str>, Option<&str>, Option<&str>, Option<&str>)] = &[
            (
                "function wins",
                Some(r#"{"key":"func_val"}"#),
                Some(r#"{"key":"direct_val"}"#),
                None,
                Some(r#"{"key":"func_val"}"#),
            ),
            (
                "direct fallback",
                None,
                Some(r#"{"key":"val"}"#),
                None,
                Some(r#"{"key":"val"}"#),
            ),
            ("both none", None, None, None, None),
            (
                "empty function args",
                Some(""),
                Some(r#"{"key":"val"}"#),
                None,
                Some(r#"{"key":"val"}"#),
            ),
            (
                "empty direct args",
                Some(r#"{"key":"val"}"#),
                Some(""),
                None,
                Some(r#"{"key":"val"}"#),
            ),
            ("both empty", Some(""), Some(""), None, None),
            (
                "parameters fallback",
                None,
                None,
                Some(r#"{"command":"pwd"}"#),
                Some(r#"{"command":"pwd"}"#),
            ),
            (
                "string fields empty with parameters",
                Some(""),
                Some(""),
                Some(r#"{"command":"ls"}"#),
                Some(r#"{"command":"ls"}"#),
            ),
            (
                "function wins over parameters",
                Some(r#"{"key":"val"}"#),
                None,
                Some(r#"{"query":"test"}"#),
                Some(r#"{"key":"val"}"#),
            ),
        ];
        for (name, fn_args, direct_args, params_json, expected) in cases {
            let params = params_json.map(|j| serde_json::from_str(j).expect(name));
            assert_eq!(
                resolve_tool_call_arguments(*fn_args, *direct_args, params.as_ref()),
                expected.map(String::from),
                "{name}",
            );
        }
    }

    /// A parsed response keeps the whole turn: the tool call's id and name ride
    /// with the text and with the reasoning delta the model sent — the id is what
    /// the tool result is returned against, so it can never be dropped.
    #[test]
    fn parse_native_response_keeps_the_id_the_text_and_the_reasoning() {
        let call = || ApiToolCall {
            id: Some("call_1".to_string()),
            kind: Some("function".to_string()),
            function: Some(ApiToolCallFunction {
                name: Some("shell".to_string()),
                arguments: Some(r#"{"cmd":"ls"}"#.to_string()),
            }),
            name: None,
            arguments: None,
            parameters: None,
        };

        let message = ResponseMessage {
            content: Some("answer".to_string()),
            reasoning_content: Some("thinking step".to_string()),
            reasoning: None,
            reasoning_details: None,
            tool_calls: Some(vec![call()]),
        };

        let parsed =
            OpenAiCompatibleProvider::parse_native_response(message, None, None, None, None);
        let rc = parsed
            .reasoning
            .as_ref()
            .and_then(|r| r.reasoning_content.clone());
        assert_eq!(rc.as_deref(), Some("thinking step"));
        assert_eq!(parsed.text.as_deref(), Some("answer"));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].id, "call_1");
        assert_eq!(parsed.tool_calls[0].name, "shell");
    }

    #[test]
    fn convert_messages_for_native_maps_tool_result_payload() {
        let input = vec![ChatMessage::tool_result("call_abc", "done")];

        let converted = OpenAiCompatibleProvider::convert_messages_for_native(&input);
        assert_eq!(converted[0].tool_call_id.as_deref(), Some("call_abc"));
        assert!(matches!(
            converted[0].content.as_ref(),
            Some(MessageContent::Text(value)) if value == "done"
        ));
    }

    #[test]
    fn effective_content_optional_never_promotes_reasoning() {
        // Empty content with reasoning → stays empty (the reasoning-only-stop
        // class is recovered by the agent loop, never promoted to visible text).
        let json = r#"{"choices":[{"message":{"content":"","reasoning_content":"Thinking output here"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            ""
        );
        // Null content, reasoning present → stays empty
        let json =
            r#"{"choices":[{"message":{"content":null,"reasoning_content":"Fallback text"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            ""
        );
        // Reasoning present but no content field at all → stays empty
        let json = r#"{"choices":[{"message":{"reasoning_content":"Only thinking"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            ""
        );
        // Normal content, reasoning present → uses content (ignores reasoning)
        let json = r#"{"choices":[{"message":{"content":"Normal response","reasoning_content":"Should be ignored"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            "Normal response"
        );
        // Content only think tags → empty (think tags are reasoning, not content)
        let json = r#"{"choices":[{"message":{"content":"<think>secret</think>","reasoning_content":"Fallback text"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            ""
        );
        // Think tags plus visible text → visible text only
        let json =
            r#"{"choices":[{"message":{"content":"<think>secret</think>\nVisible answer"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            "Visible answer"
        );
        // Both absent → empty
        let json = r#"{"choices":[{"message":{}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            ""
        );
        // Normal model without reasoning_content
        let json = r#"{"choices":[{"message":{"content":"Hello from Venice!"}}]}"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert!(resp.choices[0].message.reasoning_content.is_none());
        assert_eq!(
            resp.choices[0]
                .message
                .effective_content_optional()
                .unwrap_or_default(),
            "Hello from Venice!"
        );
    }

    #[test]
    #[expect(clippy::type_complexity)]
    fn parse_image_markers_cases() {
        // Shared check for rows where markers must stay verbatim: the cleaned
        // text equals the original input (which has no surrounding whitespace
        // for `parse_image_markers`'s `trim()` to affect) and extracts no refs.
        let assert_input = |cleaned: &str, refs: &[String], name: &str, input: &str| {
            assert_eq!(cleaned, input, "case: {name}");
            assert!(refs.is_empty(), "case: {name}");
        };

        let uri = tiny_png_data_uri();

        // Build a truncated-PNG marker (valid magic + IHDR, no IDAT) for the
        // `rejects_truncated_raster` case.
        let truncated_uri = {
            let b64 = uri
                .strip_prefix("data:image/png;base64,")
                .expect("tiny png uri");
            let bytes = STANDARD.decode(b64).expect("tiny png base64");
            let truncated = &bytes[..bytes.len().min(33)];
            format!("data:image/png;base64,{}", STANDARD.encode(truncated))
        };

        let cases: Vec<(&str, String, Box<dyn Fn(&str, &[String], &str, &str)>)> = vec![
            (
                "extracts_data_uri_keeps_url_marker",
                format!("Check this [IMAGE:{uri}] and this [IMAGE:https://example.com/b.jpg]"),
                {
                    let uri = uri.clone();
                    Box::new(move |cleaned, refs, name, _input| {
                        // Only the data-URI marker is extracted/stripped; the
                        // remote-URL marker stays as inert literal text (the
                        // provider cannot download it, so it is never an image part).
                        assert_eq!(
                            cleaned,
                            "Check this  and this [IMAGE:https://example.com/b.jpg]",
                            "case: {name}"
                        );
                        assert_eq!(refs.len(), 1, "case: {name}");
                        assert_eq!(refs[0], uri, "case: {name}");
                    })
                },
            ),
            (
                "keeps_invalid_empty_marker",
                "hello [IMAGE:] world".to_string(),
                Box::new(|cleaned, refs, name, _input| {
                    assert_eq!(cleaned, "hello [IMAGE:] world", "case: {name}");
                    assert!(refs.is_empty(), "case: {name}");
                }),
            ),
            // Stripping native `[IMAGE:]` payloads from history messages leaves
            // only the text portion — those markers never reach the provider
            // as text; the marker scan (and native image-part conversion)
            // consumes them first.
            (
                "strips_markers_leaving_caption",
                format!("[IMAGE:{uri}]\n\nDescribe this screenshot"),
                {
                    let uri = uri.clone();
                    Box::new(move |cleaned, refs, name, _input| {
                        assert_eq!(cleaned, "Describe this screenshot", "case: {name}");
                        assert_eq!(refs.len(), 1, "case: {name}");
                        assert_eq!(refs[0], uri, "case: {name}");
                    })
                },
            ),
            // An image-only message (no caption) should produce an empty string
            // after marker stripping, so callers can drop it from history.
            (
                "image_only_message_becomes_empty",
                format!("[IMAGE:{uri}]"),
                Box::new(|cleaned, refs, name, _input| {
                    assert!(cleaned.is_empty(), "case: {name}");
                    assert_eq!(refs.len(), 1, "case: {name}");
                }),
            ),
            // Non-IMAGE markers (AUDIO, VIDEO) and non-native IMAGE markers
            // (file paths, prose placeholders) are preserved verbatim in the
            // cleaned output. This test covers the mixed case to prevent
            // regression of the preservation behaviour.
            (
                "preserves_audio_and_video_markers",
                "[AUDIO:/tmp/sound.mp3] Listen to this [VIDEO:/tmp/clip.mp4] and [IMAGE:/tmp/img.png]".to_string(),
                Box::new(assert_input),
            ),
            // Prose placeholders written as `[IMAGE:...]` / `[IMAGE:path]` /
            // ellipsis data-URIs must stay in the text — they are not image
            // payloads and must not become `image_url` parts (DeepSeek rejects
            // them as unsupported).
            (
                "keeps_prose_placeholders",
                concat!(
                    "tool, command, [IMAGE:...] marker, or [IMAGE:path] syntax, ",
                    "or [IMAGE:data:image/...;base64,...], ",
                    "or [IMAGE:data:image/jpeg;base64,...], ",
                    "or [IMAGE:data:image/png;base64,abcd]",
                )
                .to_string(),
                Box::new(assert_input),
            ),
            // A truncated PNG (valid magic + IHDR, no IDAT) must stay in the
            // text — DeepSeek rejects it as an unsupported/invalid image.
            (
                "rejects_truncated_raster",
                format!("[IMAGE:{truncated_uri}]"),
                Box::new(assert_input),
            ),
        ];

        for (name, input, check) in cases {
            let (cleaned, refs) = parse_image_markers(&input);
            check(&cleaned, &refs, name, &input);
        }
    }

    /// The picture cap holds at the wire: a conversation over the cap serializes at most
    /// [`crate::session::SUMMARIZATION_IMAGE_COUNT`] image parts, and the newest picture is one of
    /// them.
    #[test]
    fn the_picture_cap_bounds_the_image_parts_a_request_serializes() {
        let uri = tiny_png_data_uri();
        let total = crate::session::SUMMARIZATION_IMAGE_COUNT + 11;
        let mut messages: Vec<ChatMessage> = (0..total)
            .map(|serial| ChatMessage::user(format!("shot {serial} [IMAGE:{uri}]")))
            .collect();
        crate::session::image_cap::apply(&mut messages, None);

        let image_parts = |message: &ChatMessage| {
            serde_json::to_value(to_message_content(message.role, &message.content))
                .unwrap()
                .as_array()
                .map_or(0, |parts| {
                    parts
                        .iter()
                        .filter(|part| part["type"] == "image_url")
                        .count()
                })
        };
        let parts: usize = messages.iter().map(image_parts).sum();
        assert!(
            parts <= crate::session::SUMMARIZATION_IMAGE_COUNT,
            "{parts}"
        );
        assert_eq!(
            parts,
            total - 2 * crate::session::image_cap::RETIRE_BATCH,
            "two whole batches stepped aside"
        );
        assert_eq!(image_parts(&messages[total - 1]), 1, "the newest is sent");
        assert_eq!(image_parts(&messages[0]), 0, "the oldest is the note");
    }

    /// A user turn's `[IMAGE:<data uri>]` marker is the image itself: it becomes an
    /// OpenAI image part with the prose around it as text, in any casing, and the
    /// same turn converted for the native frame carries the same part. A marker
    /// that holds no image stays text, and no role other than the user's is ever
    /// turned into parts.
    #[test]
    fn user_image_markers_become_image_parts() {
        let uri = tiny_png_data_uri();

        // `to_message_content` for a user turn, in either casing.
        for token in ["IMAGE", "image"] {
            let content = format!("Describe this\n\n[{token}:{uri}]");
            let value = serde_json::to_value(to_message_content(ChatRole::User, &content)).unwrap();
            let parts = value
                .as_array()
                .expect("multimodal content should be an array");
            assert_eq!(parts.len(), 2);
            assert_eq!(parts[0]["type"], "text");
            assert_eq!(parts[0]["text"], "Describe this");
            assert_eq!(parts[1]["type"], "image_url");
            assert_eq!(parts[1]["image_url"]["url"], uri);
        }

        // A prose marker and a payload in one turn: the prose stays text.
        let content = format!("see [IMAGE:...] and [IMAGE:{uri}]");
        let value = serde_json::to_value(to_message_content(ChatRole::User, &content)).unwrap();
        let parts = value.as_array().expect("mixed content should be an array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "see [IMAGE:...] and");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(parts[1]["image_url"]["url"], uri);

        // Only the user's turn becomes parts.
        let value = serde_json::to_value(to_message_content(
            ChatRole::System,
            "You are a helpful assistant.",
        ))
        .unwrap();
        assert_eq!(value, serde_json::json!("You are a helpful assistant."));

        // The native frame of the same turn.
        let input = vec![ChatMessage::user(format!(
            "System primer [IMAGE:{uri}] user turn"
        ))];
        let converted = OpenAiCompatibleProvider::convert_messages_for_native(&input);
        assert_eq!(converted.len(), 1);
        assert_eq!(converted[0].role, "user");
        assert!(matches!(
            converted[0].content.as_ref(),
            Some(MessageContent::Parts(parts))
                if parts.iter().any(|p| matches!(
                    p,
                    MessagePart::ImageUrl { image_url }
                        if image_url.url == uri
                ))
        ));
    }

    /// Tool calls reach the caller as the envelope carried them: each keeps its
    /// function name and the argument JSON verbatim, and several calls in one answer
    /// stay in the order the model wrote them — a reordering would pair a result with
    /// the wrong call.
    #[test]
    fn tool_calls_are_assembled_from_the_envelope() {
        let single = r#"{
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"location\":\"London\"}"
                        }
                    }]
                }
            }]
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(single).unwrap();
        let msg = &resp.choices[0].message;
        assert!(msg.content.is_none());
        let tool_calls = msg.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(
            tool_calls[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );
        assert_eq!(
            tool_calls[0]
                .function
                .as_ref()
                .unwrap()
                .arguments
                .as_deref(),
            Some("{\"location\":\"London\"}")
        );

        let both = r#"{
            "choices": [{
                "message": {
                    "content": "I'll check both.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": "{\"location\":\"London\"}"
                            }
                        },
                        {
                            "type": "function",
                            "function": {
                                "name": "get_time",
                                "arguments": "{\"timezone\":\"UTC\"}"
                            }
                        }
                    ]
                }
            }]
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(both).unwrap();
        let msg = &resp.choices[0].message;
        assert_eq!(msg.content.as_deref(), Some("I'll check both."));
        let tool_calls = msg.tool_calls.as_ref().unwrap();
        assert_eq!(tool_calls.len(), 2);
        assert_eq!(
            tool_calls[0].function.as_ref().unwrap().name.as_deref(),
            Some("get_weather")
        );
        assert_eq!(
            tool_calls[1].function.as_ref().unwrap().name.as_deref(),
            Some("get_time")
        );
    }

    /// Token accounting: the prompt and completion counts the provider reports
    /// are what `stats` and the session's 200k summarization trigger read.
    #[test]
    fn api_response_parses_usage() {
        let json = r#"{
            "choices": [{"message": {"content": "Hello"}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 60}
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        let usage = resp.usage.unwrap();
        assert_eq!(usage.prompt_tokens, Some(150));
        assert_eq!(usage.completion_tokens, Some(60));
    }

    #[test]
    fn cache_tokens_normalized_for_both_provider_shapes() {
        // OpenRouter: only cached_tokens reported — miss is computed.
        let (cached, miss) = normalize_cache_tokens(Some(90), None, None, Some(150));
        assert_eq!(cached, Some(90));
        assert_eq!(miss, Some(60));
        // DeepSeek: both sides native — no computation needed.
        let (cached, miss) = normalize_cache_tokens(None, Some(90), Some(60), Some(150));
        assert_eq!(cached, Some(90));
        assert_eq!(miss, Some(60));
        // Unknown prompt total — miss stays unknown.
        let (cached, miss) = normalize_cache_tokens(Some(90), None, None, None);
        assert_eq!(cached, Some(90));
        assert_eq!(miss, None);
    }

    /// The usage and provenance fields are telemetry, never the answer: what the
    /// provider sent — token counts, cached tokens, billed cost, the fingerprint and
    /// the serving provider — is kept, and a field this product does not understand
    /// (drifted type, or a number serde cannot hold) becomes NULL instead of failing
    /// the envelope, because the retry on identical bytes would only fail again.
    #[test]
    fn envelope_telemetry_never_fails_the_parse() {
        // A full OpenRouter envelope with billed cost, fingerprint and provider.
        let json = r#"{
            "choices": [{"message": {"content": "Hello"}}],
            "provider": "DeepSeek",
            "system_fingerprint": "fp_44709d6fcb",
            "usage": {
                "prompt_tokens": 150,
                "completion_tokens": 60,
                "cost": 0.0012,
                "cost_details": {
                    "upstream_inference_prompt_cost": 0.0008,
                    "upstream_inference_completions_cost": 0.0004
                }
            }
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.system_fingerprint.as_deref(), Some("fp_44709d6fcb"));
        assert_eq!(resp.provider.as_deref(), Some("DeepSeek"));
        let usage = resp.usage.unwrap();
        assert_eq!(usage.prompt_tokens, Some(150));
        assert_eq!(usage.completion_tokens, Some(60));
        assert!((usage.cost.expect("cost") - 0.0012).abs() < 1e-12);
        // Parse→re-serialize normalizes key order (BTreeMap) — the stored
        // TEXT is reference-only; SQL slicing uses cost REAL.
        assert_eq!(
            usage.cost_details.as_ref().map(serde_json::Value::to_string),
            Some(
                r#"{"upstream_inference_completions_cost":0.0004,"upstream_inference_prompt_cost":0.0008}"#
                    .to_string()
            )
        );
        assert_eq!(
            usage
                .cost_details
                .expect("cost_details")
                .pointer("/upstream_inference_prompt_cost")
                .and_then(serde_json::Value::as_f64),
            Some(0.0008)
        );

        // A cache hit strips `openrouter_metadata`, but the top-level `provider`
        // survives — the eviction/backend-switch rows this telemetry exists to
        // attribute must not be NULL.
        let json = r#"{
            "choices": [{"message": {"content": "cached answer"}}],
            "provider": "Friendli",
            "system_fingerprint": "fp_44709d6fcb",
            "usage": {
                "prompt_tokens": 8,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 8},
                "cost": 0.0001
            }
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert_eq!(resp.provider.as_deref(), Some("Friendli"));
        assert_eq!(
            resp.usage
                .unwrap()
                .prompt_tokens_details
                .unwrap()
                .cached_tokens,
            Some(8),
            "the cached-token details are read from the same place"
        );

        // Provider shape drift (fingerprint as a number, cost as a string, provider
        // as a number) yields NULL, not a parse failure.
        let json = r#"{
            "choices": [{"message": {"content": "Hello"}}],
            "provider": 42,
            "system_fingerprint": 42,
            "usage": {"cost": "not-a-number", "cost_details": [1, 2]}
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        assert!(resp.system_fingerprint.is_none());
        assert!(resp.provider.is_none());
        let usage = resp.usage.unwrap();
        assert!(usage.cost.is_none());
        assert!(usage.cost_details.is_some(), "Value accepts any JSON");

        // Missing fields stay None too — a non-OpenRouter endpoint sends none of it.
        let resp: ApiChatResponse =
            serde_json::from_str(r#"{"choices":[{"message":{"content":"x"}}]}"#).unwrap();
        assert!(resp.system_fingerprint.is_none());
        assert!(resp.provider.is_none());
        assert!(resp.usage.is_none());

        // `1e999` is an out-of-range number to serde_json: without the `opt_field`
        // gate on cost_details it would fail the whole envelope.
        let json = r#"{
            "choices": [{"message": {"content": "Hello"}}],
            "usage": {"cost_details": {"upstream_inference_prompt_cost": 1e999}}
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        let usage = resp.usage.unwrap();
        assert!(usage.cost_details.is_none());
        assert!(usage.cost.is_none());
    }

    // reasoning_content pass-through tests

    /// What an assistant turn replays: its reasoning (`reasoning_content` as sent,
    /// or synthesized from the details blocks for a tool call), a content field that
    /// is a string when the turn has no tool call and `null`/omitted — never
    /// invented — when it has one, and a bare-JSON answer left as the plain text it
    /// was rather than blanked into a shape the API rejects.
    #[expect(clippy::too_many_lines)] // one shape per replay rule, in one place
    #[expect(clippy::type_complexity)] // (label, history frame, its own check)
    #[test]
    fn an_assistant_replay_carries_its_reasoning_and_keeps_bare_json() {
        let wire = |history_json: serde_json::Value| {
            let messages = vec![ChatMessage::assistant(history_json.to_string())];
            let native = OpenAiCompatibleProvider::convert_messages_for_native(&messages);
            serde_json::to_value(&native[0]).unwrap()
        };

        let details = serde_json::json!([
            {"type": "reasoning.text", "text": "from details", "format": "x", "index": 0}
        ]);

        let cases: Vec<(&str, serde_json::Value, Box<dyn Fn(&[NativeMessage], &str)>)> = vec![
            (
                "round_trips_reasoning_content",
                serde_json::json!({
                    "content": "I will check",
                    "tool_calls": [{
                        "id": "tc_1",
                        "name": "shell",
                        "arguments": "{\"cmd\":\"ls\"}"
                    }],
                    "reasoning_content": "Let me think about this..."
                }),
                Box::new(|native, name| {
                    assert_eq!(native.len(), 1, "case: {name}");
                    assert_eq!(native[0].role, "assistant", "case: {name}");
                    assert_eq!(
                        native[0].reasoning_content.as_deref(),
                        Some("Let me think about this..."),
                        "case: {name}",
                    );
                    assert!(native[0].tool_calls.is_some(), "case: {name}");
                }),
            ),
            (
                "no_reasoning_content_when_absent",
                serde_json::json!({
                    "content": "I will check",
                    "tool_calls": [{
                        "id": "tc_1",
                        "name": "shell",
                        "arguments": "{\"cmd\":\"ls\"}"
                    }]
                }),
                Box::new(|native, name| {
                    assert_eq!(native.len(), 1, "case: {name}");
                    assert!(native[0].reasoning_content.is_none(), "case: {name}");
                }),
            ),
            (
                "synthesizes_reasoning_content_from_details_for_tool_calls",
                serde_json::json!({
                    "content": "I will check",
                    "tool_calls": [{
                        "id": "tc_1",
                        "name": "shell",
                        "arguments": "{\"cmd\":\"ls\"}"
                    }],
                    "reasoning_details": details.clone(),
                }),
                {
                    let details = details.clone();
                    Box::new(move |native, name| {
                        assert_eq!(native.len(), 1, "case: {name}");
                        assert_eq!(
                            native[0].reasoning_content.as_deref(),
                            Some("from details"),
                            "case: {name}",
                        );
                        assert_eq!(
                            native[0].reasoning_details.as_ref(),
                            Some(&details),
                            "case: {name}",
                        );
                    })
                },
            ),
        ];
        for (name, history_json, check) in cases {
            let messages = vec![ChatMessage::assistant(history_json.to_string())];
            let native = OpenAiCompatibleProvider::convert_messages_for_native(&messages);
            check(&native, name);
        }

        // The content backstop: a frame with no tool call and no reasoning
        // serializes with string content "" (never null/omitted).
        let value = wire(serde_json::json!({"content": null}));
        assert_eq!(value["content"], serde_json::json!(""));
        assert!(value.get("tool_calls").is_none());

        // Tool-call frame with reasoning: content null + tool_calls present.
        let value = wire(serde_json::json!({
            "content": null,
            "tool_calls": [{"id": "tc_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"}],
            "reasoning_content": "think",
        }));
        assert_eq!(value["content"], serde_json::Value::Null, "{value}");
        assert!(value.get("tool_calls").is_some());

        // Tool-call frame without reasoning: content omitted + tool_calls present.
        let value = wire(serde_json::json!({
            "content": null,
            "tool_calls": [{"id": "tc_1", "name": "shell", "arguments": "{\"cmd\":\"ls\"}"}],
        }));
        assert!(value.get("content").is_none(), "{value}");
        assert!(value.get("tool_calls").is_some());

        // A bare-JSON answer stays the text it was on the wire.
        let value = wire(serde_json::json!({"verdict": "bad"}));
        assert_eq!(
            value["content"],
            serde_json::json!({"verdict": "bad"}).to_string()
        );
        assert!(value.get("tool_calls").is_none());
    }
}
