//! Generic OpenAI-compatible provider: one implementation for every API that speaks the
//! `/v1/chat/completions` format.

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
    /// Shared client for warmup and scoped calls: no total request timeout — the 600 s idle timeout
    /// is a chat's only bound.
    http_client: OnceLock<Client>,
}

impl OpenAiCompatibleProvider {
    /// Total timeout for warmup ONLY: a chat has none (600 s idle is its only bound), so an
    /// unreachable endpoint cannot hang warmup forever.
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

    /// Shared HTTP client: no total request timeout (600 s idle is a chat's only bound), 10 s
    /// connect timeout, caller's headers and the product `User-Agent`.
    fn build_client(&self) -> Client {
        crate::util::http::install_crypto_provider();
        Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .default_headers(self.default_headers())
            .build()
            .expect("Failed to build HTTP client — check TLS/network configuration")
    }

    /// Product [`USER_AGENT`] plus the caller's fixed headers (the title and referrer OpenRouter
    /// reads); an unusable caller header is skipped, not fatal.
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

    /// Shared pool for warmup + scoped calls; warmup bounds itself per-request via
    /// [`Self::WARMUP_TOTAL_TIMEOUT`].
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
    /// Telemetry fields are permissive (`opt_field`): a wrong-typed value yields NULL instead of
    /// failing the envelope parse — telemetry never breaks the request path.
    #[serde(default, deserialize_with = "opt_field")]
    system_fingerprint: Option<String>,
    /// Serving upstream provider: OpenRouter's top-level field (undocumented in the API reference)
    /// that survives cache hits, where `openrouter_metadata` is stripped; NULL when omitted.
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
    /// DeepSeek shape: `usage.prompt_cache_hit_tokens` / `prompt_cache_miss_tokens` (sum equals
    /// `prompt_tokens`).
    #[serde(default)]
    prompt_cache_hit_tokens: Option<u64>,
    #[serde(default)]
    prompt_cache_miss_tokens: Option<u64>,
    /// Invoice amount from `usage.cost` (OpenRouter-only).
    #[serde(default, deserialize_with = "opt_field")]
    cost: Option<f64>,
    /// Raw cost breakdown (OpenRouter only); `opt_field`-protected so a pathological value (e.g.
    /// `1e999`, out of range for serde_json) cannot fail the envelope parse.
    #[serde(default, deserialize_with = "opt_field")]
    cost_details: Option<serde_json::Value>,
}

/// Permissive deserializer for optional telemetry: a wrong type (shape drift), a missing field and
/// `null` all yield `None`.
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
    /// A provider error reported inside a 2xx response, alongside any partial content.
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Serialize)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<String>,
    /// Reasoning/thinking models (e.g. Qwen3, GLM-4) may return their output in `reasoning_content`
    /// instead of `content`. Preserved on the response for replay/display — never promoted into
    /// visible text (see [`effective_content_optional`](Self::effective_content_optional)).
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
    /// Visible text, with the ` thinking...</think>` blocks some models embed inline stripped.
    ///
    /// No reasoning fallback: a reasoning-only response stays empty so the agent loop classifies it
    /// early and recovers via bounded continuation
    /// ([`crate::agent::Agent::recover_reasoning_only_stop`]) instead of surfacing
    /// chain-of-thought; reasoning fields are kept separately for replay and display.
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

/// First non-empty of `function.name` and top-level `name`.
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

/// First non-empty of `function.arguments`, top-level `arguments` and `parameters` (DeepSeek sends
/// an object there).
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
    parameters.and_then(|params| serde_json::to_string(params).ok())
}

impl ApiToolCall {
    fn function_name(&self) -> Option<String> {
        resolve_tool_call_name(
            self.function.as_ref().and_then(|f| f.name.as_deref()),
            self.name.as_deref(),
        )
    }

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
    /// Raw reasoning content from thinking models; pass-through for providers that require it in
    /// assistant tool-call history messages.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_details: Option<serde_json::Value>,
}

impl NativeMessage {
    /// Rewrite every text channel this message carries, so a control token that reached the session
    /// history — a reply, a tool result, replayed reasoning — never leaves the product. `ImageUrl`
    /// payloads are untouched (base64 data URIs, not text a model injects into); a tool call's
    /// `arguments` is a JSON *string*, and the plain-ASCII replacement keeps it valid JSON.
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
    /// Neutralize every free-text channel in the outbound body: content, tool-call arguments,
    /// replayed reasoning and the whole tool catalogue — the last through
    /// [`control_token::neutralize_json`], so a `description` and every string in its `parameters`
    /// schema are covered even when the shape drifts. `model`, `tool_choice` and `extra` are
    /// config-derived, never text a model wrote.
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

/// Parse `[IMAGE:…]` markers into cleaned text plus native image payloads.
///
/// Only data-URI payloads decoding to a jpeg/png/webp raster become [`MessagePart::ImageUrl`] and
/// are stripped — gated by the decode-validated
/// [`is_native_data_uri`](crate::channels::contract::media_target::is_native_data_uri), because
/// [`classify_media_image_target`](crate::channels::contract::media_target::classify_media_image_target)
/// would read a local file during serialization. Remote URLs, local paths, prose, fake or truncated
/// data URIs and empty `[IMAGE:]` stay inert text.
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
                // Non-native IMAGE markers, and every AUDIO/VIDEO/FILE marker, stay verbatim.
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

/// Convert a role+content pair into the right [`MessageContent`] variant: only a user turn gets
/// native image payloads beside the cleaned text; every other role is [`MessageContent::Text`]
/// verbatim. This conversion is the only place marker parsing lives.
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
                // Shared fields extracted from a `DecodedNativeHistoryMessage` used to build
                // provider-native message types. Tool calls are returned as `Vec<ToolCall>` so each
                // provider can convert them to its own tool-call type.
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
                    // Backstop: a tool-call-less assistant turn must always carry string content —
                    // an omitted field 400s on some providers.
                    (None, _, false) => Some(MessageContent::Text(String::new())),
                    // Tool-call frames keep today's wire shape (null with reasoning, omitted
                    // without).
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

/// Parse tool-call arguments JSON with repair fallback and fallback to empty object on parse
/// failure.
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

/// Build a [`ProviderToolCall`] from parsed API data, delegating argument parsing and inventing an
/// id when the provider sent none.
#[must_use]
fn make_provider_tool_call(id: Option<String>, name: String, arguments: &str) -> ProviderToolCall {
    let arguments = parse_tool_call_arguments(&name, arguments);
    ProviderToolCall {
        id: id.unwrap_or_else(crate::generate_id),
        name,
        arguments,
    }
}

/// Normalize provider cache tokens into `(cached, miss)`: OpenRouter reports only the hit side, the
/// miss being `prompt_tokens − cached`; DeepSeek reports both and its native miss wins.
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
    /// `finish_reason`, `upstream_provider`, `system_fingerprint` are three consecutive
    /// `Option<String>`s — keep call sites in envelope order.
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

    /// Shared success tail of [`Provider::chat_scoped`]: usage mapping (incl. provider-reported
    /// cache tokens), first-choice extraction, native-response parsing, and the tool-turn debug
    /// log.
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

    /// Build the HTTP request for [`Provider::chat_scoped`] (synchronous; the caller sends it and
    /// owns timeouts).
    ///
    /// Every text channel passes through [`ChatCompletionRequest::neutralized`] here — the single
    /// outbound boundary — and the substitution is deterministic and idempotent, so the retry
    /// ladder's byte-identical prefix (see [`crate::retry`]) holds.
    fn build_http_request_with_client(
        &self,
        client: &Client,
        request: &ProviderChatRequest,
    ) -> RequestBuilder {
        let native = Self::convert_messages_for_native(&request.messages);
        let tool_specs = Self::convert_tool_specs(request.tools.as_deref());

        let mut extra = serde_json::Map::new();

        // OpenRouter provider preferences — OpenRouter-only: the block has no meaning outside
        // OpenRouter, so it is never sent to custom endpoints. It carries exactly the one provider
        // this call is pinned to, with fallbacks disabled, and is only assembled when one is set.
        if crate::config::is_default_endpoint(&self.base_url)
            && let Some(provider) = request.provider.as_deref().and_then(provider_routing_json)
        {
            extra.insert("provider".to_string(), provider);
        }

        // Reasoning effort, family-aware for custom endpoints. The default endpoint stays
        // byte-identical: OpenRouter ignores parameters a model does not list, so no per-model
        // gating is needed and a request never breaks. Custom endpoints get the family's native
        // field/value vocabulary (Ollama 400s on `xhigh`).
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

    /// Attach `x-opencode-session` for the OpenCode gateway, carrying the conversation's stored
    /// identifier — the same value on the first request, every retry and the summarisation. No
    /// metadata at all means no header, never an invented one.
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

    /// Attach the `Authorization: Bearer` header if a credential is configured. Returns the builder
    /// (with or without the header added) for chaining.
    fn attach_auth_header(&self, mut builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(ref credential) = self.credential {
            builder = builder.header("Authorization", format!("Bearer {credential}"));
        }
        builder
    }
}

// The OpenCode gateway's session header

/// The header the gateway refuses a request without (HTTP 400, `MissingSessionID`); its value keys
/// the gateway's caching and routing, so it stays fixed per conversation and differs between them.
const OPENCODE_SESSION_HEADER: &str = "x-opencode-session";

/// Whether an endpoint is the OpenCode gateway: matched by host, never by path, because one service
/// has several documented path shapes (`/inference/openai/v1`, `/inference/go/openai/v1`, `/zen`).
fn is_opencode_endpoint(endpoint: &str) -> bool {
    url::Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host == "opencode.ai" || host.ends_with(".opencode.ai"))
}

/// The conversation identity as a header value: the stored bytes unchanged, since a header carries
/// every byte above 0x1F except 0x7F. A control byte is percent-encoded — a reversible transport
/// encoding — rather than dropped.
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

/// Reasoning-field outcome for a chat-completions request after model-family translation.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ReasoningFields {
    /// Send `reasoning_effort: <value>`.
    Effort(String),
    /// Send `thinking: {"type": "enabled"}` and NO `reasoning_effort` (MiMo).
    ThinkingEnabled,
    /// Send neither `reasoning_effort` nor `thinking` (MiniMax, or no effort).
    Omit,
}

/// Pure, deterministic translation of a role's reasoning effort into the fields a chat-completions
/// endpoint accepts, computed at request-build time so every retry stays byte-identical. No effort
/// → no fields; the default endpoint passes it through unchanged; a custom endpoint gets the family
/// vocabulary.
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

/// Per-family reasoning vocabulary for custom (non-OpenRouter) endpoints, which each accept their
/// own field shapes and values (Ollama 400s on `xhigh`; MiMo and MiniMax have no effort parameter).
/// Detection is a case-insensitive substring match, first match wins in [`ReasoningFamily`] order;
/// no version parsing, so an older sibling (minimax-m2.x, gemini-3.1, …) gets the latest vocabulary
/// and may reject it — an accepted limitation.
#[must_use]
fn translate_for_custom_endpoint(model: &str, effort: &str) -> ReasoningFields {
    let family = detect_family(model);
    match family {
        // MiMo: no reasoning_effort parameter — enable thinking via the `thinking` object instead.
        // The family's field shape dominates for ANY present effort value (incl. theoretical
        // medium/low/minimal/none): there is no effort field to pass through on this family.
        ReasoningFamily::Mimo => ReasoningFields::ThinkingEnabled,
        // MiniMax M3: thinking is on by default on the OpenAI-compatible endpoint, and the family
        // has no reasoning_effort field, so both the effort and the thinking object are omitted for
        // every effort value.
        ReasoningFamily::MiniMax => ReasoningFields::Omit,
        _ => {
            let value = match (family, effort) {
                // hy3 (Tencent): xhigh→high, high→low. Tencent silently raises low→high whenever
                // tools are present, so the one-step-below-max intent is defeated on the hot path —
                // harmless. gemini 3.7 Flash: xhigh→high, high→medium.
                (ReasoningFamily::Hy3 | ReasoningFamily::Gemini, "xhigh") => "high",
                (ReasoningFamily::Hy3, "high") => "low",
                (ReasoningFamily::Gemini, "high") => "medium",
                // deepseek v4 / kimi k3 / glm 5.x: max is the top level. The fallback (any unknown
                // family, incl. GPT models) shares this shape. Accepted residual risk: `max` 400s
                // on OpenAI-native GPT-5.x and strict {low,medium,high}-only servers (vLLM/LM
                // Studio) — Ollama accepts it, so the common self-hosted case is covered.
                (
                    ReasoningFamily::Deepseek
                    | ReasoningFamily::Kimi
                    | ReasoningFamily::Glm
                    | ReasoningFamily::Fallback,
                    "xhigh",
                ) => "max",
                // muse-spark / grok already accept xhigh; every unmapped effort value
                // (medium/low/minimal/none) passes through unchanged for the effort-bearing
                // families.
                _ => effort,
            };
            ReasoningFields::Effort(value.to_string())
        }
    }
}

/// Reasoning-effort vocabulary families, in family-detection order: a case-insensitive substring
/// match on the model name, first match wins, then the fallback.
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
    /// Read failed partway (transport / idle timeout / shutdown). Carries the partial bytes plus a
    /// message for the error trail.
    Failed {
        partial: Vec<u8>,
        message: String,
        class: FailureClass,
    },
}

/// Read a response body chunk-by-chunk with an idle timeout that resets while data flows, abortable
/// via [`crate::shutdown::race_shutdown`]. A stalled chunk is [`FailureClass::TruncatedEnvelope`]
/// (retryable); there is no total timeout, so a body that keeps delivering bytes is never cut.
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

/// Best-effort `finish_reason` from the body: the typed [`ApiChatResponse`] parse first, then a
/// `serde_json::Value` read, which still works on a complete body the typed shape rejected but
/// cannot help one cut mid-JSON.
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
        // Hit the chat completions URL with a GET to pre-warm the shared connection pool
        // (TLS/HTTP2). Per-request 120 s bound so an unreachable endpoint cannot hang; the server
        // will likely return 405 Method Not Allowed, which is fine.
        let url = ensure_chat_completions_url(&self.base_url);
        let builder = self
            .http_client()
            .get(&url)
            .timeout(Self::WARMUP_TOTAL_TIMEOUT);
        let _ = self.attach_auth_header(builder).send().await?;
        Ok(())
    }

    /// Scoped single-attempt chat: one HTTP request, no provider-internal retries, idle-timeout
    /// body reads; no total request timeout — the 600 s idle timeout
    /// ([`crate::retry::DEFAULT_IDLE_TIMEOUT`]) is the only stall bound.
    async fn chat_scoped(
        &self,
        request: ProviderChatRequest,
    ) -> Result<ProviderChatResponse, ScopedCallError> {
        let req_builder = self.build_http_request_with_client(self.http_client(), &request);
        let model = request.model;
        let idle_timeout = crate::retry::DEFAULT_IDLE_TIMEOUT;

        // Send — bounded by the idle timeout (TTFB) A pre-header server stall must not consume an
        // unbounded amount of the retry budget on attempt 1 (burst-shaped recovery needs later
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
        let actual_len = body_bytes.len();
        let body_str = String::from_utf8_lossy_owned(body_bytes);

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
                // Content-length vs actual comparison: equal ⇒ the server finalized a short body;
                // shorter ⇒ framing anomaly (truncated envelope — the same defect class as
                // body-read errors).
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

        // A provider error reported on the choice — next to any partial content — is the same
        // post-header failure, not an answer. Classify the error object alone, so the partial
        // output's wording cannot colour the class.
        if let Some(error) = native_response
            .choices
            .first()
            .and_then(|choice| choice.error.as_ref())
        {
            let body = serde_json::json!({ "error": error }).to_string();
            return Err(provider_error_failure(self, error, &body, retry_after_ms));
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
/// Reads the error body with idle-timeout semantics so a stalled error-body read cannot hang the
/// call, and classifies via the provider error classifier.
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
    let body = String::from_utf8_lossy_owned(body_bytes);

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

/// Recognize a provider error object inside a 2xx body: OpenRouter reports post-header failures
/// with status 200 (`{"error":{...}}`), a shape the typed parse rejects — without this it becomes
/// [`FailureClass::Parse`] and the retry ladder burns every attempt on a rejection that can never
/// succeed. `None` when the body is not JSON or has no top-level `error`.
#[must_use]
fn provider_error_call(
    provider: &OpenAiCompatibleProvider,
    body: &str,
    retry_after_ms: Option<u64>,
) -> Option<ScopedCallError> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let error = value.get("error").filter(|error| !error.is_null())?;
    Some(provider_error_failure(
        provider,
        error,
        body,
        retry_after_ms,
    ))
}

/// Classify one provider error object reported inside a 2xx response — the body's top-level
/// `error` or a choice's `error` next to partial content — reporting `body` as its envelope.
fn provider_error_failure(
    provider: &OpenAiCompatibleProvider,
    error: &serde_json::Value,
    body: &str,
    retry_after_ms: Option<u64>,
) -> ScopedCallError {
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
    scoped_metadata_error(inner, class, body, retry_after_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::test_request;
    use crate::util::test::tiny_png_data_uri;

    /// Routing is OpenRouter-only, asserted on the serialized body at the builder choke point: the
    /// block is sent for the default endpoint when a provider is pinned (exactly one, fallbacks
    /// disabled), suppressed without one and for a custom endpoint; `reasoning_effort` goes
    /// unchanged to the default endpoint and family-translated to a custom one.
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

        // Custom endpoint → routing block suppressed; reasoning_effort is translated for the custom
        // endpoint's model family. The 'test' model matches no family → fallback → xhigh→max.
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
            usage_role: None,
            usage_user: String::new(),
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

        let provider_side = provider_error_call(
            &provider,
            r#"{"error":{"code":403,"message":"Provider returned error","metadata":{"provider_name":"Fireworks","raw":"403 Forbidden"}}}"#,
            None,
        )
        .expect("an in-body error is a call failure");
        assert_eq!(provider_side.class, FailureClass::Unavailable);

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

    /// A provider error reported on the choice — next to any partial content — is classified like
    /// a top-level one instead of passing the partial output off as the answer.
    #[test]
    fn a_choice_level_provider_error_is_classified() {
        let provider = OpenAiCompatibleProvider::new("Test", "http://localhost:8080/v1", None);
        let envelope: ApiChatResponse = serde_json::from_str(
            r#"{"choices":[{"message":{"content":"partial output"},"finish_reason":"error","error":{"code":502,"message":"Provider disconnected mid-stream","metadata":{"error_type":"provider_unavailable"}}}]}"#,
        )
        .expect("a choice-level error keeps the envelope parseable");
        let error = envelope.choices[0]
            .error
            .as_ref()
            .expect("the error is kept");
        let body = serde_json::json!({ "error": error }).to_string();
        assert_eq!(
            provider_error_failure(&provider, error, &body, None).class,
            FailureClass::Transport
        );

        let provider_side = serde_json::json!({
            "code": 403,
            "message": "Provider returned error",
            "metadata": { "provider_name": "Fireworks" }
        });
        let body = serde_json::json!({ "error": provider_side }).to_string();
        assert_eq!(
            provider_error_failure(&provider, &provider_side, &body, None).class,
            FailureClass::Unavailable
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

    /// A parsed response keeps the whole turn: the tool call's id and name ride with the text and
    /// with the reasoning delta the model sent — the id is what the tool result is returned
    /// against, so it can never be dropped.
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
        crate::session::image_cap::apply(&mut messages);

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

    /// A user turn's image marker is the image itself: an image part with the prose around it as
    /// text, in any casing, and the same turn in the native frame carries the same part. A marker
    /// holding no image stays text, and no other role becomes parts.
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

    /// Usage and provenance are telemetry, never the answer: token counts, cached tokens, billed
    /// cost, fingerprint and serving provider are kept, and a field this product does not
    /// understand (drifted type, a number serde cannot hold) becomes NULL instead of failing the
    /// envelope — the retry on identical bytes would only fail again.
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
        // Parse→re-serialize keeps the order the provider wrote — the stored TEXT is
        // reference-only; SQL slicing uses cost REAL.
        assert_eq!(
            usage.cost_details.as_ref().map(serde_json::Value::to_string),
            Some(
                r#"{"upstream_inference_prompt_cost":0.0008,"upstream_inference_completions_cost":0.0004}"#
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

        // A cache hit strips `openrouter_metadata`, but the top-level `provider` survives — the
        // eviction/backend-switch rows this telemetry exists to attribute must not be NULL.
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

        // Provider shape drift (fingerprint as a number, cost as a string, provider as a number)
        // yields NULL, not a parse failure.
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

        // `1e999` is an out-of-range number to serde_json: without the `opt_field` gate on
        // cost_details it would fail the whole envelope.
        let json = r#"{
            "choices": [{"message": {"content": "Hello"}}],
            "usage": {"cost_details": {"upstream_inference_prompt_cost": 1e999}}
        }"#;
        let resp: ApiChatResponse = serde_json::from_str(json).unwrap();
        let usage = resp.usage.unwrap();
        assert!(usage.cost_details.is_none());
        assert!(usage.cost.is_none());
    }
}
