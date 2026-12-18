//! TTL-ladder executor for the OpenRouter provider benchmark.
//!
//! A STANDALONE bench HTTP path: it deliberately does NOT use [`crate::providers::compatible`],
//! [`crate::retry`] or the global CONFIG provider stack — it owns its client, its bounded
//! non-jittered retry loop and its spend accounting, so the measurement is independent of the
//! production agent pipeline.
//!
//! Protocol. Requests are canonical and deterministic, byte-identical across warmup and ladder
//! rounds so provider prompt caches can be measured. Two byte-identical warmups (W1, W2) establish
//! the base cache, and W1 gates auth/quota failures before any spend. A provider "does not cache"
//! ONLY when its raw cached tokens are zero across W2 and every ladder round — W1 is cross-run
//! contaminated. The TTL ladder is a list of inactivity GAPS (N gaps open N + 1 rounds), and every
//! endpoint walks the WHOLE ladder: no early stop on a drop, because endpoints are measured
//! concurrently and a dropped endpoint's bucket is already settled. Retries are at most 3 per round
//! with fixed sleeps, NEVER jittered — jitter would corrupt the gap measurement. Billed cost
//! accumulates against a per-provider guard (stops that ladder) and a total cap ([`RunBudget`],
//! aborts the run). [`RUN_DEADLINE_MINS`] and the abort token race every ladder sleep, while
//! [`OUTER_TIMEOUT`] is deliberately larger: an in-flight request is not raced against the deadline
//! and may overshoot it, so a clean truncation must not become a killed run. A pin drift and a
//! response-cache hit are each re-sent once, then marked Invalid. An endpoint whose ladder did not
//! run to its end writes one `bench [tag] stopped: <reason>` line from its own task ([`StopLine`]):
//! the condition is "did not finish its ladder", not the truncation flag, so a final-rung guard or
//! cap trip is a complete ladder and gets no line.
//!
//! `run_provider` is driven by the full-run scheduler and returns a [`ProviderRun`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::bench_openrouter::classify::{
    CacheClassification, cache_hold_result, classify_round, expected_cached_for_round,
    is_truncated, truncated_result, verify_pinned,
};
use crate::bench_openrouter::discovery::EndpointInfo;
use crate::util::{UnwrapPoison, print_stderr};

/// Whole-run deadline (minutes), from which the orchestrator derives the per-provider deadline. The
/// default ladder alone sleeps 6455 s (over 100 min), so the deadline has to leave real room above
/// that sum.
pub(crate) const RUN_DEADLINE_MINS: u64 = 130;

/// Outer timeout (minutes) for the whole run. Declared independently of [`RUN_DEADLINE_MINS`]: the
/// margin is headroom for a request already in flight when the deadline fires.
pub(crate) const OUTER_TIMEOUT_MINS: u64 = 160;

pub(crate) const OUTER_TIMEOUT: std::time::Duration =
    std::time::Duration::from_mins(OUTER_TIMEOUT_MINS);

/// Default inactivity-gap ladder (seconds); the top rung is one hour, so a full-hour cache is
/// distinguishable from a half-hour one.
pub(crate) const DEFAULT_LADDER_SECS: &[u64] = &[0, 5, 30, 120, 300, 600, 1800, 3600];

pub(crate) const CHAT_COMPLETIONS_URL: &str = "https://openrouter.ai/api/v1/chat/completions";

const REQUEST_TIMEOUT_SECS: u64 = 120;

const MAX_ATTEMPTS: u32 = 3;

/// Retry sleep floor and ceiling (ms) — Retry-After is clamped into this range. Never jittered.
pub(crate) const RETRY_SLEEP_MIN_MS: u64 = 5_000;
const RETRY_SLEEP_MAX_MS: u64 = 60_000;

const RESPONSE_CACHE_RETRY_DELAY_SECS: u64 = 2;

const ROUND_MAX_TOKENS: u32 = 128;

const LENGTH_RETRY_MAX_TOKENS: u32 = 1024;

const FILLER_WORDS: &[&str] = &[
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa",
];

#[derive(Clone)]
pub(crate) struct BasePrompt {
    pub system: String,
    pub user: String,
}

/// Build the base prompt from the harness system prompt, a per-run nonce and the deterministic
/// filler blob. The nonce keeps runs distinguishable in the API logs, not in the bytes.
#[must_use]
pub(crate) fn build_base_prompt(system: &str, nonce: &str, filler: &str) -> BasePrompt {
    BasePrompt {
        system: system.to_string(),
        user: format!(
            "{filler}\n\nStep 0: call fast_tool with step 0 and nothing else.\n[bench-run {nonce}]"
        ),
    }
}

/// Deterministic filler blob: numbered lines from [`FILLER_WORDS`] until `prefix_chars` is reached.
/// No randomness and no wall clock.
#[must_use]
pub(crate) fn generate_filler(prefix_chars: usize) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    while out.len() < prefix_chars {
        if i > 0 {
            out.push('\n');
        }
        let _ = write!(out, "{:06} {}", i, FILLER_WORDS[i % FILLER_WORDS.len()]);
        i += 1;
    }
    out
}

struct ToolFrame {
    pub id: String,
    pub step: u64,
    pub reasoning: Option<serde_json::Value>,
}

/// Build the message array for a round: `[system, user]` then one assistant(tool_calls) +
/// tool(result) pair per verified frame. The expected step lives in the last tool result, NOT in
/// the prompt prefix — that would change it per round and break the cache measurement.
#[must_use]
fn build_messages(base: &BasePrompt, frames: &[ToolFrame]) -> Vec<serde_json::Value> {
    let mut messages = vec![
        json!({"role": "system", "content": base.system}),
        json!({"role": "user", "content": base.user}),
    ];
    for frame in frames {
        let mut assistant = json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": frame.id,
                "type": "function",
                "function": {
                    "name": "fast_tool",
                    "arguments": format!("{{\"step\":{}}}", frame.step),
                },
            }],
        });
        if let Some(reasoning) = &frame.reasoning
            && let Some(obj) = reasoning.as_object()
        {
            for (key, value) in obj {
                assistant[key] = value.clone();
            }
        }
        messages.push(assistant);
        messages.push(json!({
            "role": "tool",
            "tool_call_id": frame.id,
            "content": format!(
                "step {} acknowledged; proceed to step {}",
                frame.step,
                frame.step + 1
            ),
        }));
    }
    messages
}

/// The canonical request body for one round. `provider.order` pins the tag slug with fallbacks off;
/// `tool_choice` and a `None` `reasoning_effort` are omitted so byte-identical requests stay
/// byte-identical.
#[must_use]
fn build_request_body(
    model: &str,
    base: &BasePrompt,
    frames: &[ToolFrame],
    tag: &str,
    reasoning_effort: Option<&str>,
    max_tokens: u32,
) -> serde_json::Value {
    let mut body = json!({
        "model": model,
        "messages": build_messages(base, frames),
        "max_tokens": max_tokens,
        "tools": [{
            "type": "function",
            "function": {
                "name": "fast_tool",
                "description": "Report the current benchmark step.",
                "parameters": {
                    "type": "object",
                    "properties": {"step": {"type": "integer"}},
                    "required": ["step"],
                },
            },
        }],
        "provider": {"order": [tag], "allow_fallbacks": false},
    });
    if let Some(effort) = reasoning_effort {
        body["reasoning_effort"] = json!(effort);
    }
    body
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    pub cached_tokens: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawUsage {
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    pub prompt_cache_hit_tokens: Option<u64>,
    #[serde(default)]
    pub cost: Option<f64>,
}

/// Raw chat-completions envelope. Every field is optional, so a missing one is a parse failure.
#[derive(Debug, Clone, Default, Deserialize)]
struct RawEnvelope {
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub usage: Option<RawUsage>,
    #[serde(default)]
    pub choices: Vec<RawChoice>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawChoice {
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub message: RawMessage,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawMessage {
    #[serde(default)]
    pub tool_calls: Option<Vec<RawToolCall>>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub reasoning_details: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub function: Option<RawToolCallFunction>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawToolCallFunction {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<String>,
}

struct RoundOutcome {
    pub envelope: Option<RawEnvelope>,
    pub error_class: Option<String>,
    pub response_cache_hit: bool,
    pub tool_call_step: Option<u64>,
    pub tool_call_id: Option<String>,
    pub reasoning: Option<serde_json::Value>,
}

impl RoundOutcome {
    /// The invalid-round reason for a round without an envelope: the recorded class, or
    /// `"http_error"`.
    fn error_reason(&self) -> String {
        self.error_class
            .as_deref()
            .unwrap_or("http_error")
            .to_string()
    }
}

/// Sleep (ms) before retrying: 429 honours Retry-After clamped into [5000, 60000]; other retryable
/// statuses sleep 5000. Never jittered — jitter would corrupt the TTL gap.
#[must_use]
pub(crate) fn retry_sleep_ms(status: reqwest::StatusCode, retry_after: Option<u64>) -> u64 {
    if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        retry_after
            .unwrap_or(RETRY_SLEEP_MIN_MS)
            .clamp(RETRY_SLEEP_MIN_MS, RETRY_SLEEP_MAX_MS)
    } else {
        RETRY_SLEEP_MIN_MS
    }
}

/// Map a non-2xx status to its error class; retryable statuses (429, 5xx) return `None`.
#[must_use]
fn classify_http_error(status: reqwest::StatusCode) -> Option<&'static str> {
    match status.as_u16() {
        401 => Some("auth"),
        402 => Some("quota"),
        429 | 500..=599 => None,
        _ => Some("http_4xx"),
    }
}

/// Send one round's request with bounded, never-jittered retries. Every failure is recorded inside
/// the [`RoundOutcome`] (never an `Err`); the API key and body are never logged.
///
/// Retry policy (3 attempts): 429 → Retry-After clamped into [5 s, 60 s]; 5xx, transport and
/// timeout → 5 s; 401 `"auth"`, 402 `"quota"`, other 4xx `"http_4xx"` with no retry; 2xx → inspect
/// `x-openrouter-cache-status` and parse (a parse failure → `"parse"`).
async fn send_round(client: &reqwest::Client, key: &str, body: &serde_json::Value) -> RoundOutcome {
    let mut attempts = 0u32;
    let mut http_status = 0u16;
    let mut envelope: Option<RawEnvelope> = None;
    let mut error_class: Option<&'static str> = None;
    let mut response_cache_hit = false;

    while attempts < MAX_ATTEMPTS {
        attempts += 1;
        tracing::debug!(attempt = attempts, "bench round send");

        let resp = client
            .post(CHAT_COMPLETIONS_URL)
            .bearer_auth(key)
            .json(body)
            .timeout(Duration::from_secs(REQUEST_TIMEOUT_SECS))
            .send()
            .await;

        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                error_class = Some(if e.is_timeout() {
                    "timeout"
                } else {
                    "transport"
                });
                if attempts < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_millis(RETRY_SLEEP_MIN_MS)).await;
                }
                continue;
            }
        };

        let status = resp.status();
        http_status = status.as_u16();
        if status.is_success() {
            let cache_status = resp
                .headers()
                .get("x-openrouter-cache-status")
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            response_cache_hit = cache_status
                .as_deref()
                .is_some_and(|s| s.to_ascii_lowercase().contains("hit"));
            match resp.json::<RawEnvelope>().await {
                Ok(env) => envelope = Some(env),
                Err(_) => error_class = Some("parse"),
            }
            break;
        }

        if let Some(class) = classify_http_error(status) {
            error_class = Some(class);
            break; // auth / quota / other 4xx: no retry
        }
        let retry_after = crate::util::error::retry_after_header(resp.headers());
        if attempts < MAX_ATTEMPTS {
            tokio::time::sleep(Duration::from_millis(retry_sleep_ms(status, retry_after))).await;
        }
    }

    // Exhausted retryable statuses leave error_class None — record a concrete class so the caller
    // can classify the round as failed.
    if error_class.is_none() && envelope.is_none() && http_status != 0 {
        error_class = Some(if http_status == 429 {
            "rate_limited"
        } else {
            "http_5xx"
        });
    }

    let (tool_call_step, tool_call_id, reasoning) = extract_tool_call(envelope.as_ref());

    RoundOutcome {
        envelope,
        error_class: error_class.map(str::to_string),
        response_cache_hit,
        tool_call_step,
        tool_call_id,
        reasoning,
    }
}

/// The first `fast_tool` tool call: its `step` argument, call id and combined reasoning object.
#[must_use]
fn extract_tool_call(
    envelope: Option<&RawEnvelope>,
) -> (Option<u64>, Option<String>, Option<serde_json::Value>) {
    let Some(choice) = envelope.and_then(|e| e.choices.first()) else {
        return (None, None, None);
    };
    let Some(calls) = &choice.message.tool_calls else {
        return (None, None, None);
    };
    let Some(call) = calls.iter().find(|c| {
        c.function
            .as_ref()
            .is_some_and(|f| f.name.as_deref() == Some("fast_tool"))
    }) else {
        return (None, None, None);
    };
    let step = call
        .function
        .as_ref()
        .and_then(|f| f.arguments.as_deref())
        .and_then(|args| serde_json::from_str::<serde_json::Value>(args).ok())
        .and_then(|v| v.get("step").and_then(serde_json::Value::as_u64));
    (step, call.id.clone(), combine_reasoning(&choice.message))
}

#[must_use]
fn combine_reasoning(msg: &RawMessage) -> Option<serde_json::Value> {
    let mut obj = serde_json::Map::new();
    if let Some(v) = &msg.reasoning_content {
        obj.insert("reasoning_content".to_string(), json!(v));
    }
    if let Some(v) = &msg.reasoning {
        obj.insert("reasoning".to_string(), json!(v));
    }
    if let Some(v) = &msg.reasoning_details {
        obj.insert("reasoning_details".to_string(), v.clone());
    }
    if obj.is_empty() {
        None
    } else {
        Some(serde_json::Value::Object(obj))
    }
}

#[derive(Debug, Clone, Default)]
struct RoundUsage {
    pub prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub cost: Option<f64>,
}

/// Cached tokens: `prompt_tokens_details.cached_tokens`, falling back to the Anthropic-style
/// `prompt_cache_hit_tokens`.
#[must_use]
fn raw_cached(u: &RawUsage) -> Option<u64> {
    u.prompt_tokens_details
        .as_ref()
        .and_then(|d| d.cached_tokens)
        .or(u.prompt_cache_hit_tokens)
}

#[must_use]
fn cached_tokens_of(envelope: Option<&RawEnvelope>) -> u64 {
    envelope
        .and_then(|e| e.usage.as_ref())
        .and_then(raw_cached)
        .unwrap_or(0)
}

#[must_use]
fn usage_from(envelope: Option<&RawEnvelope>) -> RoundUsage {
    let Some(u) = envelope.and_then(|e| e.usage.as_ref()) else {
        return RoundUsage::default();
    };
    RoundUsage {
        prompt_tokens: u.prompt_tokens,
        cached_tokens: raw_cached(u),
        cost: u.cost,
    }
}

pub(crate) struct RunBudget {
    pub cap_usd: f64,
    pub per_provider_guard: f64,
    pub total_spent: std::sync::Mutex<f64>,
    pub provider_spent: std::sync::Mutex<HashMap<String, f64>>,
}

impl RunBudget {
    #[must_use]
    pub(crate) fn new(cap_usd: f64, per_provider_guard: f64) -> Self {
        Self {
            cap_usd,
            per_provider_guard,
            total_spent: std::sync::Mutex::new(0.0),
            provider_spent: std::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Record `billed` USD against `tag`, answering `(over_guard, over_cap)` — true when the
    /// provider's guard or the total cap is exceeded AFTER this record.
    #[must_use]
    pub(crate) fn record(&self, tag: &str, billed: f64) -> (bool, bool) {
        let mut total = self.total_spent.lock().unwrap_poison();
        *total += billed;
        let mut providers = self.provider_spent.lock().unwrap_poison();
        let spent = providers.entry(tag.to_string()).or_insert(0.0);
        *spent += billed;
        (*spent > self.per_provider_guard, *total > self.cap_usd)
    }

    #[must_use]
    pub(crate) fn total(&self) -> f64 {
        *self.total_spent.lock().unwrap_poison()
    }

    fn cap_exceeded_reason(&self) -> String {
        format!(
            "spend cap exceeded (${:.4} > ${:.4})",
            self.total(),
            self.cap_usd
        )
    }
}

/// Why an endpoint's ladder stopped before its last rung.
#[derive(Clone, Debug, PartialEq, Eq)]
enum StopReason {
    /// A warmup round failed: the round's own error class, so a transport failure never reads like
    /// a timeout or a refusal like an HTTP error.
    WarmupFailed(String),
    SpendGuardTripped,
    SpendCapTripped,
    RunDeadlineReached,
    /// The run-level abort token fired — another endpoint's cap trip or refusal, or the outer
    /// timeout.
    RunAborted(AbortCause),
    /// The endpoint's task died (a panic or a cancelled task) without a result.
    TaskDied,
}

impl StopReason {
    /// The stop line: the same `bench [tag]` stream as the per-rung lines, with a shape of its own
    /// (`stopped: …`, never `rung …`).
    #[must_use]
    fn line(&self, tag: &str) -> String {
        format!("bench [{tag}] stopped: {}", self.describe())
    }

    #[must_use]
    fn describe(&self) -> String {
        match self {
            Self::WarmupFailed(class) => format!("warmup failed ({class})"),
            Self::SpendGuardTripped => "per-provider spend guard tripped".to_string(),
            Self::SpendCapTripped => "total spend cap tripped".to_string(),
            Self::RunDeadlineReached => "run deadline reached".to_string(),
            Self::RunAborted(cause) => format!("run aborted ({})", cause.as_str()),
            Self::TaskDied => "task died without a result".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AbortCause {
    SpendCap,
    AuthRefused,
    QuotaRefused,
    OuterTimeout,
}

impl AbortCause {
    /// The cause of a warmup refusal, `None` for every other class.
    #[must_use]
    fn refusal(class: &str) -> Option<Self> {
        match class {
            "auth" => Some(Self::AuthRefused),
            "quota" => Some(Self::QuotaRefused),
            _ => None,
        }
    }

    #[must_use]
    fn as_str(self) -> &'static str {
        match self {
            Self::SpendCap => "total spend cap",
            Self::AuthRefused => "auth refusal",
            Self::QuotaRefused => "quota refusal",
            Self::OuterTimeout => "outer timeout",
        }
    }
}

pub(crate) struct RunContext {
    budget: RunBudget,
    deadline: Instant,
    abort: CancellationToken,
    /// The FIRST run-level abort: the cause class and the human reason in one record.
    abort_record: std::sync::Mutex<Option<AbortRecord>>,
}

struct AbortRecord {
    cause: AbortCause,
    reason: String,
}

impl RunContext {
    #[must_use]
    pub(crate) fn new(budget: RunBudget, deadline: Instant) -> Self {
        Self {
            budget,
            deadline,
            abort: CancellationToken::new(),
            abort_record: std::sync::Mutex::new(None),
        }
    }

    /// Abort the whole run: record `cause` and `reason`, then cancel the token every ladder sleep
    /// races. The record goes first, so a woken ladder always reads the cause it names.
    pub(crate) fn abort(&self, cause: AbortCause, reason: String) {
        self.abort_record
            .lock()
            .unwrap_poison()
            .get_or_insert(AbortRecord { cause, reason });
        self.abort.cancel();
    }

    #[must_use]
    fn is_aborted(&self) -> bool {
        self.abort.is_cancelled()
    }

    async fn aborted(&self) {
        self.abort.cancelled().await;
    }

    #[must_use]
    pub(crate) fn abort_reason(&self) -> Option<String> {
        self.abort_record
            .lock()
            .unwrap_poison()
            .as_ref()
            .map(|r| r.reason.clone())
    }

    #[must_use]
    fn abort_stop(&self) -> StopReason {
        // `abort` records the cause before cancelling the token and is the only canceller.
        let cause = self
            .abort_record
            .lock()
            .unwrap_poison()
            .as_ref()
            .map(|r| r.cause)
            .expect("an abort records its cause before cancelling the token");
        StopReason::RunAborted(cause)
    }
}

pub(crate) struct ProviderRun {
    pub tag: String,
    pub cache_hold_bucket: String,
    /// True iff the ladder ended before its last rung with no observed drop — exactly when
    /// `cache_hold_bucket` carries the truncation suffix; both come from [`is_truncated`].
    pub truncated: bool,
}

impl ProviderRun {
    /// A provider that never produced a usable response: `not measured`, and not a truncated row.
    #[must_use]
    pub(crate) fn not_measured(tag: String) -> Self {
        Self {
            tag,
            cache_hold_bucket: "not measured".to_string(),
            truncated: false,
        }
    }

    /// A provider whose warmups succeeded but whose ladder never ran (the warmup alone tripped the
    /// budget): the row reads `not measured (ladder truncated)`, never a bare `not measured`.
    #[must_use]
    pub(crate) fn ladder_never_ran(tag: String) -> Self {
        Self {
            tag,
            cache_hold_bucket: truncated_result(&[], &[]),
            truncated: is_truncated(false, &[]),
        }
    }
}

/// Writes an endpoint's stop line when its task ends without finishing its ladder. Armed
/// pessimistically as [`StopReason::TaskDied`] and disarmed by [`Self::complete`], so one place
/// covers every exit.
pub(crate) struct StopLine {
    tag: String,
    reason: Option<StopReason>,
}

impl StopLine {
    /// Arm the guard for `tag`: it writes "task died" unless [`Self::stop`] or [`Self::complete`]
    /// settles it.
    #[must_use]
    pub(crate) fn new(tag: String) -> Self {
        Self {
            tag,
            reason: Some(StopReason::TaskDied),
        }
    }

    fn stop(&mut self, reason: StopReason) {
        self.reason = Some(reason);
    }

    fn complete(&mut self) {
        self.reason = None;
    }

    #[must_use]
    fn pending(&self) -> Option<String> {
        self.reason.as_ref().map(|reason| reason.line(&self.tag))
    }
}

impl Drop for StopLine {
    fn drop(&mut self) {
        if let Some(line) = self.pending() {
            print_stderr(&line);
        }
    }
}

/// The one stop decision: only a ladder that did not reach its last rung reports a reason.
#[must_use]
fn stop_reason(completed: bool, stop: Option<StopReason>) -> Option<StopReason> {
    stop.filter(|_| !completed)
}

/// Run one provider's warmup + TTL ladder. `stop_line` is settled on every path, so an early return
/// has to name its cause.
#[expect(
    clippy::too_many_arguments,     // the full protocol inputs; bundled would obscure the call site
    clippy::too_many_lines,         // one long sequential protocol implementation
    clippy::cast_precision_loss,    // gap seconds (u64) → f64 for the nominal-gap bookkeeping
    clippy::ignored_unit_patterns   // spec'd select! arms bind the unit sleep future with _
)]
pub(crate) async fn run_provider(
    client: &reqwest::Client,
    key: &str,
    endpoint: &EndpointInfo,
    model: &str,
    base: &BasePrompt,
    reasoning_effort: Option<&str>,
    ladder_secs: &[u64],
    context: &RunContext,
    run_started: Instant,
    stop_line: &mut StopLine,
) -> ProviderRun {
    let tag = endpoint.tag.clone();

    let w_body = build_request_body(model, base, &[], &tag, reasoning_effort, ROUND_MAX_TOKENS);
    let outcome_w1 = send_round(client, key, &w_body).await;

    // A failed W1 round gates the ladder: auth/quota abort the whole run; any other class skips
    // this provider's ladder without touching the run token.
    if let Some(class) = outcome_w1.error_class.as_deref() {
        stop_line.stop(StopReason::WarmupFailed(class.to_string()));
        if let Some(cause) = AbortCause::refusal(class) {
            context.abort(cause, format!("warmup failed ({class}); provider '{tag}'"));
            tracing::debug!(tag = %tag, class, "provider aborted during warmup");
        } else {
            tracing::debug!(tag = %tag, class, "provider failed warmup; skipping ladder");
        }
        return ProviderRun::not_measured(tag);
    }

    let outcome_w2 = send_round(client, key, &w_body).await;
    let w2_cached = cached_tokens_of(outcome_w2.envelope.as_ref());
    let w2_is_response_cache = outcome_w2.response_cache_hit;
    // A response-cache hit is not a genuine measurement (OpenRouter answered from its own cache),
    // so its cached tokens are stale: exclude it from the base-cache anchor and the zero-cache
    // predicate. (prompt_tokens stays trustworthy.)
    let base_cached = if w2_is_response_cache { 0 } else { w2_cached };
    let w2_prompt_tokens = outcome_w2
        .envelope
        .as_ref()
        .and_then(|e| e.usage.as_ref())
        .and_then(|u| u.prompt_tokens);
    // The zero-cache predicate uses W2 + ladder rounds only (W1 is cross-run contaminated).
    let mut cached_observations: Vec<u64> = if w2_is_response_cache {
        Vec::new()
    } else {
        vec![w2_cached]
    };

    // Warmup spend counts against the budget: the cap covers ALL billed usage. The record — and the
    // cap abort it can trigger — happens BEFORE the W2 gate, so a run past its cap cancels the
    // other providers' ladder sleeps.
    let w_cost = usage_from(outcome_w1.envelope.as_ref()).cost.unwrap_or(0.0)
        + usage_from(outcome_w2.envelope.as_ref()).cost.unwrap_or(0.0);
    let (over_guard, over_cap) = context.budget.record(&tag, w_cost);
    if over_cap {
        context.abort(AbortCause::SpendCap, context.budget.cap_exceeded_reason());
    }

    // W2 failure gates the ladder symmetrically with W1; running it with base_cached=0 would
    // mis-scale every classification.
    if let Some(class) = outcome_w2.error_class.as_deref() {
        stop_line.stop(StopReason::WarmupFailed(class.to_string()));
        if let Some(cause) = AbortCause::refusal(class) {
            context.abort(cause, format!("warmup failed ({class}); provider '{tag}'"));
            tracing::debug!(tag = %tag, class, "provider aborted during warmup 2");
        } else {
            tracing::debug!(tag = %tag, class, "provider failed warmup 2; skipping ladder");
        }
        return ProviderRun::not_measured(tag);
    }

    // Both warmups succeeded but their cost alone tripped the budget: the ladder ends before its
    // first rung with no observed drop, so the row is truncated.
    if over_cap || over_guard {
        stop_line.stop(if over_cap {
            StopReason::SpendCapTripped
        } else {
            StopReason::SpendGuardTripped
        });
        return ProviderRun::ladder_never_ran(tag);
    }

    let rounds = ladder_secs.len() + 1;
    let mut frames: Vec<ToolFrame> = Vec::new();
    let mut classifications: Vec<CacheClassification> = Vec::new();
    let mut nominal_gaps: Vec<f64> = Vec::new();
    let mut round0_prompt_tokens: Option<u64> = None;
    let mut ladder_stop: Option<StopReason> = None;
    for r in 0..rounds {
        if context.is_aborted() {
            ladder_stop = Some(context.abort_stop());
            break;
        }
        if Instant::now() >= context.deadline {
            ladder_stop = Some(StopReason::RunDeadlineReached);
            break;
        }

        let next_step = u64::try_from(r).expect("ladder round index fits u64");
        let body = build_request_body(
            model,
            base,
            &frames,
            &tag,
            reasoning_effort,
            ROUND_MAX_TOKENS,
        );
        let nominal_gap_secs = if r == 0 {
            0.0
        } else {
            ladder_secs[r - 1] as f64
        };

        let mut outcome = send_round(client, key, &body).await;
        let mut round_billed = usage_from(outcome.envelope.as_ref()).cost.unwrap_or(0.0);
        let mut invalid_reason: Option<String> = None;

        if outcome.envelope.is_none() {
            invalid_reason = Some(outcome.error_reason());
        }

        if invalid_reason.is_none() && outcome.response_cache_hit {
            tokio::time::sleep(Duration::from_secs(RESPONSE_CACHE_RETRY_DELAY_SECS)).await;
            outcome = send_round(client, key, &body).await;
            round_billed += usage_from(outcome.envelope.as_ref()).cost.unwrap_or(0.0);
            if outcome.response_cache_hit {
                invalid_reason = Some("response_cache".to_string());
            } else if outcome.envelope.is_none() {
                invalid_reason = Some(outcome.error_reason());
            }
        }

        if invalid_reason.is_none() {
            let serving = outcome
                .envelope
                .as_ref()
                .and_then(|e| e.provider.as_deref());
            if serving.is_some() && !verify_pinned(serving, endpoint) {
                outcome = send_round(client, key, &body).await;
                round_billed += usage_from(outcome.envelope.as_ref()).cost.unwrap_or(0.0);
                if outcome.envelope.is_none() {
                    invalid_reason = Some(outcome.error_reason());
                } else {
                    let serving2 = outcome
                        .envelope
                        .as_ref()
                        .and_then(|e| e.provider.as_deref());
                    let v2 = verify_pinned(serving2, endpoint);
                    if serving2.is_some() && !v2 {
                        invalid_reason = Some("pin_drift".to_string());
                    }
                }
            }
        }

        if invalid_reason.is_none() {
            match outcome.tool_call_step {
                Some(step) if step == next_step => {}
                Some(_) => invalid_reason = Some("tool_call_mismatch".to_string()),
                None => {
                    let finish = outcome
                        .envelope
                        .as_ref()
                        .and_then(|e| e.choices.first())
                        .and_then(|c| c.finish_reason.as_deref());
                    if finish == Some("length") {
                        let retry_body = build_request_body(
                            model,
                            base,
                            &frames,
                            &tag,
                            reasoning_effort,
                            LENGTH_RETRY_MAX_TOKENS,
                        );
                        outcome = send_round(client, key, &retry_body).await;
                        round_billed += usage_from(outcome.envelope.as_ref()).cost.unwrap_or(0.0);
                        if outcome.envelope.is_none() {
                            invalid_reason = Some(outcome.error_reason());
                        } else if outcome.tool_call_step != Some(next_step) {
                            invalid_reason = Some("no_tool_call".to_string());
                        }
                    } else {
                        invalid_reason = Some("no_tool_call".to_string());
                    }
                }
            }
        }

        let tool_call_id = outcome
            .tool_call_id
            .clone()
            .unwrap_or_else(|| format!("call_{r}"));
        let reasoning = outcome.reasoning.clone();

        let usage = usage_from(outcome.envelope.as_ref());
        if !outcome.response_cache_hit {
            cached_observations.push(usage.cached_tokens.unwrap_or(0));
        }
        if r == 0 {
            round0_prompt_tokens = usage.prompt_tokens;
        }
        let base_pt = round0_prompt_tokens.or(w2_prompt_tokens).unwrap_or(0);
        let expected =
            expected_cached_for_round(base_cached, usage.prompt_tokens.unwrap_or(0), base_pt);
        let classification = if invalid_reason.is_some() {
            CacheClassification::Invalid
        } else {
            classify_round(usage.cached_tokens.unwrap_or(0), expected)
        };
        let classification_str = classification.as_str();
        classifications.push(classification);
        nominal_gaps.push(nominal_gap_secs);

        let (over_guard, over_cap) = context.budget.record(&tag, round_billed);
        if over_guard {
            ladder_stop = Some(StopReason::SpendGuardTripped);
            break;
        }
        if over_cap {
            context.abort(AbortCause::SpendCap, context.budget.cap_exceeded_reason());
            ladder_stop = Some(StopReason::SpendCapTripped);
            break;
        }

        if invalid_reason.is_none() {
            frames.push(ToolFrame {
                id: tool_call_id,
                step: next_step,
                reasoning,
            });
        }

        eprintln!(
            "bench [{tag}] rung {r} gap={nominal_gap_secs}s {}",
            invalid_reason.as_deref().unwrap_or(classification_str),
        );

        // Deterministic tool delay; the deadline and the run-level abort both race the sleep.
        if r < ladder_secs.len() {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(ladder_secs[r])) => {}
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(context.deadline)) => {
                    ladder_stop = Some(StopReason::RunDeadlineReached);
                    break;
                }
                _ = context.aborted() => {
                    ladder_stop = Some(context.abort_stop());
                    break;
                }
            }
        }
    }

    let any_cached = cached_observations.iter().any(|&c| c > 0);
    // Derived, never tracked: every started iteration pushes exactly one classification, so a guard
    // that trips on the LAST rung cannot mark a complete ladder truncated.
    let completed = classifications.len() == rounds;
    let truncated = is_truncated(completed, &classifications);
    let cache_hold_bucket =
        cache_hold_result(any_cached, &classifications, &nominal_gaps, completed);

    tracing::debug!(
        tag = %tag,
        elapsed_ms = run_started.elapsed().as_millis(),
        cache_hold_bucket = %cache_hold_bucket,
        truncated,
        "provider run finished"
    );

    // Settled last, so the guard still says "task died" if anything above panics.
    match stop_reason(completed, ladder_stop) {
        Some(reason) => stop_line.stop(reason),
        None => stop_line.complete(),
    }

    ProviderRun {
        tag,
        cache_hold_bucket,
        truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The run's cause is the first one recorded, so a later failure cannot rename the abort.
    #[test]
    fn the_first_abort_reason_wins() {
        let ctx = RunContext::new(RunBudget::new(1.0, 0.5), Instant::now());
        ctx.abort(AbortCause::SpendCap, "spend cap exceeded".to_string());
        ctx.abort(AbortCause::AuthRefused, "warmup failed (auth)".to_string());
        assert!(ctx.is_aborted(), "an abort cancels the token");
        assert_eq!(ctx.abort_reason().as_deref(), Some("spend cap exceeded"));
        assert_eq!(
            ctx.abort_stop(),
            StopReason::RunAborted(AbortCause::SpendCap)
        );
    }

    /// An aborted run's stop line names the cause class only: the recorded reason holds a dollar
    /// amount and the aborting endpoint's tag, and neither may reach the line.
    #[test]
    fn an_abort_stop_line_drops_the_dollar_amount_and_the_foreign_tag() {
        let ctx = RunContext::new(RunBudget::new(1.0, 0.5), Instant::now());
        ctx.abort(
            AbortCause::SpendCap,
            "spend cap exceeded ($1.2345 > $1.0000)".to_string(),
        );
        let line = ctx.abort_stop().line("acme/fp8");
        assert_eq!(
            line,
            "bench [acme/fp8] stopped: run aborted (total spend cap)"
        );
        assert!(!line.contains('$'), "{line}");

        let ctx = RunContext::new(RunBudget::new(1.0, 0.5), Instant::now());
        ctx.abort(
            AbortCause::AuthRefused,
            "warmup failed (auth); provider 'other/endpoint'".to_string(),
        );
        let line = ctx.abort_stop().line("acme/fp8");
        assert_eq!(line, "bench [acme/fp8] stopped: run aborted (auth refusal)");
        assert!(!line.contains("other/endpoint"), "{line}");
        assert_eq!(
            ctx.abort_reason().as_deref(),
            Some("warmup failed (auth); provider 'other/endpoint'")
        );
    }

    /// The cache-hold request stays text-only: the image probe must never enter the measured body.
    #[test]
    fn the_cache_hold_request_stays_text_only() {
        let base = build_base_prompt("system", "nonce", "filler");
        let body = build_request_body(
            "acme/model-1",
            &base,
            &[],
            "acme/fp8",
            None,
            ROUND_MAX_TOKENS,
        );
        let messages = body["messages"].as_array().expect("messages array");
        assert!(
            messages.iter().all(|m| m["content"].is_string()),
            "the ladder request carries plain string content: {body}"
        );
        assert!(!body.to_string().contains("image_url"));
    }

    /// The guard is armed pessimistically: a dead task writes its line, a settled stop writes the
    /// reason it recorded, a completed ladder writes nothing.
    #[test]
    fn the_stop_guard_is_armed_as_a_death_until_the_ladder_settles() {
        let armed = StopLine::new("acme/fp8".to_string());
        assert_eq!(
            armed.pending().as_deref(),
            Some("bench [acme/fp8] stopped: task died without a result")
        );

        let mut stopped = StopLine::new("acme/fp8".to_string());
        stopped.stop(StopReason::RunDeadlineReached);
        assert_eq!(
            stopped.pending().as_deref(),
            Some("bench [acme/fp8] stopped: run deadline reached")
        );

        let mut completed = StopLine::new("acme/fp8".to_string());
        completed.complete();
        assert_eq!(completed.pending(), None, "a completed ladder is quiet");
    }
}
