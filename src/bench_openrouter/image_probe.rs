//! Image-input support probe for the candidate OpenRouter endpoints.
//!
//! A separate phase before the TTL ladder: each candidate endpoint gets one image request pinned
//! the same way as the bench, with its own spend and wall-clock budget, so it neither consumes the
//! ladder's budget nor changes the text-only cache-hold measurement. A rejected image request
//! records the endpoint as not supporting images and the selection filters it out. When the
//! benchmarked model itself does not accept image input the phase is skipped.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::json;
use tokio::task::JoinSet;
use tokio::time::Instant;

use crate::bench_openrouter::classify::verify_pinned;
use crate::bench_openrouter::discovery::EndpointInfo;
use crate::bench_openrouter::run::{CHAT_COMPLETIONS_URL, RETRY_SLEEP_MIN_MS, retry_sleep_ms};
use crate::util::{UnwrapPoison, truncate};

/// Spend allowance for the probe phase (USD), separate from the ladder's [`RunBudget`]:
/// a probe never consumes the cache-hold budget or trips its per-provider guard.
///
/// [`RunBudget`]: crate::bench_openrouter::run::RunBudget
pub(crate) const IMAGE_PROBE_BUDGET_USD: f64 = 0.25;

/// Wall-clock allowance for the whole probe phase (seconds).
const IMAGE_PROBE_PHASE_TIMEOUT_SECS: u64 = 300;

const PROBE_CONCURRENCY: usize = 8;

const PROBE_MAX_ATTEMPTS: u32 = 3;

const PROBE_REQUEST_TIMEOUT_SECS: u64 = 60;

const PROBE_MAX_TOKENS: u32 = 16;

const PROBE_DETAIL_MAX_CHARS: usize = 300;

/// A 32×32 solid-colour PNG as a data URI: large enough for vision encoders that reject 1×1
/// images, small enough that the probe costs a fraction of a cent.
const PROBE_IMAGE_DATA_URI: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKklEQVR4nGPQiFpAU8QwasGoBaMWjFowasGoBaMWjFowasGoBaMWDBULAEgoiD1c3qWzAAAAAElFTkSuQmCC";

/// One endpoint's image-input probe result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ImageSupport {
    Supported,
    /// The endpoint refused the image request; the string is the observed reason.
    Unsupported(String),
    /// The probe could not settle the question (transient failure, budget, deadline).
    Unknown(String),
    /// Not probed: the model does not accept images, or the endpoint was not a candidate.
    NotProbed,
}

impl ImageSupport {
    #[must_use]
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::Supported => "supported",
            Self::Unsupported(_) => "unsupported",
            Self::Unknown(_) => "unknown",
            Self::NotProbed => "not probed",
        }
    }

    #[must_use]
    pub(crate) fn detail(&self) -> Option<&str> {
        match self {
            Self::Unsupported(detail) | Self::Unknown(detail) => Some(detail),
            Self::Supported | Self::NotProbed => None,
        }
    }

    #[must_use]
    pub(crate) fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported(_))
    }
}

/// The probe phase's outcome: one result per discovered endpoint (parallel to the endpoint list).
pub(crate) struct ImageProbeOutcome {
    pub applied: bool,
    pub budget_usd: f64,
    pub spent_usd: f64,
    pub results: Vec<ImageSupport>,
}

impl ImageProbeOutcome {
    /// Image filtering is not applied (the model does not accept image input): every endpoint
    /// stays `NotProbed` and no selection exclusion follows.
    #[must_use]
    pub(crate) fn not_applied(endpoint_count: usize) -> Self {
        Self {
            applied: false,
            budget_usd: 0.0,
            spent_usd: 0.0,
            results: vec![ImageSupport::NotProbed; endpoint_count],
        }
    }

    #[must_use]
    pub(crate) fn count(&self, pred: impl Fn(&ImageSupport) -> bool) -> usize {
        self.results.iter().filter(|r| pred(r)).count()
    }
}

/// The probe phase's own spend budget, separate from the ladder's budget.
pub(crate) struct ProbeBudget {
    cap_usd: f64,
    spent_usd: Mutex<f64>,
}

impl ProbeBudget {
    #[must_use]
    pub(crate) fn new(cap_usd: f64) -> Self {
        Self {
            cap_usd,
            spent_usd: Mutex::new(0.0),
        }
    }

    #[must_use]
    pub(crate) fn exhausted(&self) -> bool {
        *self.spent_usd.lock().unwrap_poison() >= self.cap_usd
    }

    fn record(&self, billed: f64) {
        *self.spent_usd.lock().unwrap_poison() += billed;
    }

    #[must_use]
    pub(crate) fn spent(&self) -> f64 {
        *self.spent_usd.lock().unwrap_poison()
    }
}

/// Probe every candidate endpoint with one image request. Results are parallel to `endpoints`;
/// an index outside `candidate_indices` stays [`ImageSupport::NotProbed`].
pub(crate) async fn probe_candidates(
    client: &reqwest::Client,
    key: &str,
    endpoints: &[EndpointInfo],
    candidate_indices: &[usize],
    model: &str,
    budget_usd: f64,
) -> ImageProbeOutcome {
    let budget = Arc::new(ProbeBudget::new(budget_usd));
    let mut results = vec![ImageSupport::NotProbed; endpoints.len()];
    let phase_deadline = Instant::now() + Duration::from_secs(IMAGE_PROBE_PHASE_TIMEOUT_SECS);
    let semaphore = Arc::new(tokio::sync::Semaphore::new(PROBE_CONCURRENCY));
    let mut tasks = JoinSet::new();

    for &idx in candidate_indices {
        let Some(endpoint) = endpoints.get(idx).cloned() else {
            continue;
        };
        let client = client.clone();
        let key = key.to_string();
        let model = model.to_string();
        let budget = Arc::clone(&budget);
        let semaphore = Arc::clone(&semaphore);
        tasks.spawn(async move {
            let Ok(_permit) = semaphore.acquire_owned().await else {
                return (idx, ImageSupport::Unknown("probe cancelled".to_string()));
            };
            if budget.exhausted() {
                return (
                    idx,
                    ImageSupport::Unknown("image probe budget exhausted".to_string()),
                );
            }
            if Instant::now() >= phase_deadline {
                return (
                    idx,
                    ImageSupport::Unknown("image probe deadline reached".to_string()),
                );
            }
            let (result, cost) =
                probe_endpoint(&client, &key, &endpoint, &model, phase_deadline).await;
            if let Some(cost) = cost {
                budget.record(cost);
            }
            (idx, result)
        });
    }

    while let Some(res) = tasks.join_next().await {
        match res {
            Ok((idx, result)) => results[idx] = result,
            Err(e) => tracing::debug!(error = %e, "an image probe task failed"),
        }
    }

    ImageProbeOutcome {
        applied: true,
        budget_usd,
        spent_usd: budget.spent(),
        results,
    }
}

async fn probe_endpoint(
    client: &reqwest::Client,
    key: &str,
    endpoint: &EndpointInfo,
    model: &str,
    deadline: Instant,
) -> (ImageSupport, Option<f64>) {
    match tokio::time::timeout_at(deadline, probe_with_retries(client, key, endpoint, model)).await
    {
        Ok(outcome) => outcome,
        Err(_) => (
            ImageSupport::Unknown("image probe deadline reached".to_string()),
            None,
        ),
    }
}

async fn probe_with_retries(
    client: &reqwest::Client,
    key: &str,
    endpoint: &EndpointInfo,
    model: &str,
) -> (ImageSupport, Option<f64>) {
    let body = build_probe_body(model, &endpoint.tag);
    let mut attempts = 0u32;
    let mut last_detail = "no response".to_string();

    while attempts < PROBE_MAX_ATTEMPTS {
        attempts += 1;
        let resp = client
            .post(CHAT_COMPLETIONS_URL)
            .bearer_auth(key)
            .json(&body)
            .timeout(Duration::from_secs(PROBE_REQUEST_TIMEOUT_SECS))
            .send()
            .await;

        match resp {
            Ok(resp) => {
                let status = resp.status();
                let retry_after = crate::util::error::retry_after_header(resp.headers());
                let text = match resp.text().await {
                    Ok(text) => text,
                    Err(e) => {
                        last_detail = if e.is_timeout() {
                            "response body timeout".to_string()
                        } else {
                            format!("response body read error: {e}")
                        };
                        if attempts < PROBE_MAX_ATTEMPTS {
                            tokio::time::sleep(Duration::from_millis(RETRY_SLEEP_MIN_MS)).await;
                        }
                        continue;
                    }
                };
                match classify_probe_response(status, &text, endpoint) {
                    ProbeResult::Supported(cost) => return (ImageSupport::Supported, cost),
                    ProbeResult::Unsupported(detail) => {
                        return (ImageSupport::Unsupported(detail), None);
                    }
                    ProbeResult::Unknown(detail) => return (ImageSupport::Unknown(detail), None),
                    ProbeResult::Retryable(detail) => {
                        last_detail = detail;
                        if attempts < PROBE_MAX_ATTEMPTS {
                            tokio::time::sleep(Duration::from_millis(retry_sleep_ms(
                                status,
                                retry_after,
                            )))
                            .await;
                        }
                    }
                }
            }
            Err(e) => {
                last_detail = if e.is_timeout() {
                    "request timeout".to_string()
                } else {
                    format!("transport error: {e}")
                };
                if attempts < PROBE_MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_millis(RETRY_SLEEP_MIN_MS)).await;
                }
            }
        }
    }

    (ImageSupport::Unknown(last_detail), None)
}

#[must_use]
fn build_probe_body(model: &str, tag: &str) -> serde_json::Value {
    let prompt = crate::prompt::load_prompt("bench_image_probe.md");
    json!({
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt.trim()},
                {"type": "image_url", "image_url": {"url": PROBE_IMAGE_DATA_URI}},
            ],
        }],
        "max_tokens": PROBE_MAX_TOKENS,
        "provider": {"order": [tag], "allow_fallbacks": false},
    })
}

enum ProbeResult {
    Supported(Option<f64>),
    Unsupported(String),
    Unknown(String),
    Retryable(String),
}

fn classify_probe_response(
    status: reqwest::StatusCode,
    body: &str,
    endpoint: &EndpointInfo,
) -> ProbeResult {
    if status.is_success() {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
            return ProbeResult::Unknown(format!(
                "unparseable response body: {}",
                truncate(body.trim(), PROBE_DETAIL_MAX_CHARS)
            ));
        };
        if let Some(serving) = value.get("provider").and_then(serde_json::Value::as_str)
            && !verify_pinned(Some(serving), endpoint)
        {
            return ProbeResult::Retryable(format!("pin drift: response served by {serving}"));
        }
        if let Some(error) = provider_error(&value) {
            return classify_provider_error(error, body);
        }
        if value
            .get("choices")
            .and_then(serde_json::Value::as_array)
            .is_none_or(Vec::is_empty)
        {
            return ProbeResult::Unknown(format!(
                "response body has no choices: {}",
                truncate(body.trim(), PROBE_DETAIL_MAX_CHARS)
            ));
        }
        let cost = value
            .pointer("/usage/cost")
            .and_then(serde_json::Value::as_f64);
        return ProbeResult::Supported(cost);
    }

    let detail = detail_from_body(status, body);
    classify_failure(Some(status.as_u16()), detail, None)
}

/// Classify a failed probe request. The probe body differs from an ordinary request only by its
/// image content, so a client error on it (other than auth, quota, rate-limit or transient)
/// means the endpoint does not accept image input; transient outcomes stay retryable/unknown.
fn classify_failure(code: Option<u16>, detail: String, message: Option<&str>) -> ProbeResult {
    match code {
        Some(401 | 402) => ProbeResult::Unknown(detail),
        Some(403 | 408 | 429 | 500..=599) => ProbeResult::Retryable(detail),
        Some(400..=499) => ProbeResult::Unsupported(detail),
        _ if message.is_some_and(looks_like_image_refusal) => ProbeResult::Unsupported(detail),
        _ => ProbeResult::Unknown(detail),
    }
}

/// OpenRouter reports post-header failures inside a 2xx body: a top-level `error` object or a
/// choice-level one beside partial content.
fn provider_error(value: &serde_json::Value) -> Option<&serde_json::Value> {
    value
        .get("error")
        .filter(|e| !e.is_null())
        .or_else(|| value.pointer("/choices/0/error").filter(|e| !e.is_null()))
}

fn classify_provider_error(error: &serde_json::Value, body: &str) -> ProbeResult {
    if let Some(message) = error.as_str() {
        let message = message.trim();
        let detail = format!(
            "provider error: {}",
            truncate(message, PROBE_DETAIL_MAX_CHARS)
        );
        return classify_failure(None, detail, Some(message));
    }
    let code = error
        .get("code")
        .and_then(|c| c.as_u64().or_else(|| c.as_str()?.parse().ok()))
        .and_then(|c| u16::try_from(c).ok());
    let message = error_message(error);
    let detail = message.as_deref().map_or_else(
        || {
            format!(
                "provider error: {}",
                truncate(body.trim(), PROBE_DETAIL_MAX_CHARS)
            )
        },
        |m| match code {
            Some(code) => format!(
                "provider error {code}: {}",
                truncate(m, PROBE_DETAIL_MAX_CHARS)
            ),
            None => format!("provider error: {}", truncate(m, PROBE_DETAIL_MAX_CHARS)),
        },
    );
    classify_failure(code, detail, message.as_deref())
}

/// The provider's own text: `error.message`, plus `error.metadata.raw` when OpenRouter wraps a
/// provider failure behind a generic message ("Provider returned error").
fn error_message(error: &serde_json::Value) -> Option<String> {
    let message = error
        .get("message")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty());
    let raw = error
        .pointer("/metadata/raw")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|r| !r.is_empty());
    match (message, raw) {
        (Some(m), Some(r)) if !m.contains(r) => Some(format!("{m}: {r}")),
        (Some(m), _) => Some(m.to_string()),
        (None, Some(r)) => Some(r.to_string()),
        (None, None) => None,
    }
}

fn looks_like_image_refusal(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    ["image", "vision", "modal", "media"]
        .iter()
        .any(|word| lower.contains(word))
}

fn detail_from_body(status: reqwest::StatusCode, body: &str) -> String {
    let trimmed = body.trim();
    let message = serde_json::from_str::<serde_json::Value>(trimmed)
        .ok()
        .and_then(|value| {
            value
                .get("error")
                .and_then(|e| e.as_str().map(str::to_string).or_else(|| error_message(e)))
                .or_else(|| error_message(&value))
        })
        .unwrap_or_else(|| trimmed.to_string());
    let message = truncate(message.trim(), PROBE_DETAIL_MAX_CHARS);
    let code = status.as_u16();
    if message.is_empty() {
        format!("HTTP {code}")
    } else {
        format!("HTTP {code}: {message}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint() -> EndpointInfo {
        EndpointInfo {
            tag: "acme/fp8".to_string(),
            model_id: None,
            name: "Acme".to_string(),
            provider_name: "Acme Provider".to_string(),
            context_length: Some(200_000),
            quantization: None,
            status: Some("0".to_string()),
            supports_implicit_caching: None,
            pricing: None,
        }
    }

    #[test]
    fn probe_body_carries_an_image_and_the_provider_pin() {
        let body = build_probe_body("acme/model-1", "acme/fp8");
        assert_eq!(body["model"], "acme/model-1");
        assert_eq!(body["provider"]["order"][0], "acme/fp8");
        assert_eq!(body["provider"]["allow_fallbacks"], false);
        let content = body["messages"][0]["content"]
            .as_array()
            .expect("multimodal content array");
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[1]["type"], "image_url");
        assert!(
            content[1]["image_url"]["url"]
                .as_str()
                .is_some_and(|u| u.starts_with("data:image/png;base64,"))
        );
    }

    #[test]
    fn the_probe_image_decodes_to_a_png() {
        use base64::Engine as _;
        let encoded = PROBE_IMAGE_DATA_URI
            .strip_prefix("data:image/png;base64,")
            .expect("a PNG data URI");
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .expect("valid base64");
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    #[expect(clippy::too_many_lines)]
    fn probe_responses_classify_image_refusals_and_transients() {
        let ep = endpoint();
        let ok = classify_probe_response(
            reqwest::StatusCode::OK,
            r#"{"provider":"Acme","choices":[{"message":{"content":"OK"}}],"usage":{"cost":0.001}}"#,
            &ep,
        );
        assert!(matches!(ok, ProbeResult::Supported(Some(c)) if (c - 0.001).abs() < 1e-12));

        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::OK, "not json", &ep),
            ProbeResult::Unknown(detail) if detail.contains("unparseable")
        ));

        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::OK, "{}", &ep),
            ProbeResult::Unknown(detail) if detail.contains("no choices")
        ));

        let drift = classify_probe_response(
            reqwest::StatusCode::OK,
            r#"{"provider":"Other","choices":[{"message":{"content":"OK"}}]}"#,
            &ep,
        );
        assert!(matches!(drift, ProbeResult::Retryable(detail) if detail.contains("pin drift")));

        let refusal = classify_probe_response(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"At most 8 image(s) may be provided in one prompt"}}"#,
            &ep,
        );
        match refusal {
            ProbeResult::Unsupported(detail) => {
                assert!(detail.contains("HTTP 400"), "{detail}");
                assert!(detail.contains("At most 8 image"), "{detail}");
            }
            _ => panic!("a 400 image refusal must be unsupported"),
        }

        let wrapped = classify_probe_response(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"code":400,"message":"Provider returned error","metadata":{"raw":"At most 8 image(s) may be provided in one prompt"}}}"#,
            &ep,
        );
        assert!(
            matches!(wrapped, ProbeResult::Unsupported(detail) if detail.contains("At most 8 image"))
        );

        let generic_400 = classify_probe_response(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Invalid type for 'messages[0].content': expected a string, got array"}}"#,
            &ep,
        );
        assert!(
            matches!(generic_400, ProbeResult::Unsupported(detail) if detail.contains("Invalid type"))
        );

        let in_body = classify_probe_response(
            reqwest::StatusCode::OK,
            r#"{"error":{"code":400,"message":"image special token is not allowed"}}"#,
            &ep,
        );
        assert!(
            matches!(in_body, ProbeResult::Unsupported(detail) if detail.contains("image special token"))
        );

        let string_error = classify_probe_response(
            reqwest::StatusCode::OK,
            r#"{"error":"vision is unavailable for this model"}"#,
            &ep,
        );
        assert!(matches!(string_error, ProbeResult::Unsupported(_)));

        let generic_string_error = classify_probe_response(
            reqwest::StatusCode::OK,
            r#"{"error":"internal failure"}"#,
            &ep,
        );
        assert!(matches!(generic_string_error, ProbeResult::Unknown(_)));

        let unavailable = classify_probe_response(
            reqwest::StatusCode::OK,
            r#"{"error":{"code":503,"message":"upstream unavailable"}}"#,
            &ep,
        );
        assert!(matches!(unavailable, ProbeResult::Retryable(_)));

        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::UNAUTHORIZED, "{}", &ep),
            ProbeResult::Unknown(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::PAYMENT_REQUIRED, "{}", &ep),
            ProbeResult::Unknown(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::FORBIDDEN, "{}", &ep),
            ProbeResult::Retryable(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::TOO_MANY_REQUESTS, "{}", &ep),
            ProbeResult::Retryable(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::SERVICE_UNAVAILABLE, "{}", &ep),
            ProbeResult::Retryable(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::UNPROCESSABLE_ENTITY, "{}", &ep),
            ProbeResult::Unsupported(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::PAYLOAD_TOO_LARGE, "{}", &ep),
            ProbeResult::Unsupported(_)
        ));
        assert!(matches!(
            classify_probe_response(reqwest::StatusCode::NOT_FOUND, "{}", &ep),
            ProbeResult::Unsupported(_)
        ));
    }

    #[test]
    fn the_probe_budget_is_separate_and_stops_when_spent() {
        let budget = ProbeBudget::new(0.01);
        assert!(!budget.exhausted());
        budget.record(0.006);
        assert!(!budget.exhausted());
        budget.record(0.006);
        assert!(budget.exhausted());
        assert!((budget.spent() - 0.012).abs() < 1e-12);
    }

    #[test]
    fn not_applied_marks_every_endpoint_not_probed() {
        let outcome = ImageProbeOutcome::not_applied(3);
        assert!(!outcome.applied);
        assert_eq!(outcome.results.len(), 3);
        assert!(
            outcome
                .results
                .iter()
                .all(|r| *r == ImageSupport::NotProbed)
        );
        assert_eq!(outcome.count(ImageSupport::is_unsupported), 0);
    }
}
