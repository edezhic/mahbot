//! Provider error classification: one error becomes one [`ErrorClass`], and the hint tables below
//! resolve the cases a status code alone gets wrong. The split decides whether an attempt continues
//! or aborts, so a doomed call does not burn the retry budget; the retry loop is `crate::retry`.

use crate::util::error::HttpError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorClass {
    /// A transient error that may resolve with retries (timeouts, 5xx, 429, 499, …).
    Retryable,
    /// The provider side could not serve the call: the router has nowhere to send this model
    /// (`No endpoints found for <model>`), or the error names the upstream provider that failed.
    /// Provider-side, retryable.
    Unavailable,
    /// The request itself is unacceptable (auth, invalid model, billing/quota, tool schema, context
    /// length).
    InvalidRequest,
    /// The provider refused the request's *content* — inspection, a leaked control token. Terminal.
    ContentRejection,
    /// The provider's guardrail/safety layer refused to answer. Terminal.
    Guardrail,
}

/// Hints that make a 429 retryable even when its body also reads as billing or quota exhaustion,
/// for a typed [`HttpError`] carrying 429 only: proxies forward transient upstream limits whose
/// metadata contains keywords like `insufficient_quota`. Checked **before**
/// [`NON_RETRYABLE_HINTS`], so a body matching both is retryable.
const RETRYABLE_OVERRIDES: &[&str] = &[
    // An upstream provider reports a transient rate limit (e.g. Alibaba/Qwen forwarded by
    // OpenRouter).
    "temporarily rate-limited",
    // An upstream provider's shared pool is exhausted — transient, not account-level.
    "upstream_provider_shared_pool",
];

/// Hints for permanent (non-retryable) errors where the status is ambiguous: 429 is excluded from
/// the 4xx-to-terminal rule, so these billing/quota hints override it rather than retrying an
/// exhausted account forever. Checked **after** [`RETRYABLE_OVERRIDES`]. Auth, context-window and
/// tool-schema errors need no entry — the 4xx check catches them, which keeps a 5xx with a
/// hint-like substring retryable.
const NON_RETRYABLE_HINTS: &[&str] = &[
    "insufficient balance",
    "insufficient_quota",
    "quota exhausted",
    "quota exceeded",
    "error code 1113",
];

/// Vocabulary of the router answering that it has nowhere to send this model: OpenRouter reports it
/// as a 404 or a 503, so the wording decides, not the status.
///
/// Every entry is a whole phrase: step 2 runs before the 4xx-to-terminal rule, so a fragment would
/// turn an ordinary 400 into a retry ladder and start the outage clock on a healthy provider. "No
/// endpoints found matching your data policy" is deliberately unmatched — a privacy setting the
/// same bytes keep failing.
///
/// Accepted trade-off: a retired slug answers with the same phrase as a live model with no provider
/// left, so it rides the ladder to exhaustion; that costs no outcome, while treating the phrase as
/// terminal would end every exhausted run at once.
const UNAVAILABLE_HINTS: &[&str] = &[
    "no endpoints found for",
    "no allowed providers are available",
    "no available model provider",
];

/// 4xx statuses that report the provider's own state — bad credentials, no credits, a refusal, a
/// model it does not serve, its rate limit — so an upstream attribution makes them fail over. Every
/// other 4xx rejects the request's own bytes (400 bad parameters, 413 oversized body, 422
/// unprocessable): retrying the same request would only repeat the verdict.
const PROVIDER_FAILURE_STATUSES: &[u16] = &[401, 402, 403, 404, 429];

/// Vocabulary of a provider refusing the request's **content**. A leaked model control token is the
/// case this exists for: every later request carrying it is refused, so the class is terminal and
/// names the cause the history repair keys on.
const CONTENT_REJECTION_HINTS: &[&str] = &[
    "special token",
    "data_inspection_failed",
    "inappropriate content",
    "content_policy_violation",
    "invalid_image",
    "content policy",
    // OpenRouter's moderation metadata key: a flagged input is refused whatever wording the
    // message uses, so it outranks the provider attribution.
    "flagged_input",
];

/// Vocabulary of a provider's safety layer refusing to answer. Terminal, like a content rejection;
/// the separate label keeps the two apart in the trail. No bare "refusal": a proxy's "upstream
/// refusal" is a transient failure to serve.
const GUARDRAIL_HINTS: &[&str] = &["guardrail", "moderation", "content_filter"];

/// The refusal class a body's wording names, if any, consulted only where the status leaves the
/// class open: a 5xx mentioning moderation is an outage.
fn refusal_class(body_lower: &str) -> Option<ErrorClass> {
    if CONTENT_REJECTION_HINTS
        .iter()
        .any(|h| body_lower.contains(h))
    {
        return Some(ErrorClass::ContentRejection);
    }
    GUARDRAIL_HINTS
        .iter()
        .any(|h| body_lower.contains(h))
        .then_some(ErrorClass::Guardrail)
}

/// Whether the error attributes the failure to an upstream provider rather than to the request: the
/// status is the provider's own state ([`PROVIDER_FAILURE_STATUSES`]) and the body names the
/// provider that returned it (OpenRouter's `error.metadata.provider_name`, `null` when the router
/// itself declined before picking one, and its "Provider returned error" wrapper). A typed
/// `refusal` is the model declining the request's content, not the provider failing to serve it.
fn provider_side_failure(status: u16, body: &str) -> bool {
    if !PROVIDER_FAILURE_STATUSES.contains(&status) {
        return false;
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else {
        return false;
    };
    let Some(error) = value.get("error") else {
        return false;
    };
    if error
        .pointer("/metadata/error_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|kind| kind.eq_ignore_ascii_case("refusal"))
    {
        return false;
    }
    let named = error
        .pointer("/metadata/provider_name")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|name| !name.trim().is_empty());
    let wrapper = error
        .get("message")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|message| {
            message
                .trim()
                .eq_ignore_ascii_case("Provider returned error")
        });
    named || wrapper
}

/// The status a provider error envelope implies inside a 2xx body with no code of its own: a
/// content rejection is a request the provider will refuse again (400), anything else a failure
/// while producing the output (502, retryable). Only the content class is inferred from wording — a
/// code-less body mentioning a guardrail is no evidence of a refusal.
#[must_use]
pub(crate) fn implied_status(body: &str) -> u16 {
    match refusal_class(&body.to_lowercase()) {
        Some(ErrorClass::ContentRejection) => 400,
        _ => 502,
    }
}

/// Classify an error, in this cascade: (1) the refusal wording of [`refusal_class`] on a status
/// below 500 that is neither 408 nor 429 — a 2xx body can carry one, and no retry clears it; (2)
/// the no-provider wording ([`UNAVAILABLE_HINTS`]) on any other non-transient status —
/// provider-side, retryable; (3) a status reporting the provider's own state whose body attributes
/// the failure to the upstream provider ([`provider_side_failure`]) — the provider failed to serve
/// the call, so it retries and its outage clock runs; (4) any other non-transient 4xx — client
/// errors that never self-heal, except 499 (Client Closed Request) which retries like a transport
/// error; (5) a 429 by body text: [`RETRYABLE_OVERRIDES`] first, then
/// [`NON_RETRYABLE_HINTS`]; (6) otherwise retryable, 408, 429, 499 and every 5xx included.
pub(crate) fn classify_err(err: &anyhow::Error) -> ErrorClass {
    let Some(http_err) = err.downcast_ref::<HttpError>() else {
        return ErrorClass::Retryable;
    };
    let body_lower = http_err.body.to_lowercase();
    // The two transient 4xx: their bodies quote upstream metadata, so the status decides.
    let transient = http_err.status == 408 || http_err.status == 429;

    // Step 1: a refusal, before the status rules, because a provider reports the same rejection
    // with a 400 or inside a 200 body. A 408 and a 429 are excluded — their bodies quote
    // upstream metadata that can contain this wording.
    if http_err.status < 500
        && !transient
        && let Some(class) = refusal_class(&body_lower)
    {
        return class;
    }

    // Step 2: the router has nowhere to send this model — a 404 or a 503, so the wording
    // decides.
    if !transient && UNAVAILABLE_HINTS.iter().any(|h| body_lower.contains(h)) {
        return ErrorClass::Unavailable;
    }

    // Step 3: a status the router attributes to the upstream provider's own state — the
    // provider, not the request, failed to serve the call. Retry it so the outage clock runs
    // and the selection moves to the next provider after `MOVE_AFTER`.
    if provider_side_failure(http_err.status, &http_err.body) {
        return ErrorClass::Unavailable;
    }

    // Step 4: any other non-transient 4xx is a client error that never self-heals. A 499 is a
    // reverse proxy closing the call before the provider answered (OpenRouter via Cloudflare on a
    // long-running response), so it retries like a transport error; the body rules above still
    // decide for it first.
    if (400..500).contains(&http_err.status) && !transient && http_err.status != 499 {
        return ErrorClass::InvalidRequest;
    }

    // Step 5: a 429 by body text — retryable overrides first, since a proxy may embed billing
    // keywords in transient metadata.
    if http_err.status == 429 {
        if RETRYABLE_OVERRIDES.iter().any(|h| body_lower.contains(h)) {
            return ErrorClass::Retryable;
        }
        if NON_RETRYABLE_HINTS.iter().any(|h| body_lower.contains(h)) {
            return ErrorClass::InvalidRequest;
        }
    }

    // Step 6: otherwise retryable, 408, 429, 499 and every 5xx included.
    ErrorClass::Retryable
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An [`HttpError`] with context="test".
    fn test_err(status: u16, body: &str) -> anyhow::Error {
        anyhow::Error::from(HttpError {
            status,
            body: body.into(),
            context: "test".into(),
        })
    }

    /// The terminal split: a refusal names its cause, a plain client error does not. A 2xx status
    /// does not exempt a refusal — that is how a post-header rejection arrives.
    #[test]
    fn refusals_are_split_into_content_and_guardrail_classes() {
        let content = test_err(
            400,
            r#"{"error":{"message":"message text contains an image special token"}}"#,
        );
        assert_eq!(classify_err(&content), ErrorClass::ContentRejection);
        let content_200 = test_err(
            200,
            r#"{"error":{"message":"Input image data may contain inappropriate content.","code":"data_inspection_failed"}}"#,
        );
        assert_eq!(classify_err(&content_200), ErrorClass::ContentRejection);
        let guardrail = test_err(403, r#"{"error":{"message":"blocked by guardrail"}}"#);
        assert_eq!(classify_err(&guardrail), ErrorClass::Guardrail);
        // A refusal is terminal whatever its status: an upstream 5xx is the only exception.
        assert_eq!(
            classify_err(&test_err(503, "upstream moderation service unavailable")),
            ErrorClass::Retryable
        );
        assert_eq!(
            classify_err(&test_err(400, r#"{"error":{"message":"bad tool schema"}}"#)),
            ErrorClass::InvalidRequest
        );
    }

    /// A body that merely mentions a refusal is not one: only a content rejection is inferred from
    /// a code-less 2xx body.
    #[test]
    fn a_merely_refusal_flavoured_body_stays_retryable() {
        for body in [
            "upstream refusal",
            "moderation service unavailable",
            "content_filter backend timed out",
        ] {
            let status = implied_status(body);
            assert_eq!(status, 502, "{body}");
            assert_eq!(
                classify_err(&test_err(status, body)),
                ErrorClass::Retryable,
                "{body}"
            );
        }
    }

    /// The router's no-destination answer is a class of its own whatever status carries it, retired
    /// slug included (see [`UNAVAILABLE_HINTS`]).
    #[test]
    fn no_provider_available_is_unavailable_and_not_terminal() {
        for (status, body) in [
            (
                404u16,
                r#"{"error":{"message":"No endpoints found for deepseek/deepseek-v4.1-flash"}}"#,
            ),
            (
                404u16,
                r#"{"error":{"message":"No allowed providers are available for the selected model."}}"#,
            ),
            (
                503u16,
                r#"{"error":{"message":"There is no available model provider that meets your routing requirements"}}"#,
            ),
        ] {
            assert_eq!(
                classify_err(&test_err(status, body)),
                ErrorClass::Unavailable,
                "status {status} with body {body} must be Unavailable"
            );
        }

        assert_eq!(
            classify_err(&test_err(
                404,
                "No endpoints found matching your data policy"
            )),
            ErrorClass::InvalidRequest
        );
        assert_eq!(
            classify_err(&test_err(400, "invalid provider order: manual order")),
            ErrorClass::InvalidRequest
        );
        assert_eq!(
            classify_err(&test_err(400, "routing requirements not met")),
            ErrorClass::InvalidRequest
        );
        assert_eq!(
            classify_err(&test_err(
                408,
                "No endpoints found for deepseek/deepseek-v4.1-flash"
            )),
            ErrorClass::Retryable
        );
        assert_eq!(
            classify_err(&test_err(429, "no available model provider")),
            ErrorClass::Retryable
        );
    }

    /// A 4xx reporting the provider's own state (credentials, credits, refusal, missing model) and
    /// attributed to the upstream provider — OpenRouter's `provider_name` metadata or its
    /// "Provider returned error" wrapper — is the provider failing to serve the call: retryable and
    /// provider-side, so the outage clock runs and the selection moves on after `MOVE_AFTER`.
    #[test]
    fn an_upstream_provider_failure_is_provider_side_for_provider_state_statuses() {
        for (status, body) in [
            (
                403u16,
                r#"{"error":{"message":"Provider returned error","code":403,"metadata":{"raw":"<!doctype html><title>403</title>403 Forbidden","provider_name":"Fireworks","is_byok":false}}}"#,
            ),
            (
                401u16,
                r#"{"error":{"code":401,"message":"Provider returned error","metadata":{"provider_name":"Fireworks"}}}"#,
            ),
            (
                402u16,
                r#"{"error":{"code":402,"message":"Provider returned error","metadata":{"provider_name":"Fireworks"}}}"#,
            ),
            (
                404u16,
                r#"{"error":{"code":404,"message":"Provider returned error","metadata":{"provider_name":"Fireworks"}}}"#,
            ),
            (
                403u16,
                r#"{"error":{"code":403,"message":"Provider returned error"}}"#,
            ),
        ] {
            assert_eq!(
                classify_err(&test_err(status, body)),
                ErrorClass::Unavailable,
                "status {status} with body {body} must be provider-side and retryable"
            );
        }
        // A provider-attributed 429 is `Unavailable` too (`PROVIDER_FAILURE_STATUSES` includes
        // it, asserted above); a router-side 429 stays `Retryable`, or `InvalidRequest` with a
        // quota hint. 5xx stay `Retryable` regardless of the provider wording.
        assert_eq!(
            classify_err(&test_err(
                502,
                r#"{"error":{"code":502,"message":"Provider returned error","metadata":{"provider_name":"Fireworks"}}}"#
            )),
            ErrorClass::Retryable
        );
    }

    /// Naming a provider does not turn a rejection of the request itself into a retry: content,
    /// length and validation verdicts stay terminal — a 400 is the provider refusing these bytes,
    /// with or without a typed code — and a body naming no provider is the router declining the
    /// request.
    #[test]
    fn a_request_rejection_stays_terminal_even_when_a_provider_is_named() {
        for (status, body) in [
            // Live OpenRouter 400: a provider-attributed rejection with no `error_type` at all.
            (
                400u16,
                r#"{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"{\"error\":{\"message\":\"At most 8 image(s) may be provided in one prompt. (parameter=image)\",\"type\":\"BadRequestError\",\"param\":\"image\",\"code\":400}}","provider_name":"Anyscale","is_byok":false,"provider_error_code":"400"}}}"#,
            ),
            (
                413u16,
                r#"{"error":{"code":413,"message":"Provider returned error","metadata":{"provider_name":"Fireworks"}}}"#,
            ),
            (
                422u16,
                r#"{"error":{"code":422,"message":"Provider returned error","metadata":{"provider_name":"Fireworks"}}}"#,
            ),
            (
                403u16,
                r#"{"error":{"code":403,"message":"Provider returned error","metadata":{"provider_name":"Fireworks","error_type":"refusal"}}}"#,
            ),
            (
                403u16,
                r#"{"error":{"code":403,"message":"Provider returned error","metadata":{"provider_name":"Fireworks","error_type":"Refusal"}}}"#,
            ),
        ] {
            assert_eq!(
                classify_err(&test_err(status, body)),
                ErrorClass::InvalidRequest,
                "status {status} with body {body} must stay a request rejection"
            );
        }
        // A content-policy verdict is a terminal refusal whichever status carries it.
        assert_eq!(
            classify_err(&test_err(
                403,
                r#"{"error":{"code":403,"message":"Provider returned error","metadata":{"provider_name":"Google","error_type":"content_policy_violation"}}}"#
            )),
            ErrorClass::ContentRejection
        );
        // A moderation flag names the provider too, but the flagged input is the request's content.
        assert_eq!(
            classify_err(&test_err(
                403,
                r#"{"error":{"code":403,"message":"Input was flagged","metadata":{"provider_name":"OpenAI","flagged_input":"...","reasons":["violence"]}}}"#
            )),
            ErrorClass::ContentRejection
        );
        // `provider_name: null` names no upstream provider: the router declined before picking one.
        assert_eq!(
            classify_err(&test_err(
                403,
                r#"{"error":{"message":"The request is prohibited due to a violation of provider Terms Of Service.","code":403,"metadata":{"provider_name":null}}}"#
            )),
            ErrorClass::InvalidRequest
        );
        // A router-side rejection carries no provider attribution at all.
        for (status, body) in [
            (
                401u16,
                r#"{"error":{"code":401,"message":"Invalid API key"}}"#,
            ),
            (
                402u16,
                r#"{"error":{"code":402,"message":"Insufficient credits"}}"#,
            ),
            (
                400u16,
                r#"{"error":{"code":400,"message":"Invalid request"}}"#,
            ),
        ] {
            assert_eq!(
                classify_err(&test_err(status, body)),
                ErrorClass::InvalidRequest,
                "status {status} with body {body} must stay a client error"
            );
        }
    }

    #[test]
    fn transient_statuses_stay_retryable() {
        assert!(matches!(
            classify_err(&test_err(429, "Too Many Requests")),
            ErrorClass::Retryable
        ));
        assert!(matches!(
            classify_err(&test_err(429, "rate limit exceeded")),
            ErrorClass::Retryable
        ));

        assert!(matches!(
            classify_err(&test_err(408, "Request Timeout")),
            ErrorClass::Retryable
        ));
        assert_eq!(
            classify_err(&test_err(408, r#"{"error":{"message":"invalid request"}}"#)),
            ErrorClass::Retryable
        );

        // 499 Client Closed Request: a gateway dropping a long-running call, not a bad request.
        assert_eq!(
            classify_err(&test_err(499, "Client Closed Request")),
            ErrorClass::Retryable
        );
        assert_eq!(
            classify_err(&test_err(
                499,
                r#"{"error":{"message":"Provider returned error","code":6001}}"#
            )),
            ErrorClass::Retryable
        );

        assert_eq!(
            classify_err(&test_err(
                502,
                "Your chosen model is down or we received an invalid response from it"
            )),
            ErrorClass::Retryable
        );

        assert_eq!(
            classify_err(&test_err(502, "upstream model not found")),
            ErrorClass::Retryable
        );
    }

    /// A 499 stays subject to the body rules: a refusal in its body still ends the call, and a
    /// no-endpoint hint still reports the router.
    #[test]
    fn a_499_keeps_the_body_rules_ahead_of_the_retryable_default() {
        assert_eq!(
            classify_err(&test_err(
                499,
                r#"{"error":{"message":"content_policy_violation"}}"#
            )),
            ErrorClass::ContentRejection
        );
        assert_eq!(
            classify_err(&test_err(499, "No endpoints found for some/model")),
            ErrorClass::Unavailable
        );
    }

    /// A 429 mentioning account exhaustion is still retryable when the envelope names the upstream
    /// provider or carries an upstream retry signal: the attribution and the override outrank the
    /// billing hint; a router-side 429 reading as quota exhaustion stays terminal.
    #[test]
    fn an_upstream_retryable_override_beats_the_quota_hint() {
        let signals = [
            (
                "rate-limited upstream",
                r#""raw":"upstream error: temporarily rate-limited upstream, please retry""#,
            ),
            (
                "shared pool",
                r#""limit_source":"upstream_provider_shared_pool""#,
            ),
        ];
        for (label, signal) in signals {
            // No provider attribution: the override phrase alone outranks the billing hint.
            let unattributed = format!(
                concat!(
                    r#"{{"error":{{"code":429,"message":"rate limited","metadata":"#,
                    r#"{{"provider_error_code":"insufficient_quota",{}}}}}}}"#,
                ),
                signal
            );
            assert!(
                matches!(
                    classify_err(&test_err(429, &unattributed)),
                    ErrorClass::Retryable
                ),
                "{label}: the override phrase must beat 'insufficient_quota' on its own"
            );

            let attributed = format!(
                concat!(
                    r#"{{"error":{{"code":429,"message":"Provider returned error","metadata":"#,
                    r#"{{"provider_name":"Qwen","provider_error_code":"insufficient_quota","#,
                    r#"{}}}}}}}"#,
                ),
                signal
            );
            assert!(
                matches!(
                    classify_err(&test_err(429, &attributed)),
                    ErrorClass::Unavailable
                ),
                "{label}: a provider-attributed 429 is the provider's limit despite 'insufficient_quota'"
            );
        }

        // The provider attribution alone makes a 429 the provider's limit, no override phrase
        // needed; a router-side 429 reading as quota exhaustion stays terminal.
        assert_eq!(
            classify_err(&test_err(
                429,
                r#"{"error":{"code":429,"message":"Provider returned error","metadata":{"provider_name":"Fireworks","provider_error_code":"insufficient_quota"}}}"#
            )),
            ErrorClass::Unavailable
        );
        assert_eq!(
            classify_err(&test_err(
                429,
                r#"{"error":{"code":429,"message":"insufficient_quota"}}"#
            )),
            ErrorClass::InvalidRequest
        );
    }
}
