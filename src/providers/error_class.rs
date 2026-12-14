//! Provider error classification: one error becomes one [`ErrorClass`], and the hint tables below
//! resolve the cases a status code alone gets wrong. The split decides whether an attempt continues
//! or aborts, so a doomed call does not burn the retry budget; the retry loop is `crate::retry`.

use crate::util::error::HttpError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ErrorClass {
    /// A transient error that may resolve with retries (timeouts, 5xx, 429, …).
    Retryable,
    /// The router has nowhere to send this model (`No endpoints found for <model>`); provider-side,
    /// retryable.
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
/// the no-provider wording ([`UNAVAILABLE_HINTS`]) on any other status — provider-side, retryable;
/// (3) any other 4xx — client errors that never self-heal; (4) 429 by body text:
/// [`RETRYABLE_OVERRIDES`] first, then [`NON_RETRYABLE_HINTS`]; (5) otherwise retryable, 408 and
/// every 5xx included.
pub(crate) fn classify_err(err: &anyhow::Error) -> ErrorClass {
    // Typed path: use the structured fields from HttpError directly.
    if let Some(http_err) = err.downcast_ref::<HttpError>() {
        let body_lower = http_err.body.to_lowercase();

        // Step 1: a refusal, before the status rules, because a provider reports the same rejection
        // with a 400 or inside a 200 body. A 408 and a 429 are the two transient 4xx — their bodies
        // quote upstream metadata that can contain this wording.
        if http_err.status < 500
            && http_err.status != 408
            && http_err.status != 429
            && let Some(class) = refusal_class(&body_lower)
        {
            return class;
        }

        // Step 2: the router has nowhere to send this model — a 404 or a 503, so the wording
        // decides. A 408 and a 429 are excluded: their bodies quote upstream metadata.
        if http_err.status != 408
            && http_err.status != 429
            && UNAVAILABLE_HINTS.iter().any(|h| body_lower.contains(h))
        {
            return ErrorClass::Unavailable;
        }

        if (400..500).contains(&http_err.status) && http_err.status != 408 && http_err.status != 429
        {
            return ErrorClass::InvalidRequest;
        }

        if http_err.status == 429 {
            // 4a. Retryable overrides first: a proxy may embed billing keywords in transient
            // metadata.
            if RETRYABLE_OVERRIDES.iter().any(|h| body_lower.contains(h)) {
                return ErrorClass::Retryable;
            }
            if NON_RETRYABLE_HINTS.iter().any(|h| body_lower.contains(h)) {
                return ErrorClass::InvalidRequest;
            }
        }

        return ErrorClass::Retryable;
    }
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

    #[test]
    fn classify_err_typed_path() {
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

    /// A 429 mentioning account exhaustion is still the provider's rate limit when the envelope
    /// carries its own retry signal: the override must outrank the billing hint.
    #[test]
    fn an_upstream_retryable_override_beats_the_quota_hint() {
        let cases = [
            (
                "rate-limited upstream",
                "Qwen",
                r#""raw":"upstream error: temporarily rate-limited upstream, please retry""#,
            ),
            (
                "shared pool",
                "Alibaba",
                r#""limit_source":"upstream_provider_shared_pool""#,
            ),
        ];
        for (label, provider, signal) in cases {
            let body = format!(
                concat!(
                    r#"{{"error":{{"code":429,"message":"Provider returned error","metadata":"#,
                    r#"{{"provider_name":"{}","provider_error_code":"insufficient_quota","#,
                    r#"{}}}}}}}"#,
                ),
                provider, signal
            );
            let err = test_err(429, &body);
            assert!(
                matches!(classify_err(&err), ErrorClass::Retryable),
                "{label}: 429 with {signal} should be Retryable despite 'insufficient_quota'"
            );
        }
    }
}
