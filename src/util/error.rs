//! Structured error preserving HTTP metadata from HTTP API calls, so classification reads typed
//! fields rather than parsing a message. Construct it at the HTTP boundary, where a
//! `reqwest::Response` is at hand, before stringification into `anyhow::Result`.

use std::fmt;
use std::time::Duration;

/// [`HttpError::status`] and [`HttpError::body`] reach classifiers via `err.downcast_ref`; other
/// sources arrive unwrapped and classify as retryable. Build one through [`HttpError::new`] /
/// [`HttpError::from_response`], which mask the body (see [`crate::util::control_token`]).
#[derive(Debug)]
pub struct HttpError {
    pub status: u16,
    pub body: String,
    pub context: String,
}

impl HttpError {
    /// Build one from an already-read status and body, masking model control tokens: the body
    /// reaches the caller's context, and a token in it must not re-infect the session that reads
    /// it.
    #[must_use]
    pub fn new(status: u16, body: String, context: impl Into<String>) -> Self {
        Self {
            status,
            body: crate::util::control_token::neutralize_owned(body),
            context: context.into(),
        }
    }

    /// Build a [`HttpError`] from a `reqwest::Response`, consuming it.
    pub async fn from_response(response: reqwest::Response, context: impl Into<String>) -> Self {
        let context: String = context.into();
        let status = response.status().as_u16();
        let body = response.text().await.unwrap_or_else(|e| {
            tracing::warn!(
                ?e,
                status,
                context,
                "Failed to read HTTP error response body"
            );
            String::new()
        });
        Self::new(status, body, context)
    }
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} API error ({}): {}",
            self.context, self.status, self.body
        )
    }
}

impl std::error::Error for HttpError {}

/// The `Retry-After` header value in milliseconds, if present.
pub(crate) fn retry_after_header(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(parse_retry_after_value)
}

/// Parse a numeric `Retry-After` value (delta-seconds) into milliseconds. HTTP-date values and
/// out-of-range numbers yield `None`.
fn parse_retry_after_value(value: &str) -> Option<u64> {
    let num_str: String = value
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    let secs = num_str.parse::<f64>().ok()?;
    let millis = Duration::try_from_secs_f64(secs).ok()?.as_millis();
    u64::try_from(millis).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_built_http_error_masks_control_tokens_in_its_body() {
        let err = HttpError::new(
            400,
            r#"{"error":{"message":"text contains <|image|> which is not allowed"}}"#.to_string(),
            "OpenRouter",
        );
        assert!(!err.body.contains("<|"));
        assert!(err.body.contains(crate::util::control_token::PLACEHOLDER));
        assert!(!err.to_string().contains("<|"));
    }

    #[test]
    fn retry_after_parses_delta_seconds() {
        assert_eq!(parse_retry_after_value("5"), Some(5_000));
        assert_eq!(parse_retry_after_value(" 1.5 "), Some(1_500));
    }

    #[test]
    fn retry_after_rejects_overflowing_negative_and_http_date_values() {
        assert_eq!(parse_retry_after_value("99999999999999999999"), None);
        assert_eq!(parse_retry_after_value("-5"), None);
        assert_eq!(
            parse_retry_after_value("Wed, 21 Oct 2015 07:28:00 GMT"),
            None
        );
    }
}
