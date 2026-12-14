//! Model control tokens that leak into plain text.
//!
//! A model can emit one of its own control tokens as ordinary reply text (observed: an image
//! token), which a provider then rejects on every later request carrying it — sticky, since the
//! text lives in the session history forever. Such a token must never leave the product toward a
//! provider, nor be handed out raw to an agent, a ticket or the debug console.
//!
//! The replacement is deterministic and idempotent — the body is rebuilt on every retry, so an
//! unstable substitution would break the provider's prompt-prefix cache or re-expose the token —
//! and plain ASCII, so it cannot break the JSON envelope it lands in. The product's own markers,
//! `[IMAGE:…]` included, stay untouched.

use std::borrow::Cow;
use std::sync::LazyLock;

use regex::Regex;

/// What a token becomes: visible, and not one of the product's attachment markers (they need a
/// `KIND:` prefix).
pub(crate) const PLACEHOLDER: &str = "[model-control-token]";

/// The token envelope: `<` + bar + payload + bar + `>`. The payload is unbounded by design: a miss
/// leaves the session permanently refused, a false positive only costs a placeholder.
static CONTROL_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<[|｜][^>]*[|｜]>").expect("CONTROL_TOKEN_RE must compile"));

/// Replace every token with [`PLACEHOLDER`], borrowing when there is none: `Cow::Owned` is the
/// "this text changed" answer.
#[must_use]
pub(crate) fn neutralize(text: &str) -> Cow<'_, str> {
    CONTROL_TOKEN_RE.replace_all(text, PLACEHOLDER)
}

pub(crate) fn neutralize_in_place(text: &mut String) {
    if let Cow::Owned(cleaned) = neutralize(text) {
        *text = cleaned;
    }
}

#[must_use]
pub(crate) fn neutralize_owned(text: String) -> String {
    let mut text = text;
    neutralize_in_place(&mut text);
    text
}

/// [`neutralize`] every string in a JSON value, in place: tool descriptions and parameter schemas
/// are free text from prompt assets and custom tools, so no per-field walk promises coverage;
/// object keys stay untouched.
pub(crate) fn neutralize_json(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(text) => neutralize_in_place(text),
        serde_json::Value::Array(items) => items.iter_mut().for_each(neutralize_json),
        serde_json::Value::Object(map) => map.values_mut().for_each(neutralize_json),
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_token_envelope_is_replaced_with_the_placeholder() {
        let token = "<|image|>";
        assert_eq!(
            neutralize(&format!("a {token} b")),
            "a [model-control-token] b"
        );
        assert_eq!(neutralize("<｜deepseek_special｜>"), PLACEHOLDER);
        let long_inner = format!("<|{}|>", "x".repeat(500));
        assert_eq!(neutralize(&long_inner), PLACEHOLDER);
    }

    #[test]
    fn product_markers_and_ordinary_text_are_untouched() {
        for text in [
            "[IMAGE:/tmp/a.png]",
            "[VIDEO:https://example.test/v.mp4]",
            "a < b | c > d",
            "<|unclosed",
            "|>",
        ] {
            assert!(
                matches!(neutralize(text), Cow::Borrowed(_)),
                "{text} must not be rewritten"
            );
        }
    }

    #[test]
    fn neutralizing_json_keeps_a_nested_arguments_string_parseable() {
        let mut value = serde_json::json!({
            "q": "look <|image|> here",
            "nested": ["<|a|>", 1, null],
            "schema": { "note": { "description": "x <|b|>" } },
        });
        neutralize_json(&mut value);
        let arguments = serde_json::to_string(&value).unwrap();
        assert!(!arguments.contains("<|"));
        let reparsed: serde_json::Value = serde_json::from_str(&arguments).unwrap();
        assert_eq!(reparsed["q"], format!("look {PLACEHOLDER} here"));
        assert_eq!(
            reparsed["schema"]["note"]["description"],
            format!("x {PLACEHOLDER}")
        );
    }
}
