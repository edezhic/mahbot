//! Repair plan for a history a provider refused over a leaked control token.
//!
//! A persisted token is sticky: every later turn re-sends it, so the session stays dead until the
//! rows are rewritten.

use std::borrow::Cow;

use crate::ChatMessage;
use crate::retry::RetryExhausted;
use crate::util::control_token;

/// Every token-bearing row's index and neutralized content; empty for a retryable class, which says
/// nothing about content. All matching rows are rewritten: one token can be re-emitted.
#[must_use]
pub(crate) fn leaked_token_rewrites(
    exhausted: &RetryExhausted,
    history: &[ChatMessage],
) -> Vec<(usize, String)> {
    if !exhausted.final_class.is_deterministic() {
        return Vec::new();
    }
    history
        .iter()
        .enumerate()
        .filter_map(
            |(index, message)| match control_token::neutralize(&message.content) {
                Cow::Borrowed(_) => None,
                Cow::Owned(cleaned) => Some((index, cleaned)),
            },
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retry::{FailureClass, RetryFailureRecord};

    /// A single-failure trail of the given class.
    fn trail(class: FailureClass) -> RetryExhausted {
        let inner = anyhow::anyhow!("the provider refused this request");
        RetryExhausted::with_last_raw(
            vec![RetryFailureRecord::new_simple(class, &inner, None)],
            class,
            None,
        )
    }

    /// A token is found in a reply and in a tool result, never in a user message.
    #[test]
    fn detection_returns_the_rewrite_of_every_token_bearing_message() {
        let history = vec![
            ChatMessage::system("role description"),
            ChatMessage::user("a clean question"),
            ChatMessage::assistant("here it is <|image|> as text"),
            ChatMessage::tool_result("call_1", "tool result with <|endoftext|> inside"),
            ChatMessage::assistant("a clean reply"),
        ];
        for class in [
            FailureClass::ContentRejection,
            FailureClass::Guardrail,
            FailureClass::InvalidRequest,
        ] {
            let rewrites = leaked_token_rewrites(&trail(class), &history);
            assert_eq!(
                rewrites.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
                vec![2, 3],
                "every token-bearing row is reported for {class:?}"
            );
            assert_eq!(
                rewrites[0].1, "here it is [model-control-token] as text",
                "a reply is rewritten in place for {class:?}"
            );
            assert!(
                !rewrites[1].1.contains("<|"),
                "a tool-result envelope is rewritten for {class:?}"
            );
        }
    }

    /// A second plan over the repaired history is empty — the loop-safety guarantee.
    #[test]
    fn a_repaired_history_cannot_produce_a_second_repair() {
        let history = vec![ChatMessage::assistant("reply with <|image|> in it")];
        let trail = trail(FailureClass::ContentRejection);
        let rewrites = leaked_token_rewrites(&trail, &history);
        assert_eq!(
            rewrites,
            vec![(0, "reply with [model-control-token] in it".to_string())]
        );

        let repaired = vec![ChatMessage::assistant(rewrites[0].1.clone())];
        assert!(leaked_token_rewrites(&trail, &repaired).is_empty());
    }
}
