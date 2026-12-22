//! Bounded continuation recovery for a reasoning-only stop, shared by the agent loop and
//! `mahbot ask`.
//!
//! The tail is **appended-only**: the first in-class response's thinking is replayed as an
//! assistant turn plus the continuation nudge, and each later in-class response appends its own
//! pair. A transport failure never grows the tail — the next attempt re-sends the previous request
//! byte-identically, keeping the prefix cache-stable — and the tail lives only in the re-request
//! list, never in the session transcript.
//!
//! Bounded by [`crate::retry::RetryPolicy::continuation`], checked against
//! [`crate::shutdown::aborting`] and the host's cancel state between attempts. Exhaustion returns a
//! [`crate::retry::RetryExhausted`] with `last_raw: None` and a class from the last failure
//! ([`crate::retry::FailureClass::NoResponse`], or `Shutdown` when the global abort fired) — the
//! thinking text is never embedded.

use std::time::Instant;

use super::is_reasoning_only_stop;
use crate::providers::reasoning::assistant_replay_payload;
use crate::providers::selection::ProviderSelection;
use crate::{Agent, ChatMessage, ChatRequest, ChatResponse};

/// What the continuation loop needs from its caller: how to build a request for the current tail,
/// the conversation's provider selection, and whether the conversation was cancelled.
pub(crate) trait ContinuationHost {
    /// Build the request for `tail` — the first reasoning pair plus any pairs appended since.
    /// Called only when the tail grew, so a retryable failure re-sends the previous request
    /// byte-identically and a concurrent config hot-reload is not picked up mid-retry.
    fn build_request(&mut self, tail: &[ChatMessage]) -> ChatRequest;

    /// The conversation's provider selection, moved on a provider-unavailable failure.
    fn selection(&mut self) -> &mut ProviderSelection;

    /// Whether the conversation was cancelled; a caller with no cancel token keeps the default.
    fn is_cancelled(&self) -> bool {
        false
    }
}

/// The agent loop's view of the continuation: requests are rebuilt from the agent's current model,
/// tools, reasoning effort and held provider whenever the tail grows, so a hot-reload is reflected.
pub(super) struct AgentContinuation<'a> {
    agent: &'a mut Agent,
    base: Vec<ChatMessage>,
    purpose: &'static str,
}

impl<'a> AgentContinuation<'a> {
    pub(super) fn new(agent: &'a mut Agent, base: Vec<ChatMessage>, purpose: &'static str) -> Self {
        Self {
            agent,
            base,
            purpose,
        }
    }
}

impl ContinuationHost for AgentContinuation<'_> {
    fn build_request(&mut self, tail: &[ChatMessage]) -> ChatRequest {
        let mut messages = self.base.clone();
        messages.extend(tail.iter().cloned());
        self.agent.build_chat_request(messages, self.purpose)
    }

    fn selection(&mut self) -> &mut ProviderSelection {
        &mut self.agent.provider
    }

    fn is_cancelled(&self) -> bool {
        self.agent.is_cancelled()
    }
}

/// Run the bounded reasoning-only continuation starting from `first`, the in-class response that
/// triggered it.
pub(crate) async fn continue_reasoning_only_stop(
    host: &mut impl ContinuationHost,
    first: ChatResponse,
) -> Result<ChatResponse, crate::retry::RetryExhausted> {
    let policy = crate::retry::RetryPolicy::continuation();
    let operation_started = Instant::now();
    let nudge = crate::prompt::load_prompt("resume_unfinished_turn.md")
        .trim()
        .to_string();
    let mut failures: Vec<crate::retry::RetryFailureRecord> = Vec::new();
    let mut last_request: Option<ChatRequest> = None;
    let mut operation: Option<crate::stats::LlmOperationCtx> = None;

    // Seed the tail with the FIRST in-class response's reasoning + the continuation nudge. Each
    // LATER in-class response appends its own pair, so a transport failure never duplicates the
    // thinking.
    let mut tail: Vec<ChatMessage> = vec![
        ChatMessage::assistant(
            assistant_replay_payload(None, &[], first.reasoning.as_ref()).to_string(),
        ),
        ChatMessage::user(nudge.clone()),
    ];
    // True when a new pair was appended since the last request was built: otherwise the previous
    // one is re-sent verbatim.
    let mut tail_grew = true;

    for attempt in 1..=policy.max_attempts {
        let attempt_started = Instant::now();
        if crate::shutdown::aborting() {
            failures.push(crate::retry::RetryFailureRecord::new_simple(
                crate::retry::FailureClass::Shutdown,
                &anyhow::anyhow!("global shutdown or drain during continuation recovery"),
                None,
            ));
            break;
        }
        if host.is_cancelled() {
            break;
        }

        let request = if tail_grew {
            tail_grew = false;
            let built = host.build_request(&tail);
            if operation.is_none() {
                operation = crate::stats::LlmOperationCtx::from_request(&built);
            }
            last_request = Some(built.clone());
            built
        } else {
            last_request
                .clone()
                .expect("the first iteration always builds a request")
        };

        match crate::providers::chat_scoped(request.clone()).await {
            // Still thinking with no answer — record the attempt, append the NEW reasoning as the
            // next tail pair, and continue.
            Ok(resp) if is_reasoning_only_stop(&resp) => {
                let rec = crate::retry::RetryFailureRecord::with_metadata(
                    crate::retry::FailureClass::NoResponse,
                    &anyhow::anyhow!(
                        "model returned only reasoning with no answer \
                         (continuation attempt {attempt})"
                    ),
                    resp.finish_reason.clone(),
                    None,
                );
                record_continuation_failure(operation.as_ref(), attempt, &rec, attempt_started);
                failures.push(rec);
                tail.push(ChatMessage::assistant(
                    assistant_replay_payload(None, &[], resp.reasoning.as_ref()).to_string(),
                ));
                tail.push(ChatMessage::user(nudge.clone()));
                tail_grew = true;
            }
            Ok(resp) => {
                crate::stats::record_llm_success(&request, operation_started, attempt, &resp);
                return Ok(resp);
            }
            // Provider failure — break on non-retryable (a payload-rejecting 400 must not burn the
            // budget).
            Err(err) => {
                record_continuation_failure(
                    operation.as_ref(),
                    attempt,
                    &err.record,
                    attempt_started,
                );
                failures.push(err.record);
                if !err.class.is_retryable() {
                    break;
                }
                // A provider that has been down for the whole window: this attempt and every
                // rebuild below continue on the next available one.
                if let Some(request) = last_request.as_mut() {
                    crate::retry::switch_provider(
                        err.class,
                        host.selection(),
                        request,
                        operation.as_mut(),
                    );
                }
            }
        }
    }

    let final_class = failures
        .last()
        .map_or(crate::retry::FailureClass::NoResponse, |r| r.class);
    let exhausted = crate::retry::RetryExhausted::with_last_raw(failures, final_class, None);
    match last_request {
        Some(request) => crate::retry::fail_exhausted(&request, operation_started, exhausted),
        None => Err(exhausted),
    }
}

/// Persist one continuation-attempt failure row when the operation is metadata-tracked (fail-open).
fn record_continuation_failure(
    operation: Option<&crate::stats::LlmOperationCtx>,
    attempt: u32,
    rec: &crate::retry::RetryFailureRecord,
    attempt_started: Instant,
) {
    if let Some(op) = operation {
        crate::stats::record_llm_attempt_failure(op, attempt, rec, Some(attempt_started));
    }
}
