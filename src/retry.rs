//! Outer retry orchestration for the expensive LLM paths, and the **single retry authority** for
//! them: provider-internal retries are suppressed on these calls (see [`Provider::chat_scoped`]),
//! so provider HTTP calls per operation are bounded by the policy in effect.
//!
//! The caller list — agent-loop chat, structured extraction, grouping repair, deep-research
//! synthesis — is deliberately non-exhaustive: behaviour is defined by the policy constructors, not
//! by per-path documentation.
//!
//! Request parameters (model, messages, tools, max_tokens, reasoning_effort, pinned provider) are
//! byte-identical across ALL attempts, preserving the prompt cache: only the pinned provider moves
//! after [`crate::providers::selection::MOVE_AFTER`] of outage, and appended retry feedback extends
//! the cached prefix. reasoning_effort is FIXED; there is no escalation of any kind.
//!
//! A terminal class ([`FailureClass::InvalidRequest`], [`FailureClass::ContentRejection`],
//! [`FailureClass::Guardrail`]) ends the loop after the FIRST attempt, since the same bytes would
//! be refused the same way; transport, timeout, overload, truncation, empty responses and the
//! router's no-provider answer keep retrying.
//!
//! Five policies, snapshotted once at operation start ([`RetryPolicy`]): default
//! ([`RetryPolicy::current`], 13 attempts over a 5/10/20/40/60/60… s ladder), synthesis (3 total
//! attempts, 30–45 s), comment (3, default backoff — a long retry would stall the pipeline),
//! continuation (3, no sleep) and extract (3, 1–5 s). All share ±25% jitter on the SLEEP ONLY,
//! Retry-After clamped to [5000 ms, 60000 ms], shutdown-abortability, and no wall-clock cap — the
//! one exception is the answer transformation, which bounds its whole operation with
//! [`crate::extract::DEADLINE`] instead of a policy.
//!
//! The TTFB and body-read waits are bounded by the 600 s idle timeout, resetting while data flows;
//! every failed attempt appends a [`RetryFailureRecord`] to the trail, and a metadata-carrying
//! operation also persists one `llm_failures` row per attempt.

use std::fmt;
use std::time::{Duration, Instant};

#[cfg(test)]
use crate::util::UnwrapPoison;
use crate::{ChatRequest, ChatResponse};

pub(crate) const DEFAULT_RETRY_MAX_ATTEMPTS: u32 = 13;
const DEFAULT_RETRY_BASE_BACKOFF_MS: u64 = 5_000;
const DEFAULT_RETRY_MAX_BACKOFF_MS: u64 = 60_000;

/// Synthesis schedule: total calls (1 synthesis + up to N-1 repair rounds), 30–45 s backoff band.
const DEFAULT_SYNTHESIS_MAX_ATTEMPTS: u32 = 3;
const DEFAULT_SYNTHESIS_BASE_BACKOFF_MS: u64 = 30_000;
const DEFAULT_SYNTHESIS_MAX_BACKOFF_MS: u64 = 45_000;

/// Fail-open comment-extraction attempt budget.
const DEFAULT_COMMENT_MAX_ATTEMPTS: u32 = 3;

/// Continuation schedule: up to 3 appended-only re-requests, so a stuck reasoning-only model fails
/// the turn safely.
const DEFAULT_CONTINUATION_MAX_ATTEMPTS: u32 = 3;

/// The `extract` transformation's attempt budget.
const DEFAULT_EXTRACT_MAX_ATTEMPTS: u32 = 3;

/// The single timeout governing every LLM chat request: the TTFB wait and each body-read chunk
/// wait, resetting while data flows. A stalled attempt is aborted and retried; a slow-but-healthy
/// generation is never cut.
pub(crate) const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(600);

/// Lower clamp for Retry-After honouring.
const RETRY_AFTER_MIN_MS: u64 = 5_000;
/// Upper clamp for Retry-After honouring — 60 s on every scoped path.
pub(crate) const RETRY_AFTER_MAX_MS: u64 = 60_000;

// Snapshotted at operation start, so a hot reload mid-retry cannot change the schedule; invalid
// configured values fall back to defaults.
#[derive(Debug, Clone)]
pub(crate) struct RetryPolicy {
    /// Total loop attempts (default 13). The operation makes at most this many provider HTTP calls.
    pub max_attempts: u32,
    pub base_backoff_ms: u64,
    pub max_backoff_ms: u64,
}

impl RetryPolicy {
    #[must_use]
    fn default() -> Self {
        Self {
            max_attempts: DEFAULT_RETRY_MAX_ATTEMPTS,
            base_backoff_ms: DEFAULT_RETRY_BASE_BACKOFF_MS,
            max_backoff_ms: DEFAULT_RETRY_MAX_BACKOFF_MS,
        }
    }

    #[must_use]
    pub(crate) fn current() -> Self {
        Self::default().apply_test_override()
    }

    /// The synthesis policy: `synthesis_max_attempts` is the TOTAL call count (1 synthesis + N-1
    /// repair rounds).
    #[must_use]
    pub(crate) fn synthesis() -> Self {
        Self {
            max_attempts: DEFAULT_SYNTHESIS_MAX_ATTEMPTS,
            base_backoff_ms: DEFAULT_SYNTHESIS_BASE_BACKOFF_MS,
            max_backoff_ms: DEFAULT_SYNTHESIS_MAX_BACKOFF_MS,
        }
        .apply_test_override()
    }

    /// The comment-only extraction policy: a bounded count avoids stalling the pipeline (the
    /// 13-attempt budget is for verdict gates).
    #[must_use]
    pub(crate) fn comment() -> Self {
        Self {
            max_attempts: DEFAULT_COMMENT_MAX_ATTEMPTS,
            base_backoff_ms: DEFAULT_RETRY_BASE_BACKOFF_MS,
            max_backoff_ms: DEFAULT_RETRY_MAX_BACKOFF_MS,
        }
        .apply_test_override()
    }

    /// The continuation policy. No inter-attempt sleep: the appended-only tail keeps the prefix
    /// byte-stable.
    #[must_use]
    pub(crate) fn continuation() -> Self {
        Self {
            max_attempts: DEFAULT_CONTINUATION_MAX_ATTEMPTS,
            base_backoff_ms: 0,
            max_backoff_ms: 0,
        }
        .apply_test_override()
    }

    /// The `extract` policy: 3 attempts on a short ladder, because delivery waits on it.
    #[must_use]
    pub(crate) fn extract() -> Self {
        Self {
            max_attempts: DEFAULT_EXTRACT_MAX_ATTEMPTS,
            base_backoff_ms: 1_000,
            max_backoff_ms: 5_000,
        }
        .apply_test_override()
    }

    /// Test seam: an override installed via [`swap_test_retry_policy`] wins; poison-tolerant, and a
    /// no-op outside tests.
    #[must_use]
    fn apply_test_override(self) -> Self {
        #[cfg(test)]
        if let Some(p) = test_override() {
            return p;
        }
        self
    }
}

#[cfg(test)]
static TEST_POLICY_OVERRIDE: std::sync::RwLock<Option<RetryPolicy>> = std::sync::RwLock::new(None);

#[cfg(test)]
fn test_override() -> Option<RetryPolicy> {
    let guard = TEST_POLICY_OVERRIDE.read().unwrap_poison();
    guard.as_ref().cloned()
}

#[cfg(test)]
pub(crate) fn swap_test_retry_policy(policy: RetryPolicy) -> Option<RetryPolicy> {
    let mut guard = TEST_POLICY_OVERRIDE.write().unwrap_poison();
    let previous = guard.take();
    *guard = Some(policy);
    previous
}

#[cfg(test)]
pub(crate) fn restore_test_retry_policy(previous: Option<RetryPolicy>) {
    *TEST_POLICY_OVERRIDE.write().unwrap_poison() = previous;
}

#[cfg(test)]
pub(crate) fn tiny_test_policy() -> RetryPolicy {
    RetryPolicy {
        max_attempts: 3,
        base_backoff_ms: 1,
        max_backoff_ms: 1,
    }
}

/// The canonical backoff sequence (ms): pure doubling from `base_backoff_ms`, capped at
/// `max_backoff_ms`.
#[must_use]
fn backoff_sequence(policy: &RetryPolicy) -> Vec<u64> {
    let sleeps = policy.max_attempts.saturating_sub(1) as usize;
    let mut seq = Vec::with_capacity(sleeps);
    for i in 0..sleeps {
        let doubled = policy.base_backoff_ms.saturating_mul(1u64 << i.min(6));
        seq.push(doubled.min(policy.max_backoff_ms));
    }
    seq
}

/// ±25% jitter around `base_ms`, so parallel agents retrying the same error don't synchronize.
/// Jitter touches the SLEEP ONLY, never the request bytes.
#[must_use]
fn jittered_backoff_ms(base_ms: u64) -> u64 {
    base_ms - base_ms / 4 + (rand::random::<u64>() % (base_ms / 2).max(1))
}

/// The sleep for one gap: Retry-After when present, clamped to [5000 ms, 60000 ms]; else ±25%
/// jitter on the schedule backoff.
#[must_use]
fn compute_sleep_ms(schedule_ms: u64, retry_after_ms: Option<u64>) -> u64 {
    if let Some(ra) = retry_after_ms {
        ra.clamp(RETRY_AFTER_MIN_MS, RETRY_AFTER_MAX_MS)
    } else {
        jittered_backoff_ms(schedule_ms)
    }
}

// Failure classification. The repair-validation variants are retryable and only ever produced by
// the grouping core; the terminal split exists so a rejection the provider would repeat for the
// same bytes stops after one attempt.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailureClass {
    /// Network/transport error (connection reset, timeouts, 5xx, 429) — overload included;
    /// retryable.
    Transport,
    /// The provider side could not serve the call: no provider can serve this model, or the named
    /// upstream provider returned an error. Retryable, and it must never be terminal nor suppress
    /// dead-session recovery.
    Unavailable,
    /// Server truncated the response envelope: body-read error or content-length mismatch.
    TruncatedEnvelope,
    Parse,
    OutOfRangeScore,
    /// Parsed, but a caller-supplied JSON schema rejected the value's shape.
    SchemaMismatch,
    /// Repair-round group rejected: an item id out of range, or already placed in a frozen group.
    Membership,
    Completeness,
    ContradictionAgents,
    /// A validation rejection outside the granular categories.
    ValidationOther,
    /// Provider returned text cut at its output-token limit (finish_reason "length").
    TruncatedOutput,
    NoResponse,
    /// The request itself is unacceptable: auth, model, tool schema, context length, billing.
    /// Terminal.
    InvalidRequest,
    /// The provider refused the request's *content*. Terminal.
    ContentRejection,
    /// The provider's guardrail/safety layer refused to answer. Terminal.
    Guardrail,
    Shutdown,
    /// The operation's own deadline was reached: the budget is spent, so the answer is forwarded
    /// unchanged.
    Deadline,
}

impl FailureClass {
    #[must_use]
    pub(crate) const fn is_retryable(self) -> bool {
        !matches!(
            self,
            Self::InvalidRequest
                | Self::ContentRejection
                | Self::Guardrail
                | Self::Shutdown
                | Self::Deadline
        )
    }

    /// Whether re-sending the same request is pointless — what the dead-session poller needs. A
    /// shutdown and a spent deadline are not verdicts on the request.
    #[must_use]
    pub(crate) const fn is_deterministic(self) -> bool {
        !self.is_retryable() && !matches!(self, Self::Shutdown | Self::Deadline)
    }

    /// Whether the provider could not serve the call — the set that starts its outage clock:
    /// transport failures, timeouts, server errors, rate limits, no-provider.
    #[must_use]
    pub(crate) const fn provider_unavailable(self) -> bool {
        matches!(self, Self::Transport | Self::Unavailable)
    }

    #[must_use]
    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Transport => "transport",
            Self::Unavailable => "provider_unavailable",
            Self::TruncatedEnvelope => "truncated_envelope",
            Self::Parse => "parse",
            Self::OutOfRangeScore => "out_of_range_score",
            Self::SchemaMismatch => "schema_mismatch",
            Self::Membership => "membership",
            Self::Completeness => "completeness",
            Self::ContradictionAgents => "contradiction_agents",
            Self::ValidationOther => "validation_other",
            Self::TruncatedOutput => "truncated_output",
            Self::NoResponse => "no_response",
            Self::InvalidRequest => "invalid_request",
            Self::ContentRejection => "content_rejection",
            Self::Guardrail => "guardrail",
            Self::Shutdown => "shutdown",
            Self::Deadline => "deadline",
        }
    }
}

// Per-attempt failure diagnostics, carried in the in-memory retry trail.

#[derive(Debug, Clone)]
pub(crate) struct RetryFailureRecord {
    pub class: FailureClass,
    pub error_chain: String,
    pub finish_reason: Option<String>,
    pub retry_after_ms: Option<u64>,
}

impl RetryFailureRecord {
    #[must_use]
    pub(crate) fn new_simple(
        class: FailureClass,
        error: &anyhow::Error,
        retry_after_ms: Option<u64>,
    ) -> Self {
        Self {
            class,
            error_chain: format!("{error:#}"),
            finish_reason: None,
            retry_after_ms,
        }
    }

    #[must_use]
    pub(crate) fn with_metadata(
        class: FailureClass,
        error: &anyhow::Error,
        finish_reason: Option<String>,
        retry_after_ms: Option<u64>,
    ) -> Self {
        Self {
            finish_reason,
            ..Self::new_simple(class, error, retry_after_ms)
        }
    }
}

// Terminal failure of an outer retry loop: the trail plus the final classification. `last_raw` is
// `Some` only when the last COMPLETED attempt produced text.
#[derive(Debug, Clone)]
pub(crate) struct RetryExhausted {
    pub failures: Vec<RetryFailureRecord>,
    pub final_class: FailureClass,
    /// Last-attempt raw text.
    pub last_raw: Option<String>,
    pub detail: String,
}

impl RetryExhausted {
    #[must_use]
    fn with_trail(
        failures: Vec<RetryFailureRecord>,
        final_class: FailureClass,
        last_raw: Option<String>,
    ) -> Self {
        let detail = if let Some(last) = failures.last() {
            format!(
                "{} attempt(s) failed (last: {}): {}",
                failures.len(),
                final_class.label(),
                last.error_chain,
            )
        } else {
            format!("operation failed: {}", final_class.label())
        };
        Self {
            failures,
            final_class,
            last_raw,
            detail,
        }
    }

    #[must_use]
    fn new(failures: Vec<RetryFailureRecord>, final_class: FailureClass) -> Self {
        Self::with_trail(failures, final_class, None)
    }

    #[must_use]
    pub(crate) fn with_last_raw(
        failures: Vec<RetryFailureRecord>,
        final_class: FailureClass,
        last_raw: Option<String>,
    ) -> Self {
        Self::with_trail(failures, final_class, last_raw)
    }

    #[must_use]
    fn shutdown(failures: Vec<RetryFailureRecord>) -> Self {
        Self::new(failures, FailureClass::Shutdown)
    }
}

impl fmt::Display for RetryExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.detail)
    }
}

impl std::error::Error for RetryExhausted {}

/// Record the failure telemetry and return the terminal `Err` — the shared hard-fail tail of every
/// loop exit.
pub(crate) fn fail_exhausted<T>(
    request: &ChatRequest,
    operation_started: Instant,
    exhausted: RetryExhausted,
) -> Result<T, RetryExhausted> {
    crate::stats::record_llm_failure(request, operation_started, &exhausted);
    Err(exhausted)
}

// Mutable per-operation state shared by the outer retry loops, so none can drift.
pub(crate) struct RetryLoop {
    policy: RetryPolicy,
    backoffs: Vec<u64>,
    failures: Vec<RetryFailureRecord>,
    last_retry_after: Option<u64>,
    /// 1-based index the NEXT recorded failure gets; trail-only appends do not advance it.
    attempts_failed: u32,
    /// `llm_failures` context — `None` when the request carries no metadata or the loop was built
    /// without one.
    operation: Option<crate::stats::LlmOperationCtx>,
    /// Start of the in-flight attempt — seeds the next failure row's per-attempt duration.
    attempt_started: Option<Instant>,
}

impl RetryLoop {
    /// Start a metadata-less operation (no `llm_failures` rows).
    #[must_use]
    fn new(policy: &RetryPolicy) -> Self {
        Self {
            policy: policy.clone(),
            backoffs: backoff_sequence(policy),
            failures: Vec::new(),
            last_retry_after: None,
            attempts_failed: 0,
            operation: None,
            attempt_started: None,
        }
    }

    /// Start a scoped operation: failures persist to `llm_failures` when the request carries
    /// metadata.
    #[must_use]
    pub(crate) fn new_scoped(policy: &RetryPolicy, request: &ChatRequest) -> Self {
        Self {
            operation: crate::stats::LlmOperationCtx::from_request(request),
            ..Self::new(policy)
        }
    }

    #[must_use]
    pub(crate) fn into_failures(self) -> Vec<RetryFailureRecord> {
        self.failures
    }

    #[must_use]
    pub(crate) fn has_failures(&self) -> bool {
        !self.failures.is_empty()
    }

    /// Mark the start of one attempt, seeding the next failure row's duration.
    pub(crate) fn begin_attempt(&mut self, started: Instant) {
        self.attempt_started = Some(started);
    }

    /// Record a failed attempt: update the sticky Retry-After and persist one `llm_failures` row
    /// (fail-open); no Retry-After clears any stale value.
    pub(crate) fn record(&mut self, rec: RetryFailureRecord) {
        self.last_retry_after = rec.retry_after_ms;
        self.attempts_failed = self.attempts_failed.saturating_add(1);
        let attempt_started = self.attempt_started.take();
        if let Some(operation) = self.operation.as_ref() {
            crate::stats::record_llm_attempt_failure(
                operation,
                self.attempts_failed,
                &rec,
                attempt_started,
            );
        }
        self.failures.push(rec);
    }

    /// Append a trail-only failure record — no `llm_failures` row.
    pub(crate) fn record_trail_only(&mut self, rec: RetryFailureRecord) {
        self.last_retry_after = rec.retry_after_ms;
        self.failures.push(rec);
    }

    /// Move `request` off a provider unavailable for the whole window, for a ladder that owns no
    /// selection.
    pub(crate) fn retarget_after_failure(
        &mut self,
        class: FailureClass,
        request: &mut crate::ChatRequest,
    ) {
        if class.provider_unavailable()
            && crate::providers::selection::retarget(request)
            && let Some(operation) = self.operation.as_mut()
        {
            operation.set_provider(request.provider.clone());
        }
    }

    pub(crate) fn switch_after_failure(
        &mut self,
        class: FailureClass,
        selection: &mut crate::providers::selection::ProviderSelection,
        request: &mut crate::ChatRequest,
    ) {
        switch_provider(class, selection, request, self.operation.as_mut());
    }

    /// Sleep between attempts, honouring the schedule and Retry-After; `Err(Shutdown)` when the
    /// global token fires. `attempt` indexes the schedule and triggers the no-sleep guard.
    pub(crate) async fn sleep_between(&self, attempt: u32) -> Result<(), FailureClass> {
        if attempt >= self.policy.max_attempts {
            return Ok(());
        }
        let schedule_ms = self.backoffs[(attempt - 1) as usize];
        let sleep_ms = compute_sleep_ms(schedule_ms, self.last_retry_after);
        if !crate::shutdown::sleep_or_shutdown(Duration::from_millis(sleep_ms)).await {
            return Err(FailureClass::Shutdown);
        }
        Ok(())
    }

    /// Final classification when attempts are exhausted: the last failure's class, else
    /// [`FailureClass::Transport`].
    #[must_use]
    pub(crate) fn final_class(&self) -> FailureClass {
        self.failures
            .last()
            .map_or(FailureClass::Transport, |r| r.class)
    }
}

/// Move `request` and `selection` off a provider unavailable for the whole window and record the
/// new one.
pub(crate) fn switch_provider(
    class: FailureClass,
    selection: &mut crate::providers::selection::ProviderSelection,
    request: &mut ChatRequest,
    operation: Option<&mut crate::stats::LlmOperationCtx>,
) {
    if !class.provider_unavailable() || !selection.switch_on_failure(request) {
        return;
    }
    if let Some(operation) = operation {
        operation.set_provider(request.provider.clone());
    }
}

// The agent-loop LLM call with the outer retry loop: byte-identical requests, and any `Ok` response
// is accepted — empty text is a valid tool-call turn.
pub(crate) async fn agent_chat(
    mut request: ChatRequest,
    selection: &mut crate::providers::selection::ProviderSelection,
    policy: &RetryPolicy,
) -> Result<ChatResponse, RetryExhausted> {
    let mut loop_state = RetryLoop::new_scoped(policy, &request);
    let operation_started = Instant::now();

    for attempt in 1..=policy.max_attempts {
        loop_state.begin_attempt(Instant::now());
        match crate::providers::chat_scoped(request.clone()).await {
            Ok(resp) => {
                crate::stats::record_llm_success(&request, operation_started, attempt, &resp);
                return Ok(resp);
            }
            Err(err) => {
                let non_retryable = !err.class.is_retryable();
                loop_state.record(err.record);
                if non_retryable {
                    let exhausted = RetryExhausted::new(loop_state.into_failures(), err.class);
                    return fail_exhausted(&request, operation_started, exhausted);
                }
                // The outage clock is already running: retries stay on the pinned provider until
                // its outage has lasted MOVE_AFTER.
                loop_state.switch_after_failure(err.class, selection, &mut request);
            }
        }

        if let Err(FailureClass::Shutdown) = loop_state.sleep_between(attempt).await {
            let exhausted = RetryExhausted::shutdown(loop_state.into_failures());
            return fail_exhausted(&request, operation_started, exhausted);
        }
    }

    let final_class = loop_state.final_class();
    let exhausted = RetryExhausted::new(loop_state.into_failures(), final_class);
    fail_exhausted(&request, operation_started, exhausted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn stale_retry_after_does_not_stick_across_failures() {
        // A 429's Retry-After applies only to the sleep following it; a later failure without one
        // must clear it.
        let policy = tiny_test_policy();
        let mut loop_state = RetryLoop::new(&policy);

        let rec = RetryFailureRecord::new_simple(
            FailureClass::Transport,
            &anyhow::anyhow!("429 rate limited"),
            Some(60_000),
        );
        loop_state.record(rec);
        assert_eq!(loop_state.last_retry_after, Some(60_000));

        let rec = RetryFailureRecord::new_simple(
            FailureClass::NoResponse,
            &anyhow::anyhow!("empty response"),
            None,
        );
        loop_state.record(rec);
        assert_eq!(
            loop_state.last_retry_after, None,
            "stale Retry-After must not stick to later sleeps"
        );
    }

    /// A terminal class stops the loop after ONE attempt: the provider would refuse the same bytes
    /// again.
    #[tokio::test]
    #[serial_test::serial(provider)] // serializes the process-global fake provider (providers::PROVIDER)
    async fn a_terminal_class_stops_after_one_attempt() {
        for class in [
            FailureClass::InvalidRequest,
            FailureClass::ContentRejection,
            FailureClass::Guardrail,
        ] {
            let mut fake = crate::util::test::FakeProvider::new();
            for _ in 0..crate::retry::DEFAULT_RETRY_MAX_ATTEMPTS {
                fake = fake.err(class, "the provider refused this request");
            }
            let fake = std::sync::Arc::new(fake.ok("must never be reached"));
            let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
            let request =
                crate::providers::test_request(vec![crate::ChatMessage::user("hi")], None);
            let err = agent_chat(
                request,
                &mut crate::providers::selection::ProviderSelection::default(),
                &RetryPolicy::current(),
            )
            .await
            .expect_err("a terminal class must fail the operation");
            assert_eq!(err.final_class, class);
            assert_eq!(
                fake.request_fingerprints.lock().unwrap().len(),
                1,
                "{class:?} must not be retried"
            );
        }
    }

    /// The one permitted change between attempts: the pinned provider moves once its outage has
    /// outlasted [`crate::providers::selection::MOVE_AFTER`]. A provider-side failure
    /// (`Unavailable`, what an upstream 403 classifies as) switches exactly like a transport one.
    #[tokio::test]
    #[serial_test::serial(provider)] // serializes the process-global fake provider (providers::PROVIDER)
    async fn a_run_leaves_a_dead_provider_only_after_move_after() {
        use crate::providers::selection::{self, ProviderSelection};

        for (class, class_label) in [
            (FailureClass::Transport, "transport"),
            (FailureClass::Unavailable, "provider_unavailable"),
        ] {
            for (label, outage_age, expected) in [
                (
                    "younger than the window",
                    std::time::Duration::from_secs(60),
                    "first",
                ),
                (
                    "past the window",
                    selection::MOVE_AFTER + std::time::Duration::from_secs(1),
                    "second",
                ),
            ] {
                let label = format!("{class_label}: {label}");
                let model = format!("retry/switch-{class_label}-{}", outage_age.as_secs());
                let fake = std::sync::Arc::new(
                    crate::util::test::FakeProvider::new()
                        .err(class, "the provider is down")
                        .ok("served"),
                );
                let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
                selection::force_outage(
                    &model,
                    "first",
                    std::time::Instant::now()
                        .checked_sub(outage_age)
                        .expect("an outage age is representable"),
                );
                let mut selection =
                    ProviderSelection::for_test(&model, &["first", "second"], "first");
                let request = crate::ChatRequest {
                    model: model.clone(),
                    provider: Some("first".to_string()),
                    ..crate::providers::test_request(vec![crate::ChatMessage::user("hi")], None)
                };
                let policy = RetryPolicy {
                    max_attempts: 2,
                    base_backoff_ms: 1,
                    max_backoff_ms: 1,
                };

                let resp = agent_chat(request, &mut selection, &policy)
                    .await
                    .expect("the second attempt is served");
                assert_eq!(resp.text_or_empty(), "served", "{label}");
                assert_eq!(selection.slug(), Some(expected), "{label}");
                let fingerprints = fake.request_fingerprints.lock().unwrap().clone();
                assert_eq!(fingerprints.len(), 2, "{label}");
                assert!(
                    fingerprints[1].contains(&format!("provider: Some(\"{expected}\")")),
                    "{label}: the attempt after the move must carry the new provider: {}",
                    fingerprints[1]
                );
            }
        }
    }

    /// The incident path end to end through the HTTP client: an OpenRouter 403 naming the upstream
    /// provider is classified provider-side, so the ladder retries and — once the outage has
    /// outlasted [`crate::providers::selection::MOVE_AFTER`] — moves to the next provider.
    #[tokio::test]
    #[serial_test::serial(provider)] // serializes the process-global provider and outage clock
    async fn an_upstream_provider_403_fails_over_through_the_http_client() {
        use crate::providers::selection::{self, ProviderSelection};
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        /// A real [`crate::providers::compatible::OpenAiCompatibleProvider`] that records each
        /// request's provider pin.
        struct RecordingProvider {
            inner: crate::providers::compatible::OpenAiCompatibleProvider,
            pins: std::sync::Arc<std::sync::Mutex<Vec<Option<String>>>>,
        }

        #[async_trait::async_trait]
        impl crate::Provider for RecordingProvider {
            async fn chat_scoped(
                &self,
                request: crate::ChatRequest,
            ) -> Result<crate::ChatResponse, crate::providers::ScopedCallError> {
                self.pins.lock().unwrap().push(request.provider.clone());
                self.inner.chat_scoped(request).await
            }
        }

        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("a loopback listener");
        let base = format!(
            "http://{}/v1",
            listener.local_addr().expect("the bound address")
        );
        let stub = tokio::spawn(async move {
            let answers = [
                (
                    "403 Forbidden",
                    r#"{"error":{"message":"Provider returned error","code":403,"metadata":{"raw":"<!doctype html><title>403</title>403 Forbidden","provider_name":"Fireworks","is_byok":false}}}"#,
                ),
                (
                    "200 OK",
                    r#"{"choices":[{"message":{"role":"assistant","content":"served"},"finish_reason":"stop"}]}"#,
                ),
            ];
            let mut served = 0usize;
            for (status, body) in answers {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                // The whole request, headers and declared body, before the answer: a reply that
                // overtakes the client's write fails the call as a broken pipe.
                let mut request = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut complete_at = usize::MAX;
                while let Ok(read) = stream.read(&mut chunk).await {
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&chunk[..read]);
                    if complete_at == usize::MAX
                        && let Some(head) =
                            request.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        let headers =
                            String::from_utf8_lossy(&request[..head]).to_ascii_lowercase();
                        let length = headers
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        complete_at = head + 4 + length;
                    }
                    if request.len() >= complete_at {
                        break;
                    }
                }
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.shutdown().await;
                served += 1;
            }
            served
        });

        let pins = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let provider = std::sync::Arc::new(RecordingProvider {
            inner: crate::providers::compatible::OpenAiCompatibleProvider::new(
                "Stub",
                &base,
                Some("sk-test"),
            ),
            pins: pins.clone(),
        });
        let _provider_guard = crate::util::test::install_fake_provider(provider);

        let model = "retry/e2e-provider-403";
        selection::force_outage(
            model,
            "first",
            std::time::Instant::now()
                .checked_sub(selection::MOVE_AFTER + std::time::Duration::from_secs(1))
                .expect("an outage age is representable"),
        );
        let mut selection = ProviderSelection::for_test(model, &["first", "second"], "first");
        let request = crate::ChatRequest {
            model: model.to_string(),
            provider: Some("first".to_string()),
            ..crate::providers::test_request(vec![crate::ChatMessage::user("hi")], None)
        };
        let policy = RetryPolicy {
            max_attempts: 2,
            base_backoff_ms: 1,
            max_backoff_ms: 1,
        };

        let resp = agent_chat(request, &mut selection, &policy)
            .await
            .expect("the next provider serves the call");
        assert_eq!(resp.text_or_empty(), "served");
        assert_eq!(selection.slug(), Some("second"));
        assert_eq!(
            pins.lock().unwrap().as_slice(),
            [Some("first".to_string()), Some("second".to_string())]
        );
        assert!(selection::is_failing(model, "first"));
        assert!(!selection::is_failing(model, "second"));
        assert_eq!(stub.await.expect("the stub task"), 2);
    }
}
