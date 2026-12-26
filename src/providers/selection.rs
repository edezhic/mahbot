//! Which provider serves a model, and when a conversation may leave it.
//!
//! A conversation holds exactly ONE entry of the model's priority list: **choosing** takes the
//! first candidate with no outage on record, **leaving** it needs an outage that has outlasted
//! [`MOVE_AFTER`] — a blip is waited out, because the prompt cache lives at the provider that wrote
//! it. The held entry is kept without re-evaluation against the top while it serves, until the
//! session has been idle for [`PIN_IDLE_RESET_HOURS`] hours: the caller drops the pin and the
//! model's outage marks then, so the next call selects from the top again. An exhausted list falls
//! back to the top entry. Only a listed provider can be held, so an edit that leaves it listed
//! changes nothing, while deleting it from the list re-selects on the next call.
//!
//! Availability is learned from our own calls and lives in memory only, so a restart gives every
//! provider a fresh chance. Every retry ladder applies the same switching rule — this module owns
//! the list, the clock and those decisions, but does not call, retry or store anything.

use std::collections::HashMap;
use std::sync::RwLock;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};

use crate::config::{CONFIG, ModelSlot, is_default_endpoint, parse_provider_order};
use crate::util::UnwrapPoison;

/// How long a provider must keep failing before a conversation may leave it.
pub(crate) const MOVE_AFTER: Duration = Duration::from_secs(300);

/// Hours of session inactivity after which a conversation drops its pinned provider.
pub(crate) const PIN_IDLE_RESET_HOURS: i64 = 4;

/// The durable pair: the provider held and the model it was chosen for.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct StoredProvider {
    pub model: String,
    pub provider: String,
}

/// A run's provider state: the model's priority list and the entry in use.
#[derive(Debug, Default)]
pub(crate) struct ProviderSelection {
    model: String,
    candidates: Vec<String>,
    provider: Option<String>,
}

impl ProviderSelection {
    /// Resolve for `model` in `slot`, keeping `current` while it serves and its outage is young.
    #[must_use]
    pub(crate) fn resolve(slot: ModelSlot, model: &str, current: Option<&StoredProvider>) -> Self {
        Self::resolve_with(model, candidates(slot, model), current)
    }

    /// Re-resolve for `model` in `slot`; a model change re-selects.
    pub(crate) fn refresh(&mut self, slot: ModelSlot, model: &str) {
        *self = Self::resolve(slot, model, self.stored().as_ref());
    }

    /// [`Self::resolve`] with the list supplied, for isolated tests.
    fn resolve_with(
        model: &str,
        candidates: Vec<String>,
        current: Option<&StoredProvider>,
    ) -> Self {
        let provider = if candidates.is_empty() {
            // No list → the product does not pin; the router decides.
            None
        } else {
            current
                .filter(|stored| {
                    stored.model == model
                        && candidates.iter().any(|c| c == &stored.provider)
                        && !outage_outlasted(model, &stored.provider)
                })
                .map(|stored| stored.provider.clone())
                .or_else(|| preferred(model, &candidates))
        };
        Self {
            model: model.to_string(),
            candidates,
            provider,
        }
    }

    /// The pinned provider; `None` when the product does not pin.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn slug(&self) -> Option<&str> {
        self.provider.as_deref()
    }

    /// Re-resolve for the request's slot and model and pin the request there.
    pub(crate) fn apply(&mut self, request: &mut crate::ChatRequest) {
        self.refresh(request.slot, &request.model);
        self.pin(request);
    }

    /// The durable form, for the caller that stores it.
    #[must_use]
    pub(crate) fn stored(&self) -> Option<StoredProvider> {
        let provider = self.provider.clone()?;
        Some(StoredProvider {
            model: self.model.clone(),
            provider,
        })
    }

    /// Pin `request` to this selection's provider, the unpinned case included.
    pub(crate) fn pin(&self, request: &mut crate::ChatRequest) {
        request.provider.clone_from(&self.provider);
    }

    /// Move to the first available entry once the outage has outlasted [`MOVE_AFTER`]; `true` when
    /// it moved.
    pub(crate) fn switch_on_failure(&mut self, request: &mut crate::ChatRequest) -> bool {
        self.pin(request);
        if !retarget_with(request, &self.candidates) {
            return false;
        }
        self.provider.clone_from(&request.provider);
        true
    }

    /// A selection over an explicit list, for tests.
    #[cfg(test)]
    pub(crate) fn for_test(model: &str, candidates: &[&str], provider: &str) -> Self {
        Self {
            model: model.to_string(),
            candidates: candidates.iter().map(|slug| (*slug).to_string()).collect(),
            provider: Some(provider.to_string()),
        }
    }
}

/// For a one-off call with no conversation: the first available from the top of the slot's list.
#[must_use]
pub(crate) fn pick(slot: ModelSlot, model: &str) -> Option<String> {
    preferred(model, &candidates(slot, model))
}

/// The same rule for a ladder that owns no selection (extraction, grouping): moves `request` off
/// its provider once that provider's outage has outlasted [`MOVE_AFTER`], `true` when it now
/// carries another.
pub(crate) fn retarget(request: &mut crate::ChatRequest) -> bool {
    let candidates = candidates(request.slot, &request.model);
    retarget_with(request, &candidates)
}

/// [`retarget`] with the list supplied, for isolated tests.
fn retarget_with(request: &mut crate::ChatRequest, candidates: &[String]) -> bool {
    let Some(failed) = request.provider.clone() else {
        return false;
    };
    let Some(next) = next_from(&request.model, candidates, &failed) else {
        return false;
    };
    request.provider = Some(next);
    true
}

/// The priority list for `model` in `slot`, highest first; empty when the product does not pin.
#[must_use]
fn candidates(slot: ModelSlot, model: &str) -> Vec<String> {
    // An OpenRouter concept: a custom endpoint serves whatever its operator configured.
    if !is_default_endpoint(&CONFIG.provider_endpoint()) {
        return Vec::new();
    }
    slot_priority_list(slot, model)
}

/// The first entry of the model's list — a stored override first, else the model's built-in pin. A
/// media call has no ladder to re-route on, so a refusal is reported; media always targets
/// OpenRouter, so the chat endpoint is ignored. Media pins stay model-keyed, never per slot.
#[must_use]
pub(crate) fn media_pin(model: &str) -> Option<String> {
    CONFIG
        .model_routing(model)
        .provider_order
        .map_or_else(Vec::new, |order| parse_provider_order(&order))
        .into_iter()
        .next()
}

/// A slot's effective priority list, without the chat endpoint's guard.
fn slot_priority_list(slot: ModelSlot, model: &str) -> Vec<String> {
    CONFIG
        .provider_order_for(slot, model)
        .map_or_else(Vec::new, |order| parse_provider_order(&order))
}

/// The first candidate with no outage on record, else the top entry.
fn preferred(model: &str, candidates: &[String]) -> Option<String> {
    candidates
        .iter()
        .find(|provider| failing_since(model, provider).is_none())
        .or_else(|| candidates.first())
        .cloned()
}

/// Whether the outage has lasted long enough to justify leaving.
fn outage_outlasted(model: &str, provider: &str) -> bool {
    failing_since(model, provider).is_some_and(|since| since.elapsed() >= MOVE_AFTER)
}

/// `None` while the outage is young, and when [`preferred`] hands back `current`.
fn next_from(model: &str, candidates: &[String], current: &str) -> Option<String> {
    if !outage_outlasted(model, current) {
        return None;
    }
    preferred(model, candidates).filter(|next| next.as_str() != current)
}

/// When the current outage started, or `None` while it serves.
fn failing_since(model: &str, provider: &str) -> Option<Instant> {
    let guard = OUTAGES.read().unwrap_poison();
    guard.get(model)?.get(provider).copied()
}

/// The clock readout, for tests asserting what `chat_scoped` learned.
#[cfg(test)]
pub(crate) fn is_failing(model: &str, provider: &str) -> bool {
    failing_since(model, provider).is_some()
}

/// A provider-side failure starts the clock; the first instant stands.
pub(crate) fn note_failure(model: &str, provider: &str) {
    OUTAGES
        .write()
        .unwrap_poison()
        .entry(model.to_string())
        .or_default()
        .entry(provider.to_string())
        .or_insert_with(Instant::now);
}

/// A successful call clears it.
pub(crate) fn note_success(model: &str, provider: &str) {
    let mut guard = OUTAGES.write().unwrap_poison();
    if let Some(providers) = guard.get_mut(model) {
        providers.remove(provider);
    }
}

/// Drop the outage record for `model` — a reset conversation retries from the top of the list.
pub(crate) fn forget_outages(model: &str) {
    OUTAGES.write().unwrap_poison().remove(model);
}

/// Whether a session idle since `last_activity` drops its pinned provider: at least
/// [`PIN_IDLE_RESET_HOURS`] hours, or a missing or unreadable activity time.
#[must_use]
pub(crate) fn pin_expired(last_activity: Option<DateTime<Utc>>, now: DateTime<Utc>) -> bool {
    last_activity.is_none_or(|at| {
        now.signed_duration_since(at) >= chrono::Duration::hours(PIN_IDLE_RESET_HOURS)
    })
}

/// In-memory outage clock, model then provider; unpersisted, so a restart forgives.
static OUTAGES: std::sync::LazyLock<RwLock<HashMap<String, HashMap<String, Instant>>>> =
    std::sync::LazyLock::new(|| RwLock::new(HashMap::new()));

/// Start the clock at `since`, so a test need not wait out [`MOVE_AFTER`].
#[cfg(test)]
pub(crate) fn force_outage(model: &str, provider: &str, since: Instant) {
    OUTAGES
        .write()
        .unwrap_poison()
        .entry(model.to_string())
        .or_default()
        .insert(provider.to_string(), since);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each test names its own model: the map is global and tests run in parallel.
    fn candidates_of(slugs: &[&str]) -> Vec<String> {
        slugs.iter().map(|s| (*s).to_string()).collect()
    }

    /// Far enough in the past to have outlived [`MOVE_AFTER`].
    fn long_ago() -> Instant {
        Instant::now()
            .checked_sub(MOVE_AFTER + Duration::from_secs(1))
            .expect("a five-minute subtraction stays representable")
    }

    fn stored(model: &str, provider: &str) -> StoredProvider {
        StoredProvider {
            model: model.to_string(),
            provider: provider.to_string(),
        }
    }

    #[test]
    fn a_request_moves_off_a_dead_provider_only_after_the_window() {
        let model = "selection/retarget";
        let mut request = crate::providers::test_request(vec![], None);
        request.model = model.to_string();
        request.provider = Some("first".into());

        force_outage(model, "first", Instant::now());
        assert!(
            !retarget_with(&mut request, &candidates_of(&["first", "second"])),
            "a young outage keeps the retries where the prompt cache is"
        );
        assert_eq!(request.provider.as_deref(), Some("first"));

        force_outage(model, "first", long_ago());
        assert!(retarget_with(
            &mut request,
            &candidates_of(&["first", "second"])
        ));
        assert_eq!(request.provider.as_deref(), Some("second"));

        let mut unpinned = crate::providers::test_request(vec![], None);
        assert!(
            !retarget_with(&mut unpinned, &candidates_of(&["first"])),
            "an unpinned request has nothing to move"
        );
    }

    #[test]
    fn a_provider_is_reselected_once_its_outage_outlasts_move_after() {
        let model = "selection/long-outage";
        force_outage(model, "second", long_ago());
        let current = stored(model, "second");
        let resolved = ProviderSelection::resolve_with(
            model,
            candidates_of(&["first", "second"]),
            Some(&current),
        );
        assert_eq!(resolved.slug(), Some("first"));
    }

    #[test]
    fn a_pin_expires_at_four_hours_of_inactivity() {
        let now = Utc::now();
        let window = chrono::Duration::hours(PIN_IDLE_RESET_HOURS);
        assert!(pin_expired(None, now), "no activity time counts as idle");
        assert!(
            pin_expired(Some(now - window), now),
            "exactly four hours is idle"
        );
        assert!(
            !pin_expired(Some(now - window + chrono::Duration::seconds(1)), now),
            "under four hours keeps the pin"
        );
    }

    #[test]
    fn forgetting_outages_lets_a_fresh_selection_take_the_top() {
        let model = "selection/forget-outages";
        force_outage(model, "first", long_ago());
        assert!(is_failing(model, "first"));
        forget_outages(model);
        assert!(!is_failing(model, "first"));
        let resolved =
            ProviderSelection::resolve_with(model, candidates_of(&["first", "second"]), None);
        assert_eq!(resolved.slug(), Some("first"));
    }

    /// A request carrying `provider` — the shape a ladder holds when it reports a failure.
    fn pinned_request(model: &str, provider: &str) -> crate::ChatRequest {
        let mut request = crate::providers::test_request(vec![], None);
        request.model = model.to_string();
        request.provider = Some(provider.to_string());
        request
    }

    #[test]
    fn a_failure_moves_the_run_and_its_request_only_after_move_after() {
        let model = "selection/outage-clock";
        let mut resolved = ProviderSelection::resolve_with(
            model,
            candidates_of(&["first", "second"]),
            Some(&stored(model, "second")),
        );
        let mut request = pinned_request(model, "second");
        assert_eq!(resolved.slug(), Some("second"));
        force_outage(model, "second", Instant::now());
        assert!(
            !resolved.switch_on_failure(&mut request),
            "an outage younger than MOVE_AFTER must not move a run off the provider"
        );
        assert_eq!(resolved.slug(), Some("second"));
        assert_eq!(request.provider.as_deref(), Some("second"));

        force_outage(model, "second", long_ago());
        assert!(
            resolved.switch_on_failure(&mut request),
            "an outage lasting MOVE_AFTER moves the run to the first available candidate"
        );
        assert_eq!(resolved.slug(), Some("first"));
        assert_eq!(
            request.provider.as_deref(),
            Some("first"),
            "the request the ladder retries follows the run"
        );
    }

    #[test]
    fn a_recovered_provider_is_not_skipped_over() {
        let model = "selection/recovered";
        force_outage(model, "first", Instant::now());
        let resolved =
            ProviderSelection::resolve_with(model, candidates_of(&["first", "second"]), None);
        assert_eq!(resolved.slug(), Some("second"));

        note_success(model, "first");
        assert!(!is_failing(model, "first"));
        let reselected =
            ProviderSelection::resolve_with(model, candidates_of(&["first", "second"]), None);
        assert_eq!(
            reselected.slug(),
            Some("first"),
            "a recovered provider is available again, so a fresh selection takes it from the top"
        );
    }

    #[test]
    fn a_switch_to_a_lower_priority_provider_is_not_undone_while_it_works() {
        let model = "selection/sticky-lower";
        force_outage(model, "first", Instant::now());
        let resolved =
            ProviderSelection::resolve_with(model, candidates_of(&["first", "second"]), None);
        assert_eq!(resolved.slug(), Some("second"));

        // The top provider recovers, but the conversation is already warm on the second one.
        note_success(model, "first");
        let kept = ProviderSelection::resolve_with(
            model,
            candidates_of(&["first", "second"]),
            resolved.stored().as_ref(),
        );
        assert_eq!(
            kept.slug(),
            Some("second"),
            "the provider is kept with no re-evaluation against the top while it serves"
        );
    }

    #[test]
    fn reselection_after_a_loss_starts_at_the_top_again() {
        let model = "selection/back-to-top";
        force_outage(model, "first", Instant::now());
        let mut resolved =
            ProviderSelection::resolve_with(model, candidates_of(&["first", "second"]), None);
        assert_eq!(resolved.slug(), Some("second"));

        // The second provider is now the one lost, and the first has recovered.
        note_success(model, "first");
        force_outage(model, "second", long_ago());
        let mut request = pinned_request(model, "second");
        assert!(resolved.switch_on_failure(&mut request));
        assert_eq!(request.provider.as_deref(), Some("first"));
        assert_eq!(
            resolved.slug(),
            Some("first"),
            "re-selection walks the list from the top, not from the entry after the lost one"
        );
    }

    /// The manager and worker slots resolve their own lists for the same model, and clearing a
    /// slot's list falls back to the built-in default.
    #[test]
    #[serial_test::serial(config_persist)]
    fn slots_resolve_their_own_lists_for_the_same_model() {
        let model = "selection/slot-split";
        {
            let _manager = crate::config::test_slot_routing_order(
                ModelSlot::Manager,
                model,
                "manager-a, manager-b",
            );
            let _worker =
                crate::config::test_slot_routing_order(ModelSlot::Worker, model, "worker-a");

            assert_eq!(
                pick(ModelSlot::Manager, model).as_deref(),
                Some("manager-a")
            );
            assert_eq!(pick(ModelSlot::Worker, model).as_deref(), Some("worker-a"));

            let mut manager_request = crate::providers::test_request(vec![], None);
            manager_request.model = model.to_string();
            manager_request.slot = ModelSlot::Manager;
            ProviderSelection::resolve(ModelSlot::Manager, model, None).apply(&mut manager_request);
            assert_eq!(manager_request.provider.as_deref(), Some("manager-a"));

            let mut worker_request = crate::providers::test_request(vec![], None);
            worker_request.model = model.to_string();
            worker_request.slot = ModelSlot::Worker;
            ProviderSelection::resolve(ModelSlot::Worker, model, None).apply(&mut worker_request);
            assert_eq!(worker_request.provider.as_deref(), Some("worker-a"));
        }
        assert_eq!(
            pick(ModelSlot::Manager, model),
            None,
            "no slot list and no built-in default leaves the request unpinned"
        );
        assert_eq!(pick(ModelSlot::Worker, model), None);
        assert_eq!(
            candidates(ModelSlot::Manager, crate::config::DEFAULT_CHAT_MODEL)
                .first()
                .map(String::as_str),
            Some("cloudflare"),
            "the built-in default answers once the slot list is gone"
        );
    }

    /// A slot list stored for one model is not applied to another; switching back restores it. A
    /// slot value that parses to zero slugs falls back to the built-in default.
    #[test]
    #[serial_test::serial(config_persist)]
    fn a_slot_list_applies_only_to_its_own_model() {
        let old = "selection/slot-old";
        let new = "selection/slot-new";
        let _manager = crate::config::test_slot_routing_order(ModelSlot::Manager, old, "old-first");
        let _new = crate::config::test_slot_routing_order(ModelSlot::Manager, new, "new-first");
        assert_eq!(pick(ModelSlot::Manager, old).as_deref(), Some("old-first"));
        assert_eq!(pick(ModelSlot::Manager, new).as_deref(), Some("new-first"));
        assert_eq!(pick(ModelSlot::Manager, old).as_deref(), Some("old-first"));

        let blank = "selection/slot-blank";
        let _blank = crate::config::test_slot_routing_order(ModelSlot::Manager, blank, " , ");
        assert_eq!(pick(ModelSlot::Manager, blank), None);
    }
}
