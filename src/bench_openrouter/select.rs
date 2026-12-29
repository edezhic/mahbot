//! Provider selection for the OpenRouter benchmark: cost estimation and the selection rules.
//!
//! Healthy = status `"0"`, `context_length >= min_context` (`None` is unknown, excluded), not
//! `:free`, and allowlisted when an allowlist is given; the FIRST applicable exclusion reason is
//! recorded (`NotInAllowlist` > `FreeVariant` > `ContextTooSmall`/`ContextUnknown` > `Status` >
//! `ImageUnsupported`). An allowlist narrows the pool to its tags, and its unhealthy endpoints pad
//! only when fewer than 3 of its endpoints are healthy. Est > 3×median is an `Outlier` unless that
//! leaves fewer than 3, then the cheapest outliers are re-admitted. The target is `n = min(20,
//! max(3, ceil(0.8 × H.len())))`, the ceiling exempting an explicit allowlist; the cheapest n are
//! selected, `H.len() < 3` selects all of H padded to 3 (`Padding`), and a 1–2 endpoint allowlist
//! is benchmarked as-is. Image-unsupported endpoints are excluded on every path — including the
//! 1–2 allowlist and padding paths. Guard: `cap × 2 / max(1, selected)`. The plan builder orders
//! selected providers by est cost ascending.

use std::fmt;

use super::discovery::{EndpointInfo, Pricing, parse_price};
use super::image_probe::ImageSupport;

/// OpenRouter's measured usage mix over the last month (Activity tab): 98.19% cached / 1.34%
/// input / 0.47% output.
pub(crate) const DEFAULT_USAGE_MIX: UsageMix = UsageMix {
    cached: 0.9819,
    input: 0.0134,
    output: 0.0047,
};

/// The cached / input / output token proportion blended into the prices and reported as
/// `usage_mix`. Weights are fractions summing to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct UsageMix {
    pub cached: f64,
    pub input: f64,
    pub output: f64,
}

impl Default for UsageMix {
    fn default() -> Self {
        DEFAULT_USAGE_MIX
    }
}

impl UsageMix {
    /// Parse `cached,input,output` percentages summing to 100 into fractions.
    ///
    /// # Errors
    ///
    /// Any wrong count, unparseable, non-finite, negative or non-100% sum value.
    pub(crate) fn parse(s: &str) -> Result<Self, String> {
        let parts: Vec<&str> = s.split(',').map(str::trim).collect();
        if parts.len() != 3 {
            return Err(format!(
                "usage mix must be three comma-separated percentages cached,input,output (got '{s}')"
            ));
        }
        let mut pct = [0.0f64; 3];
        for (slot, part) in pct.iter_mut().zip(&parts) {
            *slot = part
                .parse::<f64>()
                .map_err(|_| format!("invalid usage mix value '{part}' (expected a number)"))?;
            if !slot.is_finite() || *slot < 0.0 {
                return Err(format!(
                    "usage mix values must be non-negative finite numbers (got '{s}')"
                ));
            }
        }
        let sum = pct[0] + pct[1] + pct[2];
        if (sum - 100.0).abs() > 1e-6 {
            return Err(format!(
                "usage mix must add up to 100% (cached {}% + input {}% + output {}% = {sum}%)",
                pct[0], pct[1], pct[2]
            ));
        }
        // Round to picofractions: dividing a decimal percentage can leave binary noise.
        let [cached, input, output] = pct.map(|p| (p / 100.0 * 1e9).round() / 1e9);
        Ok(Self {
            cached,
            input,
            output,
        })
    }

    /// Blended per-token price: the ONE place the blend is computed, and [`Self::to_json`]
    /// publishes the same mix so the artifact cannot disagree with the math.
    #[must_use]
    pub(crate) fn blended_price_per_token(
        &self,
        cache_read: f64,
        prompt: f64,
        completion: f64,
    ) -> f64 {
        self.cached * cache_read + self.input * prompt + self.output * completion
    }

    /// The usage mix as report JSON.
    #[must_use]
    pub(crate) fn to_json(self) -> serde_json::Value {
        serde_json::json!({
            "cached": self.cached,
            "input": self.input,
            "output": self.output,
        })
    }
}

/// Hard ceiling on the endpoints one run benchmarks; the report's per-row `selected` flag
/// disambiguates "never selected" from "selected but failed". An explicit allowlist is exempt.
pub(crate) const MAX_SELECTED_ENDPOINTS: usize = 20;

/// The price a cached prompt token is billed at, or the full prompt price where none is advertised,
/// and whether that fallback stood in.
#[must_use]
pub(crate) fn cache_read_price(pricing: &Pricing, prompt: f64) -> (f64, bool) {
    match pricing.input_cache_read.as_deref().and_then(parse_price) {
        Some(cache_read) => (cache_read, false),
        None => (prompt, true),
    }
}

/// Blended cost for a whole run: [`UsageMix::blended_price_per_token`] over the token volume plus
/// per-request fees. A provider with no `input_cache_read` price is billed at the prompt price and
/// says so in `flags`. No discount factor — listed prices are already net.
#[must_use]
// usize→f64 is exact for request counts far below 2^53; cost math needs floats.
#[expect(clippy::cast_precision_loss)]
pub(crate) fn estimate_cost(
    price: &Pricing,
    total_tokens: f64,
    requests: usize,
    mix: UsageMix,
    flags: &mut Vec<String>,
) -> f64 {
    let prompt = price.prompt.as_deref().and_then(parse_price).unwrap_or(0.0);
    let (cache_read, fallback) = cache_read_price(price, prompt);
    if fallback {
        flags
            .push("no cache-read price advertised; estimate assumes full prompt price".to_string());
    }
    let completion = price
        .completion
        .as_deref()
        .and_then(parse_price)
        .unwrap_or(0.0);
    let request = price
        .request
        .as_deref()
        .and_then(parse_price)
        .unwrap_or(0.0);

    let blended = mix.blended_price_per_token(cache_read, prompt, completion);
    blended * total_tokens + request * requests as f64
}

/// One candidate endpoint with its estimated run cost and observed image-input support.
pub(crate) struct SelectionInput {
    pub endpoint: EndpointInfo,
    pub est_cost: f64,
    pub image_support: ImageSupport,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ExclusionReason {
    Status(String),
    FreeVariant,
    ContextTooSmall(i64),
    ContextUnknown,
    NotInAllowlist,
    Outlier(f64),
    NotSelected(f64),
    /// Unhealthy but padded in to reach the count (expected to fail).
    Padding,
    /// The image-support probe observed the endpoint refusing image input.
    ImageUnsupported,
}

impl fmt::Display for ExclusionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Status(s) => write!(f, "status {s}"),
            Self::FreeVariant => write!(f, "free variant (:free tag)"),
            Self::ContextTooSmall(cl) => write!(f, "context too small ({cl} tokens)"),
            Self::ContextUnknown => write!(f, "context unknown"),
            Self::NotInAllowlist => write!(f, "not in provider allowlist"),
            Self::Outlier(est) => write!(f, "cost outlier (est ${est:.4} > 3×median)"),
            Self::NotSelected(est) => write!(f, "not selected (est ${est:.4})"),
            Self::Padding => write!(f, "padding (expected to fail)"),
            Self::ImageUnsupported => write!(f, "lacks image support"),
        }
    }
}

/// Selection outcome for one candidate (parallel to the input slice).
pub(crate) struct SelectionDecision {
    pub selected: bool,
    pub reason: Option<ExclusionReason>,
}

impl SelectionDecision {
    /// The exclusion reason, else `selected`/`not selected`.
    #[must_use]
    pub(crate) fn reason_text(&self) -> String {
        match (&self.reason, self.selected) {
            (Some(r), _) => r.to_string(),
            (None, true) => "selected".to_string(),
            (None, false) => "not selected".to_string(),
        }
    }

    /// True iff the endpoint passed the static health gate, ignoring the cost rules and image
    /// support.
    #[must_use]
    pub(crate) fn is_healthy(&self) -> bool {
        matches!(
            self.reason,
            None | Some(
                ExclusionReason::NotSelected(_)
                    | ExclusionReason::Outlier(_)
                    | ExclusionReason::ImageUnsupported
            )
        )
    }
}

/// True iff the raw status is the healthy `"0"`; every refined band (`-1` unknown, `-2`
/// verify-live, `-3` fallback-only, `-5`/`-10` exclude) is unhealthy.
#[must_use]
pub(crate) fn is_healthy_status(s: Option<&str>) -> bool {
    s == Some("0")
}

#[must_use]
fn is_free_variant(tag: &str) -> bool {
    tag.ends_with(":free")
}

/// Classify one endpoint, recording the FIRST applicable exclusion reason.
#[must_use]
fn classify_endpoint(
    input: &SelectionInput,
    min_context: i64,
    allowlist: Option<&[String]>,
) -> Option<ExclusionReason> {
    let endpoint = &input.endpoint;
    let in_allowlist = allowlist.is_none_or(|wl| wl.iter().any(|t| t == &endpoint.tag));
    if !in_allowlist {
        Some(ExclusionReason::NotInAllowlist)
    } else if is_free_variant(&endpoint.tag) {
        Some(ExclusionReason::FreeVariant)
    } else {
        match endpoint.context_length {
            None => Some(ExclusionReason::ContextUnknown),
            Some(cl) if cl < min_context => Some(ExclusionReason::ContextTooSmall(cl)),
            Some(_) if !is_healthy_status(endpoint.status.as_deref()) => Some(
                ExclusionReason::Status(endpoint.status.clone().unwrap_or_default()),
            ),
            Some(_) if input.image_support.is_unsupported() => {
                Some(ExclusionReason::ImageUnsupported)
            }
            Some(_) => None,
        }
    }
}

/// One [`SelectionDecision`] per input, in parallel. An empty `--providers` arrives as `None`
/// ([`BenchOptions::parse`]), so it cannot switch the ceiling off.
#[must_use]
pub(crate) fn select_providers(
    input: &[SelectionInput],
    min_context: i64,
    allowlist: Option<&[String]>,
) -> Vec<SelectionDecision> {
    let candidates = candidate_indices(input, allowlist);

    // 1–2 allowlisted endpoints: benchmark exactly those, except endpoints that reject images.
    if allowlist.is_some() && !candidates.is_empty() && candidates.len() <= 2 {
        let mut decisions = base_decisions(input, min_context, allowlist);
        for &idx in &candidates {
            if input[idx].image_support.is_unsupported() {
                continue;
            }
            // Keep the natural reason for the report.
            decisions[idx].selected = true;
        }
        return decisions;
    }

    let mut decisions = base_decisions(input, min_context, allowlist);

    // Healthy set H.
    let mut healthy: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&idx| decisions[idx].reason.is_none())
        .collect();

    if healthy.is_empty() {
        return decisions; // zero healthy → zero selected (no padding)
    }

    // H < 3 → select all of H, pad with the cheapest excluded to exactly 3.
    if healthy.len() < 3 {
        pad_to_three(&mut decisions, &candidates, input);
        return decisions;
    }

    // Cost outliers (est > 3×median), re-admitting to >= 3.
    healthy.sort_by(|&a, &b| input[a].est_cost.total_cmp(&input[b].est_cost));
    let median = median_of(&healthy, input);
    let outliers: Vec<usize> = healthy
        .iter()
        .copied()
        .filter(|&idx| input[idx].est_cost > 3.0 * median)
        .collect();
    let mut pool: Vec<usize> = healthy
        .iter()
        .copied()
        .filter(|&idx| input[idx].est_cost <= 3.0 * median)
        .collect();
    if pool.len() < 3 {
        // Re-admit the cheapest outliers until the pool reaches 3.
        let mut by_cost = outliers.clone();
        by_cost.sort_by(|&a, &b| input[a].est_cost.total_cmp(&input[b].est_cost));
        for idx in by_cost {
            if pool.len() >= 3 {
                break;
            }
            pool.push(idx);
        }
    }

    let n = selection_target(healthy.len(), allowlist.is_none());
    for &idx in pool.iter().take(n) {
        decisions[idx] = SelectionDecision {
            selected: true,
            reason: None,
        };
    }
    // Beyond n → NotSelected (covers re-admitted outliers too).
    for &idx in pool.iter().skip(n) {
        decisions[idx] = SelectionDecision {
            selected: false,
            reason: Some(ExclusionReason::NotSelected(input[idx].est_cost)),
        };
    }
    // Dropped outliers → Outlier.
    for &idx in &outliers {
        if !pool.contains(&idx) {
            decisions[idx] = SelectionDecision {
                selected: false,
                reason: Some(ExclusionReason::Outlier(input[idx].est_cost)),
            };
        }
    }

    decisions
}

/// Candidate pool: allowlisted tags, else every endpoint; parallel to `input`.
pub(crate) fn candidate_indices(
    input: &[SelectionInput],
    allowlist: Option<&[String]>,
) -> Vec<usize> {
    match allowlist {
        Some(tags) => input
            .iter()
            .enumerate()
            .filter(|(_, i)| tags.contains(&i.endpoint.tag))
            .map(|(idx, _)| idx)
            .collect(),
        None => (0..input.len()).collect(),
    }
}

fn base_decisions(
    input: &[SelectionInput],
    min_context: i64,
    allowlist: Option<&[String]>,
) -> Vec<SelectionDecision> {
    input
        .iter()
        .map(|i| {
            let reason = classify_endpoint(i, min_context, allowlist);
            SelectionDecision {
                selected: false,
                reason,
            }
        })
        .collect()
}

/// Select all healthy candidates, then pad with the cheapest excluded to 3
/// ([`ExclusionReason::Padding`] — expected to fail, but measured).
fn pad_to_three(
    decisions: &mut [SelectionDecision],
    candidates: &[usize],
    input: &[SelectionInput],
) {
    for &idx in candidates {
        if decisions[idx].reason.is_none() {
            decisions[idx].selected = true;
        }
    }
    let mut by_cost: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&idx| !decisions[idx].selected && !input[idx].image_support.is_unsupported())
        .collect();
    by_cost.sort_by(|&a, &b| input[a].est_cost.total_cmp(&input[b].est_cost));
    for idx in by_cost {
        if decisions.iter().filter(|d| d.selected).count() >= 3 {
            break;
        }
        decisions[idx] = SelectionDecision {
            selected: true,
            reason: Some(ExclusionReason::Padding),
        };
    }
}

/// `max(3, ceil(0.8 × healthy))`, clamped to [`MAX_SELECTED_ENDPOINTS`] when `cap_applies`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn selection_target(healthy_count: usize, cap_applies: bool) -> usize {
    let n = (3usize).max((healthy_count as f64 * 0.8).ceil() as usize);
    if cap_applies {
        n.min(MAX_SELECTED_ENDPOINTS)
    } else {
        n
    }
}

/// 0 when nothing is healthy, the match count for a 1–2 match allowlist, else the count rule.
#[must_use]
pub(crate) fn effective_target_count(
    healthy_count: usize,
    allowlist_matches: Option<usize>,
) -> usize {
    match allowlist_matches {
        // A 1–2 match allowlist is benchmarked as-is, healthy or not.
        Some(m) if m > 0 && m <= 2 => m,
        _ if healthy_count == 0 => 0,
        None => selection_target(healthy_count, true),
        Some(_) => selection_target(healthy_count, false),
    }
}

/// Median of est costs (the average of the two middle values).
fn median_of(indices: &[usize], input: &[SelectionInput]) -> f64 {
    let mut costs: Vec<f64> = indices.iter().map(|&i| input[i].est_cost).collect();
    costs.sort_by(f64::total_cmp);
    let mid = costs.len() / 2;
    if costs.len().is_multiple_of(2) {
        f64::midpoint(costs[mid - 1], costs[mid])
    } else {
        costs[mid]
    }
}

/// Total cost of the selected providers and the guard `cap × 2 / max(1, selected)`.
#[must_use]
// usize→f64 is exact for counts far below 2^53; the guard is a cost ratio.
#[expect(clippy::cast_precision_loss)]
pub(crate) fn plan_cost(
    selected: &[SelectionDecision],
    inputs: &[SelectionInput],
    cap: f64,
) -> (f64, f64) {
    let selected_count = selected.iter().filter(|d| d.selected).count();
    let total: f64 = selected
        .iter()
        .zip(inputs)
        .filter(|(d, _)| d.selected)
        .map(|(_, i)| i.est_cost)
        .sum();
    let guard = cap * 2.0 / (selected_count.max(1) as f64);
    (total, guard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench_openrouter::discovery::Pricing;

    fn ep(tag: &str, context: i64, status: &str) -> EndpointInfo {
        ep_ctx(tag, Some(context), status)
    }

    fn ep_ctx(tag: &str, context: Option<i64>, status: &str) -> EndpointInfo {
        EndpointInfo {
            tag: tag.to_string(),
            model_id: None,
            name: tag.to_string(),
            provider_name: tag.to_string(),
            context_length: context,
            quantization: None,
            status: Some(status.to_string()),
            supports_implicit_caching: Some(true),
            pricing: Some(Pricing {
                prompt: Some("0.000001".to_string()),
                completion: Some("0.000002".to_string()),
                request: Some("0".to_string()),
                input_cache_read: Some("0.0000001".to_string()),
            }),
        }
    }

    fn input(ep: EndpointInfo, est: f64) -> SelectionInput {
        SelectionInput {
            endpoint: ep,
            est_cost: est,
            image_support: ImageSupport::NotProbed,
        }
    }

    fn input_with_image(ep: EndpointInfo, est: f64, image_support: ImageSupport) -> SelectionInput {
        SelectionInput {
            endpoint: ep,
            est_cost: est,
            image_support,
        }
    }

    #[test]
    fn image_unsupported_endpoints_are_excluded_on_every_selection_path() {
        // A healthy endpoint that refuses images is excluded and the next candidate backfills.
        let mut inputs = vec![
            input_with_image(
                ep("img", 200_000, "0"),
                1.0,
                ImageSupport::Unsupported("HTTP 400: image rejected".to_string()),
            ),
            input(ep("h0", 200_000, "0"), 2.0),
            input(ep("h1", 200_000, "0"), 3.0),
            input(ep("h2", 200_000, "0"), 4.0),
        ];
        let decisions = select_providers(&inputs, 128_000, None);
        assert!(!decisions[0].selected);
        assert_eq!(decisions[0].reason, Some(ExclusionReason::ImageUnsupported));
        assert_eq!(decisions[0].reason_text(), "lacks image support");
        assert!(decisions[0].is_healthy());
        assert!(decisions[1..].iter().all(|d| d.selected));

        // A 1–2 allowlist is benchmarked as-is, except an image-unsupported endpoint is still out.
        let allowlist = vec!["img".to_string(), "h0".to_string()];
        let decisions = select_providers(&inputs, 128_000, Some(&allowlist));
        assert!(!decisions[0].selected);
        assert!(decisions[1].selected);
        assert!(!decisions[2].selected);

        // Padding never pulls an image-unsupported endpoint back in.
        inputs = vec![
            input(ep("h0", 200_000, "0"), 1.0),
            input(ep("h1", 200_000, "0"), 2.0),
            input_with_image(
                ep("bad", 200_000, "-10"),
                0.5,
                ImageSupport::Unsupported("HTTP 400".to_string()),
            ),
            input(ep("pad", 200_000, "-10"), 3.0),
        ];
        let decisions = select_providers(&inputs, 128_000, None);
        assert!(!decisions[2].selected);
        assert_eq!(decisions[3].reason, Some(ExclusionReason::Padding));
        assert!(decisions[3].selected);
    }

    #[test]
    fn estimate_cost_uses_the_default_mix() {
        let priced = Pricing {
            prompt: Some("0.000001".to_string()),
            completion: Some("0.000002".to_string()),
            request: Some("0".to_string()),
            input_cache_read: Some("0.0000001".to_string()),
        };
        let mut flags = Vec::new();
        let est = estimate_cost(&priced, 1e9, 0, UsageMix::default(), &mut flags);
        assert!(flags.is_empty());
        let expected = 1e9 * (0.9819 * 1e-7 + 0.0134 * 1e-6 + 0.0047 * 2e-6);
        assert!((est - expected).abs() < 1e-9, "est {est} vs {expected}");

        let mix = UsageMix::default().to_json();
        assert_eq!(mix["cached"], 0.9819);
        assert_eq!(mix["input"], 0.0134);
        assert_eq!(mix["output"], 0.0047);
    }

    #[test]
    fn usage_mix_parses_percentages_and_refuses_invalid_values() {
        assert_eq!(UsageMix::parse("98.19,1.34,0.47"), Ok(UsageMix::default()));
        assert_eq!(
            UsageMix::parse(" 0, 50 , 50 "),
            Ok(UsageMix {
                cached: 0.0,
                input: 0.5,
                output: 0.5
            })
        );
        for bad in [
            "-1,51,50",
            "50,60,-10",
            "50,50,1",
            "0.9819,0.0134,0.0047",
            "1,2",
            "1,2,3,4",
            "nan,0,100",
            "inf,0,0",
            "a,1,2",
        ] {
            assert!(
                UsageMix::parse(bad).is_err(),
                "usage mix '{bad}' must be refused"
            );
        }
    }

    /// An outlier is dropped, a short healthy set padded to three.
    #[test]
    fn selection_exclusions_and_padding() {
        struct Case {
            name: &'static str,
            inputs: Vec<SelectionInput>,
            reasons: &'static [(usize, Option<ExclusionReason>)],
            selected: &'static [usize],
        }
        let mut outlier_inputs = Vec::new();
        for i in 0..8 {
            let est = if i == 7 { 100.0 } else { f64::from(i + 1) };
            outlier_inputs.push(input(ep(&format!("p{i}"), 200_000, "0"), est));
        }
        let cases = [
            Case {
                name: "outlier dropped",
                inputs: outlier_inputs,
                // target = max(3, ceil(0.8×8)) = 7; the outlier is dropped.
                reasons: &[(7, Some(ExclusionReason::Outlier(100.0)))],
                selected: &[0, 1, 2, 3, 4, 5, 6],
            },
            Case {
                name: "padded to three",
                inputs: vec![
                    input(ep("h0", 200_000, "0"), 1.0),
                    input(ep("h1", 200_000, "0"), 2.0),
                    input(ep("bad", 200_000, "-10"), 3.0),
                ],
                reasons: &[(2, Some(ExclusionReason::Padding))],
                selected: &[0, 1, 2],
            },
            Case {
                name: "context excluded",
                inputs: vec![
                    input(ep("small", 32_000, "0"), 5.0),
                    input(ep_ctx("none", None, "0"), 5.0),
                    input(ep("ok1", 200_000, "0"), 1.0),
                    input(ep("ok2", 200_000, "0"), 2.0),
                    input(ep("ok3", 200_000, "0"), 3.0),
                    input(ep("ok4", 200_000, "0"), 4.0),
                ],
                // n = max(3, ceil(0.8×4)) = 4 → all four healthy selected.
                reasons: &[
                    (0, Some(ExclusionReason::ContextTooSmall(32_000))),
                    (1, Some(ExclusionReason::ContextUnknown)),
                ],
                selected: &[2, 3, 4, 5],
            },
        ];
        for case in &cases {
            let decisions = select_providers(&case.inputs, 128_000, None);
            let selected: Vec<usize> = decisions
                .iter()
                .enumerate()
                .filter(|(_, d)| d.selected)
                .map(|(idx, _)| idx)
                .collect();
            assert_eq!(selected, case.selected, "case {}: selected", case.name);
            for &(index, ref expected) in case.reasons {
                assert_eq!(
                    decisions[index].reason, *expected,
                    "case {}: reason at index {index}",
                    case.name
                );
            }
        }
    }

    /// The ceiling clamps a large healthy pool, but not a 30-entry allowlist.
    #[test]
    fn selection_ceiling_caps_the_pool() {
        let healthy_pool = |n: usize| -> Vec<SelectionInput> {
            (0..n)
                .map(|i| {
                    let cost = u32::try_from(i).expect("test pool fits u32") + 1;
                    input(ep(&format!("p{i}"), 200_000, "0"), f64::from(cost))
                })
                .collect()
        };
        let selected = |inputs: &[SelectionInput], allowlist: Option<&[String]>| {
            select_providers(inputs, 128_000, allowlist)
                .iter()
                .filter(|d| d.selected)
                .count()
        };

        // 48 healthy → 0.8×48 = 39 clamped to 20.
        assert_eq!(selected(&healthy_pool(48), None), MAX_SELECTED_ENDPOINTS);
        // 30 healthy → 24 clamped to 20.
        assert_eq!(selected(&healthy_pool(30), None), 20);
        // 25 healthy → exactly 20.
        assert_eq!(selected(&healthy_pool(25), None), 20);
        // 5 healthy → 4, no cap in play.
        assert_eq!(selected(&healthy_pool(5), None), 4);
        // An allowlist naming no tag matches nothing.
        assert_eq!(selected(&healthy_pool(48), Some(&[])), 0);

        // A thirty-entry allowlist of healthy endpoints keeps the count rule: 0.8×30 = 24.
        let pool = healthy_pool(30);
        let allowlist: Vec<String> = (0..30).map(|i| format!("p{i}")).collect();
        assert_eq!(selected(&pool, Some(&allowlist)), 24);
    }

    /// The estimate sums every selected provider, padded included.
    #[test]
    fn plan_cost_sums_selected_and_computes_guard() {
        let inputs = vec![
            input(ep("a", 200_000, "0"), 0.1),
            input(ep("b", 200_000, "0"), 0.2),
            input(ep("c", 200_000, "-10"), 0.3),
        ];
        let decisions = select_providers(&inputs, 128_000, None);
        let (total, guard) = plan_cost(&decisions, &inputs, 2.0);
        // a + b selected, c padded → total 0.1 + 0.2 + 0.3.
        assert!((total - 0.6).abs() < 1e-12);
        // guard = cap×2 / max(1, 3) = 4/3.
        assert!((guard - 4.0 / 3.0).abs() < 1e-12);
    }
}
