//! Cache classification for the benchmark's TTL ladder: each round compares the provider's reported
//! cached tokens against what a full hold would produce ([`expected_cached_for_round`]) and buckets
//! the result ([`classify_round`]); the rounds collapse into one cache-TTL bucket ([`ttl_bucket`] +
//! [`format_bucket`]) and, through [`cache_hold_result`], into the report's vocabulary.
//!
//! [`format_duration`] is the single duration formatter, so `3600` can never read `60m` in one
//! place and `1h` in the other. Pure math — no I/O.

use super::discovery::EndpointInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheClassification {
    Hit,
    Partial,
    Drop,
    NotSupported,
    Invalid,
}

impl CacheClassification {
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Partial => "partial",
            Self::Drop => "drop",
            Self::NotSupported => "not_supported",
            Self::Invalid => "invalid",
        }
    }
}

/// Classify one ladder round: `expected == 0` is NotSupported, otherwise ratio ≥ 0.9 Hit, < 0.1
/// Drop, in between Partial.
#[must_use]
// u64→f64 is exact for token counts far below 2^53.
#[expect(clippy::cast_precision_loss)]
pub(crate) fn classify_round(cached: u64, expected_cached: u64) -> CacheClassification {
    if expected_cached == 0 {
        return CacheClassification::NotSupported;
    }
    let ratio = cached as f64 / expected_cached as f64;
    if ratio >= 0.9 {
        CacheClassification::Hit
    } else if ratio < 0.1 {
        CacheClassification::Drop
    } else {
        CacheClassification::Partial
    }
}

/// True for the classifications that establish a cache hold.
const fn holds(class: CacheClassification) -> bool {
    matches!(
        class,
        CacheClassification::Hit | CacheClassification::Partial
    )
}

/// Collapse the per-round classifications into one TTL bucket string. `classifications[i]` is
/// ladder round `i`, `nominal_gaps_secs[i]` its nominal gap; warmup rounds are never passed in.
///
/// Empty input or an all-Invalid ladder → `"not measured"`; all NotSupported → `"does not cache"`.
/// An Invalid round is skipped — neither a Drop nor a hold — and a Partial counts as held. The
/// first Drop at `k` is `"immediate drop"` at a 0.0 gap, otherwise `(gap[j], gap[k]]` back to the
/// nearest hold, or `≤{gap[k]}`; no Drop → `≥{gap[j]}` for the LAST round that established a hold.
#[must_use]
fn ttl_bucket(classifications: &[CacheClassification], nominal_gaps_secs: &[f64]) -> String {
    let ladder: Vec<(CacheClassification, f64)> = classifications
        .iter()
        .zip(nominal_gaps_secs)
        .map(|(c, g)| (*c, *g))
        .collect();

    if ladder.is_empty() {
        return "not measured".to_string();
    }

    // Every usable round NotSupported → the provider never produces cache; an all-Invalid ladder
    // measured nothing.
    let usable: Vec<CacheClassification> = ladder
        .iter()
        .map(|(c, _)| *c)
        .filter(|c| *c != CacheClassification::Invalid)
        .collect();
    if usable.is_empty() {
        return "not measured".to_string();
    }
    if usable
        .iter()
        .all(|c| *c == CacheClassification::NotSupported)
    {
        return "does not cache".to_string();
    }

    // First Drop in the ladder.
    if let Some(k) = ladder
        .iter()
        .position(|(c, _)| *c == CacheClassification::Drop)
    {
        // A Drop at a 0-gap rung is an immediate drop.
        if ladder[k].1 == 0.0 {
            return "immediate drop".to_string();
        }
        // Walk back to the nearest round that established a hold.
        for (j, (c, _)) in ladder.iter().enumerate().take(k).rev() {
            if holds(*c) {
                return format_bucket(ladder[j].1, ladder[k].1);
            }
        }
        // No prior hold — no observed lower bound.
        return format_bucket(0.0, ladder[k].1);
    }

    // No Drop: the LAST round that established a hold; trailing unmeasured rounds must not inflate
    // the bucket.
    for (j, (c, _)) in ladder.iter().enumerate().rev() {
        if holds(*c) {
            return format_bucket(ladder[j].1, f64::INFINITY);
        }
    }
    // Unreachable given the guards, but fail closed.
    "not measured".to_string()
}

/// True iff the ladder ended before its last rung without an observed drop — the only case where
/// the answer could still have changed.
#[must_use]
pub(crate) fn is_truncated(
    ladder_completed: bool,
    classifications: &[CacheClassification],
) -> bool {
    !ladder_completed && !classifications.contains(&CacheClassification::Drop)
}

/// Suffix marking a row whose ladder was cut short before its last rung.
const LADDER_TRUNCATION_SUFFIX: &str = " (ladder truncated)";

/// The truncation form of a ladder that ended before its last rung without an observed drop:
/// `≥{gap}` for the highest rung that observed cached tokens, `not measured` when none — a
/// cut-short ladder can never claim "does not cache". The 0 s probe is a rung like any other, so a
/// hold seen only there reads `≥0s`.
#[must_use]
pub(crate) fn truncated_result(
    classifications: &[CacheClassification],
    nominal_gaps_secs: &[f64],
) -> String {
    // The highest holding rung, not the last: a custom ladder need not be sorted.
    let held_gap = classifications
        .iter()
        .zip(nominal_gaps_secs)
        .filter(|(class, _)| holds(**class))
        .map(|(_, gap)| *gap)
        .max_by(f64::total_cmp);
    held_gap.map_or_else(
        || format!("not measured{LADDER_TRUNCATION_SUFFIX}"),
        |gap| format!("≥{}{LADDER_TRUNCATION_SUFFIX}", format_duration(gap)),
    )
}

/// The cache-hold result for a provider: `"not measured"` when nothing was measured, `"does not
/// cache"` when no round ever reported cached tokens, otherwise the TTL bucket. A cut-short ladder
/// is truncated unless a Drop was observed.
#[must_use]
pub(crate) fn cache_hold_result(
    any_cached_observation: bool,
    classifications: &[CacheClassification],
    nominal_gaps_secs: &[f64],
    ladder_completed: bool,
) -> String {
    // Truncated rows report only what the run saw; an observed drop is not truncated.
    if is_truncated(ladder_completed, classifications) {
        return truncated_result(classifications, nominal_gaps_secs);
    }
    if classifications.is_empty() {
        return "not measured".to_string();
    }
    // Fail closed: an all-Invalid ladder measured nothing, and the zero-cache gate must not label
    // it "does not cache".
    if classifications
        .iter()
        .all(|c| *c == CacheClassification::Invalid)
    {
        return "not measured".to_string();
    }
    // Zero cache evidence → the provider does not cache.
    if !any_cached_observation {
        return "does not cache".to_string();
    }
    // Cache evidence exists but every usable round was NotSupported: the hold was never measured.
    let usable: Vec<CacheClassification> = classifications
        .iter()
        .copied()
        .filter(|c| *c != CacheClassification::Invalid)
        .collect();
    if usable
        .iter()
        .all(|c| *c == CacheClassification::NotSupported)
    {
        return "not measured".to_string();
    }
    ttl_bucket(classifications, nominal_gaps_secs)
}

/// Format a TTL bucket `(lo, hi]`: `lo == 0.0` renders `≤{hi}`, `hi == ∞` renders `≥{lo}`,
/// and a degenerate `(0, 0]` renders `0s`.
#[must_use]
fn format_bucket(lo: f64, hi: f64) -> String {
    if hi.is_infinite() {
        format!("≥{}", format_duration(lo))
    } else if lo == 0.0 {
        if hi == 0.0 {
            "0s".to_string()
        } else {
            format!("≤{}", format_duration(hi))
        }
    } else {
        format!("({}, {}]", format_duration(lo), format_duration(hi))
    }
}

/// Human duration: `0s`, `{s}s` (<60s), `{m}m` (<3600s), `{h}h` (else), all rounded — the one
/// formatter for the bench.
#[must_use]
// Inputs are non-negative gap seconds.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn format_duration(secs: f64) -> String {
    if secs == 0.0 {
        "0s".to_string()
    } else if secs < 60.0 {
        format!("{}s", secs.round() as u64)
    } else if secs < 3600.0 {
        format!("{}m", (secs / 60.0).round() as u64)
    } else {
        format!("{}h", (secs / 3600.0).round() as u64)
    }
}

/// Tokens a full cache hold would produce: the base cache plus the prompt growth since the base
/// round (saturating).
#[must_use]
pub(crate) fn expected_cached_for_round(
    base_cached: u64,
    prompt_tokens_round: u64,
    prompt_tokens_base: u64,
) -> u64 {
    base_cached.saturating_add(prompt_tokens_round.saturating_sub(prompt_tokens_base))
}

/// True iff the serving provider matches the endpoint's `name` or `provider_name`, so a pinned run
/// can verify it hit the intended provider.
#[must_use]
pub(crate) fn verify_pinned(serving_provider: Option<&str>, endpoint: &EndpointInfo) -> bool {
    match serving_provider {
        Some(p) => p == endpoint.name || p == endpoint.provider_name,
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_round_thresholds() {
        assert_eq!(classify_round(9, 10), CacheClassification::Hit); // ratio 0.9
        assert_eq!(classify_round(899, 1000), CacheClassification::Partial); // 0.899
        assert_eq!(classify_round(1, 10), CacheClassification::Partial); // 0.1
        assert_eq!(classify_round(99, 1000), CacheClassification::Drop); // 0.099
        assert_eq!(classify_round(0, 1000), CacheClassification::Drop);
        assert_eq!(classify_round(5, 0), CacheClassification::NotSupported);
    }

    /// A cut-short ladder reports only what it observed: the lower bound with the truncation
    /// suffix, `not measured (ladder truncated)` when no hold was seen — never `does not cache`.
    #[test]
    fn cache_hold_result_truncated_ladder() {
        use CacheClassification as C;
        let classes = [C::Hit; 7];
        let gaps = [0.0, 5.0, 30.0, 120.0, 300.0, 600.0, 1800.0];
        assert_eq!(
            cache_hold_result(true, &classes, &gaps, false),
            "≥30m (ladder truncated)"
        );

        let classes = [C::Invalid, C::Invalid, C::Invalid];
        let gaps = [0.0, 5.0, 30.0];
        assert_eq!(
            cache_hold_result(false, &classes, &gaps, false),
            "not measured (ladder truncated)"
        );

        let classes = [C::NotSupported, C::NotSupported, C::NotSupported];
        let gaps = [0.0, 5.0, 30.0];
        assert_eq!(
            cache_hold_result(true, &classes, &gaps, false),
            "not measured (ladder truncated)"
        );

        let classes = [C::NotSupported, C::Invalid, C::NotSupported];
        let gaps = [0.0, 5.0, 30.0];
        assert_eq!(
            cache_hold_result(false, &classes, &gaps, false),
            "not measured (ladder truncated)"
        );

        assert_eq!(
            cache_hold_result(true, &[], &[], false),
            "not measured (ladder truncated)"
        );

        let classes = [C::Hit, C::Invalid, C::Invalid];
        let gaps = [0.0, 5.0, 30.0];
        assert_eq!(
            cache_hold_result(true, &classes, &gaps, false),
            "≥0s (ladder truncated)"
        );

        let classes = [C::Hit, C::Hit, C::Hit, C::Invalid];
        let gaps = [0.0, 5.0, 0.0, 30.0];
        assert_eq!(
            cache_hold_result(true, &classes, &gaps, false),
            "≥5s (ladder truncated)"
        );

        let classes = [C::Hit, C::Hit, C::Drop];
        let gaps = [0.0, 5.0, 30.0];
        assert_eq!(cache_hold_result(true, &classes, &gaps, false), "(5s, 30s]");

        let classes = [C::Drop, C::Invalid];
        let gaps = [0.0, 5.0];
        assert_eq!(
            cache_hold_result(true, &classes, &gaps, false),
            "immediate drop"
        );
    }
}
