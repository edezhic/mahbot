//! Chat-slot provider priority validation against OpenRouter's public per-model endpoint list.
//!
//! Syntax is checked locally and always blocks: every comma-separated entry is 1..=4
//! `/`-separated segments of ASCII `[A-Za-z0-9._-]`, checked against the RAW input so any
//! non-ASCII character (including non-ASCII whitespace) is refused. The catalogue check is
//! fail-open: an unavailable or unparseable endpoint list saves the value with a warning, while a
//! fetched list rejects an entry it does not serve. A membership miss forces one cooldown-bounded
//! refresh before rejecting.

use crate::util::catalog_cache::Catalog;
use crate::util::http::openrouter_endpoints_url;
use serde_json::Value;

/// Most `/`-separated segments an entry may name: provider[/variant][/region][/tier].
const MAX_ENTRY_SEGMENTS: usize = 4;

/// Build the public endpoints URL for the default OpenRouter API base.
fn endpoints_url(model: &str) -> anyhow::Result<String> {
    openrouter_endpoints_url(crate::config::DEFAULT_PROVIDER_ENDPOINT, model)
}

/// Parse `data.endpoints[*].tag` strings from an endpoints response; a list with no usable tag is
/// treated as unavailable (fail-open), never as "no provider exists".
fn parse_endpoints(body: &Value) -> anyhow::Result<Vec<String>> {
    let endpoints = body
        .get("data")
        .and_then(|data| data.get("endpoints"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            anyhow::anyhow!("OpenRouter endpoints response missing `data.endpoints` array")
        })?;
    let tags: Vec<String> = endpoints
        .iter()
        .filter_map(|endpoint| endpoint.get("tag").and_then(Value::as_str))
        .map(str::trim)
        .filter(|tag| !tag.is_empty())
        .map(str::to_string)
        .collect();
    if tags.is_empty() {
        anyhow::bail!("OpenRouter endpoints response contained no endpoint tags");
    }
    Ok(tags)
}

/// Validate the syntax of a raw priority list, returning its non-empty entries as segments. The
/// raw input is screened for non-ASCII FIRST, before any trimming: a non-ASCII homoglyph or
/// whitespace anywhere is refused. Empty comma segments (a trailing or repeated comma) are ignored.
fn parse_entries(order: &str) -> anyhow::Result<Vec<Vec<&str>>> {
    if !order.is_ascii() {
        anyhow::bail!(
            "provider priority list must contain only ASCII characters — no non-ASCII letters or \
             whitespace"
        );
    }
    let mut entries = Vec::new();
    for raw in order.split(',') {
        let entry = raw.trim();
        if entry.is_empty() {
            continue;
        }
        let segments: Vec<&str> = entry.split('/').collect();
        if segments.len() > MAX_ENTRY_SEGMENTS {
            anyhow::bail!(
                "provider entry `{entry}` has too many `/`-separated segments — use at most \
                 {MAX_ENTRY_SEGMENTS} (provider[/variant][/region][/tier])"
            );
        }
        for segment in &segments {
            if segment.is_empty() {
                anyhow::bail!(
                    "provider entry `{entry}` has an empty segment — no leading, trailing or \
                     repeated `/`"
                );
            }
            if !segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                anyhow::bail!(
                    "provider entry `{entry}` has an invalid segment `{segment}` — use only ASCII \
                     letters, digits, `.`, `_` and `-` (no colons or spaces)"
                );
            }
        }
        entries.push(segments);
    }
    Ok(entries)
}

/// Whether an entry equals a tag or is a whole-segment prefix of it: provider matches
/// case-insensitively, variant/region/tier segments exactly.
fn entry_matches_tag(entry: &[&str], tag: &str) -> bool {
    let tag_segments: Vec<&str> = tag.split('/').collect();
    if entry.len() > tag_segments.len() {
        return false;
    }
    if !tag_segments[0].eq_ignore_ascii_case(entry[0]) {
        return false;
    }
    entry[1..]
        .iter()
        .zip(&tag_segments[1..])
        .all(|(entry_segment, tag_segment)| entry_segment == tag_segment)
}

fn entry_matches_any(entry: &[&str], tags: &[String]) -> bool {
    tags.iter().any(|tag| entry_matches_tag(entry, tag))
}

static ENDPOINTS: Catalog<Vec<String>> =
    Catalog::new_public("OpenRouter endpoints", parse_endpoints, endpoints_url);

/// Test-only, no network: seed the global per-model cache, so global persist tests never fetch
/// (`Some` tags missing an entry reject; `None` fails open).
#[cfg(test)]
pub(crate) fn seed_cache_for_test(model: &str, tags: Option<Vec<String>>) {
    use std::sync::Arc;
    ENDPOINTS.seed(model, tags.filter(|tags| !tags.is_empty()).map(Arc::new));
}

/// Validate a chat-slot provider priority list for `model`.
///
/// # Errors
///
/// Invalid syntax (including any non-ASCII character) or an entry the fetched endpoint list does
/// not serve.
///
/// Returns `Ok(Some(warning))` when the endpoint list is unavailable (fail-open save) and `Ok(None)`
/// when valid or empty.
pub(crate) async fn validate_slot_order(
    model: &str,
    order: &str,
) -> anyhow::Result<Option<String>> {
    validate_with(&ENDPOINTS, model, order).await
}

async fn validate_with(
    cache: &Catalog<Vec<String>>,
    model: &str,
    order: &str,
) -> anyhow::Result<Option<String>> {
    let entries = parse_entries(order)?;
    if entries.is_empty() {
        return Ok(None);
    }
    let Some(tags) = cache.get(model).await else {
        return Ok(Some(format!(
            "Saved, but OpenRouter's endpoint list for `{model}` is unavailable right now, so the \
             provider priority list was not checked."
        )));
    };
    if entries.iter().all(|entry| entry_matches_any(entry, &tags)) {
        return Ok(None);
    }
    // Membership miss: the snapshot may predate the model's current endpoints. One forced refresh
    // decides; a failed refresh is fail-open, a valid list still missing the entry rejects.
    let Some(tags) = cache.refresh_for_miss(model).await else {
        return Ok(Some(format!(
            "Saved, but OpenRouter's endpoint list for `{model}` could not be refreshed, so the \
             provider priority list was not checked."
        )));
    };
    let missing: Vec<String> = entries
        .iter()
        .filter(|entry| !entry_matches_any(entry, &tags))
        .map(|entry| format!("`{}`", entry.join("/")))
        .collect();
    if !missing.is_empty() {
        anyhow::bail!(
            "provider priority list for `{model}` names entries OpenRouter does not list for it: \
             {} — use a provider slug or endpoint tag it serves",
            missing.join(", ")
        );
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::catalog_cache::FetchFuture;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    static SCRIPT: Mutex<VecDeque<anyhow::Result<serde_json::Value>>> = Mutex::new(VecDeque::new());
    static FETCHES: AtomicUsize = AtomicUsize::new(0);

    fn scripted_fetch(_url: &str, _label: &str) -> FetchFuture {
        FETCHES.fetch_add(1, Ordering::SeqCst);
        let next = SCRIPT.lock().expect("script lock").pop_front();
        Box::pin(async move { next.unwrap_or_else(|| Err(anyhow::anyhow!("script exhausted"))) })
    }

    fn endpoints_body(tags: &[&str]) -> serde_json::Value {
        json!({
            "data": {
                "endpoints": tags
                    .iter()
                    .map(|tag| json!({ "tag": tag }))
                    .collect::<Vec<_>>()
            }
        })
    }

    fn cache_with_script() -> Catalog<Vec<String>> {
        Catalog::new_public("OpenRouter endpoints", parse_endpoints, endpoints_url)
            .with_fetch(scripted_fetch)
    }

    /// Older than the miss-refresh backoff but fresh enough to stand as a cached snapshot.
    fn stale_instant() -> Instant {
        Instant::now()
            .checked_sub(Duration::from_mins(2))
            .expect("clock is past the backoff window")
    }

    fn reset_script(entries: Vec<anyhow::Result<serde_json::Value>>) {
        *SCRIPT.lock().expect("script lock") = entries.into();
        FETCHES.store(0, Ordering::SeqCst);
    }

    #[test]
    fn syntax_accepts_valid_entries_and_ignores_empty_comma_segments() {
        for input in [
            "",
            "   ",
            ",",
            " , , ",
            "cloudflare",
            "cloudflare,pareto-inference/fp8,deepinfra/fp8",
            "cloudflare, , deepinfra",
            "cloudflare,,deepinfra,",
            "vendor.v1_a-b/fp8/us/priority",
            "  cloudflare ,  deepinfra/fp8  ",
        ] {
            parse_entries(input).unwrap_or_else(|e| panic!("`{input}` should parse: {e}"));
        }
        assert!(parse_entries(" , ").expect("zero slugs").is_empty());
        assert_eq!(
            parse_entries("cloudflare, , deepinfra").expect("empty comma segment ignored"),
            vec![vec!["cloudflare"], vec!["deepinfra"]]
        );
    }

    #[test]
    fn syntax_rejects_non_ascii_colons_spaces_and_bad_slashes() {
        for invalid in [
            "cloudfl\u{0430}re",
            "cloudflare\u{00a0}",
            "cloudflare,\u{00a0}deepinfra",
            "cloudflare:fp8",
            "cloud flare",
            "cloudflare/",
            "/cloudflare",
            "cloudflare//fp8",
            "a/b/c/d/e",
            "a/b:c",
            "a b",
            "a\tb",
            "cloudflare, bad/entry:1",
        ] {
            assert!(
                parse_entries(invalid).is_err(),
                "`{invalid:?}` must be rejected"
            );
        }
        assert!(
            parse_entries("a/b/c/d").is_ok(),
            "four segments are allowed"
        );
    }

    #[test]
    fn entry_matches_endpoint_tags_by_whole_segmented_prefix() {
        let tags = vec![
            "cloudflare/fp8".to_string(),
            "baseten/fp4/us".to_string(),
            "deepinfra/fp8".to_string(),
            "deepinfra/fp8/priority".to_string(),
        ];
        for valid in [
            "cloudflare",
            "CLOUDFLARE",
            "cloudflare/fp8",
            "baseten",
            "baseten/fp4",
            "baseten/fp4/us",
            "deepinfra/fp8",
            "deepinfra/fp8/priority",
        ] {
            let entry = parse_entries(valid)
                .expect("valid syntax")
                .into_iter()
                .next()
                .expect("one entry");
            assert!(entry_matches_any(&entry, &tags), "`{valid}` should match");
        }
        for invalid in [
            "fp8",
            "europe",
            "cloudflare/FP8",
            "cloudflare/fp8/extra",
            "baseten/fp4/US",
            "baseten/fp4/us/extra",
        ] {
            let entry = parse_entries(invalid)
                .expect("valid syntax")
                .into_iter()
                .next()
                .expect("one entry");
            assert!(
                !entry_matches_any(&entry, &tags),
                "`{invalid}` must not match"
            );
        }
    }

    #[test]
    fn parse_endpoints_extracts_tags_and_rejects_malformed_shapes() {
        let body = json!({
            "data": {
                "endpoints": [
                    { "tag": "cloudflare/fp8" },
                    { "tag": "baseten/fp4/us", "name": "Baseten" },
                    { "name": "no tag" }
                ]
            }
        });
        assert_eq!(
            parse_endpoints(&body).expect("tags parsed"),
            vec!["cloudflare/fp8", "baseten/fp4/us"]
        );
        assert!(parse_endpoints(&json!({ "data": {} })).is_err());
        assert!(parse_endpoints(&json!({ "data": [] })).is_err());
        assert!(parse_endpoints(&json!({ "nope": true })).is_err());
        assert!(
            parse_endpoints(&json!({ "data": { "endpoints": [] } })).is_err(),
            "an empty endpoint list is unavailable, not an empty provider set"
        );
        assert!(
            parse_endpoints(&json!({ "data": { "endpoints": [{ "tag": " " }] } })).is_err(),
            "blank tags are no endpoint tags"
        );
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn empty_order_skips_the_catalogue_and_makes_no_fetch() {
        reset_script(vec![]);
        let cache = cache_with_script();
        for order in ["", "  ", " , , "] {
            assert_eq!(
                validate_with(&cache, "vendor/model", order)
                    .await
                    .expect("empty is valid"),
                None
            );
        }
        assert_eq!(FETCHES.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn syntax_or_non_ascii_rejection_blocks_before_any_fetch() {
        reset_script(vec![]);
        let cache = cache_with_script();
        for invalid in [
            "cloudflare:fp8",
            "cloudfl\u{0430}re",
            "cloudflare,\u{00a0}deepinfra",
            "a/b/c/d/e",
        ] {
            assert!(
                validate_with(&cache, "vendor/model", invalid)
                    .await
                    .is_err(),
                "`{invalid:?}` must be rejected"
            );
        }
        assert_eq!(
            FETCHES.load(Ordering::SeqCst),
            0,
            "syntax failures never touch the network"
        );
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn fetched_catalogue_accepts_matching_entries_and_rejects_unknown_slugs() {
        reset_script(vec![Ok(endpoints_body(&[
            "cloudflare/fp8",
            "baseten/fp4/us",
        ]))]);
        let cache = cache_with_script();
        assert_eq!(
            validate_with(&cache, "vendor/model", "cloudflare,baseten/fp4")
                .await
                .expect("valid entries"),
            None
        );
        let err = validate_with(&cache, "vendor/model", "cloudflar")
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("cloudflar"), "{err}");
        assert_eq!(
            FETCHES.load(Ordering::SeqCst),
            1,
            "a cold-cache miss decides against the just-fetched list without a second fetch"
        );
        // Bare variant/region tokens are not provider slugs: still rejected, within cooldown.
        for bare in ["fp8", "europe"] {
            let err = validate_with(&cache, "vendor/model", bare)
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains(bare), "{err}");
        }
        assert_eq!(
            FETCHES.load(Ordering::SeqCst),
            1,
            "miss-refresh cooldown suppresses another fetch"
        );
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn miss_refresh_recovers_a_new_endpoint_tag() {
        reset_script(vec![Ok(endpoints_body(&[
            "cloudflare/fp8",
            "baseten/fp4/us",
        ]))]);
        let cache = cache_with_script();
        cache.seed_at(
            "vendor/model",
            Some(Arc::new(vec!["cloudflare/fp8".to_string()])),
            stale_instant(),
        );
        assert_eq!(
            validate_with(&cache, "vendor/model", "baseten/fp4")
                .await
                .expect("refreshed list contains the new endpoint"),
            None
        );
        assert_eq!(FETCHES.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn refresh_failure_is_fail_open_with_a_warning() {
        reset_script(vec![Err(anyhow::anyhow!("upstream down"))]);
        let cache = cache_with_script();
        cache.seed_at(
            "vendor/model",
            Some(Arc::new(vec!["cloudflare/fp8".to_string()])),
            stale_instant(),
        );
        let warning = validate_with(&cache, "vendor/model", "baseten/fp4")
            .await
            .expect("fail-open")
            .expect("warning");
        assert!(warning.contains("Saved") && warning.contains("could not be refreshed"));
        assert_eq!(FETCHES.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn initial_fetch_failure_warns_and_backoff_suppresses_another_fetch() {
        reset_script(vec![Err(anyhow::anyhow!("offline"))]);
        let cache = cache_with_script();
        let first = validate_with(&cache, "vendor/model", "cloudflare")
            .await
            .expect("fail-open")
            .expect("warning");
        assert!(first.contains("Saved"));
        let second = validate_with(&cache, "vendor/model", "cloudflare")
            .await
            .expect("fail-open from negative cache")
            .expect("warning");
        assert!(second.contains("Saved"));
        assert_eq!(
            FETCHES.load(Ordering::SeqCst),
            1,
            "negative cache backs off a second fetch"
        );
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn cache_is_keyed_per_model_and_reuses_fresh_entries() {
        reset_script(vec![
            Ok(endpoints_body(&["cloudflare/fp8"])),
            Ok(endpoints_body(&["baseten/fp4/us"])),
        ]);
        let cache = cache_with_script();
        assert_eq!(
            validate_with(&cache, "vendor/one", "cloudflare")
                .await
                .expect("valid"),
            None
        );
        assert_eq!(
            validate_with(&cache, "vendor/two", "baseten/fp4")
                .await
                .expect("valid"),
            None
        );
        assert_eq!(
            validate_with(&cache, "vendor/one", "cloudflare")
                .await
                .expect("cached"),
            None
        );
        assert_eq!(
            FETCHES.load(Ordering::SeqCst),
            2,
            "each model is fetched once and cached separately"
        );
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn seeded_miss_within_backoff_rejects_without_refreshing() {
        reset_script(vec![Ok(endpoints_body(&["baseten/fp4/us"]))]);
        let cache = cache_with_script();
        cache.seed(
            "vendor/model",
            Some(Arc::new(vec!["cloudflare/fp8".to_string()])),
        );
        assert!(validate_with(&cache, "vendor/model", "typo").await.is_err());
        assert_eq!(FETCHES.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    #[serial_test::serial(routing_cache)]
    async fn seeded_unavailable_catalogue_warns_without_fetch() {
        reset_script(vec![]);
        let cache = cache_with_script();
        cache.seed("vendor/model", None);
        let warning = validate_with(&cache, "vendor/model", "cloudflare")
            .await
            .expect("fail-open")
            .expect("warning");
        assert!(warning.contains("Saved"));
        assert_eq!(FETCHES.load(Ordering::SeqCst), 0);
    }
}
