//! Single-flight, endpoint-keyed, TTL-cached fetch for the OpenRouter model catalogs, shared by the
//! image and video clients so their cache/backoff behavior cannot drift.
//!
//! A failed fetch — timeout included — is a negative cache for [`CATALOG_RETRY_BACKOFF`] and
//! degrades to fail-open: [`Catalog::get`] returns `None`. Only a membership miss forces a refresh
//! ([`Catalog::refresh_for_miss`], cooldown-bounded).

use crate::util::UnwrapPoison;
use serde_json::Value;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// How long a fetched catalog is considered fresh.
const CATALOG_TTL: Duration = Duration::from_hours(24);

/// Backoff before retrying a failed fetch (negative cache).
const CATALOG_RETRY_BACKOFF: Duration = Duration::from_mins(1);

/// Bounds a single fetch so a hung provider never stalls a caller; a timeout counts as a failure,
/// so the backoff applies. It is also a fail-open cutoff for slow-but-working providers.
const CATALOG_FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// A single fetch: URL → response body; a fn pointer keeps `Catalog` const-constructible.
pub(crate) type FetchFuture = Pin<Box<dyn Future<Output = anyhow::Result<Value>> + Send>>;
pub(crate) type FetchFn = fn(url: &str, label: &str) -> FetchFuture;

fn fetch_from_provider(url: &str, label: &str) -> FetchFuture {
    let url = url.to_string();
    let label = label.to_string();
    Box::pin(async move { crate::util::http::get_json_from_provider(&url, &label).await })
}

/// Parse a `{ "data": [...] }` envelope into a model map; `label` must match the client's
/// [`Catalog::new`] label.
///
/// # Errors
///
/// Missing/invalid `data` or an empty model set.
pub(crate) fn parse_envelope<T>(
    body: &Value,
    label: &str,
    parse_model: fn(&Value) -> Option<(String, T)>,
) -> anyhow::Result<HashMap<String, T>> {
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("{label} response missing `data` array"))?;
    let mut models = HashMap::new();
    for entry in data {
        if let Some((id, info)) = parse_model(entry) {
            models.insert(id, info);
        }
    }
    if models.is_empty() {
        anyhow::bail!("{label} contained no models");
    }
    Ok(models)
}

struct CacheEntry<T> {
    endpoint: String,
    fetched_at: Instant,
    catalog: Option<Arc<T>>,
}

enum Lookup<T> {
    Fresh(Arc<T>),
    Backoff,
    Miss,
}

/// An endpoint-keyed catalog with a single-flight fetch and negative backoff.
pub(crate) struct Catalog<T> {
    path: &'static str,
    label: &'static str,
    parse: fn(&Value) -> anyhow::Result<T>,
    fetch: FetchFn,
    cache: OnceLock<RwLock<Option<CacheEntry<T>>>>,
    /// Serializes fetches — one network call however many callers arrive at once.
    fetch_lock: OnceLock<tokio::sync::Mutex<()>>,
    last_miss_refresh: OnceLock<RwLock<Option<(String, Instant)>>>,
}

impl<T> Catalog<T> {
    pub(crate) const fn new(
        path: &'static str,
        label: &'static str,
        parse: fn(&Value) -> anyhow::Result<T>,
    ) -> Self {
        Self {
            path,
            label,
            parse,
            fetch: fetch_from_provider,
            cache: OnceLock::new(),
            fetch_lock: OnceLock::new(),
            last_miss_refresh: OnceLock::new(),
        }
    }

    /// Test-only: a scripted fetch transport.
    #[cfg(test)]
    pub(crate) const fn with_fetch(mut self, fetch: FetchFn) -> Self {
        self.fetch = fetch;
        self
    }

    /// The cached catalog if fresh, else fetch it (single-flight); `None` (fail-open) when
    /// unavailable.
    pub(crate) async fn get(&self, endpoint: &str) -> Option<Arc<T>> {
        let base = crate::providers::ensure_base_url(endpoint);
        match self.lookup(&base) {
            Lookup::Fresh(catalog) => return Some(catalog),
            Lookup::Backoff => return None,
            Lookup::Miss => {}
        }
        let _guard = self.fetch_lock().await;
        match self.lookup(&base) {
            Lookup::Fresh(catalog) => return Some(catalog),
            Lookup::Backoff => return None,
            Lookup::Miss => {}
        }
        self.fetch_and_store(base).await
    }

    /// Fetch `base` (bypassing the cache check) and store the outcome: catalog or negative cache.
    async fn fetch_and_store(&self, base: String) -> Option<Arc<T>> {
        let url = format!("{base}{}", self.path);
        let fetched =
            tokio::time::timeout(CATALOG_FETCH_TIMEOUT, (self.fetch)(&url, self.label)).await;
        match fetched {
            Err(_) => {
                tracing::warn!(
                    catalog = self.label,
                    "Timed out fetching catalog — proceeding without capability data"
                );
                self.store_failure(base);
                None
            }
            Ok(Ok(body)) => match (self.parse)(&body) {
                Ok(catalog) => {
                    let catalog = Arc::new(catalog);
                    *self.cache_lock().write().unwrap_poison() = Some(CacheEntry {
                        endpoint: base,
                        fetched_at: Instant::now(),
                        catalog: Some(catalog.clone()),
                    });
                    Some(catalog)
                }
                Err(e) => {
                    tracing::warn!(catalog = self.label, error = %e, "Failed to parse catalog — proceeding without capability data");
                    self.store_failure(base);
                    None
                }
            },
            Ok(Err(e)) => {
                tracing::warn!(catalog = self.label, error = %e, "Failed to fetch catalog — proceeding without capability data");
                self.store_failure(base);
                None
            }
        }
    }

    /// Forced refresh for a membership miss: the snapshot may predate the model's listing. Bypasses
    /// the TTL, bounded by a per-endpoint cooldown ([`CATALOG_RETRY_BACKOFF`]): inside the window
    /// the last snapshot stands. `None` when the fetch failed — never reject on stale.
    pub(crate) async fn refresh_for_miss(&self, endpoint: &str) -> Option<Arc<T>> {
        let base = crate::providers::ensure_base_url(endpoint);
        let _guard = self.fetch_lock().await;
        if self.miss_refresh_in_cooldown(&base) {
            // Cooldown: re-check against the last snapshot.
            return match self.lookup(&base) {
                Lookup::Fresh(catalog) => Some(catalog),
                _ => None,
            };
        }
        self.record_miss_refresh(&base);
        self.fetch_and_store(base).await
    }

    fn miss_refresh_in_cooldown(&self, endpoint: &str) -> bool {
        self.last_miss_refresh
            .get_or_init(|| RwLock::new(None))
            .read()
            .unwrap_poison()
            .as_ref()
            .is_some_and(|(ep, at)| ep == endpoint && at.elapsed() < CATALOG_RETRY_BACKOFF)
    }

    fn record_miss_refresh(&self, endpoint: &str) {
        *self
            .last_miss_refresh
            .get_or_init(|| RwLock::new(None))
            .write()
            .unwrap_poison() = Some((endpoint.to_string(), Instant::now()));
    }

    fn lookup(&self, endpoint: &str) -> Lookup<T> {
        let guard = self.cache_lock().read().unwrap_poison();
        let Some(cache) = guard.as_ref() else {
            return Lookup::Miss;
        };
        if cache.endpoint != endpoint {
            return Lookup::Miss;
        }
        match &cache.catalog {
            Some(catalog) if cache.fetched_at.elapsed() < CATALOG_TTL => {
                Lookup::Fresh(catalog.clone())
            }
            None if cache.fetched_at.elapsed() < CATALOG_RETRY_BACKOFF => Lookup::Backoff,
            _ => Lookup::Miss,
        }
    }

    fn store_failure(&self, endpoint: String) {
        *self.cache_lock().write().unwrap_poison() = Some(CacheEntry {
            endpoint,
            fetched_at: Instant::now(),
            catalog: None,
        });
    }

    fn cache_lock(&self) -> &RwLock<Option<CacheEntry<T>>> {
        self.cache.get_or_init(|| RwLock::new(None))
    }

    async fn fetch_lock(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.fetch_lock
            .get_or_init(|| tokio::sync::Mutex::new(()))
            .lock()
            .await
    }

    #[cfg(test)]
    pub(crate) fn seed(&self, endpoint: &str, catalog: Option<Arc<T>>) {
        self.seed_at(endpoint, catalog, Instant::now());
    }

    #[cfg(test)]
    pub(crate) fn seed_at(&self, endpoint: &str, catalog: Option<Arc<T>>, fetched_at: Instant) {
        *self.cache_lock().write().unwrap_poison() = Some(CacheEntry {
            endpoint: endpoint.to_string(),
            fetched_at,
            catalog,
        });
    }

    #[cfg(test)]
    pub(crate) fn lookup_state(&self, endpoint: &str) -> LookupState {
        match self.lookup(endpoint) {
            Lookup::Fresh(_) => LookupState::Fresh,
            Lookup::Backoff => LookupState::Backoff,
            Lookup::Miss => LookupState::Miss,
        }
    }
}

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LookupState {
    Fresh,
    Backoff,
    Miss,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Debug, Default)]
    struct FakeCatalog;

    fn parse_fake(body: &Value) -> anyhow::Result<FakeCatalog> {
        if body.get("data").and_then(Value::as_array).is_none() {
            anyhow::bail!("missing data array");
        }
        Ok(FakeCatalog)
    }

    #[test]
    fn lookup_is_endpoint_keyed_with_negative_backoff() {
        let catalog = Catalog::new("/fake/models", "Fake catalog", parse_fake);
        let endpoint = "https://openrouter.ai/api/v1";
        let other = "https://other.example/api/v1";

        catalog.seed(endpoint, Some(Arc::new(FakeCatalog)));
        assert_eq!(catalog.lookup_state(endpoint), LookupState::Fresh);
        assert_eq!(catalog.lookup_state(other), LookupState::Miss);

        catalog.seed(endpoint, None);
        assert_eq!(catalog.lookup_state(endpoint), LookupState::Backoff);
        catalog.seed_at(
            endpoint,
            None,
            Instant::now()
                .checked_sub(CATALOG_RETRY_BACKOFF + Duration::from_secs(1))
                .expect("clock is past the backoff window"),
        );
        assert_eq!(catalog.lookup_state(endpoint), LookupState::Miss);
    }

    #[test]
    fn parse_envelope_rejects_missing_or_empty_data() {
        fn parse_id(entry: &Value) -> Option<(String, ())> {
            entry
                .get("id")
                .and_then(Value::as_str)
                .map(|id| (id.to_string(), ()))
        }

        let err = parse_envelope(&json!({}), "Image models catalog", parse_id).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Image models catalog response missing `data` array"
        );
        assert!(parse_envelope(&json!({"data": {}}), "Image models catalog", parse_id).is_err());

        let err =
            parse_envelope(&json!({"data": []}), "Video models catalog", parse_id).unwrap_err();
        assert_eq!(err.to_string(), "Video models catalog contained no models");
        assert!(
            parse_envelope(
                &json!({"data": [{"name": "x"}]}),
                "Video models catalog",
                parse_id
            )
            .is_err()
        );

        let models = parse_envelope(
            &json!({"data": [{"id": "m1"}, {"id": "m2"}]}),
            "Fake models catalog",
            parse_id,
        )
        .expect("parsed");
        assert_eq!(models.len(), 2);
    }
}
