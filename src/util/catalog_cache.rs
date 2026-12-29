//! Single-flight, keyed, TTL-cached fetch for the OpenRouter model catalogs and per-model endpoint
//! lists, so their cache/backoff behavior cannot drift.
//!
//! A failed fetch — timeout included — is a negative cache for [`CATALOG_RETRY_BACKOFF`] and
//! degrades to fail-open: [`Catalog::get`] returns `None`. Only a membership miss forces a refresh
//! ([`Catalog::refresh_for_miss`]), bounded by the same backoff since the entry's last fetch so a
//! just-fetched snapshot stands.

use crate::util::UnwrapPoison;
use serde_json::Value;
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// How long a fetched catalog is considered fresh.
const CATALOG_TTL: Duration = Duration::from_hours(24);

/// Backoff before retrying a failed fetch (negative cache) and the miss-refresh cooldown.
const CATALOG_RETRY_BACKOFF: Duration = Duration::from_mins(1);

/// Bounds a single fetch so a hung provider never stalls a caller; a timeout counts as a failure,
/// so the backoff applies. It is also a fail-open cutoff for slow-but-working providers.
const CATALOG_FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Small bound on cached keys per catalog; the model set is tiny, so oldest-entry eviction is
/// enough.
const MAX_CACHED_ENTRIES: usize = 64;

/// A single fetch: URL → response body; a fn pointer keeps `Catalog` const-constructible.
pub(crate) type FetchFuture = Pin<Box<dyn Future<Output = anyhow::Result<Value>> + Send>>;
pub(crate) type FetchFn = fn(url: &str, label: &str) -> FetchFuture;

/// Builds the fetch URL from a cache key (an endpoint base or a model id).
pub(crate) type ResolveUrlFn = fn(key: &str) -> anyhow::Result<String>;

fn fetch_from_provider(url: &str, label: &str) -> FetchFuture {
    let url = url.to_string();
    let label = label.to_string();
    Box::pin(async move { crate::util::http::get_json_from_provider(&url, &label).await })
}

/// Public catalogues (per-model endpoints) need no provider key.
fn fetch_from_public(url: &str, label: &str) -> FetchFuture {
    let url = url.to_string();
    let label = label.to_string();
    Box::pin(async move { crate::util::http::get_json_public(&url, &label).await })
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

enum UrlBuilder {
    /// Append a static path to the normalized endpoint key.
    Path(&'static str),
    /// Build the URL from the key itself.
    Custom(ResolveUrlFn),
}

struct CacheEntry<T> {
    key: String,
    fetched_at: Instant,
    catalog: Option<Arc<T>>,
}

enum Lookup<T> {
    Fresh(Arc<T>),
    Backoff,
    Miss,
}

/// A keyed catalogue with a single-flight fetch and negative backoff.
pub(crate) struct Catalog<T> {
    url: UrlBuilder,
    label: &'static str,
    parse: fn(&Value) -> anyhow::Result<T>,
    fetch: FetchFn,
    cache: RwLock<Vec<CacheEntry<T>>>,
    /// Serializes fetches — one network call however many callers arrive at once.
    fetch_lock: tokio::sync::Mutex<()>,
}

impl<T> Catalog<T> {
    pub(crate) const fn new(
        path: &'static str,
        label: &'static str,
        parse: fn(&Value) -> anyhow::Result<T>,
    ) -> Self {
        Self {
            url: UrlBuilder::Path(path),
            label,
            parse,
            fetch: fetch_from_provider,
            cache: RwLock::new(Vec::new()),
            fetch_lock: tokio::sync::Mutex::const_new(()),
        }
    }

    /// A public catalogue keyed by an arbitrary id, fetched without a provider key.
    pub(crate) const fn new_public(
        label: &'static str,
        parse: fn(&Value) -> anyhow::Result<T>,
        resolve_url: ResolveUrlFn,
    ) -> Self {
        Self {
            url: UrlBuilder::Custom(resolve_url),
            label,
            parse,
            fetch: fetch_from_public,
            cache: RwLock::new(Vec::new()),
            fetch_lock: tokio::sync::Mutex::const_new(()),
        }
    }

    /// Test-only: a scripted fetch transport.
    #[cfg(test)]
    pub(crate) const fn with_fetch(mut self, fetch: FetchFn) -> Self {
        self.fetch = fetch;
        self
    }

    /// The cached catalog for `key` if fresh, else fetch it (single-flight); `None` (fail-open)
    /// when unavailable.
    pub(crate) async fn get(&self, key: &str) -> Option<Arc<T>> {
        let url = self.resolve(key)?;
        match self.lookup(&url) {
            Lookup::Fresh(catalog) => return Some(catalog),
            Lookup::Backoff => return None,
            Lookup::Miss => {}
        }
        let _guard = self.fetch_lock.lock().await;
        match self.lookup(&url) {
            Lookup::Fresh(catalog) => return Some(catalog),
            Lookup::Backoff => return None,
            Lookup::Miss => {}
        }
        self.fetch_and_store(url).await
    }

    /// Forced refresh for a membership miss: the snapshot may predate the resource's current
    /// listing. Bypasses the TTL but is bounded by [`CATALOG_RETRY_BACKOFF`] since the entry's last
    /// fetch — a just-fetched snapshot stands, so a cold-cache miss never fetches twice. Inside the
    /// window the last snapshot stands; `None` when unavailable — never reject on stale.
    pub(crate) async fn refresh_for_miss(&self, key: &str) -> Option<Arc<T>> {
        let url = self.resolve(key)?;
        let _guard = self.fetch_lock.lock().await;
        if self.refresh_in_cooldown(&url) {
            return match self.lookup(&url) {
                Lookup::Fresh(catalog) => Some(catalog),
                _ => None,
            };
        }
        self.fetch_and_store(url).await
    }

    fn resolve(&self, key: &str) -> Option<String> {
        match &self.url {
            UrlBuilder::Path(path) => Some(format!(
                "{}{}",
                crate::providers::ensure_base_url(key),
                path
            )),
            UrlBuilder::Custom(build) => match build(key) {
                Ok(url) => Some(url),
                Err(e) => {
                    tracing::warn!(
                        catalog = self.label,
                        key,
                        error = %e,
                        "Invalid catalogue key"
                    );
                    None
                }
            },
        }
    }

    /// Fetch `url` (bypassing the cache check) and store the outcome: catalog or negative cache.
    async fn fetch_and_store(&self, url: String) -> Option<Arc<T>> {
        let fetched =
            tokio::time::timeout(CATALOG_FETCH_TIMEOUT, (self.fetch)(&url, self.label)).await;
        match fetched {
            Err(_) => {
                tracing::warn!(
                    catalog = self.label,
                    "Timed out fetching catalog — proceeding without capability data"
                );
            }
            Ok(Ok(body)) => match (self.parse)(&body) {
                Ok(catalog) => {
                    let catalog = Arc::new(catalog);
                    self.store(url, Some(catalog.clone()), Instant::now());
                    return Some(catalog);
                }
                Err(e) => {
                    tracing::warn!(catalog = self.label, error = %e, "Failed to parse catalog — proceeding without capability data");
                }
            },
            Ok(Err(e)) => {
                tracing::warn!(catalog = self.label, error = %e, "Failed to fetch catalog — proceeding without capability data");
            }
        }
        self.store(url, None, Instant::now());
        None
    }

    fn refresh_in_cooldown(&self, url: &str) -> bool {
        self.cache
            .read()
            .unwrap_poison()
            .iter()
            .find(|entry| entry.key == url)
            .is_some_and(|entry| entry.fetched_at.elapsed() < CATALOG_RETRY_BACKOFF)
    }

    fn lookup(&self, url: &str) -> Lookup<T> {
        let guard = self.cache.read().unwrap_poison();
        let Some(entry) = guard.iter().find(|entry| entry.key == url) else {
            return Lookup::Miss;
        };
        match &entry.catalog {
            Some(catalog) if entry.fetched_at.elapsed() < CATALOG_TTL => {
                Lookup::Fresh(catalog.clone())
            }
            None if entry.fetched_at.elapsed() < CATALOG_RETRY_BACKOFF => Lookup::Backoff,
            _ => Lookup::Miss,
        }
    }

    fn store(&self, url: String, catalog: Option<Arc<T>>, fetched_at: Instant) {
        let mut guard = self.cache.write().unwrap_poison();
        if let Some(entry) = guard.iter_mut().find(|entry| entry.key == url) {
            entry.fetched_at = fetched_at;
            entry.catalog = catalog;
            return;
        }
        if guard.len() >= MAX_CACHED_ENTRIES
            && let Some(oldest) = guard
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.fetched_at)
                .map(|(index, _)| index)
        {
            guard.remove(oldest);
        }
        guard.push(CacheEntry {
            key: url,
            fetched_at,
            catalog,
        });
    }

    #[cfg(test)]
    pub(crate) fn seed(&self, key: &str, catalog: Option<Arc<T>>) {
        self.seed_at(key, catalog, Instant::now());
    }

    #[cfg(test)]
    pub(crate) fn seed_at(&self, key: &str, catalog: Option<Arc<T>>, fetched_at: Instant) {
        if let Some(url) = self.resolve(key) {
            self.store(url, catalog, fetched_at);
        }
    }

    #[cfg(test)]
    pub(crate) fn cached_len(&self) -> usize {
        self.cache.read().unwrap_poison().len()
    }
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
    fn lookup_is_keyed_with_negative_backoff() {
        let catalog = Catalog::new("/fake/models", "Fake catalog", parse_fake);
        let endpoint = "https://openrouter.ai/api/v1";
        let other = "https://other.example/api/v1";
        let url = catalog.resolve(endpoint).expect("url");
        let other_url = catalog.resolve(other).expect("url");

        catalog.seed(endpoint, Some(Arc::new(FakeCatalog)));
        assert!(matches!(catalog.lookup(&url), Lookup::Fresh(_)));
        assert!(matches!(catalog.lookup(&other_url), Lookup::Miss));

        catalog.seed(endpoint, None);
        assert!(matches!(catalog.lookup(&url), Lookup::Backoff));
        catalog.seed_at(
            endpoint,
            None,
            Instant::now()
                .checked_sub(CATALOG_RETRY_BACKOFF + Duration::from_secs(1))
                .expect("clock is past the backoff window"),
        );
        assert!(matches!(catalog.lookup(&url), Lookup::Miss));
    }

    #[test]
    fn cache_evicts_beyond_the_entry_cap() {
        let catalog = Catalog::new("/fake/models", "Fake catalog", parse_fake);
        for index in 0..=MAX_CACHED_ENTRIES {
            catalog.seed(
                &format!("https://example.test/{index}"),
                Some(Arc::new(FakeCatalog)),
            );
        }
        assert_eq!(catalog.cached_len(), MAX_CACHED_ENTRIES);
        let newest = format!("https://example.test/{MAX_CACHED_ENTRIES}");
        let url = catalog.resolve(&newest).expect("url");
        assert!(matches!(catalog.lookup(&url), Lookup::Fresh(_)));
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
