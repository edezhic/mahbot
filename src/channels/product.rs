//! The product's answer to the channel interface: the services a channel is handed.
//!
//! [`contract`](crate::channels::contract) declares what a channel needs; this module is what the
//! product answers with. Nothing here is reachable from the channel side — a channel receives the
//! bundle at construction and never looks a service up itself — so a channel can move into a
//! package of its own without reaching back.
//!
//! The services are the product's own: the intake record over [`crate::intake_ledger`], staging and
//! the one containment rule over [`crate::staging`] and [`crate::tools::path`], outbound http over
//! [`crate::util::http`], and the channel's own configuration over [`crate::config`]. The relay is
//! the one the caller supplies, because it is a service of the product's own and which one answers
//! is the caller's business.
//!
//! Nothing here opens a store or reads the configuration: a handle resolves its target when it is
//! used, so the bundle can be built before the boot has anything to give.

use crate::channels::{
    BurstRecord, ChannelServices, ChannelSettings, GenerationKind, IntakeJournal, IntakeLedger,
    LocalRelay, OutboundHttp, Staging,
};
use crate::util::UnwrapPoison;
use async_trait::async_trait;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// The services the channel `channel` is handed: its intake record over the product's store, the
/// local relay `relay` answers for, staging, outbound http and its configuration.
#[must_use]
pub fn services(channel: &'static str, relay: Arc<dyn LocalRelay>) -> ChannelServices {
    services_over(channel, Arc::new(Ledger::Product), relay)
}

/// The same bundle over the intake record the caller supplies.
#[must_use]
pub(crate) fn services_over(
    channel: &'static str,
    intake: Arc<dyn IntakeLedger>,
    relay: Arc<dyn LocalRelay>,
) -> ChannelServices {
    ChannelServices::new(
        intake,
        relay,
        Arc::new(Files),
        Arc::new(Http::default()),
        Arc::new(Settings::new(channel)),
    )
}

/// The product's intake record over `store`: a check's own in a test.
#[cfg(test)]
#[must_use]
pub(crate) fn ledger(store: &crate::intake_ledger::IntakeLedgerStore) -> Arc<dyn IntakeLedger> {
    Arc::new(Ledger::Store(store.clone()))
}

/// The intake record.
enum Ledger {
    /// The product's own store, resolved when it is used: the bundle is built before the boot has
    /// opened anything, so it must not reach for the store at construction.
    Product,
    /// A store the caller brought.
    #[cfg(test)]
    Store(crate::intake_ledger::IntakeLedgerStore),
}

impl Ledger {
    fn store(&self) -> &crate::intake_ledger::IntakeLedgerStore {
        match self {
            Self::Product => crate::intake_ledger::store(),
            #[cfg(test)]
            Self::Store(store) => store,
        }
    }
}

#[async_trait]
impl IntakeLedger for Ledger {
    fn claim(
        &self,
        channel: &'static str,
        claim: Arc<str>,
        account_id: &str,
    ) -> Arc<dyn IntakeJournal> {
        Arc::new(Journal(crate::intake_ledger::Intake::new(
            self.store().clone(),
            channel,
            claim,
            account_id,
        )))
    }

    async fn age_out(&self, channel: &'static str) -> anyhow::Result<u64> {
        self.store().age_out(channel).await
    }
}

/// One run's handle onto the ledger: the product's own [`crate::intake_ledger::Intake`], under the
/// names the interface gives it.
struct Journal(crate::intake_ledger::Intake);

#[async_trait]
impl IntakeJournal for Journal {
    fn account_id(&self) -> &str {
        self.0.account_id.as_ref()
    }

    async fn hold(&self, updates: &[&serde_json::Value]) -> anyhow::Result<Vec<i64>> {
        self.0.hold(updates).await
    }

    async fn settle(&self, ids: &[i64]) -> bool {
        self.0.settle(ids).await
    }

    async fn settle_keeping_payload(&self, ids: &[i64]) -> bool {
        self.0.settle_keeping_payload(ids).await
    }

    async fn take_over(&self) -> anyhow::Result<Vec<serde_json::Value>> {
        self.0.take_over().await
    }

    async fn record_burst(&self, record: &BurstRecord) {
        self.0.record_burst(record).await;
    }
}

/// Staging, and the containment rule every channel applies.
struct Files;

/// The product's staging rule, for a check that parses a message without building a channel.
#[cfg(test)]
pub(crate) fn staging() -> &'static dyn Staging {
    &Files
}

impl Staging for Files {
    fn root(&self) -> PathBuf {
        crate::staging::root()
    }

    fn dir_name(&self, scope: &str, id: i64) -> String {
        crate::staging::dir_name(scope, id)
    }

    fn contains(&self, path: &Path, roots: &[PathBuf]) -> bool {
        crate::tools::path::is_path_under_roots(path, roots)
    }
}

/// The product's outbound http. A client is memoised on the bound it was built for, so a listener
/// rebuilt on a credential change shares the pools the first one opened.
#[derive(Default)]
struct Http(std::sync::Mutex<std::collections::HashMap<(Duration, bool), reqwest::Client>>);

impl Http {
    fn client_for(&self, bound: Duration, no_redirects: bool) -> reqwest::Client {
        self.0
            .lock()
            .unwrap_poison()
            .entry((bound, no_redirects))
            .or_insert_with(|| {
                if no_redirects {
                    crate::util::http::build_no_redirect_http_client(bound)
                } else {
                    crate::util::http::build_http_client(bound)
                }
            })
            .clone()
    }
}

#[async_trait]
impl OutboundHttp for Http {
    fn client(&self, bound: Duration) -> reqwest::Client {
        self.client_for(bound, false)
    }

    fn client_without_redirects(&self, bound: Duration) -> reqwest::Client {
        self.client_for(bound, true)
    }

    async fn get_guarded(
        &self,
        client: &reqwest::Client,
        url: &str,
    ) -> anyhow::Result<reqwest::Response> {
        crate::util::http::get_guarded(client, url).await
    }

    async fn error_body(&self, response: reqwest::Response, context: &str) -> String {
        crate::util::http::read_error_body(response, context).await
    }
}

/// The product's configuration for one channel. The product serves one channel today; a channel
/// this bundle does not serve reads no credential rather than another channel's.
pub(crate) struct Settings(&'static str);

impl Settings {
    pub(crate) const fn new(channel: &'static str) -> Self {
        Self(channel)
    }
}

impl ChannelSettings for Settings {
    fn credential(&self) -> Option<String> {
        if self.0 == crate::channels::telegram::NAME {
            crate::config::CONFIG.telegram_bot_token()
        } else {
            None
        }
    }

    fn media_models(&self, kind: GenerationKind) -> Vec<String> {
        match kind {
            GenerationKind::Image => crate::config::CONFIG.image_gen_models(),
            GenerationKind::Video => crate::config::CONFIG.video_models(),
        }
    }
}
