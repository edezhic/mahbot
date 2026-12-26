//! The product's answer to the channel interface: the services a channel is handed.
//!
//! [`contract`](crate::channels::contract) declares what a channel needs; this is what the product
//! answers with. Nothing here is reachable from the channel side, so a channel can move into a
//! package of its own without reaching back.
//!
//! The services are the product's own: intake, staging, http, configuration, users, control-plane,
//! delivery and wind-down; the relay is the caller's to supply.
//!
//! Nothing here opens a store or reads the configuration: a handle resolves its target when used,
//! so the bundle can be built before the boot has anything to give.

use crate::channels::{
    Accounts, BurstRecord, ChannelCredential, ChannelMessage, ChannelServices, ErrorsListing,
    IntakeJournal, IntakeLedger, LocalRelay, MenuCommand, Operations, Outbound, OutboundHttp,
    SendMessage, SenderIdentity, Staging, WindDown,
};
use crate::util::{RECORDED_PATH_MAX_CHARS, UnwrapPoison, truncate};
use async_trait::async_trait;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// The services a channel is handed, with `relay` answering locally.
#[must_use]
pub(crate) fn services(channel: &'static str, relay: Arc<dyn LocalRelay>) -> ChannelServices {
    services_over(channel, Arc::new(Ledger::Product), relay)
}

/// The same bundle over the caller's intake record.
#[must_use]
pub(crate) fn services_over(
    channel: &'static str,
    intake: Arc<dyn IntakeLedger>,
    relay: Arc<dyn LocalRelay>,
) -> ChannelServices {
    ChannelServices {
        intake,
        relay,
        staging: Arc::new(Files),
        http: Arc::new(Http::default()),
        credential: Arc::new(Credential::new(channel)),
        accounts: Arc::new(ProductAccounts),
        operations: Arc::new(ProductOperations),
        outbound: Arc::new(ProductOutbound),
        wind_down: Arc::new(ProductWindDown),
    }
}

/// The intake record over a test's own store.
#[cfg(test)]
#[must_use]
pub(crate) fn ledger(store: &crate::intake_ledger::IntakeLedgerStore) -> Arc<dyn IntakeLedger> {
    Arc::new(Ledger::Store(store.clone()))
}

enum Ledger {
    /// Resolved when used, since the bundle is built before boot opens anything.
    Product,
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

    fn new_claim(&self) -> String {
        format!("run-{}", crate::generate_id())
    }
}

/// One run's handle onto the ledger.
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

/// Staging and its containment rule.
struct Files;

/// The product's control-plane answers.
#[cfg(test)]
pub(crate) fn operations() -> &'static dyn Operations {
    static OPERATIONS: ProductOperations = ProductOperations;
    &OPERATIONS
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

/// Outbound http; a client is memoised per (bound, redirect policy).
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

/// A channel's stored credential.
pub(crate) struct Credential(&'static str);

impl Credential {
    pub(crate) const fn new(channel: &'static str) -> Self {
        Self(channel)
    }
}

impl ChannelCredential for Credential {
    fn value(&self) -> Option<String> {
        crate::channels::stored_credential(self.0)
    }
}

/// Who a sender is.
struct ProductAccounts;

#[async_trait]
impl Accounts for ProductAccounts {
    async fn resolve_sender(
        &self,
        channel: &str,
        sender: &SenderIdentity,
        address: &str,
    ) -> anyhow::Result<Option<String>> {
        crate::users::resolve_sender(channel, sender, address).await
    }

    async fn resolve_address(&self, channel: &str, address: &str) -> Option<String> {
        crate::users::resolve_user_by_reply_target(channel, address).await
    }

    async fn command_menu(&self, user_name: &str) -> Vec<MenuCommand> {
        if !crate::users::is_admin(user_name).await {
            return Vec::new();
        }
        let mut menu = vec![MenuCommand::Board, MenuCommand::Archive];
        // `/update` is global, offered only when the shared cache confirms one.
        if crate::self_update::should_show_update(crate::self_update::update_availability()) {
            menu.push(MenuCommand::Update);
        }
        menu.push(MenuCommand::Agents);
        menu
    }

    async fn known_addresses(&self, channel: &str) -> Vec<String> {
        crate::users::list_reply_targets(channel).await
    }
}

/// The control plane's answers.
struct ProductOperations;

/// How many entries `/errors` replies with.
const ERRORS_REPLY_LIMIT: usize = 3;

#[async_trait]
impl Operations for ProductOperations {
    async fn board_listing(&self, user_name: &str) -> String {
        if !crate::users::is_admin(user_name).await {
            return crate::self_update::ADMIN_ONLY_CMD_MSG.to_string();
        }
        match crate::pipeline::board::store()
            .list_all_tickets(None, None)
            .await
        {
            Ok(tickets) => {
                let ordered = crate::pipeline::board::BoardStore::board_display_order(&tickets);
                let wip_stats = crate::pipeline::board::wip_workspace_stats(&ordered).await;
                crate::pipeline::board::board_listing_text(&ordered, &wip_stats)
            }
            Err(e) => format!("Failed to load the board: {e}"),
        }
    }

    async fn agents_listing(&self, user_name: &str) -> String {
        let is_admin = crate::users::is_admin(user_name).await;
        match crate::tools::AgentsTool::telegram_listing_for_account(user_name, is_admin).await {
            Ok(listing) => listing,
            Err(e) => format!("Failed to load the active agents: {e}"),
        }
    }

    async fn errors_listing(&self, user_name: &str) -> ErrorsListing {
        if !crate::users::is_admin(user_name).await {
            return ErrorsListing::Notice(crate::self_update::ADMIN_ONLY_CMD_MSG.to_string());
        }
        let Some(store) = crate::telemetry::log_store() else {
            return ErrorsListing::Notice(
                "Failed to load the errors: the logs store is not open.".to_string(),
            );
        };
        let query = crate::logs::LogQuery {
            level: Some(crate::logs::ISSUES_LEVEL_FILTER.to_string()),
            limit: Some(ERRORS_REPLY_LIMIT),
            ..crate::logs::LogQuery::default()
        };
        match store.query(&query).await {
            Ok((entries, _)) if entries.is_empty() => {
                ErrorsListing::Notice("No errors or warnings.".to_string())
            }
            Ok((entries, _)) => ErrorsListing::Entries(
                entries
                    .iter()
                    .map(crate::logs::LogEntry::format_full)
                    .collect(),
            ),
            Err(e) => ErrorsListing::Notice(format!("Failed to load the errors: {e}")),
        }
    }

    async fn archive(&self, user_name: &str, command: &str, stray: bool) -> String {
        if !crate::users::is_admin(user_name).await {
            return crate::self_update::ADMIN_ONLY_CMD_MSG.to_string();
        }
        // `/archive foo` has no target, so the refusal says so in the spelling typed.
        if stray {
            return crate::pipeline::board::archive_stray_refusal(command);
        }
        crate::pipeline::board::archive_reply(
            crate::pipeline::board::store()
                .archive_all_done_and_cancelled()
                .await,
        )
    }

    async fn clear_session(&self, message: &ChannelMessage) {
        let reply = match crate::session::clear_session(&message.user_name).await {
            Ok(reply) => reply,
            Err(e) => {
                tracing::warn!(user = %message.user_name, error = %e, "/clear failed — session kept");
                format!("Failed to clear the session: {e:#}")
            }
        };
        if let Err(e) =
            crate::channels::send_text(&message.channel, &message.reply_target, reply).await
        {
            tracing::warn!(user = %message.user_name, error = %e, "/clear reply could not be sent");
        }
    }

    fn unreadable_notice(&self) -> &'static str {
        crate::session::unreadable::NOTICE
    }

    async fn note_unreadable(&self, user_name: &str, kind: &'static str) {
        if let Ok(conv) = crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(user_name),
        )
        .await
        {
            crate::session::unreadable::record(&conv.id, user_name, kind);
        }
    }

    async fn request_update(&self, message: &ChannelMessage) {
        crate::self_update::handle_update_command(message).await;
    }

    fn record_refused_marker(&self, written: &str, reason: &str, path: &Path, roots: &[PathBuf]) {
        crate::logs::record_warn_row(
            MARKER_ISSUE_TARGET,
            MARKER_REFUSED_MESSAGE,
            serde_json::json!({ "path": written, "reason": reason }),
            &workspace_of(path, roots),
        );
    }

    fn record_repaired_marker(&self, written: &str, repaired: &Path, roots: &[PathBuf]) {
        crate::logs::record_warn_row(
            MARKER_ISSUE_TARGET,
            MARKER_REPAIRED_MESSAGE,
            serde_json::json!({
                "path": written,
                "repaired_to": truncate(
                    &repaired.to_string_lossy(),
                    RECORDED_PATH_MAX_CHARS,
                ),
            }),
            &workspace_of(repaired, roots),
        );
    }
}

/// The Issues-view record a refused media marker leaves.
const MARKER_REFUSED_MESSAGE: &str = "a media marker was refused";
/// The record a directory repair's delivery leaves.
const MARKER_REPAIRED_MESSAGE: &str = "a media marker's directory was repaired";
/// What `target` names: the reporting surface.
const MARKER_ISSUE_TARGET: &str = "media-marker";

/// The workspace holding `path`, or empty when no root does: a relative target resolves against the
/// first root that has it, and the path is normalised first so `..` cannot smuggle it in.
fn workspace_of(path: &Path, roots: &[PathBuf]) -> String {
    let normalized = crate::tools::path::normalize_path(path);
    roots
        .iter()
        .find(|root| crate::util::is_within(&normalized, root))
        .map(|root| root.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Delivering on the channels the product has registered.
struct ProductOutbound;

#[async_trait]
impl Outbound for ProductOutbound {
    async fn send(&self, channel: &str, message: &SendMessage) -> anyhow::Result<()> {
        crate::channels::send_message(channel, message).await
    }

    async fn reply(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()> {
        crate::channels::reply_to(message, content).await
    }

    async fn reply_literal(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()> {
        crate::channels::reply_to_literal(message, content).await
    }

    async fn reply_code_blocks(
        &self,
        message: &ChannelMessage,
        blocks: &[String],
    ) -> anyhow::Result<()> {
        crate::channels::reply_to_code_blocks(message, blocks).await
    }
}

/// The product's wind-down.
struct ProductWindDown;

#[async_trait]
impl WindDown for ProductWindDown {
    fn is_draining(&self) -> bool {
        crate::shutdown::is_draining()
    }

    fn is_aborting(&self) -> bool {
        crate::shutdown::aborting()
    }

    async fn draining(&self) {
        crate::shutdown::drain_wait().await;
    }

    async fn stopped(&self) {
        crate::shutdown::shutdown_token().cancelled().await;
    }

    async fn pause(&self, duration: Duration) {
        let _ = crate::shutdown::sleep_or_shutdown_or_drain(duration).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The admin gate answers before anything is read: a non-admin gets none of the admin commands.
    #[tokio::test]
    async fn a_non_admin_is_refused_every_admin_command() {
        for answer in [
            ProductOperations.board_listing("guest").await,
            ProductOperations.archive("guest", "/archive", false).await,
            ProductOperations.archive("guest", "/Archive", true).await,
        ] {
            assert_eq!(answer, crate::self_update::ADMIN_ONLY_CMD_MSG);
        }
        assert_eq!(
            ProductOperations.errors_listing("guest").await,
            ErrorsListing::Notice(crate::self_update::ADMIN_ONLY_CMD_MSG.to_string())
        );
    }

    /// `/errors` answers with the three newest ERROR/WARN rows in full, newest recorded first; an
    /// empty store answers plainly, and a missing store is a failure, never "no errors".
    #[tokio::test]
    #[serial_test::serial(log_surface)] // the log store seam is process-global
    async fn errors_listing_shows_the_three_newest_issues_in_full() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;

        let (log_store, _log_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(log_store.clone());

        assert_eq!(
            ProductOperations.errors_listing(admin).await,
            ErrorsListing::Notice("No errors or warnings.".to_string())
        );

        let entry = |level: &str, message: &str, timestamp: &str| crate::logs::LogEntry {
            timestamp: timestamp.to_string(),
            level: level.to_string(),
            target: "test".to_string(),
            message: message.to_string(),
            ..crate::logs::LogEntry::default()
        };
        // Deliberately out of timestamp order: the store's recording order decides.
        log_store
            .insert_batch(&[
                entry("ERROR", "first recorded", "2026-01-01T03:00:00Z"),
                entry("INFO", "not an issue", "2026-01-01T06:00:00Z"),
                entry("WARN", "second recorded", "2026-01-01T02:00:00Z"),
                entry("ERROR", "third recorded", "2026-01-01T01:00:00Z"),
                entry("WARN", "fourth recorded", "2026-01-01T04:00:00Z"),
            ])
            .await
            .unwrap();

        let ErrorsListing::Entries(blocks) = ProductOperations.errors_listing(admin).await else {
            panic!("the listing must carry the entries as separate blocks");
        };
        assert_eq!(blocks.len(), 3, "{blocks:?}");
        assert!(
            blocks[0].starts_with("2026-01-01T04:00:00Z  WARN\ntarget: test\n\nfourth recorded"),
            "{blocks:?}"
        );
        assert!(blocks[1].contains("third recorded"), "{blocks:?}");
        assert!(blocks[2].contains("second recorded"), "{blocks:?}");
        assert!(
            blocks
                .iter()
                .all(|block| !block.contains("first recorded") && !block.contains("not an issue"))
        );
    }

    /// With no logs store open the reply is a plain failure, never "no errors".
    #[tokio::test]
    #[serial_test::serial(log_surface)]
    async fn errors_listing_without_a_log_store_reports_failure() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let ErrorsListing::Notice(answer) = ProductOperations
            .errors_listing(crate::users::ADMIN_USER_NAME)
            .await
        else {
            panic!("a failure is a plain notice");
        };
        assert!(answer.starts_with("Failed to load the errors:"), "{answer}");
    }

    /// The menu offers only admin commands: a guest gets none, and the admin gets `/board`,
    /// `/archive`, `/update` when one is available, and `/agents` — never a model picker or
    /// `/clear`.
    #[tokio::test]
    async fn the_menu_offers_only_admin_commands() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        crate::users::store()
            .add_user("menu_guest")
            .await
            .expect("the guest account is seeded");

        assert!(
            ProductAccounts.command_menu("menu_guest").await.is_empty(),
            "a guest is offered no menu"
        );

        let mut expected = vec![MenuCommand::Board, MenuCommand::Archive];
        if crate::self_update::should_show_update(crate::self_update::update_availability()) {
            expected.push(MenuCommand::Update);
        }
        expected.push(MenuCommand::Agents);
        assert_eq!(
            ProductAccounts
                .command_menu(crate::users::ADMIN_USER_NAME)
                .await,
            expected,
            "the admin menu is exactly the all-workspace commands followed by /agents"
        );
    }

    /// `/agents` answers with the Telegram listing scoped to the caller's account: the admin sees
    /// every active agent, a guest only its own. Rows carry no internal ids.
    #[tokio::test]
    async fn agents_listing_is_scoped_to_the_callers_account() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let admin = crate::users::ADMIN_USER_NAME;
        let guest = "agents_scope_guest";
        let other = "agents_scope_other";
        crate::users::store()
            .add_user(guest)
            .await
            .expect("the guest account");
        crate::users::store()
            .add_user(other)
            .await
            .expect("the other account");

        let guest_ws = crate::workspace::test_ws_named("ws_agents_guest", "ws_agents_guest");
        let other_ws = crate::workspace::test_ws_named("ws_agents_other", "ws_agents_other");
        let guest_agent = crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(guest),
        )
        .await
        .expect("the guest's assistant conversation")
        .id;
        let other_agent = crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(other),
        )
        .await
        .expect("the other account's assistant conversation")
        .id;
        let _guest_run = crate::util::test::RunningAgent::register(
            &guest_agent,
            crate::Role::Assistant,
            &guest_ws,
            crate::work_unit::WorkUnit::Turn,
        );
        let _other_run = crate::util::test::RunningAgent::register(
            &other_agent,
            crate::Role::Assistant,
            &other_ws,
            crate::work_unit::WorkUnit::Turn,
        );
        // A live turn's visibility comes from its rows: one running row addressed to each assistant
        // conversation, sent by that account.
        let conn = &crate::session::store().conn;
        let mut row_ids = Vec::new();
        for (account, conv_id, ws_name) in [
            (guest, guest_agent.as_str(), guest_ws.name.as_str()),
            (other, other_agent.as_str(), other_ws.name.as_str()),
        ] {
            let msg = crate::agent_messages::NewMessage::new(
                conv_id,
                crate::agent_messages::user_sender(account),
                "work",
            )
            .request(true)
            .workspace(ws_name)
            .account(account);
            let id = crate::db::write_tx(conn, move |tx| {
                let msg = msg.clone();
                Box::pin(async move { crate::agent_messages::insert_tx(tx, &msg).await })
            })
            .await
            .expect("insert the live row")
            .expect("row id");
            conn.execute(
                "UPDATE messages SET status = 'running' WHERE id = ?1",
                crate::db::params![id],
            )
            .await
            .expect("mark the row running");
            row_ids.push(id);
        }
        let admin_list = ProductOperations.agents_listing(admin).await;
        for expected in ["ws_agents_guest", "ws_agents_other"] {
            assert!(
                admin_list.contains(expected),
                "the admin sees every account's work: {admin_list}"
            );
        }
        for hidden in [&guest_agent, &other_agent] {
            assert!(
                !admin_list.contains(hidden.as_str()),
                "the Telegram reply carries no internal id: {admin_list}"
            );
        }

        let guest_list = ProductOperations.agents_listing(guest).await;
        assert!(
            guest_list.contains("ws_agents_guest"),
            "the guest sees its own work: {guest_list}"
        );
        assert!(
            !guest_list.contains("ws_agents_other"),
            "another account's work must not appear: {guest_list}"
        );
        for id in row_ids {
            conn.execute("DELETE FROM messages WHERE id = ?1", crate::db::params![id])
                .await
                .expect("clean up the live row");
        }
    }
}
