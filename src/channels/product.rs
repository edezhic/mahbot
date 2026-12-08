//! The product's answer to the channel interface: the services a channel is handed.
//!
//! [`contract`](crate::channels::contract) declares what a channel needs; this module is what the
//! product answers with. Nothing here is reachable from the channel side — a channel receives the
//! bundle at construction and never looks a service up itself — so a channel can move into a
//! package of its own without reaching back.
//!
//! The services are the product's own: the intake record over [`crate::intake_ledger`], staging and
//! the one containment rule over [`crate::staging`] and [`crate::tools::path`], outbound http over
//! [`crate::util::http`], the channel's own configuration over [`crate::config`], who a sender is
//! over [`crate::users`], the control-plane answers over the board, sessions, the update flow and
//! the Issues view, delivery over [`crate::channels`]' own middle, and the wind-down over
//! [`crate::shutdown`]. The relay is the one the caller supplies, because it is a service of the
//! product's own and which one answers is the caller's business.
//!
//! Nothing here opens a store or reads the configuration: a handle resolves its target when it is
//! used, so the bundle can be built before the boot has anything to give.

use crate::channels::{
    Accounts, BurstRecord, ChannelCredential, ChannelMessage, ChannelServices, GenerationKind,
    IntakeJournal, IntakeLedger, LocalRelay, MenuCommand, MessageOrigin, Operations, Outbound,
    OutboundHttp, SendMessage, SenderIdentity, Staging, WindDown,
};
use crate::tools::active_models::ModelKind;
use crate::tools::custom::AccountTools;
use crate::util::{RECORDED_PATH_MAX_CHARS, UnwrapPoison, truncate};
use async_trait::async_trait;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// The services the channel `channel` is handed: its intake record over the product's store, the
/// local relay `relay` answers for, staging, outbound http, its configuration, who a sender is, the
/// control-plane answers, delivery and the wind-down.
#[must_use]
pub(crate) fn services(channel: &'static str, relay: Arc<dyn LocalRelay>) -> ChannelServices {
    services_over(channel, Arc::new(Ledger::Product), relay)
}

/// The same bundle over the intake record the caller supplies.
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

    fn new_claim(&self) -> String {
        format!("run-{}", crate::generate_id())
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

/// The product's control-plane answers, for a check that parses a message without a channel.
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

/// The credential of one channel, as the product stores it: the value the claim that channel
/// installed at boot names, so this needs no idea which channel that is or which key it owns.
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

/// Who a sender is, as the product decides it.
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
        let account = AccountTools::of(user_name).await;
        let mut menu = Vec::new();
        if account.is_admin() {
            menu.push(MenuCommand::Board);
            menu.push(MenuCommand::Archive);
            // `/update` is global (the single admin) and offered only when the shared availability
            // cache confirms an update — always for a copy built from sources.
            if crate::self_update::should_show_update(crate::self_update::update_availability()) {
                menu.push(MenuCommand::Update);
            }
        }
        // A picker follows its tool: an account without the grant is not offered a choice it
        // cannot act on.
        if account.holds(media_tool(GenerationKind::Image)) {
            menu.push(MenuCommand::ImageModels);
        }
        if account.holds(media_tool(GenerationKind::Video)) {
            menu.push(MenuCommand::VideoModels);
        }
        menu.push(MenuCommand::Clear);
        menu
    }
}

/// The built-in tool a model picker picks for.
fn media_tool(kind: GenerationKind) -> &'static str {
    match kind {
        GenerationKind::Image => ModelKind::Image.tool(),
        GenerationKind::Video => ModelKind::Video.tool(),
    }
}

/// The refusal when `user_name` may not pick a model of `kind`, or `None` when they may — the same
/// grant the agent's catalogue and its model block read, for the command and its buttons alike.
async fn media_pick_refusal(user_name: &str, kind: GenerationKind) -> Option<String> {
    let account = AccountTools::of(user_name).await;
    let capability = match kind {
        GenerationKind::Image => "image generation",
        GenerationKind::Video => "video generation",
    };
    (!account.holds(media_tool(kind)))
        .then(|| format!("This command needs {capability}, which is not granted to your account."))
}

/// The product's answers to the channel's control plane.
struct ProductOperations;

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
                crate::pipeline::board::board_listing_text(&ordered)
            }
            Err(e) => format!("Failed to load the board: {e}"),
        }
    }

    async fn archive(&self, user_name: &str, command: &str, stray: bool) -> String {
        if !crate::users::is_admin(user_name).await {
            return crate::self_update::ADMIN_ONLY_CMD_MSG.to_string();
        }
        // `/archive foo` used to be read as a workspace-scoped archive with a stray argument. The
        // command has no target at all, so the refusal says so — in the spelling it was typed.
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
        let (role, workspace) = crate::users::resolve_session_target(&message.user_name).await;
        let reply = match crate::session::clear_session(
            &message.user_name,
            role.as_str(),
            &workspace.name,
        )
        .await
        {
            Ok(reply) => reply,
            Err(e) => {
                tracing::warn!(user = %message.user_name, error = %e, "/clear failed — session kept");
                format!("Failed to clear the session: {e:#}")
            }
        };
        crate::agent::message_router::deliver_unregistered_user_response(
            &reply,
            &crate::agent::message_router::AgentJob {
                content: reply.clone(),
                workspace_name: workspace.name,
                user_name: message.user_name.clone(),
                channel: message.channel.clone(),
                kind: crate::agent::message_router::MessageKind::UserMessage,
                role,
                reply_target: Some(message.reply_target.clone()),
                pending_job_id: None,
                pause_notice_id: None,
                originating_workspace: None,
                custom_role: None,
                reply_to_custom: None,
                urgent: false,
                extract: None,
                suppressed: false,
            },
            &role,
            &[],
        )
        .await;
    }

    fn unreadable_notice(&self) -> &'static str {
        crate::session::unreadable::NOTICE
    }

    async fn note_unreadable(&self, user_name: &str, kind: &'static str) {
        let (role, workspace) = crate::users::resolve_session_target(user_name).await;
        let agent_id =
            crate::agent::message_router::user_message_agent_id(user_name, role, &workspace.name);
        crate::session::unreadable::record(&agent_id, user_name, kind);
    }

    async fn request_update(&self, message: &ChannelMessage) {
        crate::self_update::handle_update_command(message).await;
    }

    fn media_models(&self, kind: GenerationKind) -> Vec<String> {
        match kind {
            GenerationKind::Image => crate::config::CONFIG.image_gen_models(),
            GenerationKind::Video => crate::config::CONFIG.video_models(),
        }
    }

    async fn active_media_model(&self, user_name: &str, kind: GenerationKind) -> String {
        match kind {
            GenerationKind::Image => crate::users::resolve_image_gen_model(user_name).await,
            GenerationKind::Video => crate::users::resolve_video_model(user_name).await,
        }
    }

    async fn media_model_refusal(&self, user_name: &str, kind: GenerationKind) -> Option<String> {
        media_pick_refusal(user_name, kind).await
    }

    async fn set_media_model(
        &self,
        user_name: &str,
        kind: GenerationKind,
        model: &str,
    ) -> Result<String, String> {
        if let Some(refusal) = media_pick_refusal(user_name, kind).await {
            return Err(refusal);
        }
        let display_name = match kind {
            GenerationKind::Image => "Image generation",
            GenerationKind::Video => "Video",
        };
        if model.is_empty() {
            tracing::warn!(display_name, "{display_name} action with empty payload");
            return Err("No model specified.".to_string());
        }
        if kind == GenerationKind::Image
            && let Err(e) = crate::tools::media_catalog::image::validate_image_model(model).await
        {
            return Err(format!("Invalid image model: {e}"));
        }
        let store = crate::users::store();
        if !store.user_exists(user_name).await.unwrap_or(false) {
            return Err("User is not registered.".to_string());
        }
        let result = match kind {
            GenerationKind::Image => store.set_image_gen_model(user_name, model).await,
            GenerationKind::Video => store.set_video_model(user_name, model).await,
        };
        match result {
            Ok(()) => Ok(format!("{display_name} model set to: {model}")),
            Err(e) => {
                tracing::error!(user_name, error = %e, "Failed to save per-user model");
                Err(format!("Failed to save model: {e}"))
            }
        }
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

/// The Issues-view record a refused media marker leaves: the path as written and why.
const MARKER_REFUSED_MESSAGE: &str = "a media marker was refused";
/// The Issues-view record a marker delivered through a directory repair leaves: the path as
/// written and where it was delivered from.
const MARKER_REPAIRED_MESSAGE: &str = "a media marker's directory was repaired";
/// What the record's `target` column names — the surface that reported it.
const MARKER_ISSUE_TARGET: &str = "media-marker";

/// The workspace a recorded problem belongs to: the root holding `path` — a relative target
/// resolves against the first root that has it, so a relayed marker belongs to the workspace it came
/// from. Empty when no root holds it: a path outside every workspace is recorded with no workspace,
/// never attributed to one that does not contain it. The path is lexically normalized first, so a
/// `..` cannot smuggle an outside path into a workspace's count. [`crate::logs`] normalises a path to
/// the workspace's name.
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

    fn can_edit(&self, channel: &str) -> bool {
        crate::channels::channel_registry()
            .get_or_last(channel)
            .is_some_and(|registered| registered.capabilities().edit)
    }

    async fn edit(
        &self,
        channel: &str,
        origin: &MessageOrigin,
        message: &SendMessage,
    ) -> anyhow::Result<()> {
        let Some(registered) = crate::channels::channel_registry().get_or_last(channel) else {
            anyhow::bail!("the {channel} channel is not registered");
        };
        registered.edit(origin, message).await
    }

    fn can_answer(&self, channel: &str) -> bool {
        crate::channels::channel_registry()
            .get_or_last(channel)
            .is_some_and(|registered| registered.capabilities().interactions)
    }

    async fn answer(
        &self,
        channel: &str,
        origin: &MessageOrigin,
        text: Option<String>,
    ) -> anyhow::Result<()> {
        let Some(registered) = crate::channels::channel_registry().get_or_last(channel) else {
            anyhow::bail!("the {channel} channel is not registered");
        };
        registered.answer(origin, text).await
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

    /// The admin gate on the two all-workspace commands is the product's, and it answers before
    /// anything is read: a non-admin is refused both, and neither the listing nor the mutation
    /// runs.
    #[tokio::test]
    async fn a_non_admin_is_refused_both_all_workspace_commands() {
        for answer in [
            ProductOperations.board_listing("guest").await,
            ProductOperations.archive("guest", "/archive", false).await,
            ProductOperations.archive("guest", "/Archive", true).await,
        ] {
            assert_eq!(answer, crate::self_update::ADMIN_ONLY_CMD_MSG);
        }
    }

    /// A model picker is offered only to an account whose grant list holds the tool it picks for:
    /// the owner holds both unconditionally, a guest neither until one is granted. The menu and the
    /// command's own check read the same predicate, so what is offered is what will open.
    #[tokio::test]
    async fn a_model_picker_is_offered_only_to_an_account_holding_its_tool() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let store = crate::users::store();
        for (user, grant) in [
            ("picker_guest_none", None),
            ("picker_guest_image", Some("image_gen")),
            ("picker_guest_video", Some("video_gen")),
        ] {
            store
                .add_user(user)
                .await
                .expect("the picker guest account is seeded");
            if let Some(grant) = grant {
                store
                    .add_grant(user, grant)
                    .await
                    .expect("the picker guest's grant is recorded");
            }
        }

        let menu = |user: &'static str| async move { ProductAccounts.command_menu(user).await };
        for (user, image, video) in [
            (crate::users::ADMIN_USER_NAME, true, true),
            ("picker_guest_none", false, false),
            ("picker_guest_image", true, false),
            ("picker_guest_video", false, true),
        ] {
            let offered = menu(user).await;
            assert_eq!(
                offered.contains(&MenuCommand::ImageModels),
                image,
                "{user}: the image picker follows `image_gen`"
            );
            assert_eq!(
                offered.contains(&MenuCommand::VideoModels),
                video,
                "{user}: the video picker follows `video_gen`"
            );
            assert_eq!(
                offered.last(),
                Some(&MenuCommand::Clear),
                "{user}: the menu still ends with /clear"
            );
        }

        // The command and the button it opens answer alike: one grant decides both.
        for (user, kind, refused) in [
            ("picker_guest_none", GenerationKind::Image, true),
            ("picker_guest_none", GenerationKind::Video, true),
            ("picker_guest_image", GenerationKind::Image, false),
            ("picker_guest_video", GenerationKind::Video, false),
        ] {
            assert_eq!(
                ProductOperations
                    .media_model_refusal(user, kind)
                    .await
                    .is_some(),
                refused,
                "{user}: the command follows the grant"
            );
            if refused {
                let err = ProductOperations
                    .set_media_model(user, kind, "picker-model")
                    .await
                    .expect_err("a picker without its tool must not store a model");
                assert!(err.contains("not granted"), "{user}: {err}");
            }
        }
    }
}
