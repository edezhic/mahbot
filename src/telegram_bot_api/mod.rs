//! The self-hosted Telegram Bot API server — the optional mode in which the bot is served by a
//! server this product installs, supervises and updates itself instead of Telegram's cloud API.
//!
//! Why: the cloud caps a bot at 20 MB per download and 50 MB per upload; a local server has no
//! download cap and accepts uploads up to 2000 MB, which is the point of the switch.
//!
//! `config_kv.telegram_local_server` is the decision (`"local"`/`"cloud"`), and
//! `config_kv.telegram_local_migration` the journal of an unfinished switch. Both are written
//! before the first step runs, so a kill or a reboot resumes where the switch stopped
//! ([`migrate`]).
//!
//! [`server`] owns the process: adopted or stopped at boot, probed every minute, restarted with
//! backoff, stopped on the way out. The record proves itself by its process start time before its
//! pid is used. Two pollers on one bot token split its updates, so a surviving process is never
//! joined by a second one.
//!
//! [`serving_mode`] follows the side the bot is physically on: the journal records where the switch
//! started and the two irreversible facts, and nothing else moves the transport. [`local_endpoint`]
//! is the only endpoint a listener may use in [`Mode::Local`], published only once the bot has
//! arrived; there is deliberately no cloud fallback, since a cloud call would log the bot back in.
//! [`Health`] reports installing, starting and failures only: a bot nobody writes to is not a
//! fault.

mod install;
mod migrate;
mod server;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::channels::channel_registry;
use crate::channels::telegram::NAME;
use crate::config::CONFIG;
use crate::util::UnwrapPoison;

macro_rules! modes {
    ($($variant:ident => $relay:ident),+ $(,)?) => {
        #[derive(
            Clone, Copy, PartialEq, Eq, Debug, strum::EnumString, strum::IntoStaticStr,
        )]
        #[strum(serialize_all = "snake_case")]
        #[strum(ascii_case_insensitive)]
        pub(crate) enum Mode {
            $($variant),+
        }

        impl From<Mode> for crate::channels::RelayMode {
            fn from(mode: Mode) -> Self {
                match mode {
                    $(Mode::$variant => crate::channels::RelayMode::$relay),+
                }
            }
        }
    };
}

modes! {
    Cloud => Platform,
    Local => Local,
}

impl Mode {
    /// The mode a stored value names, strictly; anything else names none.
    pub(crate) fn parse(value: &str) -> Option<Self> {
        value.trim().parse().ok()
    }

    /// The configured mode, falling back to the cloud: an absent setting means nothing else was
    /// asked.
    pub(super) fn from_value(value: Option<&str>) -> Self {
        value.and_then(Self::parse).unwrap_or(Mode::Cloud)
    }

    pub(crate) fn as_str(self) -> &'static str {
        self.into()
    }
}

fn configured_mode() -> Mode {
    Mode::from_value(CONFIG.telegram_local_server().as_deref())
}

pub(crate) fn serving_mode() -> Mode {
    serving_from(configured_mode(), migrate::current().as_ref())
}

/// The mode the transport serves, from the durable decision and the pending switch — never from the
/// mode a switch heads to. The bot is on the starting side until the journal records that it left,
/// which is why the journal keeps that side: a switch back starts from local with neither fact
/// recorded, which the target alone cannot tell from one still in the cloud.
fn serving_from(configured: Mode, switch: Option<&migrate::Journal>) -> Mode {
    let Some(switch) = switch else {
        return configured;
    };
    let Some(from) = switch.origin_mode() else {
        return configured;
    };
    let left = match from {
        Mode::Cloud => switch.cloud_logged_out,
        Mode::Local => switch.local_left,
    };
    if left {
        match from {
            Mode::Cloud => Mode::Local,
            Mode::Local => Mode::Cloud,
        }
    } else {
        from
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Health {
    Cloud,
    Starting,
    Running,
    Down,
}

/// The feature's state, read by the Settings page. `target`, `serving`, `migrating`, `blocked` and
/// `credentials_set` are derived by [`status`] on every read, so a stored value of theirs means
/// nothing; the rest is what the supervisor last observed.
#[derive(Clone, Debug)]
pub(crate) struct Status {
    pub(crate) target: Mode,
    pub(crate) serving: Mode,
    pub(crate) health: Health,
    pub(crate) last_error: Option<String>,
    pub(crate) port: Option<u16>,
    pub(crate) migrating: bool,
    pub(crate) blocked: Option<String>,
    pub(crate) credentials_set: bool,
}

impl Status {
    fn idle() -> Self {
        Self {
            target: Mode::Cloud,
            serving: Mode::Cloud,
            health: Health::Cloud,
            last_error: None,
            port: None,
            migrating: false,
            blocked: None,
            credentials_set: false,
        }
    }
}

static STATUS: OnceLock<std::sync::Mutex<Status>> = OnceLock::new();

fn status_cell() -> &'static std::sync::Mutex<Status> {
    STATUS.get_or_init(|| std::sync::Mutex::new(Status::idle()))
}

/// The current state. Stored fields come from the supervisor; the switch's facts are derived here
/// from the one journal read. A blocked switch stays `migrating` — waiting, not finished — while
/// one whose only work is the chat message is not migrating.
pub(crate) fn status() -> Status {
    let switch = migrate::current();
    let mut snapshot = status_cell().lock().unwrap_poison().clone();
    snapshot.credentials_set = credentials_set();
    snapshot.migrating = switch.as_ref().is_some_and(|switch| !switch.finishing());
    snapshot.target = switch
        .as_ref()
        .and_then(migrate::Journal::target_mode)
        .unwrap_or_else(configured_mode);
    snapshot.serving = serving_from(configured_mode(), switch.as_ref());
    snapshot.blocked = switch.as_ref().and_then(|switch| switch.blocked.clone());
    if let Some(reason) = snapshot.blocked.clone() {
        snapshot.last_error = Some(reason);
    }
    if snapshot.serving == Mode::Cloud {
        snapshot.health = Health::Cloud;
        snapshot.port = None;
    } else if snapshot.health == Health::Cloud {
        snapshot.health = Health::Starting;
    }
    snapshot
}

fn set_status(update: impl FnOnce(&mut Status)) {
    {
        let mut guard = status_cell().lock().unwrap_poison();
        update(&mut guard);
    }
    crate::runtime_events::publish();
}

/// The server's Bot API base, when it is serving. `None` in local mode means no endpoint exists and
/// a listener must not run: pointing it at the cloud would undo the switch.
pub(crate) fn local_endpoint() -> Option<String> {
    let port = status_cell().lock().unwrap_poison().port?;
    Some(format!("http://127.0.0.1:{port}"))
}

pub(crate) fn incoming_files_dir() -> Option<std::path::PathBuf> {
    server::download_root()
}

fn credentials() -> (String, String) {
    let api_id = CONFIG.telegram_api_id().unwrap_or_default();
    let api_hash = CONFIG.telegram_api_hash().unwrap_or_default();
    (
        api_id.trim().to_string(),
        api_hash.trim().to_ascii_lowercase(),
    )
}

fn credentials_set() -> bool {
    let (api_id, api_hash) = credentials();
    validate_credentials(&api_id, &api_hash).is_ok()
}

/// The per-field shape problems of a pasted pair, each under its field.
pub(crate) fn credential_problems(
    api_id: &str,
    api_hash: &str,
) -> (Option<String>, Option<String>) {
    (parse_api_id(api_id).err(), parse_api_hash(api_hash).err())
}

/// Both fields of a well-formed pair. Shape only: whether Telegram accepts it is decided at the
/// first real login.
pub(crate) fn validate_credentials(api_id: &str, api_hash: &str) -> Result<(), String> {
    parse_api_id(api_id)?;
    parse_api_hash(api_hash)
}

/// `api_id` as the server takes it, or what is wrong with it. Shape only, and also the rule for
/// writing that field alone, where the other half may still be unset.
pub(crate) fn parse_api_id(api_id: &str) -> Result<(), String> {
    let api_id = api_id.trim();
    if api_id.is_empty() {
        return Err("api_id is missing — copy the number my.telegram.org shows".to_string());
    }
    if !api_id.chars().all(|c| c.is_ascii_digit()) {
        return Err(
            "api_id must be a number — my.telegram.org shows it as digits only".to_string(),
        );
    }
    match api_id.parse::<u32>() {
        Ok(0) => Err("api_id must be a number greater than zero".to_string()),
        Ok(_) => Ok(()),
        Err(_) => Err("api_id is not a number — copy it again from my.telegram.org".to_string()),
    }
}

pub(crate) fn parse_api_hash(api_hash: &str) -> Result<(), String> {
    let api_hash = api_hash.trim();
    if api_hash.is_empty() {
        return Err(
            "api_hash is missing — copy the 32-character value from my.telegram.org".to_string(),
        );
    }
    if api_hash.len() != 32 || !api_hash.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!(
            "api_hash must be 32 hexadecimal characters — the value pasted has {}",
            api_hash.len()
        ));
    }
    Ok(())
}

pub enum Boot {
    Start,
    Running,
    Waiting,
}

const LIVENESS_INTERVAL: Duration = Duration::from_mins(1);

const REACHABILITY_INTERVAL: Duration = Duration::from_mins(5);

const UPDATE_INTERVAL: Duration = Duration::from_hours(1);

const HOUSEKEEPING_INTERVAL: Duration = Duration::from_hours(1);

/// Restart delays after a failed start: one that keeps failing settles at an attempt an hour.
const RESTART_BACKOFF: [Duration; 4] = [
    Duration::from_secs(5),
    Duration::from_secs(30),
    Duration::from_mins(2),
    Duration::from_mins(10),
];
const SETTLED_RETRY: Duration = Duration::from_hours(1);

const BLOCKED_RETRY: Duration = Duration::from_hours(1);

static FAILURE_NOTIFIED: AtomicBool = AtomicBool::new(false);

static UPDATE_INSTALLED: AtomicBool = AtomicBool::new(false);

/// One update check at a time: a download outlasting the interval must not run beside itself.
static UPDATE_RUNNING: AtomicBool = AtomicBool::new(false);

/// Prepare the server for this start — adopt or stop what a previous run left, finish an
/// interrupted switch, start what the mode needs — before the channel is built, so a local-mode bot
/// is only started against a server that exists.
pub async fn prepare_for_boot() -> Boot {
    server::adopt_or_reap().await;
    if let Some(instance) = server::read_record()
        && server::alive(&instance).await
    {
        publish_endpoint(instance.port);
    }

    if migrate::pending() {
        migrate::resume().await;
        if channel_registry().get(NAME).is_some() {
            return Boot::Running;
        }
    }

    if configured_mode() == Mode::Local
        && !migrate::pending()
        && let Err(reason) = ensure_local().await
    {
        report_failure(&reason);
    }
    if serving_mode() == Mode::Local && local_endpoint().is_none() {
        Boot::Waiting
    } else {
        Boot::Start
    }
}

async fn ensure_local() -> Result<(), String> {
    if crate::config::CONFIG.telegram_bot_token().is_none() {
        return Err("Telegram has no bot token configured, so there is no bot to serve".into());
    }
    let (api_id, api_hash) = credentials();
    validate_credentials(&api_id, &api_hash)?;
    set_status(|status| status.health = Health::Starting);
    let fingerprint = server::credentials_fingerprint(&api_id, &api_hash);
    let instance = server::ensure(&fingerprint).await?;
    publish_endpoint(instance.port);
    Ok(())
}

pub(super) fn publish_endpoint(port: u16) {
    set_status(|status| {
        status.port = Some(port);
        status.health = Health::Running;
        status.last_error = None;
    });
    FAILURE_NOTIFIED.store(false, Ordering::SeqCst);
}

pub(super) fn clear_endpoint() {
    set_status(|status| status.port = None);
}

fn report_failure(reason: &str) {
    set_status(|status| {
        status.health = Health::Down;
        status.last_error = Some(reason.to_string());
    });
    tracing::warn!("telegram-bot-api: {reason}");
    if !FAILURE_NOTIFIED.swap(true, Ordering::SeqCst) {
        let text = format!(
            "Telegram is unreachable: {reason}. MahBot keeps trying. \
             If it does not come back, switch to the cloud Bot API in Settings → Integrations."
        );
        tokio::spawn(async move { send_owner_notice(&text).await });
    }
}

fn api_cause(reason: &str) -> &str {
    reason
        .split_once(crate::channels::telegram::REJECTED_TOKEN_PREFIX)
        .map_or(reason, |(_, cause)| cause)
}

/// Send one chat notice to the owner, best-effort.
async fn send_owner_notice(text: &str) -> bool {
    match crate::channels::notify_user(text).await {
        Ok(crate::channels::Delivery::Delivered) => true,
        Ok(crate::channels::Delivery::Unbound) => {
            tracing::info!("telegram-bot-api: no owner channel to notify");
            false
        }
        Err(e) => {
            tracing::warn!(error = %e, "telegram-bot-api: the owner could not be notified");
            false
        }
    }
}

/// Whether a local login was refused because Telegram rejected the pasted pair — the one outcome
/// only re-entering it can fix: the server answers `Unauthorized: invalid api-id/api-hash`, and
/// retrying the same values cannot succeed. The shape problems the switch blocks on before it
/// starts name the pair the other way round (`api_id`, `api_hash`) — the same repair.
pub(crate) fn credentials_rejected(reason: &str) -> bool {
    // Only the pair's own words: a wrong bot token also answers `Unauthorized`, with another
    // remedy.
    let reason = reason.to_ascii_lowercase();
    reason.contains("api-id")
        || reason.contains("api-hash")
        || reason.contains("api_id")
        || reason.contains("api_hash")
}

/// Ask for the bot to be served from `target`. `false` means that side is already in force, so a
/// caller must not announce a switch.
pub(crate) async fn request_switch(target: Mode) -> anyhow::Result<bool> {
    if target == Mode::Local {
        if CONFIG.telegram_bot_token().is_none() {
            anyhow::bail!("Telegram is not configured yet: add a bot token first");
        }
        let (api_id, api_hash) = credentials();
        validate_credentials(&api_id, &api_hash).map_err(anyhow::Error::msg)?;
    }
    // Asking for the mode already in force must not run the switch again: a second cutover would
    // log the bot out of the cloud a second time. A finished switch whose chat message is pending
    // is settled.
    let settled = configured_mode() == target && (!migrate::pending() || migrate::finishing());
    if settled {
        return Ok(false);
    }
    migrate::start(target).await?;
    Ok(true)
}

/// The supervisor: keeps the server alive, updated and clean, and finishes an interrupted switch.
/// Its cost when all is well is one request a minute.
pub async fn run_supervisor() {
    let mut backoff = 0usize;
    let mut retry_at: Option<tokio::time::Instant> = None;
    let mut reachability_at = tokio::time::Instant::now();
    let mut update_at = tokio::time::Instant::now();
    let mut housekeeping_at = tokio::time::Instant::now();
    let mut blocked_at = tokio::time::Instant::now();

    loop {
        let wait = if configured_mode() == Mode::Local && !migrate::pending() {
            retry_at.map_or(LIVENESS_INTERVAL, |at| {
                at.saturating_duration_since(tokio::time::Instant::now())
                    .min(LIVENESS_INTERVAL)
            })
        } else {
            LIVENESS_INTERVAL
        };
        if !crate::shutdown::sleep_or_shutdown(wait).await {
            break;
        }
        // A switch in flight owns the server, so the supervisor stays out of its way. A switch
        // waiting for the owner is different: whatever serves the bot meanwhile must stay alive,
        // and it is reconsidered slowly, so a cause that is gone clears by itself.
        if migrate::pending() {
            if !migrate::is_blocked() {
                migrate::resume().await;
            } else if tokio::time::Instant::now() >= blocked_at {
                blocked_at = tokio::time::Instant::now() + BLOCKED_RETRY;
                migrate::resume().await;
            }
        }
        // Read after the resume, never before: a switch that finished in this tick must not look
        // running.
        let switching = migrate::pending() && !migrate::is_blocked() && !migrate::finishing();
        let waiting_on_pair = migrate::waiting_on_rejected_pair();

        // The guards come first: consuming the flag before them would drop an installed build
        // whenever a switch is in flight.
        if serving_mode() == Mode::Local
            && !switching
            && UPDATE_INSTALLED.swap(false, Ordering::SeqCst)
        {
            apply_server_update().await;
        }

        if serving_mode() == Mode::Local {
            if !switching && !waiting_on_pair {
                let mut up = match server::read_record() {
                    Some(instance) => server::alive(&instance).await,
                    None => false,
                };
                if up {
                    backoff = 0;
                    retry_at = None;
                } else if retry_at.is_none_or(|at| tokio::time::Instant::now() >= at) {
                    match ensure_local().await {
                        Ok(()) => {
                            backoff = 0;
                            retry_at = None;
                            up = true;
                        }
                        Err(reason) => {
                            report_failure(&reason);
                            let delay = RESTART_BACKOFF
                                .get(backoff)
                                .copied()
                                .unwrap_or(SETTLED_RETRY);
                            backoff = backoff.saturating_add(1);
                            retry_at = Some(tokio::time::Instant::now() + delay);
                        }
                    }
                }
                // A restarted process gets a fresh port, so the listener is rebuilt whenever its
                // endpoint is not the one serving.
                if up
                    && local_endpoint().is_some()
                    && crate::channels::lifecycle::listener_base(NAME) != local_endpoint()
                {
                    start_listener_after_recovery();
                }
            }
        } else if !switching && server::read_record().is_some() {
            server::stop().await;
        }

        if tokio::time::Instant::now() >= reachability_at {
            reachability_at = tokio::time::Instant::now() + REACHABILITY_INTERVAL;
            check_reachability().await;
        }

        if serving_mode() == Mode::Local
            && !switching
            && !waiting_on_pair
            && tokio::time::Instant::now() >= update_at
        {
            update_at = tokio::time::Instant::now() + UPDATE_INTERVAL;
            start_server_update();
        }

        if tokio::time::Instant::now() >= housekeeping_at {
            housekeeping_at = tokio::time::Instant::now() + HOUSEKEEPING_INTERVAL;
            server::sweep_state_files().await;
        }
    }
}

/// Start the listener against the base the mode names, from a task: the supervisor must not wait
/// for a listen loop.
fn start_listener_after_recovery() {
    tokio::spawn(async move {
        if let Err(e) = crate::channels::lifecycle::restart(NAME) {
            report_failure(&format!("the bot could not be reconnected: {e}"));
        }
    });
}

/// Probe the local server and report a failure the settings line can name. Two facts hide behind
/// "it works": the process answering on its port, probed tokenlessly, and the server accepting the
/// bot, probed with `getMe`.
async fn check_reachability() {
    // The probe is about the local server, so it runs only while that serves — and not while a
    // switch is in flight, which owns the diagnosis. A switch waiting for the owner does not own
    // it.
    if serving_mode() != Mode::Local
        || (migrate::pending() && !migrate::is_blocked() && !migrate::finishing())
    {
        return;
    }
    let Some(port) = status().port else {
        if migrate::is_blocked() {
            set_status(|status| status.health = Health::Down);
        }
        return;
    };
    if !server::probe(port).await {
        set_status(|status| {
            status.health = Health::Down;
            status.last_error = Some("the local Bot API server stopped answering".into());
        });
        return;
    }
    if let (Some(base), Some(token), Some(services)) = (
        local_endpoint(),
        CONFIG.telegram_bot_token(),
        crate::channels::lifecycle::try_services(),
    ) && let Err(e) =
        crate::channels::telegram::TelegramChannel::probe_bot(services.http.as_ref(), &base, &token)
            .await
    {
        let failure = e.to_string();
        let reason = api_cause(&failure);
        set_status(|status| {
            status.health = Health::Down;
            status.last_error = Some(format!("the local server refused the bot: {reason}"));
        });
        return;
    }
    set_status(|status| {
        status.health = Health::Running;
        status.last_error = None;
    });
    FAILURE_NOTIFIED.store(false, Ordering::SeqCst);
}

/// Check the release stream and install a newer build, beside the loop: a large download would
/// otherwise stop the liveness probe for its whole duration. Applied by [`apply_server_update`] on
/// the next tick.
fn start_server_update() {
    if UPDATE_RUNNING.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async {
        install_newer_build().await;
        UPDATE_RUNNING.store(false, Ordering::SeqCst);
    });
}

async fn install_newer_build() {
    let Some(current) =
        server::read_record().and_then(|record| record.version.as_deref().and_then(parse_version))
    else {
        tracing::debug!("telegram-bot-api: the running server reports no comparable version");
        return;
    };
    match install::latest().await {
        Ok(release) if current < release.version => {
            let version = release.version.clone();
            tracing::info!(%version, "telegram-bot-api: updating the server");
            match install::install(release).await {
                Ok(_installed) => UPDATE_INSTALLED.store(true, Ordering::SeqCst),
                Err(reason) => tracing::warn!("telegram-bot-api: update failed: {reason}"),
            }
        }
        // One-way by construction: an older artifact is never installed over a newer one.
        Ok(_) => {}
        Err(reason) => {
            tracing::warn!("telegram-bot-api: the release stream could not be read: {reason}");
        }
    }
}

/// Restart the server onto the installed build. The state directory is untouched, so the bot's
/// session survives the swap.
async fn apply_server_update() {
    server::stop().await;
    match ensure_local().await {
        Ok(()) => {
            start_listener_after_recovery();
        }
        Err(reason) => report_failure(&reason),
    }
}

fn parse_version(reported: &str) -> Option<semver::Version> {
    let numeric = reported
        .split_whitespace()
        .find(|word| word.chars().next().is_some_and(|c| c.is_ascii_digit()))?;
    crate::util::managed_bin::parse_short_version(numeric)
}

pub async fn stop_for_exit() {
    if configured_mode() == Mode::Local || server::read_record().is_some() {
        server::stop().await;
    }
}

/// The relay's state as the channel interface asks for it: read on every question, since a relay
/// that restarted on a new port is what a channel must see.
struct RelayState;

impl crate::channels::LocalRelay for RelayState {
    fn mode(&self) -> crate::channels::RelayMode {
        serving_mode().into()
    }

    fn address(&self) -> Option<String> {
        local_endpoint()
    }

    fn incoming_dir(&self) -> Option<std::path::PathBuf> {
        incoming_files_dir()
    }

    fn ready(&self) -> bool {
        matches!(status().health, Health::Cloud | Health::Running)
    }
}

#[must_use]
pub fn relay() -> std::sync::Arc<dyn crate::channels::LocalRelay> {
    std::sync::Arc::new(RelayState)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_serving_mode_follows_the_side_the_bot_is_on() {
        let switch =
            |from: &str, target: &str, cloud_logged_out: bool, local_left: bool| migrate::Journal {
                from: from.into(),
                target: target.into(),
                cloud_logged_out,
                local_left,
                ..Default::default()
            };

        assert_eq!(serving_from(Mode::Cloud, None), Mode::Cloud);
        assert_eq!(serving_from(Mode::Local, None), Mode::Local);

        assert_eq!(
            serving_from(Mode::Local, Some(&switch("cloud", "local", false, false))),
            Mode::Cloud
        );
        assert_eq!(
            serving_from(Mode::Local, Some(&switch("cloud", "local", true, false))),
            Mode::Local
        );

        // Back to the cloud: the local server keeps serving until the bot has left, and the
        // starting side is what says so.
        assert_eq!(
            serving_from(Mode::Cloud, Some(&switch("local", "cloud", true, false))),
            Mode::Local
        );
        assert_eq!(
            serving_from(Mode::Cloud, Some(&switch("local", "cloud", true, true))),
            Mode::Cloud
        );

        let unreadable = migrate::Journal {
            target: "cloud".into(),
            ..Default::default()
        };
        assert_eq!(serving_from(Mode::Cloud, Some(&unreadable)), Mode::Cloud);
        assert_eq!(serving_from(Mode::Local, Some(&unreadable)), Mode::Local);
    }

    #[test]
    fn a_rejected_pair_is_recognised_by_what_the_server_says() {
        assert!(credentials_rejected(
            "Telegram rejected the bot token — Unauthorized: invalid api-id/api-hash"
        ));
        assert!(credentials_rejected(
            "api_hash must be 32 hexadecimal characters — the value pasted has 12"
        ));
        assert!(!credentials_rejected(
            "Telegram rejected the bot token — Unauthorized"
        ));
        assert!(!credentials_rejected("connection refused"));
    }
}
