//! The product's settings, changeable without a window.
//!
//! One [`Setting`] per stored key: [`get`] reads one back whole with its effective value, [`set`]
//! writes one, [`list`] summarises. No answer runs past one read-back — a value that would not come
//! back whole is refused rather than cut, and a credential is stored whole and read back as a hint.
//!
//! A write settles its row before it applies the effect, so a failed row write moves nothing; the
//! audio switches then move the pipelines, and start-at-login applies the OS registration, which
//! can fail on its own and says which half landed.
//!
//! The references and `about` are the exceptions: each prints whole, and the README is held
//! identical to the shipped file.
use crate::config::{
    CONFIG, CONFIG_KEY_AUTOLAUNCH, CONFIG_KEY_AUTOUPDATE, CONFIG_KEY_DEEPSEEK_KEY,
    CONFIG_KEY_EXA_KEY, CONFIG_KEY_IMAGE_GEN_MODELS, CONFIG_KEY_MANAGER_MODEL,
    CONFIG_KEY_PROVIDER_ENDPOINT, CONFIG_KEY_PROVIDER_ENDPOINT_KEY, CONFIG_KEY_PROVIDER_KEY,
    CONFIG_KEY_TELEGRAM_API_HASH, CONFIG_KEY_TELEGRAM_API_ID, CONFIG_KEY_TELEGRAM_BOT_TOKEN,
    CONFIG_KEY_TELEGRAM_LOCAL_SERVER, CONFIG_KEY_TTS_ENABLED, CONFIG_KEY_VIDEO_MODELS,
    CONFIG_KEY_VOICE_ENABLED, CONFIG_KEY_WEB_SEARCH_PROVIDER, CONFIG_KEY_WORKER_MODEL, ConfigData,
};
use anyhow::{anyhow, bail};

/// Every action and field of the `config` tool; `mahbot config reference` prints it.
pub(crate) fn config_reference() -> &'static str {
    static REFERENCE: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| crate::prompt::load_prompt("config_reference.md"));
    &REFERENCE
}

/// Every action and field of the `workspace` tool; `mahbot workspace reference` prints it.
pub(crate) fn workspace_reference() -> &'static str {
    static REFERENCE: std::sync::LazyLock<String> =
        std::sync::LazyLock::new(|| crate::prompt::load_prompt("workspace_reference.md"));
    &REFERENCE
}

/// The product's own README, the copy this binary ships, embedded so it cannot drift.
pub(crate) fn about() -> &'static str {
    include_str!("../README.md")
}

/// The one setting form whose suffix is not fixed: a model's provider priority, recognised by
/// prefix.
const PROVIDER_ORDER_PREFIX: &str = "provider_order:";

/// Every setting this surface serves, one variant each: the name is the stored key, and the
/// read-back is an exhaustive match, so a new variant cannot be left undescribed. The declaration
/// order is the order `list` prints.
#[derive(Clone, Copy, PartialEq, Eq, Debug, strum::EnumIter)]
pub(crate) enum Setting {
    ProviderKey,
    ProviderEndpoint,
    ProviderEndpointKey,
    ManagerModel,
    WorkerModel,
    ImageGenModels,
    VideoModels,
    WebSearchProvider,
    DeepseekKey,
    ExaKey,
    TelegramBotToken,
    TelegramLocalServer,
    TelegramApiId,
    TelegramApiHash,
    VoiceEnabled,
    TtsEnabled,
    Autoupdate,
    Autolaunch,
}

impl Setting {
    /// Every setting, in the order `list` prints them — the declaration order, from the derive, so
    /// a variant cannot be left out of the list the reference and `list` print.
    pub(crate) fn all() -> impl Iterator<Item = Self> {
        <Self as strum::IntoEnumIterator>::iter()
    }

    /// The stored key — the name `get` and `set` take, and the one the reference lists.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::ProviderKey => CONFIG_KEY_PROVIDER_KEY,
            Self::ProviderEndpoint => CONFIG_KEY_PROVIDER_ENDPOINT,
            Self::ProviderEndpointKey => CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
            Self::ManagerModel => CONFIG_KEY_MANAGER_MODEL,
            Self::WorkerModel => CONFIG_KEY_WORKER_MODEL,
            Self::ImageGenModels => CONFIG_KEY_IMAGE_GEN_MODELS,
            Self::VideoModels => CONFIG_KEY_VIDEO_MODELS,
            Self::WebSearchProvider => CONFIG_KEY_WEB_SEARCH_PROVIDER,
            Self::DeepseekKey => CONFIG_KEY_DEEPSEEK_KEY,
            Self::ExaKey => CONFIG_KEY_EXA_KEY,
            Self::TelegramBotToken => CONFIG_KEY_TELEGRAM_BOT_TOKEN,
            Self::TelegramLocalServer => CONFIG_KEY_TELEGRAM_LOCAL_SERVER,
            Self::TelegramApiId => CONFIG_KEY_TELEGRAM_API_ID,
            Self::TelegramApiHash => CONFIG_KEY_TELEGRAM_API_HASH,
            Self::VoiceEnabled => CONFIG_KEY_VOICE_ENABLED,
            Self::TtsEnabled => CONFIG_KEY_TTS_ENABLED,
            Self::Autoupdate => CONFIG_KEY_AUTOUPDATE,
            Self::Autolaunch => CONFIG_KEY_AUTOLAUNCH,
        }
    }

    pub(crate) fn parse(name: &str) -> Option<Self> {
        Self::all().find(|setting| setting.name() == name)
    }

    /// Whether the value is a credential: [`get`] masks it and [`list`] leaves it out.
    const fn is_secret(self) -> bool {
        matches!(
            self,
            Self::ProviderKey
                | Self::ProviderEndpointKey
                | Self::DeepseekKey
                | Self::ExaKey
                | Self::TelegramBotToken
                | Self::TelegramApiHash
        )
    }
}

/// A credential's read-back: that it is set, plus its last four characters. Never the value.
pub(crate) fn mask(value: Option<&str>) -> String {
    match value.map(str::trim).filter(|value| !value.is_empty()) {
        None => "not set".to_string(),
        Some(value) if value.chars().count() > 8 => {
            let tail: String = value
                .chars()
                .rev()
                .take(4)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            format!("set (…{tail})")
        }
        Some(_) => "set".to_string(),
    }
}

fn on_off(on: bool) -> &'static str {
    if on { "on" } else { "off" }
}

/// Parse a switch's new value; anything else is a usage error rather than a silent "off". `local`
/// and `cloud` are not switch words: they name the Telegram mode, which its own parser reads.
fn parse_switch(value: &str) -> anyhow::Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "on" | "true" | "yes" | "1" | "enabled" => Ok(true),
        "off" | "false" | "no" | "0" | "disabled" => Ok(false),
        other => bail!(
            "usage: '{other}' is not a switch value — pass on or off (see the `reference` action)"
        ),
    }
}

fn unknown_setting(name: &str) -> anyhow::Error {
    anyhow!(
        "unknown setting '{name}' — the `reference` action of this tool (`mahbot config \
         reference` in a terminal) lists every setting and every action"
    )
}

pub(crate) fn autoupdate_available() -> bool {
    crate::self_update::update_mode() == crate::self_update::UpdateMode::Downloaded
}

/// Why auto-update cannot act here — the sentence the read-back and the write both state.
const AUTOUPDATE_INERT: &str = "this build does not update itself";

/// Whether start-at-login can be offered at all: only a published copy registers itself at login.
pub(crate) fn autolaunch_available() -> bool {
    crate::self_update::is_published_copy()
}

/// Why start-at-login cannot act here — the sentence the read-back and the write both state.
const AUTOLAUNCH_INERT: &str = "this build does not register at login — only a published copy does";

pub(crate) fn autolaunch_hint(mask: Option<crate::autostart::Mask>) -> String {
    match mask {
        Some(mask) => format!(
            "Masked service — {}",
            crate::autostart::masked_at_login(mask)
        ),
        None => "Starts MahBot when you log in".to_string(),
    }
}

/// The routing form's model, when `name` is that form. The bare word yields `Some("")`, so the
/// caller's own "needs a model" message answers it.
fn order_model(name: &str) -> Option<&str> {
    name.strip_prefix(PROVIDER_ORDER_PREFIX)
        .or_else(|| (name == PROVIDER_ORDER_PREFIX.trim_end_matches(':')).then_some(""))
}

fn provider_order_usage() -> String {
    format!(
        "usage: `provider_order` needs a model — `provider_order:<model>`, e.g. \
         `provider_order:{}`",
        CONFIG.manager_model()
    )
}

/// The one `name = value` line a read-back prints, shared by [`get`] and every write.
fn read_back_line(name: &str, description: &str) -> String {
    format!("{name} = {description}")
}

/// One setting's effective value as a `name = value` line; a value too long for one answer is
/// refused.
pub(crate) async fn get(name: &str) -> anyhow::Result<String> {
    let name = name.trim();
    let config = CONFIG.snapshot();
    if let Some(model) = order_model(name) {
        let model = model.trim();
        anyhow::ensure!(!model.is_empty(), "{}", provider_order_usage());
        return whole_read(name, read_back_line(name, &effective_order(&config, model)));
    }
    let setting = Setting::parse(name).ok_or_else(|| unknown_setting(name))?;
    whole_read(
        name,
        read_back_line(
            name,
            &setting
                .describe(&config, Detail::Full { probe: true })
                .await,
        ),
    )
}

pub(crate) fn routing_slots(config: &ConfigData) -> std::collections::BTreeSet<String> {
    [
        crate::config::resolve_or(
            config.manager_model.clone(),
            crate::config::DEFAULT_MANAGER_MODEL,
        ),
        crate::config::resolve_or(
            config.worker_model.clone(),
            crate::config::DEFAULT_WORKER_MODEL,
        ),
    ]
    .into_iter()
    .collect()
}

/// Every non-secret setting's effective value, one line each, credentials named in a closing line.
/// A summary: a catalogue is its count and first few models, and no line runs past
/// [`SUMMARY_LINE_BYTES`].
pub(crate) async fn list() -> String {
    summary(&CONFIG.snapshot()).await
}

async fn summary(config: &ConfigData) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for setting in Setting::all().filter(|setting| !setting.is_secret()) {
        let line = read_back_line(
            setting.name(),
            &setting.describe(config, Detail::Summary).await,
        );
        let _ = writeln!(out, "{}", crate::util::cut_bytes(&line, SUMMARY_LINE_BYTES));
    }
    // One line per distinct slot model, which is what a routing row is keyed by; a row for any
    // other model is read with `get`.
    for model in routing_slots(config) {
        let line = read_back_line(
            &format!("{PROVIDER_ORDER_PREFIX}{model}"),
            &effective_order(config, &model),
        );
        let _ = writeln!(out, "{}", crate::util::cut_bytes(&line, SUMMARY_LINE_BYTES));
    }
    let secrets: Vec<&str> = Setting::all()
        .filter(|setting| setting.is_secret())
        .map(Setting::name)
        .collect();
    let _ = write!(
        out,
        "credentials (never listed — `get` one by name): {}",
        secrets.join(", ")
    );
    out
}

const NO_BUILT_IN_ORDER: &str = "the product's own order (none for this model)";

/// Why a stored priority order is inert: a custom chat endpoint does no provider routing.
const ROUTING_INERT: &str = " (inert for chat — a custom chat endpoint uses no provider routing)";

/// A model's provider priority as the product uses it: the saved row, else the built-in list.
fn effective_order(config: &ConfigData, model: &str) -> String {
    let stored = config
        .model_routings
        .iter()
        .find(|row| row.model == model)
        .and_then(|row| row.provider_order.clone())
        .unwrap_or_default();
    order_answer(config, model, &stored)
}

/// The order a routing row prints once `value` is stored; `""` clears the row, so the product's own
/// order answers instead.
fn order_answer(config: &ConfigData, model: &str, value: &str) -> String {
    let order = match crate::config::trimmed_or_none(value) {
        Some(value) => value,
        None => match crate::config::default_model_routing(model) {
            Some(order) => format!("{order} (the product's own order)"),
            None => NO_BUILT_IN_ORDER.to_string(),
        },
    };
    if crate::config::is_custom_endpoint(&crate::config::effective_chat_endpoint(config)) {
        format!("{order}{ROUTING_INERT}")
    } else {
        order
    }
}

/// The routing form's answer: `name = order`, or `name cleared — order` when the row is emptied.
fn routing_answer(name: &str, cleared: bool, order: &str) -> String {
    if cleared {
        format!("{name} cleared — {order}")
    } else {
        read_back_line(name, order)
    }
}

#[derive(Clone, Copy)]
enum Detail {
    /// One setting's value in full. `probe` also pays for the OS reads only a single-setting read
    /// needs.
    Full { probe: bool },
    /// One line of [`list`]: a catalogue is its count and first few models.
    Summary,
}

impl Detail {
    /// One setting's value in full, without the OS reads — what a write answers with.
    const SETTLED: Self = Self::Full { probe: false };
}

const SUMMARY_MODELS: usize = 4;

const SUMMARY_MODEL_BYTES: usize = 40;

/// The longest line [`list`] prints for one setting, in bytes — the unit the tool-output budget
/// uses, so [`crate::util::cut_bytes`] holds the bound and the whole summary arrives uncut.
const SUMMARY_LINE_BYTES: usize = 200;

/// The most a single read-back may run: the tool-output budget [`get`]'s promise must fit.
pub(crate) const MAX_READ_BACK_BYTES: usize = crate::util::TOOL_OUTPUT_BUDGET_BYTES;

pub(crate) fn answer_with_report(name: &str, shown: &str, report: &str) -> String {
    format!("{}\n{report}", read_back_line(name, shown))
}

/// Refuse an answer longer than [`MAX_READ_BACK_BYTES`], past which the framework cuts.
fn ensure_answer_fits(name: &str, len: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        len <= MAX_READ_BACK_BYTES,
        "usage: `{}` cannot be stored — its answer would run past the {MAX_READ_BACK_BYTES} bytes \
         one read-back carries; shorten it (see the `reference` action)",
        crate::util::cut_bytes(name, 64)
    );
    Ok(())
}

fn ensure_reads_back_whole(name: &str, value: &str) -> anyhow::Result<()> {
    ensure_answer_fits(name, read_back_line(name, value).len())
}

/// Refuse a read whose answer would not fit: a row another surface stored can be longer than this
/// one writes, and a refusal that says so beats a value cut in half.
fn whole_read(name: &str, line: String) -> anyhow::Result<String> {
    anyhow::ensure!(
        line.len() <= MAX_READ_BACK_BYTES,
        "`{}` answers longer than one read-back — `get` delivers at most {MAX_READ_BACK_BYTES} \
         bytes; shorten it with `set` (see the `reference` action)",
        crate::util::cut_bytes(name, 64)
    );
    Ok(line)
}

/// The same bound for a write's answer: the write has already landed, so a cut would lose the
/// report's tail.
fn whole_answer(name: &str, answer: String) -> anyhow::Result<String> {
    anyhow::ensure!(
        answer.len() <= MAX_READ_BACK_BYTES,
        "`{}` was written, but its answer runs past the {MAX_READ_BACK_BYTES} bytes one read-back \
         carries — the report's own prose is unbounded (an error chain, a stored endpoint the \
         window left long); `get` reports the setting itself (see the `reference` action)",
        crate::util::cut_bytes(name, 64)
    );
    Ok(answer)
}

impl Setting {
    /// The effective value, defaults resolved. The match is exhaustive: a setting with no read-back
    /// is a compile error.
    async fn describe(self, config: &ConfigData, detail: Detail) -> String {
        use std::fmt::Write as _;
        match self {
            Self::ProviderKey => mask(config.provider_key.as_deref()),
            Self::ProviderEndpoint => {
                let endpoint = crate::config::effective_chat_endpoint(config);
                if crate::config::is_custom_endpoint(&endpoint) {
                    endpoint
                } else {
                    format!("{endpoint} (default)")
                }
            }
            Self::ProviderEndpointKey => mask(config.provider_endpoint_key.as_deref()),
            Self::ManagerModel => resolved(
                config.manager_model.as_deref(),
                crate::config::DEFAULT_MANAGER_MODEL,
            ),
            Self::WorkerModel => resolved(
                config.worker_model.as_deref(),
                crate::config::DEFAULT_WORKER_MODEL,
            ),
            Self::ImageGenModels => catalogue_line(
                config.image_gen_models.as_deref(),
                crate::config::DEFAULT_IMAGE_GEN_MODEL,
                detail,
            ),
            Self::VideoModels => catalogue_line(
                config.video_models.as_deref(),
                crate::config::DEFAULT_VIDEO_MODEL,
                detail,
            ),
            Self::WebSearchProvider => describe_search(config),
            Self::DeepseekKey => mask(config.deepseek_key.as_deref()),
            Self::ExaKey => mask(config.exa_key.as_deref()),
            Self::TelegramBotToken => mask(config.telegram_bot_token.as_deref()),
            Self::TelegramLocalServer => {
                let status = crate::telegram_bot_api::status();
                let mut line = status.serving.as_str().to_string();
                if status.migrating {
                    let _ = write!(line, " (switching to {})", status.target.as_str());
                }
                if let Some(reason) = status.blocked.as_deref() {
                    let _ = write!(line, " (waiting: {reason})");
                }
                line
            }
            Self::TelegramApiId => crate::config::trimmed_or_none(
                config.telegram_api_id.as_deref().unwrap_or_default(),
            )
            .unwrap_or_else(|| "not set".to_string()),
            Self::TelegramApiHash => mask(config.telegram_api_hash.as_deref()),
            Self::VoiceEnabled => switch_line(
                crate::config::flag_opt_in(config.voice_enabled.as_deref()),
                crate::audio::no_audio_on_host(),
            ),
            Self::TtsEnabled => switch_line(
                crate::config::flag_opt_in(config.tts_enabled.as_deref()),
                crate::audio::no_audio_on_host(),
            ),
            Self::Autoupdate => switch_line(
                crate::config::flag_on(config.autoupdate.as_deref()),
                (!autoupdate_available()).then_some(AUTOUPDATE_INERT),
            ),
            Self::Autolaunch => describe_autolaunch(config, detail).await,
        }
    }
}

/// A switch's line: `on` plus the durable reason it cannot act on this host.
fn switch_line(on: bool, inert: Option<&'static str>) -> String {
    match (on, inert) {
        (true, Some(reason)) => format!("on (inert — {})", as_clause(reason)),
        _ => on_off(on).to_string(),
    }
}

/// A status sentence as a clause after "inert —", lowercased at the start so one literal serves
/// both.
fn as_clause(sentence: &str) -> String {
    let mut chars = sentence.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_lowercase().chain(chars).collect()
    })
}

/// The web-search read-back: the stored choice, or "automatic", beside the backends text and
/// picture search really resolve to, resolved apart.
fn describe_search(config: &ConfigData) -> String {
    use crate::tools::web_search::WebSearchBackend;
    let choice =
        crate::config::trimmed_or_none(config.web_search_provider.as_deref().unwrap_or_default());
    let resolution = match crate::tools::web_search::backends_in_use(
        choice.as_deref(),
        config.deepseek_key.clone(),
        config.exa_key.clone(),
    ) {
        Some((text, Some(pictures))) => format!("text: {text}; pictures: {pictures}"),
        // No picture key: a picture search is answered by the text backend.
        Some((text, None)) => format!("text: {text}; pictures: {text} too"),
        None => match choice.as_deref() {
            Some(choice) if choice.eq_ignore_ascii_case(WebSearchBackend::DEEPSEEK) => format!(
                "no search tool — {} is selected but no deepseek_key is set",
                WebSearchBackend::DEEPSEEK
            ),
            Some(choice) if choice.eq_ignore_ascii_case(WebSearchBackend::EXA) => format!(
                "no search tool — {} is selected but no exa_key is set",
                WebSearchBackend::EXA
            ),
            Some(other) => format!("no search tool — '{other}' is not a provider"),
            None => "no search tool — no search key is set".to_string(),
        },
    };
    match choice {
        Some(choice) => format!("{choice} ({resolution})"),
        None => format!("automatic ({resolution})"),
    }
}

/// The start-at-login read-back: the owner's decision, whether the login registration is really in
/// place, and — on a build that cannot register — that the decision is inert, since the machine may
/// still carry an earlier copy's registration.
async fn describe_autolaunch(config: &ConfigData, detail: Detail) -> String {
    let decision = crate::config::flag_on(config.autolaunch.as_deref());
    match detail {
        // The mask comes from the same read, so the switch cannot describe two hosts.
        Detail::Full { probe: true } => {
            autolaunch_line(decision, read_login_registration().await.into())
        }
        _ => autolaunch_line(decision, Registration::NotRead),
    }
}

/// The login registration as far as it is known: not read, read but unanswered, the OS's own
/// answer, or a masked service unit that registers nothing at login.
#[derive(Clone, Copy)]
enum Registration {
    NotRead,
    Unknown,
    Known(bool),
    Masked(crate::autostart::Mask),
}

impl From<Option<bool>> for Registration {
    fn from(answer: Option<bool>) -> Self {
        match answer {
            Some(registered) => Self::Known(registered),
            None => Self::Unknown,
        }
    }
}

impl From<crate::autostart::LoginRead> for Registration {
    fn from(read: crate::autostart::LoginRead) -> Self {
        match read.mask {
            Some(mask) => Self::Masked(mask),
            None => read.registered.into(),
        }
    }
}

/// The start-at-login line, shared by the read-back and the write so the two cannot disagree.
fn autolaunch_line(decision: bool, registration: Registration) -> String {
    use std::borrow::Cow;
    use std::fmt::Write as _;
    let mut line = on_off(decision).to_string();
    let answer: Option<Cow<'static, str>> = match registration {
        Registration::NotRead => None,
        Registration::Unknown => Some(Cow::Borrowed("unknown")),
        Registration::Known(true) => Some(Cow::Borrowed("in place")),
        Registration::Known(false) => Some(Cow::Borrowed("not in place")),
        Registration::Masked(mask) => Some(Cow::Owned(format!(
            "masked — {}",
            crate::autostart::masked_at_login(mask)
        ))),
    };
    if let Some(registration) = answer {
        let _ = write!(line, " (login registration: {registration})");
    }
    if !autolaunch_available() {
        let _ = write!(line, " (inert — {AUTOLAUNCH_INERT})");
    }
    line
}

/// A setting the product falls back to a built-in value for: the value in use, marked as the
/// default when nothing is stored.
fn resolved(stored: Option<&str>, fallback: &str) -> String {
    match stored.and_then(crate::config::trimmed_or_none) {
        Some(value) => value,
        None => format!("{fallback} (default)"),
    }
}

fn catalogue_line(stored: Option<&str>, fallback: &str, detail: Detail) -> String {
    let Some(models) = stored
        .map(crate::config::parse_newline_list)
        .filter(|models| !models.is_empty())
    else {
        return format!("{fallback} (default)");
    };
    if matches!(detail, Detail::Full { .. }) {
        return models.join(", ");
    }
    let shown: Vec<String> = models
        .iter()
        .take(SUMMARY_MODELS)
        .map(|model| crate::util::cut_bytes(model, SUMMARY_MODEL_BYTES))
        .collect();
    let mut line = format!(
        "{} model{}: {}",
        models.len(),
        if models.len() == 1 { "" } else { "s" },
        shown.join(", ")
    );
    if models.len() > shown.len() {
        line.push_str(", …");
    }
    line
}

/// Set one setting and report what it did; the change lands at once. A value whose read-back would
/// not fit one whole answer is refused before anything is written.
pub(crate) async fn set(name: &str, value: &str) -> anyhow::Result<String> {
    let name = name.trim();
    let value = value.trim();
    let answer = if let Some(model) = order_model(name) {
        let model = model.trim();
        anyhow::ensure!(!model.is_empty(), "{}", provider_order_usage());
        // The answer is measured before the write, with the inert sentence a custom chat endpoint
        // appends.
        let planned = routing_answer(
            name,
            value.is_empty(),
            &order_answer(&CONFIG.snapshot(), model, value),
        );
        ensure_answer_fits(name, planned.len())?;
        let stored = crate::config::persist_settled_routing_order(model, value).await?;
        // The effective order, not the row: a cleared row falls back to the product's own order.
        routing_answer(
            name,
            stored.is_empty(),
            &effective_order(&CONFIG.snapshot(), model),
        )
    } else {
        Setting::parse(name)
            .ok_or_else(|| unknown_setting(name))?
            .set(value)
            .await?
    };
    whole_answer(name, answer)
}

impl Setting {
    /// Write the setting. A variant with nothing to apply is stored as its own row by the fallback.
    async fn set(self, value: &str) -> anyhow::Result<String> {
        // Only a value `get` prints whole has to fit one answer: a credential reads back as a hint
        // whatever it holds.
        if !self.is_secret() {
            ensure_reads_back_whole(self.name(), value)?;
        }
        match self {
            // The provider's rows are written by [`crate::setup`], which validates them.
            Self::ProviderKey | Self::ProviderEndpoint => {
                anyhow::ensure!(
                    !value.is_empty(),
                    "usage: `{}` cannot be cleared by `set` — {} (see the `reference` action)",
                    self.name(),
                    if self == Self::ProviderKey {
                        "give it a value"
                    } else {
                        "`setup` with `clear_provider_endpoint` settles back to OpenRouter's own"
                    }
                );
                let report = crate::setup::run(&serde_json::json!({ self.name(): value })).await?;
                // The value first, the way every other `set` answers; `setup`'s own report follows.
                Ok(answer_with_report(
                    self.name(),
                    &settled_description(self).await,
                    &report,
                ))
            }
            // A custom endpoint's key names nothing on its own: `setup` writes it with its
            // endpoint.
            Self::ProviderEndpointKey => bail!(
                "usage: `provider_endpoint_key` is written with its endpoint — call `setup` with \
                 both `provider_endpoint` and `provider_endpoint_key` (see the `reference` action)"
            ),
            Self::TelegramApiId | Self::TelegramApiHash => {
                set_telegram_credential(self, value).await
            }
            Self::ImageGenModels => set_catalogue(self, value, true).await,
            Self::VideoModels => set_catalogue(self, value, false).await,
            Self::WebSearchProvider => set_search_provider(value).await,
            Self::TelegramLocalServer => set_local_mode(value).await,
            Self::VoiceEnabled => set_switch(self, value, apply_voice_toggle).await,
            Self::TtsEnabled => set_switch(self, value, apply_speech_output_toggle).await,
            Self::Autoupdate => set_autoupdate(value).await,
            Self::Autolaunch => set_autolaunch(value).await,
            other => set_stored_string(other, value).await,
        }
    }
}

/// What [`get`] answers for `setting`: its effective value, defaults resolved. Every write answers
/// with this too.
async fn settled_description(setting: Setting) -> String {
    setting.describe(&CONFIG.snapshot(), Detail::SETTLED).await
}

async fn settled_line(setting: Setting) -> String {
    read_back_line(setting.name(), &settled_description(setting).await)
}

/// A setting whose whole effect is its row: persist it and report the effective value.
async fn set_stored_string(setting: Setting, value: &str) -> anyhow::Result<String> {
    crate::config::persist_settled_string_field(setting.name(), value).await?;
    Ok(settled_line(setting).await)
}

/// How many models a catalogue takes, and how long one name may be: a model-driven `set` could
/// otherwise store an arbitrarily long row.
const MAX_CATALOGUE_ENTRIES: usize = 32;
const MAX_MODEL_NAME_CHARS: usize = 128;

/// A media catalogue: newline- or comma-separated model names; empty restores the default. Image
/// models are checked against the catalogue and one it does not hold is REFUSED, but the check
/// fails open, so an outage never blocks a save. Video models are a free list.
async fn set_catalogue(setting: Setting, value: &str, validate: bool) -> anyhow::Result<String> {
    let name = setting.name();
    let models: Vec<String> = value
        .split(['\n', ','])
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_string)
        .collect();
    anyhow::ensure!(
        models.len() <= MAX_CATALOGUE_ENTRIES,
        "usage: `{name}` takes at most {MAX_CATALOGUE_ENTRIES} models — got {} (see the \
         `reference` action)",
        models.len()
    );
    if let Some(long) = models
        .iter()
        .find(|model| model.chars().count() > MAX_MODEL_NAME_CHARS)
    {
        bail!(
            "usage: `{name}` takes model names of at most {MAX_MODEL_NAME_CHARS} characters — \
             '{}' is {} (see the `reference` action)",
            crate::util::truncate(long, 24),
            long.chars().count()
        );
    }
    // The answer joins with `, `, and so does `get`, so the bound is measured on what both print.
    let joined = models.join(", ");
    ensure_reads_back_whole(name, &joined)?;
    if validate {
        for model in &models {
            crate::tools::media_catalog::image::validate_image_model(model).await?;
        }
    }
    let stored = models.join("\n");
    crate::config::persist_settled_string_field(name, &stored).await?;
    let effective = crate::config::parse_newline_list(&stored);
    Ok(if effective.is_empty() {
        // A cleared catalogue is not an empty answer: report the default now in use.
        format!(
            "{name} cleared — the default model is in use: {}",
            settled_description(setting).await
        )
    } else {
        settled_line(setting).await
    })
}

/// A local Telegram Bot API server's credential: shape-checked before the row is written; an empty
/// value clears the row.
async fn set_telegram_credential(setting: Setting, value: &str) -> anyhow::Result<String> {
    if !value.is_empty() {
        let shape = if setting == Setting::TelegramApiId {
            crate::telegram_bot_api::parse_api_id(value)
        } else {
            crate::telegram_bot_api::parse_api_hash(value)
        };
        if let Err(problem) = shape {
            bail!("usage: {}: {problem}", setting.name());
        }
    }
    set_stored_string(setting, value).await
}

async fn set_search_provider(value: &str) -> anyhow::Result<String> {
    use crate::tools::web_search::WebSearchBackend;
    let provider = value.to_ascii_lowercase();
    anyhow::ensure!(
        matches!(
            provider.as_str(),
            "" | "auto" | "automatic" | WebSearchBackend::DEEPSEEK | WebSearchBackend::EXA
        ),
        "usage: web_search_provider must be `{}`, `{}`, `auto` (automatic), or empty for \
         automatic — got '{value}' (see the `reference` action)",
        WebSearchBackend::DEEPSEEK,
        WebSearchBackend::EXA
    );
    let stored = if matches!(provider.as_str(), "auto" | "automatic") {
        ""
    } else {
        provider.as_str()
    };
    crate::config::persist_settled_string_field(CONFIG_KEY_WEB_SEARCH_PROVIDER, stored).await?;
    Ok(settled_line(Setting::WebSearchProvider).await)
}

/// The local Bot API mode is an action, not a value: it journals a switch and answers at once. The
/// credentials and the bot token must be in place first. The answer never claims a switch that was
/// not started, and the side being served is read BEFORE the request.
async fn set_local_mode(value: &str) -> anyhow::Result<String> {
    let Some(target) = crate::telegram_bot_api::Mode::parse(value) else {
        bail!(
            "usage: telegram_local_server must be `local` or `cloud` — got '{value}' (see the \
             `reference` action)"
        );
    };
    let serving = crate::telegram_bot_api::status().serving;
    if crate::telegram_bot_api::request_switch(target).await? {
        Ok(format!(
            "Switch to the {} server requested; the bot is served from {} until it arrives. \
             `get telegram_local_server` reports both.",
            target.as_str(),
            serving.as_str()
        ))
    } else {
        // `false` is the settled answer: that side is already in force, so the served side is it.
        Ok(format!(
            "The bot is already served from the {} server; nothing was switched.",
            serving.as_str()
        ))
    }
}

async fn set_switch<F, Fut>(setting: Setting, value: &str, apply: F) -> anyhow::Result<String>
where
    F: FnOnce(bool) -> Fut,
    Fut: std::future::Future<Output = Result<(), String>>,
{
    let enabled = parse_switch(value)?;
    apply(enabled).await.map_err(|e| anyhow!("{e}"))?;
    Ok(settled_line(setting).await)
}

async fn set_autoupdate(value: &str) -> anyhow::Result<String> {
    let enabled = parse_switch(value)?;
    if !autoupdate_available() {
        bail!(
            "usage: `{CONFIG_KEY_AUTOUPDATE}` cannot be changed here — {AUTOUPDATE_INERT}: the \
             release pipeline did not deliver this copy, so update it the way it was installed \
             (see the `reference` action)"
        );
    }
    crate::config::persist_settled_string_field(
        CONFIG_KEY_AUTOUPDATE,
        if enabled { "true" } else { "false" },
    )
    .await?;
    if enabled {
        crate::self_update::nudge_update_tick();
    }
    Ok(read_back_line(CONFIG_KEY_AUTOUPDATE, on_off(enabled)))
}

async fn set_autolaunch(value: &str) -> anyhow::Result<String> {
    let enabled = parse_switch(value)?;
    if !autolaunch_available() {
        bail!(
            "usage: `{CONFIG_KEY_AUTOLAUNCH}` cannot be changed here — {AUTOLAUNCH_INERT} (see the \
             `reference` action)"
        );
    }
    // The decision is saved before the registration is applied, so a refused registration leaves
    // the choice standing — but the call fails and says both halves. A save that never landed is
    // its own failure: nothing was kept, so the answer must not claim otherwise.
    match apply_autolaunch(enabled).await {
        // The same line the read-back answers, the OS's own answer included.
        Ok(registered) => Ok(read_back_line(
            CONFIG_KEY_AUTOLAUNCH,
            &autolaunch_line(enabled, registered.into()),
        )),
        Err(AutolaunchFailure {
            saved: false,
            message,
        }) => Err(anyhow!("{message}")),
        Err(AutolaunchFailure {
            saved: true,
            message,
        }) => bail!(
            "{}",
            read_back_line(
                CONFIG_KEY_AUTOLAUNCH,
                &format!(
                    "{} was saved, but {message}",
                    autolaunch_line(enabled, Registration::NotRead)
                )
            )
        ),
    }
}

// --- Switch side effects ------------------------------------------------------------------

/// One switch is applied at a time — its row and the pipeline it moves — so two rapid toggles
/// cannot interleave.
static SWITCH: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Move the voice pipeline to `enabled`: its own state first (it survives a restart), then the
/// command. "Not running" is not "off": a pipeline that starts later reads the stored state.
pub(crate) fn sync_voice_state(enabled: bool) {
    crate::audio::voice::set_enabled(enabled);
    let _ = crate::audio::voice::send_command(if enabled {
        crate::audio::voice::VoiceCommand::StartListening
    } else {
        crate::audio::voice::VoiceCommand::StopListening
    });
}

/// The wake-word switch: one refusal — an enrolment the current encoder cannot score — then the
/// row, then the pipeline.
pub(crate) async fn apply_voice_toggle(enabled: bool) -> Result<(), String> {
    let _applied = SWITCH.lock().await;
    if enabled && crate::audio::voice::enrollment_unusable() {
        return Err(
            "the stored wake-word enrolment cannot be scored by this build's encoder, so voice \
             cannot be turned on"
                .to_string(),
        );
    }
    // The row first, so a failed write leaves the pipeline exactly where it was.
    write_switch_row(CONFIG_KEY_VOICE_ENABLED, enabled).await?;
    sync_voice_state(enabled);
    Ok(())
}

/// The spoken-replies switch: the row, then the audio output and the model chain when turning on.
pub(crate) async fn apply_speech_output_toggle(enabled: bool) -> Result<(), String> {
    let _applied = SWITCH.lock().await;
    write_switch_row(CONFIG_KEY_TTS_ENABLED, enabled).await?;
    if !enabled {
        return Ok(());
    }
    // One attempt now, on a blocking thread, so the row and the next phrase see its result.
    let _ = tokio::task::spawn_blocking(crate::audio::output::ensure_audio_output).await;
    if crate::speech::synth::state() != crate::util::model_state::ModelState::Ready {
        crate::speech::synth::retry();
    }
    Ok(())
}

/// A switch's row: `"true"` when on, absent when off (`non_empty` then reads it as off).
async fn write_switch_row(key: &str, enabled: bool) -> Result<(), String> {
    let store = crate::config_db::store();
    let result = if enabled {
        store.set_kv(key, "true").await
    } else {
        store.delete_kv(key).await
    };
    result.map_err(|e| e.to_string())?;
    let _ = CONFIG.set_string_field(key, if enabled { "true" } else { "" });
    Ok(())
}

/// The OS's own answer on the login registration, read together with the mask that overrides it.
pub(crate) async fn read_login_registration() -> crate::autostart::LoginRead {
    tokio::task::spawn_blocking(crate::autostart::read_login)
        .await
        .unwrap_or(crate::autostart::LoginRead {
            registered: None,
            mask: None,
        })
}

/// Save the start-at-login decision. Saved before the registration is applied, so a refused
/// registration never loses the choice.
async fn save_autolaunch(enabled: bool) -> Result<(), String> {
    crate::config::persist_settled_string_field(
        CONFIG_KEY_AUTOLAUNCH,
        if enabled { "true" } else { "false" },
    )
    .await
    .map_err(|e| format!("`{CONFIG_KEY_AUTOLAUNCH}` could not be saved: {e:#}"))?;
    Ok(())
}

/// Apply the decision to the system's own login registration; `None` = the OS did not say.
async fn register_at_login(enabled: bool) -> Result<Option<bool>, String> {
    tokio::task::spawn_blocking(move || crate::autostart::set_enabled(enabled))
        .await
        .map_err(|e| format!("the login registration could not be changed: {e}"))?
        .map_err(|e| format!("the login registration could not be changed: {e:#}"))
}

/// Why start-at-login did not take effect, and whether the decision had already landed.
pub(crate) struct AutolaunchFailure {
    saved: bool,
    pub(crate) message: String,
}

/// Save the decision, then apply it to the OS login registration; either half can fail.
pub(crate) async fn apply_autolaunch(enabled: bool) -> Result<Option<bool>, AutolaunchFailure> {
    if let Err(message) = save_autolaunch(enabled).await {
        return Err(AutolaunchFailure {
            saved: false,
            message,
        });
    }
    register_at_login(enabled)
        .await
        .map_err(|message| AutolaunchFailure {
            saved: true,
            message,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_credential_read_back_is_a_hint_and_never_the_value() {
        assert_eq!(mask(None), "not set");
        assert_eq!(mask(Some("   ")), "not set");
        assert_eq!(mask(Some("short")), "set");
        let key = "sk-or-v1-0123456789abcdef";
        let masked = mask(Some(key));
        assert_eq!(masked, "set (…cdef)");
        assert!(!masked.contains(key) && !masked.contains("0123456789"));
    }

    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn the_summary_names_every_setting_but_no_credential() {
        let summary = list().await;
        for setting in Setting::all() {
            let named = summary.contains(&format!("{} = ", setting.name()));
            assert_eq!(
                named,
                !setting.is_secret(),
                "`list` named `{}` when it should {}",
                setting.name(),
                if setting.is_secret() { "not" } else { "have" }
            );
        }
    }

    #[tokio::test]
    async fn the_summary_fits_the_tool_output_budget() {
        // Four bytes per character: a character-measured budget would pass while the bytes
        // overflowed.
        let wide = "😀";
        assert_eq!(
            wide.len(),
            4,
            "the widest character is what this test needs"
        );
        let model = wide.repeat(MAX_MODEL_NAME_CHARS);
        let catalogue = vec![model; MAX_CATALOGUE_ENTRIES].join("\n");
        let config = ConfigData {
            image_gen_models: Some(catalogue.clone()),
            video_models: Some(catalogue),
            manager_model: Some(wide.repeat(MAX_MODEL_NAME_CHARS * 4)),
            worker_model: Some(format!("{}w", wide.repeat(MAX_MODEL_NAME_CHARS * 4))),
            provider_endpoint: Some(wide.repeat(MAX_MODEL_NAME_CHARS * 4)),
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };

        let listing = summary(&config).await;
        assert_eq!(
            crate::util::truncate_tool_output(&listing),
            listing,
            "the summary must arrive whole — the framework's own cut must not touch it"
        );
        assert!(
            listing.len() <= crate::util::TOOL_OUTPUT_BUDGET_BYTES,
            "the summary must arrive whole, got {} bytes",
            listing.len()
        );
        for line in listing.lines() {
            assert!(
                line.len() <= SUMMARY_LINE_BYTES,
                "every line is bounded in bytes, got {}: {line}",
                line.len()
            );
        }

        let line = listing
            .lines()
            .find(|line| line.starts_with("image_gen_models = "))
            .expect("the summary names the image catalogue");
        assert!(
            line.contains(&format!("{MAX_CATALOGUE_ENTRIES} models: ")),
            "a catalogue is its count: {line}"
        );
        assert!(
            line.contains(wide),
            "and the first few models, clipped on a character boundary: {line}"
        );
        assert!(line.contains('…'), "and marks the rest as left out: {line}");

        let single = summary(&ConfigData {
            image_gen_models: Some("acme/image".to_string()),
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        })
        .await;
        assert!(
            single.contains("image_gen_models = 1 model: acme/image"),
            "a one-entry catalogue reads in the singular: {single}"
        );
    }

    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn a_value_too_long_to_read_back_is_refused() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        set("manager_model", "").await.expect("settle the slot");

        let long = "😀".repeat(MAX_READ_BACK_BYTES / 4);
        for name in ["manager_model", "video_models"] {
            let refused = set(name, &long).await.unwrap_err().to_string();
            assert!(
                refused.contains("cannot be stored") && refused.contains("`reference` action"),
                "a value `get` could not deliver whole is refused, naming the reference: {refused}"
            );
        }

        // A credential reads back as a hint, so the bound cannot apply to it.
        set("exa_key", &long)
            .await
            .expect("a credential is never read back whole");
        let hint = get("exa_key").await.expect("a masked read-back");
        assert!(hint.len() < 64, "a credential reads back as a hint: {hint}");
        set("exa_key", "").await.expect("settle the key");

        assert!(
            get("manager_model").await.unwrap().contains("(default)"),
            "a refused value never lands"
        );

        // A row another surface left too long — the window has no such bound — is refused rather
        // than returned in half.
        crate::config::persist_settled_string_field(CONFIG_KEY_MANAGER_MODEL, &long)
            .await
            .expect("a row another surface could have written");
        let refused = get("manager_model").await.unwrap_err().to_string();
        assert!(
            refused.contains("longer than one read-back") && refused.contains("`reference` action"),
            "a stored value `get` cannot deliver whole is refused: {refused}"
        );
        crate::config::persist_settled_string_field(CONFIG_KEY_MANAGER_MODEL, "")
            .await
            .expect("settle the slot");
    }
}
