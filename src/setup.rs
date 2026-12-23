//! One setup path for a running instance: `mahbot config setup`, and the `setup` action of the
//! `config` tool that command line carries into the instance.
//!
//! It is the whole of "put this install's credentials and its owner in place" in one call: the
//! model provider (an OpenRouter key, or a custom OpenAI-compatible endpoint with an optional key),
//! the Telegram bot token, and which account is the owner. It changes only what the call named, so
//! it is idempotent; a run that names nothing reports the state and changes nothing but the
//! onboarding step a configured provider already earns.
//!
//! It is not a terminal UI and never becomes one: no prompt, no stdin, no loop — the whole
//! configuration is in the arguments, so one code path serves a script and a person. It
//! deliberately does not send the greeting the desktop onboarding flow ([`crate::onboarding`])
//! closes with.
//!
//! A run that fails partway still reports both halves: what landed, and the step it stopped at. The
//! same action serves the terminal command and the admin's Assistant, which on a server is the only
//! way in.
use crate::config::{
    CONFIG, CONFIG_KEY_PROVIDER_ENDPOINT, CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
    CONFIG_KEY_PROVIDER_KEY, OnboardingState,
};
use crate::users::ADMIN_USER_NAME;
use crate::users::telegram;
use crate::util::json::{get_bool, get_opt_str_strict};
use anyhow::Context as _;
use std::fmt::Write as _;
use std::time::Duration;

/// The action word the terminal command carries into the instance; the admin's Assistant calls it
/// as the `setup` action too.
pub(crate) const ACTION: &str = "setup";

/// OpenRouter's own key record: the one authenticated call that tells a known key from an unknown
/// one without a generation.
const OPENROUTER_KEY_CHECK: &str = "https://openrouter.ai/api/v1/key";

/// One round trip to a platform answering in milliseconds; a dead socket must not hold the command.
const KEY_CHECK_TIMEOUT: Duration = Duration::from_secs(10);

/// How many times a provider write's answer names the endpoint: the value line, the change, the
/// state, the warning and the URL inside it.
const ENDPOINT_MENTIONS: usize = 5;

/// The most a provider write's answer says besides the endpoint, in characters. The worst case
/// measures about 1 KB today, so one more honest sentence has room instead of silently tightening
/// the cap.
const REPORT_PROSE_CHARS: usize = 1800;

/// The longest custom endpoint a run accepts, in characters: one read-back's worth less the
/// report's prose, split across the mentions above. The settings route's answer carries the value
/// and the report whole, and its worst case stays inside this allowance. The reference states the
/// number, so a caller refused for it has somewhere to look. An error carries the URL
/// percent-encoded (up to 12 characters per 4-byte UTF-8 character), so a report that would not fit
/// is cut to the read-back budget rather than left to overflow it.
pub(crate) const MAX_ENDPOINT_CHARS: usize =
    (crate::settings::MAX_READ_BACK_CHARS - REPORT_PROSE_CHARS) / ENDPOINT_MENTIONS;

/// The arguments of one run: exactly the command line's flags.
#[derive(Debug, Default, PartialEq, Eq)]
struct SetupArgs {
    provider_key: Option<String>,
    provider_endpoint: Option<String>,
    provider_endpoint_key: Option<String>,
    clear_provider_endpoint: bool,
    telegram_token: Option<String>,
    owner: Option<String>,
    unbind_owner: bool,
}

/// One optional text argument. Absent or null is no input; a non-string is the reader's usage
/// error; blank text is refused rather than ignored, since a blank secret is never meant — and, for
/// the endpoint, because settling back to OpenRouter's own is a request of its own.
fn text_arg(args: &serde_json::Value, key: &str) -> anyhow::Result<Option<String>> {
    match get_opt_str_strict(args, key)? {
        Some(value) if value.trim().is_empty() => anyhow::bail!(
            "usage: argument \"{key}\" is blank — give it a value, or leave the argument out"
        ),
        Some(value) => Ok(Some(value.trim().to_string())),
        None => Ok(None),
    }
}

impl SetupArgs {
    fn parse(args: &serde_json::Value) -> anyhow::Result<Self> {
        let parsed = Self {
            provider_key: text_arg(args, "provider_key")?,
            provider_endpoint: text_arg(args, "provider_endpoint")?,
            provider_endpoint_key: text_arg(args, "provider_endpoint_key")?,
            clear_provider_endpoint: get_bool(args, "clear_provider_endpoint", false)?,
            telegram_token: text_arg(args, "telegram_token")?,
            owner: text_arg(args, "owner")?,
            unbind_owner: get_bool(args, "unbind_owner", false)?,
        };
        // A custom endpoint's key names nothing on its own, and binding and unbinding the owner are
        // one decision: each pair is refused rather than resolved by an invisible order.
        anyhow::ensure!(
            parsed.provider_endpoint.is_some() || parsed.provider_endpoint_key.is_none(),
            "usage: \"provider_endpoint_key\" needs \"provider_endpoint\" — a custom endpoint's key \
             is saved with the endpoint it belongs to"
        );
        if let Some(endpoint) = &parsed.provider_endpoint {
            let len = endpoint.chars().count();
            anyhow::ensure!(
                len <= MAX_ENDPOINT_CHARS,
                "usage: \"provider_endpoint\" takes at most {MAX_ENDPOINT_CHARS} characters — got \
                 {len} (see the `reference` action)"
            );
        }
        anyhow::ensure!(
            parsed.provider_endpoint_key.is_none()
                || parsed
                    .provider_endpoint
                    .as_deref()
                    .is_some_and(crate::config::is_custom_endpoint),
            "usage: \"provider_endpoint_key\" is a custom endpoint's own key — give it with a \
             \"provider_endpoint\" that is not OpenRouter's (an OpenRouter key goes in \
             \"provider_key\")"
        );
        anyhow::ensure!(
            !parsed.clear_provider_endpoint
                || (parsed.provider_endpoint.is_none() && parsed.provider_endpoint_key.is_none()),
            "usage: \"clear_provider_endpoint\" is the move back to OpenRouter's own — give it \
             alone, with no \"provider_endpoint\" or \"provider_endpoint_key\""
        );
        anyhow::ensure!(
            !(parsed.owner.is_some() && parsed.unbind_owner),
            "usage: \"owner\" and \"unbind_owner\" are one decision — give one or the other"
        );
        // The owner's shape is pure and cheap: a value that can never be a person is refused before
        // any provider or token write lands.
        if let Some(owner) = &parsed.owner {
            telegram::normalize(owner).map_err(|e| anyhow::anyhow!("usage: \"owner\": {e:#}"))?;
        }
        Ok(parsed)
    }
}

/// The provider as a run left it — one state, not three flags, since the endpoint's kind decides
/// which key is the chat credential.
#[derive(Debug)]
enum ProviderState {
    NotConfigured,
    OpenRouter,
    Custom { key: bool, openrouter_key: bool },
}

impl ProviderState {
    fn openrouter_key(&self) -> bool {
        match self {
            Self::NotConfigured => false,
            Self::OpenRouter => true,
            Self::Custom { openrouter_key, .. } => *openrouter_key,
        }
    }
}

/// The owner's binding as the run read it back — three outcomes, since "no binding" and
/// "unreadable" are not the same answer.
#[derive(Debug)]
enum OwnerBinding {
    None,
    Bound(String),
    Unreadable(String),
}

/// What one run did and found. Plain data, so the wording is testable without a store, provider or
/// network.
#[derive(Debug)]
struct Report {
    /// One line per change this run made, in the order it made them.
    changed: Vec<String>,
    warnings: Vec<String>,
    stopped: Option<String>,
    provider: ProviderState,
    endpoint: String,
    bot_token_saved: bool,
    bot: Option<String>,
    owner: OwnerBinding,
    onboarding: OnboardingState,
}

impl Report {
    fn provider_line(&self) -> String {
        let detail = match &self.provider {
            ProviderState::NotConfigured => return "  provider: not configured".to_string(),
            ProviderState::OpenRouter => "OpenRouter, key saved",
            ProviderState::Custom {
                key,
                openrouter_key,
            } => match (key, openrouter_key) {
                (true, true) => {
                    "custom endpoint, its own key saved, plus an OpenRouter key for media"
                }
                (false, true) => "custom endpoint, keyless, plus an OpenRouter key for media",
                (true, false) => "custom endpoint, its own key saved",
                (false, false) => "custom endpoint, keyless",
            },
        };
        format!("  provider: configured — {} ({detail})", self.endpoint)
    }

    fn bot_line(&self) -> String {
        match (&self.bot, self.bot_token_saved) {
            (Some(identity), _) => format!("  telegram bot: {identity}"),
            (None, true) => "  telegram bot: a token is saved; its identity is checked only by a \
                             run that saves it"
                .to_string(),
            (None, false) => "  telegram bot: no token saved".to_string(),
        }
    }

    fn owner_line(&self) -> String {
        match &self.owner {
            OwnerBinding::None => "  owner: no Telegram binding".to_string(),
            OwnerBinding::Bound(binding) => format!("  owner: {binding}"),
            OwnerBinding::Unreadable(e) => format!("  owner: could not be read back ({e})"),
        }
    }

    fn onboarding_line(&self) -> String {
        let state = match self.onboarding {
            OnboardingState::Finished => "finished",
            OnboardingState::Init => "still open — a provider credential finishes it",
        };
        format!("  onboarding: {state}")
    }

    /// The warnings, plus the gap that is not this run's failure: media generation rides the
    /// OpenRouter account, so a custom endpoint without its key leaves them unserved.
    fn notes(&self) -> Vec<String> {
        let mut notes = self.warnings.clone();
        if crate::config::is_custom_endpoint(&self.endpoint) && !self.provider.openrouter_key() {
            notes.push(
                "This instance uses a custom endpoint and no OpenRouter key is saved: media \
                 generation and editing need an OpenRouter key."
                    .to_string(),
            );
        }
        notes
    }

    /// What the caller does next. The last step is always the one the product cannot do: Telegram
    /// forbids a bot to open a conversation.
    fn next_steps(&self) -> Vec<String> {
        let mut steps = Vec::new();
        if matches!(self.provider, ProviderState::NotConfigured) {
            steps.push(
                "Set the model provider: mahbot config setup --provider-key @key.txt for an \
                 OpenRouter key, or --provider-endpoint URL [--provider-endpoint-key @key.txt] for \
                 a custom OpenAI-compatible endpoint."
                    .to_string(),
            );
        }
        if !self.bot_token_saved {
            steps.push(
                "Save the Telegram bot token from BotFather: mahbot config setup --telegram-token \
                 @token.txt."
                    .to_string(),
            );
        }
        if matches!(self.owner, OwnerBinding::None) {
            steps.push(
                "Bind your own Telegram account as the owner: mahbot config setup --owner \
                 ./@yourname (or --owner <numeric id>)."
                    .to_string(),
            );
        }
        if matches!(self.owner, OwnerBinding::Unreadable(_)) {
            steps.push(
                "Read the owner binding back with `mahbot config setup` (no arguments) — this run \
                 could not read it after its writes."
                    .to_string(),
            );
        }
        steps.push(format!(
            "Send /start to {} from the owner's Telegram account — a bot cannot start the \
             conversation itself, so nothing reaches you until that first message.",
            self.bot.as_deref().unwrap_or("the bot")
        ));
        steps
    }

    fn render(&self) -> String {
        let mut out = String::from("Changed:\n");
        if self.changed.is_empty() {
            out.push_str("  (nothing — this run changed nothing)\n");
        } else {
            for change in &self.changed {
                let _ = writeln!(out, "  - {change}");
            }
        }

        if let Some(stopped) = &self.stopped {
            out.push_str("\nStopped:\n");
            let _ = writeln!(out, "  - {stopped}");
            if self.changed.is_empty() {
                out.push_str("  Nothing was written before this step.\n");
            } else {
                out.push_str(
                    "  The changes listed above were applied; the run ended at this step.\n",
                );
            }
        }

        out.push_str("\nCurrent state:\n");
        let _ = writeln!(out, "{}", self.provider_line());
        let _ = writeln!(out, "{}", self.bot_line());
        let _ = writeln!(out, "{}", self.owner_line());
        let _ = writeln!(out, "{}", self.onboarding_line());

        let notes = self.notes();
        if !notes.is_empty() {
            out.push_str("\nWarnings:\n");
            for note in &notes {
                let _ = writeln!(out, "  - {note}");
            }
        }

        out.push_str("\nNext:\n");
        for step in self.next_steps() {
            let _ = writeln!(out, "  - {step}");
        }
        crate::util::cut_chars(&out, crate::settings::MAX_READ_BACK_CHARS)
    }
}

/// What a run says about the binding it just made: a number is a real address from the start, a
/// nickname is only that account's claim until it writes to the bot.
fn owner_binding_line(identifier: &str) -> String {
    let described = telegram::describe(identifier);
    if telegram::is_number(identifier) {
        format!("owner bound to {described}")
    } else {
        format!(
            "owner bound to {described} — accepted; the binding is confirmed at the first message \
             from that account, and the bot's reply there says so"
        )
    }
}

/// Whether OpenRouter answers the key: one authenticated `GET /key`. `Ok(true)` when it answered at
/// all (any status but 401/403 — the check is whether the key is known, not whether it has credit),
/// `Ok(false)` when refused, `Err` when nothing answered.
async fn openrouter_key_answers(key: &str) -> anyhow::Result<bool> {
    let client = crate::util::http::build_http_client(KEY_CHECK_TIMEOUT);
    let response = client
        .get(OPENROUTER_KEY_CHECK)
        .bearer_auth(key)
        .send()
        .await
        .context("OpenRouter could not be reached")?;
    let status = response.status();
    Ok(!(status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN))
}

/// Save the OpenRouter key and check it live. Saved first and checked after: the window never
/// rejects a key, so a failed check is a warning on a saved key.
async fn save_openrouter_key(
    key: &str,
    changed: &mut Vec<String>,
    warnings: &mut Vec<String>,
) -> anyhow::Result<()> {
    if CONFIG.provider_key().as_deref() == Some(key) {
        return Ok(());
    }
    crate::config::persist_settled_string_field(CONFIG_KEY_PROVIDER_KEY, key).await?;
    changed.push("OpenRouter key saved".to_string());
    match openrouter_key_answers(key).await {
        Ok(true) => {}
        Ok(false) => warnings.push(
            "The key was saved, but OpenRouter does not accept it: the Assistant cannot answer \
             until a working key is saved."
                .to_string(),
        ),
        Err(e) => warnings.push(format!(
            "The key was saved, but OpenRouter could not be reached to check it ({e:#}): the \
             Assistant cannot answer until a working key is saved."
        )),
    }
    Ok(())
}

fn is_key_row_set() -> bool {
    CONFIG
        .provider_endpoint_key()
        .is_some_and(|key| !key.trim().is_empty())
}

/// What became of the custom key row an endpoint write drops, best effort — said only where a
/// removal was attempted and only as far as the row's state can prove. A custom endpoint rewritten
/// to another keeps its key, so it earns no sentence.
#[derive(PartialEq, Eq, Debug)]
enum KeyRowFate {
    Dropped,
    /// The delete failed: the orphan is harmless but still on disk, and the answer says so rather
    /// than claiming a delete.
    LeftBehind,
}

impl KeyRowFate {
    const fn with_endpoint(self) -> &'static str {
        match self {
            Self::Dropped => ", and its key was dropped with it",
            Self::LeftBehind => ", but its key row could not be removed and is left behind",
        }
    }
}

fn key_row_fate(dropped: bool, had_key: bool, still_set: bool) -> Option<KeyRowFate> {
    match (dropped, had_key, still_set) {
        (true, true, false) => Some(KeyRowFate::Dropped),
        (true, true, true) => Some(KeyRowFate::LeftBehind),
        _ => None,
    }
}

/// Persist the provider arguments. The endpoint arm is the live reachability check: persisting it
/// runs the provider warmup, keyless included. A write that leaves the value in force is not a
/// change.
async fn apply_provider(
    args: &SetupArgs,
    changed: &mut Vec<String>,
    warnings: &mut Vec<String>,
) -> anyhow::Result<()> {
    if args.clear_provider_endpoint {
        let before = crate::config::effective_chat_endpoint(&CONFIG.snapshot());
        let custom = crate::config::is_custom_endpoint(&before);
        let had_key = is_key_row_set();
        if custom {
            crate::config::persist_settled_string_field(CONFIG_KEY_PROVIDER_ENDPOINT, "").await?;
            let fate = key_row_fate(true, had_key, is_key_row_set());
            changed.push(match fate {
                Some(fate) => format!(
                    "custom endpoint cleared — back to OpenRouter's own{}",
                    fate.with_endpoint()
                ),
                None => "custom endpoint cleared — back to OpenRouter's own".to_string(),
            });
        } else if had_key {
            crate::config::persist_settled_string_field(CONFIG_KEY_PROVIDER_ENDPOINT_KEY, "")
                .await?;
            changed.push("nothing changed about the endpoint; its key row was removed".to_string());
        }
    }
    if let Some(endpoint) = &args.provider_endpoint {
        // The endpoint before its key: it is validated before it is written, so a refused URL stops
        // the run with nothing saved. A keyless custom endpoint is a state this module reports, so
        // a refused key after a good endpoint is no worse.
        let before = crate::config::effective_chat_endpoint(&CONFIG.snapshot());
        if before != endpoint.trim() {
            let had_key = is_key_row_set();
            let outcome =
                crate::config::persist_settled_string_field(CONFIG_KEY_PROVIDER_ENDPOINT, endpoint)
                    .await?;
            let after = crate::config::effective_chat_endpoint(&CONFIG.snapshot());
            if after != before {
                let dropped = !crate::config::is_custom_endpoint(&after);
                changed.push(format!(
                    "provider endpoint set to {after}{}",
                    key_row_fate(dropped, had_key, is_key_row_set())
                        .map_or("", KeyRowFate::with_endpoint)
                ));
            }
            warnings.extend(outcome.warning);
        }
        if let Some(key) = &args.provider_endpoint_key
            && CONFIG.provider_endpoint_key().as_deref() != Some(key.as_str())
        {
            crate::config::persist_settled_string_field(CONFIG_KEY_PROVIDER_ENDPOINT_KEY, key)
                .await?;
            changed.push("custom endpoint key saved".to_string());
        }
    }
    if let Some(key) = &args.provider_key {
        save_openrouter_key(key, changed, warnings).await?;
    }
    Ok(())
}

/// Save the bot token and name the bot it belongs to. The save carries the window's live check — a
/// changed token is validated, an unchanged one is no write and no probe — and that check answers
/// with the bot's identity, so naming it costs no second call. A local server that is not up yet
/// leaves the token unchecked.
async fn apply_telegram_token(
    token: &str,
    changed: &mut Vec<String>,
    warnings: &mut Vec<String>,
    bot: &mut Option<String>,
) -> anyhow::Result<()> {
    if CONFIG.telegram_bot_token().as_deref() == Some(token) {
        return Ok(());
    }
    *bot = crate::config::persist_credential(crate::config::CONFIG_KEY_TELEGRAM_BOT_TOKEN, token)
        .await?;
    changed.push("Telegram bot token saved".to_string());
    if bot.is_none() {
        warnings.push(
            "The Telegram bot token was saved, but its identity could not be checked now: the \
             local Bot API server has no endpoint yet, so the bot cannot be named."
                .to_string(),
        );
    }
    Ok(())
}

/// Every write one run makes, in order, each recorded as it lands; a failing step ends the run
/// where it is.
async fn apply(
    args: &SetupArgs,
    changed: &mut Vec<String>,
    warnings: &mut Vec<String>,
    bot: &mut Option<String>,
) -> anyhow::Result<()> {
    apply_provider(args, changed, warnings).await?;

    if let Some(token) = &args.telegram_token {
        apply_telegram_token(token, changed, warnings, bot).await?;
    }

    if args.unbind_owner && telegram::unbind(ADMIN_USER_NAME).await? {
        changed.push("owner Telegram binding removed".to_string());
    }
    if let Some(value) = &args.owner {
        let rebound = telegram::rebind_for_admin(value).await?;
        if rebound.changed {
            changed.push(owner_binding_line(&rebound.identifier));
        }
    }

    if crate::config::provider_configured() && CONFIG.onboarding_stage() == OnboardingState::Init {
        crate::onboarding::finish_onboarding().await?;
        changed.push("onboarding finished".to_string());
    }
    Ok(())
}

/// Run the setup for the arguments given and render what it did. The same call serves `mahbot
/// config setup` and the tool's `setup` action: the admin's Assistant may write the provider
/// credential too — on a server it is the only way in, and it has a shell anyway.
pub(crate) async fn run(args: &serde_json::Value) -> anyhow::Result<String> {
    let args = SetupArgs::parse(args)?;

    let mut changed: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut bot = None;
    let stopped = apply(&args, &mut changed, &mut warnings, &mut bot)
        .await
        .err()
        .map(|e| format!("{e:#}"));

    let config = CONFIG.snapshot();
    let endpoint = crate::config::effective_chat_endpoint(&config);
    let openrouter_key = config.provider_key.is_some();
    let provider = if !crate::config::provider_configured() {
        ProviderState::NotConfigured
    } else if crate::config::is_custom_endpoint(&endpoint) {
        ProviderState::Custom {
            key: config.provider_endpoint_key.is_some(),
            openrouter_key,
        }
    } else {
        ProviderState::OpenRouter
    };
    let report = Report {
        changed,
        warnings,
        stopped,
        provider,
        endpoint,
        bot_token_saved: config.telegram_bot_token.is_some(),
        bot,
        // Read back after the writes, never with `?`: a store failure must not replace the report
        // of what landed.
        owner: match telegram::binding(ADMIN_USER_NAME).await {
            Ok(Some(identifier)) => OwnerBinding::Bound(telegram::describe(&identifier)),
            Ok(None) => OwnerBinding::None,
            Err(e) => OwnerBinding::Unreadable(format!("{e:#}")),
        },
        onboarding: CONFIG.onboarding_stage(),
    };
    if report.stopped.is_some() {
        anyhow::bail!("{}", report.render());
    }
    Ok(report.render())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A report as a run leaves it with nothing to warn about.
    fn report() -> Report {
        Report {
            changed: Vec::new(),
            warnings: Vec::new(),
            stopped: None,
            provider: ProviderState::OpenRouter,
            endpoint: "https://openrouter.ai/api/v1".to_string(),
            bot_token_saved: true,
            bot: None,
            owner: OwnerBinding::Bound("@owner".to_string()),
            onboarding: OnboardingState::Finished,
        }
    }

    #[test]
    fn an_endpoint_too_long_for_one_read_back_is_refused() {
        let prefix = "https://acme.invalid/";
        let longest = format!(
            "{prefix}{}",
            "😀".repeat(MAX_ENDPOINT_CHARS - prefix.chars().count())
        );
        assert_eq!(longest.chars().count(), MAX_ENDPOINT_CHARS);
        assert!(
            longest.len() > MAX_ENDPOINT_CHARS,
            "the multibyte fixture exercises the character bound, not a byte one"
        );
        assert!(SetupArgs::parse(&json!({ "provider_endpoint": longest })).is_ok());
        let long = format!("{longest}😀");
        let refused = SetupArgs::parse(&json!({ "provider_endpoint": long }))
            .unwrap_err()
            .to_string();
        assert!(
            refused.contains(&format!("at most {MAX_ENDPOINT_CHARS} characters"))
                && refused.contains("`reference` action"),
            "the refusal says the limit and where it is written down: {refused}"
        );
        assert!(
            crate::settings::config_reference()
                .contains(&format!("capped at {MAX_ENDPOINT_CHARS} characters")),
            "the reference never states the custom endpoint's {MAX_ENDPOINT_CHARS} characters"
        );
    }

    #[test]
    fn a_worst_case_report_stays_within_one_read_back() {
        let prefix = "https://acme.invalid/";
        let endpoint = format!(
            "{prefix}{}",
            "😀".repeat(MAX_ENDPOINT_CHARS - prefix.chars().count())
        );
        // A percent-encoded 4-byte UTF-8 character is 12 characters in an error message.
        let encoded = "%F0%9F%98%80".repeat(MAX_ENDPOINT_CHARS);
        let rendered_report = Report {
            endpoint: endpoint.clone(),
            warnings: vec![format!("could not reach {encoded}")],
            ..report()
        }
        .render();
        assert!(
            rendered_report.chars().count() <= crate::settings::MAX_READ_BACK_CHARS,
            "the report stays inside one read-back: {} characters",
            rendered_report.chars().count()
        );
        assert!(
            rendered_report.ends_with('…'),
            "a report cut for the budget is marked: {rendered_report}"
        );
        let answer =
            crate::settings::answer_with_report("provider_endpoint", &endpoint, &rendered_report);
        assert!(
            answer.chars().count() <= crate::settings::MAX_READ_BACK_CHARS,
            "the settings answer stays inside one read-back: {} characters",
            answer.chars().count()
        );
        assert!(
            answer.ends_with('…'),
            "the composed answer is cut to fit and marked: {answer}"
        );
    }

    /// The command's flags are not a list of its own to drift from the parser: every flag is an
    /// argument [`SetupArgs::parse`] reads, and it reads no argument the command line cannot fill.
    #[test]
    fn the_terminal_flags_are_exactly_what_the_parser_reads() {
        let operation = crate::cli::FAMILIES
            .iter()
            .find(|family| family.tool == "config")
            .and_then(|family| match family.surface {
                crate::cli::Surface::Operations(operations) => operations
                    .iter()
                    .find(|operation| operation.action == Some(ACTION)),
                crate::cli::Surface::Standalone(_) => None,
            })
            .expect("the command line exposes 'mahbot config setup'");
        let empty = SetupArgs::parse(&json!({})).unwrap();
        let probes = [
            ("provider_key", json!("sk-or-v1-x"), json!({})),
            (
                "provider_endpoint",
                json!("https://llm.example/v1"),
                json!({}),
            ),
            (
                "provider_endpoint_key",
                json!("local-key"),
                json!({ "provider_endpoint": "https://llm.example/v1" }),
            ),
            ("clear_provider_endpoint", json!(true), json!({})),
            ("telegram_token", json!("1:A"), json!({})),
            ("owner", json!("12345"), json!({})),
            ("unbind_owner", json!(true), json!({})),
        ];
        for (name, value, beside) in &probes {
            let mut args = beside.clone();
            args[*name] = value.clone();
            let parsed = SetupArgs::parse(&args)
                .unwrap_or_else(|e| panic!("the parser must read '{name}': {e}"));
            assert_ne!(parsed, empty, "the parser ignores '{name}'");
        }
        let mut declared: Vec<&str> = operation.flags.iter().map(|flag| flag.arg).collect();
        let mut read: Vec<&str> = probes.iter().map(|(name, _, _)| *name).collect();
        declared.sort_unstable();
        read.sort_unstable();
        assert_eq!(
            declared, read,
            "the command line's flags must be exactly the arguments the parser reads"
        );
    }

    #[test]
    fn an_unreadable_owner_is_not_reported_as_absent() {
        let unreadable = Report {
            owner: OwnerBinding::Unreadable("disk i/o error".to_string()),
            ..report()
        }
        .render();
        assert!(
            unreadable.contains("owner: could not be read back (disk i/o error)"),
            "{unreadable}"
        );
        assert!(
            !unreadable.contains("owner: no Telegram binding"),
            "{unreadable}"
        );
        assert!(
            !unreadable.contains("Bind your own Telegram account"),
            "a failed read is not a missing binding: {unreadable}"
        );
        assert!(
            unreadable.contains("Read the owner binding back"),
            "{unreadable}"
        );
    }
}
