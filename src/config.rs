//! Configuration: hardcoded defaults here, overlayed from `core.db` by [`crate::config_db`]:
//! [`load_or_init`] seeds `ConfigData::STRUCT_FIELDS_DEFAULT` into [`CONFIG`], then
//! [`reload_from_db`] overlays persisted values.
//!
//! Two **independent** chains — a `config_kv` entry cannot override a per-model routing and vice
//! versa. KV: `config_kv` table → hardcoded `const`, covering the `string_config_fields!` fields
//! and the two model slots; an absent key stays `None`, so the accessor resolves its fallback.
//! Routing: `config_model_routing` row → [`default_slot_routing`] (chat) or
//! [`default_media_routing`] (media), the model's provider **priority list**, not a preference
//! handed to the router — the product pins one entry per conversation and leaves it only after that
//! provider has been unavailable for five minutes ([`crate::providers::selection`]); an empty field
//! resolves to the whole built-in list. A chat slot's own list on the row (`manager_provider_order`
//! / `worker_provider_order`) wins while it names a provider slug, else the built-in default for
//! that slot's model answers. `provider_order` is a media model's stored override only.
//!
//! `provider_endpoint` is honored for chat at runtime and falls back to OpenRouter when unset;
//! `provider_endpoint_key` is its own optional key and is **only** ever sent to it. Media always
//! uses `DEFAULT_PROVIDER_ENDPOINT` + `provider_key` whatever the chat endpoint is.
//!
//! Unknown `config_kv` rows are ignored on reload; the settings path cannot create new ones.

use crate::Role;
use crate::util::{UnwrapPoison, strip_http_scheme};
use anyhow::{Context, Result};
use directories::UserDirs;
use std::path::PathBuf;
use std::sync::{OnceLock, RwLock, RwLockReadGuard};
use tokio::fs;

pub(crate) const DEFAULT_PROVIDER_ENDPOINT: &str = "https://openrouter.ai/api/v1";

/// The default chat model for both slots; it must be a model the provider catalogue serves.
pub(crate) const DEFAULT_CHAT_MODEL: &str = "deepseek/deepseek-v4.1-flash-1214";
pub(crate) const DEFAULT_MANAGER_MODEL: &str = DEFAULT_CHAT_MODEL;
pub(crate) const DEFAULT_WORKER_MODEL: &str = DEFAULT_CHAT_MODEL;

/// Every value a release ever compiled as a slot default, newest first: one stored verbatim was
/// never chosen, so [`migrate_old_default_models`] rewrites it on boot.
const OLD_DEFAULT_MANAGER_MODELS: &[&str] = &[
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash",
    "z-ai/glm-5.3-flash",
    "deepseek/deepseek-v4-flash-vision-exp",
    "deepseek/deepseek-v4-pro-0813",
];
const OLD_DEFAULT_WORKER_MODELS: &[&str] = &[
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4.1-flash",
    "deepseek/deepseek-v4-flash-vision-exp",
    "deepseek/deepseek-v4-flash-0731",
];
/// The image-generation model used unless another is configured.
pub(crate) const DEFAULT_IMAGE_GEN_MODEL: &str = "google/gemini-nano-banana-3";
/// The video-generation model used unless another is configured.
pub(crate) const DEFAULT_VIDEO_MODEL: &str = "google/gemini-omni-1.2-flash";
/// The public peer beacon document the product fetches unless another address is configured.
pub(crate) const DEFAULT_PEER_BEACON_URL: &str = "https://mahbot.com/beacon.json";

/// The two chat model slots: every role draws its model and provider priority from one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelSlot {
    Manager,
    Worker,
}

impl ModelSlot {
    pub const ALL: [Self; 2] = [Self::Manager, Self::Worker];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Manager => "manager",
            Self::Worker => "worker",
        }
    }

    /// The slot a settings key or field id names; the inverse of [`Self::as_str`].
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|slot| slot.as_str() == name)
    }

    /// The slot a role belongs to: the Manager group uses the manager slot, every other role the
    /// worker slot.
    #[must_use]
    pub const fn of(role: Role) -> Self {
        match role {
            Role::Manager
            | Role::Assistant
            | Role::Discovery
            | Role::Engineer
            | Role::Maintainer => Self::Manager,
            _ => Self::Worker,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelRouting {
    pub model: String,
    /// A media model's stored override: comma-separated provider slugs, highest priority first;
    /// never a preference to walk.
    pub provider_order: Option<String>,
    /// The manager slot's own list for this model; wins while non-empty.
    pub manager_provider_order: Option<String>,
    /// The worker slot's own list for this model; wins while non-empty.
    pub worker_provider_order: Option<String>,
}

impl ModelRouting {
    /// Find-or-push: update the fields `set_field` mutates on the entry matching `model`, or push
    /// one.
    pub(crate) fn upsert(
        routings: &mut Vec<ModelRouting>,
        model: impl Into<String>,
        set_field: impl FnOnce(&mut ModelRouting),
    ) {
        let model = model.into();
        if let Some(existing) = routings.iter_mut().find(|mr| mr.model == model) {
            set_field(existing);
        } else {
            let mut new = ModelRouting {
                model,
                provider_order: None,
                manager_provider_order: None,
                worker_provider_order: None,
            };
            set_field(&mut new);
            routings.push(new);
        }
    }

    #[must_use]
    pub(crate) fn slot_order(&self, slot: ModelSlot) -> Option<&str> {
        match slot {
            ModelSlot::Manager => self.manager_provider_order.as_deref(),
            ModelSlot::Worker => self.worker_provider_order.as_deref(),
        }
    }

    pub(crate) fn slot_order_mut(&mut self, slot: ModelSlot) -> &mut Option<String> {
        match slot {
            ModelSlot::Manager => &mut self.manager_provider_order,
            ModelSlot::Worker => &mut self.worker_provider_order,
        }
    }

    /// Whether any list is stored; an all-`None` row is no override.
    #[must_use]
    pub(crate) fn has_order(&self) -> bool {
        self.provider_order.is_some()
            || self.manager_provider_order.is_some()
            || self.worker_provider_order.is_some()
    }
}

/// The provider slugs an order names; empty entries are dropped, so a trailing comma is harmless.
#[must_use]
pub(crate) fn parse_provider_order(order: &str) -> Vec<String> {
    order
        .split(',')
        .map(str::trim)
        .filter(|slug| !slug.is_empty())
        .map(str::to_string)
        .collect()
}

/// The stored form of a written priority list: `None` when it names no provider slug, so a
/// comma-only value clears the row.
#[must_use]
pub(crate) fn settled_order(order: &str) -> Option<String> {
    trimmed_or_none(order).filter(|value| !parse_provider_order(value).is_empty())
}

/// All runtime-configurable fields, protected by an [`RwLock`] in [`ConfigReload`]. Adding a
/// persisted field means adding it to `string_config_fields!` too — a missing entry is a compile
/// error, and would look editable in the Settings page while silently discarding its value on save.
/// Every `Option<String>` here must be in the macro: there is no transient one outside it — a field
/// not meant to persist uses another type or lives elsewhere.
#[derive(Debug, Clone)]
pub struct ConfigData {
    pub provider_key: Option<String>,
    pub provider_endpoint: Option<String>,
    /// The custom endpoint's own key (many are keyless); never sent to OpenRouter.
    pub provider_endpoint_key: Option<String>,
    /// Model slot for the Manager group (Manager, Assistant, Discovery, Engineer, Maintainer).
    pub manager_model: Option<String>,
    /// Model slot for all worker roles (Analyst, Worker, QA, Reviewer, Sanitation).
    pub worker_model: Option<String>,
    /// The model that generates pictures; empty falls back to [`DEFAULT_IMAGE_GEN_MODEL`].
    pub image_gen_model: Option<String>,
    /// The model that generates clips; empty falls back to [`DEFAULT_VIDEO_MODEL`].
    pub video_model: Option<String>,
    /// DeepSeek platform API key (`api.deepseek.com`) for web search, not the OpenRouter one.
    pub deepseek_key: Option<String>,
    pub exa_key: Option<String>,
    /// Web search provider: `"deepseek"` or `"exa"`; `None` sends text to DeepSeek, pictures to
    /// Exa.
    pub web_search_provider: Option<String>,
    /// Telegram Bot API token (hot-reloaded on save).
    pub telegram_bot_token: Option<String>,
    /// Which Bot API Telegram talks to: `"local"` is the product's own server, anything else the
    /// cloud API.
    pub telegram_local_server: Option<String>,
    /// `api_id` of the owner's Telegram application (`my.telegram.org`), read only by that server.
    pub telegram_api_id: Option<String>,
    pub telegram_api_hash: Option<String>,
    /// Journal of a switch to or from the local server (JSON); its presence makes a crashed switch
    /// resumable.
    pub telegram_local_migration: Option<String>,
    /// Voice assistant (wake word detection and commands); `"true"` enables voice mode.
    pub voice_enabled: Option<String>,
    /// Enable speech output for the admin's Assistant (default: `"false"`).
    pub tts_enabled: Option<String>,
    /// JSON wake word enrollment (schema 3), owned by the voice pipeline; an older record is
    /// refused.
    pub wake_word_templates: Option<String>,
    /// Onboarding state: "init" | "finished"; absent = Init.
    pub onboarding_state: Option<String>,
    /// Start at login: `"false"` means off, anything else (or no row) on; `crate::autostart` owns
    /// it.
    pub autolaunch: Option<String>,
    /// Update by itself: `"false"` means off; it gates only the unattended trigger.
    pub autoupdate: Option<String>,
    /// The peer beacon document's URL; empty falls back to [`DEFAULT_PEER_BEACON_URL`].
    pub peer_beacon: Option<String>,
    pub model_routings: Vec<ModelRouting>,
}

/// Generate the field lists, the `CONFIG_KEY_<FIELD>` and `CONFIG_FIELD_<FIELD>` constants and the
/// typed accessors from one annotated field list.
macro_rules! string_config_fields {
    (
        $(
            $field:ident [ $($annotation:tt)* ]
        ),* $(,)?
    ) => {
        ::paste::paste! {
            $(
                pub const [<CONFIG_KEY_ $field:upper>]: &str = stringify!($field);
                pub const [<CONFIG_FIELD_ $field:upper>]: &str =
                    concat!("config:", stringify!($field));
            )*
        }

        impl ConfigData {
            /// Default-initialised [`ConfigData`]; a `const Self { … }` makes a mismatch a compile
            /// error.
            pub(crate) const STRUCT_FIELDS_DEFAULT: Self = Self {
                $($field: None,)*
                model_routings: Vec::new(),
            };

            /// All string fields as (db_key, value) pairs; `model_routings` has its own table.
            #[cfg(test)]
            #[must_use]
            pub fn string_fields(&self) -> Vec<(&'static str, Option<&str>)> {
                vec![$((stringify!($field), self.$field.as_deref())),*]
            }

            /// Set a string field by its database key, `true` when recognised. Stored as-is: call
            /// [`Self::normalize`] to collapse empty/whitespace-only values to `None`.
            #[must_use]
            pub fn set_string_field(&mut self, key: &str, value: &str) -> bool {
                match key {
                    $(stringify!($field) => self.$field = Some(value.to_owned()),)*
                    _ => return false,
                }
                true
            }

            /// Allocation-free [`set_string_field`] mirror; `None` for unknown keys.
            #[must_use]
            pub(crate) fn get_string_field(&self, key: &str) -> Option<&str> {
                match key {
                    $(stringify!($field) => self.$field.as_deref(),)*
                    _ => None,
                }
            }

            /// Whether `key` names a known field, checked against the generated set, not the value.
            #[must_use]
            fn has_string_field(&self, key: &str) -> bool {
                match key {
                    $(stringify!($field) => true,)*
                    _ => false,
                }
            }

            /// Trim every string field and collapse empty to `None` — the canonical normalisation.
            fn normalize_string_fields(&mut self) {
                $(self.$field = non_empty(self.$field.take());)*
            }
        }

// Both passes are needed: normalize() writes canonical values so the persist paths' `!=`
// comparisons see no spurious diffs, and the accessors re-normalise raw values.
        impl ConfigReload {
            $(
                string_config_fields!(@accessor $field $($annotation)*);
            )*
        }
    };

    // non_empty: Option<String>, empty/whitespace collapsed to None.
    (@accessor $field:ident non_empty) => {
        #[doc = concat!(
            "Returns the configured `", stringify!($field),
            "`, with empty/whitespace values collapsed to `None`."
        )]
        #[must_use]
        pub fn $field(&self) -> Option<String> {
            non_empty(self.read().$field.clone())
        }
    };

    // or(DEFAULT): String, falling back to the given default constant.
    (@accessor $field:ident or($default:expr)) => {
        #[doc = concat!(
            "Returns the configured `", stringify!($field),
            "`, falling back to the default if unset."
        )]
        #[must_use]
        pub fn $field(&self) -> String {
            resolve_or(self.read().$field.clone(), $default)
        }
    };
}

string_config_fields! {
    provider_key [non_empty],
    provider_endpoint [or(DEFAULT_PROVIDER_ENDPOINT)],
    provider_endpoint_key [non_empty],
    manager_model [or(DEFAULT_MANAGER_MODEL)],
    worker_model [or(DEFAULT_WORKER_MODEL)],
    image_gen_model [or(DEFAULT_IMAGE_GEN_MODEL)],
    video_model [or(DEFAULT_VIDEO_MODEL)],
    deepseek_key [non_empty],
    exa_key [non_empty],
    web_search_provider [non_empty],
    telegram_bot_token [non_empty],
    telegram_local_server [non_empty],
    telegram_api_id [non_empty],
    telegram_api_hash [non_empty],
    telegram_local_migration [non_empty],
    voice_enabled [non_empty],
    tts_enabled [non_empty],
    wake_word_templates [non_empty],
    onboarding_state [non_empty],
    autolaunch [non_empty],
    autoupdate [non_empty],
    peer_beacon [or(DEFAULT_PEER_BEACON_URL)],
}

impl ConfigData {
    /// Trim `Vec`-entry inner fields and collapse empty to `None`.
    fn normalize_entries(&mut self) {
        for mr in &mut self.model_routings {
            mr.provider_order = non_empty(mr.provider_order.take());
            mr.manager_provider_order = non_empty(mr.manager_provider_order.take());
            mr.worker_provider_order = non_empty(mr.worker_provider_order.take());
        }
    }

    /// Canonical form: trim every field and every `Vec` entry's inner fields, collapse empty to
    /// `None`, sort `model_routings`. Every caller building a [`ConfigData`] MUST call this before
    /// swapping into [`CONFIG`], so the in-memory value is path-independent.
    pub(crate) fn normalize(&mut self) {
        self.normalize_string_fields();
        self.normalize_entries();
        self.model_routings.sort_by(|a, b| a.model.cmp(&b.model));
    }

    /// The model a slot runs.
    #[must_use]
    pub fn slot_model(&self, slot: ModelSlot) -> String {
        match slot {
            ModelSlot::Manager => resolve_or(self.manager_model.clone(), DEFAULT_MANAGER_MODEL),
            ModelSlot::Worker => resolve_or(self.worker_model.clone(), DEFAULT_WORKER_MODEL),
        }
    }

    /// The stored routing row for `model`, if any.
    #[must_use]
    pub(crate) fn routing_row(&self, model: &str) -> Option<&ModelRouting> {
        self.model_routings.iter().find(|mr| mr.model == model)
    }

    /// The slot's own stored list for `model`, if it names at least one provider slug.
    #[must_use]
    pub(crate) fn slot_order(&self, slot: ModelSlot, model: &str) -> Option<&str> {
        self.routing_row(model)
            .and_then(|row| row.slot_order(slot))
            .filter(|order| !parse_provider_order(order).is_empty())
    }

    /// The media model's stored override for `model`, if it names at least one provider slug.
    #[must_use]
    pub(crate) fn media_order(&self, model: &str) -> Option<&str> {
        self.routing_row(model)
            .and_then(|row| row.provider_order.as_deref())
            .filter(|order| !parse_provider_order(order).is_empty())
    }

    /// The effective list for a chat slot: the slot's own list for `model` (a non-empty one wins,
    /// never merges), else the built-in default for that slot's model.
    fn resolve_order(&self, slot: ModelSlot, model: &str) -> Option<&str> {
        self.slot_order(slot, model)
            .or_else(|| default_slot_routing(slot, model))
    }

    /// The effective priority list for a slot's request; see [`Self::resolve_order`].
    #[must_use]
    pub(crate) fn provider_order_for(&self, slot: ModelSlot, model: &str) -> Option<String> {
        self.resolve_order(slot, model).map(str::to_string)
    }
}

/// Trim, and `None` when empty or whitespace-only. The canonical primitive.
#[must_use]
pub(crate) fn trimmed_or_none(s: &str) -> Option<String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Empty or whitespace-only becomes `None`; the value is trimmed.
#[must_use]
fn non_empty(val: Option<String>) -> Option<String> {
    val.and_then(|s| trimmed_or_none(&s))
}

/// Whether a stored on/off switch reads as on: an absent row means on, only a stored `false` reads
/// off.
#[must_use]
pub(crate) fn flag_on(val: Option<&str>) -> bool {
    !val.is_some_and(|val| val.trim().eq_ignore_ascii_case("false"))
}

/// Whether an opt-in switch reads as on: only a stored `true`, absent reads off — the opposite of
/// [`flag_on`].
#[must_use]
pub(crate) fn flag_opt_in(val: Option<&str>) -> bool {
    val == Some("true")
}

/// `val` when non-empty after trimming, else `fallback`.
#[must_use]
pub(crate) fn resolve_or(val: Option<String>, fallback: &str) -> String {
    non_empty(val).unwrap_or(fallback.to_string())
}

/// Normalize an endpoint URL for comparison: trim, lowercase scheme and host, strip trailing
/// slashes and one trailing `/chat/completions`, so the default OpenRouter URL never counts as
/// custom.
#[must_use]
pub(crate) fn normalize_endpoint_url(url: &str) -> String {
    let t = url.trim().trim_end_matches('/');
    let t = t
        .strip_suffix("/chat/completions")
        .unwrap_or(t)
        .trim_end_matches('/');
    if let Some(scheme_end) = t.find("://") {
        let scheme_and_dots = &t[..scheme_end + 3];
        let rest = &t[scheme_end + 3..];
        let authority_end = rest.find('/').unwrap_or(rest.len());
        let authority = &rest[..authority_end];
        let path = &rest[authority_end..];
        format!(
            "{}{}{}",
            scheme_and_dots.to_ascii_lowercase(),
            authority.to_ascii_lowercase(),
            path
        )
    } else {
        // No scheme — validation rejects such values anyway; return unchanged.
        t.to_string()
    }
}

/// Whether `endpoint` is the default one, modulo the variants [`normalize_endpoint_url`] folds
/// away.
#[must_use]
pub(crate) fn is_default_endpoint(endpoint: &str) -> bool {
    normalize_endpoint_url(endpoint) == normalize_endpoint_url(DEFAULT_PROVIDER_ENDPOINT)
}

#[must_use]
pub(crate) fn is_custom_endpoint(endpoint: &str) -> bool {
    !is_default_endpoint(endpoint)
}

/// Whether the LLM provider is configured: a non-empty OpenRouter key OR a genuinely custom
/// endpoint (keyless ones count; the default URL never does).
#[must_use]
pub(crate) fn provider_configured() -> bool {
    is_custom_endpoint(&CONFIG.provider_endpoint()) || CONFIG.provider_key().is_some()
}

/// A model provider is configured and onboarding finished; a message landing before either is a
/// guaranteed failing turn.
#[must_use]
pub(crate) fn assistant_can_run() -> bool {
    provider_configured() && CONFIG.onboarding_stage() == OnboardingState::Finished
}

/// The snapshot's persisted endpoint when set, else the default.
#[must_use]
pub(crate) fn effective_chat_endpoint(config: &ConfigData) -> String {
    resolve_or(config.provider_endpoint.clone(), DEFAULT_PROVIDER_ENDPOINT)
}

/// Whether chat provider routing is inert because a custom chat endpoint is active.
#[must_use]
pub(crate) fn chat_routing_inert(config: &ConfigData) -> bool {
    is_custom_endpoint(&effective_chat_endpoint(config))
}

/// Chat credential: the custom endpoint's own key when one is active (`None` = keyless), else the
/// OpenRouter key.
#[must_use]
pub(crate) fn chat_credential(config: &ConfigData) -> Option<String> {
    let ep = effective_chat_endpoint(config);
    if is_custom_endpoint(&ep) {
        non_empty(config.provider_endpoint_key.clone())
    } else {
        non_empty(config.provider_key.clone())
    }
}

/// Global reloadable config singleton; `storage_root` is immutable after startup.
pub static CONFIG: ConfigReload = ConfigReload::const_new();

/// Serializes every settled-field persist, held across the warmup, so read-modify-write sequences
/// cannot clobber each other's rows.
static CONFIG_PERSIST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Reloadable configuration with atomic swap; writes happen only at startup and on GUI saves.
pub struct ConfigReload {
    storage_root: OnceLock<PathBuf>,
    inner: RwLock<ConfigData>,
}

impl ConfigReload {
    #[must_use]
    pub const fn const_new() -> Self {
        Self {
            storage_root: OnceLock::new(),
            inner: RwLock::new(ConfigData::STRUCT_FIELDS_DEFAULT),
        }
    }

    /// # Panics
    /// Panics if storage root has not been set.
    pub fn global_storage_root(&self) -> PathBuf {
        self.storage_root
            .get()
            .expect("CONFIG storage_root not initialized")
            .clone()
    }

    /// `None` before [`load_or_init`]; unlike [`Self::global_storage_root`], it never panics.
    #[must_use]
    pub fn try_storage_root(&self) -> Option<PathBuf> {
        self.storage_root.get().cloned()
    }

    pub(crate) fn set_storage_root(&self, root: PathBuf) {
        self.storage_root
            .set(root)
            .expect("CONFIG storage_root already set");
    }

    /// `Err` instead of panicking when already set — the root may have been set by a previous test.
    #[cfg(test)]
    pub(crate) fn try_set_storage_root(&self, root: PathBuf) -> std::result::Result<(), PathBuf> {
        self.storage_root.set(root)
    }

    /// A read-locked snapshot; prefer the typed accessors for individual fields.
    fn read(&self) -> RwLockReadGuard<'_, ConfigData> {
        self.inner.read().unwrap_poison()
    }

    /// Replace the entire config atomically (used during startup and reload).
    pub(crate) fn swap(&self, new_config: ConfigData) {
        *self.inner.write().unwrap_poison() = new_config;
    }

    /// A full clone of the current config for serialisation / GUI display.
    #[must_use]
    pub fn snapshot(&self) -> ConfigData {
        self.read().clone()
    }

    /// The current onboarding state (derived from the `onboarding_state` field).
    #[must_use]
    pub fn onboarding_stage(&self) -> OnboardingState {
        OnboardingState::from_raw(self.onboarding_state().as_deref())
    }

    /// In-memory only, so callers must persist separately; `true` when the key was recognised.
    #[must_use]
    pub fn set_string_field(&self, key: &str, value: &str) -> bool {
        let mut guard = self.inner.write().unwrap_poison();
        guard.set_string_field(key, value)
    }

    /// Update one routing row in memory; a row with no list left is removed, mirroring the
    /// persistence path.
    fn set_model_routing_field(&self, model: &str, set_field: impl FnOnce(&mut ModelRouting)) {
        let mut guard = self.inner.write().unwrap_poison();
        ModelRouting::upsert(&mut guard.model_routings, model, set_field);
        guard.model_routings.retain(ModelRouting::has_order);
    }

    /// Set a media model's stored override; `None` clears only that field.
    fn set_model_routing_row(&self, model: &str, provider_order: Option<String>) {
        self.set_model_routing_field(model, |mr| mr.provider_order = provider_order);
    }

    /// Set one slot's list for `model`; `None` clears only that slot's field.
    fn set_slot_routing_row(&self, slot: ModelSlot, model: &str, order: Option<String>) {
        self.set_model_routing_field(model, |mr| *mr.slot_order_mut(slot) = order);
    }

    /// The raw stored row; `None` lets the settings page tell "no override" from "cleared".
    pub(crate) fn model_routing_by_key(&self, model: &str) -> Option<ModelRouting> {
        let guard = self.read();
        guard
            .model_routings
            .iter()
            .find(|mr| mr.model == model)
            .cloned()
    }

    /// The effective media routing: the stored override wins, else [`default_media_routing`].
    #[must_use]
    pub(crate) fn model_routing(&self, model: &str) -> ModelRouting {
        let provider_order = self
            .model_routing_by_key(model)
            .and_then(|mr| mr.provider_order)
            .filter(|order| !parse_provider_order(order).is_empty())
            .or_else(|| default_media_routing(model).map(str::to_string));
        ModelRouting {
            model: model.to_string(),
            provider_order,
            manager_provider_order: None,
            worker_provider_order: None,
        }
    }

    /// The slot's own stored list for `model`; see [`ConfigData::slot_order`].
    #[must_use]
    pub(crate) fn slot_order(&self, slot: ModelSlot, model: &str) -> Option<String> {
        self.read().slot_order(slot, model).map(str::to_string)
    }

    /// The effective priority list for a slot's request; see [`ConfigData::provider_order_for`].
    #[must_use]
    pub(crate) fn provider_order_for(&self, slot: ModelSlot, model: &str) -> Option<String> {
        self.read().provider_order_for(slot, model)
    }

    /// The model a slot runs.
    #[must_use]
    pub fn slot_model(&self, slot: ModelSlot) -> String {
        self.read().slot_model(slot)
    }

    /// The Manager group uses the manager slot, every other role the worker slot.
    #[must_use]
    pub fn role_model(&self, role: Role) -> String {
        self.slot_model(ModelSlot::of(role))
    }
}

pub fn default_config_dir() -> Result<PathBuf> {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Ok(PathBuf::from(home).join(".mahbot"));
    }

    let home = UserDirs::new()
        .map(|u| u.home_dir().to_path_buf())
        .context("Could not find home directory")?;
    Ok(home.join(".mahbot"))
}

/// The storage root for a caller that may run before the configuration is loaded: the loaded root
/// when set, else [`default_config_dir`]. Under `cargo test` the shared test root REPLACES that
/// step.
#[must_use]
pub fn storage_root() -> Option<PathBuf> {
    CONFIG.try_storage_root().or_else(|| {
        #[cfg(test)]
        {
            Some(crate::util::test::test_root().clone())
        }
        #[cfg(not(test))]
        {
            default_config_dir().ok()
        }
    })
}

/// Resolve `~/.mahbot` as the storage root, create it, seed hardcoded defaults and store the result
/// in [`CONFIG`]. The caller must then call [`reload_from_db`], and providers must be initialised
/// **after** it.
pub async fn load_or_init() -> Result<()> {
    let mahbot_dir = default_config_dir()?;
    fs::create_dir_all(&mahbot_dir)
        .await
        .context("Failed to create config directory")?;

    CONFIG.set_storage_root(mahbot_dir.clone());

    // Hardcoded defaults; reload_from_db() overlays the persisted values later in bootstrap.
    CONFIG.swap(ConfigData::STRUCT_FIELDS_DEFAULT);

    tracing::info!(
        "Config system initialised (storage root: {}).",
        mahbot_dir.display()
    );
    Ok(())
}

/// The built-in priority lists for the default chat model, highest priority first, one per slot.
const DEFAULT_CHAT_MODEL_MANAGER_ROUTING: &str = "cloudflare,pareto-inference/fp8,deepinfra/fp8";
const DEFAULT_CHAT_MODEL_WORKER_ROUTING: &str = "cloudflare,pareto-inference/fp8,deepinfra/fp8";

/// The media models' provider pins, checked by hand against OpenRouter's endpoint directory.
const MEDIA_MODEL_ROUTINGS: &[(&str, &str)] = &[
    // `google-ai-studio` refuses this machine's region; `google-vertex/global` serves it.
    ("google/gemini-nano-banana-3", "google-vertex/global"),
    ("microsoft/mai-image-2.7", "azure"),
    ("openai/gpt-image-2.6-sunburst", "openai"),
    // `google-ai-studio` is omni's only endpoint in OpenRouter's live directory.
    ("google/gemini-omni-1.2-flash", "google-ai-studio"),
    ("minimax/hailuo-3", "minimax"),
];

/// Whether `model` is one of the built-in media pins.
#[must_use]
fn is_built_in_media_model(model: &str) -> bool {
    MEDIA_MODEL_ROUTINGS.iter().any(|(id, _)| *id == model)
}

/// The built-in provider pin of a media model, keyed by exact model id.
pub(crate) fn default_media_routing(model: &str) -> Option<&'static str> {
    MEDIA_MODEL_ROUTINGS
        .iter()
        .find(|(id, _)| *id == model)
        .map(|(_, order)| *order)
}

/// The built-in provider priority list for a chat slot's model: the default chat model's per-slot
/// list, else a DeepSeek-family slug → OpenRouter's `deepseek`, else `None` (auto-routed).
pub(crate) fn default_slot_routing(slot: ModelSlot, model: &str) -> Option<&'static str> {
    if model == DEFAULT_CHAT_MODEL {
        return Some(match slot {
            ModelSlot::Manager => DEFAULT_CHAT_MODEL_MANAGER_ROUTING,
            ModelSlot::Worker => DEFAULT_CHAT_MODEL_WORKER_ROUTING,
        });
    }
    // **DO NOT DELETE, WEAKEN OR "SIMPLIFY" THIS RULE WITHOUT AN EXPLICIT USER REQUEST.** The
    // host serving a model decides prompt-cache locality.
    model
        .to_ascii_lowercase()
        .contains("deepseek")
        .then_some("deepseek")
}

/// Whether `model` is one of the product's media models: a built-in media pin, a model in the
/// shipped media catalogue snapshot, or one of the configured image/video models. Compiled-in, so
/// classification never depends on a warm network cache.
#[must_use]
pub(crate) fn is_media_model(model: &str, image_model: &str, video_model: &str) -> bool {
    is_built_in_media_model(model)
        || model == image_model
        || model == video_model
        || crate::tools::media_catalog::KNOWN_MEDIA_MODELS
            .binary_search(&model)
            .is_ok()
}

/// Rewrite stored manager/worker rows holding any historical compiled default to the current
/// default, exact-matched on the full provider-prefixed string, so an installation that skipped
/// releases migrates too. A custom endpoint's models are the user's and stay untouched. Idempotent.
async fn migrate_old_default_models(store: &crate::config_db::ConfigStore) -> Result<()> {
    let custom_endpoint = store
        .get_kv(CONFIG_KEY_PROVIDER_ENDPOINT)
        .await?
        .is_some_and(|endpoint| {
            let endpoint = endpoint.trim();
            !endpoint.is_empty() && !is_default_endpoint(endpoint)
        });
    if custom_endpoint {
        return Ok(());
    }
    let mut changed_manager = 0;
    for old in OLD_DEFAULT_MANAGER_MODELS {
        changed_manager += store
            .migrate_kv_if_equals(CONFIG_KEY_MANAGER_MODEL, old, DEFAULT_MANAGER_MODEL)
            .await?;
    }
    let mut changed_worker = 0;
    for old in OLD_DEFAULT_WORKER_MODELS {
        changed_worker += store
            .migrate_kv_if_equals(CONFIG_KEY_WORKER_MODEL, old, DEFAULT_WORKER_MODEL)
            .await?;
    }
    if changed_manager > 0 || changed_worker > 0 {
        tracing::info!(
            manager_rows = changed_manager,
            worker_rows = changed_worker,
            "Migrated stored old default models to the current defaults"
        );
    }
    Ok(())
}

/// Overlay persisted settings on the hardcoded defaults, atomically; called after `config_db` init.
pub async fn reload_from_db() -> Result<()> {
    let store = crate::config_db::store();
    let mut config = ConfigData::STRUCT_FIELDS_DEFAULT;

    migrate_old_default_models(store).await?;

    let kvs = store.get_all_kv().await?;
    for (key, value) in &kvs {
        if !config.set_string_field(key, value) {
            tracing::debug!(key, "Unknown config key, ignoring");
        }
    }

    let routings = store.get_all_model_routings().await?;
    config.model_routings = routings;

    // Normalised and sorted to match what the per-field persistence paths write.
    config.normalize();

    CONFIG.swap(config);
    tracing::debug!("Config reloaded from DB");
    Ok(())
}

/// Whether `key` belongs to an integration's own namespace: a key carrying a `':'` is that
/// integration's own.
fn is_integration_key(key: &str) -> bool {
    key.contains(':')
}

// Per-field persistence (settings-page autosave): one KV row or one routing row per settled field,
// never a whole-config rewrite. Every function runs under [`CONFIG_PERSIST_LOCK`], validates BEFORE
// writing, and returns the canonical value. `wake_word_templates` is excluded: the voice pipeline
// owns it.

/// The canonical persisted value plus an optional non-fatal warning; `pub` because it flows through
/// [`SettingsMessage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistOutcome {
    pub value: String,
    pub warning: Option<String>,
}

/// The note a save appends when a custom endpoint did not answer; shared with the test that bounds
/// the answer.
pub(crate) fn warmup_warning(endpoint: &str, error: &anyhow::Error) -> String {
    format!("Saved, but {endpoint} is unreachable right now: {error:#}")
}

/// Persist one settled field; `key` must be one of [`ConfigData`]'s own or a namespaced slot.
pub async fn persist_settled_string_field(key: &str, value: &str) -> Result<PersistOutcome> {
    let trimmed = value.trim().to_string();

    // Every surface that can change the image model saves through here; the catalogue check fails
    // open when unreachable, and an empty value restores the default. It runs before the persist
    // lock so a catalogue refresh cannot hold other settings saves up.
    if key == CONFIG_KEY_IMAGE_GEN_MODEL && !trimmed.is_empty() {
        crate::tools::media_catalog::image::validate_image_model(&trimmed).await?;
    }

    let _guard = CONFIG_PERSIST_LOCK.lock().await;

    // Defense in depth: no control renders for this key, but refuse it structurally anyway.
    if key == CONFIG_KEY_WAKE_WORD_TEMPLATES {
        return Ok(PersistOutcome {
            value: CONFIG.wake_word_templates().unwrap_or_default(),
            warning: None,
        });
    }

    let canonical = trimmed_or_none(&trimmed).unwrap_or_default();

    match key {
        CONFIG_KEY_PROVIDER_ENDPOINT => {
            let probe = probe_validate_write(key, &trimmed).await?;

            // Settling a default or empty endpoint drops the custom key row, which is only
            // meaningful while a custom endpoint is active. The endpoint row is written FIRST; the
            // cleanup never fails the save.
            if trimmed.is_empty() || crate::config::is_default_endpoint(&trimmed) {
                let store = crate::config_db::store();
                match store.delete_kv(CONFIG_KEY_PROVIDER_ENDPOINT_KEY).await {
                    Ok(()) => {
                        let _ = CONFIG.set_string_field(CONFIG_KEY_PROVIDER_ENDPOINT_KEY, "");
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            "failed to clear custom endpoint key row — it stays on disk, and a \
                             later keyless custom endpoint would pick it up as its credential"
                        );
                    }
                }
            }

            // Best-effort and custom-only: an unreachable custom endpoint is saved anyway (with a
            // warning).
            let effective = effective_chat_endpoint(&probe);
            let warning = if crate::config::is_custom_endpoint(&effective) {
                match crate::providers::warmup_provider_from_config(&probe).await {
                    Ok(()) => None,
                    Err(e) => {
                        let msg = warmup_warning(&effective, &e);
                        tracing::warn!(key, endpoint = %effective, "Provider warmup failed (non-fatal, value saved): {e:#}");
                        Some(msg)
                    }
                }
            } else {
                None
            };

            // The only warmup this save performs — `recreate_all` must not fire a second one.
            crate::providers::recreate_all(&CONFIG.snapshot(), false);
            return Ok(PersistOutcome {
                value: canonical,
                warning,
            });
        }
        // No warn-and-save on key fields: warmup never validates keys, so these only validate and
        // write.
        CONFIG_KEY_PROVIDER_KEY | CONFIG_KEY_PROVIDER_ENDPOINT_KEY => {
            let _ = probe_validate_write(key, &trimmed).await?;
            // A save pre-warms the new credential's pool; a clear has nothing to warm.
            crate::providers::recreate_all(&CONFIG.snapshot(), !trimmed.is_empty());
            return Ok(PersistOutcome {
                value: canonical,
                warning: None,
            });
        }
        // A channel credential is checked before the write and hot-reloads its channel after.
        _ if crate::channels::owns_credential(key) => {
            write_channel_credential(key, trimmed_or_none(&trimmed).as_deref()).await?;
            return Ok(PersistOutcome {
                value: canonical,
                warning: None,
            });
        }
        // Everything else is read dynamically at use time — persist only.
        _ => {
            write_kv_and_update_config(key, &trimmed).await?;
        }
    }

    Ok(PersistOutcome {
        value: canonical,
        warning: None,
    })
}

/// One provider choice as it is written: the custom endpoint and its own credential, the OpenRouter
/// account key when the choice sets one, and the two chat slots.
pub(crate) struct ProviderConfig<'a> {
    pub endpoint: Option<(&'a str, &'a str)>,
    pub provider_key: Option<&'a str>,
    pub manager_model: &'a str,
    pub worker_model: &'a str,
}

/// Persist one whole provider choice as a single transaction; `endpoint: None` is OpenRouter's own
/// and drops the custom key, `provider_key: None` leaves the account row alone, and the endpoint is
/// warmed up in the background rather than probed.
pub(crate) async fn persist_provider_choice(choice: ProviderConfig<'_>) -> Result<()> {
    let _guard = CONFIG_PERSIST_LOCK.lock().await;
    let manager_model = choice.manager_model.trim();
    let worker_model = choice.worker_model.trim();
    anyhow::ensure!(
        !manager_model.is_empty() && !worker_model.is_empty(),
        "a provider choice needs a model"
    );
    let (endpoint, endpoint_key) = match choice.endpoint {
        None => ("", ""),
        Some((endpoint, key)) => {
            let endpoint = endpoint.trim();
            // Neither an empty nor the default URL counts as configured.
            anyhow::ensure!(!endpoint.is_empty(), "a custom endpoint needs a URL");
            anyhow::ensure!(
                !is_default_endpoint(endpoint),
                "OpenRouter's own address is not a custom endpoint — pick OpenRouter"
            );
            (endpoint, key.trim())
        }
    };
    let provider_key = choice.provider_key.map(str::trim);
    anyhow::ensure!(
        provider_key.is_none_or(|key| !key.is_empty()),
        "a provider choice's OpenRouter key cannot be empty"
    );

    let mut rows: Vec<(&str, &str)> = vec![
        (CONFIG_KEY_MANAGER_MODEL, manager_model),
        (CONFIG_KEY_WORKER_MODEL, worker_model),
        (CONFIG_KEY_PROVIDER_ENDPOINT, endpoint),
        (CONFIG_KEY_PROVIDER_ENDPOINT_KEY, endpoint_key),
    ];
    if let Some(key) = provider_key {
        rows.push((CONFIG_KEY_PROVIDER_KEY, key));
    }

    // Everything is validated before the first row: a refused endpoint must change nothing.
    validated_probe(&rows)?;

    crate::config_db::store().set_kv_rows(&rows).await?;
    for (key, value) in &rows {
        let _ = CONFIG.set_string_field(key, value);
    }
    crate::providers::recreate_all(&CONFIG.snapshot(), true);
    Ok(())
}

/// Save one channel credential and name what it identifies: the live check belongs to the channel
/// that owns the key, and that answer names the account. Returns the identity, or `None` when
/// nothing was checked.
pub(crate) async fn persist_credential(key: &str, value: &str) -> Result<Option<String>> {
    let _guard = CONFIG_PERSIST_LOCK.lock().await;
    write_channel_credential(key, trimmed_or_none(value.trim()).as_deref()).await
}

/// Check a changed value through the channel that owns the key, then write the KV row and tell that
/// channel its configuration moved. Caller holds [`CONFIG_PERSIST_LOCK`].
async fn write_channel_credential(key: &str, value: Option<&str>) -> Result<Option<String>> {
    // Normalised on both sides, so a cleared row (`""` stored, `None` read back) compares equal.
    let unchanged = trimmed_or_none(CONFIG.snapshot().get_string_field(key).unwrap_or_default())
        .as_deref()
        == value;
    let identity = match value {
        Some(value) if !unchanged => crate::channels::validate_credential(key, value)
            .await?
            .filter(|description| !description.is_empty()),
        _ => None,
    };
    write_kv_and_update_config(key, value.unwrap_or_default()).await?;
    if !unchanged && let Err(e) = crate::channels::restart_owner_of(key) {
        // Written and effective at the next start; only the hot-reload failed, so the save stands.
        // No warning: that slot belongs to the endpoint arm.
        tracing::warn!(
            key,
            "Channel reload after a credential change failed (non-fatal, value saved): {e:#}"
        );
    }
    Ok(identity)
}

/// The configuration `rows` would settle, validated — nothing is written.
fn validated_probe(rows: &[(&str, &str)]) -> Result<ConfigData> {
    let mut probe = CONFIG.snapshot();
    for (key, value) in rows {
        let _ = probe.set_string_field(key, value);
    }
    probe.normalize();
    validate_config(&probe)?;
    Ok(probe)
}

/// Probe→validate→write for the provider arms: snapshot the live CONFIG, apply `key = trimmed`,
/// validate, write the KV row and mirror it into CONFIG. Returns the probe, so concurrent changes
/// elsewhere are never clobbered. Caller holds [`CONFIG_PERSIST_LOCK`].
async fn probe_validate_write(key: &str, trimmed: &str) -> Result<ConfigData> {
    let probe = validated_probe(&[(key, trimmed)])?;
    write_kv_and_update_config(key, trimmed).await?;
    Ok(probe)
}

/// Persist a media model's settled provider priority list (`""` or a zero-slug value clears it),
/// returning the canonical value.
pub async fn persist_settled_routing_order(model: &str, order: &str) -> Result<String> {
    let _guard = CONFIG_PERSIST_LOCK.lock().await;
    let order = settled_order(order);
    save_routing_row(model, order).await
}

/// Write a media model's stored override (UPSERT or clear) and mirror it into CONFIG.
async fn save_routing_row(model: &str, order: Option<String>) -> Result<String> {
    let store = crate::config_db::store();
    store.save_media_routing(model, order.as_deref()).await?;
    CONFIG.set_model_routing_row(model, order.clone());
    Ok(order.unwrap_or_default())
}

/// Persist a slot's provider priority list (`""` or a zero-slug value clears it), returning the
/// canonical value and any non-fatal validation warning. Validation runs before the persist lock,
/// so a slow catalogue fetch cannot hold other settings saves up; with a custom chat endpoint
/// routing is inert, so the order is stored unvalidated.
pub async fn persist_settled_slot_routing_order(
    slot: ModelSlot,
    model: &str,
    order: &str,
) -> Result<PersistOutcome> {
    let warning = if chat_routing_inert(&CONFIG.snapshot()) {
        None
    } else {
        crate::providers::routing::validate_slot_order(model, order).await?
    };
    let _guard = CONFIG_PERSIST_LOCK.lock().await;
    let order = settled_order(order);
    let store = crate::config_db::store();
    store
        .save_slot_routing(slot, model, order.as_deref())
        .await?;
    CONFIG.set_slot_routing_row(slot, model, order.clone());
    Ok(PersistOutcome {
        value: order.unwrap_or_default(),
        warning,
    })
}

/// A test's slot-specific provider priority list installed in the global CONFIG, cleared when the
/// guard drops. In memory only: [`crate::providers::selection`] reads the mirror, so no row is
/// written and none can be left behind.
#[cfg(test)]
pub(crate) fn test_slot_routing_order(
    slot: ModelSlot,
    model: &str,
    order: &str,
) -> TestSlotRoutingOrder {
    CONFIG.set_slot_routing_row(slot, model, Some(order.to_string()));
    TestSlotRoutingOrder(slot, model.to_string())
}

/// Restores a test model's slot list on drop; see [`test_slot_routing_order`].
#[cfg(test)]
pub(crate) struct TestSlotRoutingOrder(ModelSlot, String);

#[cfg(test)]
impl Drop for TestSlotRoutingOrder {
    fn drop(&mut self) {
        CONFIG.set_slot_routing_row(self.0, &self.1, None);
    }
}

/// Write a single `config_kv` row (delete when empty) and mirror it into CONFIG.
async fn write_kv_and_update_config(key: &str, trimmed: &str) -> Result<()> {
    // Reject unknown keys BEFORE touching the DB: `set_string_field` is lenient, so writing the row
    // anyway would orphan a DB entry and silently diverge DB from CONFIG.
    if !ConfigData::STRUCT_FIELDS_DEFAULT.has_string_field(key) && !is_integration_key(key) {
        anyhow::bail!("unknown config field: {key}");
    }
    let store = crate::config_db::store();
    if trimmed.is_empty() {
        store.delete_kv(key).await?;
    } else {
        store.set_kv(key, trimmed).await?;
    }
    let _ = CONFIG.set_string_field(key, trimmed);
    Ok(())
}

/// The onboarding state machine's durable value (lowercase in `config_kv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnboardingState {
    /// Fresh install, no provider configured yet.
    Init,
    /// Onboarding complete: the greeting was auto-sent and the Assistant drives it from here.
    Finished,
}

impl OnboardingState {
    #[must_use]
    pub fn from_raw(s: Option<&str>) -> Self {
        match s {
            Some("finished") => Self::Finished,
            _ => Self::Init,
        }
    }
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Init => "init",
            Self::Finished => "finished",
        }
    }
}

/// Reject common misconfigurations before persisting; [`ConfigData::normalize`] MUST have run.
fn validate_config(config: &ConfigData) -> Result<()> {
    if let Some(ref ep) = config.provider_endpoint {
        let Some(rest) = strip_http_scheme(ep) else {
            anyhow::bail!(
                "Provider endpoint must be a valid URL starting with https:// or http://"
            );
        };
        // Empty-host rejection lives here, not in `is_http_url` (prefix-only by design); beyond it
        // nothing is rejected and `https://exa mple.com` is deferred to warmup — do not
        // over-tighten.
        let auth_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
        let authority = rest[..auth_end].trim();
        if authority.is_empty() || authority.starts_with(':') {
            anyhow::bail!(
                "Provider endpoint must be a valid URL starting with https:// or http://"
            );
        }
    }

    if let Some(ref key) = config.provider_key
        && key.contains("...")
    {
        anyhow::bail!("Provider key is still the placeholder value — please set a real key");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mistyped default id fails the suite before any provider request is made, and the per-slot
    /// routing lists are exact and ordered.
    #[test]
    fn default_model_identifier_and_routing_are_pinned() {
        let reload = ConfigReload::const_new();
        assert_eq!(reload.manager_model(), "deepseek/deepseek-v4.1-flash-1214");
        assert_eq!(reload.worker_model(), "deepseek/deepseek-v4.1-flash-1214");
        assert_eq!(
            default_slot_routing(ModelSlot::Manager, DEFAULT_CHAT_MODEL),
            Some("cloudflare,pareto-inference/fp8,deepinfra/fp8")
        );
        assert_eq!(
            default_slot_routing(ModelSlot::Worker, DEFAULT_CHAT_MODEL),
            Some("cloudflare,pareto-inference/fp8,deepinfra/fp8")
        );
        for other in [
            "deepseek/deepseek-v4.1-flash-1017",
            "deepseek/deepseek-v4.1-flash",
            "deepseek/deepseek-v4.1-flash-1214-preview",
        ] {
            for slot in ModelSlot::ALL {
                assert_eq!(default_slot_routing(slot, other), Some("deepseek"));
            }
        }
    }

    /// Both default media models resolve to a hand-checked provider pin, and every pin resolves to
    /// itself.
    #[test]
    fn default_media_models_resolve_to_their_hand_checked_provider_pins() {
        for model in [DEFAULT_IMAGE_GEN_MODEL, DEFAULT_VIDEO_MODEL] {
            assert!(
                default_media_routing(model).is_some(),
                "default media model `{model}` needs a pinned provider"
            );
        }
        for (model, pin) in MEDIA_MODEL_ROUTINGS {
            assert_eq!(
                default_media_routing(model),
                Some(*pin),
                "`{model}` must resolve to its hand-checked provider"
            );
        }
    }

    /// Media classification is compiled in: a catalogue model is media without any warm catalogue
    /// cache, while a chat model is not.
    #[test]
    fn media_models_are_classified_without_the_catalogue_cache() {
        let catalogue = crate::tools::media_catalog::KNOWN_MEDIA_MODELS;
        assert!(
            catalogue.windows(2).all(|pair| pair[0] < pair[1]),
            "the catalogue snapshot must stay sorted for binary search"
        );
        assert!(is_media_model(DEFAULT_IMAGE_GEN_MODEL, "", ""));
        assert!(is_media_model(DEFAULT_VIDEO_MODEL, "", ""));
        assert!(is_media_model("qwen/qwen-image-3-pro", "", ""));
        assert!(is_media_model("acme/custom-image", "acme/custom-image", ""));
        assert!(is_media_model("acme/custom-video", "", "acme/custom-video"));
        assert!(!is_media_model(
            DEFAULT_CHAT_MODEL,
            DEFAULT_IMAGE_GEN_MODEL,
            DEFAULT_VIDEO_MODEL
        ));
    }

    /// The OpenRouter key is only ever used for the default endpoint; a keyless custom endpoint
    /// sends NO Authorization header.
    #[test]
    fn chat_credential_isolates_keys_per_endpoint() {
        let mut cfg = ConfigData::STRUCT_FIELDS_DEFAULT;
        assert!(cfg.set_string_field("provider_key", "sk-or"));
        assert_eq!(chat_credential(&cfg).as_deref(), Some("sk-or"));

        let mut cfg = ConfigData::STRUCT_FIELDS_DEFAULT;
        assert!(cfg.set_string_field("provider_key", "sk-or"));
        assert!(cfg.set_string_field("provider_endpoint", "http://localhost:8080/v1"));
        assert!(cfg.set_string_field("provider_endpoint_key", "sk-custom"));
        assert_eq!(chat_credential(&cfg).as_deref(), Some("sk-custom"));

        // Keyless custom endpoint: the OR key must never be sent.
        let mut cfg = ConfigData::STRUCT_FIELDS_DEFAULT;
        assert!(cfg.set_string_field("provider_key", "sk-or"));
        assert!(cfg.set_string_field("provider_endpoint", "http://localhost:8080/v1"));
        assert!(cfg.set_string_field("provider_endpoint_key", ""));
        assert_eq!(chat_credential(&cfg), None);

        let mut cfg = ConfigData::STRUCT_FIELDS_DEFAULT;
        assert!(cfg.set_string_field("provider_endpoint", "http://localhost:8080/v1"));
        assert_eq!(chat_credential(&cfg), None);

        assert_eq!(chat_credential(&ConfigData::STRUCT_FIELDS_DEFAULT), None);
    }

    /// Regression: `validate_config` (untrimmed `starts_with`) once ran *before* `normalize`.
    #[test]
    fn validate_config_accepts_a_url_however_it_was_padded() {
        let mut config = ConfigData {
            provider_endpoint: Some("https://openrouter.ai/api/v1".into()),
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };
        config.normalize();
        validate_config(&config).unwrap();

        let mut config = ConfigData {
            provider_endpoint: Some("  https://openrouter.ai/api/v1   ".into()),
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };
        config.normalize();
        validate_config(&config).unwrap();
    }

    #[test]
    fn validate_config_accepts_an_uppercase_http_scheme() {
        let mut config = ConfigData {
            provider_endpoint: Some("HTTPS://example.com/v1".into()),
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };
        config.normalize();
        validate_config(&config).unwrap();

        let mut config = ConfigData {
            provider_endpoint: Some("HTTPS://".into()),
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };
        config.normalize();
        validate_config(&config).unwrap_err();
    }

    /// Every historical slot default moves to the current one, a user pick stays, a custom
    /// endpoint's slot models stay, and no routing row is written for the built-in default.
    #[tokio::test]
    async fn migrate_old_default_models_rewrites_every_previous_default() {
        let (store, _dir) = crate::open_test_store!(crate::config_db::ConfigStore, "config");

        for old in OLD_DEFAULT_MANAGER_MODELS {
            store.set_kv(CONFIG_KEY_MANAGER_MODEL, old).await.unwrap();
            migrate_old_default_models(&store).await.unwrap();
            assert_eq!(
                store
                    .get_kv(CONFIG_KEY_MANAGER_MODEL)
                    .await
                    .unwrap()
                    .as_deref(),
                Some(DEFAULT_MANAGER_MODEL)
            );
        }
        for old in OLD_DEFAULT_WORKER_MODELS {
            store.set_kv(CONFIG_KEY_WORKER_MODEL, old).await.unwrap();
            migrate_old_default_models(&store).await.unwrap();
            assert_eq!(
                store
                    .get_kv(CONFIG_KEY_WORKER_MODEL)
                    .await
                    .unwrap()
                    .as_deref(),
                Some(DEFAULT_WORKER_MODEL)
            );
        }
        for slot in ModelSlot::ALL {
            assert!(
                default_slot_routing(slot, DEFAULT_CHAT_MODEL).is_some(),
                "the migrated-to default has a built-in list"
            );
        }
        assert!(
            store.get_all_model_routings().await.unwrap().is_empty(),
            "migrating a slot to the default must not write a routing row"
        );

        store
            .set_kv(CONFIG_KEY_MANAGER_MODEL, "user/chosen-model")
            .await
            .unwrap();
        migrate_old_default_models(&store).await.unwrap();
        assert_eq!(
            store
                .get_kv(CONFIG_KEY_MANAGER_MODEL)
                .await
                .unwrap()
                .as_deref(),
            Some("user/chosen-model"),
            "a user choice is untouched"
        );

        store
            .set_kv(CONFIG_KEY_PROVIDER_ENDPOINT, "http://localhost:8080/v1")
            .await
            .unwrap();
        store
            .set_kv(CONFIG_KEY_MANAGER_MODEL, OLD_DEFAULT_MANAGER_MODELS[0])
            .await
            .unwrap();
        migrate_old_default_models(&store).await.unwrap();
        assert_eq!(
            store
                .get_kv(CONFIG_KEY_MANAGER_MODEL)
                .await
                .unwrap()
                .as_deref(),
            Some(OLD_DEFAULT_MANAGER_MODELS[0]),
            "a custom endpoint's model is untouched"
        );
    }

    /// Resolution order: the slot's own list for the slot's current model → the built-in default
    /// for that slot's model; a stored shared `provider_order` is ignored for chat. A slot list
    /// replaces, never merges.
    #[test]
    fn slot_routing_resolves_override_then_builtin() {
        let model = "vendor/model";
        let mut config = ConfigData {
            model_routings: vec![ModelRouting {
                model: model.to_string(),
                provider_order: Some("shared-a, shared-b".to_string()),
                manager_provider_order: Some("manager-only".to_string()),
                worker_provider_order: None,
            }],
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };
        assert_eq!(
            config
                .provider_order_for(ModelSlot::Manager, model)
                .as_deref(),
            Some("manager-only"),
            "the slot's own list wins"
        );
        assert_eq!(
            config.provider_order_for(ModelSlot::Worker, model),
            None,
            "no slot list and no built-in default leaves the request unpinned — the shared row is ignored"
        );

        config.model_routings[0].manager_provider_order = Some(" , ".to_string());
        assert_eq!(
            config.provider_order_for(ModelSlot::Manager, model),
            None,
            "a zero-slug slot value is no list at all"
        );

        assert_eq!(
            config
                .provider_order_for(ModelSlot::Worker, DEFAULT_CHAT_MODEL)
                .as_deref(),
            default_slot_routing(ModelSlot::Worker, DEFAULT_CHAT_MODEL),
            "a slot with no list falls to its built-in default"
        );
        assert_eq!(
            config
                .provider_order_for(ModelSlot::Manager, DEFAULT_CHAT_MODEL)
                .as_deref(),
            default_slot_routing(ModelSlot::Manager, DEFAULT_CHAT_MODEL),
        );

        config.model_routings[0].provider_order = None;
        assert_eq!(
            config.provider_order_for(ModelSlot::Worker, model),
            None,
            "no built-in default leaves the request unpinned"
        );
        assert_eq!(ModelSlot::parse("manager"), Some(ModelSlot::Manager));
        assert_eq!(ModelSlot::parse("worker"), Some(ModelSlot::Worker));
        assert_eq!(ModelSlot::parse("other"), None);
    }

    /// Slot lists persist beside a media override: clearing one leaves the others, and an all-null
    /// row is deleted.
    #[tokio::test]
    async fn slot_routing_rows_persist_independently() {
        let (store, _dir) = crate::open_test_store!(crate::config_db::ConfigStore, "config");
        let model = "vendor/slot-model";
        store
            .save_media_routing(model, Some("shared"))
            .await
            .unwrap();
        store
            .save_slot_routing(ModelSlot::Manager, model, Some("manager"))
            .await
            .unwrap();
        store
            .save_slot_routing(ModelSlot::Worker, model, Some("worker"))
            .await
            .unwrap();
        assert_eq!(
            store.get_all_model_routings().await.unwrap(),
            vec![ModelRouting {
                model: model.to_string(),
                provider_order: Some("shared".into()),
                manager_provider_order: Some("manager".into()),
                worker_provider_order: Some("worker".into()),
            }]
        );

        store
            .save_slot_routing(ModelSlot::Manager, model, None)
            .await
            .unwrap();
        let rows = store.get_all_model_routings().await.unwrap();
        assert_eq!(rows[0].manager_provider_order, None);
        assert_eq!(rows[0].provider_order.as_deref(), Some("shared"));
        assert_eq!(rows[0].worker_provider_order.as_deref(), Some("worker"));

        store.save_media_routing(model, None).await.unwrap();
        store
            .save_slot_routing(ModelSlot::Worker, model, None)
            .await
            .unwrap();
        assert!(
            store.get_all_model_routings().await.unwrap().is_empty(),
            "an all-null row is deleted"
        );
    }

    /// A `config_kv` key carrying a `':'` is an integration's own slot: a reload keeps it, and the
    /// write guard accepts it.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn an_integration_namespace_survives_the_reload() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        // The reload below swaps the process-global CONFIG; nothing may leak into parallel tests.
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _ = store.delete_kv("mail:api_key").await;
        let _ = store.delete_kv("video_transcription_model").await;

        store.set_kv("mail:api_key", "k-123").await.unwrap();
        store
            .set_kv("video_transcription_model", "qwen/qwen3.7-flash")
            .await
            .unwrap();

        crate::config::reload_from_db().await.unwrap();

        assert_eq!(
            store.get_kv("mail:api_key").await.unwrap().as_deref(),
            Some("k-123"),
            "a namespaced key belongs to an integration and must survive the reload"
        );
        assert_eq!(
            store
                .get_kv("video_transcription_model")
                .await
                .unwrap()
                .as_deref(),
            Some("qwen/qwen3.7-flash"),
            "an unknown row stays where nothing reads it"
        );

        write_kv_and_update_config("mail:api_key", "k-456")
            .await
            .unwrap();
        assert_eq!(
            store.get_kv("mail:api_key").await.unwrap().as_deref(),
            Some("k-456"),
            "the write guard accepts a namespaced key"
        );
        assert!(
            write_kv_and_update_config("video_transcription_model", "x")
                .await
                .is_err(),
            "the write guard still refuses an unknown unnamespaced key"
        );

        let _ = store.delete_kv("mail:api_key").await;
        let _ = store.delete_kv("video_transcription_model").await;
    }

    /// Chat-slot routing validation: the shipped defaults and a real endpoint prefix pass, while
    /// an unknown provider or a non-ASCII value is refused without touching the stored row.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn slot_routing_order_validates_catalogue_entries_before_writing() {
        crate::util::test::init_test_stores().await;
        let _config = crate::util::test::ConfigFixture::snapshot();
        crate::util::test::with_model_routing_rows(
            &[
                "vendor/routing-defaults",
                "vendor/routing-prefix",
                "vendor/routing-typo",
            ],
            async {
                let defaults_model = "vendor/routing-defaults";
                crate::providers::routing::seed_cache_for_test(
                    defaults_model,
                    Some(vec![
                        "cloudflare/fp8".into(),
                        "pareto-inference/fp8".into(),
                        "deepinfra/fp8".into(),
                    ]),
                );
                let outcome = persist_settled_slot_routing_order(
                    ModelSlot::Manager,
                    defaults_model,
                    "cloudflare,pareto-inference/fp8,deepinfra/fp8",
                )
                .await
                .expect("the shipped defaults are served by the fixture");
                assert_eq!(
                    outcome.value,
                    "cloudflare,pareto-inference/fp8,deepinfra/fp8"
                );
                assert_eq!(outcome.warning, None);

                let prefix_model = "vendor/routing-prefix";
                crate::providers::routing::seed_cache_for_test(
                    prefix_model,
                    Some(vec!["baseten/fp4/us".into()]),
                );
                let outcome = persist_settled_slot_routing_order(
                    ModelSlot::Worker,
                    prefix_model,
                    "baseten/fp4",
                )
                .await
                .expect("a whole-segment prefix of a real tag is accepted");
                assert_eq!(outcome.value, "baseten/fp4");
                assert_eq!(outcome.warning, None);

                let typo_model = "vendor/routing-typo";
                crate::providers::routing::seed_cache_for_test(
                    typo_model,
                    Some(vec!["cloudflare/fp8".into()]),
                );
                persist_settled_slot_routing_order(ModelSlot::Manager, typo_model, "cloudflare")
                    .await
                    .expect("seed a stored order");
                let err =
                    persist_settled_slot_routing_order(ModelSlot::Manager, typo_model, "cloudflar")
                        .await
                        .unwrap_err()
                        .to_string();
                assert!(err.contains("cloudflar"), "{err}");
                assert_eq!(
                    CONFIG.slot_order(ModelSlot::Manager, typo_model).as_deref(),
                    Some("cloudflare"),
                    "a rejected typo leaves the stored CONFIG row unchanged"
                );

                let err = persist_settled_slot_routing_order(
                    ModelSlot::Manager,
                    typo_model,
                    "cloudfl\u{0430}re",
                )
                .await
                .unwrap_err()
                .to_string();
                assert!(err.contains("ASCII"), "{err}");
                assert_eq!(
                    CONFIG.slot_order(ModelSlot::Manager, typo_model).as_deref(),
                    Some("cloudflare"),
                    "a rejected non-ASCII value leaves the stored CONFIG row unchanged"
                );

                let stored_row = crate::config_db::store()
                    .get_all_model_routings()
                    .await
                    .unwrap()
                    .into_iter()
                    .find(|row| row.model == typo_model)
                    .expect("the accepted row exists");
                assert_eq!(
                    stored_row.manager_provider_order.as_deref(),
                    Some("cloudflare"),
                    "rejected saves never reach the DB either"
                );
            },
        )
        .await;
    }

    /// Clearing a slot order skips validation; an offline catalogue saves fail-open with a
    /// warning.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn slot_routing_order_clears_and_fails_open_offline() {
        crate::util::test::init_test_stores().await;
        let _config = crate::util::test::ConfigFixture::snapshot();
        crate::util::test::with_model_routing_rows(
            &["vendor/routing-clear", "vendor/routing-offline"],
            async {
                let model = "vendor/routing-clear";
                crate::providers::routing::seed_cache_for_test(
                    model,
                    Some(vec!["cloudflare/fp8".into()]),
                );
                persist_settled_slot_routing_order(ModelSlot::Worker, model, "cloudflare")
                    .await
                    .expect("store a list");
                let outcome = persist_settled_slot_routing_order(ModelSlot::Worker, model, "")
                    .await
                    .expect("empty clears");
                assert_eq!(outcome.value, "");
                assert_eq!(outcome.warning, None);
                assert_eq!(CONFIG.slot_order(ModelSlot::Worker, model), None);

                let offline_model = "vendor/routing-offline";
                crate::providers::routing::seed_cache_for_test(offline_model, None);
                let outcome = persist_settled_slot_routing_order(
                    ModelSlot::Manager,
                    offline_model,
                    "cloudflare",
                )
                .await
                .expect("an unreachable catalogue is fail-open");
                assert_eq!(outcome.value, "cloudflare");
                assert!(
                    outcome
                        .warning
                        .as_deref()
                        .is_some_and(|w| w.contains("Saved")),
                    "a visible warning accompanies the fail-open save: {:?}",
                    outcome.warning
                );
                assert_eq!(
                    CONFIG
                        .slot_order(ModelSlot::Manager, offline_model)
                        .as_deref(),
                    Some("cloudflare"),
                    "the fail-open value is still written"
                );
            },
        )
        .await;
    }

    /// Under a custom chat endpoint provider routing is inert, so the slot save skips catalogue
    /// validation entirely.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn slot_routing_order_skips_validation_under_custom_chat_endpoint() {
        crate::util::test::init_test_stores().await;
        let _config = crate::util::test::ConfigFixture::snapshot();
        assert!(CONFIG.set_string_field("provider_endpoint", "http://127.0.0.1:9/v1"));
        crate::util::test::with_model_routing_rows(&["vendor/routing-inert"], async {
            let model = "vendor/routing-inert";
            crate::providers::routing::seed_cache_for_test(
                model,
                Some(vec!["cloudflare/fp8".into()]),
            );
            let outcome =
                persist_settled_slot_routing_order(ModelSlot::Manager, model, "cloudflar")
                    .await
                    .expect("inert chat routing is stored without validation");
            assert_eq!(outcome.value, "cloudflar");
            assert_eq!(outcome.warning, None);
            assert_eq!(
                CONFIG.slot_order(ModelSlot::Manager, model).as_deref(),
                Some("cloudflar")
            );
        })
        .await;
    }
}
