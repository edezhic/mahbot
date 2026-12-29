//! Settings page — dynamic configuration editor over the [`crate::config::CONFIG`] snapshot, plus
//! workspaces, users, custom tools and custom roles.

use crate::Workspace;
use crate::audio::output::Unplayable;
use crate::config::CONFIG_KEY_VOICE_ENABLED;
use crate::config::{
    CONFIG, CONFIG_FIELD_AUTOUPDATE, CONFIG_FIELD_IMAGE_GEN_MODEL, CONFIG_FIELD_PROVIDER_ENDPOINT,
    CONFIG_FIELD_PROVIDER_ENDPOINT_KEY, CONFIG_FIELD_VIDEO_MODEL, CONFIG_FIELD_WEB_SEARCH_PROVIDER,
    CONFIG_KEY_AUTOUPDATE, CONFIG_KEY_DEEPSEEK_KEY, CONFIG_KEY_EXA_KEY, CONFIG_KEY_IMAGE_GEN_MODEL,
    CONFIG_KEY_MANAGER_MODEL, CONFIG_KEY_PROVIDER_ENDPOINT, CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
    CONFIG_KEY_PROVIDER_KEY, CONFIG_KEY_TELEGRAM_BOT_TOKEN, CONFIG_KEY_TTS_ENABLED,
    CONFIG_KEY_VIDEO_MODEL, CONFIG_KEY_WEB_SEARCH_PROVIDER, CONFIG_KEY_WORKER_MODEL, ConfigData,
    ModelRouting, ModelSlot,
};
use crate::custom_role::{CustomRole, CustomRoleBehavior};
use crate::telegram_bot_api::{self, Health, Mode};
use crate::tools::custom::ToolListing;
use crate::users::telegram;
use crate::util::model_state::ModelState;
use crate::workspace_profile::MAX_CRITERIA_CHARS;

use iced::widget::Text;
use iced::widget::text::IntoFragment;
use iced::widget::{
    Column, Id, Row, Space, button, checkbox, column, container, image, pick_list, responsive, row,
    text, toggler, tooltip,
};
use iced::{Alignment, Element, Length, Task};

use iced_fonts::lucide;

use std::collections::{HashMap, HashSet};
use std::future::Future;

use super::common::SingleLineEditorState;
use super::custom_roles;
use super::custom_tools;
use super::dialog;
use super::editor_widget::EditorAction;
use super::menus::{ContextMenu, MenuItem};
use super::theme;
use super::users;
use super::widgets;
use super::workspaces;

fn apply_simple_editor_action(
    editor: &mut SingleLineEditorState,
    action: EditorAction,
) -> Task<SettingsMessage> {
    if let Some(task) = super::common::focus_navigation_task(&action) {
        return task;
    }
    editor.apply_action(action);
    Task::none()
}

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Cloud => "Cloud",
        Mode::Local => "Local server",
    }
}

fn telegram_line(status: &telegram_bot_api::Status) -> Option<String> {
    let mode = mode_name(status.serving);
    let switching = status.target != status.serving;
    // Healthy is silence — installed, answering, nothing under way.
    if status.serving == Mode::Local
        && !switching
        && !status.migrating
        && status.health == Health::Running
        && status.last_error.is_none()
    {
        return None;
    }
    let state = if switching {
        Some(format!("switching to {}…", mode_name(status.target)))
    } else if status.last_error.is_some() {
        // A failure is the whole message: a state word would misdescribe it.
        None
    } else if status.serving == Mode::Cloud {
        Some("served by Telegram".to_string())
    } else if status.health == Health::Down {
        Some("not running".to_string())
    } else {
        Some("installing or starting…".to_string())
    };
    let mut line = match state {
        Some(state) => format!("{mode} · {state}"),
        None => mode.to_string(),
    };
    if let Some(reason) = status.last_error.as_deref() {
        line.push_str(" — ");
        line.push_str(reason);
    }
    Some(line)
}

/// Only a local-server failure earns the way back to the cloud, never a quiet bot.
fn telegram_escape(status: &telegram_bot_api::Status) -> bool {
    status.target == Mode::Local && status.last_error.is_some()
}

/// Whether a field belongs to the Models popup: a failed save reopens it.
fn is_model_setting_field(field: &str) -> bool {
    field.starts_with("routing_order:")
        || matches!(
            field,
            CONFIG_FIELD_IMAGE_GEN_MODEL | CONFIG_FIELD_VIDEO_MODEL
        )
        || matches!(
            field.strip_prefix("config:"),
            Some(CONFIG_KEY_MANAGER_MODEL | CONFIG_KEY_WORKER_MODEL)
        )
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum PasswordTarget {
    ProviderKey,
    DeepSeekKey,
    ExaKey,
    TelegramToken,
    TelegramApiId,
    TelegramApiHash,
    EndpointKey,
}

#[derive(Debug, Clone)]
#[expect(private_interfaces)] // ToggleWorkspaceState wraps pub(crate) ToggleKind; CustomToolsMsg
// and CustomRolesMsg wrap pub(crate) message types
pub enum SettingsMessage {
    ConfigField {
        key: &'static str,
        value: String,
    },
    /// A settled field to persist: `field` is the canonical id (`config:<key>`,
    /// `routing_order:<slot>:<model>`), `generation` the counter captured at staging. A mismatch
    /// makes the settle stale, so out-of-order writes cannot land.
    ConfigFieldSettled {
        field: String,
        value: String,
        generation: u64,
    },
    ConfigFieldSettleNow {
        field: String,
    },
    /// An async persist finished: `Ok` carries the canonical value (trimmed, `None` → `""`) and an
    /// optional non-fatal warning; the handler applies it only if its generation is still current.
    ConfigFieldSaveResult {
        field: String,
        generation: u64,
        result: Result<crate::config::PersistOutcome, String>,
    },
    /// Toggle the custom chat-endpoint section: ON only reveals its fields; OFF reverts to
    /// OpenRouter.
    CustomEndpointToggle(bool),
    ModelRoutingOrder {
        slot: ModelSlot,
        model: String,
        action: EditorAction,
    },
    /// A shared-editor action on a stateless config text field, buffered in
    /// [`SettingsState::field_editors`]: the text is staged as a `ConfigField`, settling at once on
    /// [`EditorAction::Submit`].
    ConfigFieldAction {
        key: &'static str,
        action: EditorAction,
    },
    TogglePasswordVisibility(PasswordTarget),
    AutolaunchToggle(bool),
    /// The system's answer to a read of its login registration, tagged with the click count it was
    /// taken under.
    AutolaunchRead {
        epoch: u64,
        read: crate::autostart::LoginRead,
    },
    AutolaunchApplied(Result<Option<bool>, String>),
    OpenTelegramCredentials,
    CloseTelegramCredentials,
    TelegramApiIdInput(EditorAction),
    TelegramApiHashInput(EditorAction),
    SubmitTelegramCredentials,
    RequestSwitchToCloud,
    DismissSwitchToCloud,
    ConfirmSwitchToCloud,
    RetrySwitch,
    TelegramSwitchResult {
        target: Mode,
        result: Result<(), String>,
    },
    WorkspaceMsg(workspaces::WorkspacesMessage),
    /// A workspace-settings switch's new value: applied by the dashboard for the modal's own
    /// workspace, outside the modal's draft model.
    ToggleWorkspaceState(super::ToggleKind, String, bool),
    ToggleAddWorkspaceModal,
    AddWorkspaceName(EditorAction),
    AddWorkspacePath(EditorAction),
    SubmitAddWorkspace,
    AddWorkspaceResult(Result<Workspace, String>),
    UserMsg(users::UsersMessage),
    ToggleAddUserModal,
    AddUserSender(EditorAction),
    SubmitAddUser,
    AddUserResult(Result<crate::users::AddUserOutcome, String>),
    CustomToolsMsg(custom_tools::CustomToolsMessage),
    CustomRolesMsg(custom_roles::CustomRolesMessage),
    McpToggle {
        server: String,
        enabled: bool,
    },
    McpRemove {
        server: String,
    },
    McpRemoveConfirm {
        server: String,
    },
    McpRemoveCancel,
    McpDone(Option<String>),
    OpenModelsPopup,
    /// Close the Models popup — not a cancel: text inside its settle window keeps saving.
    CloseModelsPopup,
    VoiceToggle(bool),
    /// The voice toggle's persist result: `voice_toggle_gen` drops a superseded reply.
    VoiceToggleResult(u64, Result<(), String>),
    StartVoiceEnrollment,
    CancelVoiceEnrollment,
    RetryVoiceModels,
    TtsToggle(bool),
    /// The TTS toggle's persist result: `tts_toggle_gen` drops a superseded reply.
    TtsToggleResult(u64, Result<(), String>),
    TtsRetryModels,
}

const WORKSPACE_SETTINGS_TOOLTIP: &str = "Workspace settings";

fn workspace_settings_message(workspace: &str) -> SettingsMessage {
    SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::OpenSettings(
        workspace.to_string(),
    ))
}

fn workspace_settings_button(workspace: &str) -> Element<'static, SettingsMessage> {
    widgets::icon_tooltip_button(
        lucide::settings()
            .size(theme::TEXT_14)
            .color(theme::TEXT_SECONDARY),
        WORKSPACE_SETTINGS_TOOLTIP,
        Some(workspace_settings_message(workspace)),
        button::DEFAULT_PADDING,
        theme::button_text,
        tooltip::Position::Top,
    )
}

const SETTLE_MS: u64 = 700;

const TEXT_INPUT_KEYS: &[&str] = &[
    CONFIG_KEY_PROVIDER_KEY,
    CONFIG_KEY_PROVIDER_ENDPOINT,
    CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
    CONFIG_KEY_DEEPSEEK_KEY,
    CONFIG_KEY_EXA_KEY,
    CONFIG_KEY_TELEGRAM_BOT_TOKEN,
    CONFIG_KEY_MANAGER_MODEL,
    CONFIG_KEY_WORKER_MODEL,
    CONFIG_KEY_IMAGE_GEN_MODEL,
    CONFIG_KEY_VIDEO_MODEL,
];

const IMMEDIATE_KEYS: &[&str] = &[CONFIG_KEY_WEB_SEARCH_PROVIDER, CONFIG_KEY_AUTOUPDATE];

fn routing_field(slot: ModelSlot, model: &str) -> String {
    format!("routing_order:{}:{model}", slot.as_str())
}

/// The slot and model a routing editor field id names; model ids containing a colon stay whole.
fn parse_routing_field(field: &str) -> Option<(ModelSlot, &str)> {
    let (slot, model) = field.strip_prefix("routing_order:")?.split_once(':')?;
    Some((ModelSlot::parse(slot)?, model))
}

fn slot_label(slot: ModelSlot) -> &'static str {
    match slot {
        ModelSlot::Manager => "Manager-side roles",
        ModelSlot::Worker => "Worker-side roles",
    }
}

fn slot_effective_order(config: &ConfigData, slot: ModelSlot, model: &str) -> String {
    config.provider_order_for(slot, model).unwrap_or_default()
}

pub struct SettingsState {
    config: ConfigData,
    /// Per-field generation counters: a stale settle or persist result is dropped.
    field_gen: HashMap<String, u64>,
    /// Fields with a persist in flight: one per field keeps the DB write order — generations
    /// protect the snapshot only.
    in_flight_persists: HashSet<String>,
    /// Values queued while a persist is in flight, with the generation they were queued at.
    pending_persists: HashMap<String, (String, u64)>,
    /// Per-field inline errors from rejected settles (invalid values are never persisted).
    field_errors: HashMap<String, String>,
    /// Per-field non-blocking warnings from persisted settles (e.g. routing validated fail-open).
    field_warnings: HashMap<String, String>,
    /// Inline warning from the last custom-endpoint save (non-fatal: an unreachable endpoint saved
    /// anyway).
    endpoint_warning: Option<String>,
    /// Last error shown in the page's error banner: endpoint saves, Autolaunch changes, voice/TTS,
    /// a failed Telegram cloud switch, and MCP failures.
    error: Option<String>,
    /// Per-field presentation/undo state, keyed by field id so `view(&self)` stays immutable.
    field_editors: HashMap<String, SingleLineEditorState>,
    /// Never-panicking render fallback for [`Self::field_editor`]; every key is pre-populated.
    empty_field_editor: SingleLineEditorState,
    password_visible: HashSet<PasswordTarget>,
    /// Whether the user revealed the custom-endpoint section this session (UI-only); a failed save
    /// closes it, so the toggle never shows ON while the runtime stays on OpenRouter.
    custom_revealed: bool,
    /// Whether the Models popup is open. Held, not derived: a failed save reopens it.
    models_popup_open: bool,

    /// What the system reports about starting at login — not the config decision; `None` while
    /// unknown.
    autolaunch: Option<bool>,
    /// Whether an apply is running. One at a time, and the switch is inert meanwhile.
    autolaunch_applying: bool,
    /// Bumped by every Autolaunch click, so a late read answer is discarded.
    autolaunch_epoch: u64,
    /// The hint under the switch, from the same read: a masked host says why nothing registers.
    autolaunch_hint: String,

    telegram_credentials_open: bool,
    /// api_id field of the credentials dialog, its own buffer so an abandoned edit is not staged.
    telegram_api_id_input: SingleLineEditorState,
    /// api_hash field of the dialog, rendered masked (masking is render-only).
    telegram_api_hash_input: SingleLineEditorState,
    /// Inline error in the credentials dialog: a rejected save or a refused switch, never a value.
    telegram_credentials_error: Option<String>,
    confirm_switch_to_cloud: bool,
    /// A save-and-switch this page started is in flight, so a double submit cannot start two.
    telegram_switch_busy: bool,

    pub(crate) workspaces_state: workspaces::WorkspacesState,
    show_add_workspace_modal: bool,
    add_workspace_name: SingleLineEditorState,
    add_workspace_path: SingleLineEditorState,
    add_workspace_adding: bool,

    pub(crate) users_state: users::UsersState,
    show_add_user_modal: bool,
    add_user_sender: SingleLineEditorState,
    add_user_adding: bool,

    pub(crate) custom_tools_state: custom_tools::CustomToolsState,

    pub(crate) custom_roles_state: custom_roles::CustomRolesState,

    /// The MCP connection whose Remove was clicked once: the second click is the confirmation.
    mcp_remove_target: Option<String>,

    /// Generation counter for voice toggles: bumped before each one, so stale results drop.
    voice_toggle_gen: u64,

    /// Generation counter for speech-output toggles, so stale results drop.
    tts_toggle_gen: u64,
}

const CUSTOM_ROLE_PROMPT_MIN_HEIGHT: f32 = 120.0;
const CUSTOM_ROLE_PROMPT_MAX_HEIGHT: f32 = 280.0;

/// Space the tools section keeps under the prompt editor: the branching field, label, a few rows.
const CUSTOM_ROLE_TOOLS_MIN_HEIGHT: f32 = 146.0;

/// The behaviours the custom-role window's picker offers, in order: labels from
/// [`CustomRoleBehavior`]'s `Display`, the stored value from `as_str()`.
const BEHAVIORS: [CustomRoleBehavior; 2] =
    [CustomRoleBehavior::Continuous, CustomRoleBehavior::OneOff];

impl SettingsState {
    pub fn new() -> Self {
        // The field editors are seeded from `self.config`, so both reflect one snapshot: two
        // independent `CONFIG` reads could seed editors for a model set `config` does not hold.
        let mut state = Self {
            config: CONFIG.snapshot(),
            field_gen: HashMap::new(),
            in_flight_persists: HashSet::new(),
            pending_persists: HashMap::new(),
            field_errors: HashMap::new(),
            field_warnings: HashMap::new(),
            field_editors: HashMap::new(),
            empty_field_editor: SingleLineEditorState::new(""),
            endpoint_warning: None,
            error: None,
            password_visible: HashSet::new(),
            custom_revealed: false,
            models_popup_open: false,
            autolaunch: None,
            autolaunch_applying: false,
            autolaunch_epoch: 0,
            autolaunch_hint: crate::settings::autolaunch_hint(None),
            telegram_credentials_open: false,
            telegram_api_id_input: SingleLineEditorState::new(""),
            telegram_api_hash_input: SingleLineEditorState::new(""),
            telegram_credentials_error: None,
            confirm_switch_to_cloud: false,
            telegram_switch_busy: false,
            workspaces_state: workspaces::WorkspacesState::new(),
            users_state: users::UsersState::new(),
            show_add_workspace_modal: false,
            add_workspace_name: SingleLineEditorState::new(""),
            add_workspace_path: SingleLineEditorState::new(""),
            add_workspace_adding: false,
            show_add_user_modal: false,
            add_user_sender: SingleLineEditorState::new(""),
            add_user_adding: false,
            custom_tools_state: custom_tools::CustomToolsState::new(),
            custom_roles_state: custom_roles::CustomRolesState::new(),
            mcp_remove_target: None,
            voice_toggle_gen: 0,
            tts_toggle_gen: 0,
        };
        state.resync_field_editors();
        state
    }

    /// Reload the snapshot from CONFIG and read the Autolaunch state; pending debounced settles
    /// survive.
    pub fn refresh(&mut self) -> Task<SettingsMessage> {
        self.config = CONFIG.snapshot();
        self.error = None;
        self.field_errors.clear();
        self.field_warnings.clear();
        self.endpoint_warning = None;
        self.resync_field_editors();
        // A copy built from sources never registers, so there is nothing to read or pay for.
        if crate::self_update::is_published_copy() && !self.autolaunch_applying {
            return self.read_system_autolaunch();
        }
        Task::none()
    }

    fn read_system_autolaunch(&mut self) -> Task<SettingsMessage> {
        self.autolaunch = None;
        let epoch = self.autolaunch_epoch;
        Task::perform(crate::settings::read_login_registration(), move |read| {
            SettingsMessage::AutolaunchRead { epoch, read }
        })
    }

    /// Upsert a field editor from a snapshot value. An identical value is not rewritten (that
    /// would reset the caret and undo stack).
    fn upsert_field_editor(&mut self, field: String, value: &str) {
        self.field_editors
            .entry(field)
            .and_modify(|e| {
                if e.text() != value {
                    e.set_text(value);
                }
            })
            .or_insert_with(|| SingleLineEditorState::new(value));
    }

    /// Re-sync every field editor from the snapshot.
    fn resync_field_editors(&mut self) {
        for key in TEXT_INPUT_KEYS {
            let field = format!("config:{key}");
            let value = self
                .config
                .get_string_field(key)
                .unwrap_or_default()
                .to_string();
            self.upsert_field_editor(field, &value);
        }
        self.resync_routing_editors();
    }

    /// Re-sync the routing-order editors for the two model slots that [`Self::routing_group`]
    /// renders: create a missing one and refresh an existing one to the saved slot order.
    /// [`Self::routing_group`] displays `slot_effective_order` (the saved order with the built-in
    /// default fallback), while the editor is seeded from the saved `slot_order`. A model change
    /// reverts every stale routing field's staged snapshot to CONFIG, bumps its generation and drops
    /// its queued persist, so a pending settle or late result for the old model can neither persist
    /// nor show a stale error or warning after switching away and back.
    fn resync_routing_editors(&mut self) {
        let mut active = HashSet::new();
        for slot in ModelSlot::ALL {
            let model = self.config.slot_model(slot);
            let field = routing_field(slot, &model);
            let value = self
                .config
                .slot_order(slot, &model)
                .unwrap_or_default()
                .to_string();
            self.upsert_field_editor(field.clone(), &value);
            active.insert(field);
        }
        let stale = |field: &str| parse_routing_field(field).is_some() && !active.contains(field);
        let stale_fields: HashSet<String> = self
            .field_gen
            .keys()
            .chain(self.field_editors.keys())
            .chain(self.field_errors.keys())
            .chain(self.field_warnings.keys())
            .chain(self.in_flight_persists.iter())
            .chain(self.pending_persists.keys())
            .filter(|field| stale(field.as_str()))
            .cloned()
            .collect();
        for field in stale_fields {
            // Revert a staged snapshot value (e.g. an invalid edit still being validated) to the
            // stored CONFIG, so switching back cannot reseed the editor from it.
            self.sync_field(&field, None);
            self.bump_gen(&field);
            self.pending_persists.remove(&field);
            self.field_errors.remove(&field);
            self.field_warnings.remove(&field);
        }
    }

    /// Push the canonical value for a field id into its editor, treating an absent snapshot value
    /// as empty. An identical value is not rewritten — that would snap the caret and drop the undo
    /// stack.
    fn resync_field_editor(&mut self, field: &str) {
        let value = self.staged_value(field).unwrap_or_default();
        if let Some(editor) = self.field_editors.get_mut(field) {
            if editor.text() == value {
                return;
            }
            editor.set_text(&value);
        }
    }

    fn field_editor(&self, key: &str) -> &SingleLineEditorState {
        self.field_editors
            .get(key)
            .unwrap_or(&self.empty_field_editor)
    }

    fn field_editor_mut(&mut self, key: &str, initial: &str) -> &mut SingleLineEditorState {
        self.field_editors
            .entry(key.to_string())
            .or_insert_with(|| SingleLineEditorState::new(initial))
    }

    fn handle_field_action(
        &mut self,
        key: &'static str,
        action: EditorAction,
    ) -> Task<SettingsMessage> {
        if let Some(task) = super::common::focus_navigation_task(&action) {
            return task;
        }
        let field = format!("config:{key}");
        self.field_errors.remove(&field);
        self.field_warnings.remove(&field);
        let submit = matches!(action, EditorAction::Submit);
        let (value, changed) = self.apply_field_action(&field, action);
        if submit {
            self.settle_now(&field, value)
        } else if changed {
            self.update(SettingsMessage::ConfigField { key, value })
        } else {
            Task::none()
        }
    }

    /// Apply an editor action to a field's buffer, returning the text and whether it changed. A
    /// no-op key must never settle into a persist.
    fn apply_field_action(&mut self, field: &str, action: EditorAction) -> (String, bool) {
        let initial = self.staged_value(field).unwrap_or_default();
        let editor = self.field_editor_mut(field, &initial);
        let before = editor.text();
        editor.apply_action(action);
        let after = editor.text();
        let changed = before != after;
        (after, changed)
    }

    /// Whether a genuinely non-default custom endpoint is staged or persisted.
    fn custom_endpoint_active_ui(&self) -> bool {
        crate::config::chat_routing_inert(&self.config)
    }

    fn close_add_workspace_modal(&mut self) {
        self.show_add_workspace_modal = false;
        self.add_workspace_name.clear();
        self.add_workspace_path.clear();
        self.add_workspace_adding = false;
    }

    fn close_add_user_modal(&mut self) {
        self.show_add_user_modal = false;
        self.add_user_sender.clear();
        self.add_user_adding = false;
    }

    /// Mirror a config value into both `self.config` and `CONFIG`, so a refresh() cannot revert it.
    fn set_both(&mut self, key: &str, value: &str) {
        let _ = self.config.set_string_field(key, value);
        let _ = crate::config::CONFIG.set_string_field(key, value);
    }

    /// Mirror a toggle as `"true"`/`""` — the empty string keeps the `non_empty` accessor
    /// collapsing to `None`, i.e. disabled.
    fn set_toggle(&mut self, key: &str, enabled: bool) {
        self.set_both(key, if enabled { "true" } else { "" });
    }

    /// Shared voice/speech-output toggle arm: mirror, bump the generation, then hand the switch to
    /// the shared side effect ([`crate::settings`]). The effect settles the stored row first and
    /// the pipeline second, so a failure moves nothing and two rapid toggles cannot leave the
    /// pipeline disagreeing with what is stored.
    fn run_toggle(
        &mut self,
        key: &'static str,
        enabled: bool,
        side_effect: impl Future<Output = Result<(), String>> + Send + 'static,
        bump_gen: fn(&mut SettingsState) -> u64,
        make_result: fn(u64, Result<(), String>) -> SettingsMessage,
    ) -> Task<SettingsMessage> {
        self.set_toggle(key, enabled);
        // Bump generation so stale results from a previous toggle are ignored.
        let toggle_gen = bump_gen(self);

        Task::perform(side_effect, move |result| make_result(toggle_gen, result))
    }

    /// Shared voice/speech-output result arm: stale generations are ignored; a DB error reverts
    /// both snapshots and the pipeline.
    fn handle_toggle_result(
        &mut self,
        key: &str,
        g: u64,
        result: Result<(), String>,
        get_gen: fn(&SettingsState) -> u64,
        get_enabled: fn(&ConfigData) -> &Option<String>,
        on_revert: fn(bool),
    ) -> Task<SettingsMessage> {
        // Ignore results from a superseded toggle.
        if g != get_gen(self) {
            return Task::none();
        }
        match result {
            Ok(()) => Task::none(),
            Err(e) => {
                self.error = Some(e);
                // Revert both snapshots so the toggle isn't shown enabled but lost on restart.
                let current_enabled =
                    crate::config::flag_opt_in(get_enabled(&self.config).as_deref());
                let target_state = !current_enabled;
                self.set_toggle(key, target_state);
                on_revert(target_state);
                Task::none()
            }
        }
    }

    fn bump_gen(&mut self, field: &str) -> u64 {
        let g = self.field_gen.entry(field.to_string()).or_insert(0);
        *g = g.wrapping_add(1);
        *g
    }

    /// The text a field submits on Enter: the editor's live buffer when one exists, because a
    /// rejected routing save rolls the snapshot back while the typed text stays for correction.
    fn submit_value(&self, field: &str) -> String {
        self.field_editors
            .get(field)
            .map(SingleLineEditorState::text)
            .or_else(|| self.staged_value(field))
            .unwrap_or_default()
    }

    fn staged_value(&self, field: &str) -> Option<String> {
        if let Some(key) = field.strip_prefix("config:") {
            return self.config.get_string_field(key).map(String::from);
        }
        if let Some((slot, model)) = parse_routing_field(field) {
            return self.config.slot_order(slot, model).map(str::to_string);
        }
        None
    }

    /// Schedule a settle for a field: bump its generation, then emit `ConfigFieldSettled` after
    /// `delay_ms`, so a stale settle is dropped.
    fn schedule_settle(
        &mut self,
        field: &str,
        value: String,
        delay_ms: u64,
    ) -> Task<SettingsMessage> {
        let generation = self.bump_gen(field);
        let f = field.to_string();
        Task::perform(
            super::widgets::debounce_sleep(delay_ms, generation),
            move |g| SettingsMessage::ConfigFieldSettled {
                field: f,
                value,
                generation: g,
            },
        )
    }

    fn settle_now(&mut self, field: &str, value: String) -> Task<SettingsMessage> {
        self.schedule_settle(field, value, 0)
    }

    /// Spawn the async persist for a settled field, carrying the generation at which it settled so
    /// a stale result is dropped.
    fn spawn_field_persist(field: String, value: String, generation: u64) -> Task<SettingsMessage> {
        let f_async = field.clone();
        let v_async = value;
        Task::perform(
            async move {
                persist_settled_field(&f_async, &v_async)
                    .await
                    .map_err(|e| e.to_string())
            },
            move |result| SettingsMessage::ConfigFieldSaveResult {
                field,
                generation,
                result,
            },
        )
    }

    /// Apply a config key's value to the snapshot. A model change re-keys the routing rows: sync
    /// the routing editors before the next render, so a mid-keystroke name keeps its row.
    fn apply_config_field(&mut self, key: &str, value: &str) {
        let _ = self.config.set_string_field(key, value);
        if matches!(key, CONFIG_KEY_MANAGER_MODEL | CONFIG_KEY_WORKER_MODEL) {
            self.resync_routing_editors();
        }
    }

    fn sync_field(&mut self, field: &str, value: Option<&str>) {
        if let Some((slot, model)) = parse_routing_field(field) {
            let order = crate::config::settled_order(value.unwrap_or_default())
                .or_else(|| CONFIG.slot_order(slot, model));
            ModelRouting::upsert(&mut self.config.model_routings, model, |row| {
                *row.slot_order_mut(slot) = order;
            });
            self.drop_routing_row_if_cleared(model);
            return;
        }
        if let Some(key) = field.strip_prefix("config:") {
            let value = value.map(str::to_owned).or_else(|| {
                crate::config::CONFIG
                    .snapshot()
                    .get_string_field(key)
                    .map(String::from)
            });
            self.apply_config_field(key, value.as_deref().unwrap_or_default());
        }
    }

    fn drop_routing_row_if_cleared(&mut self, model: &str) {
        if crate::config::CONFIG.model_routing_by_key(model).is_none() {
            self.config
                .model_routings
                .retain(|mr| mr.model != model || mr.has_order());
        }
    }

    /// Sync a field's snapshot and editor with the last persisted value: `None` reverts it (a
    /// failed persist on a discrete control), `Some(value)` applies the canonical value, which wins
    /// over a refresh that raced the persist.
    fn sync_persisted(&mut self, field: &str, value: Option<&str>) {
        self.sync_field(field, value);
        self.resync_field_editor(field);
    }

    /// Whether a failed persist rolls the control back: the discrete controls and the custom
    /// endpoint revert; the other free-text fields keep the typed value for correction.
    fn field_reverts_on_error(field: &str) -> bool {
        matches!(
            field,
            CONFIG_FIELD_WEB_SEARCH_PROVIDER
                | CONFIG_FIELD_PROVIDER_ENDPOINT
                | CONFIG_FIELD_AUTOUPDATE
        )
    }

    fn send_voice_command(command: crate::audio::voice::VoiceCommand) -> Task<SettingsMessage> {
        crate::audio::voice::send_command(command);
        Task::none()
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: SettingsMessage) -> Task<SettingsMessage> {
        match msg {
            // Handled by the dashboard before it reaches the page.
            SettingsMessage::ToggleWorkspaceState(..) => Task::none(),
            SettingsMessage::ConfigField { key, value } => {
                self.apply_config_field(key, &value);
                let field = format!("config:{key}");
                self.field_errors.remove(&field);
                self.field_warnings.remove(&field);
                if TEXT_INPUT_KEYS.contains(&key) {
                    self.schedule_settle(&field, value, SETTLE_MS)
                } else if IMMEDIATE_KEYS.contains(&key) {
                    self.settle_now(&field, value)
                } else {
                    // No settle path for this key: the value would stage forever — the silent edit
                    // loss this design removes.
                    tracing::warn!(
                        key,
                        "settings: unclassified config field staged but not persisted"
                    );
                    Task::none()
                }
            }
            SettingsMessage::ConfigFieldSettleNow { field } => {
                let value = self.submit_value(&field);
                self.settle_now(&field, value)
            }
            SettingsMessage::ConfigFieldSettled {
                field,
                value,
                generation,
            } => {
                // Drop settles superseded by a newer edit for the same field (the user
                // typed/toggled again while the timer was running).
                if generation != self.field_gen.get(&field).copied().unwrap_or(0) {
                    return Task::none();
                }
                // Serialize persists per field: one in flight, the newest value queued — two
                // concurrent persists could complete out of order and the older value would land
                // last.
                if self.in_flight_persists.contains(&field) {
                    self.pending_persists.insert(field, (value, generation));
                    return Task::none();
                }
                self.in_flight_persists.insert(field.clone());
                Self::spawn_field_persist(field, value, generation)
            }
            SettingsMessage::ConfigFieldSaveResult {
                field,
                generation,
                result,
            } => {
                // A completed persist frees the field; a value queued while it was in flight is
                // flushed now — it is the user's latest edit.
                let pending = if self.in_flight_persists.remove(&field) {
                    self.pending_persists.remove(&field)
                } else {
                    None
                };
                if let Some((pending_value, queued_generation)) = pending {
                    self.in_flight_persists.insert(field.clone());
                    // Flush with the generation the value was queued at, NOT the current one: a
                    // newer edit drops this result as stale while the value still lands.
                    return Self::spawn_field_persist(field, pending_value, queued_generation);
                }
                // Ignore results from a superseded persist.
                if generation != self.field_gen.get(&field).copied().unwrap_or(0) {
                    return Task::none();
                }
                match result {
                    Ok(outcome) => {
                        self.field_errors.remove(&field);
                        self.sync_persisted(&field, Some(&outcome.value));
                        // Wake the availability loop: Autoupdate back on must take effect now.
                        if field == CONFIG_FIELD_AUTOUPDATE
                            && crate::config::flag_on(Some(outcome.value.as_str()))
                        {
                            crate::self_update::nudge_update_tick();
                        }
                        // Routing validation's fail-open warning has its own per-field slot.
                        if parse_routing_field(&field).is_some() {
                            if let Some(warning) = outcome.warning.clone() {
                                self.field_warnings.insert(field.clone(), warning);
                            } else {
                                self.field_warnings.remove(&field);
                            }
                        }
                        // The endpoint arm's warning has its own slot; a post-write failure that
                        // leaves the save standing is logged by the persist layer.
                        if field == CONFIG_FIELD_PROVIDER_ENDPOINT {
                            self.endpoint_warning = outcome.warning;
                        }
                        Task::none()
                    }
                    Err(e) => {
                        self.field_errors.insert(field.clone(), e.clone());
                        self.field_warnings.remove(&field);
                        if parse_routing_field(&field).is_some() {
                            // Restore the snapshot to the stored CONFIG; the editor buffer keeps
                            // the typed text for correction.
                            self.sync_field(&field, None);
                        }
                        if field == CONFIG_FIELD_PROVIDER_ENDPOINT {
                            self.endpoint_warning = None;
                        }
                        if is_model_setting_field(&field) {
                            self.models_popup_open = true;
                        }
                        if Self::field_reverts_on_error(&field) {
                            self.sync_persisted(&field, None);
                            // A failed endpoint save changed nothing: close the revealed section so
                            // the toggle cannot show ON while the runtime stays on OpenRouter.
                            if field == CONFIG_FIELD_PROVIDER_ENDPOINT {
                                self.custom_revealed = false;
                                self.error = Some(e);
                                // Toggle-off clears both endpoint fields as one action, so no
                                // half-reverted setup.
                                self.sync_persisted(CONFIG_FIELD_PROVIDER_ENDPOINT_KEY, None);
                            }
                        }
                        Task::none()
                    }
                }
            }
            SettingsMessage::CustomEndpointToggle(true) => {
                // ON only reveals: nothing is persisted, and the endpoint activates only when a
                // non-default URL settles.
                self.custom_revealed = true;
                self.field_errors.remove(CONFIG_FIELD_PROVIDER_ENDPOINT);
                Task::none()
            }
            SettingsMessage::CustomEndpointToggle(false) => {
                // OFF reverts to OpenRouter: bump both generations, clear both from the snapshot,
                // then settle the endpoint with `""` so the persist deletes the row.
                self.custom_revealed = false;
                let endpoint_field = CONFIG_FIELD_PROVIDER_ENDPOINT;
                let key_field = CONFIG_FIELD_PROVIDER_ENDPOINT_KEY;
                self.bump_gen(endpoint_field);
                self.bump_gen(key_field);
                self.pending_persists.remove(endpoint_field);
                self.pending_persists.remove(key_field);
                self.config.provider_endpoint = None;
                self.config.provider_endpoint_key = None;
                self.field_errors.remove(endpoint_field);
                self.field_errors.remove(key_field);
                self.endpoint_warning = None;
                self.resync_field_editor(endpoint_field);
                self.resync_field_editor(key_field);
                self.settle_now(endpoint_field, String::new())
            }
            SettingsMessage::ModelRoutingOrder {
                slot,
                model,
                action,
            } => {
                if let Some(task) = super::common::focus_navigation_task(&action) {
                    return task;
                }
                let field = routing_field(slot, &model);
                let (order, changed) = self.apply_field_action(&field, action);
                if !changed {
                    return Task::none();
                }
                self.field_errors.remove(&field);
                self.field_warnings.remove(&field);
                // Stage in the snapshot so the row renders the typed order before the persist.
                let order_opt = Some(order.clone())
                    .filter(|s| !crate::config::parse_provider_order(s).is_empty());
                ModelRouting::upsert(&mut self.config.model_routings, &model, |mr| {
                    *mr.slot_order_mut(slot) = order_opt;
                });
                self.config.model_routings.retain(ModelRouting::has_order);
                self.schedule_settle(&field, order, SETTLE_MS)
            }
            SettingsMessage::ConfigFieldAction { key, action } => {
                self.handle_field_action(key, action)
            }
            SettingsMessage::TogglePasswordVisibility(target) => {
                if !self.password_visible.remove(&target) {
                    self.password_visible.insert(target);
                }
                Task::none()
            }

            SettingsMessage::AutolaunchToggle(enabled) => {
                // A click while an apply runs is lost — intended: applies cannot overtake.
                if self.autolaunch_applying {
                    return Task::none();
                }
                // Optimistic: the switch follows the click, which supersedes any read on its way.
                self.autolaunch_epoch += 1;
                self.autolaunch_applying = true;
                self.autolaunch = Some(enabled);
                Task::perform(
                    async move {
                        crate::settings::apply_autolaunch(enabled)
                            .await
                            .map_err(|failure| failure.message)
                    },
                    SettingsMessage::AutolaunchApplied,
                )
            }
            SettingsMessage::AutolaunchRead { epoch, read } => {
                // Only the newest read counts: an older answer would paint the state the click
                // already replaced. A failed read is unknown, not "off".
                if epoch == self.autolaunch_epoch {
                    self.autolaunch = read.registered;
                    self.autolaunch_hint = crate::settings::autolaunch_hint(read.mask);
                }
                Task::none()
            }
            SettingsMessage::AutolaunchApplied(result) => {
                self.autolaunch_applying = false;
                match result {
                    Ok(state) => {
                        self.autolaunch = state;
                        self.autolaunch_hint = crate::settings::autolaunch_hint(None);
                        Task::none()
                    }
                    Err(e) => {
                        self.error = Some(e);
                        // The failed write leaves the state unknown; read it rather than assert it.
                        self.read_system_autolaunch()
                    }
                }
            }

            SettingsMessage::OpenTelegramCredentials => {
                // Seed from what is on file, so a correction starts from the saved pair — shown
                // only here, always masked.
                self.telegram_api_id_input
                    .set_text(CONFIG.telegram_api_id().as_deref().unwrap_or_default());
                self.telegram_api_hash_input
                    .set_text(CONFIG.telegram_api_hash().as_deref().unwrap_or_default());
                self.telegram_credentials_error = None;
                self.telegram_credentials_open = true;
                Task::none()
            }
            SettingsMessage::CloseTelegramCredentials => {
                self.telegram_credentials_open = false;
                Task::none()
            }
            SettingsMessage::TelegramApiIdInput(action) => {
                apply_simple_editor_action(&mut self.telegram_api_id_input, action)
            }
            SettingsMessage::TelegramApiHashInput(action) => {
                apply_simple_editor_action(&mut self.telegram_api_hash_input, action)
            }
            SettingsMessage::SubmitTelegramCredentials => {
                // One switch at a time: a second would interleave two journaled migrations.
                if self.telegram_switch_active(&telegram_bot_api::status()) {
                    return Task::none();
                }
                let api_id = self.telegram_api_id_input.text();
                let api_hash = self.telegram_api_hash_input.text();
                let (id_error, hash_error) =
                    telegram_bot_api::credential_problems(&api_id, &api_hash);
                if id_error.is_some() || hash_error.is_some() {
                    return Task::none();
                }
                self.telegram_switch_busy = true;
                self.telegram_credentials_error = None;
                Task::perform(
                    async move { save_telegram_credentials_and_switch_local(&api_id, &api_hash).await },
                    |result| SettingsMessage::TelegramSwitchResult {
                        target: Mode::Local,
                        result,
                    },
                )
            }
            SettingsMessage::RequestSwitchToCloud => {
                if !self.telegram_switch_active(&telegram_bot_api::status()) {
                    self.confirm_switch_to_cloud = true;
                }
                Task::none()
            }
            SettingsMessage::DismissSwitchToCloud => {
                self.confirm_switch_to_cloud = false;
                Task::none()
            }
            SettingsMessage::ConfirmSwitchToCloud => {
                self.confirm_switch_to_cloud = false;
                if self.telegram_switch_active(&telegram_bot_api::status()) {
                    return Task::none();
                }
                self.telegram_switch_busy = true;
                Task::perform(
                    async {
                        telegram_bot_api::request_switch(Mode::Cloud)
                            .await
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    },
                    |result| SettingsMessage::TelegramSwitchResult {
                        target: Mode::Cloud,
                        result,
                    },
                )
            }
            SettingsMessage::RetrySwitch => {
                if self.telegram_switch_active(&telegram_bot_api::status()) {
                    return Task::none();
                }
                // The direction comes from the journal, so a retry repeats what was asked for.
                let target = telegram_bot_api::status().target;
                self.telegram_switch_busy = true;
                Task::perform(
                    async move {
                        telegram_bot_api::request_switch(target)
                            .await
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    },
                    move |result| SettingsMessage::TelegramSwitchResult { target, result },
                )
            }
            SettingsMessage::TelegramSwitchResult { target, result } => {
                self.telegram_switch_busy = false;
                match (target, result) {
                    (Mode::Local, Ok(())) => {
                        self.telegram_credentials_open = false;
                        self.telegram_credentials_error = None;
                        self.telegram_api_id_input.clear();
                        self.telegram_api_hash_input.clear();
                    }
                    // The pair is saved but the switch did not start: reopen the dialog to say why.
                    (Mode::Local, Err(e)) => {
                        self.telegram_credentials_open = true;
                        self.telegram_credentials_error = Some(e);
                    }
                    (Mode::Cloud, Ok(())) => {}
                    (Mode::Cloud, Err(e)) => {
                        self.error = Some(format!("The bot could not return to the cloud: {e}"));
                    }
                }
                Task::none()
            }

            // The gate lives in the shared side effect, so the refusal reaches the same error
            // surface as the revert.
            SettingsMessage::VoiceToggle(enabled) => self.run_toggle(
                CONFIG_KEY_VOICE_ENABLED,
                enabled,
                crate::settings::apply_voice_toggle(enabled),
                |s| {
                    s.voice_toggle_gen += 1;
                    s.voice_toggle_gen
                },
                SettingsMessage::VoiceToggleResult,
            ),
            SettingsMessage::VoiceToggleResult(g, result) => self.handle_toggle_result(
                CONFIG_KEY_VOICE_ENABLED,
                g,
                result,
                |s| s.voice_toggle_gen,
                |c| &c.voice_enabled,
                |enabled| {
                    crate::settings::sync_voice_state(enabled);
                },
            ),
            SettingsMessage::TtsToggle(enabled) => self.run_toggle(
                CONFIG_KEY_TTS_ENABLED,
                enabled,
                crate::settings::apply_speech_output_toggle(enabled),
                |s| {
                    s.tts_toggle_gen += 1;
                    s.tts_toggle_gen
                },
                SettingsMessage::TtsToggleResult,
            ),
            SettingsMessage::TtsToggleResult(g, result) => self.handle_toggle_result(
                CONFIG_KEY_TTS_ENABLED,
                g,
                result,
                |s| s.tts_toggle_gen,
                |c| &c.tts_enabled,
                |_| {},
            ),
            SettingsMessage::TtsRetryModels => {
                crate::speech::synth::retry();
                Task::none()
            }
            SettingsMessage::StartVoiceEnrollment => {
                Self::send_voice_command(crate::audio::voice::VoiceCommand::StartEnrollment)
            }
            SettingsMessage::CancelVoiceEnrollment => {
                Self::send_voice_command(crate::audio::voice::VoiceCommand::CancelEnrollment)
            }
            SettingsMessage::RetryVoiceModels => {
                Self::send_voice_command(crate::audio::voice::VoiceCommand::RetryModelLoading)
            }

            SettingsMessage::WorkspaceMsg(msg) => self
                .workspaces_state
                .update(msg)
                .map(SettingsMessage::WorkspaceMsg),

            SettingsMessage::ToggleAddWorkspaceModal => {
                self.show_add_workspace_modal = !self.show_add_workspace_modal;
                if !self.show_add_workspace_modal {
                    self.close_add_workspace_modal();
                }
                Task::none()
            }
            SettingsMessage::AddWorkspaceName(action) => {
                apply_simple_editor_action(&mut self.add_workspace_name, action)
            }
            SettingsMessage::AddWorkspacePath(action) => {
                apply_simple_editor_action(&mut self.add_workspace_path, action)
            }
            SettingsMessage::SubmitAddWorkspace => {
                if self.add_workspace_name.text().is_empty()
                    || self.add_workspace_path.text().is_empty()
                {
                    return Task::none();
                }
                self.add_workspace_adding = true;
                let name = self.add_workspace_name.text();
                let path = self.add_workspace_path.text();
                Task::perform(
                    async move {
                        crate::workspace::store()
                            .add(&name, &path)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    SettingsMessage::AddWorkspaceResult,
                )
            }
            SettingsMessage::AddWorkspaceResult(Ok(ws)) => {
                self.close_add_workspace_modal();
                Task::done(SettingsMessage::WorkspaceMsg(
                    workspaces::WorkspacesMessage::Toast(super::ToastMessage::SuccessMsg(format!(
                        "Workspace '{}' added",
                        ws.name
                    ))),
                ))
            }
            SettingsMessage::AddWorkspaceResult(Err(e)) => {
                self.add_workspace_adding = false;
                Task::done(SettingsMessage::WorkspaceMsg(
                    workspaces::WorkspacesMessage::Toast(super::ToastMessage::Error(e)),
                ))
            }
            SettingsMessage::UserMsg(msg) => {
                self.users_state.update(msg).map(SettingsMessage::UserMsg)
            }

            SettingsMessage::ToggleAddUserModal => {
                self.show_add_user_modal = !self.show_add_user_modal;
                if !self.show_add_user_modal {
                    self.close_add_user_modal();
                }
                Task::none()
            }
            SettingsMessage::AddUserSender(action) => {
                apply_simple_editor_action(&mut self.add_user_sender, action)
            }
            SettingsMessage::SubmitAddUser => {
                if self.add_user_sender.text().is_empty() {
                    return Task::none();
                }
                self.add_user_adding = true;
                let sender = self.add_user_sender.text();
                Task::perform(
                    async move {
                        let store = users::user_store()?;
                        // The dialog already refuses every name it can judge; this is the fallback
                        // for a race or a store error. The Settings bypass cannot complete a
                        // leftover unbound row, so a duplicate would silently no-op while
                        // reporting success; a name matching only by case or Unicode composition
                        // passes this and is refused by `add_user`.
                        crate::users::validate_new_user_name(&sender).map_err(|e| e.to_string())?;
                        if store
                            .user_exists(&sender)
                            .await
                            .map_err(|e| e.to_string())?
                        {
                            return Err(crate::users::name_taken_message(&sender));
                        }
                        let outcome = store.add_user(&sender).await.map_err(|e| e.to_string())?;
                        Ok(outcome)
                    },
                    SettingsMessage::AddUserResult,
                )
            }
            SettingsMessage::AddUserResult(Ok(outcome)) => {
                // The account is added either way; a missing personal workspace folder is a
                // warning, never a whole success.
                let name = self.add_user_sender.text();
                self.close_add_user_modal();
                let refresh = self.users_state.refresh().map(SettingsMessage::UserMsg);
                match outcome {
                    crate::users::AddUserOutcome::Complete => refresh,
                    crate::users::AddUserOutcome::WithoutPersonalWorkspace => Task::batch([
                        refresh,
                        Task::done(SettingsMessage::UserMsg(users::UsersMessage::Toast(
                            super::ToastMessage::Warning(
                                crate::users::missing_personal_workspace_note(&name),
                            ),
                        ))),
                    ]),
                }
            }
            SettingsMessage::AddUserResult(Err(e)) => {
                self.add_user_adding = false;
                Task::done(SettingsMessage::UserMsg(users::UsersMessage::Toast(
                    super::ToastMessage::Error(e),
                )))
            }

            SettingsMessage::CustomToolsMsg(msg) => self
                .custom_tools_state
                .update(msg)
                .map(SettingsMessage::CustomToolsMsg),

            // The list changes only by the admin's actions: re-read after each edit, never poll.
            SettingsMessage::CustomRolesMsg(msg) => self
                .custom_roles_state
                .update(msg)
                .map(SettingsMessage::CustomRolesMsg),

            SettingsMessage::McpToggle { server, enabled } => Task::perform(
                async move {
                    crate::mcp::set_enabled(&server, enabled)
                        .await
                        .err()
                        .map(|error| error.to_string())
                },
                SettingsMessage::McpDone,
            ),
            SettingsMessage::McpRemove { server } => {
                self.mcp_remove_target = Some(server);
                Task::none()
            }
            SettingsMessage::McpRemoveCancel => {
                self.mcp_remove_target = None;
                Task::none()
            }
            SettingsMessage::McpRemoveConfirm { server } => {
                self.mcp_remove_target = None;
                Task::perform(
                    async move {
                        crate::mcp::remove(&server)
                            .await
                            .err()
                            .map(|error| error.to_string())
                    },
                    SettingsMessage::McpDone,
                )
            }
            SettingsMessage::McpDone(error) => {
                if let Some(error) = error {
                    self.error = Some(error);
                }
                Task::none()
            }

            SettingsMessage::OpenModelsPopup => {
                self.models_popup_open = true;
                Task::none()
            }
            SettingsMessage::CloseModelsPopup => {
                self.models_popup_open = false;
                Task::none()
            }
        }
    }

    /// The page's own dialogs, in the order Escape closes them: one list, so [`Self::escape`] and
    /// [`Self::dialog_open`] cannot disagree.
    fn dialogs(&self) -> [bool; 5] {
        [
            self.show_add_workspace_modal,
            self.show_add_user_modal,
            self.telegram_credentials_open,
            self.confirm_switch_to_cloud,
            self.models_popup_open,
        ]
    }

    /// Escape: close the topmost dialog in the page's own order; `true` when one was open.
    pub(crate) fn escape(&mut self) -> (bool, Task<SettingsMessage>) {
        // The users table's inline bind row is cleared the same way but is not a dialog, so it
        // counts as closed here.
        let open = self.dialog_open() || self.users_state.editing_binding();
        let [add_workspace, add_user, telegram, cloud, models] = self.dialogs();
        if add_workspace {
            self.close_add_workspace_modal();
        } else if add_user {
            self.close_add_user_modal();
        } else if telegram {
            self.telegram_credentials_open = false;
        } else if cloud {
            self.confirm_switch_to_cloud = false;
        } else if models {
            self.models_popup_open = false;
        } else {
            self.custom_tools_state.close_details();
            self.custom_roles_state.close_dialogs();
            return (
                open,
                Task::batch([
                    self.workspaces_state
                        .update(workspaces::WorkspacesMessage::Escape)
                        .map(SettingsMessage::WorkspaceMsg),
                    self.users_state
                        .update(users::UsersMessage::Escape)
                        .map(SettingsMessage::UserMsg),
                ]),
            );
        }
        (open, Task::none())
    }

    /// Whether any Settings dialog or window is open — the set that holds the window's chords.
    pub(crate) fn dialog_open(&self) -> bool {
        self.dialogs().into_iter().any(|open| open)
            || self.custom_tools_state.dialog_open()
            || self.custom_roles_state.dialog_open()
            || self.workspaces_state.dialog_open()
            || self.users_state.dialog_open()
    }

    pub fn view<'a>(
        &'a self,
        workspace_map_error: Option<&'a str>,
    ) -> Element<'a, SettingsMessage> {
        let ws_section = self.workspaces_section(workspace_map_error);

        let tools_section = self.custom_tools_section();

        let roles_section = self.custom_roles_section();

        let mut config_sections = Column::new();
        if let Some(application) = self.application_section() {
            config_sections = config_sections
                .push(application)
                .push(Space::new().height(16));
        }
        let config_sections = config_sections
            .push(self.provider_section())
            .push(Space::new().height(16))
            .push(self.integrations_section())
            .push(Space::new().height(16));
        let config_sections = config_sections
            .push(self.audio_section())
            .push(Space::new().height(16));
        // Users, directly under Audio and always before About.
        let config_sections = config_sections
            .push(self.users_section())
            .push(Space::new().height(16))
            .push(Self::about_section());

        // Two strict 50/50 columns sharing ONE outer vertical scroll: both `FillPortion(1)` in one
        // row, so the taller column sets the page length.
        let left_col = config_sections;
        let right_col = column![
            ws_section,
            Space::new().height(16),
            tools_section,
            Space::new().height(16),
            roles_section,
        ];

        let mut content = column![];

        if let Some(ref err) = self.error {
            content = content.push(widgets::error_banner_fill(err));
            content = content.push(Space::new().height(8));
        }

        content = content.push(row![
            container(left_col).width(Length::FillPortion(1)),
            container(right_col)
                .width(Length::FillPortion(1))
                .padding(iced::Padding {
                    left: theme::PAD_16,
                    ..iced::Padding::ZERO
                }),
        ]);

        let scroll = widgets::vscroll(content);

        widgets::page_with_dialog(scroll, self.render_modal_overlay())
    }

    #[expect(clippy::too_many_lines)]
    fn workspaces_section<'a>(
        &'a self,
        map_error: Option<&'a str>,
    ) -> Element<'a, SettingsMessage> {
        let ws = &self.workspaces_state;

        let mut rows = Column::new().spacing(theme::SPACE_4);
        rows = widgets::push_error_banner(rows, ws.load_state.error());
        rows = widgets::push_error_banner(rows, map_error);

        if ws.workspaces.is_empty() {
            // A failed map read is not an empty installation — the banner above stands in.
            if map_error.is_none() {
                rows = rows.push(empty_note("No workspaces configured. Add one below."));
            }
        } else {
            for ws_item in &ws.workspaces {
                let ws_row = container(
                    row![
                        workspace_settings_button(&ws_item.name),
                        text(&ws_item.name)
                            .size(theme::TEXT_14)
                            .color(theme::TEXT_PRIMARY),
                        widgets::tooltip_hint(
                            widgets::badge_pill(
                                ws_item.status.to_string(),
                                theme::workspace_status_color(ws_item.status),
                                widgets::PILL_MODAL,
                            ),
                            "Status",
                        ),
                        // An unconfirmed profile is the workspace waiting, so the row says it
                        // beside the status it is not.
                        match ws.profile_states.get(&ws_item.name) {
                            Some(crate::workspace_profile::ProfileState::Unconfirmed) => {
                                Some(widgets::tooltip_hint(
                                    widgets::badge_pill(
                                        "profile".to_string(),
                                        (theme::TEXT_SECONDARY, theme::HOVER),
                                        widgets::PILL_MODAL,
                                    ),
                                    "Waiting for its profile to be confirmed",
                                ))
                            }
                            Some(crate::workspace_profile::ProfileState::Invalid(error)) => {
                                Some(widgets::tooltip_hint(
                                    widgets::badge_pill(
                                        "profile invalid".to_string(),
                                        theme::workspace_status_color(
                                            crate::WorkspaceStatus::Failed,
                                        ),
                                        widgets::PILL_MODAL,
                                    ),
                                    format!(
                                        "The confirmed profile is invalid ({error}) — the \
                                         workspace runs on the default profile until it is \
                                         fixed"
                                    ),
                                ))
                            }
                            _ => None,
                        },
                        // The path hugs the row's right edge, clipped at the left when too long
                        // (`Wrapping::None` — iced text has no ellipsis).
                        container(
                            widgets::secondary_text(&ws_item.path, theme::TEXT_12)
                                .wrapping(text::Wrapping::None)
                                .width(Length::Fill)
                                .align_x(text::Alignment::Right),
                        )
                        .width(Length::Fill)
                        .clip(true)
                        .align_y(Alignment::Center),
                    ]
                    .spacing(theme::SPACE_10)
                    .align_y(Alignment::Center),
                )
                .padding(theme::PAD_8)
                .style(theme::surface_card_style);

                // Right-click menu; the card's buttons still work: ContextMenu forwards events to
                // the underlay first.
                let ws_row: Element<'_, SettingsMessage> = ContextMenu::new(
                    ws_row,
                    vec![
                        MenuItem::with_icon(
                            iced_fonts::lucide::advanced_text::refresh_cw,
                            "Re-analyze".into(),
                            SettingsMessage::WorkspaceMsg(
                                workspaces::WorkspacesMessage::Reanalyze(ws_item.name.clone()),
                            ),
                        ),
                        MenuItem::with_icon(
                            iced_fonts::lucide::advanced_text::trash,
                            "Delete".into(),
                            SettingsMessage::WorkspaceMsg(
                                workspaces::WorkspacesMessage::DeleteWorkspace(
                                    ws_item.name.clone(),
                                ),
                            ),
                        ),
                    ],
                )
                .into();
                rows = rows.push(ws_row);

                if ws.delete_target.as_ref() == Some(&ws_item.name) {
                    let confirm = delete_confirm_button(
                        SettingsMessage::WorkspaceMsg(
                            workspaces::WorkspacesMessage::ConfirmDelete(ws_item.name.clone()),
                        ),
                        SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::CancelDelete),
                    );
                    rows = rows.push(
                        container(confirm)
                            .padding([theme::PAD_4, theme::PAD_8])
                            .style(theme::pill_style(theme::BG_ELEVATED)),
                    );
                }
            }
        }

        let plus_btn =
            section_plus_button("Add workspace", SettingsMessage::ToggleAddWorkspaceModal);

        let section_content = column![rows];

        section("Workspaces", section_content).with_action(plus_btn)
    }

    #[expect(clippy::too_many_lines)]
    fn users_section(&self) -> Element<'_, SettingsMessage> {
        let us = &self.users_state;

        let mut rows = Column::new().spacing(theme::SPACE_4);

        rows = widgets::push_error_banner(rows, us.load_state.error());

        if us.users.is_empty() {
            // A failed read is not an installation with no users: the banner above is its surface.
            if us.load_state.error().is_none() {
                rows = rows.push(empty_note("No users configured. Add one below."));
            }
        } else {
            for entry in &us.users {
                let user = &entry.record;
                let is_admin = crate::users::is_admin_name(&user.name);

                let telegram_binding = telegram::of(&user.channels);
                let telegram_elem: Element<'_, SettingsMessage> =
                    if let Some(err) = &entry.channels_error {
                        // The channel read failed — surface it instead of "Bind Telegram".
                        widgets::error_banner(err)
                    } else if us.bind_target.as_deref() == Some(&user.name) {
                        let mut row_elements: Vec<Element<'_, SettingsMessage>> = vec![
                            widgets::secondary_text("Telegram:", theme::TEXT_12).into(),
                            Space::new().width(theme::SPACE_8).into(),
                            widgets::single_line_editor(
                                &us.bind_input.buffer,
                                "@username or id",
                                false,
                                Length::Fill,
                                Id::from(format!("bind_input:{}", user.name)),
                                |action| {
                                    SettingsMessage::UserMsg(users::UsersMessage::BindInputChanged(
                                        action,
                                    ))
                                },
                            ),
                            Space::new().width(theme::SPACE_8).into(),
                        ];
                        row_elements.push(
                            button(
                                text(if us.binding { "Binding..." } else { "Bind" })
                                    .size(theme::TEXT_11),
                            )
                            .style(theme::button_secondary)
                            .on_press_maybe(if us.bind_input.text().trim().is_empty() {
                                None
                            } else {
                                Some(SettingsMessage::UserMsg(users::UsersMessage::SubmitBind(
                                    user.name.clone(),
                                )))
                            })
                            .into(),
                        );
                        row_elements.push(
                            button(text("Cancel").size(theme::TEXT_11))
                                .style(theme::button_secondary)
                                .on_press(SettingsMessage::UserMsg(
                                    users::UsersMessage::CloseBindInput,
                                ))
                                .into(),
                        );
                        Row::with_children(row_elements)
                            .spacing(theme::SPACE_4)
                            .align_y(Alignment::Center)
                            .into()
                    } else if let Some(bound) = telegram_binding {
                        let display = telegram::label(&bound.identifier);
                        row![
                            lucide::send::<iced::Theme, iced::Renderer>()
                                .size(theme::TEXT_11)
                                .color(theme::TEXT_MUTED),
                            Space::new().width(theme::SPACE_6),
                            widgets::secondary_text(display, theme::TEXT_12),
                            Space::new().width(theme::SPACE_4),
                            if us.binding {
                                let e: Element<'_, SettingsMessage> = text("Unbinding...")
                                    .size(theme::TEXT_11)
                                    .color(theme::TEXT_MUTED)
                                    .into();
                                e
                            } else {
                                widgets::compact_x_button(
                                    theme::TEXT_SECONDARY,
                                    theme::TEXT_12,
                                    button::DEFAULT_PADDING,
                                    Some(SettingsMessage::UserMsg(
                                        users::UsersMessage::UnbindChannel(user.name.clone()),
                                    )),
                                    Some("Unlink Telegram"),
                                )
                            },
                        ]
                        .align_y(Alignment::Center)
                        .into()
                    } else {
                        button(
                            row![
                                lucide::link::<iced::Theme, iced::Renderer>()
                                    .size(theme::TEXT_11)
                                    .color(theme::BG_BASE),
                                Space::new().width(theme::SPACE_3),
                                text("Bind Telegram").size(theme::TEXT_11),
                            ]
                            .align_y(Alignment::Center),
                        )
                        .style(theme::button_secondary)
                        .on_press(SettingsMessage::UserMsg(
                            users::UsersMessage::OpenBindInput(user.name.clone()),
                        ))
                        .into()
                    };

                let segment = row![
                    text(&user.name)
                        .size(theme::TEXT_14)
                        .color(theme::TEXT_PRIMARY),
                    telegram_elem,
                ]
                .spacing(theme::SPACE_8)
                .align_y(Alignment::Center);

                let mut card_body = Column::new().spacing(theme::SPACE_2).push(segment);
                // The admin holds the whole catalogue implicitly, so a grant line would misstate
                // what they can call.
                if !is_admin && !user.granted_tools.is_empty() {
                    card_body = card_body.push(widgets::secondary_text(
                        format!(
                            "Tools: {}",
                            crate::users::render_grants(&user.granted_tools)
                        ),
                        theme::TEXT_12,
                    ));
                }

                let user_row = container(card_body)
                    .width(Length::Fill)
                    .align_x(Alignment::Start)
                    .align_y(Alignment::Center)
                    .padding(theme::PAD_8)
                    .style(theme::surface_card_style);

                // Right-click menu (Delete); the card's controls still work. The admin is exempt —
                // an empty menu renders a hollow box.
                let user_row: Element<'_, SettingsMessage> = if is_admin {
                    user_row.into()
                } else {
                    ContextMenu::new(
                        user_row,
                        vec![MenuItem::with_icon(
                            iced_fonts::lucide::advanced_text::trash,
                            "Delete".into(),
                            SettingsMessage::UserMsg(users::UsersMessage::DeleteUser(
                                user.name.clone(),
                            )),
                        )],
                    )
                    .into()
                };
                rows = rows.push(user_row);
            }
        }

        let plus_btn = section_plus_button("Add user", SettingsMessage::ToggleAddUserModal);

        section("Users", column![rows]).with_action(plus_btn)
    }

    fn custom_tools_section(&self) -> Element<'_, SettingsMessage> {
        let tools = &self.custom_tools_state;

        let mut rows = Column::new().spacing(theme::SPACE_4);
        rows = widgets::push_error_banner(rows, tools.list.error());

        if tools.list.entries().is_empty() && tools.list.loaded() && tools.list.error().is_none() {
            rows = rows.push(empty_note("No custom tools."));
        }

        for listing in tools.list.entries() {
            rows = rows.push(Self::custom_tool_card(listing));
        }

        section("Custom Tools", rows).into()
    }

    /// One custom tool: a card with the tool's name, plus a warning glyph when its file cannot be
    /// read.
    fn custom_tool_card(listing: &ToolListing) -> Element<'_, SettingsMessage> {
        let mut label = Row::new()
            .spacing(theme::SPACE_4)
            .align_y(Alignment::Center)
            .push(
                text(listing.name())
                    .size(theme::TEXT_13)
                    .font(theme::JETBRAINS_MONO)
                    .color(theme::TEXT_PRIMARY),
            );
        if matches!(listing, ToolListing::Broken(_)) {
            label = label.push(
                lucide::triangle_alert::<iced::Theme, iced::Renderer>()
                    .size(theme::TEXT_14)
                    .color(theme::STATUS_WARNING),
            );
        }

        container(
            button(label)
                .width(Length::Fill)
                .padding(theme::PAD_6)
                .style(theme::button_text)
                .on_press(SettingsMessage::CustomToolsMsg(
                    custom_tools::CustomToolsMessage::OpenDetails(listing.name().to_string()),
                )),
        )
        .width(Length::Fill)
        .style(theme::surface_card_style)
        .into()
    }

    fn custom_tool_dialog(tool: &ToolListing) -> Element<'_, SettingsMessage> {
        let mut body = Column::new().spacing(theme::SPACE_6);
        match tool {
            ToolListing::Broken(_) => {
                body = body.push(
                    text("Not usable — the file cannot be read or its header cannot be parsed")
                        .size(theme::TEXT_13)
                        .color(theme::STATUS_WARNING),
                );
            }
            ToolListing::Usable(entry) => {
                body = body.push(
                    widgets::secondary_text(&entry.description, theme::TEXT_13).width(Length::Fill),
                );
                for param in &entry.params {
                    body = body.push(
                        row![
                            text(&param.name)
                                .size(theme::TEXT_12)
                                .font(theme::JETBRAINS_MONO)
                                .color(theme::TEXT_PRIMARY),
                            widgets::badge_pill(
                                param.ty.as_str().to_string(),
                                (theme::TEXT_SECONDARY, theme::HOVER),
                                widgets::PILL_COMPACT,
                            ),
                            widgets::badge_pill(
                                if param.required {
                                    "required"
                                } else {
                                    "optional"
                                }
                                .to_string(),
                                (theme::TEXT_SECONDARY, theme::HOVER),
                                widgets::PILL_COMPACT,
                            ),
                            widgets::secondary_text(&param.description, theme::TEXT_12)
                                .width(Length::Fill),
                        ]
                        .spacing(theme::SPACE_6)
                        .align_y(Alignment::Center),
                    );
                }
            }
        }

        dialog::dialog_shell(
            column![
                dialog::dialog_title_row(
                    dialog::dialog_title(tool.name()),
                    SettingsMessage::CustomToolsMsg(custom_tools::CustomToolsMessage::CloseDetails),
                ),
                Space::new().height(16),
                container(widgets::vscroll_sized(body, Length::Fill, Length::Shrink))
                    .max_height(320.0),
            ]
            .spacing(theme::SPACE_8)
            .width(Length::Fill),
            620.0,
            24.0,
        )
        .into()
    }

    fn custom_roles_section(&self) -> Element<'_, SettingsMessage> {
        let roles = &self.custom_roles_state;

        let mut rows = Column::new().spacing(theme::SPACE_4);
        rows = widgets::push_error_banner(rows, roles.error.as_deref());

        if roles.roles.is_empty() && roles.loaded && roles.error.is_none() {
            rows = rows.push(empty_note("No custom roles."));
        }

        for role in &roles.roles {
            rows = rows.push(Self::custom_role_card(role));
        }

        section("Custom roles", rows).with_action(section_plus_button(
            "Add role",
            SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::OpenCreate),
        ))
    }

    /// One custom role: name, behaviour label, tool count and two actions; the prompt is not here.
    fn custom_role_card(role: &CustomRole) -> Element<'_, SettingsMessage> {
        let card_body = Column::new()
            .spacing(theme::SPACE_2)
            .push(
                text(&role.name)
                    .size(theme::TEXT_13)
                    .font(theme::JETBRAINS_MONO)
                    .color(theme::TEXT_PRIMARY),
            )
            .push(
                row![
                    widgets::secondary_text(role.behavior.to_string(), theme::TEXT_11),
                    widgets::secondary_text(format!("{} tools", role.tools.len()), theme::TEXT_11),
                ]
                .spacing(theme::SPACE_10),
            );

        container(
            row![
                card_body.width(Length::Fill),
                button(text("Edit").size(theme::TEXT_11))
                    .style(theme::button_secondary)
                    .on_press(SettingsMessage::CustomRolesMsg(
                        custom_roles::CustomRolesMessage::OpenEdit(role.name.clone()),
                    )),
                button(text("Delete").size(theme::TEXT_11))
                    .style(theme::button_danger)
                    .on_press(SettingsMessage::CustomRolesMsg(
                        custom_roles::CustomRolesMessage::DeleteRequest(role.name.clone()),
                    )),
            ]
            .spacing(theme::SPACE_8)
            .align_y(Alignment::Center),
        )
        .width(Length::Fill)
        .padding(theme::PAD_8)
        .style(theme::surface_card_style)
        .into()
    }

    fn custom_role_editor_window(
        editor: &custom_roles::RoleEditor,
    ) -> Element<'_, SettingsMessage> {
        let is_new = editor.original.is_none();
        let title = if is_new {
            "New custom role"
        } else {
            "Edit custom role"
        };
        let submit_label = if is_new { "Add" } else { "Save" };
        let busy_label = if is_new { BUSY_ADDING } else { BUSY_SAVING };
        let mut middle = Column::new().spacing(theme::SPACE_8);

        // Editing never renames: the name is a static row, and submit targets the record by it.
        if let Some(original) = &editor.original {
            middle = middle.push(field_row(
                "Name",
                text(original.clone()).size(theme::TEXT_13).into(),
                None,
            ));
        }

        // The body gets the room between the fields and the footer; `Shrink` keeps the dialog at
        // the body's height.
        middle = middle.push(
            responsive(move |size| Self::custom_role_body(editor, size.height))
                .height(Length::Shrink),
        );

        if let Some(err) = &editor.error {
            middle = middle.push(text(err).size(theme::TEXT_12).color(theme::STATUS_ERROR));
        }

        let name_field = [DialogField {
            label: "Name",
            placeholder: "role name",
            value: &editor.name,
            id: "custom_role_name",
            on_input: |action| {
                SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::Name(action))
            },
        }];
        let fields: &[DialogField] = if is_new { &name_field } else { &[] };

        modal_dialog(
            title.to_string(),
            fields,
            Some(middle.into()),
            submit_label,
            editor.in_flight.then_some(busy_label),
            !editor.name.text().is_empty() && !editor.prompt.text().is_empty() && !editor.in_flight,
            SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::CloseEditor),
            SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::SubmitEditor),
        )
    }

    fn text_line_height(size: f32) -> f32 {
        iced::advanced::text::LineHeight::default()
            .to_absolute(iced::Pixels(size))
            .0
    }

    fn dialog_footer_height() -> f32 {
        theme::SPACE_16
            + Self::text_line_height(theme::TEXT_13)
            + 2.0 * iced::widget::button::DEFAULT_PADDING.y()
    }

    /// The room a failed save's error line takes under the body: the 8px gap and two lines of 12px
    /// text.
    fn custom_role_error_height() -> f32 {
        theme::SPACE_8 + 2.0 * Self::text_line_height(theme::TEXT_12)
    }

    /// The custom-role window's body: never past the room `reported` measures, the tool list
    /// scrolling inside.
    fn custom_role_body(
        editor: &custom_roles::RoleEditor,
        reported: f32,
    ) -> Element<'_, SettingsMessage> {
        let error = if editor.error.is_some() {
            Self::custom_role_error_height()
        } else {
            0.0
        };
        let available = (reported - Self::dialog_footer_height() - error).max(0.0);
        let prompt_max = (available - CUSTOM_ROLE_TOOLS_MIN_HEIGHT)
            .clamp(CUSTOM_ROLE_PROMPT_MIN_HEIGHT, CUSTOM_ROLE_PROMPT_MAX_HEIGHT);

        let mut body = Column::new()
            .spacing(theme::SPACE_8)
            .push(Self::custom_role_prompt(editor, prompt_max));

        let behavior_pick = pick_list(BEHAVIORS, Some(editor.behavior), |behavior| {
            SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::SetBehavior(behavior))
        })
        .text_size(theme::TEXT_13)
        .style(theme::pick_list_style)
        .menu_style(theme::pick_list_menu_style)
        .width(Length::Fill);
        body = body.push(field_row("Default branching", behavior_pick.into(), None));

        body = body.push(Self::custom_role_tool_picker(editor));

        container(widgets::scroll_h_inset(body))
            .max_height(available)
            .into()
    }

    fn custom_role_prompt(
        editor: &custom_roles::RoleEditor,
        max_height: f32,
    ) -> Element<'_, SettingsMessage> {
        let prompt_editor =
            super::editor_widget::EditorWidget::new(&editor.prompt, "custom_role_prompt")
                .enter(super::editor_widget::EnterBehavior::Newline)
                .keyboard_passthrough(super::is_dashboard_shortcut)
                .placeholder("The instructions the agents of this role must always follow")
                .min_height(CUSTOM_ROLE_PROMPT_MIN_HEIGHT)
                .max_height(max_height)
                .padding(theme::PAD_5);
        container(iced::Element::new(prompt_editor).map(|action| {
            SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::Prompt(action))
        }))
        .width(Length::Fill)
        .height(Length::Shrink)
        .style(theme::elevated_card_style)
        .into()
    }

    /// The custom-role tool list: the catalogue plus any stored name this installation cannot
    /// serve, then one row per script.
    fn custom_role_tool_picker(editor: &custom_roles::RoleEditor) -> Element<'_, SettingsMessage> {
        let mut tool_rows = Column::new().spacing(theme::SPACE_2);

        let unavailable = editor
            .tools
            .iter()
            .filter(|entry| !crate::tools::grants::is_script_entry(entry))
            .map(|entry| crate::tools::grants::tool_name(entry))
            .filter(|tool| !editor.catalog.contains(tool))
            .map(str::to_string)
            .collect::<Vec<String>>();
        let rows = editor
            .catalog
            .iter()
            .map(|name| ((*name).to_string(), false))
            .chain(unavailable.into_iter().map(|name| (name, true)));
        for (label, is_unavailable) in rows {
            let shown = if is_unavailable {
                format!("{label} (not available here)")
            } else {
                label.clone()
            };
            match (!is_unavailable)
                .then(|| crate::tools::grants::kinds_of(crate::tools::grants::Holder::Role, &label))
                .flatten()
            {
                Some(vocab) => {
                    let held = editor.held_kinds(&label);
                    tool_rows = tool_rows.push(widgets::secondary_text(shown, theme::TEXT_12));
                    for kind in vocab {
                        let on = held.iter().any(|k| k == &kind);
                        tool_rows = tool_rows.push(
                            checkbox(on)
                                .label(format!("    {kind}"))
                                .text_size(theme::TEXT_12)
                                .style(theme::checkbox_style)
                                .on_toggle({
                                    let label = label.clone();
                                    let kind = kind.clone();
                                    move |_| {
                                        SettingsMessage::CustomRolesMsg(
                                            custom_roles::CustomRolesMessage::ToggleToolKind {
                                                tool: label.clone(),
                                                kind: kind.clone(),
                                            },
                                        )
                                    }
                                }),
                        );
                    }
                }
                None => {
                    tool_rows = tool_rows.push(
                        checkbox(editor.tools.iter().any(|tool| tool == &label))
                            .label(shown)
                            .text_size(theme::TEXT_12)
                            .style(theme::checkbox_style)
                            .on_toggle(move |_| {
                                SettingsMessage::CustomRolesMsg(
                                    custom_roles::CustomRolesMessage::ToggleTool(label.clone()),
                                )
                            }),
                    );
                }
            }
        }

        for row in Self::custom_role_script_rows(editor) {
            tool_rows = tool_rows.push(row);
        }

        column![
            widgets::secondary_text("Tools", theme::TEXT_13),
            widgets::vscroll(tool_rows),
        ]
        .spacing(theme::SPACE_4)
        .into()
    }

    fn custom_role_script_rows(
        editor: &custom_roles::RoleEditor,
    ) -> Vec<Element<'_, SettingsMessage>> {
        let unavailable = editor
            .tools
            .iter()
            .filter_map(|entry| crate::tools::grants::script_of(entry))
            .filter(|name| !editor.scripts.iter().any(|script| script == name))
            .map(str::to_string)
            .collect::<Vec<String>>();
        let mut rows = vec![
            widgets::secondary_text(
                "Custom tools (your shared folder's scripts)",
                theme::TEXT_12,
            )
            .into(),
        ];
        if editor.scripts.is_empty() && unavailable.is_empty() {
            rows.push(
                text("No scripts in your shared folder.")
                    .size(theme::TEXT_11)
                    .color(theme::TEXT_MUTED)
                    .into(),
            );
        }
        let scripts = editor
            .scripts
            .iter()
            .map(|name| (name.clone(), false))
            .chain(unavailable.into_iter().map(|name| (name, true)));
        for (name, is_unavailable) in scripts {
            let entry = crate::tools::grants::script_entry(&name);
            // The stored spelling, so a script named like a tool never shares its label.
            let shown = if is_unavailable {
                format!("{entry} (not available here)")
            } else {
                entry.clone()
            };
            rows.push(
                checkbox(editor.tools.iter().any(|held| held == &entry))
                    .label(shown)
                    .text_size(theme::TEXT_12)
                    .style(theme::checkbox_style)
                    .on_toggle(move |_| {
                        SettingsMessage::CustomRolesMsg(
                            custom_roles::CustomRolesMessage::ToggleScript(name.clone()),
                        )
                    })
                    .into(),
            );
        }
        rows
    }

    fn custom_role_delete_dialog(name: &str) -> Element<'_, SettingsMessage> {
        confirm_dialog(
            format!("Delete custom role {name}?"),
            "This removes the role's record. Automations addressed to it can no longer wake \
             anyone, and the role's continued branches can never be resumed.",
            dialog::DialogAction::secondary(
                "Keep",
                SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::DismissDelete),
            ),
            dialog::DialogAction::danger(
                "Delete",
                SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::ConfirmDelete),
            ),
        )
    }

    fn custom_roles_modal(&self) -> Option<Element<'_, SettingsMessage>> {
        if let Some(editor) = &self.custom_roles_state.editor {
            let dialog = Self::custom_role_editor_window(editor);
            return Some(widgets::modal_backdrop(
                dialog,
                SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::CloseEditor),
                0.5,
            ));
        }
        if let Some(name) = self.custom_roles_state.delete_target.as_deref() {
            let dialog = Self::custom_role_delete_dialog(name);
            return Some(widgets::modal_backdrop(
                dialog,
                SettingsMessage::CustomRolesMsg(custom_roles::CustomRolesMessage::DismissDelete),
                0.5,
            ));
        }
        None
    }

    fn settings_dialog<'a>(
        editor: &'a workspaces::WorkspaceSettings,
        workspace: Option<&'a Workspace>,
    ) -> Element<'a, SettingsMessage> {
        let paused = workspace.is_some_and(|w| w.paused);
        let maintenance_enabled = workspace.is_some_and(|w| w.maintenance_enabled);
        let name = editor.workspace.clone();
        let maintenance_toggle = toggler(maintenance_enabled)
            .style(theme::toggler_style)
            .on_toggle({
                let name = name.clone();
                move |on| {
                    SettingsMessage::ToggleWorkspaceState(
                        super::ToggleKind::Maintenance,
                        name.clone(),
                        on,
                    )
                }
            });
        let pause_toggle = toggler(paused)
            .style(theme::toggler_style)
            .on_toggle(move |on| {
                SettingsMessage::ToggleWorkspaceState(super::ToggleKind::Pause, name.clone(), on)
            });
        let body = column![
            field_row(
                "Maintainer",
                maintenance_toggle.into(),
                Some("Runs the background maintainer"),
            ),
            field_row(
                "Pause pipeline",
                pause_toggle.into(),
                Some("Freezes the pipeline until resumed"),
            ),
            Space::new().height(8),
            settings_subheading(theme::workspace_diagnostics_icon(), "Diagnostics commands"),
            Self::settings_diagnostics_section(editor),
            Space::new().height(8),
            settings_subheading(theme::workspace_profile_icon(), "Workspace profile"),
            Self::settings_profile_section(editor),
        ]
        .spacing(theme::SPACE_10)
        .width(Length::Fill);

        dialog::dialog_shell(
            column![
                dialog::dialog_title_row(
                    dialog::dialog_title(format!("Settings: {}", editor.workspace)),
                    SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::SettingsDiscard),
                ),
                Space::new().height(16),
                widgets::vscroll_sized(body, Length::Fill, Length::Fixed(520.0)),
            ]
            .spacing(theme::SPACE_4)
            .width(Length::Fill),
            720.0,
            24.0,
        )
        .into()
    }

    fn settings_diagnostics_section(
        editor: &workspaces::WorkspaceSettings,
    ) -> Element<'_, SettingsMessage> {
        let ws_name = editor.workspace.clone();
        let draft = &editor.diagnostics;
        let mut rows_col = Column::new().spacing(theme::SPACE_8);

        if let Some(err) = draft.error.as_deref() {
            rows_col = rows_col.push(widgets::error_banner(err));
        }

        for (i, label) in crate::DiagnosticsCommands::COMMAND_LABELS
            .iter()
            .enumerate()
        {
            rows_col = rows_col.push(
                row![
                    widgets::secondary_text(*label, theme::TEXT_12)
                        .width(Length::Fixed(120.0))
                        .align_y(Alignment::Center),
                    widgets::single_line_editor(
                        &draft.buffers[i].buffer,
                        "(skipped)",
                        false,
                        Length::Fill,
                        Id::from(format!("diagnostics:{ws_name}:{i}")),
                        {
                            let name = ws_name.clone();
                            move |action| {
                                SettingsMessage::WorkspaceMsg(
                                    workspaces::WorkspacesMessage::DiagnosticsFieldEdited(
                                        name.clone(),
                                        i,
                                        action,
                                    ),
                                )
                            }
                        },
                    ),
                ]
                .spacing(theme::SPACE_8)
                .align_y(Alignment::Center),
            );
        }

        rows_col = rows_col.push(Space::new().height(8));
        rows_col = rows_col.push(
            row![
                button(row![
                    lucide::refresh_cw::<iced::Theme, iced::Renderer>()
                        .size(theme::TEXT_12)
                        .color(theme::TEXT_MUTED),
                    Space::new().width(theme::SPACE_4),
                    text("Re-discover").size(theme::TEXT_12),
                ])
                .style(theme::button_text)
                .on_press(SettingsMessage::WorkspaceMsg(
                    workspaces::WorkspacesMessage::RediscoverDiagnostics(ws_name.clone()),
                )),
                Space::new().width(Length::Fill),
                button(
                    text(if draft.busy { "Working…" } else { "Save" })
                        .size(theme::TEXT_12)
                        .color(if draft.busy {
                            theme::TEXT_MUTED
                        } else {
                            theme::ACCENT
                        }),
                )
                .style(theme::button_text)
                .on_press_maybe(if draft.busy {
                    None
                } else {
                    Some(SettingsMessage::WorkspaceMsg(
                        workspaces::WorkspacesMessage::SaveDiagnostics(ws_name.clone()),
                    ))
                }),
            ]
            .align_y(Alignment::Center),
        );

        rows_col.into()
    }

    /// The profile half: one block per stage — what runs it, the picker that changes it, and the
    /// list in force.
    fn settings_profile_section(
        editor: &workspaces::WorkspaceSettings,
    ) -> Element<'_, SettingsMessage> {
        if let Some(err) = editor.profile_error.as_deref() {
            return widgets::error_banner(err);
        }
        let Some(profile) = editor.profile.as_ref() else {
            return text("Reading the profile…")
                .size(theme::TEXT_12)
                .color(theme::TEXT_MUTED)
                .into();
        };

        let mut body = Column::new().spacing(theme::SPACE_10);

        if let Some(err) = profile.error.as_deref() {
            body = body.push(widgets::error_banner(err));
        }
        if let Some(err) = profile.unreadable.as_deref() {
            body = body.push(widgets::error_banner(err));
            body = body.push(widgets::secondary_text(
                if profile.unconfirmed {
                    "This profile cannot be read, and the workspace is not confirmed yet — reset \
                     it to the default to make it readable, then confirm it."
                } else {
                    "This profile cannot be read — the workspace runs on the default profile \
                     until it is reset."
                },
                theme::TEXT_12,
            ));
        } else {
            if profile.unconfirmed {
                body = body.push(widgets::secondary_text(
                    "This profile is not confirmed yet — the workspace's pipeline waits until \
                         it is, so an edit here takes effect only after that.",
                    theme::TEXT_12,
                ));
            }
            for slot in &profile.slots {
                body = body.push(Self::profile_slot_block(slot));
            }
        }

        let mut actions = Row::new()
            .spacing(theme::SPACE_8)
            .align_y(Alignment::Center);
        if profile.unreadable.is_some() {
            actions = actions.push(
                button(text("Reset to the default").size(theme::TEXT_12))
                    .style(theme::button_secondary)
                    .on_press_maybe((!profile.busy).then_some(SettingsMessage::WorkspaceMsg(
                        workspaces::WorkspacesMessage::ResetProfile,
                    ))),
            );
        } else {
            actions = actions.push(Space::new().width(Length::Fill)).push(
                button(
                    text(if profile.busy {
                        "Saving…"
                    } else {
                        "Save Profile"
                    })
                    .size(theme::TEXT_12),
                )
                .style(theme::button_secondary)
                .on_press_maybe((!profile.busy).then_some(
                    SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::SaveProfile),
                )),
            );
        }
        body = body.push(actions);

        body.into()
    }

    fn profile_slot_block(slot: &workspaces::SlotEditor) -> Element<'_, SettingsMessage> {
        let selected = slot
            .options
            .iter()
            .find(|option| option.value == slot.staffing)
            .cloned();
        let stage = slot.slot;
        let mut block = Column::new().spacing(theme::SPACE_6).push(
            row![
                text(slot.slot.token())
                    .size(theme::TEXT_13)
                    .color(theme::TEXT_PRIMARY)
                    .font(theme::FONT_BOLD),
                widgets::secondary_text(slot.runs.clone(), theme::TEXT_12).width(Length::Fill),
                widgets::badge_pill(
                    slot.origin.clone(),
                    (theme::TEXT_SECONDARY, theme::HOVER),
                    widgets::PILL_MODAL,
                ),
            ]
            .spacing(theme::SPACE_6)
            .align_y(Alignment::Center),
        );
        block = block.push(
            pick_list(slot.options.clone(), selected, move |option| {
                SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::ProfileRolePicked(
                    stage,
                    option.value,
                ))
            })
            .style(theme::pick_list_style)
            .menu_style(theme::pick_list_menu_style)
            .padding([theme::PAD_4, theme::PAD_8])
            .width(Length::Fill),
        );

        if let Some(field) = &slot.criteria {
            // The limit is judged on the trimmed text, so the counter measures the same thing — a
            // trailing newline must not read as over the bound.
            let chars = field.buffer.text().trim().chars().count();
            block = block.push(
                row![
                    text(format!("criteria — {}", field.origin))
                        .size(theme::TEXT_11)
                        .color(theme::TEXT_MUTED)
                        .width(Length::Fill),
                    text(format!("{chars}/{MAX_CRITERIA_CHARS}"))
                        .size(theme::TEXT_11)
                        .color(if chars > MAX_CRITERIA_CHARS {
                            theme::STATUS_ERROR
                        } else {
                            theme::TEXT_SECONDARY
                        }),
                ]
                .align_y(Alignment::Center),
            );
            if !field.in_force.is_empty() {
                block = block.push(
                    container(widgets::vscroll_sized(
                        widgets::secondary_text(&field.in_force, theme::TEXT_11),
                        Length::Fill,
                        Length::Fixed(96.0),
                    ))
                    .padding(theme::PAD_4)
                    .style(theme::elevated_card_style),
                );
            }
            block = block.push(
                container(
                    iced::Element::new(
                        super::editor_widget::EditorWidget::new(
                            &field.buffer,
                            Id::from(field.id.clone()),
                        )
                        .enter(super::editor_widget::EnterBehavior::Newline)
                        .keyboard_passthrough(super::is_dashboard_shortcut)
                        .placeholder(field.placeholder)
                        .min_height(110.0)
                        .max_height(220.0)
                        .padding(theme::PAD_5),
                    )
                    .map(move |action| {
                        SettingsMessage::WorkspaceMsg(
                            workspaces::WorkspacesMessage::ProfileCriteriaEdited(stage, action),
                        )
                    }),
                )
                .width(Length::Fill)
                .height(Length::Shrink)
                .style(theme::elevated_card_style),
            );
        }

        container(block)
            .padding(theme::PAD_8)
            .width(Length::Fill)
            .style(theme::surface_card_style)
            .into()
    }

    fn render_modal_overlay(&self) -> Element<'_, SettingsMessage> {
        if self.show_add_workspace_modal {
            let dialog = self.add_workspace_dialog();
            modal_overlay(dialog, SettingsMessage::ToggleAddWorkspaceModal)
        } else if self.show_add_user_modal {
            let dialog = self.add_user_dialog();
            modal_overlay(dialog, SettingsMessage::ToggleAddUserModal)
        } else if let Some(ref del_user) = self.users_state.delete_target {
            let dialog = Self::user_delete_dialog(del_user);
            modal_overlay(
                dialog,
                SettingsMessage::UserMsg(users::UsersMessage::CancelDelete),
            )
        } else if let Some(editor) = self.workspaces_state.settings.as_ref() {
            let workspace = self
                .workspaces_state
                .workspaces
                .iter()
                .find(|w| w.name == editor.workspace);
            modal_overlay(
                Self::settings_dialog(editor, workspace),
                SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::SettingsDismiss),
            )
        } else if let Some(tool) = self.custom_tools_state.details() {
            let dialog = Self::custom_tool_dialog(tool);
            modal_overlay(
                dialog,
                SettingsMessage::CustomToolsMsg(custom_tools::CustomToolsMessage::CloseDetails),
            )
        } else if let Some(roles_modal) = self.custom_roles_modal() {
            roles_modal
        } else if self.telegram_credentials_open {
            let dialog = self.telegram_credentials_dialog();
            modal_overlay(dialog, SettingsMessage::CloseTelegramCredentials)
        } else if self.confirm_switch_to_cloud {
            let dialog = Self::switch_to_cloud_dialog();
            modal_overlay(dialog, SettingsMessage::DismissSwitchToCloud)
        } else if self.models_popup_open {
            let dialog = self.models_dialog();
            modal_overlay(dialog, SettingsMessage::CloseModelsPopup)
        } else {
            widgets::no_dialog()
        }
    }

    fn user_delete_dialog(user_name: &str) -> Element<'_, SettingsMessage> {
        confirm_dialog(
            format!("Delete user {user_name}?"),
            "This permanently removes the user and all their \
             channel bindings (including Telegram) — their access is cut \
             immediately. Their sessions, chat history, and userspace \
             files are preserved.",
            dialog::DialogAction::secondary(
                "Keep user",
                SettingsMessage::UserMsg(users::UsersMessage::CancelDelete),
            ),
            dialog::DialogAction::danger(
                "Delete",
                SettingsMessage::UserMsg(users::UsersMessage::ConfirmDelete(user_name.to_string())),
            ),
        )
    }

    fn add_workspace_dialog(&self) -> Element<'_, SettingsMessage> {
        modal_dialog(
            "Add Workspace".to_string(),
            &[
                DialogField {
                    label: "Name",
                    placeholder: "workspace name",
                    value: &self.add_workspace_name.buffer,
                    id: "add_workspace_name",
                    on_input: SettingsMessage::AddWorkspaceName,
                },
                DialogField {
                    label: "Path",
                    placeholder: "/path/to/workspace",
                    value: &self.add_workspace_path.buffer,
                    id: "add_workspace_path",
                    on_input: SettingsMessage::AddWorkspacePath,
                },
            ],
            None,
            "Add",
            self.add_workspace_adding.then_some(BUSY_ADDING),
            !self.add_workspace_name.text().is_empty()
                && !self.add_workspace_path.text().is_empty(),
            SettingsMessage::ToggleAddWorkspaceModal,
            SettingsMessage::SubmitAddWorkspace,
        )
    }

    fn add_user_dialog(&self) -> Element<'_, SettingsMessage> {
        let name = self.add_user_sender.text();
        let problem = if name.is_empty() {
            None
        } else {
            crate::users::new_account_name_problem(
                &name,
                self.users_state
                    .users
                    .iter()
                    .map(|entry| entry.record.name.as_str()),
            )
        };
        let submit_enabled = !name.is_empty() && problem.is_none();
        let line = problem.unwrap_or_else(|| " ".to_string());
        modal_dialog(
            "Add User".to_string(),
            &[DialogField {
                label: "Name",
                placeholder: "user name",
                value: &self.add_user_sender.buffer,
                id: "add_user_sender",
                on_input: SettingsMessage::AddUserSender,
            }],
            Some(
                text(line)
                    .size(theme::TEXT_11)
                    .color(theme::STATUS_ERROR)
                    .into(),
            ),
            "Add",
            self.add_user_adding.then_some(BUSY_ADDING),
            submit_enabled,
            SettingsMessage::ToggleAddUserModal,
            SettingsMessage::SubmitAddUser,
        )
    }

    // Config field ids are `config:<key>`, derived from the `CONFIG_FIELD_*`/`CONFIG_KEY_*`
    // constants; routing fields use `routing_order:<slot>:<model>`.

    fn config_text_field<'a>(
        &'a self,
        label: &'static str,
        placeholder: &'static str,
        key: &'static str,
    ) -> Element<'a, SettingsMessage> {
        let field = format!("config:{key}");
        let error = self.field_errors.get(&field).map(String::as_str);
        field_row_with_error(
            label,
            self.config_text_editor(placeholder, key),
            None,
            error,
        )
    }

    fn config_text_editor<'a>(
        &'a self,
        placeholder: &'static str,
        key: &'static str,
    ) -> Element<'a, SettingsMessage> {
        let field = format!("config:{key}");
        widgets::single_line_editor(
            &self.field_editor(&field).buffer,
            placeholder,
            true,
            Length::Fill,
            Id::from(field.clone()),
            move |action| SettingsMessage::ConfigFieldAction { key, action },
        )
    }

    fn config_model_slot_field<'a>(
        &'a self,
        placeholder: &'static str,
        key: &'static str,
        label: &'static str,
    ) -> Element<'a, SettingsMessage> {
        let field = format!("config:{key}");
        let error = self.field_errors.get(&field).map(String::as_str);
        let mut col = column![
            inline_label(label, 0.0, theme::TEXT_SECONDARY),
            self.config_text_editor(placeholder, key),
        ]
        .spacing(theme::SPACE_2);
        if let Some(err) = error {
            col = col.push(inline_error(err, 0.0));
        }
        col.into()
    }

    fn config_password_field<'a>(
        &'a self,
        label: &'static str,
        target: PasswordTarget,
        placeholder: &'static str,
        key: &'static str,
        highlight: bool,
    ) -> Element<'a, SettingsMessage> {
        let field = format!("config:{key}");
        let error = self.field_errors.get(&field).map(String::as_str);
        field_row_with_error(
            label,
            widgets::password_field_editor(
                &self.field_editor(&field).buffer,
                placeholder,
                self.password_visible.contains(&target),
                Length::Fill,
                highlight,
                Id::from(field.clone()),
                move |action| SettingsMessage::ConfigFieldAction { key, action },
                SettingsMessage::TogglePasswordVisibility(target),
            ),
            None,
            error,
        )
    }

    fn application_section(&self) -> Option<Element<'_, SettingsMessage>> {
        let mut rows: Vec<Element<'_, SettingsMessage>> = Vec::new();
        if crate::settings::autolaunch_available() {
            // The switch reports the system, so an unknown state says so instead of asserting
            // "off".
            let control: Element<'_, SettingsMessage> = match self.autolaunch {
                Some(state) => {
                    let switch = toggler(state).style(theme::toggler_style);
                    // Inert while an apply runs: a click now would be lost.
                    let switch = if self.autolaunch_applying {
                        switch
                    } else {
                        switch.on_toggle(SettingsMessage::AutolaunchToggle)
                    };
                    switch.into()
                }
                None => text("Checking…")
                    .size(theme::TEXT_13)
                    .color(theme::TEXT_FAINT)
                    .into(),
            };
            rows.push(field_row(
                "Autolaunch",
                control,
                Some(self.autolaunch_hint.as_str()),
            ));
        }
        if crate::settings::autoupdate_available() {
            let autoupdate = crate::config::flag_on(self.config.autoupdate.as_deref());
            rows.push(field_row(
                "Autoupdate",
                toggler(autoupdate)
                    .on_toggle(|on| SettingsMessage::ConfigField {
                        key: CONFIG_KEY_AUTOUPDATE,
                        value: if on { "true" } else { "false" }.to_string(),
                    })
                    .style(theme::toggler_style)
                    .into(),
                Some("Installs newer versions by itself"),
            ));
        }
        if rows.is_empty() {
            return None;
        }
        Some(section("Application", Column::from_iter(rows)).into())
    }

    fn provider_section(&self) -> Element<'_, SettingsMessage> {
        // The API key field is highlighted until a valid key is present; with a custom endpoint it
        // is only needed for media.
        let custom_active = self.custom_endpoint_active_ui();
        let api_key_unset = !custom_active
            && self
                .config
                .provider_key
                .as_deref()
                .is_none_or(|key| key.trim().is_empty());
        let custom_section_open = custom_active || self.custom_revealed;

        let mut rows: Vec<Element<'_, SettingsMessage>> = vec![
            self.config_password_field(
                "OpenRouter key",
                PasswordTarget::ProviderKey,
                "sk-or-v1-...",
                CONFIG_KEY_PROVIDER_KEY,
                api_key_unset,
            ),
            field_row(
                "Custom endpoint",
                toggler(custom_section_open)
                    .on_toggle(SettingsMessage::CustomEndpointToggle)
                    .style(theme::toggler_style)
                    .into(),
                Some("custom chat-completions server (e.g. llama.cpp or vLLM)"),
            ),
        ];

        if custom_section_open {
            // Endpoint URL — free text, settled on Enter / debounce; an unreachable endpoint still
            // saves, with a warning.
            let mut endpoint_row = self.config_text_field(
                "Endpoint URL",
                "https://openrouter.ai/api/v1",
                CONFIG_KEY_PROVIDER_ENDPOINT,
            );
            if let Some(w) = self.endpoint_warning.as_ref() {
                endpoint_row = column![endpoint_row, inline_warning(w, FIELD_ROW_INLINE_PAD)]
                    .spacing(theme::SPACE_2)
                    .into();
            }
            rows.push(endpoint_row);

            rows.push(self.config_password_field(
                "Endpoint key (optional)",
                PasswordTarget::EndpointKey,
                "Leave empty for keyless servers",
                CONFIG_KEY_PROVIDER_ENDPOINT_KEY,
                false,
            ));
        }

        section(
            "Provider",
            Column::with_children(rows)
                .spacing(theme::SPACE_4)
                .push(Space::new().height(theme::SPACE_4))
                .push(
                    button(text("Models settings").size(theme::TEXT_12))
                        .style(theme::button_secondary)
                        .on_press(SettingsMessage::OpenModelsPopup),
                ),
        )
        .into()
    }

    fn models_body(&self) -> Column<'_, SettingsMessage> {
        let mut body = column![
            self.config_model_slot_field(
                crate::config::DEFAULT_MANAGER_MODEL,
                CONFIG_KEY_MANAGER_MODEL,
                "Manager, Assistant, Discovery, Engineer, Maintainer",
            ),
            self.config_model_slot_field(
                crate::config::DEFAULT_WORKER_MODEL,
                CONFIG_KEY_WORKER_MODEL,
                "Analyst, Worker, QA, Reviewer, Sanitation",
            ),
        ]
        .spacing(theme::SPACE_4);
        if let Some(routing) = self.routing_group() {
            body = body
                .push(Space::new().height(12))
                .push(widgets::section_subheading("Provider Priority"))
                .push(Space::new().height(theme::SPACE_4))
                .push(routing);
        }
        body.push(Space::new().height(12))
            .push(widgets::section_subheading("Image Generation"))
            .push(Space::new().height(2))
            .push(self.config_model_slot_field(
                crate::config::DEFAULT_IMAGE_GEN_MODEL,
                CONFIG_KEY_IMAGE_GEN_MODEL,
                "Image generation model",
            ))
            .push(Space::new().height(12))
            .push(widgets::section_subheading("Video Generation"))
            .push(Space::new().height(2))
            .push(self.config_model_slot_field(
                crate::config::DEFAULT_VIDEO_MODEL,
                CONFIG_KEY_VIDEO_MODEL,
                "Video generation model",
            ))
    }

    fn models_dialog(&self) -> Element<'_, SettingsMessage> {
        let body = responsive(|size| {
            container(widgets::vscroll_sized(
                self.models_body(),
                Length::Fill,
                Length::Shrink,
            ))
            .max_height((size.height - 2.0 * theme::PAD_16).max(0.0))
            .into()
        })
        .height(Length::Shrink);
        dialog::dialog_shell(
            column![
                dialog::dialog_title_row(
                    dialog::dialog_title("Models settings"),
                    SettingsMessage::CloseModelsPopup,
                ),
                Space::new().height(16),
                body,
            ]
            .width(Length::Fill),
            620.0,
            24.0,
        )
        .into()
    }

    fn audio_section(&self) -> Element<'_, SettingsMessage> {
        let column = Self::wake_word_rows(Column::new());
        let column = column.push(self.tts_row());
        section("Audio", column).into()
    }

    /// The speech-output row: the toggle and the engine's state. What the machine can play outranks
    /// the engine.
    fn tts_row(&self) -> Element<'_, SettingsMessage> {
        let enabled = crate::config::flag_opt_in(self.config.tts_enabled.as_deref());
        // Read only when the switch is on: the answer costs a library probe and the device lock.
        let unplayable = enabled.then(unplayable_reason).flatten();
        let status: Element<'_, SettingsMessage> =
            match tts_status(enabled, crate::speech::synth::state(), unplayable) {
                TtsStatus::Disabled => disabled_status(),
                TtsStatus::Failed(Some(reason)) => retry_status_row(
                    format!("{reason} — the speech model also failed to load"),
                    SettingsMessage::TtsRetryModels,
                ),
                TtsStatus::Failed(None) => {
                    retry_status_row("Model unavailable", SettingsMessage::TtsRetryModels)
                }
                TtsStatus::Unplayable(reason) => Text::new(reason)
                    .size(theme::TEXT_13)
                    .color(theme::STATUS_ERROR)
                    .into(),
                TtsStatus::Engine(label) => status_label(label),
            };
        row_hint(
            field_row(
                "Text to Speech",
                toggle_status_row(
                    toggler(enabled)
                        .on_toggle(SettingsMessage::TtsToggle)
                        .style(theme::toggler_style),
                    status,
                ),
                None,
            ),
            "Let assistant talk",
        )
    }

    #[expect(clippy::too_many_lines)]
    fn wake_word_rows(mut column: Column<'_, SettingsMessage>) -> Column<'_, SettingsMessage> {
        let status = crate::audio::voice::get_status();
        // A stored enrolment the engine cannot score forces the toggle off, whatever the config
        // says, and keeps re-enrol offered.
        let needs_reenroll = crate::audio::voice::enrollment_unusable();
        let voice_enabled = crate::audio::voice::is_enabled() && !needs_reenroll;

        let wake_status: Element<'_, SettingsMessage> = match status.clone() {
            crate::audio::voice::VoiceStatus::Disabled => disabled_status(),
            crate::audio::voice::VoiceStatus::LoadingModels => status_label("Loading models…"),
            crate::audio::voice::VoiceStatus::ModelError => {
                retry_status_row("Model error", SettingsMessage::RetryVoiceModels)
            }
            crate::audio::voice::VoiceStatus::Listening => status_label("Listening for wake word"),
            crate::audio::voice::VoiceStatus::RecordingWakeWord => {
                status_label("Recording command")
            }
            crate::audio::voice::VoiceStatus::Transcribing => status_label("Transcribing…"),
            crate::audio::voice::VoiceStatus::MicPermissionDenied => {
                status_label("Microphone permission denied")
            }
            crate::audio::voice::VoiceStatus::MicDisconnected => {
                status_label("Microphone disconnected")
            }
            crate::audio::voice::VoiceStatus::Enrolling { .. }
            | crate::audio::voice::VoiceStatus::ListeningDuringEnrollment { .. }
            | crate::audio::voice::VoiceStatus::WaitingForSilenceDuringEnrollment { .. }
            | crate::audio::voice::VoiceStatus::EnrollingNegatives { .. } => {
                status_label("Enrolling…")
            }
            crate::audio::voice::VoiceStatus::Enrolled => status_label("Enrolled"),
            crate::audio::voice::VoiceStatus::ReenrollRequired => {
                status_label("Enrol again to use the wake word")
            }
            crate::audio::voice::VoiceStatus::Error(msg) => status_label(msg),
        };
        let wake_row = row_hint(
            field_row(
                "Wake Word Detection",
                toggle_status_row(
                    toggler(voice_enabled)
                        .on_toggle(SettingsMessage::VoiceToggle)
                        .style(theme::toggler_style),
                    wake_status,
                ),
                None,
            ),
            "Listen for the command",
        );

        // Re-enrolment is the only path when the stored record cannot be used.
        let enroll_btn: Option<Element<'_, SettingsMessage>> = (voice_enabled || needs_reenroll)
            .then(|| {
                container(
                    button(Text::new("Enroll Wake Word").size(theme::TEXT_13))
                        .on_press(SettingsMessage::StartVoiceEnrollment)
                        .style(theme::button_secondary)
                        .padding(theme::PAD_6),
                )
                .into()
            });

        let enrollment_ui: Option<Element<'_, SettingsMessage>> = match status {
            crate::audio::voice::VoiceStatus::Enrolling {
                sample,
                total,
                duration_ms,
                quality,
            } => {
                let remaining = total.saturating_sub(sample);
                let mut lines: Vec<String> = Vec::new();

                let duration_hint = if duration_ms > 0 {
                    let mark = if duration_ms
                        >= crate::audio::voice::ENROLLMENT_QUALITY_DURATION_MAX_MS
                    {
                        "✅"
                    } else if duration_ms >= crate::audio::voice::ENROLLMENT_QUALITY_DURATION_MIN_MS
                    {
                        "📝"
                    } else {
                        "⚠ too short"
                    };
                    format!(
                        " — captured {}.{}s {mark}",
                        duration_ms / 1000,
                        (duration_ms % 1000) / 100
                    )
                } else {
                    String::new()
                };

                if remaining > 0 {
                    let times = if remaining == 1 { "time" } else { "times" };
                    lines.push(format!(
                        "Sample {sample}/{total}{duration_hint} — {remaining} more {times}."
                    ));

                    if sample < total {
                        let prompt = crate::audio::voice::enrollment_prompt_for_sample(sample);
                        lines.push(format!("📢 {prompt}"));
                    }

                    if let Some(ref q) = quality {
                        let quality_line = format!("{} (score: {:.2})", q.level.label(), q.score);
                        lines.push(quality_line);

                        if q.clipping_detected {
                            lines.push(
                                "⚠️ Clipping detected — your microphone gain may be too high"
                                    .to_string(),
                            );
                        }
                        if q.snr_db.is_finite() && q.snr_db < 10.0 {
                            lines.push(
                                "⚠️ Low signal-to-noise ratio — try speaking closer to the mic"
                                    .to_string(),
                            );
                        }
                    }
                } else {
                    lines.push("Processing…".to_string());
                }

                Some(enrollment_status_column(lines.join("\n")))
            }
            crate::audio::voice::VoiceStatus::ListeningDuringEnrollment { .. } => {
                Some(enrollment_status_column("Listening…".to_string()))
            }
            crate::audio::voice::VoiceStatus::WaitingForSilenceDuringEnrollment { .. } => Some(
                enrollment_status_column("Keep silent to confirm…".to_string()),
            ),
            crate::audio::voice::VoiceStatus::EnrollingNegatives {
                accumulated_secs,
                target_secs,
                wall_clock_elapsed,
            } => {
                let pct = (accumulated_secs * 100)
                    .checked_div(target_secs)
                    .unwrap_or(0);
                Some(enrollment_status_column(format!(
                    "Collecting negative samples… {accumulated_secs}s/{target_secs}s \
                     ({pct}%) elapsed {wall_clock_elapsed}s"
                )))
            }
            _ => None,
        };

        column = column.push(wake_row);
        if let Some(btn) = enroll_btn {
            column = column.push(Space::new().height(8));
            column = column.push(btn);
        }
        if let Some(ui) = enrollment_ui {
            column = column.push(ui);
        }

        column
    }

    fn integrations_section(&self) -> Element<'_, SettingsMessage> {
        let current_display = match self.config.web_search_provider.as_deref() {
            Some("deepseek") => "DeepSeek",
            Some("exa") => "Exa",
            _ => "Auto",
        };
        let pick_options: &[&str] = &["Auto", "DeepSeek", "Exa"];
        let pick_list = pick_list(pick_options, Some(current_display), |v| {
            let value = match v {
                "DeepSeek" => "deepseek".to_string(),
                "Exa" => "exa".to_string(),
                _ => String::new(), // "Auto" → empty → None
            };
            SettingsMessage::ConfigField {
                key: CONFIG_KEY_WEB_SEARCH_PROVIDER,
                value,
            }
        })
        .text_size(theme::TEXT_13)
        .style(theme::pick_list_style)
        .menu_style(theme::pick_list_menu_style)
        .width(Length::Fill);

        let provider_row = field_row_with_error(
            "Web Search Provider",
            pick_list.into(),
            None,
            self.field_errors
                .get(CONFIG_FIELD_WEB_SEARCH_PROVIDER)
                .map(String::as_str),
        );

        let mut integrations = column![
            provider_row,
            self.config_password_field(
                "DeepSeek Search API Key",
                PasswordTarget::DeepSeekKey,
                "sk-...",
                CONFIG_KEY_DEEPSEEK_KEY,
                false,
            ),
            self.config_password_field(
                "Exa API Key",
                PasswordTarget::ExaKey,
                "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
                CONFIG_KEY_EXA_KEY,
                false,
            ),
            self.config_password_field(
                "Telegram Bot Token",
                PasswordTarget::TelegramToken,
                "123:abc",
                CONFIG_KEY_TELEGRAM_BOT_TOKEN,
                false,
            ),
        ];
        if let Some(area) = self.telegram_bot_api_area() {
            integrations = integrations.push(area);
        }
        integrations = integrations.push(self.mcp_servers_section());
        section("Integrations", integrations).into()
    }

    fn mcp_servers_section(&self) -> Element<'_, SettingsMessage> {
        let servers = crate::mcp::status_snapshot();
        let mut column = Column::new().spacing(theme::SPACE_8).width(Length::Fill);
        if servers.is_empty() {
            column = column.push(
                text("No MCP servers are configured — ask the assistant to add one.")
                    .size(theme::TEXT_13),
            );
        }
        for server in servers.iter() {
            let disabled = server.state == crate::mcp::ServerState::Disabled;
            let mut line = Row::new()
                .spacing(theme::SPACE_8)
                .align_y(Alignment::Center)
                .width(Length::Fill)
                .push(
                    text(server.name.clone())
                        .size(theme::TEXT_13)
                        .width(Length::Fill),
                )
                .push(
                    text(format!(
                        "{} · {} tools",
                        server.state.label(),
                        server.tool_count
                    ))
                    .size(theme::TEXT_12),
                );
            if let Some(error) = &server.last_error {
                // A connection awaiting a sign-in carries an instruction, not a failure: the login
                // command must not be painted as an error.
                let awaiting = server.state == crate::mcp::ServerState::AwaitingSignIn;
                line = line.push(text(error.clone()).size(theme::TEXT_12).color(if awaiting {
                    theme::TEXT_MUTED
                } else {
                    theme::STATUS_ERROR
                }));
            }
            line = line.push(
                button(text(if disabled { "Enable" } else { "Disable" }).size(theme::TEXT_12))
                    .style(theme::button_secondary)
                    .on_press(SettingsMessage::McpToggle {
                        server: server.name.clone(),
                        enabled: disabled,
                    }),
            );
            if self.mcp_remove_target.as_ref() == Some(&server.name) {
                line = line.push(delete_confirm_button(
                    SettingsMessage::McpRemoveConfirm {
                        server: server.name.clone(),
                    },
                    SettingsMessage::McpRemoveCancel,
                ));
            } else {
                line = line.push(
                    button(text("Remove").size(theme::TEXT_12))
                        .style(theme::button_danger)
                        .on_press(SettingsMessage::McpRemove {
                            server: server.name.clone(),
                        }),
                );
            }
            column = column.push(line);
        }
        section("MCP servers", column).into()
    }

    /// Whether a Telegram switch is in flight or retrying; a blocked switch is not busy.
    fn telegram_switch_active(&self, status: &telegram_bot_api::Status) -> bool {
        self.telegram_switch_busy || (status.migrating && status.blocked.is_none())
    }

    fn telegram_bot_api_area(&self) -> Option<Element<'_, SettingsMessage>> {
        CONFIG.telegram_bot_token()?;
        let status = telegram_bot_api::status();
        let busy = self.telegram_switch_active(&status);

        let state = telegram_line(&status)?;

        let mut summary = text(state).size(theme::TEXT_13).width(Length::Fill);
        if status.last_error.is_some() {
            summary = summary.color(theme::STATUS_ERROR);
        }

        let mut line = Row::new()
            .spacing(theme::SPACE_8)
            .align_y(Alignment::Center)
            .width(Length::Fill)
            .push(summary);
        if busy {
            line = line.push(super::activity_dot());
        }
        Some(
            line.push(Self::telegram_line_controls(&status, busy))
                .into(),
        )
    }

    fn telegram_line_controls(
        status: &telegram_bot_api::Status,
        busy: bool,
    ) -> Element<'static, SettingsMessage> {
        // Telegram refused the pasted pair — the switch blocks on the same test, and only that is
        // fixed by re-entering it.
        let rejected = status.target == Mode::Local
            && status
                .last_error
                .as_deref()
                .is_some_and(telegram_bot_api::credentials_rejected);
        let control = |label: &'static str, on_press| {
            button(text(label).size(theme::TEXT_12))
                .style(theme::button_secondary)
                .on_press_maybe(on_press)
        };
        let credentials_again = || {
            control(
                "Enter api_id/api_hash again",
                Some(SettingsMessage::OpenTelegramCredentials),
            )
        };

        let mut controls = Row::new()
            .spacing(theme::SPACE_8)
            .align_y(Alignment::Center);

        if status.serving == Mode::Cloud && !status.migrating {
            controls = controls.push(control(
                "Use a local Bot API server",
                (!busy).then_some(SettingsMessage::OpenTelegramCredentials),
            ));
        }
        if !busy && status.migrating {
            controls = controls.push(if rejected {
                credentials_again()
            } else {
                control(
                    match status.target {
                        Mode::Local => "Try switching again",
                        Mode::Cloud => "Try switching back again",
                    },
                    Some(SettingsMessage::RetrySwitch),
                )
            });
        } else if !busy && status.serving == Mode::Local && (rejected || !status.credentials_set) {
            // Settled on the local server with a pair that cannot work: the dialog is the way on.
            controls = controls.push(credentials_again());
        }
        if telegram_escape(status) {
            controls = controls.push(control(
                "Return to the cloud",
                (!busy).then_some(SettingsMessage::RequestSwitchToCloud),
            ));
        }
        controls.into()
    }

    /// The api_id/api_hash dialog. Its body is [`modal_dialog`]'s `middle`, because each field
    /// carries a hint and its validator's message that [`credentials_dialog_field`] builds.
    fn telegram_credentials_dialog(&self) -> Element<'_, SettingsMessage> {
        let api_id = self.telegram_api_id_input.text();
        let api_hash = self.telegram_api_hash_input.text();
        let (id_error, hash_error) = telegram_bot_api::credential_problems(&api_id, &api_hash);
        let busy = self.telegram_switch_active(&telegram_bot_api::status());
        // The shape check only gates the button: nothing starts until the owner submits.
        let ready = !busy && id_error.is_none() && hash_error.is_none();

        // Both halves of the pair are secrets, rendered masked: never unmasked without the eye
        // toggle.
        let id_input = widgets::password_field_editor(
            &self.telegram_api_id_input.buffer,
            "1234567",
            self.password_visible
                .contains(&PasswordTarget::TelegramApiId),
            Length::Fixed(375.0),
            false,
            Id::new("telegram_api_id"),
            SettingsMessage::TelegramApiIdInput,
            SettingsMessage::TogglePasswordVisibility(PasswordTarget::TelegramApiId),
        );
        let hash_input = widgets::password_field_editor(
            &self.telegram_api_hash_input.buffer,
            "0123456789abcdef0123456789abcdef",
            self.password_visible
                .contains(&PasswordTarget::TelegramApiHash),
            Length::Fixed(375.0),
            false,
            Id::new("telegram_api_hash"),
            SettingsMessage::TelegramApiHashInput,
            SettingsMessage::TogglePasswordVisibility(PasswordTarget::TelegramApiHash),
        );

        let mut body = Column::new()
            .push(dialog::dialog_body([
                "MahBot can serve the bot from its own Bot API server instead of Telegram's \
                 cloud API: up to 2000 MB can be sent, and incoming files are no longer \
                 refused at 20 MB.",
                "Paste the api_id and api_hash of a Telegram application from \
                 my.telegram.org. They are stored with the product's settings and are only \
                 ever shown masked.",
            ]))
            .push(Space::new().height(16))
            .push(credentials_dialog_field(
                "api_id",
                id_input,
                "the number shown on my.telegram.org",
                id_error,
            ))
            .push(Space::new().height(theme::SPACE_8))
            .push(credentials_dialog_field(
                "api_hash",
                hash_input,
                "the 32-character value next to it",
                hash_error,
            ));

        if let Some(error) = self.telegram_credentials_error.as_deref() {
            body = body
                .push(Space::new().height(theme::SPACE_8))
                .push(inline_error(error, 0.0));
        }

        modal_dialog(
            "Local Telegram Bot API server".to_string(),
            &[],
            Some(body.into()),
            "Switch to the local server",
            busy.then_some(BUSY_SWITCHING),
            ready,
            SettingsMessage::CloseTelegramCredentials,
            SettingsMessage::SubmitTelegramCredentials,
        )
    }

    fn switch_to_cloud_dialog() -> Element<'static, SettingsMessage> {
        confirm_dialog(
            "Switch back to the cloud Bot API?",
            "The bot returns to Telegram's cloud API, and the local Bot API server is \
             removed together with everything it holds: the installed server, its state \
             directory and the bot's login there. Files are limited by the cloud again — \
             20 MB to the bot, 50 MB from it.",
            dialog::DialogAction::secondary(
                "Keep the local server",
                SettingsMessage::DismissSwitchToCloud,
            ),
            dialog::DialogAction::danger("Switch back", SettingsMessage::ConfirmSwitchToCloud),
        )
    }

    fn about_section() -> Element<'static, SettingsMessage> {
        let mode = crate::self_update::update_mode();
        let origin = match mode {
            crate::self_update::UpdateMode::Downloaded => "Downloaded copy",
            crate::self_update::UpdateMode::SourceTree => "Copy built from sources",
        };
        row![
            image(crate::app_icon::widget_image()).width(20).height(20),
            text(format!("MahBot v{}", crate::self_update::VERSION))
                .size(theme::TEXT_13)
                .color(theme::TEXT_FAINT),
            text(origin).size(theme::TEXT_11).color(theme::TEXT_FAINT)
        ]
        .spacing(theme::SPACE_8)
        .align_y(Alignment::Center)
        .into()
    }

    /// The provider priority rows: one per model slot (manager-side, worker-side), even when both
    /// slots run the same model. None while a custom chat endpoint is in use.
    fn routing_group(&self) -> Option<Element<'_, SettingsMessage>> {
        if self.custom_endpoint_active_ui() {
            return None;
        }

        let rows: Vec<Element<'_, SettingsMessage>> = ModelSlot::ALL
            .into_iter()
            .map(|slot| {
                let model = self.config.slot_model(slot);
                let field = routing_field(slot, &model);
                let order_model = model.clone();
                let order_submit = SettingsMessage::ConfigFieldSettleNow {
                    field: field.clone(),
                };
                let order_error = self.field_errors.get(&field).map(String::as_str);
                let order_warning = self.field_warnings.get(&field).map(String::as_str);
                let effective = slot_effective_order(&self.config, slot, &model);
                let border_color = if order_error.is_some() {
                    theme::STATUS_ERROR
                } else {
                    theme::BORDER_STRONG
                };
                let order_input: Element<'_, SettingsMessage> =
                    widgets::single_line_editor_bordered(
                        &self.field_editor(&field).buffer,
                        effective.clone(),
                        true,
                        Length::Fill,
                        Id::from(field.clone()),
                        border_color,
                        move |action| {
                            if matches!(action, EditorAction::Submit) {
                                order_submit.clone()
                            } else {
                                SettingsMessage::ModelRoutingOrder {
                                    slot,
                                    model: order_model.clone(),
                                    action,
                                }
                            }
                        },
                    );

                let row = column![
                    text(format!("{} · {model}", slot_label(slot)))
                        .size(theme::TEXT_12)
                        .width(Length::Fill)
                        .wrapping(iced::widget::text::Wrapping::WordOrGlyph),
                    order_input,
                ]
                .spacing(theme::SPACE_2);

                if let Some(err) = order_error {
                    column![row, inline_error(err, 0.0)]
                        .spacing(theme::SPACE_2)
                        .into()
                } else if let Some(warning) = order_warning {
                    column![row, inline_warning(warning, 0.0)]
                        .spacing(theme::SPACE_2)
                        .into()
                } else {
                    row.into()
                }
            })
            .collect();

        Some(Column::with_children(rows).spacing(theme::SPACE_4).into())
    }
}

/// One-paragraph confirm dialog with a keep action and a destructive confirm action.
fn confirm_dialog<'a>(
    title: impl Into<String>,
    body: &'a str,
    keep: dialog::DialogAction<'a, SettingsMessage>,
    confirm: dialog::DialogAction<'a, SettingsMessage>,
) -> Element<'a, SettingsMessage> {
    dialog::confirm_dialog(
        dialog::dialog_title(title),
        dialog::dialog_body([body]),
        [keep, confirm],
    )
    .into()
}

fn section<'a>(title: &'static str, content: Column<'a, SettingsMessage>) -> Section<'a> {
    Section { title, content }
}

/// A settings section; the header carries an action only when [`Section::with_action`] adds one.
struct Section<'a> {
    title: &'static str,
    content: Column<'a, SettingsMessage>,
}

impl<'a> Section<'a> {
    fn with_action(self, action: Element<'a, SettingsMessage>) -> Element<'a, SettingsMessage> {
        self.build(Some(action))
    }

    fn build(self, action: Option<Element<'a, SettingsMessage>>) -> Element<'a, SettingsMessage> {
        let styled_title = widgets::section_heading(self.title);

        let header: Element<'a, SettingsMessage> = match action {
            Some(btn) => row![styled_title, Space::new().width(Length::Fill), btn,]
                .align_y(Alignment::Center)
                .into(),
            None => styled_title.into(),
        };

        column![
            header,
            Space::new().height(4),
            self.content.spacing(theme::SPACE_4)
        ]
        .spacing(theme::SPACE_2)
        .into()
    }
}

impl<'a> From<Section<'a>> for Element<'a, SettingsMessage> {
    fn from(section: Section<'a>) -> Self {
        section.build(None)
    }
}

const FIELD_ROW_INLINE_PAD: f32 = 188.0;

fn field_row<'a>(
    label: &'static str,
    input: Element<'a, SettingsMessage>,
    hint: Option<&'a str>,
) -> Element<'a, SettingsMessage> {
    field_row_with_error(label, input, hint, None)
}

fn inline_label<'a>(
    msg: impl IntoFragment<'a>,
    left_pad: f32,
    color: iced::Color,
) -> Element<'a, SettingsMessage> {
    container(text(msg).size(theme::TEXT_10).color(color))
        .padding(iced::Padding::default().left(left_pad))
        .into()
}

fn status_label<'a>(msg: impl IntoFragment<'a>) -> Element<'a, SettingsMessage> {
    Text::new(msg).size(theme::TEXT_13).into()
}

fn empty_note(message: &'static str) -> Element<'static, SettingsMessage> {
    text(message)
        .size(theme::TEXT_12)
        .color(theme::TEXT_MUTED)
        .into()
}

fn settings_subheading(
    icon: iced::widget::Text<'static, iced::Theme, iced::Renderer>,
    label: &'static str,
) -> Element<'static, SettingsMessage> {
    row![
        icon.size(theme::TEXT_14).color(theme::TEXT_SECONDARY),
        text(label)
            .size(theme::TEXT_13)
            .color(theme::TEXT_PRIMARY)
            .font(theme::FONT_BOLD),
    ]
    .spacing(theme::SPACE_6)
    .align_y(Alignment::Center)
    .into()
}

fn modal_overlay(
    dialog: Element<'_, SettingsMessage>,
    on_dismiss: SettingsMessage,
) -> Element<'_, SettingsMessage> {
    widgets::modal_backdrop(dialog, on_dismiss, 0.5)
}

fn inline_error<'a>(err: impl IntoFragment<'a>, left_pad: f32) -> Element<'a, SettingsMessage> {
    inline_label(err, left_pad, theme::STATUS_ERROR)
}

fn inline_warning(msg: &str, left_pad: f32) -> Element<'_, SettingsMessage> {
    inline_label(msg, left_pad, theme::STATUS_WARNING)
}

fn disabled_status() -> Element<'static, SettingsMessage> {
    widgets::secondary_text("Disabled", theme::TEXT_13).into()
}

#[derive(Debug, PartialEq, Eq)]
enum TtsStatus {
    Disabled,
    Unplayable(&'static str),
    Failed(Option<&'static str>),
    Engine(&'static str),
}

/// What the machine can play outranks the engine: the row never claims speech works while nothing
/// can be played.
fn tts_status(enabled: bool, engine: ModelState, unplayable: Option<&'static str>) -> TtsStatus {
    match (enabled, engine, unplayable) {
        (false, ..) => TtsStatus::Disabled,
        (true, ModelState::Failed, reason) => TtsStatus::Failed(reason),
        (true, _, Some(reason)) => TtsStatus::Unplayable(reason),
        (true, ModelState::Ready, None) => TtsStatus::Engine("Ready"),
        (true, ModelState::Loading, None) => TtsStatus::Engine("Loading…"),
        // Released for being idle, not switched off: the next phrase loads it again.
        (true, ModelState::Released, None) => TtsStatus::Engine("Released — loads on first use"),
        (true, ModelState::Uninit, None) => TtsStatus::Engine("Loads on first use"),
    }
}

/// Why nothing can be played, in the speech row's own words. `None` while the device is open, and
/// before the first open.
fn unplayable_reason() -> Option<&'static str> {
    crate::audio::no_audio_on_host()
        .or_else(|| crate::audio::output::audio_output_unplayable().and_then(Unplayable::row_text))
}

/// A hover hint over the whole strip of a settings row, stretched to the column so it answers
/// title, toggle, status and tail alike.
fn row_hint<'a>(
    row: Element<'a, SettingsMessage>,
    hint: &'static str,
) -> Element<'a, SettingsMessage> {
    widgets::tooltip_hint(container(row).width(Length::Fill), hint)
}

fn toggle_status_row<'a>(
    toggler: impl Into<Element<'a, SettingsMessage>>,
    status: impl Into<Element<'a, SettingsMessage>>,
) -> Element<'a, SettingsMessage> {
    row![
        toggler.into(),
        Space::new().width(theme::SPACE_12),
        status.into()
    ]
    .align_y(Alignment::Center)
    .into()
}

fn retry_status_row(
    label: impl IntoFragment<'static>,
    on_retry: SettingsMessage,
) -> Element<'static, SettingsMessage> {
    row![
        text(label).size(theme::TEXT_14),
        Space::new().width(theme::SPACE_8),
        button(text("   Retry   ").size(theme::TEXT_13))
            .on_press(on_retry)
            .style(theme::button_danger)
            .padding(theme::PAD_4),
    ]
    .align_y(Alignment::Center)
    .into()
}

fn section_plus_button(
    tooltip_text: &'static str,
    on_press: SettingsMessage,
) -> Element<'static, SettingsMessage> {
    widgets::icon_tooltip_button(
        lucide::plus::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_16)
            .color(theme::ACCENT),
        tooltip_text,
        Some(on_press),
        button::DEFAULT_PADDING,
        theme::button_text,
        tooltip::Position::Top,
    )
}

fn cancel_enrollment_button() -> Element<'static, SettingsMessage> {
    container(
        button(text("Cancel").size(theme::TEXT_13))
            .on_press(SettingsMessage::CancelVoiceEnrollment)
            .style(theme::button_danger)
            .padding(theme::PAD_6),
    )
    .into()
}

fn enrollment_status_column(status: String) -> Element<'static, SettingsMessage> {
    Column::new()
        .push(Space::new().height(8))
        .push(Text::new(status).size(theme::TEXT_13))
        .push(Space::new().height(8))
        .push(cancel_enrollment_button())
        .into()
}

fn field_row_with_error<'a>(
    label: &'static str,
    input: Element<'a, SettingsMessage>,
    hint: Option<&'a str>,
    error: Option<&'a str>,
) -> Element<'a, SettingsMessage> {
    let mut row_widget = row![
        text(label).size(theme::TEXT_13).width(Length::Fixed(180.0)),
        Space::new().width(theme::SPACE_8),
        input,
    ]
    .align_y(Alignment::Center);

    if let Some(h) = hint {
        row_widget = row_widget.push(Space::new().width(theme::SPACE_8));
        row_widget = row_widget.push(widgets::secondary_text(h, theme::TEXT_10));
    }

    let row_elem: Element<'a, SettingsMessage> = row_widget.into();
    if let Some(err) = error {
        column![row_elem, inline_error(err, FIELD_ROW_INLINE_PAD),]
            .spacing(theme::SPACE_2)
            .into()
    } else {
        row_elem
    }
}

fn credentials_dialog_field<'a>(
    label: &'static str,
    input: Element<'a, SettingsMessage>,
    hint: &'static str,
    error: Option<String>,
) -> Element<'a, SettingsMessage> {
    let mut col = column![
        field_row(label, input, None),
        inline_label(hint, FIELD_ROW_INLINE_PAD, theme::TEXT_SECONDARY),
    ]
    .spacing(theme::SPACE_2);
    if let Some(err) = error {
        let line: Element<'a, SettingsMessage> = inline_error(err, FIELD_ROW_INLINE_PAD);
        col = col.push(line);
    }
    col.into()
}

fn delete_confirm_button<'a>(
    on_confirm: SettingsMessage,
    on_cancel: SettingsMessage,
) -> Element<'a, SettingsMessage> {
    row![
        text("Delete?")
            .size(theme::TEXT_12)
            .color(theme::STATUS_ERROR),
        Space::new().width(theme::SPACE_4),
        button(text("Yes").size(theme::TEXT_11).color(theme::STATUS_ERROR))
            .style(theme::button_danger)
            .on_press(on_confirm),
        Space::new().width(theme::SPACE_4),
        button(text("No").size(theme::TEXT_11))
            .style(theme::button_secondary)
            .on_press(on_cancel),
    ]
    .into()
}

/// Dispatch a settled field to its persistence function, keyed by `config:<key>` or
/// `routing_order:<slot>:<model>`.
async fn persist_settled_field(
    field: &str,
    value: &str,
) -> anyhow::Result<crate::config::PersistOutcome> {
    if let Some(key) = field.strip_prefix("config:") {
        return crate::config::persist_settled_string_field(key, value).await;
    }
    if let Some((slot, model)) = parse_routing_field(field) {
        return crate::config::persist_settled_slot_routing_order(slot, model, value).await;
    }
    anyhow::bail!("unknown settings field: {field}");
}

const BUSY_ADDING: &str = "Adding…";
const BUSY_SAVING: &str = "Saving…";
const BUSY_SWITCHING: &str = "Switching…";

/// Save a pasted api_id/api_hash pair and ask for the switch to the local server. api_id goes
/// first; a failed save stops before the request, naming the field and never a value.
async fn save_telegram_credentials_and_switch_local(
    api_id: &str,
    api_hash: &str,
) -> Result<(), String> {
    let api_id = api_id.trim();
    let api_hash = api_hash.trim();
    let previous_id = CONFIG.telegram_api_id();
    crate::config::persist_settled_string_field(crate::config::CONFIG_KEY_TELEGRAM_API_ID, api_id)
        .await
        .map_err(|e| format!("api_id could not be saved: {e}"))?;
    if let Err(e) = crate::config::persist_settled_string_field(
        crate::config::CONFIG_KEY_TELEGRAM_API_HASH,
        api_hash,
    )
    .await
    {
        let restore = previous_id.unwrap_or_default();
        let _ = crate::config::persist_settled_string_field(
            crate::config::CONFIG_KEY_TELEGRAM_API_ID,
            &restore,
        )
        .await;
        return Err(format!("api_hash could not be saved: {e}"));
    }
    telegram_bot_api::request_switch(Mode::Local)
        .await
        .map(|_| ())
        .map_err(|e| format!("the switch to the local server could not start: {e:#}"))
}

struct DialogField<'a> {
    label: &'static str,
    placeholder: &'static str,
    value: &'a super::editor_widget::EditorBuffer,
    id: &'static str,
    /// The shared-editor `on_action` handler as a `fn` pointer, so one `&[DialogField]` can hold
    /// fields with different handlers.
    on_input: fn(EditorAction) -> SettingsMessage,
}

/// A reusable modal dialog: heading with the close cross, optional field rows, optional `middle`,
/// then a submit footer. `busy` is the label the submit button shows while the action is in flight;
/// the button is disabled while it is set or while `submit_enabled` is false.
#[expect(clippy::too_many_arguments)]
fn modal_dialog<'a>(
    title: String,
    fields: &[DialogField<'a>],
    middle: Option<Element<'a, SettingsMessage>>,
    submit_label: &'static str,
    busy: Option<&'static str>,
    submit_enabled: bool,
    on_dismiss: SettingsMessage,
    on_submit: SettingsMessage,
) -> Element<'a, SettingsMessage> {
    let mut col = Column::new();

    col = col.push(dialog::dialog_title_row(
        dialog::dialog_title(title),
        on_dismiss,
    ));

    if !fields.is_empty() || middle.is_some() {
        col = col.push(Space::new().height(16));
    }

    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            col = col.push(Space::new().height(8));
        }
        col = col.push(field_row(
            field.label,
            widgets::single_line_editor(
                field.value,
                field.placeholder,
                true,
                Length::Fixed(375.0),
                Id::new(field.id),
                field.on_input,
            ),
            None,
        ));
    }

    if !fields.is_empty() {
        col = col.push(Space::new().height(16));
    }

    if let Some(m) = middle {
        col = col.push(m);
        col = col.push(Space::new().height(16));
    }

    let submit_btn = button(text(busy.unwrap_or(submit_label)).size(theme::TEXT_13))
        .style(theme::button_secondary)
        .on_press_maybe((busy.is_none() && submit_enabled).then_some(on_submit));
    col = col.push(dialog::dialog_footer_row([submit_btn.into()]));

    dialog::dialog_shell(col, 620.0, 24.0).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The voice toggle's generation-counter and rollback scenario.
    fn assert_toggle_gen_counter_and_rollback(
        toggle_on: impl Fn(bool) -> SettingsMessage,
        toggle_result: impl Fn(u64, Result<(), String>) -> SettingsMessage,
        get_enabled: impl Fn(&ConfigData) -> &Option<String>,
        get_gen: impl Fn(&SettingsState) -> u64,
        setup: impl Fn(&mut SettingsState),
    ) {
        let mut state = SettingsState::new();
        setup(&mut state);

        assert_eq!(get_gen(&state), 0, "initial gen is 0");
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            None,
            "starts disabled"
        );
        assert!(state.error.is_none(), "no error initially");

        let _task = state.update(toggle_on(true));
        assert_eq!(get_gen(&state), 1, "gen incremented after toggle ON");
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            Some("true"),
            "enabled set to Some(\"true\") after toggle ON"
        );

        let _task = state.update(toggle_result(0, Err("stale result".into())));
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            Some("true"),
            "stale ToggleResult with Err must NOT revert the state"
        );
        assert_eq!(get_gen(&state), 1, "gen unchanged by stale result");

        let _task = state.update(toggle_result(1, Err("db write failed".into())));
        assert!(
            get_enabled(&state.config).as_deref() != Some("true"),
            "errant ToggleResult must revert enabled away from Some(\"true\")"
        );
        assert_eq!(
            state.error.as_deref(),
            Some("db write failed"),
            "error message set after failed toggle"
        );
        assert_eq!(get_gen(&state), 1, "gen unchanged after rollback");

        state.error = None; // clear previous error
        let _task = state.update(toggle_on(true));
        assert_eq!(get_gen(&state), 2, "gen incremented on second toggle");
        let _task = state.update(toggle_result(2, Ok(())));
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            Some("true"),
            "successful ToggleResult must keep enabled state"
        );
        assert!(state.error.is_none(), "no error after successful toggle");

        let _task = state.update(toggle_result(1, Err("stale from old gen".into())));
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            Some("true"),
            "stale ToggleResult from gen=1 must NOT revert state when current gen=2"
        );
        assert!(state.error.is_none(), "stale result must NOT set error");

        let _task = state.update(toggle_on(false));
        assert_eq!(get_gen(&state), 3, "gen incremented on toggle OFF");
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            Some(""),
            "enabled set to Some(\"\") after toggle OFF"
        );
        let _task = state.update(toggle_result(3, Err("db delete failed".into())));
        assert_eq!(
            get_enabled(&state.config).as_deref(),
            Some("true"),
            "errant ToggleResult(false) must revert back to enabled"
        );
        assert_eq!(
            state.error.as_deref(),
            Some("db delete failed"),
            "error set after failed disable toggle"
        );
    }

    #[test]
    #[serial_test::serial(voice)] // touches the process-global audio::voice pipeline via init_global()
    fn voice_toggle_generation_counter_and_rollback() {
        // The revert arm calls `sync_voice_state`, which touches the voice pipeline globals:
        // initialise them (a no-op if another test did).
        assert_toggle_gen_counter_and_rollback(
            SettingsMessage::VoiceToggle,
            SettingsMessage::VoiceToggleResult,
            |c| &c.voice_enabled,
            |s| s.voice_toggle_gen,
            |s| {
                let _ = s.config.set_string_field(CONFIG_KEY_VOICE_ENABLED, "");
                s.config.normalize();
                let _ = crate::audio::voice::init_global();
            },
        );
    }

    /// The media models are single editable fields in the Models popup, never lists.
    #[test]
    fn media_models_are_single_model_settings() {
        for (key, field) in [
            (CONFIG_KEY_IMAGE_GEN_MODEL, CONFIG_FIELD_IMAGE_GEN_MODEL),
            (CONFIG_KEY_VIDEO_MODEL, CONFIG_FIELD_VIDEO_MODEL),
        ] {
            assert!(TEXT_INPUT_KEYS.contains(&key));
            assert!(is_model_setting_field(field));
        }
        for retired in ["image_gen_models", "video_models"] {
            assert!(!TEXT_INPUT_KEYS.contains(&retired));
        }
    }

    /// Every config key rendered here must be a real config field (`TEXT_INPUT_KEYS ∪
    /// IMMEDIATE_KEYS ⊆ ConfigData::string_fields()`), or it stages forever.
    #[test]
    fn settings_config_keys_are_real_config_fields() {
        let known: Vec<&'static str> = ConfigData::STRUCT_FIELDS_DEFAULT
            .string_fields()
            .iter()
            .map(|(k, _)| *k)
            .collect();
        for key in TEXT_INPUT_KEYS.iter().chain(IMMEDIATE_KEYS.iter()) {
            assert!(
                known.contains(key),
                "settings key '{key}' is not a config field — TEXT_INPUT_KEYS / IMMEDIATE_KEYS drifted"
            );
        }
    }

    /// Closing the Models popup is not a cancel, but a model save that fails afterwards reopens it.
    #[test]
    fn a_failed_model_save_reopens_the_closed_models_popup() {
        let mut state = SettingsState::new();
        let close = |state: &mut SettingsState| {
            let _ = state.update(SettingsMessage::CloseModelsPopup);
            assert!(!state.models_popup_open, "the popup is closed");
        };

        let _ = state.update(SettingsMessage::OpenModelsPopup);
        assert!(
            state.models_popup_open,
            "the Provider section's button opens the popup"
        );

        close(&mut state);
        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: format!("config:{CONFIG_KEY_DEEPSEEK_KEY}"),
            generation: 0,
            result: Err("refused".into()),
        });
        assert!(
            !state.models_popup_open,
            "a failure outside the model settings leaves the popup closed"
        );

        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: format!("config:{CONFIG_KEY_WORKER_MODEL}"),
            generation: 0,
            result: Err("refused".into()),
        });
        assert!(
            state.models_popup_open,
            "a failed model-slot save reopens the popup"
        );
        assert_eq!(
            state
                .field_errors
                .get(&format!("config:{CONFIG_KEY_WORKER_MODEL}"))
                .map(String::as_str),
            Some("refused"),
            "the reopened popup carries the inline error"
        );
        let _ = state.models_dialog(); // must not panic

        close(&mut state);
        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: "routing_order:manager:vendor/model".into(),
            generation: 0,
            result: Err("refused".into()),
        });
        assert!(
            state.models_popup_open,
            "a failed provider-priority save reopens the popup"
        );

        close(&mut state);
        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: format!("config:{CONFIG_KEY_IMAGE_GEN_MODEL}"),
            generation: 0,
            result: Err("refused".into()),
        });
        assert!(
            state.models_popup_open,
            "a failed image-model save reopens the popup"
        );
        assert_eq!(
            state
                .field_errors
                .get(&format!("config:{CONFIG_KEY_IMAGE_GEN_MODEL}"))
                .map(String::as_str),
            Some("refused"),
            "the reopened popup carries the inline error"
        );
        let _ = state.models_dialog(); // must not panic
    }

    /// Toggling the custom endpoint off clears both editor buffers, so re-revealing the section
    /// cannot resurrect the cleared endpoint or its key.
    #[test]
    fn toggling_custom_endpoint_off_clears_both_field_editors() {
        let mut state = SettingsState::new();
        state.config.provider_endpoint = Some("http://127.0.0.1:8080/v1".into());
        state.config.provider_endpoint_key = Some("secret".into());
        state.custom_revealed = true;
        state.upsert_field_editor(
            CONFIG_FIELD_PROVIDER_ENDPOINT.to_string(),
            "http://127.0.0.1:8080/v1",
        );
        state.upsert_field_editor(CONFIG_FIELD_PROVIDER_ENDPOINT_KEY.to_string(), "secret");

        let _ = state.update(SettingsMessage::CustomEndpointToggle(false));

        assert_eq!(
            state.field_editor(CONFIG_FIELD_PROVIDER_ENDPOINT).text(),
            ""
        );
        assert_eq!(
            state
                .field_editor(CONFIG_FIELD_PROVIDER_ENDPOINT_KEY)
                .text(),
            ""
        );
        assert!(!state.custom_revealed);
    }

    /// Both slots get their own provider-priority row even when they share a model, showing the
    /// stored slot list and ignoring any media override on the row.
    #[test]
    fn same_model_slots_get_separate_provider_priority_editors() {
        let mut state = SettingsState::new();
        state.config.manager_model = Some("vendor/same".into());
        state.config.worker_model = Some("vendor/same".into());
        state.config.model_routings = vec![ModelRouting {
            model: "vendor/same".into(),
            provider_order: Some("media-override".into()),
            manager_provider_order: Some("manager-first".into()),
            worker_provider_order: None,
        }];
        state.resync_routing_editors();

        let manager_field = routing_field(ModelSlot::Manager, "vendor/same");
        let worker_field = routing_field(ModelSlot::Worker, "vendor/same");
        assert_ne!(manager_field, worker_field);
        assert_eq!(state.field_editor(&manager_field).text(), "manager-first");
        assert_eq!(state.field_editor(&worker_field).text(), "");

        assert_eq!(
            slot_effective_order(&state.config, ModelSlot::Manager, "vendor/same"),
            "manager-first"
        );
        assert_eq!(
            slot_effective_order(&state.config, ModelSlot::Worker, "vendor/same"),
            "",
            "a media override is not a chat fallback"
        );
        assert_eq!(
            parse_routing_field("routing_order:worker:vendor/model:x"),
            Some((ModelSlot::Worker, "vendor/model:x"))
        );
    }

    #[test]
    fn a_zero_slug_slot_order_is_no_list() {
        let config = ConfigData {
            model_routings: vec![ModelRouting {
                model: "vendor/same".into(),
                provider_order: Some(" , ".into()),
                manager_provider_order: Some(" , ".into()),
                worker_provider_order: None,
            }],
            ..ConfigData::STRUCT_FIELDS_DEFAULT
        };
        assert_eq!(
            slot_effective_order(&config, ModelSlot::Worker, "vendor/same"),
            ""
        );
        assert_eq!(
            slot_effective_order(&config, ModelSlot::Manager, "vendor/same"),
            ""
        );
        assert_eq!(
            slot_effective_order(
                &config,
                ModelSlot::Worker,
                crate::config::DEFAULT_CHAT_MODEL
            ),
            crate::config::default_slot_routing(
                ModelSlot::Worker,
                crate::config::DEFAULT_CHAT_MODEL,
            )
            .expect("built-in default"),
            "no slot list falls to the built-in default"
        );
    }

    /// A routing save's fail-open warning is stored per field, cleared by a warning-less save,
    /// a new edit and an error.
    #[test]
    fn routing_warning_is_stored_per_field_and_cleared_on_error() {
        let mut state = SettingsState::new();
        let model = "vendor/warning-model";
        state.config.manager_model = Some(model.into());
        state.config.worker_model = Some(model.into());
        let field = routing_field(ModelSlot::Manager, model);
        let other = routing_field(ModelSlot::Worker, model);

        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: field.clone(),
            generation: 0,
            result: Ok(crate::config::PersistOutcome {
                value: "cloudflare".into(),
                warning: Some("endpoint list unavailable".into()),
            }),
        });
        assert_eq!(
            state.field_warnings.get(&field).map(String::as_str),
            Some("endpoint list unavailable")
        );
        assert!(state.field_warnings.get(&other).is_none(), "kept per field");

        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: field.clone(),
            generation: 0,
            result: Ok(crate::config::PersistOutcome {
                value: "cloudflare".into(),
                warning: None,
            }),
        });
        assert!(state.field_warnings.get(&field).is_none());

        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: field.clone(),
            generation: 0,
            result: Ok(crate::config::PersistOutcome {
                value: "cloudflare".into(),
                warning: Some("still unavailable".into()),
            }),
        });
        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: field.clone(),
            generation: 0,
            result: Err("rejected".into()),
        });
        assert!(
            state.field_warnings.get(&field).is_none(),
            "an error clears the warning"
        );
        assert_eq!(
            state.field_errors.get(&field).map(String::as_str),
            Some("rejected")
        );

        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: field.clone(),
            generation: 0,
            result: Ok(crate::config::PersistOutcome {
                value: "cloudflare".into(),
                warning: Some("still unavailable".into()),
            }),
        });
        let _ = state.update(SettingsMessage::ModelRoutingOrder {
            slot: ModelSlot::Manager,
            model: model.into(),
            action: EditorAction::Paste("x".into()),
        });
        assert!(
            state.field_warnings.get(&field).is_none(),
            "a new edit of the field clears its warning"
        );
    }

    /// A rejected routing save keeps the typed text in the editor for correction and restores the
    /// local snapshot to the stored CONFIG.
    #[test]
    fn routing_error_keeps_typed_text_and_restores_the_snapshot() {
        let mut state = SettingsState::new();
        let model = "vendor/gui-routing-error";
        state.config.manager_model = Some(model.into());
        let field = routing_field(ModelSlot::Manager, model);
        state.upsert_field_editor(field.clone(), "cloudflar");
        ModelRouting::upsert(&mut state.config.model_routings, model, |mr| {
            *mr.slot_order_mut(ModelSlot::Manager) = Some("cloudflar".into());
        });

        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: field.clone(),
            generation: 0,
            result: Err("provider `cloudflar` is unknown".into()),
        });

        assert_eq!(
            state.field_editor(&field).text(),
            "cloudflar",
            "typed text stays in the editor for correction"
        );
        assert_eq!(
            state.field_errors.get(&field).map(String::as_str),
            Some("provider `cloudflar` is unknown")
        );
        assert_eq!(
            state.staged_value(&field),
            None,
            "the local snapshot is restored to the stored CONFIG"
        );
        assert_eq!(
            state.submit_value(&field),
            "cloudflar",
            "Enter re-validates the text in the editor, not the restored snapshot"
        );
        let _ = state.update(SettingsMessage::ConfigFieldSettleNow {
            field: field.clone(),
        });
        assert_eq!(
            state.field_errors.get(&field).map(String::as_str),
            Some("provider `cloudflar` is unknown"),
            "a re-submit keeps the error until the new validation result"
        );
    }

    /// Non-edit routing actions keep the validation error/warning; an actual edit clears them.
    #[test]
    fn routing_non_edit_actions_keep_validation_state_and_edits_clear_it() {
        let mut state = SettingsState::new();
        let model = "vendor/routing-actions";
        let field = routing_field(ModelSlot::Manager, model);
        state.upsert_field_editor(field.clone(), "cloudflar");
        state
            .field_errors
            .insert(field.clone(), "invalid provider".into());
        state
            .field_warnings
            .insert(field.clone(), "catalogue unavailable".into());

        for action in [
            EditorAction::FocusNext,
            EditorAction::MoveTo { line: 0, col: 0 },
        ] {
            let _ = state.update(SettingsMessage::ModelRoutingOrder {
                slot: ModelSlot::Manager,
                model: model.into(),
                action,
            });
            assert_eq!(
                state.field_errors.get(&field).map(String::as_str),
                Some("invalid provider"),
                "a non-edit action must not clear the error while the invalid text stays"
            );
            assert_eq!(
                state.field_warnings.get(&field).map(String::as_str),
                Some("catalogue unavailable")
            );
        }

        let _ = state.update(SettingsMessage::ModelRoutingOrder {
            slot: ModelSlot::Manager,
            model: model.into(),
            action: EditorAction::Insert('x'),
        });
        assert!(
            state.field_errors.get(&field).is_none(),
            "an edit clears the old error for revalidation"
        );
        assert!(
            state.field_warnings.get(&field).is_none(),
            "an edit clears the old warning for revalidation"
        );
    }

    /// Switching the slot model prunes validation state, reverts a staged snapshot to the stored
    /// CONFIG and invalidates the old field's pending settle and late results, even after switching
    /// back to the model.
    #[test]
    fn resync_routing_editors_prunes_old_model_validation_state() {
        let old_model = "vendor/routing-old";
        let new_model = "vendor/routing-new";
        let _stored =
            crate::config::test_slot_routing_order(ModelSlot::Manager, old_model, "cloudflare");
        let mut state = SettingsState::new();
        state.config.manager_model = Some(old_model.into());
        state.resync_routing_editors();
        let old_field = routing_field(ModelSlot::Manager, old_model);
        state.upsert_field_editor(old_field.clone(), "cloudflar");
        ModelRouting::upsert(&mut state.config.model_routings, old_model, |mr| {
            *mr.slot_order_mut(ModelSlot::Manager) = Some("cloudflar".into());
        });
        let _ = state.schedule_settle(&old_field, "cloudflar".into(), 60_000);
        let stale_generation = state.field_gen.get(&old_field).copied().unwrap_or(0);
        state
            .pending_persists
            .insert(old_field.clone(), ("cloudflar".into(), stale_generation));
        state
            .field_errors
            .insert(old_field.clone(), "stale error".into());
        state
            .field_warnings
            .insert(old_field.clone(), "stale warning".into());

        state.config.manager_model = Some(new_model.into());
        state.resync_routing_editors();
        assert_eq!(
            state.staged_value(&old_field).as_deref(),
            Some("cloudflare"),
            "a staged invalid order is reverted to the stored CONFIG"
        );
        assert_ne!(
            state.field_gen.get(&old_field).copied(),
            Some(stale_generation),
            "the stale field's generation is bumped"
        );
        assert!(
            !state.pending_persists.contains_key(&old_field),
            "a queued persist for the old model is dropped"
        );
        assert!(!state.field_errors.contains_key(&old_field));
        assert!(!state.field_warnings.contains_key(&old_field));
        assert!(
            state
                .field_editors
                .contains_key(&routing_field(ModelSlot::Manager, new_model))
        );

        let _ = state.update(SettingsMessage::ConfigFieldSettled {
            field: old_field.clone(),
            value: "cloudflar".into(),
            generation: stale_generation,
        });
        assert!(
            !state.in_flight_persists.contains(&old_field),
            "a pending settle scheduled before the model switch does not persist"
        );

        state.config.manager_model = Some(old_model.into());
        state.resync_routing_editors();
        assert_eq!(state.field_editor(&old_field).text(), "cloudflare");
        let _ = state.update(SettingsMessage::ConfigFieldSaveResult {
            field: old_field.clone(),
            generation: stale_generation,
            result: Err("late rejection for the old model".into()),
        });
        assert!(
            !state.field_errors.contains_key(&old_field),
            "a late result never attaches to a field whose generation moved on"
        );
        assert_eq!(
            state.staged_value(&old_field).as_deref(),
            Some("cloudflare"),
            "a stale rejection cannot resurrect the rejected staged order"
        );
    }
}
