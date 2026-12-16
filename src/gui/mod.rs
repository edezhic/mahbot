//! Native Iced dashboard — entry point, navigation, and shared state.
//!
//! Iced owns the process Tokio runtime; bootstraps via a startup [`iced::Task`].

#![expect(
    clippy::struct_excessive_bools,
    clippy::if_not_else,
    clippy::collapsible_if
)]

/// The dashboard's window.
pub mod app_window;
pub(crate) mod attachment;
pub(crate) mod automations;
pub(crate) mod board;
pub(crate) mod common;
pub(crate) mod custom_roles;
pub(crate) mod custom_tools;
pub(crate) mod dialog;
pub(crate) mod diff;
pub(crate) mod diff_widget;
pub(crate) mod editor;
pub(crate) mod editor_widget;
pub(crate) mod git;
pub(crate) mod highlight;
pub(crate) mod home;
pub(crate) mod logs;
pub(crate) mod markdown_breaks;
pub(crate) mod media_markers;
pub(crate) mod menus;
pub(crate) mod pasteboard;
pub(crate) mod provider_picker;
pub(crate) mod pulse;
pub(crate) mod running;
/// The desktop a window opens on.
pub mod screen;
pub(crate) mod selectable;
pub(crate) mod session_view;
pub(crate) mod sessions;
pub(crate) mod settings;
pub(crate) mod text_rendering;
pub(crate) mod theme;
pub(crate) mod users;
pub(crate) mod widgets;
pub(crate) mod workspaces;

pub(crate) use self::pulse::activity_dot;

use crate::git::commands::{DestinationProbe, GitPushDestination, GitRemoteState};
use crate::git::failure::GitFailure;
use crate::logs::LogStore;
use crate::pipeline::board::Ticket;

use iced::keyboard;
use iced::widget::{
    Column, Row, Space, column, container, image, pick_list, row, rule, text, tooltip,
};
// The window-dragging area, where the title bar is hidden.
#[cfg(any(target_os = "macos", target_os = "windows"))]
use iced::widget::mouse_area;
use iced::window;
use iced::{Alignment, Element, Length, Task};

use crate::Role;
use crate::Workspace;
use crate::audio::voice::VoiceStatus;

use self::menus::ContextMenu;

use iced_fonts::lucide;

pub use theme::JETBRAINS_MONO;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

use futures_util::StreamExt;

/// Coalescing window for runtime-change re-renders.
const RUNTIME_REFRESH_COALESCE: Duration = Duration::from_millis(250);

/// The corner control's height in px (glyph plus padding).
const WINDOW_CONTROL_HEIGHT: f32 = theme::TEXT_24 + theme::PAD_12 * 2.0;

/// Its width: 4/3 of its height, holding the back button's two glyphs.
const WINDOW_CONTROL_WIDTH: f32 = WINDOW_CONTROL_HEIGHT * 4.0 / 3.0;

/// The window control's vertical padding, clear of the rounded corner.
#[cfg(any(target_os = "macos", target_os = "windows"))]
const WINDOW_CONTROL_PADDING: f32 = theme::WINDOW_CORNER_RADIUS + theme::PAD_2;

/// The footer bar's fixed height in px; the toast stack clears it.
const FOOTER_HEIGHT: f32 = 42.0;

/// The footer's gaps and side padding, shared by its measurement and its layout.
const FOOTER_ENTRY_GAP: f32 = theme::SPACE_6;
const FOOTER_AGENT_GAP: f32 = theme::SPACE_12;
const FOOTER_SIDE_PADDING: f32 = theme::PAD_18;

/// The git diff-stats text size, which the width plan measures at.
const GIT_STATS_TEXT_SIZE: f32 = 15.0;

/// How Home's chat and ticket column split the content area.
const CHAT_COLUMN_PORTION: u16 = 7;
const TICKET_COLUMN_PORTION: u16 = 3;

/// How long an exit before boot waits: a store left mid-boot is refused on the next start, and the
/// bound covers only a start that never finishes, which must stay closable.
const BOOT_EXIT_WAIT: Duration = Duration::from_secs(15);

/// Live log streaming sender, set during `startup()`.
pub static LOG_BROADCAST: OnceLock<broadcast::Sender<String>> = OnceLock::new();

/// Warm the git file-change broadcast; called from `main`.
pub fn init_git_file_change_tx() {
    git::init_file_change_tx();
}

/// Warm the git-commit broadcast; called from `main`.
pub fn init_git_commit_tx() {
    crate::git::commands::init_git_commit_tx();
}

/// Warm the CDC ticket-change broadcast. Every `init_*_tx` must be warmed from `main`: an
/// uninitialised `OnceLock` ends its subscription, so the board freezes at the initial snapshot.
pub fn init_board_change_tx() {
    let _ = crate::db::cdc::ticket_sender();
}

/// Warm the CDC workspaces-table sender; called from `main`.
pub fn init_workspace_tx() {
    crate::db::cdc::init_workspace_tx();
}

/// Warm the CDC users-table sender; called from `main`.
pub fn init_users_tx() {
    crate::db::cdc::init_users_tx();
}

/// Warm the CDC user_channels-table sender; called from `main`.
pub fn init_user_channels_tx() {
    crate::db::cdc::init_user_channels_tx();
}

/// Warm the runtime-change broadcast; called from `main`.
pub fn init_runtime_event_tx() {
    crate::runtime_events::init_runtime_event_tx();
}

/// Warm the voice-recording broadcast: an uninitialised sender ends its subscription.
pub fn init_recording_tx() {
    crate::audio::voice::init_recording_tx();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// The chat and the board's ticket column; Escape returns here.
    Home,
    Sessions,
    Logs,
    Editor,
    /// Reached from the footer's own entry.
    Settings,
    Automations,
    /// Live view of running agents and in-flight non-agent LLM work.
    RunningAgents,
}

impl Page {
    const fn label(self) -> &'static str {
        match self {
            Page::Home => "Home",
            Page::Sessions => "Sessions",
            Page::Logs => "Logs",
            Page::Editor => "Editor",
            Page::Settings => "Settings",
            Page::Automations => "Automations",
            Page::RunningAgents => "Running Agents",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToastKind {
    Success,
    Warning,
    Error,
}

/// Stable toast id source: never reused, so an expiry timer cannot dismiss a later toast.
static NEXT_TOAST_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub(crate) struct Toast {
    pub id: u64,
    pub message: String,
    pub kind: ToastKind,
}

#[derive(Debug, Clone)]
pub enum ToastMessage {
    Saved,
    Deleted,
    /// A raw cause, shown behind the generic `Failed: ` frame.
    Error(String),
    /// A failure whose message is already a full sentence, shown as-is.
    SyncFailure(String),
    Warning(String),
    SuccessMsg(String),
}

impl Toast {
    fn new(message: String, kind: ToastKind) -> Self {
        Self {
            id: NEXT_TOAST_ID.fetch_add(1, Ordering::Relaxed),
            message,
            kind,
        }
    }

    fn from_toast_msg(msg: &ToastMessage) -> Self {
        match msg {
            ToastMessage::Saved => Toast::new("Saved".to_string(), ToastKind::Success),
            ToastMessage::Deleted => Toast::new("Deleted".to_string(), ToastKind::Success),
            ToastMessage::Error(s) => Toast::new(format!("Failed: {s}"), ToastKind::Error),
            ToastMessage::SyncFailure(s) => Toast::new(s.clone(), ToastKind::Error),
            ToastMessage::Warning(s) => Toast::new(s.clone(), ToastKind::Warning),
            ToastMessage::SuccessMsg(s) => Toast::new(s.clone(), ToastKind::Success),
        }
    }

    const fn duration(&self) -> Duration {
        match self.kind {
            ToastKind::Success => Duration::from_secs(2),
            ToastKind::Warning | ToastKind::Error => Duration::from_secs(4),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToggleKind {
    Pause,
    Maintenance,
}

impl ToggleKind {
    fn label_on(self) -> &'static str {
        match self {
            Self::Pause => "Pipeline paused",
            Self::Maintenance => "Maintainer enabled",
        }
    }

    fn label_off(self) -> &'static str {
        match self {
            Self::Pause => "Pipeline resumed",
            Self::Maintenance => "Maintainer disabled",
        }
    }

    fn label_err(self) -> &'static str {
        match self {
            Self::Pause => "Failed to toggle pipeline pause",
            Self::Maintenance => "Failed to toggle maintainer",
        }
    }

    async fn persist_to_store(self, name: String, state: bool) -> Result<(), String> {
        let store = crate::workspace::store();
        match self {
            Self::Pause => store
                .set_paused(&name, state)
                .await
                .map_err(|e| e.to_string()),
            Self::Maintenance => store
                .set_maintenance_enabled(&name, state)
                .await
                .map_err(|e| e.to_string()),
        }
    }
}

#[derive(Debug, Clone)]
#[expect(private_interfaces)]
pub enum Message {
    /// Async startup finished (or failed), carrying the log store the logs page needs.
    Boot(Result<LogStore, String>),
    Navigation(Page),
    /// A toast's expiry timer fired: dismiss by stable id; an unknown id is a no-op.
    ToastExpired(u64),
    /// Coalesced: the agent registries, live transcript or voice status changed.
    RuntimeChanged,
    /// A workspaces row changed (or the CDC stream lagged): one full map reload.
    WorkspacesCdcChanged,
    UsersCdcChanged,
    /// The admin's active workspace read back after a users change; a superseded read cannot apply.
    ActiveWorkspaceSynced {
        generation: u64,
        name: Option<String>,
    },
    /// Leave the iced runtime for `save_and_exit`, which `main` continues after `run()`.
    Shutdown,
    /// Input is disabled and `iced::exit` waits for the token.
    DrainStarted,
    /// [`Dashboard::close_window`] hides on macOS/Windows, exits elsewhere.
    CloseRequested(window::Id),
    /// A platform quit ask runs `request_exit`; log-out asks are not delivered here.
    QuitRequested,
    WindowEvent(window::Id, window::Event),
    /// The window was created: macOS hides the title strip, Windows sets its icons, and where it
    /// opened is recorded.
    WindowOpened(window::Id, Option<iced::Point>),
    /// The window's platform handle — the `HWND`.
    #[cfg(target_os = "windows")]
    WindowHandle(u64),
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    WindowAction(WindowAction),
    /// A way into the window from outside it ([`crate::window_requests`]).
    WindowRequested(crate::window_requests::WindowRequest),
    Raised(Result<(), String>),
    /// Cmd+F — focus the primary search input on the current page.
    FocusSearch,
    /// Cmd+L — open the Logs page.
    OpenLogs,
    /// Cmd+K — open the Sessions page.
    OpenSessions,
    /// Cmd+O — open the Editor, when a managed workspace resolves.
    OpenEditor,
    /// Cmd+I — open the Automations page.
    OpenAutomations,
    /// Escape — close what the page has open, then lead back to the chat.
    EscapePressed,
    UpdateBot,
    ConfirmUpdate,
    CancelUpdate,
    UpdateResult(Result<String, String>),
    Toggle(ToggleKind),
    /// Footer workspace picker: switch the admin's workspace (managed workspaces only).
    WorkspacePick(String),
    /// A per-workspace toggle write's result: (kind, result, name, intended state).
    ToggleResult(ToggleKind, Result<(), String>, String, bool),
    Nop,
    /// Workspace info and restored selection loaded during boot; a failed read is carried as-is.
    /// `remember` says whether the name is written back as the admin's selection, and `generation`
    /// is the read's, so a reload that answered meanwhile wins.
    BootWorkspaces {
        workspaces: Result<HashMap<String, Workspace>, String>,
        restored_name: String,
        remember: bool,
        generation: u64,
    },
    /// The wait for a hanging boot expired ([`BOOT_EXIT_WAIT`]): run the waiting exit.
    BootExitWaitExpired,
    WorkspacesReloaded {
        workspaces: HashMap<String, Workspace>,
        generation: u64,
    },
    WorkspacesReloadFailed {
        error: String,
        generation: u64,
    },
    Home(home::HomeMessage),
    Logs(logs::LogMessage),
    Board(board::BoardMessage),
    Sessions(sessions::SessionsMessage),
    Automations(automations::AutomationsMessage),
    RunningAgents(running::RunningMessage),
    ProviderPicker(provider_picker::Message),
    ProviderCheck,
    /// Diff modal overlay, not a page.
    DiffModal(diff::DiffMessage),
    /// The foreign commit view's messages; routing is by origin, never by what is on screen.
    ForeignDiff(diff::DiffMessage),
    Git(git::GitMessage),
    Editor(editor::EditorMessage),
    Settings(settings::SettingsMessage),

    /// Open the diff modal. Optional commit hash — `None` = working tree diff.
    OpenDiffModal(Option<String>),
    /// A sidebar ticket's project, looked up in the store; `path` is `None` when it is gone.
    TicketCommitProjectResolved {
        workspace: String,
        commit_hash: String,
        path: Option<String>,
    },
    CloseDiffModal,
}

/// Let [`Dashboard::update`] intercept Toast and LinkClicked before page dispatch.
impl Message {
    pub(crate) fn as_toast(&self) -> Option<&ToastMessage> {
        match self {
            Message::Home(home::HomeMessage::Toast(tm))
            | Message::Board(board::BoardMessage::Toast(tm))
            | Message::DiffModal(diff::DiffMessage::Toast(tm))
            | Message::ForeignDiff(diff::DiffMessage::Toast(tm))
            | Message::Git(git::GitMessage::Toast(tm))
            | Message::Editor(editor::EditorMessage::Toast(tm))
            | Message::Sessions(sessions::SessionsMessage::Toast(tm))
            | Message::Automations(automations::AutomationsMessage::Toast(tm))
            | Message::Settings(
                settings::SettingsMessage::WorkspaceMsg(workspaces::WorkspacesMessage::Toast(tm))
                | settings::SettingsMessage::UserMsg(users::UsersMessage::Toast(tm)),
            ) => Some(tm),
            _ => None,
        }
    }

    /// The URL if this message wraps a `LinkClicked`; Home handles its own inline links.
    fn as_link_url(&self) -> Option<&str> {
        match self {
            Message::Board(board::BoardMessage::LinkClicked(url))
            | Message::Sessions(sessions::SessionsMessage::LinkClicked(url))
            | Message::ProviderPicker(provider_picker::Message::LinkClicked(url)) => {
                Some(url.as_str())
            }
            _ => None,
        }
    }

    /// Whether this message comes from a surface the provider picker covers: it is dropped while
    /// the picker is up, while results still fill the hidden pages.
    ///
    /// Obligation: every new footer, dialog or shortcut message belongs here — a blacklist, since a
    /// page namespace carries both actions and results. The picker drops its own subscriptions
    /// already, so this is the backstop for a task created before it opened.
    fn is_covered_by_picker(&self) -> bool {
        matches!(
            self,
            Message::Navigation(_)
                | Message::FocusSearch
                | Message::OpenLogs
                | Message::OpenSessions
                | Message::OpenEditor
                | Message::OpenAutomations
                | Message::EscapePressed
                | Message::Toggle(_)
                | Message::WorkspacePick(_)
                | Message::UpdateBot
                | Message::ConfirmUpdate
                | Message::CancelUpdate
                | Message::OpenDiffModal(_)
                | Message::CloseDiffModal
                | Message::Git(git::GitMessage::OpenModal | git::GitMessage::Sync)
        )
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KeyboardMods {
    pub is_cmd: bool,
    /// The platform modifier: ⌘ on macOS, Ctrl elsewhere.
    pub is_platform_mod: bool,
    pub ctrl_held: bool,
    /// macOS: Ctrl without Cmd — terminal control characters / emacs bindings.
    pub is_emacs_ctrl: bool,
    /// Non-macOS: Ctrl+Alt, i.e. AltGr character input.
    pub altgr_active: bool,
}

impl KeyboardMods {
    /// Navigation modifier (arrows, line start/end): macOS Cmd only, since Ctrl is emacs bindings.
    #[must_use]
    pub(crate) fn is_nav_platform_mod(self) -> bool {
        if cfg!(target_os = "macos") {
            self.is_cmd
        } else {
            self.is_platform_mod
        }
    }

    /// Text modifier (clipboard, IME guard), stricter than [`Self::is_nav_platform_mod`].
    #[must_use]
    pub(crate) fn is_text_platform_mod(self) -> bool {
        if cfg!(target_os = "macos") {
            self.is_cmd && !self.ctrl_held
        } else {
            self.is_platform_mod && !self.altgr_active
        }
    }

    /// General-shortcut modifier: the platform modifier, but never emacs Ctrl or AltGr.
    #[must_use]
    pub(crate) fn is_shortcut_platform_mod(self) -> bool {
        self.is_platform_mod && !self.is_emacs_ctrl && !self.altgr_active
    }
}

pub(crate) fn detect_keyboard_mods(modifiers: keyboard::Modifiers) -> KeyboardMods {
    let is_cmd = modifiers.command();
    let is_platform_mod = modifiers.command() || modifiers.control();
    let ctrl_held = modifiers.control();

    let is_emacs_ctrl = cfg!(target_os = "macos") && modifiers.control() && !modifiers.command();
    let altgr_active = !cfg!(target_os = "macos") && modifiers.alt() && modifiers.control();

    KeyboardMods {
        is_cmd,
        is_platform_mod,
        ctrl_held,
        is_emacs_ctrl,
        altgr_active,
    }
}

#[must_use]
pub(crate) fn parse_key_press(
    event: keyboard::Event,
) -> Option<(keyboard::Key, keyboard::Modifiers, keyboard::key::Physical)> {
    let keyboard::Event::KeyPressed {
        key,
        modifiers,
        physical_key,
        ..
    } = event
    else {
        return None;
    };
    Some((key, modifiers, physical_key))
}

/// One of the dashboard's own shortcuts: keys that still reach it while a page holds the keyboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DashboardShortcut {
    /// Close the open overlay, or clear the page's own transient state.
    Escape,
    Search,
    Logs,
    Sessions,
    /// Open the Editor — Cmd/Ctrl+O, its only way in.
    Editor,
    /// Open the Automations page — Cmd/Ctrl+I, its only way in.
    Automations,
}

/// The dashboard shortcut a key press stands for, resolved through the physical key so a non-Latin
/// layout still works.
pub(crate) fn dashboard_shortcut(
    key: &keyboard::Key,
    modifiers: keyboard::Modifiers,
    physical_key: keyboard::key::Physical,
) -> Option<DashboardShortcut> {
    if matches!(key, keyboard::Key::Named(keyboard::key::Named::Escape)) {
        return Some(DashboardShortcut::Escape);
    }
    let km = detect_keyboard_mods(modifiers);
    if km.altgr_active || !km.is_cmd {
        return None;
    }
    match key.to_latin(physical_key)? {
        'f' if !modifiers.shift() => Some(DashboardShortcut::Search),
        'i' if !modifiers.shift() => Some(DashboardShortcut::Automations),
        'k' if !modifiers.shift() => Some(DashboardShortcut::Sessions),
        'l' if !modifiers.shift() => Some(DashboardShortcut::Logs),
        'o' if !modifiers.shift() => Some(DashboardShortcut::Editor),
        _ => None,
    }
}

/// Whether a focused input must leave this key press uncaptured for [`keyboard::listen`].
pub(crate) fn is_dashboard_shortcut(
    key: &keyboard::Key,
    modifiers: keyboard::Modifiers,
    physical_key: keyboard::key::Physical,
) -> bool {
    dashboard_shortcut(key, modifiers, physical_key).is_some()
}

/// Where the window's one start-up width decision stands: a fresh window opens narrow; the board's
/// first read takes the fresh width back. Nothing resizes the window later — a column appearing
/// changes the layout only.
#[derive(Clone, Copy)]
enum StartupWidth {
    /// Nothing to decide: saved geometry, or the decision is already made.
    Settled,
    /// Owed, waiting for the window's own size report — the platform rounds to its pixel grid.
    AwaitingReport,
    /// Owed, with the opening size: a different width is the owner's drag.
    Owed,
}

/// The window geometry: where it opened, what the owner did since, and the pair the exit path
/// persists. Only [`Self::note_position`] and [`Self::note_size`] change that pair.
struct WindowGeometry {
    size: iced::Size,
    /// The window's origin as last recorded; seeded from the state file.
    position: iced::Point,
    /// The desktop the window was last measured against; re-read when a report falls outside it.
    desktop: screen::Desktop,
    /// Where a fresh monitor list comes from when a report lands outside the cached one.
    read_monitors: fn() -> screen::Desktop,
    /// When the monitors were last read — a drag off every monitor reports many positions.
    monitors_read_at: Option<Instant>,
    opened_at: iced::Point,
    /// Whether the window has opened; before that a reported position is the platform placing it.
    opened: bool,
    moved: bool,
    /// Where the one start-up width decision stands (see [`StartupWidth`]).
    startup_width: StartupWidth,
    /// The fresh window's size with its ticket column, the width the start-up decision widens to.
    startup_size: iced::Size,
}

impl WindowGeometry {
    /// The geometry `window` opens with: the size capped to the work area, the position kept only
    /// on a monitor.
    fn opening(window: &WindowState, desktop: &screen::Desktop) -> Self {
        let work_area = desktop.work_area_size();
        Self {
            size: window.opening_size(work_area),
            // The saved value, so a start-up fallback never replaces the stored position.
            position: window.origin(),
            desktop: desktop.clone(),
            read_monitors: screen::Desktop::read,
            monitors_read_at: None,
            opened_at: window.opening_origin(desktop),
            opened: false,
            moved: false,
            startup_width: if window.has_saved_size() {
                StartupWidth::Settled
            } else {
                StartupWidth::AwaitingReport
            },
            startup_size: fresh_size(work_area),
        }
    }

    /// The platform's report of where it put the window: the one report that is not a move.
    fn opened(&mut self, position: Option<iced::Point>) {
        self.opened = true;
        self.opened_at = position.unwrap_or(self.opened_at);
    }

    /// Record a reported size unless it is not a real one — a minimized window reports 0×0.
    fn note_size(&mut self, size: iced::Size) {
        if size.width <= 0.0 || size.height <= 0.0 {
            return;
        }
        match self.startup_width {
            // The first report is the size the platform gave the window, not a resize.
            StartupWidth::AwaitingReport => self.startup_width = StartupWidth::Owed,
            // A different width is the user's own drag. Only the width decides.
            #[expect(
                clippy::float_cmp,
                reason = "the platform reports a width exactly; a different width is not an approximate one"
            )]
            StartupWidth::Owed if size.width != self.size.width => {
                self.startup_width = StartupWidth::Settled;
            }
            StartupWidth::Settled | StartupWidth::Owed => {}
        }
        self.size = size;
    }

    /// Record a reported position unless it is not a real placement: a minimized window is reported
    /// parked and the opening placement repeats right after creation, so a report is the owner's
    /// move only once the window has opened, on a monitor that exists, and not at the opening
    /// position. A report outside the cached monitors re-reads the list, at most once per
    /// [`MONITOR_REREAD`]. That read is synchronous on purpose: on macOS one AppKit call answers
    /// only on the main thread, which is where `update` runs.
    fn note_position(&mut self, position: iced::Point) {
        if !self.opened {
            return;
        }
        if !self.desktop.contains(position) && !self.reread_monitors(position) {
            return;
        }
        if !self.moved && same_spot(position, self.opened_at) {
            return;
        }
        self.moved = true;
        // A recorded move arms the next look, so a following report sees a fresh list.
        self.monitors_read_at = None;
        self.position = position;
    }

    /// Re-read the monitor list at most once per [`MONITOR_REREAD`], answering whether `position`
    /// lies on one.
    fn reread_monitors(&mut self, position: iced::Point) -> bool {
        let now = Instant::now();
        if self
            .monitors_read_at
            .is_some_and(|read| now.duration_since(read) < MONITOR_REREAD)
        {
            return false;
        }
        self.monitors_read_at = Some(now);
        let fresh = (self.read_monitors)();
        if fresh.monitors.is_some() {
            // The fresh read's work area, when it has one: the previous one may be gone.
            self.desktop = screen::Desktop {
                monitors: fresh.monitors,
                work_area: fresh.work_area.or(self.desktop.work_area),
            };
        }
        self.desktop.contains(position)
    }

    /// The width the window is still owed; `nothing_to_show` keeps the narrow opening.
    fn take_startup_width(&mut self, nothing_to_show: bool) -> Option<iced::Size> {
        let owed = !matches!(self.startup_width, StartupWidth::Settled);
        self.startup_width = StartupWidth::Settled;
        if !owed || nothing_to_show {
            return None;
        }
        Some(iced::Size::new(self.startup_size.width, self.size.height))
    }
}

pub struct Dashboard {
    ready: bool,
    boot_error: Option<String>,
    /// An exit requested during boot waits for the boot's result ([`BOOT_EXIT_WAIT`]).
    exit_after_boot: bool,
    page: Page,
    log_store: Option<LogStore>,

    geometry: WindowGeometry,
    toasts: Vec<Toast>,

    /// Per-workspace records keyed by name, rebuilt whole from the store.
    workspaces: HashMap<String, Workspace>,
    /// Last workspace-map read failure, rendered where the picker would be.
    workspaces_error: Option<String>,
    /// Generation of the latest map reload, so a slow read cannot apply a stale outcome.
    workspaces_reload_gen: u64,
    /// The read-back guard: bumped wherever the app makes the selection newer than any read in
    /// flight.
    active_workspace_gen: u64,
    /// The `(name, path)` last pushed to the workspace-scoped surfaces.
    pushed_workspace: Option<(String, String)>,
    /// Selected workspace name: `personal:{user}`, a managed workspace, or nothing.
    selected_workspace_name: Option<String>,
    /// A genuine exit request arrived while the update was finalizing; only a real request sets it.
    exit_requested_during_update: bool,
    /// Graceful-drain window active: the window stays open, input disabled.
    draining: bool,
    /// The update starts only on [`Message::ConfirmUpdate`], so dismissing changes nothing.
    show_update_confirm: bool,
    /// The provider picker while it covers the window (`None` once a provider is configured).
    provider_picker: Option<provider_picker::State>,
    pending_stop: Option<running::StopTarget>,
    /// Expanded cards, keyed by (agent_id, generation) so a recycled id inherits no stale entry.
    running_expanded: HashSet<(String, u64)>,
    /// The dispatched jobs the running-agents page lists, with their latest recorded action.
    running_jobs: Vec<crate::jobs::ActiveJob>,
    logs_state: logs::LogsState,
    board_state: board::BoardState,
    sessions_state: sessions::SessionsState,
    automations_state: automations::AutomationsState,
    diff_state: diff::DiffState,
    home_state: home::HomeState,
    editor_state: editor::EditorState,
    settings_state: settings::SettingsState,

    show_diff_modal: bool,
    /// The read-only view of another project's commit: the project named in its header while open.
    foreign_workspace: Option<String>,
    /// That view's state, held so its load generation keeps increasing across opens.
    foreign_diff_state: diff::DiffState,

    git_state: git::GitState,
}

impl Dashboard {
    /// The dashboard before its boot task finishes; `window` is the geometry it opens with.
    #[must_use]
    pub fn loading(window: &WindowState, desktop: &screen::Desktop) -> Self {
        Self {
            ready: false,
            boot_error: None,
            exit_after_boot: false,
            page: Page::Home,
            log_store: None,
            geometry: WindowGeometry::opening(window, desktop),
            toasts: Vec::new(),
            workspaces: HashMap::new(),
            workspaces_error: None,
            workspaces_reload_gen: 0,
            active_workspace_gen: 0,
            pushed_workspace: None,
            selected_workspace_name: None,
            exit_requested_during_update: false,
            draining: false,
            show_update_confirm: false,
            provider_picker: None,
            pending_stop: None,
            running_expanded: HashSet::new(),
            running_jobs: Vec::new(),
            logs_state: logs::LogsState::new(),
            board_state: board::BoardState::new(),
            sessions_state: sessions::SessionsState::new(),
            automations_state: automations::AutomationsState::new(),
            diff_state: diff::DiffState::new(),
            home_state: home::HomeState::new(),
            editor_state: editor::EditorState::new(),
            settings_state: settings::SettingsState::new(),
            show_diff_modal: false,
            foreign_workspace: None,
            foreign_diff_state: diff::DiffState::new(),
            git_state: git::GitState::new(),
        }
    }

    fn finish_boot(&mut self, result: Result<LogStore, String>) -> Task<Message> {
        let tasks = match result {
            Ok(log_store) => {
                self.ready = true;
                self.boot_error = None;
                let refresh_logs = self.logs_state.refresh(&log_store);
                let refresh_board = self.board_state.refresh();
                self.log_store = Some(log_store);
                let boot_workspaces = Task::perform(
                    load_workspace_options(self.workspaces_reload_gen),
                    std::convert::identity,
                );

                // The app's conversation opens with the screen, once, with the persisted draft.
                let open_chat = self.home_state.open().map(Message::Home);

                // A fresh install opens on the provider picker; the chat and the board load
                // underneath.
                let provider_gate = self.sync_provider_gate();
                Task::batch([
                    refresh_logs.map(Message::Logs),
                    refresh_board.map(Message::Board),
                    boot_workspaces,
                    open_chat,
                    provider_gate,
                ])
            }
            Err(e) => {
                self.boot_error = Some(e);
                Task::none()
            }
        };
        // A failed boot has nothing to keep running hidden, and a hidden window with no tray icon
        // has no way back, so the window comes forward.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        if self::app_window::hidden() && (!self.ready || !crate::tray::available()) {
            return tasks.chain(self::app_window::raise().map(|_| Message::Nop));
        }
        tasks
    }

    fn selected_workspace_info(&self) -> Option<&Workspace> {
        self.selected_workspace_name
            .as_ref()
            .and_then(|name| self.workspaces.get(name))
    }

    /// The resolved selection: a managed workspace in the map with a non-empty path.
    fn resolved_workspace(&self) -> Option<(&str, &str)> {
        let name = self.selected_workspace_name.as_deref()?;
        if crate::users::is_personal_workspace(name) {
            return None;
        }
        let path = self.workspaces.get(name)?.path.as_str();
        (!path.is_empty()).then_some((name, path))
    }

    /// Whether `page` is offered: the editor needs a resolved workspace.
    fn page_available(&self, page: Page) -> bool {
        !matches!(page, Page::Editor) || self.resolved_workspace().is_some()
    }

    /// Whether the selected workspace's pipeline is paused (a strict freeze until resume).
    fn paused(&self) -> bool {
        self.selected_workspace_info().is_some_and(|w| w.paused)
    }

    fn maintenance_enabled(&self) -> bool {
        self.selected_workspace_info()
            .is_some_and(|w| w.maintenance_enabled)
    }

    pub const fn theme(&self) -> iced::Theme {
        iced::Theme::Dark
    }

    fn persist_window_state(&self) {
        save_window_state(self.geometry.position, self.geometry.size);
    }

    /// The one start-up width decision, taken on the board's first read: a board with nothing to
    /// show keeps the narrow opening.
    fn take_startup_width(&mut self) -> Option<iced::Size> {
        self.geometry
            .take_startup_width(self.board_state.has_nothing_to_show())
    }

    fn settle_startup_width(&mut self) -> Task<Message> {
        let Some(size) = self.take_startup_width() else {
            return Task::none();
        };
        iced::window::latest().and_then(move |id| iced::window::resize(id, size))
    }

    /// The window's close: a hide where a hidden window stays reachable, the exit path otherwise —
    /// never while nothing keeps working, while the product is leaving, or with no tray icon to
    /// come back from.
    fn close_window(&mut self) -> Task<Message> {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        if self.ready
            && crate::tray::available()
            && !crate::shutdown::aborting()
            && !(crate::self_update::update_in_progress()
                && crate::self_update::update_is_finalizing())
        {
            return self::app_window::hide();
        }
        self.request_exit(None)
    }

    /// Act on a request to exit: name the route that asked, then start the wait it calls for; a
    /// close that cannot hide, a platform quit and the tray's Quit are handled alike. `route` is
    /// the ask's wording, or `None` for a close.
    fn request_exit(&mut self, route: Option<&'static str>) -> Task<Message> {
        if crate::self_update::update_in_progress() && crate::self_update::update_is_finalizing() {
            // The update owns the exit: record the request and wait, since a force-cancel would
            // abort its drain.
            if !self.exit_requested_during_update {
                record_exit_route(route);
            }
            self.persist_window_state();
            self.exit_requested_during_update = true;
            Task::none()
        } else if !self.ready {
            // Before boot finished there is no drain to complete. Mid-boot the exit waits for the
            // boot's result, since a store left mid-boot is refused on the next start.
            if self.boot_error.is_some() {
                // The start failed, so nothing is writing the stores any more.
                record_exit_route(route);
                self.save_and_exit()
            } else if self.exit_after_boot {
                // Already pending: this request is not what ends the process.
                Task::none()
            } else {
                record_exit_route(route);
                self.exit_after_boot = true;
                Task::perform(async { tokio::time::sleep(BOOT_EXIT_WAIT).await }, |()| {
                    Message::BootExitWaitExpired
                })
            }
        } else if crate::shutdown::is_draining() {
            // A request during a drain is the second request: force-cancel. The rule is the drain
            // flag's, not the gesture's. Once the token has fired the exit is under way, so the
            // record stays with its cause.
            if !crate::shutdown::shutdown_token().is_cancelled() {
                record_exit_route(route);
            }
            crate::shutdown::force_cancel();
            Task::none()
        } else {
            // Begin the GRACEFUL drain: the window stays open, input disabled, and the drain-watch
            // fires the token when no work remains.
            record_exit_route(route);
            crate::shutdown::drain_begin();
            Task::none()
        }
    }

    /// Leave the iced runtime for the exit path: flush the draft, record the geometry, fire the
    /// token, then exit.
    fn save_and_exit(&self) -> Task<Message> {
        crate::channels::chat_draft::flush_global();
        self.persist_window_state();
        if crate::self_update::update_in_progress() && crate::self_update::update_is_finalizing() {
            // The update owns the exit: exiting here would abandon it mid-checkpoint.
            return Task::none();
        }
        // Fire the token before the runtime drops: `shutdown_service` relies on it being cancelled
        // by then. Idempotent.
        crate::shutdown::force_cancel();
        // No checkpoint here: it lives in shutdown_service, after the runtime drops.
        iced::exit()
    }

    pub fn title(&self) -> String {
        if self.provider_picker_open() {
            return "MahBot — Set up a provider".to_string();
        }
        let page_name = self.page.label();
        format!("MahBot — {page_name}")
    }

    /// Apply the boot's workspace configuration; a failed read leaves an empty map beside the
    /// failure. A reload that landed meanwhile read the table later, so it wins.
    fn apply_boot_workspaces(
        &mut self,
        workspaces: Result<HashMap<String, Workspace>, String>,
        restored_name: &str,
        remember: bool,
        read_generation: u64,
    ) -> Task<Message> {
        if read_generation == self.workspaces_reload_gen {
            self.apply_boot_workspace_map(workspaces);
        }

        // The boot read always yields a name. A pick from a failed read is written by nobody, so a
        // read-back may still correct it.
        if !remember {
            return self.apply_workspace_selection(restored_name);
        }
        // Written back unconditionally, unlike a pick: the name came from the same DB read as the
        // stored selection, and a stale map would skip the write.
        Task::batch([
            self.apply_workspace_selection_superseding_read_back(restored_name),
            Self::persist_active_workspace(restored_name.to_owned(), |_| Message::Nop),
        ])
    }

    /// Navigate to a page, refreshing page state; a page that does not resolve is refused.
    fn navigate_to(&mut self, page: Page) -> Task<Message> {
        if !self.page_available(page) {
            return Task::none();
        }
        self.page = page;
        // Sent AFTER `self.page` is set, so the handler sees the new state.
        let visibility = Task::done(Message::Editor(
            editor::EditorMessage::PageVisibilityChanged(self.page == Page::Editor),
        ));
        let refresh = match page {
            // These three need no refresh on entry: Logs keeps its own state, Editor receives
            // WorkspaceSelected, and Running Agents reads the registries live and re-reads its
            // dispatched-job records on its own clock.
            Page::Logs | Page::Editor | Page::RunningAgents => Task::none(),
            Page::Home => {
                let snap = iced::widget::operation::snap_to_end::<Message>(home::CHAT_SCROLL_ID);
                // The composer takes the keyboard once this page is on screen.
                self.home_state.arm_composer_focus();
                let board_refresh = self.board_state.refresh().map(Message::Board);
                Task::batch([snap, board_refresh])
            }
            Page::Sessions => self.sessions_state.refresh().map(Message::Sessions),
            // The page renders only its polled list, so entering it starts a read.
            Page::Automations => self.automations_state.refresh().map(Message::Automations),
            Page::Settings => {
                // The workspace list comes from the map; the other lists need a read.
                self.sync_settings_workspaces_from_map();
                Task::batch([
                    self.settings_state.refresh().map(Message::Settings),
                    self.refresh_settings_users(),
                    self.refresh_settings_custom_tools(),
                    self.refresh_settings_custom_roles(),
                ])
            }
        };
        Task::batch([visibility, refresh])
    }

    /// Enter `page` from a shortcut, unless `blocked` or the page is already current.
    fn open_from_shortcut(&mut self, page: Page, blocked: bool) -> Task<Message> {
        if blocked || self.page == page {
            return Task::none();
        }
        self.navigate_to(page)
    }

    /// Whether a dialog of the window is open: the dashboard's overlays or the page's own.
    fn dialog_open(&self) -> bool {
        self.overlay_modal_open() || self.page_dialog_open()
    }

    fn page_dialog_open(&self) -> bool {
        match self.page {
            // The cancel confirmation can be raised from a board card, with no ticket modal behind
            // it.
            Page::Home => {
                self.board_state.is_modal_open() || self.board_state.cancel_confirm_open()
            }
            Page::Logs => self.logs_state.dialog_open(),
            Page::Editor => self.editor_state.dialog_open(),
            Page::Settings => self.settings_state.dialog_open(),
            // The stop confirmation lives in the Running Agents body, so it holds the window only
            // while that page is drawn.
            Page::RunningAgents => self.pending_stop.is_some(),
            Page::Sessions | Page::Automations => false,
        }
    }

    fn refresh_settings_users(&self) -> Task<Message> {
        self.settings_state
            .users_state
            .refresh()
            .map(|msg| Message::Settings(settings::SettingsMessage::UserMsg(msg)))
    }

    fn refresh_settings_custom_tools(&mut self) -> Task<Message> {
        self.settings_state
            .custom_tools_state
            .refresh()
            .map(|msg| Message::Settings(settings::SettingsMessage::CustomToolsMsg(msg)))
    }

    fn refresh_settings_custom_roles(&self) -> Task<Message> {
        self.settings_state
            .custom_roles_state
            .refresh()
            .map(|msg| Message::Settings(settings::SettingsMessage::CustomRolesMsg(msg)))
    }

    /// Sync the Settings list from the workspace map, name-sorted like the store's `ORDER BY name`.
    fn sync_settings_workspaces_from_map(&mut self) {
        let mut list: Vec<Workspace> = self.workspaces.values().cloned().collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        self.settings_state.workspaces_state.profile_states = list
            .iter()
            .map(|ws| (ws.name.clone(), crate::workspace_profile::state(ws)))
            .collect();
        self.settings_state.workspaces_state.workspaces = list;
    }

    /// Toggle the resolved project's pause or maintainer switch, writing the resolved name only.
    fn toggle_workspace_state(&mut self, kind: ToggleKind) -> Task<Message> {
        let Some(ws_name) = self.resolved_workspace().map(|(name, _)| name.to_string()) else {
            return Task::none();
        };
        let current_state = match kind {
            ToggleKind::Pause => self.paused(),
            ToggleKind::Maintenance => self.maintenance_enabled(),
        };
        let new_state = !current_state;
        let ws_name_clone = ws_name.clone();
        Task::perform(
            kind.persist_to_store(ws_name_clone, new_state),
            move |result| Message::ToggleResult(kind, result, ws_name, new_state),
        )
    }

    fn finish_toggle(
        &mut self,
        kind: ToggleKind,
        result: Result<(), String>,
        ws_name: &str,
        intended_state: bool,
    ) -> Task<Message> {
        match result {
            Ok(()) => {
                let label = if intended_state {
                    kind.label_on()
                } else {
                    kind.label_off()
                };
                let toast = self.push_toast(format!("{label} for {ws_name}"), ToastKind::Success);
                // Immediate post-toggle refresh; CDC confirms durably later.
                let refresh = self.reload_workspace_map();
                Task::batch([toast, refresh])
            }
            Err(e) => self.push_toast(format!("{}: {e}", kind.label_err()), ToastKind::Error),
        }
    }

    /// Push a toast whose expiry timer emits [`Message::ToastExpired`] with its id.
    fn push_toast(&mut self, message: String, kind: ToastKind) -> Task<Message> {
        self.spawn_toast(Toast::new(message, kind))
    }

    fn push_toast_msg(&mut self, msg: &ToastMessage) -> Task<Message> {
        self.spawn_toast(Toast::from_toast_msg(msg))
    }

    fn spawn_toast(&mut self, toast: Toast) -> Task<Message> {
        let id = toast.id;
        let duration = toast.duration();
        self.toasts.push(toast);
        Task::perform(
            async move { tokio::time::sleep(duration).await },
            move |()| Message::ToastExpired(id),
        )
    }

    /// Escape: dismiss the window's dialogs in priority order (update → foreign commit → diff →
    /// branch), then the page's own, then lead back to the chat.
    fn process_escape(&mut self) -> Task<Message> {
        if self.show_update_confirm {
            self.show_update_confirm = false;
            return Task::none();
        }
        if self.foreign_workspace.is_some() {
            self.foreign_workspace = None;
            return Task::none();
        }
        if self.show_diff_modal {
            self.show_diff_modal = false;
            return Task::done(Message::DiffModal(diff::DiffMessage::ClearCommitState));
        }
        if self.git_state.is_modal_open() {
            return self
                .git_state
                .update(git::GitMessage::CloseModal)
                .map(Message::Git);
        }
        // Only a press that closed nothing leaves for the chat.
        let (closed, task) = match self.page {
            Page::Home => {
                let (closed, task) = self.board_state.escape();
                (closed, task.map(Message::Board))
            }
            // Escape dismisses the pending stop confirmation (Keep), never confirms.
            Page::RunningAgents => (self.pending_stop.take().is_some(), Task::none()),
            Page::Automations => (false, Task::none()),
            Page::Logs => {
                let (closed, task) = self.logs_state.escape();
                (closed, task.map(Message::Logs))
            }
            Page::Sessions => {
                let (closed, task) = self.sessions_state.escape();
                (closed, task.map(Message::Sessions))
            }
            Page::Editor => {
                let (closed, task) = self.editor_state.escape();
                (closed, task.map(Message::Editor))
            }
            Page::Settings => {
                let (closed, task) = self.settings_state.escape();
                (closed, task.map(Message::Settings))
            }
        };
        if closed || self.page == Page::Home {
            return task;
        }
        Task::batch([task, self.navigate_to(Page::Home)])
    }

    fn process_settings_message(&mut self, msg: settings::SettingsMessage) -> Task<Message> {
        // A Settings-side mutation activates at most one project: an add the new workspace, a
        // delete the admin's relocated selection.
        let mut activation = None;
        match &msg {
            settings::SettingsMessage::AddWorkspaceResult(Ok(ws)) => {
                // Seeded so the picker renders it at once and the activation's map guard sees it.
                self.workspaces.insert(ws.name.clone(), ws.clone());
                activation = Some(self.activate_workspace(&ws.name));
            }
            settings::SettingsMessage::WorkspaceMsg(
                workspaces::WorkspacesMessage::DeleteResult(Ok((removed, active_now))),
            ) => {
                // The store already resolved the selection; aligning the desktop at once keeps it
                // out of the no-project state while the reload races the read-back.
                let active_now = active_now.clone().unwrap_or_else(|| {
                    crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME)
                });
                if self.selected_workspace_name.as_deref() != Some(active_now.as_str()) {
                    let notice = if crate::users::is_personal_workspace(&active_now) {
                        format!("Project {removed} removed — the personal folder is active")
                    } else {
                        format!("Project {removed} removed — {active_now} is active")
                    };
                    activation = Some(Task::batch([
                        self.apply_workspace_selection_superseding_read_back(&active_now),
                        self.push_toast(notice, ToastKind::Success),
                    ]));
                }
            }
            _ => {}
        }
        // Any successful Settings-side workspace mutation refreshes the map from one full DB read.
        let needs_global_reload = matches!(
            msg,
            settings::SettingsMessage::WorkspaceMsg(
                workspaces::WorkspacesMessage::DeleteResult(Ok(_))
                    | workspaces::WorkspacesMessage::ReanalyzeResult(Ok(()))
                    | workspaces::WorkspacesMessage::DiagnosticsSaved(_, Ok(()))
                    | workspaces::WorkspacesMessage::RediscoverDiagnosticsResult(_, Ok(()))
                    | workspaces::WorkspacesMessage::ProfileWritten(_, Ok(()))
            ) | settings::SettingsMessage::AddWorkspaceResult(Ok(_))
        );

        let settings_task = self.settings_state.update(msg).map(Message::Settings);
        let tail = if needs_global_reload {
            Task::batch([settings_task, self.reload_workspace_map()])
        } else {
            settings_task
        };
        Task::batch(std::iter::once(tail).chain(activation))
    }

    /// The Running Agents manual-stop flow: button → confirmation → async stop → toast.
    #[expect(clippy::too_many_lines)] // the page's whole message dispatch
    fn process_running_message(&mut self, msg: running::RunningMessage) -> Task<Message> {
        match msg {
            running::RunningMessage::StopRequest(target) => {
                // Confirmation only; the target's key is never displayed.
                self.pending_stop = Some(target);
                Task::none()
            }
            running::RunningMessage::StopConfirmed => {
                let Some(target) = self.pending_stop.take() else {
                    return Task::none();
                };
                match target {
                    // Fire the run's signal and stop its agents, silently: only the GUI gets a
                    // toast. What the sweep actually did is what the toast says.
                    running::StopTarget::AnalyzeRound(run_key) => Task::perform(
                        async move {
                            Ok(match crate::cancel::cancel_quick_run(&run_key).await {
                                Err(e) => {
                                    tracing::warn!(
                                        job = %run_key,
                                        error = %e,
                                        "Analysis round cancel failed"
                                    );
                                    "Analysis round cancelled — its rows could not be \
                                     swept and stay for the boot resume."
                                }
                                Ok(_) => {
                                    "Analysis round cancelled — agents stopped; its result \
                                     is dropped."
                                }
                            }
                            .to_string())
                        },
                        |result| {
                            Message::RunningAgents(running::RunningMessage::StopFinished(result))
                        },
                    ),
                    running::StopTarget::Research(run_key) => Task::perform(
                        async move {
                            Ok(match crate::cancel::cancel_research_run(&run_key).await {
                                Err(e) => {
                                    tracing::warn!(
                                        job = %run_key,
                                        error = %e,
                                        "Research run cancel failed"
                                    );
                                    "Research run cancelled — its rows could not be swept and \
                                     stay for the boot resume."
                                }
                                Ok(_) => {
                                    "Research run cancelled — agents stopped; the run's \
                                     temporary traces are being removed."
                                }
                            }
                            .to_string())
                        },
                        |result| {
                            Message::RunningAgents(running::RunningMessage::StopFinished(result))
                        },
                    ),
                    // Stopping a chain: cancel the running step, drop the chain's rows, deliver
                    // nothing further.
                    running::StopTarget::Chain(chain_id) => Task::perform(
                        async move {
                            match crate::tools::chain::stop(&chain_id).await {
                                Ok(()) => Ok(
                                    "Chain stopped — its remaining steps were dropped and nothing \
                                     further will be delivered."
                                        .to_string(),
                                ),
                                Err(e) => Err(format!("could not stop the chain: {e}")),
                            }
                        },
                        |result| {
                            Message::RunningAgents(running::RunningMessage::StopFinished(result))
                        },
                    ),
                    // Stopping a launch: cancel its agent, mark the branch stopped, drop its
                    // pending messages.
                    running::StopTarget::Launch(agent_id) => Task::perform(
                        async move {
                            match crate::launch::stop(&agent_id).await {
                                Ok(()) => {
                                    Ok("Launch stopped — its branch is marked stopped and its \
                                     pending messages were dropped."
                                        .to_string())
                                }
                                Err(e) => Err(format!("could not stop the launch: {e}")),
                            }
                        },
                        |result| {
                            Message::RunningAgents(running::RunningMessage::StopFinished(result))
                        },
                    ),
                }
            }
            running::RunningMessage::StopDismissed => {
                self.pending_stop = None;
                Task::none()
            }
            running::RunningMessage::StopFinished(result) => match result {
                Ok(text) => self.push_toast_msg(&ToastMessage::SuccessMsg(text)),
                Err(text) => self.push_toast_msg(&ToastMessage::Error(text)),
            },
            // The one list `agents` `list` prints, read on the page's own clock: the record of
            // dispatched jobs is not in a live registry, so it cannot arrive by broadcast.
            running::RunningMessage::Tick => Task::perform(crate::jobs::active_jobs(&[]), |jobs| {
                Message::RunningAgents(running::RunningMessage::Jobs(
                    jobs.map(|listed| listed.jobs).unwrap_or_default(),
                ))
            }),
            running::RunningMessage::Jobs(jobs) => {
                self.running_jobs = jobs;
                Task::none()
            }
            running::RunningMessage::ToggleAgentExpanded {
                agent_id,
                generation,
            } => {
                if self
                    .running_expanded
                    .contains(&(agent_id.clone(), generation))
                {
                    self.running_expanded.remove(&(agent_id, generation));
                } else {
                    self.running_expanded.insert((agent_id, generation));
                }
                Task::none()
            }
        }
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, message: Message) -> Task<Message> {
        // Toast and LinkClicked are intercepted before page dispatch, so page handlers need only a
        // Task::none() arm.
        if self.ready {
            if let Some(tm) = message.as_toast() {
                return self.push_toast_msg(tm);
            }

            if let Some(url) = message.as_link_url() {
                open_url(url);
                return Task::none();
            }
        }

        // The picker covers the window, so a message only a covered surface can produce is dropped.
        if self.provider_picker_open() && message.is_covered_by_picker() {
            return Task::none();
        }

        match message {
            Message::Boot(result) => {
                // An exit requested while the boot was writing the stores takes effect now.
                if std::mem::take(&mut self.exit_after_boot) {
                    return self.save_and_exit();
                }
                let task = self.finish_boot(result);
                // A stop that arrived mid-boot began a drain; a boot that then failed leaves
                // nothing to drain and no drain-watch, so the stop ends here.
                if self.draining && self.boot_error.is_some() {
                    return self.save_and_exit();
                }
                task
            }
            Message::BootExitWaitExpired => {
                // The boot hung past [`BOOT_EXIT_WAIT`]: the waiting exit ends the process anyway.
                self.save_and_exit()
            }
            Message::ProviderCheck => self.sync_provider_gate(),
            // The picker's heading is the window's drag handle.
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            Message::ProviderPicker(provider_picker::Message::DragWindow) => drag_window(),
            Message::ProviderPicker(message) => {
                let Some(picker) = self.provider_picker.as_mut() else {
                    return Task::none();
                };
                let task = picker.update(message).map(Message::ProviderPicker);
                // A stored choice closes the picker and starts the onboarding's second step at
                // once.
                if picker.is_done() {
                    return Task::batch([task, self.sync_provider_gate()]);
                }
                task
            }
            Message::BootWorkspaces {
                workspaces,
                restored_name,
                remember,
                generation,
            } => self.apply_boot_workspaces(workspaces, &restored_name, remember, generation),
            Message::CloseRequested(_) => self.close_window(),
            // A quit from outside the window — the tray menu's item — ends the process in every
            // state.
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            Message::WindowRequested(crate::window_requests::WindowRequest::Quit) => {
                self.request_exit(Some(crate::shutdown::TRAY_QUIT_TRIGGER))
            }
            // The tray icon's click, or a second launch asking for the window: the raise is
            // performed and its answer handed back, unless the product is shutting down.
            Message::WindowRequested(crate::window_requests::WindowRequest::Show) => {
                if crate::shutdown::aborting() {
                    crate::window_requests::answered(Err(
                        crate::window_requests::SHUTTING_DOWN.to_string()
                    ));
                    return Task::none();
                }
                self::app_window::raise().map(Message::Raised)
            }
            Message::Raised(result) => {
                crate::window_requests::answered(result);
                Task::none()
            }
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            Message::WindowAction(action) => match action {
                // The window follows the pointer for the rest of the gesture.
                WindowAction::Drag => drag_window(),
                // Where it cannot hide, the control quits instead (`close_window`).
                WindowAction::Close => self.close_window(),
            },
            Message::QuitRequested => self.request_exit(Some(crate::shutdown::MACOS_QUIT_TRIGGER)),
            // The token fired: a drain finished, or a second signal force-cancelled one.
            Message::Shutdown => self.save_and_exit(),
            Message::DrainStarted => {
                // A boot that failed leaves nothing to drain and no drain-watch, so the stop ends
                // the process.
                if !self.ready && self.boot_error.is_some() {
                    return self.save_and_exit();
                }
                // A restart toast only once the update is finalizing: `!self.draining` guards
                // single emission.
                if !self.draining
                    && crate::self_update::update_in_progress()
                    && crate::self_update::update_is_finalizing()
                {
                    let toast = self.push_toast(
                        "Update complete — restarting…".to_string(),
                        ToastKind::Warning,
                    );
                    self.draining = true;
                    return toast;
                }
                self.draining = true;
                Task::none()
            }
            Message::WindowEvent(_, event) => match event {
                window::Event::Resized(new_size) => {
                    self.geometry.note_size(new_size);
                    Task::none()
                }
                window::Event::Moved(new_pos) => {
                    self.geometry.note_position(new_pos);
                    Task::none()
                }
                // A dropped file attaches to the next chat message: only Home accepts drops, and a
                // folder is not an attachment.
                window::Event::FileDropped(path) => {
                    if self.page != Page::Home || self.overlay_modal_open() {
                        return Task::none();
                    }
                    let (attachments, refused) = attachment::intake([path]);
                    if attachments.is_empty() && refused.is_empty() {
                        return Task::none();
                    }
                    self.home_state
                        .update(home::HomeMessage::Attach {
                            attachments,
                            refused,
                        })
                        .map(Message::Home)
                }
                _ => Task::none(),
            },
            Message::WindowOpened(id, position) => {
                self.geometry.opened(position);
                window_ready(id)
            }
            #[cfg(target_os = "windows")]
            Message::WindowHandle(raw) => {
                crate::app_icon::apply_window_icons(raw);
                Task::none()
            }
            Message::CloseDiffModal => {
                // Drops whichever view's commit ref, so a later open cannot inherit a stale one.
                let was_foreign = self.foreign_workspace.take().is_some();
                self.show_diff_modal = false;
                let state = if was_foreign {
                    &mut self.foreign_diff_state
                } else {
                    &mut self.diff_state
                };
                let _ = state.update(diff::DiffMessage::ClearCommitState);
                Task::none()
            }
            // Navigation has explicit before/after-ready handling
            Message::Navigation(_) if !self.ready => Task::none(),
            Message::Navigation(page) => self.navigate_to(page),

            // Everything else before boot → silent no-op
            _ if !self.ready => Task::none(),

            Message::WorkspacePick(name) => self.select_workspace(&name),
            Message::ToastExpired(id) => {
                // An already-expired or unknown id is a safe no-op.
                self.toasts.retain(|t| t.id != id);
                Task::none()
            }
            Message::RuntimeChanged => {
                running::prune_expanded(
                    &mut self.running_expanded,
                    &crate::agent::registry::AGENT_REGISTRY.list(),
                );
                // The tick's Sessions work is only observable while the page is visible.
                if self.page == Page::Sessions {
                    self.sessions_state
                        .update(sessions::SessionsMessage::RuntimeChanged, &self.workspaces)
                        .map(Message::Sessions)
                } else {
                    Task::none()
                }
            }
            Message::Home(msg) => self.home_state.update(msg).map(Message::Home),
            Message::Logs(msg) => self
                .logs_state
                .update(msg, self.log_store.as_ref().expect("ready"))
                .map(Message::Logs),
            Message::Board(msg) => {
                // A ticket's commit diff is intercepted for cross-page navigation.
                if let board::BoardMessage::ViewCommitDiff {
                    ref commit_hash,
                    ref workspace_name,
                } = msg
                {
                    return self.open_ticket_commit_diff(workspace_name, commit_hash.clone());
                }
                // An applied read outcome is when the one start-up width decision is taken.
                let read = match &msg {
                    board::BoardMessage::Refreshed { generation, .. }
                    | board::BoardMessage::RefreshError { generation, .. } => Some(*generation),
                    _ => None,
                };
                let board = self.board_state.update(msg).map(Message::Board);
                if read.is_some_and(|generation| self.board_state.applied_read(generation)) {
                    let width = self.settle_startup_width();
                    return Task::batch([board, width]);
                }
                board
            }
            Message::Sessions(msg) => self
                .sessions_state
                .update(msg, &self.workspaces)
                .map(Message::Sessions),
            Message::Automations(msg) => {
                self.automations_state.update(msg).map(Message::Automations)
            }
            Message::RunningAgents(msg) => self.process_running_message(msg),
            // Auto-close the diff modal on a successful manual commit, keeping working-tree view.
            Message::DiffModal(diff::DiffMessage::CloseModal) => {
                self.show_diff_modal = false;
                Task::none()
            }
            // "Back to working tree" from the foreign view lands on the picked workspace's tree.
            Message::ForeignDiff(diff::DiffMessage::BackToWorkingTree) => {
                self.open_diff_modal(None)
            }
            Message::ForeignDiff(msg) => {
                if self.foreign_workspace.is_none() {
                    return Task::none();
                }
                self.foreign_diff_state
                    .update(msg)
                    .map(Message::ForeignDiff)
            }
            Message::DiffModal(msg) => {
                // A manual commit is a ref-only change the watcher never reports, so refresh the
                // git footer.
                let commit_succeeded = matches!(&msg, diff::DiffMessage::CommitResult(Ok(_)));
                // `Message::DiffModal` belongs to the picked view, `Message::ForeignDiff` to the
                // other, so neither receives the other's messages.
                let diff_task = self.diff_state.update(msg).map(Message::DiffModal);
                if commit_succeeded {
                    Task::batch([
                        diff_task,
                        self.git_state
                            .update(git::GitMessage::RefreshAfterCommit)
                            .map(Message::Git),
                    ])
                } else {
                    diff_task
                }
            }
            Message::Editor(msg) => {
                // The editor's mtime detector routes through GitState's throttled path, so its
                // snapshot arrives as a GitStatusUpdated.
                if matches!(msg, editor::EditorMessage::RequestGitStatusRefresh) {
                    self.git_state
                        .update(git::GitMessage::FileChanged)
                        .map(Message::Git)
                } else {
                    self.editor_state.update(msg).map(Message::Editor)
                }
            }
            Message::Settings(msg) => self.process_settings_message(msg),
            Message::OpenDiffModal(commit_hash) => self.open_diff_modal(commit_hash),
            Message::TicketCommitProjectResolved {
                workspace,
                commit_hash,
                path,
            } => match path {
                Some(path) => self.show_foreign_commit(&workspace, path, commit_hash),
                None => self.push_toast(
                    format!("Project '{workspace}' is unavailable."),
                    ToastKind::Error,
                ),
            },
            Message::Git(msg) => {
                // One overlay at a time: opening the branch modal closes both diff views.
                if matches!(msg, git::GitMessage::OpenModal) {
                    self.show_diff_modal = false;
                    self.foreign_workspace = None;
                }
                let snapshot = matches!(msg, git::GitMessage::WorktreeSnapshot(..));
                let task = self.git_state.update(msg).map(Message::Git);
                // A current-generation worktree snapshot forwards the per-file statuses to the
                // editor, so it runs no `git status` itself.
                if snapshot {
                    if let Some((workspace, statuses)) = self.git_state.take_status_forward() {
                        return Task::batch([
                            task,
                            Task::done(Message::Editor(editor::EditorMessage::GitStatusUpdated {
                                workspace,
                                statuses,
                            })),
                        ]);
                    }
                }
                task
            }
            Message::FocusSearch => match self.page {
                Page::Logs => self
                    .logs_state
                    .update(
                        logs::LogMessage::FocusSearch,
                        self.log_store.as_ref().expect("ready"),
                    )
                    .map(Message::Logs),
                _ => Task::none(),
            },
            // K and L are blocked by a dashboard overlay only; O and I, the Editor's and
            // Automations' only way in, by any dialog.
            Message::OpenLogs => self.open_from_shortcut(Page::Logs, self.overlay_modal_open()),
            Message::OpenSessions => {
                self.open_from_shortcut(Page::Sessions, self.overlay_modal_open())
            }
            Message::OpenEditor => self.open_from_shortcut(Page::Editor, self.dialog_open()),
            Message::OpenAutomations => {
                self.open_from_shortcut(Page::Automations, self.dialog_open())
            }
            Message::EscapePressed => self.process_escape(),
            Message::UpdateBot => {
                // Opens the confirmation modal only; availability comes from the shared cache.
                let availability = crate::self_update::update_availability();
                if availability.available && !availability.in_progress {
                    self.show_update_confirm = true;
                }
                Task::none()
            }
            Message::ConfirmUpdate => {
                self.show_update_confirm = false;
                let availability = crate::self_update::update_availability();
                if !availability.available || availability.in_progress {
                    return Task::none();
                }
                // Claim the update before spawning it, as the `/update` command does: a second
                // attempt must stand down rather than collide inside `execute_update`.
                if !crate::self_update::claim_update_start() {
                    return Task::none();
                }
                self.persist_window_state();
                let toast = self.push_toast("Update started…".to_string(), ToastKind::Success);
                Task::batch([
                    toast,
                    Task::perform(
                        async {
                            match crate::self_update::execute_update(None).await {
                                Ok(()) => Ok("ok".to_string()),
                                Err(e) => {
                                    // Reported as the unattended trigger reports it.
                                    crate::self_update::report_update_failure(&e).await;
                                    Err(format!("❌ Update failed:\n{e:#}"))
                                }
                            }
                        },
                        Message::UpdateResult,
                    ),
                ])
            }
            Message::CancelUpdate => {
                self.show_update_confirm = false;
                Task::none()
            }
            Message::UpdateResult(result) => {
                // `execute_update` calls exit(0) on success, so the Ok case never gets here; on
                // failure it cleared the shared flag.
                if let Err(err) = result {
                    let toast = self.push_toast_msg(&ToastMessage::Error(err));
                    if self.exit_requested_during_update {
                        // A close or quit arrived while the update owned the exit; it failed, so
                        // run the normal checkpoint.
                        self.exit_requested_during_update = false;
                        return Task::batch([toast, self.save_and_exit()]);
                    }
                    return toast;
                }
                Task::none()
            }
            Message::Toggle(kind) => self.toggle_workspace_state(kind),
            Message::ToggleResult(kind, result, ws_name, intended_state) => {
                self.finish_toggle(kind, result, &ws_name, intended_state)
            }
            // One full map reload; the handler re-pushes the workspace-scoped surfaces.
            Message::WorkspacesCdcChanged => self.reload_workspace_map(),
            Message::WorkspacesReloaded {
                workspaces,
                generation,
            } => {
                // Stale-result guard: a slow reload must not overwrite a newer one.
                if generation != self.workspaces_reload_gen {
                    return Task::none();
                }
                self.apply_workspace_reload(Ok(workspaces));

                // Nothing is picked from this map: it can lag the stored choice, which the DB
                // read-back owns.
                if self.selected_workspace_name.is_some() {
                    return self.sync_workspace_surfaces();
                }
                let personal_name =
                    crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
                self.apply_workspace_selection(&personal_name)
            }
            // The event does not say which column changed, so the read-back is the authority.
            Message::UsersCdcChanged => {
                self.active_workspace_gen += 1;
                let generation = self.active_workspace_gen;
                Task::batch([
                    self.refresh_settings_users(),
                    Task::perform(read_active_workspace(), move |name| {
                        Message::ActiveWorkspaceSynced { generation, name }
                    }),
                ])
            }
            Message::ActiveWorkspaceSynced {
                generation,
                name: Some(name),
            } => {
                // Stale reads are dropped; an unchanged value is a no-op.
                if generation != self.active_workspace_gen
                    || self.selected_workspace_name.as_deref() == Some(name.as_str())
                {
                    return Task::none();
                }
                // "No project selected" is not a steady state: a personal answer while the map
                // carries a project is the residue of a failed start-up read.
                if crate::users::is_personal_workspace(&name)
                    && self
                        .workspaces
                        .keys()
                        .any(|ws_name| !crate::users::is_personal_workspace(ws_name))
                {
                    return Task::none();
                }
                // Applied as stored, not resolved against the map: the DB is authoritative. In
                // memory only — writing it back would answer our own CDC event.
                self.apply_workspace_selection(&name)
            }
            // A failed read-back changes nothing: the live selection stands.
            Message::ActiveWorkspaceSynced { name: None, .. } => Task::none(),
            Message::WorkspacesReloadFailed { error, generation } => {
                // Stale-result guard, mirroring the success arm.
                if generation != self.workspaces_reload_gen {
                    return Task::none();
                }
                // Keep the current map (the selection may still resolve) and render the failure
                // where the picker would be.
                self.apply_workspace_reload(Err(error));
                Task::none()
            }
            Message::Nop => Task::none(),
        }
    }

    /// Open the picked workspace's diff modal, closing any board or branch modal first.
    /// `Some(hash)` navigates to that commit, `None` to the working tree.
    fn open_diff_modal(&mut self, commit_hash: Option<String>) -> Task<Message> {
        self.foreign_workspace = None;
        if self.resolved_workspace().is_none() {
            return Task::none();
        }
        let close_board = self
            .board_state
            .update(board::BoardMessage::CloseModal)
            .map(Message::Board);
        self.show_diff_modal = true;
        // CloseModal always returns Task::none(), so discarding the branch modal's is safe.
        let _ = self.git_state.update(git::GitMessage::CloseModal);
        let diff_task = match commit_hash {
            Some(hash) => Task::done(Message::DiffModal(diff::DiffMessage::NavigateToCommit(
                hash,
            ))),
            None => Task::done(Message::DiffModal(diff::DiffMessage::BackToWorkingTree)),
        };
        Task::batch([close_board, diff_task])
    }

    /// Open a sidebar ticket's commit diff against its own project: the picked view, or a read-only
    /// view of another project's commit.
    fn open_ticket_commit_diff(&mut self, workspace: &str, commit_hash: String) -> Task<Message> {
        if self
            .resolved_workspace()
            .is_some_and(|(name, _)| name == workspace)
        {
            return self.open_diff_modal(Some(commit_hash));
        }
        // A click can beat the boot read of the map, so a miss falls back to the store.
        let Some(path) = self
            .workspaces
            .get(workspace)
            .map(|ws| ws.path.clone())
            .filter(|path| !path.is_empty())
        else {
            let (workspace, commit_hash) = (workspace.to_string(), commit_hash);
            let lookup_name = workspace.clone();
            return Task::perform(
                async move {
                    crate::workspace::get_by_name(&lookup_name)
                        .await
                        .ok()
                        .flatten()
                        .map(|ws| ws.path)
                        .filter(|path| !path.is_empty())
                },
                move |path| Message::TicketCommitProjectResolved {
                    workspace,
                    commit_hash,
                    path,
                },
            );
        };
        self.show_foreign_commit(workspace, path, commit_hash)
    }

    /// Show `commit_hash` of `workspace` (at `path`) as the read-only foreign commit view.
    fn show_foreign_commit(
        &mut self,
        workspace: &str,
        path: String,
        commit_hash: String,
    ) -> Task<Message> {
        self.foreign_workspace = Some(workspace.to_string());
        self.show_diff_modal = false;
        let view = self
            .foreign_diff_state
            .update(diff::DiffMessage::CommitInWorkspace {
                path,
                hash: commit_hash,
            });
        // Close any board modal, as `open_diff_modal` does: one overlay at a time.
        let close_board = self
            .board_state
            .update(board::BoardMessage::CloseModal)
            .map(Message::Board);
        Task::batch([close_board, view.map(Message::ForeignDiff)])
    }

    /// Apply a workspace selection in memory and broadcast it, without writing the DB. Only where
    /// nothing supersedes it: the read-back itself, the pre-boot default, a boot pick.
    fn apply_workspace_selection(&mut self, name: &str) -> Task<Message> {
        // Git state is cleared and eagerly refreshed by propagate → set_workspace_path.
        self.selected_workspace_name = Some(name.to_string());
        self.propagate_workspace_selection(name)
    }

    /// Make `name` active, superseding any read-back in flight: a pick, a committed deletion and a
    /// boot pick are newer than any earlier read.
    fn apply_workspace_selection_superseding_read_back(&mut self, name: &str) -> Task<Message> {
        let propagate = self.apply_workspace_selection(name);
        self.active_workspace_gen += 1;
        propagate
    }

    /// The one workspace-switch path, shared by the footer picker and the Settings add form: the
    /// in-memory selection plus the write.
    fn switch_workspace(
        &mut self,
        name: &str,
        feedback: fn(Result<String, String>) -> Message,
    ) -> Task<Message> {
        let activate = self.apply_workspace_selection_superseding_read_back(name);
        let write = self
            .selection_persistable(name)
            .then(|| Self::persist_active_workspace(name.to_string(), feedback));
        Task::batch(std::iter::once(activate).chain(write))
    }

    /// Whether a pick may be written: a managed name only while the map carries it, so the DB gains
    /// no dangling value. A personal space always writes NULL.
    fn selection_persistable(&self, name: &str) -> bool {
        crate::users::is_personal_workspace(name) || self.workspaces.contains_key(name)
    }

    /// Persist `name` as the admin's active workspace. A failure is always logged; `feedback`
    /// decides what the caller hears.
    fn persist_active_workspace(
        name: String,
        feedback: fn(Result<String, String>) -> Message,
    ) -> Task<Message> {
        Task::perform(
            async move {
                users::set_selected_workspace_field(
                    crate::users::ADMIN_USER_NAME.to_string(),
                    name.clone(),
                )
                .await
                .inspect_err(|e| {
                    tracing::warn!(error = %e, "Failed to persist workspace selection");
                })
                .map(|()| name)
            },
            feedback,
        )
    }

    fn select_workspace(&mut self, name: &str) -> Task<Message> {
        self.switch_workspace(name, |_| Message::Nop)
    }

    fn activate_workspace(&mut self, name: &str) -> Task<Message> {
        self.switch_workspace(name, Self::activation_feedback)
    }

    fn activation_feedback(outcome: Result<String, String>) -> Message {
        Message::Settings(settings::SettingsMessage::WorkspaceMsg(
            workspaces::WorkspacesMessage::Toast(Self::activation_toast(outcome)),
        ))
    }

    fn activation_toast(outcome: Result<String, String>) -> ToastMessage {
        match outcome {
            Ok(name) => ToastMessage::SuccessMsg(format!("Active workspace: {name}")),
            Err(e) => ToastMessage::Error(e),
        }
    }

    /// Propagate the selection to Home, then push it to the workspace-scoped surfaces. The ticket
    /// sidebar is deliberately untouched.
    fn propagate_workspace_selection(&mut self, name: &str) -> Task<Message> {
        // Home hears the selection as stored, so the composer's send carries the same choice as the
        // DB.
        let home_task: Task<Message> =
            Task::done(home::HomeMessage::WorkspaceChanged(name.to_string())).map(Message::Home);

        let surfaces = self.sync_workspace_surfaces();
        Task::batch([home_task, surfaces])
    }

    /// Push the resolved workspace to the editor, footer git status and change/diff view, leaving a
    /// page that stops resolving. The editor keeps its tabs and is only pushed a real resolution;
    /// the other two hold derived state and are cleared.
    fn sync_workspace_surfaces(&mut self) -> Task<Message> {
        let resolved = self
            .resolved_workspace()
            .map(|(name, path)| (name.to_string(), path.to_string()));
        // The diff view is an overlay: unresolved, it is closed rather than left open and empty.
        if resolved.is_none() {
            self.show_diff_modal = false;
        }
        let leave = self.leave_unavailable_page();
        if resolved == self.pushed_workspace {
            return leave;
        }
        self.pushed_workspace.clone_from(&resolved);
        let surfaces = if let Some((name, path)) = resolved {
            Task::batch([
                Task::done(editor::EditorMessage::WorkspaceSelected(
                    name.clone(),
                    path.clone(),
                ))
                .map(Message::Editor),
                self.git_state
                    .set_workspace_path(Some(name.clone()), Some(path.clone()))
                    .map(Message::Git),
                Task::done(diff::DiffMessage::WorkspaceSelected(path)).map(Message::DiffModal),
            ])
        } else {
            Task::batch([
                self.git_state
                    .set_workspace_path(None, None)
                    .map(Message::Git),
                Task::done(diff::DiffMessage::WorkspaceUnresolved).map(Message::DiffModal),
            ])
        };
        Task::batch([leave, surfaces])
    }

    /// Return to Home when the current page is one the dashboard no longer offers.
    fn leave_unavailable_page(&mut self) -> Task<Message> {
        if self.page_available(self.page) {
            return Task::none();
        }
        self.navigate_to(Page::Home)
    }

    /// Reload the full workspace map: the applied map re-pushes the workspace-scoped surfaces and
    /// fills in the pre-boot personal default, but never picks the active project itself.
    ///
    /// The read carries its generation because it retries.
    fn reload_workspace_map(&mut self) -> Task<Message> {
        self.workspaces_reload_gen = self.workspaces_reload_gen.wrapping_add(1);
        let generation = self.workspaces_reload_gen;
        Task::perform(load_workspace_map(generation), std::convert::identity)
    }

    /// Apply the boot map read: a failure leaves an empty map beside it and the boot completes.
    fn apply_boot_workspace_map(&mut self, result: Result<HashMap<String, Workspace>, String>) {
        match result {
            Ok(map) => {
                self.workspaces = map;
                self.workspaces_error = None;
            }
            Err(e) => {
                self.workspaces = HashMap::new();
                self.workspaces_error = Some(e);
            }
        }
        self.sync_settings_workspaces_from_map();
    }

    /// Apply a post-ready reload: a failed read keeps the map the selection may still resolve
    /// against.
    fn apply_workspace_reload(&mut self, result: Result<HashMap<String, Workspace>, String>) {
        match result {
            Ok(map) => {
                self.workspaces = map;
                self.workspaces_error = None;
            }
            Err(e) => self.workspaces_error = Some(e),
        }
        self.sync_settings_workspaces_from_map();
    }

    /// Whether a dashboard-level overlay modal is open. Gates the editor's keyboard ownership and
    /// the dashboard's shortcuts; the board ticket modal and `pending_stop` are not overlays here.
    fn overlay_modal_open(&self) -> bool {
        self.provider_picker_open()
            || self.foreign_workspace.is_some()
            || self.show_diff_modal
            || self.show_update_confirm
            || self.git_state.is_modal_open()
    }

    /// Whether the provider picker covers the window.
    fn provider_picker_open(&self) -> bool {
        self.provider_picker.is_some()
    }

    /// Keep the provider picker in step with the configuration, whichever route configured it.
    fn sync_provider_gate(&mut self) -> Task<Message> {
        // A store in flight is about to settle the configuration; reading its rows one by one would
        // close the picker on a half-applied choice.
        if self
            .provider_picker
            .as_ref()
            .is_some_and(provider_picker::State::is_saving)
        {
            return Task::none();
        }
        if crate::config::provider_configured() {
            if self.provider_picker.take().is_some() {
                return home::onboarding_kickoff_task().map(|_| Message::Nop);
            }
            return Task::none();
        }
        if self.provider_picker.is_none() {
            self.provider_picker = Some(provider_picker::State::new());
        }
        Task::none()
    }

    /// The Home page: the chat, and the ticket column beside it while the board has a ticket. The
    /// chat is the row's first child either way — a root that flipped shape would be rebuilt,
    /// losing its scroll position and the composer's draft.
    fn home_page(&self) -> Element<'_, Message> {
        let home_view = self.home_state.view(self.draining).map(Message::Home);
        // Reset session from a right-click on empty space; per-bubble ContextMenus capture the
        // rest.
        let home_view: Element<'_, Message> = ContextMenu::new(
            home_view,
            vec![menus::MenuItem::new(
                "Reset session".into(),
                Message::Home(home::HomeMessage::ClearChat),
            )],
        )
        .into();
        let mut columns =
            row![container(home_view).width(Length::FillPortion(CHAT_COLUMN_PORTION))];
        if !self.board_state.has_nothing_to_show() {
            let sidebar = ticket_sidebar(&self.board_state);
            // The board's two bulk actions; pausing needs a queued ticket.
            let mut menu_items = vec![menus::MenuItem::new(
                "Archive done & cancelled".into(),
                Message::Board(board::BoardMessage::ArchiveAllCompleted),
            )];
            if self.board_state.has_queued_tickets() {
                menu_items.push(menus::MenuItem::new(
                    "Pause all queued tickets".into(),
                    Message::Board(board::BoardMessage::PauseAllQueued),
                ));
            }
            let sidebar: Element<'_, Message> = ContextMenu::new(sidebar, menu_items).into();
            columns =
                columns.push(container(sidebar).width(Length::FillPortion(TICKET_COLUMN_PORTION)));
        }
        columns.into()
    }

    #[expect(clippy::too_many_lines)]
    pub fn view(&self) -> Element<'_, Message> {
        if let Some(err) = &self.boot_error {
            return Self::window_chrome(
                container(
                    column![
                        text("MahBot failed to start")
                            .size(20)
                            .color(theme::STATUS_ERROR),
                        text(err).size(theme::TEXT_14).color(theme::TEXT_SECONDARY),
                    ]
                    .spacing(theme::SPACE_12)
                    .padding(theme::PAGE_PADDING),
                )
                .width(Length::Fill)
                .height(Length::Fill)
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into(),
                true,
            );
        }

        if !self.ready {
            return Self::window_chrome(
                container(
                    column![
                        image(crate::app_icon::widget_image()).width(96).height(96),
                        text("MahBot")
                            .size(theme::TEXT_24)
                            .color(theme::TEXT_PRIMARY),
                        text("Starting…")
                            .size(theme::TEXT_16)
                            .color(theme::TEXT_MUTED),
                    ]
                    .spacing(theme::SPACE_16)
                    .align_x(Alignment::Center),
                )
                .width(Length::Fill)
                .height(Length::Fill)
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into(),
                true,
            );
        }

        if let Some(picker) = &self.provider_picker {
            return Self::window_chrome(picker.view().map(Message::ProviderPicker), false);
        }

        let content: Element<'_, Message> = match self.page {
            Page::Home => {
                let modal = self.board_state.render_modal_overlay().map(Message::Board);
                iced::widget::stack([self.home_page(), modal]).into()
            }
            Page::Logs => self.logs_state.view().map(Message::Logs),
            Page::Sessions => self
                .sessions_state
                .view(&self.workspaces)
                .map(Message::Sessions),
            Page::Automations => self.automations_state.view().map(Message::Automations),
            Page::Editor => self
                .editor_state
                .view(self.overlay_modal_open())
                .map(Message::Editor),
            Page::Settings => self
                .settings_state
                .view(self.workspaces_error.as_deref())
                .map(Message::Settings),
            Page::RunningAgents => running::view(
                &self.workspaces,
                self.pending_stop.as_ref(),
                &self.running_expanded,
                &self.running_jobs,
            ),
        };

        let body: Element<'_, Message> = column![content, self.footer_bar()]
            .width(Length::Fill)
            .height(Length::Fill)
            .into();

        // Keep the Stack widget type stable across toast transitions: a type tag change makes Iced
        // destroy the whole widget tree.
        let overlay: Element<'_, Message> = if self.toasts.is_empty() {
            widgets::empty_stack_placeholder()
        } else {
            let mut toast_col = Column::new()
                .spacing(theme::SPACE_6)
                .align_x(Alignment::Center);
            for toast in &self.toasts {
                let (color, _bg) = match toast.kind {
                    ToastKind::Success => (theme::STATUS_SUCCESS, theme::BG_ELEVATED),
                    ToastKind::Warning => (theme::STATUS_WARNING, theme::BG_ELEVATED),
                    ToastKind::Error => (theme::STATUS_ERROR, theme::BG_ELEVATED),
                };
                let pill = container(text(&toast.message).size(theme::TEXT_12).color(color))
                    .padding([theme::PAD_6, theme::PAD_14])
                    .style(move |_theme: &iced::Theme| container::Style {
                        background: Some(iced::Background::Color(theme::BG_ELEVATED)),
                        border: iced::Border {
                            radius: 20.0.into(),
                            width: 1.0,
                            color: theme::BORDER,
                        },
                        ..container::Style::default()
                    });
                toast_col = toast_col.push(pill);
            }
            container(toast_col)
                .width(Length::Fill)
                .align_x(Alignment::Center)
                .padding(iced::Padding {
                    // Clears the footer bar, which is always there.
                    bottom: FOOTER_HEIGHT + theme::SPACE_2,
                    ..Default::default()
                })
                .align_bottom(Length::Fill)
                .into()
        };

        // The picked workspace's view is the default; a sidebar ticket from another project opens
        // the read-only foreign view.
        let diff_overlay: Element<'_, Message> = if let Some(foreign) = &self.foreign_workspace {
            render_diff_modal(
                &self.foreign_diff_state,
                Some(foreign),
                Message::ForeignDiff,
            )
        } else if self.show_diff_modal {
            render_diff_modal(&self.diff_state, None, Message::DiffModal)
        } else {
            widgets::empty_stack_placeholder()
        };

        let branch_overlay: Element<'_, Message> = if self.git_state.is_modal_open() {
            let dialog = dialog::dialog_shell(self.git_state.view().map(Message::Git), 400.0, 24.0);
            widgets::modal_backdrop(dialog, Message::Git(git::GitMessage::CloseModal), 0.5)
        } else {
            widgets::empty_stack_placeholder()
        };

        let update_overlay: Element<'_, Message> = self.render_update_confirm();

        let mut window =
            iced::widget::stack![body, diff_overlay, branch_overlay, update_overlay, overlay];
        // The corner control is the window's last layer, floating over the page.
        if let Some(corner) = Self::floating_corner_control(self.page) {
            window = window.push(corner);
        }
        window.into()
    }
}

/// Wrap dialog content in a modal overlay: 16px padding, centered at 80% width. The dialog
/// rectangle claims its clicks; the margin dismisses.
fn modal_overlay<'a>(
    inner: impl Into<Element<'a, Message>>,
    on_close: Message,
) -> Element<'a, Message> {
    let dialog = container(inner)
        .height(Length::Fill)
        .padding(theme::PAD_16)
        .style(theme::dialog_container_style);

    let centered = row![
        Space::new().width(Length::FillPortion(1)), // 10% margin
        widgets::dialog_click_guard(dialog.width(Length::FillPortion(8))), // 80% content
        Space::new().width(Length::FillPortion(1)), // 10% margin
    ]
    .width(Length::Fill)
    .height(Length::Fill);

    iced::widget::stack([
        widgets::modal_backdrop_layer(on_close, 0.5),
        centered.into(),
    ])
    .into()
}

/// The diff modal (80% width, full height, centered).
///
/// `foreign_workspace` is `Some(name)` while it shows another project's commit: that view is
/// read-only, so the header names the project.
fn render_diff_modal<'a>(
    diff_state: &'a diff::DiffState,
    foreign_workspace: Option<&'a str>,
    wrap: fn(diff::DiffMessage) -> Message,
) -> Element<'a, Message> {
    let viewing_commit = diff_state.is_viewing_commit();

    // Header: the commit message with its short hash, or "Uncommitted changes" for the working
    // tree.
    let header: Element<'_, Message> = if viewing_commit {
        let msg = diff_state
            .commit_message()
            .unwrap_or("(no commit message)")
            .to_string();
        let hash = diff_state.commit_short_hash().unwrap_or("???????");
        let subject = match foreign_workspace {
            Some(workspace) => format!("{hash} in workspace {workspace}"),
            None => hash.to_string(),
        };
        column![
            widgets::section_heading(msg),
            text(subject)
                .size(theme::TEXT_12)
                .color(theme::TEXT_SECONDARY),
        ]
        .spacing(theme::SPACE_2)
        .padding(iced::Padding {
            bottom: theme::PAD_12,
            ..iced::Padding::ZERO
        })
        .into()
    } else {
        column![
            widgets::section_heading("Uncommitted changes"),
            text("Working tree diff \u{2014} press Escape to close")
                .size(theme::TEXT_11)
                .color(theme::TEXT_SECONDARY),
        ]
        .spacing(theme::SPACE_4)
        .padding(iced::Padding {
            bottom: theme::PAD_12,
            ..iced::Padding::ZERO
        })
        .into()
    };

    let diff_content: Element<'_, diff::DiffMessage> = diff_state.view();
    let inner = column![header, diff_content.map(wrap)].spacing(0);

    modal_overlay(inner, Message::CloseDiffModal)
}

/// Ticket sidebar: every workspace's non-archived tickets, grouped by phase, absent while there is
/// none.
fn ticket_sidebar(board_state: &board::BoardState) -> Element<'_, Message> {
    let search_active = !board_state.search_query.text().is_empty();

    let search_input = widgets::single_line_editor(
        &board_state.search_query.buffer,
        "Search tickets…",
        false,
        Length::Fill,
        Some(iced::widget::Id::new("board_ticket_search")),
        |action| Message::Board(board::BoardMessage::SearchInputChanged(action)),
    );
    let clear_btn = widgets::icon_tooltip_button(
        text("×").size(theme::TEXT_14),
        "clear search",
        Some(Message::Board(board::BoardMessage::SearchCleared)),
        theme::PAD_4,
        theme::button_text,
        tooltip::Position::Top,
    );
    let mut search_row_children: Vec<Element<'_, Message>> = Vec::with_capacity(2);
    search_row_children.push(search_input);
    if search_active {
        search_row_children.push(clear_btn);
    }
    let search_row = Row::with_children(search_row_children)
        .spacing(theme::SPACE_4)
        .padding([0.0, theme::PAD_8])
        .align_y(Alignment::Center);

    let body: Element<'_, Message> = if search_active {
        render_search_results(board_state)
    } else {
        render_normal_ticket_list(board_state)
    };

    let content = column![
        Space::new().height(8),
        search_row,
        Space::new().height(8),
        body,
    ]
    .spacing(0);

    container(content)
        .padding([theme::PAD_8, theme::PAD_4])
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::surface_container_style)
        .into()
}

fn section_hint(label: &str) -> Element<'_, Message> {
    column![
        Space::new().height(8),
        text(label)
            .size(theme::TEXT_12)
            .color(theme::TEXT_SECONDARY),
    ]
    .spacing(theme::SPACE_4)
    .padding(theme::PAD_8)
    .into()
}

fn render_normal_ticket_list(board_state: &board::BoardState) -> Element<'_, Message> {
    // A failed list read must show in the body itself, or "Loading…" renders forever.
    if let Some(err) = board_state.load_state.error() {
        return widgets::error_banner(err);
    }

    let [in_progress, queued, pending, completed] =
        board::BoardState::board_sections(&board_state.tickets);

    let is_empty =
        in_progress.is_empty() && queued.is_empty() && pending.is_empty() && completed.is_empty();

    if !board_state.load_state.has_loaded() {
        section_hint("Loading…")
    } else if is_empty {
        section_hint("No tickets")
    } else {
        let mut groups = Column::new().spacing(theme::SPACE_8);
        if !in_progress.is_empty() {
            groups = groups.push(group_section("In Progress", &in_progress, board_state));
        }
        if !queued.is_empty() {
            groups = groups.push(group_section("Queued", &queued, board_state));
        }
        if !pending.is_empty() {
            groups = groups.push(group_section("Pending", &pending, board_state));
        }
        if !completed.is_empty() {
            groups = groups.push(group_section("Completed", &completed, board_state));
        }
        widgets::vscroll(groups)
    }
}

fn render_search_results(board_state: &board::BoardState) -> Element<'_, Message> {
    // A failed search must not render as "No matching tickets".
    if let Some(err) = board_state.search_error.as_deref() {
        return widgets::error_banner(err);
    }
    if board_state.search_results.is_empty() {
        section_hint("No matching tickets")
    } else {
        let mut cards = Column::new().spacing(theme::SPACE_2);
        for ticket in &board_state.search_results {
            cards = cards.push(board_state.render_ticket_card(ticket).map(Message::Board));
        }
        widgets::vscroll(cards)
    }
}

fn group_section<'a>(
    label: &'static str,
    tickets: &[&'a Ticket],
    board_state: &'a board::BoardState,
) -> Element<'a, Message> {
    let header = text(label)
        .size(theme::TEXT_11)
        .color(theme::TEXT_SECONDARY);

    let mut cards = Column::new().spacing(theme::SPACE_2);
    for ticket in tickets {
        cards = cards.push(board_state.render_ticket_card(ticket).map(Message::Board));
    }

    column![header, Space::new().height(4), cards]
        .spacing(0)
        .into()
}

impl Dashboard {
    pub fn subscription(&self) -> iced::Subscription<Message> {
        // Window events are subscribed from the start, a close request included. Reports that are
        // not a real placement or size are dropped, and `Opened` tells the window's own placement
        // from a move (iced does not replay missed events).
        let always_on = iced::Subscription::batch([
            window::resize_events()
                .map(|(id, size)| Message::WindowEvent(id, window::Event::Resized(size))),
            window::events().filter_map(|(id, event)| match &event {
                window::Event::Moved(_) | window::Event::FileDropped(_) => {
                    Some(Message::WindowEvent(id, event))
                }
                // The window is created after this subscription registers, so its first `Opened`
                // arrives here.
                window::Event::Opened { position, .. } => {
                    Some(Message::WindowOpened(id, *position))
                }
                _ => None,
            }),
            window::close_requests().map(Message::CloseRequested),
            // The platform's quit requests, from the start for the same reason: it can ask before
            // boot has finished.
            iced::Subscription::run(quit_requests_subscription),
            // The stop protocol, from the start: a drain begun during a boot must still reach the
            // window when it ends, and a failed boot leaves no drain-watch.
            iced::Subscription::run(shutdown_subscription),
            // The ways into the window from outside it, from the start: the tray menu's quit and a
            // second launch's request.
            iced::Subscription::run(window_requests_subscription),
        ]);
        if !self.ready {
            return always_on;
        }
        // The picker covers the window: no page's subscription may act on a surface nobody can see.
        if self.provider_picker_open() {
            return iced::Subscription::batch([always_on, provider_gate_tick()]);
        }
        iced::Subscription::batch([
            always_on,
            keyboard::listen().filter_map(|event| {
                let (key, modifiers, physical_key) = parse_key_press(event)?;
                match dashboard_shortcut(&key, modifiers, physical_key)? {
                    DashboardShortcut::Escape => Some(Message::EscapePressed),
                    DashboardShortcut::Search => Some(Message::FocusSearch),
                    DashboardShortcut::Logs => Some(Message::OpenLogs),
                    DashboardShortcut::Sessions => Some(Message::OpenSessions),
                    DashboardShortcut::Editor => Some(Message::OpenEditor),
                    DashboardShortcut::Automations => Some(Message::OpenAutomations),
                }
            }),
            self.logs_state.subscription().map(Message::Logs),
            // The editor's page is workspace-scoped: while nothing is resolved it gets no
            // subscription.
            if self.page_available(Page::Editor) {
                self.editor_state
                    .subscription(self.overlay_modal_open())
                    .map(Message::Editor)
            } else {
                iced::Subscription::none()
            },
            self.home_state.subscription().map(Message::Home),
            // The Automations page and the Settings custom-tools area re-read while shown.
            match self.page {
                Page::Automations => iced::time::every(common::POLLED_LIST_REFRESH_INTERVAL)
                    .map(|_| Message::Automations(automations::AutomationsMessage::Tick)),
                // The dispatched jobs are records, not live registry entries: the page re-reads
                // them on the same clock.
                Page::RunningAgents => iced::time::every(common::POLLED_LIST_REFRESH_INTERVAL)
                    .map(|_| Message::RunningAgents(running::RunningMessage::Tick)),
                Page::Settings => {
                    iced::time::every(common::POLLED_LIST_REFRESH_INTERVAL).map(|_| {
                        Message::Settings(settings::SettingsMessage::CustomToolsMsg(
                            custom_tools::CustomToolsMessage::Tick,
                        ))
                    })
                }
                _ => iced::Subscription::none(),
            },
            // Local git footer refresh, event-driven, when workspace files change.
            iced::Subscription::run(git_file_changes_subscription),
            // Pipeline auto-commits are ref-only changes the watcher misses.
            iced::Subscription::run(git_commit_subscription),
            // The standalone 60s remote-sync tick, which also recovers ref-only changes.
            iced::time::every(git::REMOTE_REFRESH_INTERVAL)
                .map(|_| Message::Git(git::GitMessage::PeriodicSyncTick)),
            // The provider gate: the picker opens while nothing is configured, closes once
            // something is.
            provider_gate_tick(),
            // Board tickets from CDC deltas instead of a 1s full re-poll.
            iced::Subscription::run(board_change_subscription),
            // Workspaces change-stream: a full map reload whenever a row changes (or the stream
            // lags).
            iced::Subscription::run(workspaces_cdc_subscription),
            // Re-list the Settings users on a users/user_channels change (a lag re-lists too).
            iced::Subscription::run(users_cdc_subscription),
            iced::Subscription::run(user_channels_cdc_subscription),
            // Coalesces registry, transcript and voice-status broadcasts into one re-render.
            iced::Subscription::run(runtime_change_subscription),
            // The diff state's own shortcuts and auto-refresh, only while its view is open.
            if self.foreign_workspace.is_some() {
                self.foreign_diff_state
                    .subscription()
                    .map(Message::ForeignDiff)
            } else if self.show_diff_modal {
                self.diff_state.subscription().map(Message::DiffModal)
            } else {
                iced::Subscription::none()
            },
        ])
    }
}

/// Emits [`Message::Shutdown`] when the token fires and [`Message::DrainStarted`] when the drain
/// begins — the token does not fire on the first signal.
fn shutdown_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    iced::stream::channel(1, |mut output: mpsc::Sender<Message>| async move {
        let token = crate::shutdown::shutdown_token();
        // A drain always precedes the token, but the token can fire without a drain on the
        // force-cancel paths.
        tokio::select! {
            () = crate::shutdown::drain_wait() => {
                let _ = output.try_send(Message::DrainStarted);
            }
            () = token.cancelled() => {}
        }
        token.cancelled().await;
        let _ = output.try_send(Message::Shutdown);
    })
}

/// Record `route` as the exit route where the ask has wording of its own; nothing is shown for it.
fn record_exit_route(route: Option<&'static str>) {
    if let Some(route) = route {
        crate::shutdown::record_exit_trigger(route);
    }
}

/// The provider gate's clock: a provider configured elsewhere reaches the window within a second.
const PROVIDER_GATE_INTERVAL: Duration = Duration::from_secs(1);

fn provider_gate_tick() -> iced::Subscription<Message> {
    iced::time::every(PROVIDER_GATE_INTERVAL).map(|_| Message::ProviderCheck)
}

/// The window follows the pointer for the rest of the gesture.
#[cfg(any(target_os = "macos", target_os = "windows"))]
fn drag_window() -> Task<Message> {
    iced::window::latest().and_then(iced::window::drag)
}

/// Turns an ordinary platform quit into [`Message::QuitRequested`], from the quit source's channel.
fn quit_requests_subscription() -> impl futures_util::Stream<Item = Message> {
    use futures_util::SinkExt;
    use iced::futures::channel::mpsc;
    iced::stream::channel(1, |mut output: mpsc::Sender<Message>| async move {
        let Some(mut requests) = crate::shutdown::take_quit_requests() else {
            return;
        };
        while requests.recv().await.is_some() {
            // Backpressure, not a dropped request: the next quit during a drain forces the exit.
            if output.send(Message::QuitRequested).await.is_err() {
                return;
            }
        }
    })
}

/// Turns the ways into the window from outside it into their messages: the tray icon's click and a
/// second launch bring it forward, the tray menu's item exits.
fn window_requests_subscription() -> impl futures_util::Stream<Item = Message> {
    use futures_util::SinkExt;
    use iced::futures::channel::mpsc;
    iced::stream::channel(1, |mut output: mpsc::Sender<Message>| async move {
        let Some(mut requests) = crate::window_requests::take() else {
            return;
        };
        while let Some(request) = requests.recv().await {
            if output
                .send(Message::WindowRequested(request))
                .await
                .is_err()
            {
                return;
            }
        }
    })
}

/// What a freshly created window still needs from its platform: macOS hides the title strip,
/// Windows sets its icons.
#[cfg_attr(not(target_os = "windows"), expect(unused_variables))]
fn window_ready(id: window::Id) -> Task<Message> {
    #[cfg(target_os = "macos")]
    {
        self::app_window::opened()
    }
    #[cfg(target_os = "windows")]
    {
        window::raw_id::<Message>(id).map(Message::WindowHandle)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Task::none()
    }
}

/// Emits [`Message::RuntimeChanged`] (coalesced) when a source the GUI renders directly changes.
fn runtime_change_subscription() -> impl futures_util::Stream<Item = Message> {
    common::coalesced_broadcast_producer(
        128,
        &crate::runtime_events::RUNTIME_EVENTS,
        RUNTIME_REFRESH_COALESCE,
        || Message::RuntimeChanged,
    )
}

/// Emits [`Message::Git`] with [`GitMessage::FileChanged`] when workspace files change.
fn git_file_changes_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    common::broadcast_stream_producer(
        1,
        &git::FILE_CHANGE_TX,
        |output: &mut mpsc::Sender<Message>, event: Option<()>| {
            Box::pin(async move {
                if event.is_some() {
                    let _ = output.try_send(Message::Git(git::GitMessage::FileChanged));
                }
            })
        },
    )
}

/// Emits [`Message::Git`] with [`GitMessage::PipelineCommit`]: a ref-only change the watcher never
/// reports.
fn git_commit_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    common::broadcast_stream_producer(
        1,
        &crate::git::commands::GIT_COMMIT_TX,
        |output: &mut mpsc::Sender<Message>, event: Option<std::path::PathBuf>| {
            Box::pin(async move {
                if let Some(path) = event {
                    let _ = output.try_send(Message::Git(git::GitMessage::PipelineCommit(path)));
                }
            })
        },
    )
}

/// Emits [`BoardMessage::TicketChanged`] CDC deltas, or [`BoardMessage::BoardRefreshNeeded`] after
/// a lag.
fn board_change_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    common::broadcast_stream_producer(
        128,
        crate::db::cdc::ticket_sender_lock(),
        |output: &mut mpsc::Sender<Message>, event: Option<crate::db::cdc::ChangeEvent>| {
            Box::pin(async move {
                // Awaited send: a full or lagged channel triggers a refresh rather than dropping a
                // delta.
                let msg = Message::Board(match event {
                    Some(ev) => board::BoardMessage::TicketChanged(Box::new(ev)),
                    None => board::BoardMessage::BoardRefreshNeeded,
                });
                let _ = futures_util::SinkExt::send(output, msg).await;
            })
        },
    )
}

/// Emits [`Message::WorkspacesCdcChanged`] for a full map reload.
///
/// It opens with one synthetic BASELINE event, so a full read happens at stream start, and the
/// subscription lives only in the post-boot `ready` branch.
fn workspaces_cdc_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    futures_util::stream::once(async { Message::WorkspacesCdcChanged }).chain(
        common::broadcast_stream_producer(
            128,
            crate::db::cdc::workspace_sender_lock(),
            |output: &mut mpsc::Sender<Message>, _event: Option<crate::db::cdc::ChangeEvent>| {
                Box::pin(async move {
                    // Awaited send: a dropped trigger would leave the picker stale until the next
                    // event.
                    let _ =
                        futures_util::SinkExt::send(output, Message::WorkspacesCdcChanged).await;
                })
            },
        ),
    )
}

/// Emits [`Message::UsersCdcChanged`] when a users row changes or the stream lags.
///
/// It opens with one synthetic BASELINE event, like [`workspaces_cdc_subscription`]: a switch
/// written before the first poll would otherwise be missed.
fn users_cdc_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    futures_util::stream::once(async { Message::UsersCdcChanged }).chain(
        common::broadcast_stream_producer(
            128,
            crate::db::cdc::users_sender_lock(),
            |output: &mut mpsc::Sender<Message>, _event: Option<crate::db::cdc::ChangeEvent>| {
                Box::pin(async move {
                    // Awaited send: a dropped trigger would leave the list stale until the next
                    // event.
                    let _ = futures_util::SinkExt::send(output, Message::UsersCdcChanged).await;
                })
            },
        ),
    )
}

/// Emits [`Message::UsersCdcChanged`] when a user_channels row changes or the stream lags.
fn user_channels_cdc_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    common::broadcast_stream_producer(
        128,
        crate::db::cdc::user_channels_sender_lock(),
        |output: &mut mpsc::Sender<Message>, _event: Option<crate::db::cdc::ChangeEvent>| {
            Box::pin(async move {
                // Awaited send: a dropped trigger would leave the list stale until the next event.
                let _ = futures_util::SinkExt::send(output, Message::UsersCdcChanged).await;
            })
        },
    )
}

/// A window action the app performs for itself, the platform's title bar being hidden on macOS and
/// Windows.
#[cfg(any(target_os = "macos", target_os = "windows"))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum WindowAction {
    Drag,
    Close,
}

/// One footer entry: the element it draws and the width it takes; iced measures nothing for us.
struct FooterEntry<'a> {
    width: f32,
    element: Element<'a, Message>,
}

/// The footer's entries at one render, in the order [`footer_plan`] gives them up.
struct FooterParts<'a> {
    /// The entries that are never dropped: Settings, the update entry, and the failure pill.
    head: Vec<FooterEntry<'a>>,
    /// The workspace picker's own width, or `None` when there is no picker.
    picker: Option<f32>,
    /// The pipeline's two switches: kept while space allows.
    toggles: Vec<FooterEntry<'a>>,
    /// The git block: the first to give way.
    git: Option<FooterEntry<'a>>,
    /// The voice status: gives way with the git block.
    voice: Option<FooterEntry<'a>>,
    /// The running-role badges: never dropped.
    agents: Vec<FooterEntry<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FooterPlan {
    /// The workspace picker's control width, shortened only when nothing else is left to give.
    picker: Option<f32>,
    toggles: bool,
    git: bool,
    voice: bool,
}

impl FooterParts<'_> {
    /// The footer's width under `plan`: side padding, the entries it keeps and their spacings.
    fn width(&self, plan: &FooterPlan) -> f32 {
        let mut left: Vec<f32> = self.head.iter().map(|entry| entry.width).collect();
        if let Some(picker) = plan.picker {
            left.push(picker);
        }
        if plan.toggles {
            left.extend(self.toggles.iter().map(|entry| entry.width));
        }
        if plan.git {
            left.extend(self.git.iter().map(|entry| entry.width));
        }
        let voice: f32 = if plan.voice {
            self.voice.iter().map(|entry| entry.width).sum()
        } else {
            0.0
        };
        FOOTER_SIDE_PADDING * 2.0
            + widgets::row_width(left, FOOTER_ENTRY_GAP)
            + voice
            + widgets::row_width(
                self.agents.iter().map(|entry| entry.width),
                FOOTER_AGENT_GAP,
            )
    }
}

/// What the footer draws at `width` px, giving way in order: the git block and voice status, then
/// the pipeline switches, then the picker's own label. The protected entries are never dropped.
fn footer_plan(parts: &FooterParts<'_>, width: f32) -> FooterPlan {
    let mut plan = FooterPlan {
        picker: parts.picker,
        toggles: !parts.toggles.is_empty(),
        git: parts.git.is_some(),
        voice: parts.voice.is_some(),
    };
    if parts.width(&plan) <= width {
        return plan;
    }
    plan.git = false;
    if parts.width(&plan) <= width {
        return plan;
    }
    plan.voice = false;
    if parts.width(&plan) <= width {
        return plan;
    }
    plan.toggles = false;
    if parts.width(&plan) <= width {
        return plan;
    }
    // Nothing else is left to give: the picker takes what the protected entries leave, the gap
    // before it included.
    let rest = parts.width(&FooterPlan {
        picker: Some(0.0),
        ..plan
    });
    let available = (width - rest).max(0.0);
    // The picker never disappears: below its minimum footprint it keeps it and shortens the label.
    plan.picker = plan
        .picker
        .map(|natural| natural.min(available.max(WORKSPACE_PICKER_WIDTH)));
    plan
}

impl Dashboard {
    /// A view with no footer — the splash, a failed boot, the provider picker — with the window's
    /// chrome above it.
    fn window_chrome(view: Element<'_, Message>, draggable: bool) -> Element<'_, Message> {
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            let _ = draggable;
            return view;
        }
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let chrome = column![Self::chrome_window_control(), view];
            if draggable {
                mouse_area(chrome)
                    .on_press(Message::WindowAction(WindowAction::Drag))
                    .into()
            } else {
                chrome.into()
            }
        }
    }

    /// The control floating in the window's top-left corner: the back button on every page but the
    /// chat, the hide control on it.
    #[cfg_attr(
        any(target_os = "macos", target_os = "windows"),
        expect(
            clippy::unnecessary_wraps,
            reason = "the chat has a hide control wherever the platform has one"
        )
    )]
    fn floating_corner_control(page: Page) -> Option<Element<'static, Message>> {
        if page != Page::Home {
            return Some(Self::floating_back_control());
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        return None;
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        Some(Self::floating_window_control())
    }

    /// The window's hide control, over the chat's top-left corner where the title bar is hidden:
    /// the only in-app way to hide the window.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    fn floating_window_control() -> Element<'static, Message> {
        widgets::icon_tooltip_button(
            container(
                lucide::eye_off()
                    .size(theme::TEXT_24)
                    .color(theme::TEXT_SECONDARY),
            )
            .width(Length::Fixed(WINDOW_CONTROL_WIDTH))
            .height(Length::Fixed(WINDOW_CONTROL_HEIGHT))
            .align_x(Alignment::Center)
            .align_y(Alignment::Center),
            "close window",
            Some(Message::WindowAction(WindowAction::Close)),
            iced::Padding::ZERO,
            theme::window_control_button,
            iced::widget::tooltip::Position::Right,
        )
    }

    /// The back button: shaped like the hide control it replaces and pressing what Escape presses,
    /// so a page's own dialog closes first.
    fn floating_back_control() -> Element<'static, Message> {
        widgets::icon_tooltip_button(
            container(
                row![
                    lucide::arrow_left()
                        .size(theme::TEXT_24)
                        .color(theme::TEXT_SECONDARY),
                    lucide::message_circle()
                        .size(theme::TEXT_24)
                        .color(theme::TEXT_SECONDARY),
                ]
                .spacing(theme::SPACE_6)
                .align_y(Alignment::Center),
            )
            .width(Length::Fixed(WINDOW_CONTROL_WIDTH))
            .height(Length::Fixed(WINDOW_CONTROL_HEIGHT))
            .align_x(Alignment::Center)
            .align_y(Alignment::Center),
            "back to chat",
            Some(Message::EscapePressed),
            iced::Padding::ZERO,
            theme::window_control_button,
            iced::widget::tooltip::Position::Right,
        )
    }

    /// The window's chrome with the cross: the app does not run there, so the press quits.
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    fn chrome_window_control() -> Element<'static, Message> {
        container(widgets::icon_tooltip_button(
            lucide::x()
                .size(theme::TEXT_14)
                .color(theme::TEXT_SECONDARY),
            "close window",
            Some(Message::WindowAction(WindowAction::Close)),
            theme::PAD_5,
            theme::button_text,
            tooltip::Position::Right,
        ))
        .padding([WINDOW_CONTROL_PADDING, theme::PAD_2])
        .into()
    }

    fn footer_toggle_entries(&self) -> Vec<FooterEntry<'static>> {
        if self.resolved_workspace().is_none() {
            return Vec::new();
        }
        let maintainer_enabled = self.maintenance_enabled();
        let maintainer = Self::footer_entry(
            theme::role_icon(&Role::Maintainer),
            if maintainer_enabled {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            },
            if maintainer_enabled {
                "stop maintenance"
            } else {
                "start maintenance"
            },
            Some(Message::Toggle(ToggleKind::Maintenance)),
        );
        let paused = self.paused();
        let pause = Self::footer_entry(
            if paused {
                lucide::play::<iced::Theme, iced::Renderer>()
            } else {
                lucide::pause::<iced::Theme, iced::Renderer>()
            },
            if paused {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            },
            if paused {
                "Resume pipeline"
            } else {
                "Pause pipeline"
            },
            Some(Message::Toggle(ToggleKind::Pause)),
        );
        vec![maintainer, pause]
    }

    /// The failure the footer picker shows in place of its dropdown: a failed read with nothing to
    /// pick.
    fn picker_failure<'a>(&'a self, options: &[widgets::PickOption]) -> Option<&'a str> {
        if options.is_empty() {
            self.workspaces_error.as_deref()
        } else {
            None
        }
    }

    /// Footer workspace picker: managed workspaces only, persisted by [`Self::select_workspace`].
    /// Offered even for a single workspace, since this is the only place one is chosen.
    fn render_workspace_picker(
        &self,
        options: &[widgets::PickOption],
        width: f32,
    ) -> Element<'_, Message> {
        // A dangling persisted value renders no highlight; a personal selection the placeholder.
        let selected = self
            .selected_workspace_name
            .as_deref()
            .and_then(|name| options.iter().find(|o| o.value == name).cloned());
        widgets::tooltip_hint(
            pick_list(options.to_vec(), selected, |opt| {
                Message::WorkspacePick(opt.value)
            })
            .placeholder("Select workspace")
            .style(theme::pick_list_style)
            .menu_style(theme::pick_list_menu_style)
            .padding(WORKSPACE_PICKER_PADDING)
            .text_size(WORKSPACE_PICKER_TEXT_SIZE)
            .width(Length::Fixed(width)),
            "Active workspace",
        )
    }

    /// The self-update confirmation modal, or a type-stable placeholder when closed. Its text is
    /// the real sequence: the update runs in the background, work drains, databases are
    /// checkpointed.
    fn render_update_confirm(&self) -> Element<'_, Message> {
        if !self.show_update_confirm {
            // The Stack type stays stable across open/close (see `empty_stack_placeholder`).
            return iced::widget::stack([widgets::empty_stack_placeholder()]).into();
        }
        let mode_desc = match crate::self_update::update_mode() {
            crate::self_update::UpdateMode::Downloaded => {
                "The ready-made file for this system is downloaded in the background \
                 while the system keeps working, and put at the standard location: it \
                 replaces the file this copy runs from when that is already where it \
                 sits, and for a copy running from anywhere else it is placed there \
                 while the file it came from is taken away. Nothing is paused during \
                 it.\n\n\
                 When it is in place, current in-flight work is drained (up to \
                 ~10 min), databases are checkpointed, and the app restarts from \
                 the standard location, automatically resuming work afterwards. \
                 The window closing signals the restart."
            }
            crate::self_update::UpdateMode::SourceTree => {
                "The new version is built from this working tree in the \
                 background while the system keeps working — the build can take \
                 10–60 minutes and nothing is paused during it.\n\n\
                 When the build finishes, current in-flight work is drained \
                 (up to ~10 min), databases are checkpointed, and the app \
                 restarts, automatically resuming work afterwards. The window \
                 closing signals the restart."
            }
        };
        widgets::modal_backdrop(
            dialog::confirm_dialog(
                dialog::dialog_title("Update MahBot?"),
                dialog::dialog_body([mode_desc]),
                [
                    dialog::DialogAction::secondary("Cancel", Message::CancelUpdate),
                    dialog::DialogAction::secondary("Update", Message::ConfirmUpdate),
                ],
            ),
            Message::CancelUpdate,
            0.5,
        )
    }

    fn footer_entry(
        glyph: iced::widget::Text<'static, iced::Theme, iced::Renderer>,
        color: iced::Color,
        label: impl Into<Cow<'static, str>>,
        on_press: Option<Message>,
    ) -> FooterEntry<'static> {
        FooterEntry {
            width: theme::TEXT_24 + theme::PAD_3 * 2.0,
            element: widgets::icon_tooltip_button(
                glyph.size(theme::TEXT_24).color(color),
                label,
                on_press,
                theme::PAD_3,
                theme::button_text,
                tooltip::Position::Top,
            ),
        }
    }

    /// The Settings entry — the page's only way in — accent-coloured while it shows.
    fn footer_settings_entry(&self) -> FooterEntry<'static> {
        let color = if self.page == Page::Settings {
            theme::ACCENT
        } else {
            theme::TEXT_MUTED
        };
        Self::footer_entry(
            lucide::settings::<iced::Theme, iced::Renderer>(),
            color,
            "Settings",
            Some(Message::Navigation(Page::Settings)),
        )
    }

    /// The self-update entry: the refresh glyph, its tooltip and its press, or `None` when no
    /// update is offered; visibility comes from the shared cache, with no platform gate.
    fn footer_update_entry() -> Option<FooterEntry<'static>> {
        let availability = crate::self_update::update_availability();
        // Shown while an update is in flight even if `available` was transiently clobbered, so
        // "Updating…" is never hidden mid-update.
        if !availability.available && !availability.in_progress {
            return None;
        }
        let (color, tooltip, on_press) = if availability.in_progress {
            (theme::TEXT_FAINT, "Updating…".to_string(), None)
        } else {
            let tooltip = match crate::self_update::update_latest() {
                Some(v) => format!("Update MahBot to v{v}"),
                None => "Update MahBot".to_string(),
            };
            (theme::ACCENT, tooltip, Some(Message::UpdateBot))
        };
        Some(Self::footer_entry(
            lucide::refresh_cw::<iced::Theme, iced::Renderer>(),
            color,
            tooltip,
            on_press,
        ))
    }

    fn git_divider_entry() -> FooterEntry<'static> {
        FooterEntry {
            width: 1.0,
            element: rule::vertical(1)
                .style(|_: &iced::Theme| rule::Style {
                    color: theme::TEXT_MUTED,
                    radius: 0.0.into(),
                    fill_mode: rule::FillMode::Padded(8),
                    snap: true,
                })
                .into(),
        }
    }

    fn git_branch_entry(&self) -> Option<FooterEntry<'_>> {
        let b = self.git_state.current_branch()?;
        let truncated = crate::util::truncate(b, 20);
        let label_width = widgets::mono_text_width(truncated.chars().count(), theme::TEXT_16);
        let branch_content = row![
            lucide::git_branch::<iced::Theme, iced::Renderer>()
                .size(theme::TEXT_24)
                .color(theme::ACCENT),
            text(truncated).size(theme::TEXT_16).color(theme::ACCENT),
        ]
        .spacing(theme::SPACE_6)
        .align_y(Alignment::Center);
        Some(FooterEntry {
            width: theme::TEXT_24 + theme::SPACE_6 + label_width + theme::PAD_3 * 2.0,
            element: widgets::icon_tooltip_button(
                branch_content,
                "active branch",
                Some(Message::Git(git::GitMessage::OpenModal)),
                theme::PAD_3,
                theme::button_text,
                tooltip::Position::Top,
            ),
        })
    }

    fn sync_metric_entry(
        icon: iced::widget::text::Text<'_, iced::Theme, iced::Renderer>,
        count: usize,
    ) -> FooterEntry<'_> {
        let digits = count.to_string();
        FooterEntry {
            width: theme::TEXT_16
                + theme::SPACE_2
                + widgets::mono_text_width(digits.chars().count(), theme::TEXT_16),
            element: Row::with_children(vec![
                icon.size(theme::TEXT_16)
                    .color(theme::TEXT_SECONDARY)
                    .into(),
                text(digits)
                    .size(theme::TEXT_16)
                    .color(theme::TEXT_SECONDARY)
                    .into(),
            ])
            .spacing(theme::SPACE_2)
            .align_y(Alignment::Center)
            .into(),
        }
    }

    /// The git sync control: the commits a push would carry (destination in the tooltip) and the
    /// commits a pull would take.
    ///
    /// Shown whenever there is anything to push or pull, and whenever no remote can take the
    /// branch.
    fn git_sync_entry(&self) -> Option<FooterEntry<'_>> {
        let state = self.git_state.remote_state()?;
        if !state.has_sync_work() {
            return None;
        }
        let publish = matches!(
            &state.push,
            GitPushDestination::Target(target) if target.publishes()
        );
        let parts = Self::git_sync_parts(state, publish);
        Some(FooterEntry {
            width: widgets::row_width(parts.iter().map(|entry| entry.width), theme::SPACE_2)
                + theme::PAD_3 * 2.0,
            element: widgets::icon_tooltip_button(
                Row::with_children(
                    parts
                        .into_iter()
                        .map(|entry| entry.element)
                        .collect::<Vec<_>>(),
                )
                .spacing(theme::SPACE_2)
                .align_y(Alignment::Center),
                Self::git_sync_tooltip(state, publish),
                if self.git_state.is_syncing() {
                    None
                } else {
                    Some(Message::Git(git::GitMessage::Sync))
                },
                theme::PAD_3,
                theme::button_text,
                tooltip::Position::Top,
            ),
        })
    }

    fn git_sync_parts(state: &GitRemoteState, publish: bool) -> Vec<FooterEntry<'_>> {
        let mut parts: Vec<FooterEntry<'_>> = Vec::new();
        match &state.push {
            GitPushDestination::Target(target) if target.commits > 0 => {
                let icon = if publish {
                    lucide::git_branch_plus::<iced::Theme, iced::Renderer>()
                } else {
                    lucide::arrow_up::<iced::Theme, iced::Renderer>()
                };
                parts.push(Self::sync_metric_entry(icon, target.commits));
            }
            GitPushDestination::Nowhere { .. } => {
                parts.push(FooterEntry {
                    width: theme::TEXT_16,
                    element: lucide::triangle_alert::<iced::Theme, iced::Renderer>()
                        .size(theme::TEXT_16)
                        .color(theme::STATUS_WARNING)
                        .into(),
                });
                parts.push(FooterEntry {
                    width: widgets::mono_text_width("nowhere to push".len(), theme::TEXT_16),
                    element: text("nowhere to push")
                        .size(theme::TEXT_16)
                        .color(theme::TEXT_SECONDARY)
                        .into(),
                });
            }
            GitPushDestination::Target(_) => {}
        }
        // The spacer separates the push count from the pull count; with nothing to push it must not
        // lead.
        if state.behind > 0 && !publish {
            if !parts.is_empty() {
                parts.push(FooterEntry {
                    width: theme::SPACE_8,
                    element: Space::new().width(theme::SPACE_8).into(),
                });
            }
            parts.push(Self::sync_metric_entry(
                lucide::arrow_down::<iced::Theme, iced::Renderer>(),
                state.behind,
            ));
        }
        parts
    }

    fn git_sync_tooltip(state: &GitRemoteState, publish: bool) -> String {
        match &state.push {
            GitPushDestination::Target(target) => {
                if publish {
                    format!(
                        "Publish a new branch to {} ({} commits): it has no such branch yet, \
                         so nothing is pulled",
                        target.remote, target.commits
                    )
                } else if let DestinationProbe::Unknown { failure } = &target.probe {
                    // Reaching the remote and being told no is not the same as not reaching it.
                    let why = failure.as_ref().map_or_else(
                        || "it was not asked just now".to_string(),
                        GitFailure::short,
                    );
                    format!(
                        "Push {} commits to {} \u{2014} whether it already carries this branch \
                         is unknown: {why}",
                        target.commits, target.remote
                    )
                } else if target.commits == 0 {
                    format!(
                        "Pull {} from its upstream; nothing to push to {}",
                        state.behind, target.remote
                    )
                } else if state.behind == 0 {
                    format!("Push {} to {}", target.commits, target.remote)
                } else {
                    format!(
                        "Push {} to {} and pull {} from its upstream",
                        target.commits, target.remote, state.behind
                    )
                }
            }
            GitPushDestination::Nowhere { reason } => {
                let why = git::nowhere_message(reason);
                if state.behind > 0 {
                    format!("{why}. Pull {} from its upstream", state.behind)
                } else {
                    why
                }
            }
        }
    }

    fn git_diff_stats_entry(&self) -> Option<FooterEntry<'_>> {
        let stats = self.git_state.diff_stats()?;
        let tooltip_text: Cow<'static, str> = stats.omitted_note().map_or_else(
            || Cow::Borrowed("uncommitted changes"),
            |note| Cow::Owned(format!("uncommitted changes \u{2014} {note}")),
        );
        let (content, content_width) = widgets::git_footer_stats::<Message>(
            stats.added,
            stats.removed,
            stats.huge_binary_file_count,
            stats.omitted_file_count,
            GIT_STATS_TEXT_SIZE,
        )?;
        Some(FooterEntry {
            width: content_width + theme::PAD_3 * 2.0,
            element: widgets::icon_tooltip_button(
                content,
                tooltip_text,
                Some(Message::OpenDiffModal(None)),
                theme::PAD_3,
                theme::button_text,
                tooltip::Position::Top,
            ),
        })
    }

    /// The git block: divider, branch, sync, diff stats. `None` while nothing is resolved.
    fn footer_git_entry(&self) -> Option<FooterEntry<'_>> {
        if !self.git_state.has_filesystem_path() {
            return None;
        }
        let mut entries: Vec<FooterEntry<'_>> = vec![Self::git_divider_entry()];
        entries.extend(self.git_branch_entry());
        entries.extend(self.git_sync_entry());
        entries.extend(self.git_diff_stats_entry());
        Some(FooterEntry {
            width: widgets::row_width(entries.iter().map(|entry| entry.width), theme::SPACE_6),
            element: Row::with_children(
                entries
                    .into_iter()
                    .map(|entry| entry.element)
                    .collect::<Vec<_>>(),
            )
            .spacing(theme::SPACE_6)
            .align_y(Alignment::Center)
            .into(),
        })
    }

    fn running_roles() -> Vec<(Role, usize)> {
        let handles = crate::agent::registry::AGENT_REGISTRY.list();
        let mut counts: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        for h in &handles {
            *counts.entry(h.role.as_str()).or_insert(0) += 1;
        }
        counts
            .into_iter()
            .map(|(role, count)| (role.parse().unwrap_or(Role::Engineer), count))
            .collect()
    }

    /// One role's badge: its icon in its badge colour, `×N` once more than one agent runs, and its
    /// width.
    fn running_role_indicator(role: Role, count: usize) -> FooterEntry<'static> {
        let (color, _bg) = theme::role_badge_color_for(&role);
        let icon = theme::role_icon(&role).size(theme::TEXT_24).color(color);
        let (content, width): (Element<'static, Message>, f32) = if count > 1 {
            let count_label = format!("×{count}");
            let width = theme::TEXT_24
                + theme::SPACE_3
                + widgets::mono_text_width(count_label.chars().count(), theme::TEXT_14);
            (
                row![icon, text(count_label).size(theme::TEXT_14).color(color)]
                    .spacing(theme::SPACE_3)
                    .align_y(Alignment::Center)
                    .into(),
                width,
            )
        } else {
            (icon.into(), theme::TEXT_24)
        };
        FooterEntry {
            width: width + theme::PAD_3 * 2.0,
            element: widgets::icon_tooltip_button(
                container(content).padding([0.0, theme::PAD_3]),
                role.display_label(),
                Some(Message::Navigation(Page::RunningAgents)),
                0,
                theme::button_text,
                tooltip::Position::Top,
            ),
        }
    }

    fn footer_agent_entries() -> Vec<FooterEntry<'static>> {
        Self::running_roles()
            .into_iter()
            .map(|(role, count)| Self::running_role_indicator(role, count))
            .collect()
    }

    /// The wording for a [`VoiceStatus`], drawn without the glyph. `None` for a plain voice-off;
    /// [`VoiceStatus::ReenrollRequired`] keeps its label because it names the action to take.
    fn voice_status_label(status: &VoiceStatus) -> Option<String> {
        Some(match status {
            VoiceStatus::Disabled => return None,
            VoiceStatus::Listening => "Listening".into(),
            VoiceStatus::LoadingModels => "Loading…".into(),
            VoiceStatus::ModelError => "⚠ Model error".into(),
            VoiceStatus::RecordingWakeWord | VoiceStatus::RecordingButton => "Recording…".into(),
            VoiceStatus::Transcribing => "Transcribing…".into(),
            VoiceStatus::MicPermissionDenied => "No mic access".into(),
            VoiceStatus::MicDisconnected => "Mic disconnected".into(),
            VoiceStatus::Enrolling { sample, total, .. } => format!("Enrolling {sample}/{total}"),
            VoiceStatus::ListeningDuringEnrollment { sample, total } => {
                format!("Listen… {sample}/{total}")
            }
            VoiceStatus::WaitingForSilenceDuringEnrollment { sample, total } => {
                format!("Wait… {sample}/{total}")
            }
            VoiceStatus::EnrollingNegatives {
                accumulated_secs,
                target_secs,
                ..
            } => format!("Collecting negatives {accumulated_secs}s/{target_secs}s"),
            VoiceStatus::Enrolled => "✅ Enrolled".into(),
            VoiceStatus::ReenrollRequired => "Enrol again".into(),
            VoiceStatus::Error(msg) => format!("Error: {msg}"),
        })
    }

    /// The footer's compact voice status: the glyph and its wording, `None` when nothing to report.
    fn footer_voice_entry() -> Option<FooterEntry<'static>> {
        let status = crate::audio::voice::get_status();
        let label = Self::voice_status_label(&status)?;
        // A label can carry a glyph the mono advance does not predict (the ✅ of an enrolled
        // listener), so the measurement carries one text size of slack.
        let label_width =
            widgets::mono_text_width(label.chars().count(), theme::TEXT_12) + theme::TEXT_12;
        Some(FooterEntry {
            width: theme::PAD_12 * 2.0 + theme::TEXT_12 + theme::SPACE_3 + label_width,
            element: footer_status_label(label, Some(Self::voice_status_icon(&status))),
        })
    }

    fn voice_status_icon(
        status: &VoiceStatus,
    ) -> iced::widget::text::Text<'static, iced::Theme, iced::Renderer> {
        if matches!(status, VoiceStatus::Transcribing) {
            lucide::pen_line::<iced::Theme, iced::Renderer>()
        } else {
            lucide::ear::<iced::Theme, iced::Renderer>()
        }
    }

    fn footer_parts(&self, options: &[widgets::PickOption]) -> FooterParts<'_> {
        let mut head = vec![self.footer_settings_entry()];
        if let Some(update) = Self::footer_update_entry() {
            head.push(update);
        }
        let picker = match self.picker_failure(options) {
            Some(err) => {
                head.push(Self::footer_failure_pill(err));
                None
            }
            None => (!options.is_empty()).then(|| workspace_picker_width(options)),
        };
        FooterParts {
            head,
            picker,
            toggles: self.footer_toggle_entries(),
            git: self.footer_git_entry(),
            voice: Self::footer_voice_entry(),
            agents: Self::footer_agent_entries(),
        }
    }

    /// The workspace picker's footer stand-in when its read failed: a pill that never shortens.
    fn footer_failure_pill(err: &str) -> FooterEntry<'_> {
        FooterEntry {
            width: WORKSPACE_PICKER_WIDTH,
            element: widgets::tooltip_hint(
                container(
                    text("Workspaces unavailable")
                        .size(theme::TEXT_14)
                        .color(theme::STATUS_ERROR),
                )
                .width(Length::Fixed(WORKSPACE_PICKER_WIDTH))
                .padding(WORKSPACE_PICKER_PADDING)
                .style(theme::pill_style(theme::STATUS_ERROR.scale_alpha(0.08))),
                err,
            ),
        }
    }

    /// The footer bar: shown with the chat and with every page, and the window's drag surface.
    fn footer_bar(&self) -> Element<'_, Message> {
        let footer = iced::widget::responsive(move |size| self.footer_view(size.width))
            .height(Length::Fixed(FOOTER_HEIGHT));
        // The bar's own empty space drags the window: a press one of its entries claims never
        // reaches the area.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        return mouse_area(footer)
            .on_press(Message::WindowAction(WindowAction::Drag))
            .into();
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        footer.into()
    }

    /// The footer at `width` px: Settings and the update entry, the picker, the two switches, the
    /// git block, the voice status, the indicators.
    fn footer_view(&self, width: f32) -> Element<'_, Message> {
        let options = managed_workspace_options(&self.workspaces);
        let parts = self.footer_parts(&options);
        let plan = footer_plan(&parts, width);

        let mut left: Vec<Element<'_, Message>> =
            parts.head.into_iter().map(|entry| entry.element).collect();
        if let Some(picker) = plan.picker {
            left.push(self.render_workspace_picker(&options, picker));
        }
        if plan.toggles {
            left.extend(parts.toggles.into_iter().map(|entry| entry.element));
        }
        if plan.git {
            left.extend(parts.git.into_iter().map(|entry| entry.element));
        }
        // The voice status sits beside the left row: it carries its own side padding.
        let voice: Element<'_, Message> = match parts.voice {
            Some(entry) if plan.voice => entry.element,
            _ => Space::new().width(0).into(),
        };
        let agents: Element<'_, Message> = Row::with_children(
            parts
                .agents
                .into_iter()
                .map(|entry| entry.element)
                .collect::<Vec<_>>(),
        )
        .spacing(FOOTER_AGENT_GAP)
        .align_y(Alignment::Center)
        .into();

        let footer_row = row![
            Row::with_children(left)
                .spacing(FOOTER_ENTRY_GAP)
                .align_y(Alignment::Center),
            voice,
            Space::new().width(Length::Fill),
            agents
        ]
        .align_y(Alignment::Center)
        .padding([theme::PAD_3, FOOTER_SIDE_PADDING]);

        container(footer_row)
            .align_y(Alignment::Center)
            .height(Length::Fixed(FOOTER_HEIGHT))
            .width(Length::Fill)
            .style(theme::surface_container_style)
            .into()
    }
}

fn footer_status_label(
    label: String,
    icon: Option<iced::widget::text::Text<'static, iced::Theme, iced::Renderer>>,
) -> Element<'static, Message> {
    let label = text(label)
        .size(theme::TEXT_12)
        .color(theme::TEXT_SECONDARY);
    let content: Element<'static, Message> = match icon {
        Some(icon) => Row::with_children(vec![
            icon.size(theme::TEXT_12)
                .color(theme::TEXT_SECONDARY)
                .into(),
            label.into(),
        ])
        .spacing(theme::SPACE_3)
        .align_y(Alignment::Center)
        .into(),
        None => label.into(),
    };
    container(content).padding([0.0, theme::PAD_12]).into()
}

#[derive(serde::Deserialize)]
pub struct WindowState {
    pub width: f32,
    pub height: f32,
    pub x: i32,
    pub y: i32,
    /// Whether a geometry was actually read from the state file: a saved one opens as saved, where
    /// it still lands on a monitor.
    #[serde(skip)]
    restored: bool,
}

impl WindowState {
    #[expect(clippy::cast_precision_loss)]
    const fn origin(&self) -> iced::Point {
        iced::Point::new(self.x as f32, self.y as f32)
    }

    /// Whether the state file's position is the value a window has before any was reported, which
    /// is no placement.
    const fn is_fresh_origin(&self) -> bool {
        self.x == -1 && self.y == -1
    }

    /// The origin the window opens at: the saved one when it lies on a monitor that exists now.
    fn opening_origin(&self, desktop: &screen::Desktop) -> iced::Point {
        if !self.restored || self.is_fresh_origin() || desktop.contains(self.origin()) {
            return self.origin();
        }
        desktop.fallback_origin().unwrap_or_else(|| self.origin())
    }

    #[must_use]
    pub fn position(&self, desktop: &screen::Desktop) -> iced::window::Position {
        iced::window::Position::Specific(self.opening_origin(desktop))
    }

    /// Whether the state file holds a size the owner left: a window minimized before it quit was
    /// saved at 0×0.
    const fn has_saved_size(&self) -> bool {
        self.restored && self.width > 0.0 && self.height > 0.0
    }

    /// The size the window opens at: a saved geometry as saved, a fresh one without the ticket
    /// column's share, so the chat's line length is the one it has beside the column.
    #[must_use]
    pub fn opening_size(&self, work_area: Option<iced::Size>) -> iced::Size {
        if self.has_saved_size() {
            return iced::Size::new(self.width, self.height);
        }
        let full = fresh_size(work_area);
        iced::Size::new(
            (full.width - ticket_column_share(full.width)).max(MIN_WINDOW_WIDTH),
            full.height,
        )
    }
}

/// The window's default size in px, sized for Home with its ticket column beside the chat.
const DEFAULT_WINDOW_WIDTH: f32 = 1200.0;
const DEFAULT_WINDOW_HEIGHT: f32 = 760.0;

/// The share of the work area a fresh window may take on either side; the minimum wins over it.
const WORK_AREA_SHARE: f32 = 0.8;

/// The window's minimum size, shared with the platform settings.
pub const MIN_WINDOW_WIDTH: f32 = 800.0;
pub const MIN_WINDOW_HEIGHT: f32 = 500.0;

/// The fresh window's size with its ticket column: the default, capped to [`WORK_AREA_SHARE`] per
/// side.
#[must_use]
fn fresh_size(work_area: Option<iced::Size>) -> iced::Size {
    let (width, height) = work_area.map_or((DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT), |area| {
        (
            DEFAULT_WINDOW_WIDTH.min(area.width * WORK_AREA_SHARE),
            DEFAULT_WINDOW_HEIGHT.min(area.height * WORK_AREA_SHARE),
        )
    });
    iced::Size::new(width.max(MIN_WINDOW_WIDTH), height.max(MIN_WINDOW_HEIGHT))
}

/// The width the ticket column takes of a window `width` px wide: its portion of the content area.
#[must_use]
fn ticket_column_share(width: f32) -> f32 {
    width * f32::from(TICKET_COLUMN_PORTION)
        / f32::from(CHAT_COLUMN_PORTION + TICKET_COLUMN_PORTION)
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            width: DEFAULT_WINDOW_WIDTH,
            height: DEFAULT_WINDOW_HEIGHT,
            x: -1,
            y: -1,
            restored: false,
        }
    }
}

const WINDOW_STATE_FILE: &str = "window-state.json";

#[must_use]
pub fn read_window_state() -> WindowState {
    let Ok(dir) = crate::config::default_config_dir() else {
        return WindowState::default();
    };
    std::fs::read_to_string(dir.join(WINDOW_STATE_FILE))
        .ok()
        .and_then(|json| serde_json::from_str::<WindowState>(&json).ok())
        .map(|state| WindowState {
            restored: true,
            ..state
        })
        .unwrap_or_default()
}

#[expect(clippy::cast_possible_truncation)]
fn save_window_state(pos: iced::Point, size: iced::Size) {
    let state = serde_json::json!({
        "width": size.width,
        "height": size.height,
        "x": pos.x as i32,
        "y": pos.y as i32,
    });
    if let Ok(dir) = crate::config::default_config_dir() {
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::fs::write(dir.join(WINDOW_STATE_FILE), state.to_string());
    }
}

/// How long after a look at the monitor list another rejected report waits.
const MONITOR_REREAD: Duration = Duration::from_secs(1);

/// Whether two reported origins are the same spot: the platform rounds to whole device pixels, so
/// its own echo can differ by less than one.
fn same_spot(a: iced::Point, b: iced::Point) -> bool {
    (a.x - b.x).abs() < 1.0 && (a.y - b.y).abs() < 1.0
}

/// Reload the full workspace map. A transient read failure is retried once; if that fails too,
/// [`Message::WorkspacesReloadFailed`] keeps the map.
async fn load_workspace_map(generation: u64) -> Message {
    // A transient read failure: retry once after a short delay, then report it and keep the map.
    let mut attempt = 0;
    let workspaces = loop {
        match read_workspace_map().await {
            Ok(map) => break map,
            Err(e) => {
                tracing::warn!(error = %e, attempt = attempt + 1, "Failed to load workspaces");
                if attempt == 0 {
                    attempt += 1;
                    tokio::time::sleep(Duration::from_secs(1)).await;
                } else {
                    return Message::WorkspacesReloadFailed {
                        error: e.to_string(),
                        generation,
                    };
                }
            }
        }
    };
    Message::WorkspacesReloaded {
        workspaces,
        generation,
    }
}

async fn read_workspace_map() -> anyhow::Result<HashMap<String, Workspace>> {
    let list = crate::workspace::store().list().await?;
    Ok(list.into_iter().map(|ws| (ws.name.clone(), ws)).collect())
}

/// Resolve the boot selection against a freshly loaded map: the stored name when it is an existing
/// project, otherwise [`crate::users::fallback_workspace_name`]'s pick, otherwise the personal
/// name. A `None` `prev_selection` is a failed read: it resolves like any unusable value, since
/// the boot must complete.
#[must_use]
fn resolve_workspace_selection(
    map: &HashMap<String, Workspace>,
    prev_selection: Option<&str>,
    personal_name: &str,
) -> String {
    prev_selection
        .filter(|name| map.contains_key(*name) && !crate::users::is_personal_workspace(name))
        .map(str::to_string)
        .or_else(|| {
            crate::users::fallback_workspace_name(map.keys().map(String::as_str))
                .map(str::to_string)
        })
        .unwrap_or_else(|| personal_name.to_string())
}

/// Load the full map during boot and resolve the active project from the DB
/// (`users.selected_workspace`): an empty or dangling selection lands on a project when one
/// exists, the personal name only when none does. `remember` says whether the pick is written
/// back.
async fn load_workspace_options(generation: u64) -> Message {
    let user = crate::users::ADMIN_USER_NAME;
    // `None` — the read failed.
    let stored = crate::users::resolve_selected_workspace_name(user).await;
    let personal_name = crate::users::personal_workspace_name(user);
    let (workspaces, restored, remember) = match read_workspace_map().await {
        Ok(map) => {
            let restored = resolve_workspace_selection(&map, stored.as_deref(), &personal_name);
            let remember = stored.as_deref().is_some_and(|stored| stored != restored);
            (Ok(map), restored, remember)
        }
        Err(e) => {
            tracing::warn!(error = %e, "Failed to load workspaces during boot");
            // A failed read leaves no project to land on.
            (Err(e.to_string()), personal_name, false)
        }
    };
    Message::BootWorkspaces {
        workspaces,
        restored_name: restored,
        remember,
        generation,
    }
}

/// Read the admin's stored active workspace back from the DB (NULL/personal yields the canonical
/// `personal:{user}`). `None` — the read failed.
async fn read_active_workspace() -> Option<String> {
    crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME).await
}

/// The footer picker's floor width, and the whole width of the failure pill.
const WORKSPACE_PICKER_WIDTH: f32 = 140.0;

/// The footer picker's text size, pinned because the width is measured at it.
const WORKSPACE_PICKER_TEXT_SIZE: f32 = theme::TEXT_16;

/// The footer picker's padding; the width is measured against the horizontal rung.
const WORKSPACE_PICKER_PADDING: [f32; 2] = [theme::PAD_4, theme::PAD_8];

/// The width the footer picker takes for `options`: the widest name decides it, so the selected
/// name neither wraps nor spills.
#[must_use]
fn workspace_picker_width(options: &[widgets::PickOption]) -> f32 {
    let widest = options
        .iter()
        .map(|option| option.label.chars().count())
        .max()
        .unwrap_or(0);
    let label = widgets::mono_text_width(widest, WORKSPACE_PICKER_TEXT_SIZE);
    let handle_and_padding = WORKSPACE_PICKER_TEXT_SIZE + WORKSPACE_PICKER_PADDING[1] * 2.0;
    (label + handle_and_padding).max(WORKSPACE_PICKER_WIDTH)
}

/// The footer picker's options from the managed-workspace map, sorted by name.
#[must_use]
fn managed_workspace_options(map: &HashMap<String, Workspace>) -> Vec<widgets::PickOption> {
    let mut values: Vec<&Workspace> = map
        .values()
        .filter(|ws| !crate::users::is_personal_workspace(&ws.name))
        .collect();
    values.sort_by(|a, b| a.name.cmp(&b.name));
    values
        .into_iter()
        .map(|ws| widgets::PickOption {
            value: ws.name.clone(),
            label: ws.display_name(),
        })
        .collect()
}

/// Reveal a path in the platform's file manager: Finder, Explorer, or the containing folder on
/// Linux. The launchers' outcome is never trusted.
fn reveal_in_file_manager(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open Finder: {e}"))?;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = std::process::Command::new("explorer");
        cmd.arg("/select,").arg(path);
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
        cmd.spawn()
            .map_err(|e| format!("Could not open Explorer: {e}"))?;
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let parent = path
            .parent()
            .ok_or_else(|| format!("No containing folder: {}", path.display()))?;
        std::process::Command::new("xdg-open")
            .arg(parent)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open the file manager: {e}"))?;
    }

    Ok(())
}

/// Open an address with the platform's own handler. The address is handed over as data, never as a
/// command line.
fn open_url(url: &str) {
    #[cfg(target_os = "windows")]
    shell_open(url);

    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open")
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();

    #[cfg(target_os = "linux")]
    let _ = std::process::Command::new("xdg-open")
        .arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();

    // No other target has a handler to reach; this keeps `url` used there.
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let _ = url;
}

/// Hand an address to the Windows shell as a *data* argument.
///
/// `ShellExecuteExW` takes it whole in `lpFile`, with `lpParameters` and `lpVerb` NULL, so `&`,
/// `^`, `%`, `"`, `?`, `|` or a space in it is data, never a command, and without
/// `SEE_MASK_DOENVSUBST` `%NAME%` is not expanded. The launch runs on a detached thread: `open_url`
/// must not block.
#[cfg(target_os = "windows")]
fn shell_open(address: &str) {
    if address.trim().is_empty() {
        return;
    }
    let address = address.to_owned();
    // The NUL-terminated UTF-16 spelling the Win32 API takes; an interior NUL would end the string.
    let mut wide: Vec<u16> = address.encode_utf16().collect();
    wide.push(0);
    let spawned = std::thread::Builder::new()
        .name("shell-open".to_owned())
        .spawn(move || {
            if let Some(code) = shell_execute_address(&wide) {
                tracing::warn!(%address, code, "ShellExecuteExW did not open the address");
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "Failed to spawn the thread that opens an address");
    }
}

/// One `ShellExecuteExW` call for the NUL-terminated UTF-16 `address`, on a thread whose COM
/// apartment was just initialised. Returns the `GetLastError` code when the shell did not open it.
/// `SEE_MASK_NOASYNC` is required of a caller without a message loop.
#[cfg(target_os = "windows")]
fn shell_execute_address(address: &[u16]) -> Option<u32> {
    use windows_sys::Win32::Foundation::{FALSE, GetLastError};
    use windows_sys::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
    };
    use windows_sys::Win32::UI::Shell::{SEE_MASK_NOASYNC, SHELLEXECUTEINFOW, ShellExecuteExW};
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    // `CoInitializeEx` takes the flags as an unsigned word, while `windows-sys` types them as the
    // signed `COINIT` alias.
    let coinit = u32::try_from(COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)
        .expect("COINIT flags are small positives");
    // SAFETY: `pv_reserved` is required to be null, and the apartment is the one the API documents.
    let apartment = unsafe { CoInitializeEx(std::ptr::null(), coinit) };
    // SAFETY: all-zero is this struct's "nothing optional set" form. `cbSize`, `fMask`, `lpVerb`,
    // `lpFile`, `lpParameters` and `nShow` are written below; the rest are outputs or optional
    // inputs whose NULL/zero means "not set".
    let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
    info.cbSize = u32::try_from(std::mem::size_of::<SHELLEXECUTEINFOW>())
        .expect("shell execute info fits in u32");
    info.fMask = SEE_MASK_NOASYNC;
    info.lpVerb = std::ptr::null();
    info.lpFile = address.as_ptr();
    info.lpParameters = std::ptr::null();
    info.nShow = SW_SHOWNORMAL;
    // SAFETY: `info` is fully initialised and its `lpFile` borrows `address`, which outlives the
    // call.
    let failed = unsafe { ShellExecuteExW(&raw mut info) } == FALSE;
    // SAFETY: `GetLastError` takes no arguments, and it is read before any other call can overwrite
    // it.
    let code = failed.then(|| unsafe { GetLastError() });
    if apartment >= 0 {
        // SAFETY: pairs with the successful `CoInitializeEx` above, on the same thread.
        unsafe { CoUninitialize() };
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::board::TicketPhase;
    use crate::util::test::TicketFixture;

    fn ws_at(name: &str, path: &str) -> Workspace {
        Workspace {
            name: name.to_string(),
            path: path.to_string(),
            ..Default::default()
        }
    }

    fn ws_map(names: &str) -> HashMap<String, Workspace> {
        let mut map = HashMap::new();
        for name in names.split(',').filter(|name| !name.is_empty()) {
            map.insert(name.to_string(), ws_at(name, &format!("/p/{name}")));
        }
        map
    }

    /// A ready dashboard, so the post-ready handlers run instead of the `!ready` guard.
    fn ready_dashboard() -> Dashboard {
        let mut dash = Dashboard::loading(&WindowState::default(), &screen::Desktop::default());
        dash.ready = true;
        dash
    }

    /// The monitors a test desktop has, primary first: one at the origin, one to its left with a
    /// negative origin, one to its right.
    fn desktop() -> screen::Desktop {
        screen::Desktop {
            monitors: Some(vec![
                iced::Rectangle {
                    x: 0.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                iced::Rectangle {
                    x: -1920.0,
                    y: 0.0,
                    width: 1920.0,
                    height: 1080.0,
                },
                iced::Rectangle {
                    x: 1920.0,
                    y: 0.0,
                    width: 2560.0,
                    height: 1440.0,
                },
            ]),
            work_area: Some(iced::Rectangle {
                x: 0.0,
                y: 25.0,
                width: 1920.0,
                height: 1055.0,
            }),
        }
    }

    fn saved_at(x: i32, y: i32) -> WindowState {
        WindowState {
            width: 1000.0,
            height: 700.0,
            x,
            y,
            restored: true,
        }
    }

    fn moved(x: f32, y: f32) -> Message {
        Message::WindowEvent(
            iced::window::Id::unique(),
            window::Event::Moved(iced::Point::new(x, y)),
        )
    }

    fn opened(position: Option<iced::Point>) -> Message {
        Message::WindowOpened(iced::window::Id::unique(), position)
    }

    #[test]
    fn a_saved_position_opens_exactly_where_it_was() {
        let desktop = desktop();
        for (x, y, point) in [
            (100, 200, iced::Point::new(100.0, 200.0)),
            (-1500, 300, iced::Point::new(-1500.0, 300.0)),
            (2500, 900, iced::Point::new(2500.0, 900.0)),
        ] {
            let window = saved_at(x, y);
            assert_eq!(
                window.opening_origin(&desktop),
                point,
                "{x},{y} is on a monitor"
            );
            assert!(
                matches!(
                    window.position(&desktop),
                    iced::window::Position::Specific(at) if at == point
                ),
                "{x},{y}: the window opens there"
            );
        }
    }

    #[test]
    fn a_saved_position_off_every_monitor_opens_at_the_work_areas_corner() {
        let desktop = desktop();
        let window = saved_at(100, 4000);
        assert_eq!(
            window.opening_origin(&desktop),
            iced::Point::new(0.0, 25.0),
            "the work area's own corner, below the menu bar"
        );
        assert!(
            matches!(
                window.position(&desktop),
                iced::window::Position::Specific(at) if at == iced::Point::new(0.0, 25.0)
            ),
            "and the window opens there"
        );
    }

    #[test]
    fn a_minimized_windows_parking_spot_is_never_recorded() {
        let saved = iced::Point::new(100.0, 200.0);
        let mut dash = Dashboard::loading(&saved_at(100, 200), &desktop());
        drop(dash.update(opened(Some(saved))));
        assert_eq!(
            dash.geometry.position, saved,
            "the window opened at the saved spot"
        );
        drop(dash.update(moved(-32000.0, -32000.0)));
        assert_eq!(
            dash.geometry.position, saved,
            "a parked window's origin is not the owner's move"
        );
    }

    thread_local! {
        /// The monitor list a test's injected read answers with: a display attached after the
        /// window opened.
        static ATTACHED: std::cell::RefCell<Option<screen::Desktop>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The read a test installs: [`ATTACHED`] when it set one, an unreadable list otherwise.
    fn attached() -> screen::Desktop {
        ATTACHED
            .with(|slot| slot.borrow().clone())
            .unwrap_or_default()
    }

    #[test]
    fn a_rejected_report_looks_at_the_monitor_list_again() {
        let mut dash = Dashboard::loading(&saved_at(100, 200), &desktop());
        // The display attached after start-up: it is not in the snapshot the window opened with.
        let mut known = desktop();
        known.monitors.as_mut().unwrap().push(iced::Rectangle {
            x: 3000.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        });
        ATTACHED.with(|slot| *slot.borrow_mut() = Some(known));
        dash.geometry.read_monitors = attached;

        drop(dash.update(opened(Some(iced::Point::new(100.0, 200.0)))));
        let on_the_new_display = iced::Point::new(3200.0, 300.0);
        drop(dash.update(moved(on_the_new_display.x, on_the_new_display.y)));
        assert_eq!(
            dash.geometry.position, on_the_new_display,
            "a move onto a display attached after start-up is the owner's"
        );

        // A platform that has gone quiet is not believed: the report is judged against what was
        // last known.
        ATTACHED.with(|slot| *slot.borrow_mut() = None);
        drop(dash.update(moved(9000.0, 9000.0)));
        assert_eq!(
            dash.geometry.position, on_the_new_display,
            "an unreadable list leaves the cached one in place"
        );
    }

    /// The look is throttled: the rest of a drag does not ask again, and a recorded move arms the
    /// next look.
    #[test]
    fn the_look_at_the_monitor_list_is_throttled() {
        let mut dash = Dashboard::loading(&saved_at(100, 200), &desktop());
        dash.geometry.read_monitors = attached;
        drop(dash.update(opened(Some(iced::Point::new(100.0, 200.0)))));
        // A look that has only just happened: the throttle holds whatever the clock does in the
        // test.
        let just_looked = Instant::now() + MONITOR_REREAD;
        dash.geometry.monitors_read_at = Some(just_looked);
        drop(dash.update(moved(-32000.0, -32000.0)));
        assert_eq!(
            dash.geometry.monitors_read_at,
            Some(just_looked),
            "the rest of the drag does not look again"
        );
        // Once the gap has passed, a rejected report looks.
        dash.geometry.monitors_read_at = None;
        drop(dash.update(moved(-32000.0, -32000.0)));
        assert!(
            dash.geometry.monitors_read_at.is_some(),
            "a rejection after the gap looks"
        );
        drop(dash.update(moved(300.0, 300.0)));
        assert_eq!(
            dash.geometry.position,
            iced::Point::new(300.0, 300.0),
            "a report on a monitor is the owner's move"
        );
        assert_eq!(
            dash.geometry.monitors_read_at, None,
            "and arms the next look"
        );
    }

    #[test]
    fn the_provider_picker_covers_the_pages_behind_it() {
        let mut dash = ready_dashboard();
        dash.provider_picker = Some(provider_picker::State::new());

        for message in [
            Message::Navigation(Page::Logs),
            Message::OpenLogs,
            Message::OpenSessions,
            Message::OpenEditor,
            Message::OpenAutomations,
            Message::FocusSearch,
            Message::EscapePressed,
        ] {
            drop(dash.update(message));
            assert_eq!(dash.page, Page::Home, "the picker blocks it");
        }
        assert!(dash.provider_picker_open(), "the picker is still up");

        drop(
            dash.update(Message::ProviderPicker(provider_picker::Message::Select(
                provider_picker::Choice::Custom,
            ))),
        );
        assert!(
            dash.provider_picker_open(),
            "the picker's own messages are handled"
        );
    }

    #[test]
    fn escape_leads_back_to_the_chat() {
        let mut dash = ready_dashboard();
        dash.workspaces = ws_map("ws1");
        drop(dash.apply_workspace_selection("ws1"));

        for page in [
            Page::Editor,
            Page::Automations,
            Page::Settings,
            Page::Sessions,
            Page::Logs,
            Page::RunningAgents,
        ] {
            dash.page = page;
            drop(dash.update(Message::EscapePressed));
            assert_eq!(dash.page, Page::Home, "{page:?} leaves for the chat");
        }
        drop(dash.update(Message::EscapePressed));
        assert_eq!(dash.page, Page::Home, "the chat stays the chat");
    }

    #[test]
    #[serial_test::serial(config_persist)]
    fn the_provider_gate_follows_the_configuration() {
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _ = crate::config::CONFIG.set_string_field(crate::config::CONFIG_KEY_PROVIDER_KEY, "");
        let _ =
            crate::config::CONFIG.set_string_field(crate::config::CONFIG_KEY_PROVIDER_ENDPOINT, "");
        let mut dash = ready_dashboard();

        drop(dash.sync_provider_gate());
        assert!(dash.provider_picker_open(), "no provider opens the picker");

        let _ = crate::config::CONFIG
            .set_string_field(crate::config::CONFIG_KEY_PROVIDER_KEY, "sk-test");
        drop(dash.sync_provider_gate());
        assert!(
            !dash.provider_picker_open(),
            "a configured provider closes it"
        );
    }

    /// The gate waits for a save in flight: the choice's rows are mirrored one at a time, so a tick
    /// between them must not close the picker.
    #[test]
    #[serial_test::serial(config_persist)]
    fn the_gate_waits_for_a_save_in_flight() {
        let _config = crate::util::test::ConfigFixture::snapshot();
        let mut dash = ready_dashboard();
        dash.provider_picker = Some(provider_picker::State::new());
        for message in [
            provider_picker::Message::Field {
                field: provider_picker::Field::OpenRouterKey,
                action: editor_widget::EditorAction::Paste("sk-test".to_string()),
            },
            provider_picker::Message::Confirm,
        ] {
            drop(dash.update(Message::ProviderPicker(message)));
        }

        // As if the commit had mirrored the first rows and a tick landed before the rest.
        let _ = crate::config::CONFIG
            .set_string_field(crate::config::CONFIG_KEY_PROVIDER_KEY, "sk-test");
        drop(dash.sync_provider_gate());
        assert!(
            dash.provider_picker_open(),
            "the gate waits for the save to settle"
        );

        drop(dash.update(Message::ProviderPicker(
            provider_picker::Message::Confirmed(Ok(())),
        )));
        assert!(
            !dash.provider_picker_open(),
            "the picker closes on its own answer"
        );
    }

    #[test]
    fn foreign_ticket_commit_diff_keeps_the_picked_view() {
        let mut dash = ready_dashboard();
        dash.workspaces = ws_map("ws1,ws2");
        let _ = dash.apply_workspace_selection("ws1");

        let _ = dash.open_ticket_commit_diff("ws2", "abc1234".to_string());
        assert_eq!(dash.foreign_workspace.as_deref(), Some("ws2"));
        assert!(
            dash.foreign_diff_state.is_viewing_commit(),
            "the foreign view shows ws2's commit"
        );
        assert!(
            !dash.show_diff_modal,
            "the picked workspace's view must not be the one showing"
        );

        let _ = dash.update(Message::DiffModal(diff::DiffMessage::WorkspaceSelected(
            "/p/ws3".to_string(),
        )));
        assert_eq!(dash.foreign_workspace.as_deref(), Some("ws2"));
        assert!(
            dash.foreign_diff_state.is_viewing_commit(),
            "the foreign view must not be re-pointed at the picked workspace"
        );

        let _ = dash.update(Message::ForeignDiff(diff::DiffMessage::BackToWorkingTree));
        assert!(dash.foreign_workspace.is_none());
        assert!(dash.show_diff_modal);

        let _ = dash.open_ticket_commit_diff("ws1", "abc1234".to_string());
        assert!(dash.foreign_workspace.is_none());
        assert!(dash.show_diff_modal);

        let _ = dash.open_ticket_commit_diff("gone", "abc1234".to_string());
        assert!(dash.foreign_workspace.is_none());
        assert!(
            dash.show_diff_modal,
            "the view that was open stands untouched"
        );
        let _ = dash.update(Message::TicketCommitProjectResolved {
            workspace: "gone".to_string(),
            commit_hash: "abc1234".to_string(),
            path: None,
        });
        assert!(matches!(
            dash.toasts.as_slice(),
            [Toast {
                message,
                kind: ToastKind::Error,
                ..
            }] if message == "Project 'gone' is unavailable."
        ));
    }

    #[test]
    fn workspace_switch_leaves_the_ticket_sidebar_untouched() {
        let mut dash = ready_dashboard();
        dash.workspaces = ws_map("ws1");
        dash.board_state.load_state.fail("db down".to_string());
        let _ = dash.update(Message::Board(board::BoardMessage::SearchInputChanged(
            editor_widget::EditorAction::Paste("foo".into()),
        )));
        dash.board_state.search_results =
            vec![TicketFixture::new("T-1", TicketPhase::Backlog).build()];

        let _ = dash.propagate_workspace_selection("ws1");

        assert_eq!(dash.board_state.load_state.error(), Some("db down"));
        assert_eq!(dash.board_state.search_query.text(), "foo");
        assert_eq!(dash.board_state.search_results.len(), 1);
    }

    /// The DB-sourced boot resolution: a stored project present in the map is restored and nothing
    /// is written; a stored value naming no project lands on the fallback, and that pick is
    /// remembered.
    #[tokio::test]
    #[serial_test::serial(gui_admin_workspace)] // writes the shared seeded admin row
    async fn boot_workspace_options_resolve_from_db() {
        crate::util::test::init_test_stores().await;
        crate::workspace::store()
            .conn
            .execute(
                "INSERT OR IGNORE INTO workspaces (name, path, created_at, updated_at) \
                 VALUES ('boot_ws_gui', '/p/boot_ws_gui', '2026-01-01T00:00:00+00:00', \
                         '2026-01-01T00:00:00+00:00')",
                crate::db::params![],
            )
            .await
            .expect("seed workspace");

        let store = crate::users::store();
        // The guard restores the shared seeded admin row even when an assertion below panics.
        crate::users::test_util::with_admin_workspace_restored(async {
            // A managed stored workspace present in the map → restored as it is.
            store
                .set_selected_workspace(crate::users::ADMIN_USER_NAME, Some("boot_ws_gui"))
                .await
                .expect("update admin selected_workspace");
            let Message::BootWorkspaces {
                workspaces: Ok(map),
                restored_name,
                remember,
                ..
            } = load_workspace_options(0).await
            else {
                panic!("expected BootWorkspaces with a loaded map");
            };
            assert!(map.contains_key("boot_ws_gui"));
            assert_eq!(restored_name, "boot_ws_gui");
            assert!(!remember, "a stored project is restored, not picked");

            // A stored value no project carries → the fallback project, and the pick is remembered.
            store
                .set_selected_workspace(crate::users::ADMIN_USER_NAME, Some("gone_ws_gui"))
                .await
                .expect("update admin selected_workspace");
            let Message::BootWorkspaces {
                workspaces: Ok(map),
                restored_name,
                remember,
                ..
            } = load_workspace_options(0).await
            else {
                panic!("expected BootWorkspaces");
            };
            assert_ne!(restored_name, "personal:admin");
            assert!(map.contains_key(&restored_name));
            assert_eq!(
                Some(restored_name.as_str()),
                crate::users::fallback_workspace_name(map.keys().map(String::as_str)),
                "the pick is the first project in the footer switcher's order"
            );
            assert!(remember);
        })
        .await;
    }
}
