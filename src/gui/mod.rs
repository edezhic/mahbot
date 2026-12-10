//! Native Iced dashboard — application entry point, navigation, and shared state.
//!
//! Iced owns the process Tokio runtime (`iced` feature `tokio`). MahBot
//! bootstraps via a startup [`iced::Task`] before the UI becomes interactive.

#![expect(
    clippy::struct_excessive_bools,
    clippy::if_not_else,
    clippy::collapsible_if
)]

/// The dashboard's window on every desktop platform where the product has one (see its docs).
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
/// The desktop a window opens on: the monitors it must land on and the work area that bounds it
/// (see its docs).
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
// The window-dragging area: the footer drags the window where the platform's title bar is hidden.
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

/// Coalescing window for runtime-change re-renders: bounds per-message and
/// per-tool-call bursts while keeping the Running Agents cards responsive.
const RUNTIME_REFRESH_COALESCE: Duration = Duration::from_millis(250);

/// The floating corner control's height, in px — its glyph plus its padding: the band every page
/// with a control leaves clear at its top, so the control never covers one of the page's own.
const WINDOW_CONTROL_HEIGHT: f32 = theme::TEXT_24 + theme::PAD_12 * 2.0;

/// The floating corner control's width, in px: the hide control's box grew fourfold to hold the
/// back button's two glyphs, and the two keep it so the corner looks the same whichever page is
/// shown.
const WINDOW_CONTROL_WIDTH: f32 = WINDOW_CONTROL_HEIGHT * 4.0;

/// The window control's vertical padding in its own chrome (start-up splash, a failed boot):
/// clear of the platform's rounded corner by one step of the pad scale.
#[cfg(any(target_os = "macos", target_os = "windows"))]
const WINDOW_CONTROL_PADDING: f32 = theme::WINDOW_CORNER_RADIUS + theme::PAD_2;

/// The bottom footer bar's fixed height, in px: the toast stack clears it (see
/// [`Dashboard::view`]).
const FOOTER_HEIGHT: f32 = 42.0;

/// The footer's own spacings: the gap between its left-hand entries, the gap between its
/// running-agent badges, and the bar's side padding. [`FooterParts::width`] measures with them and
/// [`Dashboard::footer_view`] lays the same rows out with them, so drawn and measured cannot drift.
const FOOTER_ENTRY_GAP: f32 = theme::SPACE_6;
const FOOTER_AGENT_GAP: f32 = theme::SPACE_12;
const FOOTER_SIDE_PADDING: f32 = theme::PAD_18;

/// The git block's diff-stats text size, pinned because the footer's width plan measures at it.
const GIT_STATS_TEXT_SIZE: f32 = 15.0;

/// The portions the Home page's chat and ticket column split the content area
/// by; the column's share also sizes a fresh window's opening width.
const CHAT_COLUMN_PORTION: u16 = 7;
const TICKET_COLUMN_PORTION: u16 = 3;

/// How long an exit requested before boot finished waits for the boot's result.
/// The boot is the only store writer until then, and a store left before its
/// first catalog run is refused on the next start (`db::has_product_schema`),
/// so waiting is the normal case; this bound covers only a start that never
/// finishes, which must stay closable.
const BOOT_EXIT_WAIT: Duration = Duration::from_secs(15);

/// Global broadcast sender for live log streaming. Set during `startup()`.
pub static LOG_BROADCAST: OnceLock<broadcast::Sender<String>> = OnceLock::new();

/// Warm the git file-change broadcast (see [`init_board_change_tx`]). Called from `main`.
pub fn init_git_file_change_tx() {
    git::init_file_change_tx();
}

/// Warm the git-commit broadcast (see [`init_board_change_tx`]). Called from `main`.
pub fn init_git_commit_tx() {
    crate::git::commands::init_git_commit_tx();
}

/// Warm the CDC ticket-change broadcast before iced runs. Every `init_*_tx` here
/// must be warmed from `main`: an uninitialized `OnceLock` ends its subscription
/// stream on the first poll, and iced never re-spawns it, so the board freezes at
/// the initial snapshot.
pub fn init_board_change_tx() {
    let _ = crate::db::cdc::ticket_sender();
}

/// Warm the CDC workspaces-table sender (see [`init_board_change_tx`]). Called from `main`.
pub fn init_workspace_tx() {
    crate::db::cdc::init_workspace_tx();
}

/// Warm the CDC users-table sender (see [`init_board_change_tx`]). Called from `main`.
pub fn init_users_tx() {
    crate::db::cdc::init_users_tx();
}

/// Warm the CDC user_channels-table sender (see [`init_board_change_tx`]). Called from `main`.
pub fn init_user_channels_tx() {
    crate::db::cdc::init_user_channels_tx();
}

/// Warm the runtime-change broadcast (see [`init_board_change_tx`]). Called from `main`.
pub fn init_runtime_event_tx() {
    crate::runtime_events::init_runtime_event_tx();
}

/// Warm the voice-recording broadcast (see [`init_board_change_tx`]): the composer records on
/// every platform, and an uninitialized sender would end its subscription on the first poll.
/// Called from `main`.
pub fn init_recording_tx() {
    crate::audio::voice::init_recording_tx();
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// The chat and the board's ticket column: where the window opens, and where Escape leads back
    /// to from every other page.
    Home,
    /// The session list's viewer: [`DashboardShortcut::Sessions`] is its only way in.
    Sessions,
    /// The log store's viewer: [`DashboardShortcut::Logs`] is its only way in.
    Logs,
    /// The file editor: [`DashboardShortcut::Editor`] is its only way in.
    Editor,
    /// Reached from the footer's own entry.
    Settings,
    /// The automations list: [`DashboardShortcut::Automations`] is its only way in.
    Automations,
    /// Live view of running agents and in-flight non-agent LLM work, reached only from the
    /// running-role indicators in the footer.
    RunningAgents,
}

impl Page {
    /// The page's name, for the window's title.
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

/// Stable toast id source — monotonically increasing, never reused, so a
/// toast's expiry timer cannot dismiss a later toast that reused its slot.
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
    /// A failure whose message is already a full sentence naming what failed, shown as-is so the
    /// frame does not double the failure wording.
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
    /// The maintainer, not the pipeline.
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
    /// Async startup finished (or failed), carrying the log store the logs page is built from.
    Boot(Result<LogStore, String>),
    Navigation(Page),
    /// A toast's expiry timer fired: dismiss by stable id; an unknown id is a no-op.
    ToastExpired(u64),
    /// Coalesced: the agent registries, live transcript content or voice status changed.
    RuntimeChanged,
    /// A workspaces row changed (or the CDC stream lagged): one full map reload.
    WorkspacesCdcChanged,
    /// A users or user_channels row changed: re-list the Settings users and read the admin's
    /// active workspace back (the `workspace` tool's `add` writes that column).
    UsersCdcChanged,
    /// The admin's stored active workspace read back after a users change, so another
    /// surface's switch applies without a restart. A superseded read (`generation`) cannot.
    ActiveWorkspaceSynced {
        generation: u64,
        name: Option<String>,
    },
    /// Leave the iced runtime for `save_and_exit`, which `main` continues after `run()`: the
    /// shutdown token fires it (self-update restart, SIGTERM/SIGINT, the end of a drain).
    Shutdown,
    /// Input is disabled and `iced::exit` waits for the token.
    DrainStarted,
    /// [`Dashboard::close_window`] hides on macOS/Windows, exits elsewhere.
    CloseRequested(window::Id),
    /// A platform quit ask (⌘Q, the menu's Quit, the Dock's) runs `request_exit`, the
    /// second-quit escape included. Log-out/restart asks are not delivered here (`shutdown`).
    QuitRequested,
    /// Geometry, tracked for persist-on-exit, and file drops, which attach to the composer
    /// while Home is showing.
    WindowEvent(window::Id, window::Event),
    /// The dashboard window was created. macOS hides the title strip first
    /// ([`crate::gui::app_window`]), Windows takes the taskbar/Alt-Tab icons; every platform
    /// records where the window actually opened, which is the one report that is not a move.
    WindowOpened(window::Id, Option<iced::Point>),
    /// The window's own platform handle — the `HWND` — answering [`Message::WindowOpened`].
    #[cfg(target_os = "windows")]
    WindowHandle(u64),
    /// A window action the window's own chrome asks for ([`WindowAction`]).
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    WindowAction(WindowAction),
    /// A way into the window from outside it ([`crate::window_requests`]): the window
    /// comes forward, or the product quits.
    WindowRequested(crate::window_requests::WindowRequest),
    /// The raise a show request asked for: [`crate::window_requests::answered`] hands it to a
    /// launch that is waiting for it.
    Raised(Result<(), String>),
    /// Keyboard shortcut: Cmd+F — focus the primary search input on the current page.
    FocusSearch,
    /// Keyboard shortcut: Cmd+L — open the Logs page.
    OpenLogs,
    /// Keyboard shortcut: Cmd+K — open the Sessions page.
    OpenSessions,
    /// Keyboard shortcut: Cmd+O — open the Editor, when a managed workspace resolves.
    OpenEditor,
    /// Keyboard shortcut: Cmd+I — open the Automations page.
    OpenAutomations,
    /// Keyboard shortcut: Escape — close what the page has open, then lead back to the chat.
    EscapePressed,
    UpdateBot,
    ConfirmUpdate,
    CancelUpdate,
    UpdateResult(Result<String, String>),
    /// Toggle the selected workspace's pipeline pause or maintainer state.
    Toggle(ToggleKind),
    /// Footer workspace picker: switch the admin's workspace (managed workspaces only).
    WorkspacePick(String),
    /// A per-workspace toggle DB write's result: (kind, result, name, intended
    /// state). Success reloads the workspace map; an error shows a toast.
    ToggleResult(ToggleKind, Result<(), String>, String, bool),
    /// The completion message for a fire-and-forget write whose failure is logged at the
    /// write site.
    Nop,
    /// Workspace info and restored selection loaded during boot. The read result is carried as-is
    /// so a failed read shows in the picker and Settings list rather than as "no workspaces";
    /// `remember` says whether the name must be written back as the admin's selection
    /// ([`Dashboard::apply_boot_workspaces`]); `generation` is the read's reload generation, so a
    /// reload that answered meanwhile wins.
    BootWorkspaces {
        workspaces: Result<HashMap<String, Workspace>, String>,
        restored_name: String,
        remember: bool,
        generation: u64,
    },
    /// The wait for a hanging boot expired ([`BOOT_EXIT_WAIT`]): run the waiting exit.
    BootExitWaitExpired,
    /// Full workspace map reloaded from the store: the handler replaces the map and re-pushes the
    /// workspace-scoped surfaces, but never re-resolves the live selection, because the map can
    /// lag the stored choice — that is the DB read-back's call. A slow read cannot overwrite a
    /// newer one.
    WorkspacesReloaded {
        workspaces: HashMap<String, Workspace>,
        generation: u64,
    },
    /// The post-ready map reload failed: the current map is preserved and the failure renders
    /// where the picker / Settings list would be — unless a newer reload has answered.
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
    /// The whole-window provider picker (fresh install, no provider configured).
    ProviderPicker(provider_picker::Message),
    /// The provider gate's tick: it opens the picker when nothing is configured and closes it once
    /// something is, so a provider configured or removed by another route applies to the window.
    ProviderCheck,
    /// Diff modal overlay, not a page — named so around the removed `Page::Diff` variant.
    DiffModal(diff::DiffMessage),
    /// The read-only foreign commit view's own messages. Routing is by origin, not by what is
    /// on screen, so a task in flight from the picked view never lands in another project.
    ForeignDiff(diff::DiffMessage),
    Git(git::GitMessage),
    Editor(editor::EditorMessage),
    Settings(settings::SettingsMessage),

    /// Open the diff modal. Optional commit hash — `None` = working tree diff.
    OpenDiffModal(Option<String>),
    /// A sidebar ticket's project, looked up in the store because the dashboard's map had no
    /// entry for it yet; `path` is `None` when the project is gone.
    TicketCommitProjectResolved {
        workspace: String,
        commit_hash: String,
        path: Option<String>,
    },
    CloseDiffModal,
}

/// Let [`Dashboard::update`] intercept Toast and LinkClicked messages before
/// dispatching to page handlers, instead of repeating that in every page.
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

    /// The URL if this message wraps a `LinkClicked`. [`HomeMessage::LinkClicked`] is
    /// deliberately absent: `home.rs` handles its own inline context links.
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

    /// Whether this message comes from a surface the provider picker covers — the footer, a
    /// dashboard dialog, a global shortcut. Such a message is dropped while the picker is up.
    /// Everything else still runs: boot and task results fill the pages the picker hides, so the
    /// window is ready the moment a choice closes it.
    ///
    /// Obligation: every new footer, dialog or global-shortcut message belongs in this list.
    /// The picker already hides those surfaces and drops their subscriptions (see `subscription`),
    /// so this is the backstop for a task created before it opened. A blacklist rather than an
    /// allow-list: a page namespace (`Home`, `Git`) carries both the actions listed here and the
    /// results that must keep filling the hidden pages, and dropping a result loses state.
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

/// Platform-aware keyboard modifier state from a [`keyboard::Modifiers`] value.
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
    /// Navigation modifier (arrow-key movement, line start/end). macOS: Cmd only,
    /// because Ctrl is reserved for emacs bindings and control characters.
    #[must_use]
    pub(crate) fn is_nav_platform_mod(self) -> bool {
        if cfg!(target_os = "macos") {
            self.is_cmd
        } else {
            self.is_platform_mod
        }
    }

    /// Text modifier (clipboard C/X/V, IME guard), stricter than
    /// [`Self::is_nav_platform_mod`]: no macOS Cmd+Ctrl, no AltGr.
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

/// One of the dashboard's own shortcuts — the keys that still reach the dashboard
/// while a page holds the keyboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DashboardShortcut {
    /// Close the open overlay, or clear the page's own transient state.
    Escape,
    Search,
    /// Open the Logs page.
    Logs,
    /// Open the Sessions page.
    Sessions,
    /// Open the Editor — Cmd/Ctrl+O, its only way in.
    Editor,
    /// Open the Automations page — Cmd/Ctrl+I, its only way in.
    Automations,
}

/// The dashboard shortcut a key press stands for — Escape, Cmd+F, Cmd+L, Cmd+K, Cmd+O or Cmd+I
/// (Ctrl elsewhere), resolved through the physical key so a non-Latin layout still produces them.
/// A focused input leaves exactly these uncaptured: [`keyboard::listen`] only delivers events no
/// widget captured, and the composer holds the keyboard from Home's first frame.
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

/// Whether a focused input must leave this key press uncaptured, so the shortcut
/// it stands for still reaches [`keyboard::listen`].
pub(crate) fn is_dashboard_shortcut(
    key: &keyboard::Key,
    modifiers: keyboard::Modifiers,
    physical_key: keyboard::key::Physical,
) -> bool {
    dashboard_shortcut(key, modifiers, physical_key).is_some()
}

/// Where the window's one start-up width decision stands. A fresh window opens without the
/// ticket column's width ([`WindowState::opening_size`]), because a fresh board normally has
/// nothing to show; the board's first read takes the fresh width back when the column is drawn
/// after all. Nothing resizes the window later: a column appearing changes the layout only.
#[derive(Clone, Copy)]
enum StartupWidth {
    /// Nothing to decide: saved geometry, or the decision is already made.
    Settled,
    /// Owed, waiting for the window's own report of its size — the platform rounds the
    /// requested size to its pixel grid.
    AwaitingReport,
    /// Owed, with the opening size in [`WindowGeometry::size`]: a different width is the
    /// user's own drag, which wins over the decision.
    Owed,
}

/// The dashboard's window geometry: where the window opened, what the owner has done with it
/// since, and the pair the exit path persists.
///
/// That pair is a placement the owner chose, and only [`Self::note_position`] and [`Self::note_size`]
/// change it: the platform reports a minimized window at the place it parks one and at 0×0, and
/// it reports its own opening placement right after creating the window. None of those is the
/// owner's.
struct WindowGeometry {
    /// The window's size, as last reported: the exit path persists it.
    size: iced::Size,
    /// The window's origin, as last recorded: the exit path persists it. Seeded from the state
    /// file, so a start-up fallback never replaces it.
    position: iced::Point,
    /// The desktop the window was last measured against: the monitors a reported position must
    /// lie on. Read before iced's event loop exists, and again when a report falls outside it — a
    /// display attached since is not in the snapshot (see [`Self::note_position`]).
    desktop: screen::Desktop,
    /// Where a fresh monitor list comes from when a report lands outside the cached one: the
    /// platform's own read, or a test's.
    read_monitors: fn() -> screen::Desktop,
    /// When the monitor list was last read from `read_monitors`: a drag that leaves every monitor
    /// reports many positions, and one read answers whether a display was attached since.
    monitors_read_at: Option<Instant>,
    /// The origin the window was actually opened at (the platform's own report once it arrives).
    opened_at: iced::Point,
    /// Whether the window has opened: before that a reported position is the platform placing it.
    opened: bool,
    /// Whether the owner has moved the window since it opened.
    moved: bool,
    /// Where the one start-up width decision stands (see [`StartupWidth`]).
    startup_width: StartupWidth,
    /// The fresh window's size with its ticket column ([`fresh_size`]): the width the start-up
    /// decision widens to, at the height the window has by then.
    startup_size: iced::Size,
}

impl WindowGeometry {
    /// The geometry `window` opens with: [`WindowState::opening_size`] capped to the desktop's work
    /// area, and [`WindowState::position`] kept only where it lands on a monitor. A fresh one
    /// leaves the start-up width owed.
    fn opening(window: &WindowState, desktop: &screen::Desktop) -> Self {
        let work_area = desktop.work_area_size();
        Self {
            size: window.opening_size(work_area),
            // The saved value, so a start-up fallback never replaces the stored position: only a
            // move the owner makes does (see `note_position`).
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

    /// The platform's own report of where it put the window it was asked to create: the one report
    /// that is not a move, and the placement a later echo is compared against.
    fn opened(&mut self, position: Option<iced::Point>) {
        self.opened = true;
        self.opened_at = position.unwrap_or(self.opened_at);
    }

    /// Record a reported size unless it is not a real one — a minimized window reports 0×0 — and
    /// settle the start-up width decision the report speaks to.
    fn note_size(&mut self, size: iced::Size) {
        if size.width <= 0.0 || size.height <= 0.0 {
            return;
        }
        match self.startup_width {
            // The first report is the size the platform gave the window, not a resize.
            StartupWidth::AwaitingReport => self.startup_width = StartupWidth::Owed,
            // A different width is the user's own drag, even before the board's first read; a
            // report of the width the window already has is the platform's again. Only the width
            // decides.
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

    /// Record a reported position unless it is not a real placement: the platform reports a
    /// minimized window at the place it parks one, and it reports its own opening placement again
    /// right after creating the window. A report is the owner's move only once the window has
    /// opened, at a position on a monitor that exists, and — until the first real move — not the
    /// position the window was opened at.
    ///
    /// A report outside the cached monitors asks the platform for the list again before it is
    /// dismissed: a display attached while the window is open is not in the start-up snapshot, and
    /// a move onto it is the owner's. The read is synchronous on purpose — it is the same read
    /// start-up takes, a bounded set of platform queries, and on macOS one AppKit answers only on
    /// the main thread, which is where `update` runs — and it happens at most once per
    /// [`MONITOR_REREAD`], so a drag that leaves every monitor does not ask on each of its events.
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
        // A recorded move arms the next look, so a report that follows it is judged against a list
        // as fresh as the platform can give.
        self.monitors_read_at = None;
        self.position = position;
    }

    /// Ask the platform for the monitor list again, at most once per [`MONITOR_REREAD`], and answer
    /// whether `position` lies on one. A list that comes back unreadable leaves the cached one in
    /// place — a report is then judged against what was last known, never accepted because the
    /// platform went quiet.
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
            // The fresh read's work area when it has one: the previous one belonged to a primary
            // that may be gone.
            self.desktop = screen::Desktop {
                monitors: fresh.monitors,
                work_area: fresh.work_area.or(self.desktop.work_area),
            };
        }
        self.desktop.contains(position)
    }

    /// The width the window is still owed: `nothing_to_show` is the board's own answer, and it
    /// keeps the narrow opening.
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
    /// An exit requested while the boot task ran: the exit waits for the boot's
    /// result (bounded by [`BOOT_EXIT_WAIT`]) rather than interrupt store bring-up.
    exit_after_boot: bool,
    page: Page,
    log_store: Option<LogStore>,

    /// Tracked window geometry: the rules that make the persisted pair a placement the owner chose
    /// live in [`WindowGeometry`].
    geometry: WindowGeometry,
    toasts: Vec<Toast>,

    /// Per-workspace records keyed by name, rebuilt whole from the store on
    /// [`Message::WorkspacesReloaded`] (no incremental boolean patching).
    workspaces: HashMap<String, Workspace>,
    /// Last workspace-map read failure, rendered where the footer picker and the
    /// Settings list would be; `None` once a read succeeds.
    workspaces_error: Option<String>,
    /// Generation of the latest map reload, so a slow read cannot apply its stale
    /// outcome over a newer one.
    workspaces_reload_gen: u64,
    /// The read-back guard: bumped wherever this app makes the selection newer than anything a
    /// read in flight can return (a pick, a deletion's relocation, a boot pick written back) and
    /// on every read-back it dispatches; each read applies only while its generation matches. A
    /// read dispatched *after* a pick can still see that pick's pre-commit row and revert the
    /// display until its CDC event re-reads it.
    active_workspace_gen: u64,
    /// The `(name, path)` last pushed to the workspace-scoped surfaces, so a change of
    /// *resolvability* alone still re-pushes.
    pushed_workspace: Option<(String, String)>,
    /// Selected workspace name: `personal:{user}`, a managed workspace, or nothing.
    selected_workspace_name: Option<String>,
    /// A genuine exit request arrived while the update was finalizing (daemon shut down;
    /// checkpoint + spawn + exit pending). Only a real request sets it — the update's shutdown
    /// step also fires `Message::Shutdown`; if the update fails, the GUI exits on its own.
    exit_requested_during_update: bool,
    /// Graceful-drain window active: the window stays open, input disabled.
    draining: bool,
    /// The update starts only on [`Message::ConfirmUpdate`], so dismissing leaves the system
    /// untouched.
    show_update_confirm: bool,
    /// The provider picker while it covers the window (`None` once a provider is configured):
    /// nothing behind it is reachable until a choice is stored.
    provider_picker: Option<provider_picker::State>,
    /// The work item awaiting manual-stop confirmation, while the Running Agents dialog shows;
    /// the stop runs on [`running::RunningMessage::StopConfirmed`], whose message carries the key.
    pending_stop: Option<running::StopTarget>,
    /// Expanded cards, keyed by (agent_id, generation) so a recycled agent_id never inherits a
    /// stale expansion; pruned on each [`Message::RuntimeChanged`].
    running_expanded: HashSet<(String, u64)>,
    logs_state: logs::LogsState,
    board_state: board::BoardState,
    sessions_state: sessions::SessionsState,
    automations_state: automations::AutomationsState,
    diff_state: diff::DiffState,
    home_state: home::HomeState,
    editor_state: editor::EditorState,
    settings_state: settings::SettingsState,

    show_diff_modal: bool,
    /// The read-only view of another project's commit, from a sidebar ticket of another
    /// workspace: the project named in its header while open.
    foreign_workspace: Option<String>,
    /// That view's own state, held for the dashboard's lifetime so its load generation keeps
    /// increasing across opens and a load left in flight can never be accepted by the next one.
    foreign_diff_state: diff::DiffState,

    git_state: git::GitState,
}

impl Dashboard {
    /// The dashboard before its boot task finishes. `window` is the geometry it opens with (see
    /// [`WindowGeometry::opening`]); a fresh one leaves the start-up width owed.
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

                // The app's conversation opens with the screen, once, with the
                // persisted composer draft; never by a workspace selection.
                let open_chat = self.home_state.open().map(Message::Home);

                // A fresh install has no provider yet: the window opens on the provider picker
                // (see `sync_provider_gate`), which covers every page until a choice is stored.
                // The chat and the board still load underneath, so they are ready when it closes.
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
        // has no way back — the tray is the one in-app way, and a second launch of the product is
        // the other. Either way the window comes forward, a quiet login start included.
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
    /// A personal name, a missing name and an empty path resolve to nothing.
    fn resolved_workspace(&self) -> Option<(&str, &str)> {
        let name = self.selected_workspace_name.as_deref()?;
        if crate::users::is_personal_workspace(name) {
            return None;
        }
        let path = self.workspaces.get(name)?.path.as_str();
        (!path.is_empty()).then_some((name, path))
    }

    /// Whether `page` is offered: the editor needs a resolved workspace
    /// ([`Self::resolved_workspace`]); every other page is always there.
    fn page_available(&self, page: Page) -> bool {
        !matches!(page, Page::Editor) || self.resolved_workspace().is_some()
    }

    /// Whether the selected workspace's pipeline is paused (a strict freeze: every round on a
    /// ticket stops and no stage advances until resume; reading outside a ticket runs on).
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

    /// The one start-up width decision, taken on the board's first read ([`StartupWidth`]): a board
    /// with nothing to show keeps the narrow opening, one that draws the column takes the fresh
    /// width back, its work-area cap included.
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

    /// The window's close — the platform's own request (Alt+F4, the system menu, a shortcut) and
    /// the window's own control, floating over the page or drawn by the splash and the failed
    /// boot: a hide where a hidden window stays reachable, the exit path otherwise. A hide is
    /// wrong while nothing keeps working (before boot, a failed boot), while the product is
    /// already leaving ([`crate::shutdown::aborting`], a self-update's drain) and with no tray
    /// icon; a platform with no hidden window ([`self::app_window`]) never hides.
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

    /// Act on a request for the product to exit: name the route that asked, then start the wait it
    /// calls for. A close that cannot hide ([`Self::close_window`]), a platform quit and the tray
    /// menu's Quit are handled identically — parity is the point — as are the states with no
    /// drain (a self-update finalizing, a boot unfinished or failed). `route` is the ask's wording,
    /// or `None` for a close; a request that finds the exit pending leaves the record to its cause.
    fn request_exit(&mut self, route: Option<&'static str>) -> Task<Message> {
        if crate::self_update::update_in_progress() && crate::self_update::update_is_finalizing() {
            // The update owns the exit (its drain + checkpoint + swap + spawn): record the
            // request and wait, since a force-cancel would abort its drain. A failed update
            // re-enters for this request (`exit_requested_during_update`).
            if !self.exit_requested_during_update {
                record_exit_route(route);
            }
            self.persist_window_state();
            self.exit_requested_during_update = true;
            Task::none()
        } else if !self.ready {
            // Before boot finished there is no drain to complete — the drain-watch is spawned only
            // by a successful boot, while the shutdown subscription is always on, so a drain begun
            // during boot still ends this window (see `Message::DrainStarted`). Mid-boot the exit
            // waits for the boot's result, since a store left before its first catalog run is
            // refused on the next start (`db::has_product_schema`); [`BOOT_EXIT_WAIT`] bounds a
            // hanging start.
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
            // A request during a drain is the second request: force-cancel (fires the token →
            // Message::Shutdown → exit path). The rule is the drain flag's, not the gesture's: a
            // first ⌘Q after a close's drain forces it too. Once the token has fired, the exit is
            // under way and this request must not take the record over.
            if !crate::shutdown::shutdown_token().is_cancelled() {
                record_exit_route(route);
            }
            crate::shutdown::force_cancel();
            Task::none()
        } else {
            // Begin the GRACEFUL drain: the window stays open, input disabled, and the drain-watch
            // fires the token when no in-flight work remains (or force-cancels at the cap);
            // save_and_exit waits for Message::Shutdown.
            record_exit_route(route);
            crate::shutdown::drain_begin();
            Task::none()
        }
    }

    /// Leave the iced runtime for the exit path: flush the draft, record the window geometry,
    /// fire the shutdown token, then exit the runtime. The ordinary exit for everything the
    /// interface handles — a quit, a close that could not hide, SIGINT/SIGTERM, the clean end of
    /// a drain — and the entry to the teardown in `main`; [`crate::shutdown`] names the rest.
    fn save_and_exit(&self) -> Task<Message> {
        crate::channels::chat_draft::flush_global();
        self.persist_window_state();
        if crate::self_update::update_in_progress() && crate::self_update::update_is_finalizing() {
            // The update owns the exit (checkpoint, temp-root cleanup, lock release, spawn,
            // exit(0)): exiting here would abandon it mid-checkpoint and leave the daemon down
            // without a replacement, so wait. A failed update re-enters through UpdateResult.
            return Task::none();
        }
        // Fire the token before the runtime drops: `shutdown_service` relies on it being
        // cancelled by then (see its note in main.rs), and a pre-boot request reaches here with
        // no drain to have fired it. Idempotent.
        crate::shutdown::force_cancel();
        // No checkpoint here: it lives in shutdown_service, after the iced runtime drops, so it is
        // genuinely single-writer.
        iced::exit()
    }

    pub fn title(&self) -> String {
        if self.provider_picker_open() {
            return "MahBot — Set up a provider".to_string();
        }
        let page_name = self.page.label();
        format!("MahBot — {page_name}")
    }

    /// Apply the boot's workspace configuration; the boot completes either way, a failed read
    /// leaving an empty map beside the failure.
    ///
    /// `read_generation` is the read's reload generation: a reload that landed meanwhile read the
    /// table later, so its map (or failure) wins and this outcome is dropped. The restored
    /// selection is applied either way; the page surfaces stay empty until it resolves.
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

        // The boot read always yields a name — a project or `personal:{user}`. A pick from a
        // failed read is written by nobody (it is no evidence that nothing is selected), so an
        // in-flight read-back may still correct it.
        if !remember {
            return self.apply_workspace_selection(restored_name);
        }
        // Written back unconditionally, unlike a pick: the name came from the same DB read as
        // the stored selection, so the loaded map has no say. `switch_workspace` would let a
        // stale map skip the write, and the next read-back would drop the desktop into the
        // personal folder.
        Task::batch([
            self.apply_workspace_selection_superseding_read_back(restored_name),
            Self::persist_active_workspace(restored_name.to_owned(), |_| Message::Nop),
        ])
    }

    /// Navigate to a page, refreshing page state; a page that does not resolve
    /// ([`Self::page_available`]) is refused rather than opened over no workspace.
    fn navigate_to(&mut self, page: Page) -> Task<Message> {
        if !self.page_available(page) {
            return Task::none();
        }
        self.page = page;
        // Sent AFTER `self.page` is set, so the handler sees the new state: the single source of
        // truth for the editor's gating — refresh on entry to Editor, close its modals elsewhere.
        let visibility = Task::done(Message::Editor(
            editor::EditorMessage::PageVisibilityChanged(self.page == Page::Editor),
        ));
        let refresh = match page {
            // These three need no refresh: Logs keeps its own state, Editor receives
            // WorkspaceSelected, Running Agents reads the live registries at render time.
            Page::Logs | Page::Editor | Page::RunningAgents => Task::none(),
            Page::Home => {
                let snap = iced::widget::operation::snap_to_end::<Message>(home::CHAT_SCROLL_ID);
                // The composer takes the keyboard once this page is on screen, so a
                // paste lands in the input without a click first.
                self.home_state.arm_composer_focus();
                let board_refresh = self.board_state.refresh().map(Message::Board);
                Task::batch([snap, board_refresh])
            }
            Page::Sessions => self.sessions_state.refresh().map(Message::Sessions),
            // The page renders nothing but its polled list, so entering it starts a
            // read rather than rendering stale entries.
            Page::Automations => self.automations_state.refresh().map(Message::Automations),
            Page::Settings => {
                // The workspace list comes from the managed-workspace map; only the
                // users, custom-tools and custom-roles lists need a read here.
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

    /// Enter `page` from a keyboard shortcut, unless `blocked` — an overlay or dialog of the
    /// window owns it — or the page is already the current one, whose entry read would re-run.
    fn open_from_shortcut(&mut self, page: Page, blocked: bool) -> Task<Message> {
        if blocked || self.page == page {
            return Task::none();
        }
        self.navigate_to(page)
    }

    /// Whether a dialog of the window is open: the dashboard's own overlays
    /// ([`Self::overlay_modal_open`]) or one of the current page's own.
    fn dialog_open(&self) -> bool {
        self.overlay_modal_open() || self.page_dialog_open()
    }

    /// Whether the current page has a dialog or overlay of its own open over it.
    fn page_dialog_open(&self) -> bool {
        match self.page {
            // The cancel confirmation can be raised from a board card, with no ticket modal behind
            // it, so it is a page dialog of its own.
            Page::Home => {
                self.board_state.is_modal_open() || self.board_state.cancel_confirm_open()
            }
            Page::Logs => self.logs_state.dialog_open(),
            Page::Editor => self.editor_state.dialog_open(),
            Page::Settings => self.settings_state.dialog_open(),
            // The stop confirmation lives in the Running Agents page body, so it holds the
            // window only while that page is the one drawn.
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

    /// Sync the Settings workspace list from the managed-workspace map, sorted by
    /// name to match the store's `ORDER BY name`. No DB read: the map is the source.
    fn sync_settings_workspaces_from_map(&mut self) {
        let mut list: Vec<Workspace> = self.workspaces.values().cloned().collect();
        list.sort_by(|a, b| a.name.cmp(&b.name));
        self.settings_state.workspaces_state.profile_states = list
            .iter()
            .map(|ws| (ws.name.clone(), crate::workspace_profile::state(ws)))
            .collect();
        self.settings_state.workspaces_state.workspaces = list;
    }

    /// Toggle the resolved project's pause or maintainer state; the name written is the
    /// resolved one, never a stored name that no longer exists.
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

    /// Escape: dismiss the window's dialogs in priority order (self-update confirmation → foreign
    /// commit view → diff modal → git branch modal), then let the page close what it has open, and
    /// finally — with nothing left to close — lead back to the chat.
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
        // The page reports whether it closed something; only a press that closed nothing leaves
        // for the chat. Automations keeps nothing open, so Escape leaves it at once.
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

    /// Process a Settings message, reloading the workspace map when workspaces are
    /// added or deleted.
    fn process_settings_message(&mut self, msg: settings::SettingsMessage) -> Task<Message> {
        // A Settings-side workspace mutation activates at most one project: an add
        // activates the new workspace (as the `workspace` tool's own `add` does), a
        // delete moves the admin's selection in the store and the desktop follows —
        // reported, since changed tabs, git state and toggles are otherwise the only
        // sign of it.
        let mut activation = None;
        match &msg {
            settings::SettingsMessage::AddWorkspaceResult(Ok(ws)) => {
                // Seeded so the picker renders it at once and the activation's map
                // guard sees it; the reload below confirms it.
                self.workspaces.insert(ws.name.clone(), ws.clone());
                activation = Some(self.activate_workspace(&ws.name));
            }
            settings::SettingsMessage::WorkspaceMsg(
                workspaces::WorkspacesMessage::DeleteResult(Ok((removed, active_now))),
            ) => {
                // The store already resolved the admin's selection; aligning the desktop at
                // once keeps it out of the no-project state while the map reload and the users
                // read-back race each other.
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
        // Any successful Settings-side workspace mutation (add, delete, reanalyze,
        // diagnostics/profile edits) refreshes the managed-workspace map from one full DB
        // read — the map is the source of truth, and syncing the Settings list from it gives the
        // page immediate feedback.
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
                    // toast. The cancelled-run handoff (or a no-orchestrator sweep) owns cleanup
                    // and folder release. Infallible.
                    running::StopTarget::Research(run_key) => Task::perform(
                        async move { crate::research_cancel::cancel_research_run(&run_key).await },
                        |()| {
                            Message::RunningAgents(running::RunningMessage::StopFinished(Ok(
                                "Research run cancelled — agents stopped; the run's temporary \
                                 traces are being removed."
                                    .to_string(),
                            )))
                        },
                    ),
                    // Stopping a chain: cancel the step running now, drop the chain's own rows so
                    // no step replays, and deliver nothing further — another chain's step in the
                    // same conversation is untouched.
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
                    // Stopping a launch: cancel its agent, mark the branch deliberately stopped,
                    // drop its pending messages. A failure is a toast, never swallowed.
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
        // Toast and LinkClicked are intercepted before page dispatch, so page handlers only need
        // a Task::none() arm for exhaustiveness. A Home LinkClicked is handled by Home itself.
        if self.ready {
            if let Some(tm) = message.as_toast() {
                return self.push_toast_msg(tm);
            }

            if let Some(url) = message.as_link_url() {
                open_url(url);
                return Task::none();
            }
        }

        // The provider picker covers the window, so a message only a covered surface can produce is
        // dropped; boot, task results and the picker's own still run (see `is_covered_by_picker`).
        if self.provider_picker_open() && message.is_covered_by_picker() {
            return Task::none();
        }

        match message {
            Message::Boot(result) => {
                // An exit requested while the boot was writing the stores takes effect now: the
                // boot has stopped, so it cannot be left mid-bring-up (`request_exit`).
                if std::mem::take(&mut self.exit_after_boot) {
                    return self.save_and_exit();
                }
                let task = self.finish_boot(result);
                // A stop that arrived mid-boot began a drain; a boot that then failed leaves
                // nothing to drain and no drain-watch to finish it, so the stop ends here.
                if self.draining && self.boot_error.is_some() {
                    return self.save_and_exit();
                }
                task
            }
            Message::BootExitWaitExpired => {
                // The boot hung past [`BOOT_EXIT_WAIT`]: the waiting exit ends the
                // process anyway.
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
                // once, rather than waiting for the next gate tick to notice.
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
            // A quit from outside the window — the tray menu's item — ends the process in
            // every state, as a platform quit does. Only the tray sends it.
            #[cfg(any(target_os = "macos", target_os = "windows"))]
            Message::WindowRequested(crate::window_requests::WindowRequest::Quit) => {
                self.request_exit(Some(crate::shutdown::TRAY_QUIT_TRIGGER))
            }
            // The tray icon's click, or a second launch of the product asking for the window: the
            // raise is performed and its answer handed back. Nothing is raised while the product is
            // shutting down — the window is on its way out — and a launch waiting for an answer is
            // told so, in the same words the instance's own channel answers with.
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
                // Where it cannot hide — the splash, a failed boot — the control quits
                // instead (`close_window`).
                WindowAction::Close => self.close_window(),
            },
            Message::QuitRequested => self.request_exit(Some(crate::shutdown::MACOS_QUIT_TRIGGER)),
            // The token fired: a drain finished, or a second signal force-cancelled one. Before a
            // finished boot this is that second signal — the forced stop the platform's default
            // kill used to give — so it ends the process rather than waiting for a boot.
            Message::Shutdown => self.save_and_exit(),
            Message::DrainStarted => {
                // A boot that failed leaves nothing to drain and no drain-watch to finish the
                // drain: the stop ends the process here, exactly as that state's window close
                // does (`close_window`).
                if !self.ready && self.boot_error.is_some() {
                    return self.save_and_exit();
                }
                // A restart toast only once the update is finalizing and shutting the
                // service down: a plain quit, close or signal during an update still in
                // flight must not claim a restart. `!self.draining` guards single emission.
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
                // A dropped file attaches to the next chat message: the whole Home page
                // is the target, every other page (and an overlay above Home) ignores
                // drops. Several files arrive as several events; a folder is not an attachment.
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
                // Drops whichever view's commit ref, so a later open cannot inherit a
                // stale one. `ClearCommitState` never returns work.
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
                // The tick's Sessions work is only observable while the page is
                // visible, and navigating onto it refreshes, so this cannot go stale.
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
                // A ticket's commit diff is intercepted for cross-page navigation before
                // it reaches board_state.update.
                if let board::BoardMessage::ViewCommitDiff {
                    ref commit_hash,
                    ref workspace_name,
                } = msg
                {
                    return self.open_ticket_commit_diff(workspace_name, commit_hash.clone());
                }
                // An applied read outcome is when the one start-up width decision is
                // taken (see [`StartupWidth`]); a delta, or an outcome dropped as stale,
                // carries no board state to decide it.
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
            // Auto-close the diff modal on a successful manual commit, keeping the diff
            // state in working-tree view: the commit handler already cleared commit state
            // and refreshed the diff, so no ClearCommitState. A foreign view has its own
            // channel and closes through its own controls.
            Message::DiffModal(diff::DiffMessage::CloseModal) => {
                self.show_diff_modal = false;
                Task::none()
            }
            // "Back to working tree" from the foreign view lands on the picked
            // workspace's working tree — the other project's is not a place to land.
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
                // A manual commit is a ref-only change (HEAD + `.git/index`) the file
                // watcher never reports, so refresh the git footer promptly — otherwise
                // diff stats and remote state stay stale until the periodic timer.
                let commit_succeeded = matches!(&msg, diff::DiffMessage::CommitResult(Ok(_)));
                // Every `Message::DiffModal` belongs to the picked workspace's view and
                // the foreign view speaks `Message::ForeignDiff`, so neither state can
                // receive the other's messages.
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
                // The editor's mtime detector routes through GitState's throttled
                // file-change path (300ms coalescing) rather than its own handler, so the
                // resulting WorktreeSnapshot reaches the editor as a normal
                // GitStatusUpdated.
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
                // One overlay at a time: opening the branch modal closes both diff views
                // from the Dashboard side.
                if matches!(msg, git::GitMessage::OpenModal) {
                    self.show_diff_modal = false;
                    self.foreign_workspace = None;
                }
                let snapshot = matches!(msg, git::GitMessage::WorktreeSnapshot(..));
                let task = self.git_state.update(msg).map(Message::Git);
                // A current-generation worktree snapshot (Ok or Err) forwards the latest
                // (possibly last-known-good) per-file statuses to the editor, so its tree
                // colours track GitState and it runs no `git status` itself.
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
            // Cmd/Ctrl+K and Cmd/Ctrl+L are blocked by a dashboard overlay only; Cmd/Ctrl+O
            // and Cmd/Ctrl+I, the Editor's and Automations' only way in, by any dialog.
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
                // Opens the confirmation modal only; availability comes from the shared
                // cache, so an update started from a chat disables the button here too.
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
                // Claim the update before spawning it, exactly as the `/update` command
                // does: an update that fires by itself can start between the check above
                // and the task below, and a second attempt must stand down here rather
                // than collide inside `execute_update` and report it as a failure.
                if !crate::self_update::claim_update_start() {
                    return Task::none();
                }
                self.persist_window_state();
                // The update reports itself to the admin in its own words too.
                let toast = self.push_toast("Update started…".to_string(), ToastKind::Success);
                Task::batch([
                    toast,
                    Task::perform(
                        async {
                            match crate::self_update::execute_update(None).await {
                                Ok(()) => Ok("ok".to_string()),
                                Err(e) => {
                                    // Reported exactly as the unattended trigger reports
                                    // it, while the window shows its own toast.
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
                // `execute_update` calls exit(0) on success, so the Ok case never gets
                // here: the toasts and the window closing are its confirmation. On failure
                // it has already cleared the shared in-progress flag.
                if let Err(err) = result {
                    let toast = self.push_toast_msg(&ToastMessage::Error(err));
                    if self.exit_requested_during_update {
                        // A close or quit arrived while the update owned the exit; it
                        // failed, so run the normal exit checkpoint.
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
            // One full map reload; the handler re-pushes the workspace-scoped surfaces
            // from the fresh map.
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

                // Nothing is picked from this map: it can lag the stored choice (a workspace added
                // and selected in one go is missing from a read that started before its insert),
                // and resolving against it would leave the desktop on the personal space while the
                // DB keeps the project active. The DB owns the choice and its read-back applies it
                // (`active_workspace_gen`); this map only re-pushes the workspace-scoped surfaces,
                // whose resolvability it may have changed. Only a desktop that applied no selection
                // yet takes the personal default, which the boot selection then replaces.
                if self.selected_workspace_name.is_some() {
                    return self.sync_workspace_surfaces();
                }
                let personal_name =
                    crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME);
                self.apply_workspace_selection(&personal_name)
            }
            // The event does not say which column changed, so the read-back is the authority
            // on the managed selection; the full re-list is its own recovery.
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
                // Stale reads are dropped (see `active_workspace_gen`); an unchanged
                // value is a no-op rather than a re-run of the propagate's pushes.
                if generation != self.active_workspace_gen
                    || self.selected_workspace_name.as_deref() == Some(name.as_str())
                {
                    return Task::none();
                }
                // "No project selected" is not a steady state: start-up and a deletion both
                // write the fallback back, so a personal answer while the map carries a
                // project is the residue of a failed start-up read — the live pick stands.
                if crate::users::is_personal_workspace(&name)
                    && self
                        .workspaces
                        .keys()
                        .any(|ws_name| !crate::users::is_personal_workspace(ws_name))
                {
                    return Task::none();
                }
                // Applied as stored, not resolved against the loaded map as a reload is:
                // the map can be a reload behind while the DB is authoritative about the
                // choice. In memory only — writing it back would answer our own CDC event.
                self.apply_workspace_selection(&name)
            }
            // A failed read-back changes nothing: the live selection stands.
            Message::ActiveWorkspaceSynced { name: None, .. } => Task::none(),
            Message::WorkspacesReloadFailed { error, generation } => {
                // Stale-result guard, mirroring the success arm: without it, a reload that
                // fails after a newer one succeeded would set the failure over the map
                // that read produced.
                if generation != self.workspaces_reload_gen {
                    return Task::none();
                }
                // Keep the current map (the selection may still resolve) and render the
                // failure where the picker / Settings list would be.
                self.apply_workspace_reload(Err(error));
                Task::none()
            }
            Message::Nop => Task::none(),
        }
    }

    /// Open the picked workspace's diff modal, closing any board or branch modal first and
    /// leaving any foreign commit view behind. `Some(commit_hash)` navigates to that commit,
    /// `None` to the working tree (clearing stale commit state).
    ///
    /// The view is workspace-scoped, so it never opens while nothing is resolved; losing the
    /// resolution has already closed it ([`Self::sync_workspace_surfaces`]).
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

    /// Open a sidebar ticket's commit diff against its own project: the picked workspace's
    /// ordinary view, or a read-only view of another project's commit (named in the view, no
    /// file-changing control, the picked view untouched). An unresolvable project is reported.
    fn open_ticket_commit_diff(&mut self, workspace: &str, commit_hash: String) -> Task<Message> {
        if self
            .resolved_workspace()
            .is_some_and(|(name, _)| name == workspace)
        {
            return self.open_diff_modal(Some(commit_hash));
        }
        // A click can beat the boot read of the map, so a miss falls back to the store
        // rather than calling an existing project unavailable.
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

    /// Show `commit_hash` of `workspace` (at `path`) as the read-only foreign
    /// commit view: the picked workspace's own view is left untouched.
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

    /// Apply a workspace selection in memory and broadcast it to all pages, without
    /// writing the DB. Only for paths nothing supersedes: the read-back itself
    /// (`Message::ActiveWorkspaceSynced`), the pre-boot personal default and a boot pick
    /// from a failed read. Everything else uses
    /// [`Self::apply_workspace_selection_superseding_read_back`].
    fn apply_workspace_selection(&mut self, name: &str) -> Task<Message> {
        // Git state is cleared and eagerly refreshed by propagate → set_workspace_path.
        self.selected_workspace_name = Some(name.to_string());
        self.propagate_workspace_selection(name)
    }

    /// Make `name` active, superseding any read-back in flight: a pick, a deletion whose
    /// transaction has committed and a boot pick that is written back are all newer than
    /// anything a read dispatched earlier can return (see `active_workspace_gen`).
    fn apply_workspace_selection_superseding_read_back(&mut self, name: &str) -> Task<Message> {
        let propagate = self.apply_workspace_selection(name);
        self.active_workspace_gen += 1;
        propagate
    }

    /// The one workspace-switch path, shared by the footer picker and the Settings add
    /// form: [`Self::apply_workspace_selection_superseding_read_back`] plus the write,
    /// skipped when the loaded map dropped the name since the render
    /// ([`Self::selection_persistable`]).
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

    /// Whether a pick may be written to the DB: a managed name only while the loaded map
    /// carries it — the map can drop one between render and click, and the DB must not
    /// gain a dangling value (the in-memory selection still applies; the read-back
    /// decides). A personal space is always writable: the write stores NULL, the
    /// product's "no managed workspace selected", from which it computes the personal
    /// workspace on the fly.
    fn selection_persistable(&self, name: &str) -> bool {
        crate::users::is_personal_workspace(name) || self.workspaces.contains_key(name)
    }

    /// Persist `name` as the admin's active workspace. A failure is always logged here;
    /// `feedback` decides what the caller hears on top of that — the footer picker drops
    /// it (`Message::Nop`), the Settings side turns it into a toast.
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

    /// The footer picker's switch: [`Self::switch_workspace`], logging a failed write.
    fn select_workspace(&mut self, name: &str) -> Task<Message> {
        self.switch_workspace(name, |_| Message::Nop)
    }

    /// Make a just-added workspace active from the Settings add form, reporting a failed write.
    fn activate_workspace(&mut self, name: &str) -> Task<Message> {
        self.switch_workspace(name, Self::activation_feedback)
    }

    /// The activation write's feedback, through the Settings section's toast message
    /// ([`Message::as_toast`]) so a failure carries the same `Failed: …` wording as the rest.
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

    /// Propagate the selection to Home, then push the resolved workspace to the
    /// workspace-scoped surfaces ([`Self::sync_workspace_surfaces`]).
    ///
    /// The ticket sidebar is deliberately untouched: it lists every workspace's
    /// tickets, so a switch (onto the personal folder included) leaves it and its
    /// search exactly as they are.
    fn propagate_workspace_selection(&mut self, name: &str) -> Task<Message> {
        // Home hears the selection as stored, with no substitution, so the composer's
        // send carries the same choice as the picker and the DB. Its conversation is the
        // admin's own and is not touched.
        let home_task: Task<Message> =
            Task::done(home::HomeMessage::WorkspaceChanged(name.to_string())).map(Message::Home);

        let surfaces = self.sync_workspace_surfaces();
        Task::batch([home_task, surfaces])
    }

    /// Push the resolved workspace to the three workspace-scoped surfaces — editor, footer git
    /// status and the change/diff view — and leave a page that stops resolving
    /// ([`Self::leave_unavailable_page`]). Nothing is substituted: an unresolved selection is
    /// never shown the personal workspace.
    ///
    /// The editor owns per-workspace tabs, so it is only pushed a real resolution and never torn
    /// down; the git status and diff view hold derived state, so they are cleared, dropping the
    /// watcher, the refresh loop and the diff tick. An unchanged resolution is a no-op — the
    /// map-reload path calls this on every CDC event.
    fn sync_workspace_surfaces(&mut self) -> Task<Message> {
        let resolved = self
            .resolved_workspace()
            .map(|(name, path)| (name.to_string(), path.to_string()));
        // The diff view is an overlay of the current page: unresolved, it is closed rather
        // than left open and empty, owning Escape and the diff shortcuts.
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

    /// Return to Home when the current page is one the dashboard no longer offers:
    /// [`Self::navigate_to`] refuses such a page, so leaving it open would show a page
    /// nothing can navigate to.
    fn leave_unavailable_page(&mut self) -> Task<Message> {
        if self.page_available(self.page) {
            return Task::none();
        }
        self.navigate_to(Page::Home)
    }

    /// Reload the full workspace map from storage: the applied map re-pushes the
    /// workspace-scoped surfaces and fills in the pre-boot personal default, but never
    /// picks the active project from itself ([`Message::WorkspacesReloaded`]).
    ///
    /// The read carries its generation because it retries for a second on a transient
    /// failure: a delayed failure could otherwise re-set the error over a newer read
    /// that already succeeded.
    fn reload_workspace_map(&mut self) -> Task<Message> {
        self.workspaces_reload_gen = self.workspaces_reload_gen.wrapping_add(1);
        let generation = self.workspaces_reload_gen;
        Task::perform(load_workspace_map(generation), std::convert::identity)
    }

    /// Apply the boot map read. There is no previous map to keep, so a failure leaves an
    /// empty map beside the failure, and the boot path completes either way. The Settings
    /// list is re-derived here, so it can never diverge from the map.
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

    /// Apply a post-ready map reload: a failed read keeps the map the live selection may
    /// still resolve against, recording the failure for the picker and the Settings list.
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

    /// Whether a dashboard-level overlay modal is open over the current page. Gates the
    /// editor's keyboard ownership and the dashboard's own shortcuts: the overlay covers the
    /// window, so those keys do nothing from under one. The provider picker is one of them —
    /// it covers the whole window. The board ticket modal is not included (it renders inside the
    /// Home page content, never the global overlay stack), and neither is `pending_stop`
    /// (rendered inside the Running Agents body).
    fn overlay_modal_open(&self) -> bool {
        self.provider_picker_open()
            || self.foreign_workspace.is_some()
            || self.show_diff_modal
            || self.show_update_confirm
            || self.git_state.is_modal_open()
    }

    /// Whether the provider picker covers the window: no footer, no page and no shortcut
    /// behind it is reachable until a choice is stored.
    fn provider_picker_open(&self) -> bool {
        self.provider_picker.is_some()
    }

    /// Keep the provider picker in step with the configuration, which is the one truth: the picker
    /// is the provider entry, so it opens while nothing is configured and closes once something is
    /// — a provider configured by the command line or the assistant's setup action while the window
    /// is open closes it too, and the onboarding's second step follows.
    fn sync_provider_gate(&mut self) -> Task<Message> {
        // A store in flight is about to settle the configuration; reading the rows it mirrors one
        // by one would close the picker on a half-applied choice.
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

    /// The Home page: the chat, and the ticket column beside it while the board has a
    /// ticket to show. The chat is the row's first child either way — a root that flipped
    /// shape with the column would be rebuilt, taking the chat's scroll position and the
    /// composer's caret and draft with it — and a lone fill portion still spans the row.
    fn home_page(&self) -> Element<'_, Message> {
        let home_view = self.home_state.view(self.draining).map(Message::Home);
        // Reset session from a right-click on empty space; per-bubble ContextMenus
        // (Copy message, see home.rs) capture the bubble ones.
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
            // The board's two bulk actions. Pausing is offered only when a queued
            // ticket is listed.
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

        // A fresh install opens on the provider picker: it covers the whole window — no footer,
        // no chat — and only the window's own close control stays reachable.
        if let Some(picker) = &self.provider_picker {
            return Self::window_chrome(picker.view().map(Message::ProviderPicker), false);
        }

        let content = match self.page {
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
            ),
        };

        // The corner control floats over the band [`Self::page_content`] leaves clear for it — the
        // band exists exactly where a control floats, and it dims with a dialog of the page's own.
        let corner = Self::floating_corner_control(self.page);
        let cleared = corner.is_some();
        let page = Self::page_content(content, cleared);
        let page: Element<'_, Message> = iced::widget::stack([
            page,
            if cleared && self.page_dialog_open() {
                Self::band_dim()
            } else {
                widgets::empty_stack_placeholder()
            },
        ])
        .into();
        let body = column![page, self.footer_bar()]
            .width(Length::Fill)
            .height(Length::Fill);
        let body: Element<'_, Message> = iced::widget::stack([
            body.into(),
            corner.unwrap_or_else(widgets::empty_stack_placeholder),
        ])
        .into();

        // Keep the Stack widget type stable across toast transitions: a type tag change
        // (Column ↔ Stack) makes Iced destroy the whole widget tree, losing scroll
        // positions, cursor state and everything else.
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

        // The picked workspace's view is the default; a sidebar ticket from another
        // project opens the read-only foreign view instead, mutually exclusive with it.
        // `sync_workspace_surfaces` closes the picked one when its resolution is lost and
        // never touches the foreign one.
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

        // The branch management dialog (small, centered).
        let branch_overlay: Element<'_, Message> = if self.git_state.is_modal_open() {
            let dialog = dialog::dialog_shell(self.git_state.view().map(Message::Git), 400.0, 24.0);
            widgets::modal_backdrop(dialog, Message::Git(git::GitMessage::CloseModal), 0.5)
        } else {
            widgets::empty_stack_placeholder()
        };

        let update_overlay: Element<'_, Message> = self.render_update_confirm();

        iced::widget::stack![body, diff_overlay, branch_overlay, update_overlay, overlay].into()
    }
}

/// Wrap dialog content in a modal overlay with a semi-transparent backdrop: 16px padding,
/// the standard dialog container style, centered at 80% width by a `FillPortion(1/8/1)`
/// row. The dialog rectangle claims its clicks ([`widgets::dialog_click_guard`]) so
/// interior clicks do not dismiss it, while the surrounding margin does.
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
/// `foreign_workspace` is `Some(name)` while it shows another project's commit: that view
/// is read-only and its Back button leaves it for the picked workspace, so the commit
/// header names the project — it must never be taken for the picked workspace's history.
fn render_diff_modal<'a>(
    diff_state: &'a diff::DiffState,
    foreign_workspace: Option<&'a str>,
    wrap: fn(diff::DiffMessage) -> Message,
) -> Element<'a, Message> {
    let viewing_commit = diff_state.is_viewing_commit();

    // Header: the commit message with its short hash for a historical commit, or
    // "Uncommitted changes" for the working tree.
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

/// Ticket sidebar on the right of the Home page: every workspace's non-archived
/// tickets, grouped by phase — absent entirely while there is none to show
/// ([`board::BoardState::has_nothing_to_show`]), so the chat takes the whole width.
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

/// The normal ticket list, partitioned into In Progress, Queued, Pending and Completed.
fn render_normal_ticket_list(board_state: &board::BoardState) -> Element<'_, Message> {
    // A failed list read must show in the body itself — otherwise a first failure
    // renders "Loading…" forever and a later one leaves a stale list looking current.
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
        // Window events are subscribed from the start, before boot completes — a close request
        // included, which must reach the dashboard in every state (see `close_window`).
        // Resized carries the start-up width decision ([`StartupWidth`]); a report that is not a
        // real placement or a real size — a minimized window's parked origin, its 0×0 — is
        // dropped by [`WindowGeometry::note_position`] and [`WindowGeometry::note_size`], and
        // `Opened` is what tells the window's own opening placement from a move, so the exit path
        // persists only geometry the owner chose (iced does not replay missed events). The
        // platform's quit requests are subscribed from the start for the same reason: it can ask
        // before boot has finished.
        let always_on = iced::Subscription::batch([
            window::resize_events()
                .map(|(id, size)| Message::WindowEvent(id, window::Event::Resized(size))),
            window::events().filter_map(|(id, event)| match &event {
                window::Event::Moved(_) | window::Event::FileDropped(_) => {
                    Some(Message::WindowEvent(id, event))
                }
                // The window is created after this subscription registers, so its first
                // `Opened` arrives here: macOS hides the title strip, Windows sets the icons, and
                // every platform records where the window actually opened.
                window::Event::Opened { position, .. } => {
                    Some(Message::WindowOpened(id, *position))
                }
                _ => None,
            }),
            window::close_requests().map(Message::CloseRequested),
            iced::Subscription::run(quit_requests_subscription),
            // The stop protocol, from the start like the quit asks: a drain that began during a
            // boot still has to reach the window when it ends, and one whose boot FAILED has no
            // drain-watch behind it at all, so this is the only place its end is observed.
            iced::Subscription::run(shutdown_subscription),
            // The ways into the window from outside it, subscribed from the start like the quit
            // asks: the tray menu's quit ends the process as a platform quit does, and a launch
            // asking for the window brings up even a booting one.
            iced::Subscription::run(window_requests_subscription),
        ]);
        if !self.ready {
            return always_on;
        }
        // The provider picker covers the window: no page's subscription — an editor shortcut, a
        // page tick — may act on a surface nobody can see. Only the gate and the window's own
        // events stay live; the page streams re-subscribe once the picker closes, though the chat
        // broadcast does not replay what arrived while it was down.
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
            // subscription at all — no tick and no tree ping may act on the workspace it
            // still holds in memory (its tabs are deliberately kept).
            if self.page_available(Page::Editor) {
                self.editor_state
                    .subscription(self.overlay_modal_open())
                    .map(Message::Editor)
            } else {
                iced::Subscription::none()
            },
            self.home_state.subscription().map(Message::Home),
            // The Automations page and the Settings custom-tools area re-read their source
            // while shown; the tick is page-gated so a page nobody is looking at reads nothing.
            match self.page {
                Page::Automations => iced::time::every(common::POLLED_LIST_REFRESH_INTERVAL)
                    .map(|_| Message::Automations(automations::AutomationsMessage::Tick)),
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
            // The standalone 60s remote-sync tick, which also recovers ref-only and
            // commit-only changes.
            iced::time::every(git::REMOTE_REFRESH_INTERVAL)
                .map(|_| Message::Git(git::GitMessage::PeriodicSyncTick)),
            // The provider gate: the picker opens while nothing is configured and closes once
            // something is, whichever route configured or removed it.
            provider_gate_tick(),
            // Board tickets from CDC deltas instead of a 1s full re-poll.
            iced::Subscription::run(board_change_subscription),
            // Workspaces change-stream subscription: a full map reload whenever a workspaces row
            // changes (or the stream lags / the baseline fires).
            iced::Subscription::run(workspaces_cdc_subscription),
            // Re-list the Settings users on a users/user_channels row change (or a lag —
            // a full re-list is its own recovery).
            iced::Subscription::run(users_cdc_subscription),
            iced::Subscription::run(user_channels_cdc_subscription),
            // Coalesces agent/non-agent registry, live transcript and voice-status
            // broadcasts into one re-render, driving Running Agents and the footer.
            iced::Subscription::run(runtime_change_subscription),
            // The diff state's own shortcuts and auto-refresh, only while its view is
            // open: the foreign view owns it while shown, so the two never both subscribe.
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

/// Emits [`Message::Shutdown`] when the shutdown token fires (self-update restart,
/// SIGTERM/SIGINT, the end of a drain) and [`Message::DrainStarted`] when the drain window
/// begins — the token does not fire on the first signal, so input needs a separate signal to
/// be disabled while the drain runs.
fn shutdown_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    iced::stream::channel(1, |mut output: mpsc::Sender<Message>| async move {
        let token = crate::shutdown::shutdown_token();
        // A drain always precedes the token in the two-signal protocol, but the token can
        // fire without a drain on the force-cancel paths.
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

/// Record `route` as the exit route where the ask has wording of its own — a platform quit
/// passes its label, a close passes `None`, which leaves the record alone. Nothing is shown
/// for it (see `shutdown::EXIT_TRIGGER`), so it is set for accuracy, not reporting.
fn record_exit_route(route: Option<&'static str>) {
    if let Some(route) = route {
        crate::shutdown::record_exit_trigger(route);
    }
}

/// The provider gate's clock (see [`Dashboard::sync_provider_gate`]): frequent enough that a
/// provider configured or removed elsewhere reaches the window within a second.
const PROVIDER_GATE_INTERVAL: Duration = Duration::from_secs(1);

fn provider_gate_tick() -> iced::Subscription<Message> {
    iced::time::every(PROVIDER_GATE_INTERVAL).map(|_| Message::ProviderCheck)
}

/// The window follows the pointer for the rest of the gesture: the shared action behind the footer,
/// the splash's chrome and the provider picker's heading.
#[cfg(any(target_os = "macos", target_os = "windows"))]
fn drag_window() -> Task<Message> {
    iced::window::latest().and_then(iced::window::drag)
}

/// Turns an ordinary platform quit — one of the asks [`Message::QuitRequested`] names — into
/// that message, from the channel the quit source fills
/// ([`crate::shutdown::install_stop_request_sources`], before iced runs).
fn quit_requests_subscription() -> impl futures_util::Stream<Item = Message> {
    use futures_util::SinkExt;
    use iced::futures::channel::mpsc;
    iced::stream::channel(1, |mut output: mpsc::Sender<Message>| async move {
        let Some(mut requests) = crate::shutdown::take_quit_requests() else {
            return;
        };
        while requests.recv().await.is_some() {
            // Backpressure, not a dropped request: the next quit gesture during a drain is
            // what forces the exit, so it must not be lost to a full channel.
            if output.send(Message::QuitRequested).await.is_err() {
                return;
            }
        }
    })
}

/// Turns the ways into the window from outside it into their messages: the tray icon's click and a
/// second launch's request bring it forward, the tray menu's item is an ordinary exit request.
/// Source: [`crate::window_requests`], filled before iced runs. The platform's handlers only
/// enqueue, so its menu tracking is never held up by the interface.
fn window_requests_subscription() -> impl futures_util::Stream<Item = Message> {
    use futures_util::SinkExt;
    use iced::futures::channel::mpsc;
    iced::stream::channel(1, |mut output: mpsc::Sender<Message>| async move {
        let Some(mut requests) = crate::window_requests::take() else {
            return;
        };
        while let Some(request) = requests.recv().await {
            // Backpressure, not a dropped gesture: the next quit during a drain is what
            // forces the exit, so it must not be lost to a full channel.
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

/// What a freshly created window still needs from its platform: macOS hides the title strip before
/// it is shown, Windows takes its taskbar and Alt-Tab icons.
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

/// Emits [`Message::RuntimeChanged`] (coalesced) when a source the GUI renders directly
/// changes: the agent registries, live transcript, voice status, the MCP status list, or the update
/// availability behind the update entry. Source warmed in `main` (see [`init_board_change_tx`]). A
/// burst of per-message and per-tool-call events collapses into one trailing message per
/// [`RUNTIME_REFRESH_COALESCE`] window — only "something changed" matters for a re-render.
fn runtime_change_subscription() -> impl futures_util::Stream<Item = Message> {
    common::coalesced_broadcast_producer(
        128,
        &crate::runtime_events::RUNTIME_EVENTS,
        RUNTIME_REFRESH_COALESCE,
        || Message::RuntimeChanged,
    )
}

/// Emits [`Message::Git`] with [`GitMessage::FileChanged`] when workspace files change, from
/// the watcher thread's non-blocking broadcast ([`init_board_change_tx`]).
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

/// Emits [`Message::Git`] with [`GitMessage::PipelineCommit`]: a ref-only change the watcher
/// never reports, going through [`GitState`]'s path-matched handler.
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

/// Emits [`BoardMessage::TicketChanged`] CDC deltas, or [`BoardMessage::BoardRefreshNeeded`]
/// after a lag that lost one. Source: [`crate::db::cdc`]'s tickets sender, warmed by
/// [`crate::gui::init_board_change_tx`].
fn board_change_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    common::broadcast_stream_producer(
        128,
        crate::db::cdc::ticket_sender_lock(),
        |output: &mut mpsc::Sender<Message>, event: Option<crate::db::cdc::ChangeEvent>| {
            Box::pin(async move {
                // Awaited send (backpressure): a full or lagged channel triggers a refresh
                // rather than silently dropping a delta.
                let msg = Message::Board(match event {
                    Some(ev) => board::BoardMessage::TicketChanged(Box::new(ev)),
                    None => board::BoardMessage::BoardRefreshNeeded,
                });
                let _ = futures_util::SinkExt::send(output, msg).await;
            })
        },
    )
}

/// Emits [`Message::WorkspacesCdcChanged`] for a full map reload, from
/// [`crate::db::cdc`]'s workspaces sender ([`init_board_change_tx`]).
///
/// It opens with one synthetic BASELINE event, so a full read happens at stream start. The
/// subscription lives only in the post-boot `ready` branch, so the baseline lands after `Boot`
/// set `ready` and is never swallowed by the pre-boot no-op. A delta and a lag both mean a
/// full reload, which is its own lag recovery.
fn workspaces_cdc_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    futures_util::stream::once(async { Message::WorkspacesCdcChanged }).chain(
        common::broadcast_stream_producer(
            128,
            crate::db::cdc::workspace_sender_lock(),
            |output: &mut mpsc::Sender<Message>, _event: Option<crate::db::cdc::ChangeEvent>| {
                Box::pin(async move {
                    // Awaited send (backpressure): a dropped reload trigger would leave
                    // the workspace picker stale until the next event.
                    let _ =
                        futures_util::SinkExt::send(output, Message::WorkspacesCdcChanged).await;
                })
            },
        ),
    )
}

/// Emits [`Message::UsersCdcChanged`] when a users row changes or the stream lags: the re-list
/// and the DB read-back that follow are each their own recovery.
///
/// It opens with one synthetic BASELINE event, like [`workspaces_cdc_subscription`]: a switch
/// written between the boot selection read and this stream's first poll would otherwise be
/// missed for the rest of the run. Source: [`crate::db::cdc`]'s users sender, warmed in `main`.
fn users_cdc_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    futures_util::stream::once(async { Message::UsersCdcChanged }).chain(
        common::broadcast_stream_producer(
            128,
            crate::db::cdc::users_sender_lock(),
            |output: &mut mpsc::Sender<Message>, _event: Option<crate::db::cdc::ChangeEvent>| {
                Box::pin(async move {
                    // Awaited send: a dropped trigger would leave the list stale
                    // until the next event (same rationale as the board stream).
                    let _ = futures_util::SinkExt::send(output, Message::UsersCdcChanged).await;
                })
            },
        ),
    )
}

/// Emits [`Message::UsersCdcChanged`] when a user_channels row changes or the stream lags (a
/// bind/unbind updates it). Source: [`crate::db::cdc`]'s user_channels sender, warmed in `main`.
fn user_channels_cdc_subscription() -> impl futures_util::Stream<Item = Message> {
    use iced::futures::channel::mpsc;
    common::broadcast_stream_producer(
        128,
        crate::db::cdc::user_channels_sender_lock(),
        |output: &mut mpsc::Sender<Message>, _event: Option<crate::db::cdc::ChangeEvent>| {
            Box::pin(async move {
                // Awaited send: a dropped trigger would leave the list stale until the
                // next event (same rationale as the board stream).
                let _ = futures_util::SinkExt::send(output, Message::UsersCdcChanged).await;
            })
        },
    )
}

/// A window action the app performs for itself, the platform's title bar being hidden on macOS
/// and Windows ([`Dashboard::footer_bar`], [`Dashboard::window_chrome`],
/// [`Dashboard::floating_window_control`]).
#[cfg(any(target_os = "macos", target_os = "windows"))]
#[derive(Debug, Clone, Copy)]
pub(crate) enum WindowAction {
    /// The window follows the pointer: a press none of the surface's own entries claimed starts
    /// this.
    Drag,
    /// The platform's own close, which on these platforms hides the window
    /// ([`Dashboard::close_window`]).
    Close,
}

/// One footer entry: the element it draws and the width it takes. iced measures nothing for us,
/// so each entry reports its own width and [`footer_plan`] drops whole entries until what is left
/// fits the window.
struct FooterEntry<'a> {
    width: f32,
    element: Element<'a, Message>,
}

/// The footer's entries at one render, grouped by the order [`footer_plan`] gives them up.
struct FooterParts<'a> {
    /// The entries that are never dropped: Settings, the update entry when one is offered, and
    /// the "Workspaces unavailable" pill when the picker's read failed.
    head: Vec<FooterEntry<'a>>,
    /// The workspace picker's own width, or `None` when there is no picker to draw. The control is
    /// built from the plan, because the plan may shorten its label.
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

/// What the footer draws at a given window width.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FooterPlan {
    /// The workspace picker's control width, shortened only when nothing else is left to give.
    picker: Option<f32>,
    toggles: bool,
    git: bool,
    voice: bool,
}

impl FooterParts<'_> {
    /// The footer's width under `plan`: its side padding, the entries it keeps and their spacings.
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

/// What the footer draws at `width` px, giving way in the order of sacrifice: the git block and
/// the voice status first, then the two pipeline switches, and only then the picker's own label.
/// The protected entries — Settings, the update entry, the "Workspaces unavailable" pill and the
/// running-agent badges — are never dropped, so a window too narrow for even those shortens the
/// picker down to its own minimum footprint instead of losing one of them.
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
    // Nothing else is left to give: the picker takes whatever the protected entries leave, the
    // gap that separates it from them included — a plan that ignores that gap overflows by it.
    // Narrowed this way the menu's background narrows with the control, but its entries are drawn
    // at their own width, so no workspace name is cut.
    let rest = parts.width(&FooterPlan {
        picker: Some(0.0),
        ..plan
    });
    let available = (width - rest).max(0.0);
    // The picker is how the owner switches project, so it never disappears: below its own
    // minimum footprint it keeps that footprint and the shortened label.
    plan.picker = plan
        .picker
        .map(|natural| natural.min(available.max(WORKSPACE_PICKER_WIDTH)));
    plan
}

impl Dashboard {
    /// The dim over the band above the page while one of the page's own dialogs is open: the
    /// page's backdrop stops where its content starts, so the band would otherwise stay bright.
    ///
    /// Its opacity is the `0.5` of [`widgets::modal_backdrop`]'s standard backdrop, which every page
    /// passes at its own call site — the two must agree or the seam returns. A dialog that dims
    /// lighter (the editor's quick-open and global search use `0.4`) leaves the band a shade darker
    /// than the page behind it. The band itself takes no press: it is the window's chrome above the
    /// page, not the page's backdrop, so a click there dismisses nothing.
    fn band_dim() -> Element<'static, Message> {
        container(Space::new())
            .width(Length::Fill)
            .height(Length::Fixed(WINDOW_CONTROL_HEIGHT))
            .style(|_theme: &iced::Theme| container::Style {
                background: Some(iced::Background::Color(iced::Color::from_rgba(
                    0.0, 0.0, 0.0, 0.5,
                ))),
                ..container::Style::default()
            })
            .into()
    }

    /// The page's own content, under a band the height of the floating corner control
    /// ([`WINDOW_CONTROL_HEIGHT`]) when `cleared` — the pages a control floats over — so the corner
    /// it occupies holds no control the owner needs. The band is the page's own background, and the
    /// page keeps its full width.
    fn page_content(content: Element<'_, Message>, cleared: bool) -> Element<'_, Message> {
        if !cleared {
            return content;
        }
        container(content)
            .width(Length::Fill)
            .height(Length::Fill)
            .padding(iced::Padding {
                top: WINDOW_CONTROL_HEIGHT,
                ..iced::Padding::ZERO
            })
            .style(theme::base_container_style)
            .into()
    }

    /// A view with no footer — the start-up splash, a failed boot, the provider picker — with the
    /// window's own chrome above it: its control at the top. `draggable` adds the whole-surface
    /// drag area the splash wants; the picker, full of fields, keeps presses for carets and drags
    /// by its heading instead.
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
    /// chat, and on the chat the hide control where the platform has one. The two never share a
    /// page.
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

    /// The window's hide control, floating over the chat's top-left corner where the title bar is
    /// hidden: the only in-app way to hide the window, so the chat is where it lives. Its box is
    /// [`WINDOW_CONTROL_WIDTH`] by [`WINDOW_CONTROL_HEIGHT`] — the corner [`Self::page_content`]
    /// leaves clear — so its pressable area never reaches the page's own controls. The platform
    /// rounds the window's own corner over it, and the control rounds its opposite corner with the
    /// same radius ([`theme::window_control_button`]).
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

    /// The back button: the chat's corner on every other page, shaped exactly like the hide control
    /// it replaces there — the same box, the same corner treatment
    /// ([`theme::window_control_button`]). It presses what Escape presses
    /// ([`Self::process_escape`]), so a page's own dialog closes before the chat is reached.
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

    /// The window's chrome — the start-up splash, a failed boot — with the cross: the app does
    /// not run there, so the press quits. Inset from the corner far enough to sit clear of the
    /// window's rounded edge.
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

    /// The pipeline's two switches — the only in-window ones — while a workspace resolves.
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

    /// The failure the footer picker must show in place of its dropdown: a failed map read
    /// that left nothing to pick. A read that failed but kept a usable map keeps the working
    /// picker — the Settings list shows that failure.
    fn picker_failure<'a>(&'a self, options: &[widgets::PickOption]) -> Option<&'a str> {
        if options.is_empty() {
            self.workspaces_error.as_deref()
        } else {
            None
        }
    }

    /// Footer workspace picker: managed workspaces only, persisted by
    /// [`Self::select_workspace`]. It is offered even for a single workspace, since this is the
    /// only place a workspace is chosen, and `width` is its own unless the footer's plan had to
    /// shorten it. A failed read with nothing to pick leaves the static, non-selectable
    /// "Workspaces unavailable" pill [`Self::footer_parts`] draws in its place.
    fn render_workspace_picker(
        &self,
        options: &[widgets::PickOption],
        width: f32,
    ) -> Element<'_, Message> {
        // A dangling persisted value renders no highlight; a personal selection renders the
        // placeholder.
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

    /// The self-update confirmation modal (opened by [`Message::UpdateBot`], confirmed by
    /// [`Message::ConfirmUpdate`]), or a type-stable placeholder when closed.
    ///
    /// Its text is the real sequence: the update runs in the background while the system keeps
    /// working, then in-flight work drains, databases are checkpointed, and the app restarts
    /// and resumes. The window closing is the success signal.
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

    /// One footer entry: `glyph` in `theme::TEXT_24` and `color`, its tooltip above, its press.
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

    /// The self-update entry: the refresh glyph, its tooltip and its press (none while an update
    /// is in flight), or `None` when no update is offered.
    ///
    /// Visibility comes entirely from the shared availability cache, with no platform gate: a
    /// downloaded copy puts this system's ready-made file at the standard location everywhere,
    /// and replacing a file in use is the platform's own rename-aside.
    fn footer_update_entry() -> Option<FooterEntry<'static>> {
        let availability = crate::self_update::update_availability();
        // Shown while an update is in flight even if `available` was transiently clobbered,
        // so "Updating…" is never hidden mid-update.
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

    /// One sync metric: its glyph and its count.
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
    /// commits a pull would take from the branch's update source.
    ///
    /// Shown whenever there is anything to push or pull — a pushable branch is never hidden
    /// because its upstream is fetch-only or absent, and a destination that could not be asked
    /// reports the commits it carries — and whenever no remote can take the branch, so it can
    /// say why; a branch with somewhere to push and nothing to move hides it. The pull metric
    /// appears only when pressing would pull, since a publish skips the update step. Icons are
    /// lucide at 16px, the number text's size, so all elements share a baseline.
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

    /// The sync control's metrics: the commits a push would carry and, when pressing would pull,
    /// the commits a pull would take; a branch with nowhere to push says so instead.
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
        // The spacer separates the push count from the pull count; with nothing to push the
        // row starts at the pull metric, so it must not lead.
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

    /// The sync control's tooltip: what pressing would move, and why nothing can move when the
    /// branch has nowhere to push.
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
                    // Reaching the remote and being told no is not the same as not reaching
                    // it: the classified reason says which, and a probe that never ran
                    // claims nothing.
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

    /// The git diff stats button (+X/−Y, clickable -> diff modal), `None` when there are no
    /// changes to report (nor any oversized/binary untracked file or cap omission).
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

    /// The git block: divider, branch, sync, diff stats. `None` while nothing is resolved —
    /// the path [`Self::sync_workspace_surfaces`] owns *is* the resolution.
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

    /// Roles with agents running and how many of each, ordered by role name — the one grouping
    /// every running-agent indicator is built from.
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

    /// One role's badge: its icon in its badge colour, `×N` once more than one agent of the role
    /// runs, and the width it takes in the footer's indicator row, which the width plan needs.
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

    /// The footer's running-agent indicators, one per running role; empty when no agent runs.
    fn footer_agent_entries() -> Vec<FooterEntry<'static>> {
        Self::running_roles()
            .into_iter()
            .map(|(role, count)| Self::running_role_indicator(role, count))
            .collect()
    }

    /// The wording for a [`VoiceStatus`], drawn by the footer's own label without the glyph
    /// [`Self::voice_status_icon`] draws. `None` for a plain voice-off, which the footer hides;
    /// [`VoiceStatus::ReenrollRequired`] keeps its label even though the toggle is off, because it
    /// names the action the owner has to take.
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

    /// The footer's compact voice status: the glyph in front of its wording, `None` while there
    /// is nothing to report (an idle listener is the normal condition). A [`VoiceStatus::Error`]
    /// shows the actual error string.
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

    /// The glyph in front of a [`VoiceStatus`]: `ear`, or `pen-line` while transcribing.
    fn voice_status_icon(
        status: &VoiceStatus,
    ) -> iced::widget::text::Text<'static, iced::Theme, iced::Renderer> {
        if matches!(status, VoiceStatus::Transcribing) {
            lucide::pen_line::<iced::Theme, iced::Renderer>()
        } else {
            lucide::ear::<iced::Theme, iced::Renderer>()
        }
    }

    /// The footer's entries at this render, with the widths [`footer_plan`] decides on.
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

    /// The footer's stand-in for the workspace picker when the workspace read failed: a static
    /// status pill. It is not a label that can shorten, so it keeps its width with the protected
    /// entries rather than being clamped by [`footer_plan`].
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

    /// The footer bar: shown with the chat and with every page, and — where the title bar is
    /// hidden — the window's drag surface.
    fn footer_bar(&self) -> Element<'_, Message> {
        let footer = iced::widget::responsive(move |size| self.footer_view(size.width))
            .height(Length::Fixed(FOOTER_HEIGHT));
        // The bar's own empty space — its side padding and the gaps between entries — drags the
        // window: a press one of its entries claims never reaches the area, so the picker, the
        // switches and every other control keep their clicks.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        return mouse_area(footer)
            .on_press(Message::WindowAction(WindowAction::Drag))
            .into();
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        footer.into()
    }

    /// The footer at `width` px: Settings and the update entry, the workspace picker, the two
    /// pipeline switches, the git block and the voice status from the left, the running-agent
    /// indicators at the right. [`footer_plan`] decides which of them this width can hold.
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
        // The voice status sits beside the left row rather than in it: it carries its own side
        // padding, so it takes no gap of the row's.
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
    /// Whether a geometry was actually read from the state file rather than falling back to
    /// [`WindowState::default`]: a saved geometry opens as it was saved — only where it still
    /// lands on a monitor, and only when it is a placement at all ([`Self::is_fresh_origin`]) —
    /// and a fresh one as [`WindowState::opening_size`] derives it.
    #[serde(skip)]
    restored: bool,
}

impl WindowState {
    /// The origin as saved (a fresh window's own value when nothing was saved).
    #[expect(clippy::cast_precision_loss)]
    const fn origin(&self) -> iced::Point {
        iced::Point::new(self.x as f32, self.y as f32)
    }

    /// Whether the state file's position is the value a window has before any was reported — the
    /// point the exit path writes when the owner never moved a fresh window. It is not a placement,
    /// so a file holding it opens the way a fresh window does rather than somewhere derived from it.
    const fn is_fresh_origin(&self) -> bool {
        self.x == -1 && self.y == -1
    }

    /// The origin the window opens at: the saved one when it lies on a monitor that exists now, the
    /// primary monitor's work area corner when it does not, and a fresh window's own value
    /// otherwise — a position that was never reported is not a placement. An unreadable monitor
    /// list leaves the saved value as it is.
    fn opening_origin(&self, desktop: &screen::Desktop) -> iced::Point {
        if !self.restored || self.is_fresh_origin() || desktop.contains(self.origin()) {
            return self.origin();
        }
        desktop.fallback_origin().unwrap_or_else(|| self.origin())
    }

    /// The window's opening position ([`Self::opening_origin`]).
    #[must_use]
    pub fn position(&self, desktop: &screen::Desktop) -> iced::window::Position {
        iced::window::Position::Specific(self.opening_origin(desktop))
    }

    /// Whether the state file holds a size the owner left: a window minimized before it quit was
    /// saved at 0×0, which is no size at all.
    const fn has_saved_size(&self) -> bool {
        self.restored && self.width > 0.0 && self.height > 0.0
    }

    /// The size the window opens at: a saved geometry exactly as saved, a fresh one from
    /// [`fresh_size`] without the ticket column's share, so the chat's line length is the one it
    /// has beside the column (the board's first read then settles the one width decision,
    /// [`StartupWidth`]). A saved size that is no size at all opens as a fresh window does.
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

/// The share of the screen's work area a fresh window may take on either side; the minimum below
/// wins over it.
const WORK_AREA_SHARE: f32 = 0.8;

/// The window's minimum size, shared with the platform settings so neither the width
/// [`WindowState::opening_size`] derives nor [`fresh_size`]'s cap goes below a usable window.
pub const MIN_WINDOW_WIDTH: f32 = 800.0;
pub const MIN_WINDOW_HEIGHT: f32 = 500.0;

/// The fresh window's size with its ticket column: the default, capped to [`WORK_AREA_SHARE`] of
/// the screen's work area on each side — the minimum wins over the cap — and left uncapped where
/// the platform reports no work area.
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

/// The width the ticket column takes of a window `width` px wide: its portion of the content
/// area, which is what the chat gains back when the column is absent.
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

/// How long after a look at the monitor list another rejected report waits before looking again: a
/// drag that leaves every monitor reports many positions, and a display attached during it must
/// still be found.
const MONITOR_REREAD: Duration = Duration::from_secs(1);

/// Whether two reported origins are the same spot: the platform rounds the logical point it was
/// given to whole device pixels, so its own echo can differ by less than one.
fn same_spot(a: iced::Point, b: iced::Point) -> bool {
    (a.x - b.x).abs() < 1.0 && (a.y - b.y).abs() < 1.0
}

/// Reload the full workspace map from the store (CDC workspaces event, stream lag, toggle
/// completion, a settings add/delete). A transient read failure — the one scoped retry in this
/// path — is retried once after a short delay; if that fails too,
/// [`Message::WorkspacesReloadFailed`] keeps the current map and renders the failure.
async fn load_workspace_map(generation: u64) -> Message {
    // A transient read failure: retry once after a short delay, then report it while
    // keeping the current map.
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

/// Resolve the boot selection against a freshly loaded map: the stored name when it is an
/// existing project, otherwise [`crate::users::fallback_workspace_name`]'s pick (the one a
/// deletion makes too), otherwise the personal name, the answer only when the map has no project.
///
/// `prev_selection` is [`crate::users::resolve_selected_workspace_name`]'s answer, so `None` is
/// a failed read: it resolves like any unusable value (the boot must complete) and only decides
/// whether the pick is stored.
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
/// (`users.selected_workspace`, the single source of truth) via
/// [`crate::users::resolve_selected_workspace_name`]: an empty or dangling selection lands on a
/// project whenever one exists, the personal name only when none does.
///
/// `remember` is set when a successful stored-selection read differs from the resolved pick
/// ([`Message::BootWorkspaces`]). The read travels to [`Dashboard::apply_boot_workspaces`]
/// as-is: a failed boot read completes with an empty map, but the picker / Settings list render
/// the failure. `generation` is captured at dispatch, so a reload that answered supersedes it.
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

/// Read the admin's stored active workspace back from the DB (NULL/personal yields the
/// canonical `personal:{user}`). `None` — the read failed; the live selection is kept.
async fn read_active_workspace() -> Option<String> {
    crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME).await
}

/// The footer picker's width as it has always been: the floor a grown picker never goes under,
/// and the whole width of the failure pill, which lists no names to measure.
const WORKSPACE_PICKER_WIDTH: f32 = 140.0;

/// The footer picker's text size, pinned because the width is measured at it — the render and the
/// measurement must not drift apart.
const WORKSPACE_PICKER_TEXT_SIZE: f32 = theme::TEXT_16;

/// The footer picker's padding (vertical, horizontal). The width is measured against the
/// horizontal rung, so the two cannot drift apart.
const WORKSPACE_PICKER_PADDING: [f32; 2] = [theme::PAD_4, theme::PAD_8];

/// The width the footer picker takes for `options`: the widest name it lists decides it, so the
/// selected name neither wraps in the closed control nor spills outside it, and the open menu's
/// own width follows the control's. A pick_list draws its label beside one text-size of handle
/// inside its horizontal padding, so the label plus that allowance is the whole control. Below
/// [`WORKSPACE_PICKER_WIDTH`] it keeps today's footprint. The placeholder is not measured: it is
/// not a workspace name.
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

/// The footer picker's options from the managed-workspace map, sorted by name; a personal
/// workspace is never an option.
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

/// Reveal a path in the platform's file manager: Finder on macOS, Explorer on Windows, the
/// containing folder on Linux (where `xdg-open` has no select verb). A directory works too —
/// macOS and Windows select it in its parent, Linux opens that parent. The launchers report
/// success and failure unreliably, so their outcome is never trusted.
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

/// Open an address with the platform's own handler (fire-and-forget). The address is handed
/// over as data — never to something that reads it as a command line.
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
/// `ShellExecuteExW` resolves it against the registered protocol and file associations and
/// takes it whole in `lpFile`, with `lpParameters` and `lpVerb` NULL (forcing `open` would
/// change what some addresses do), so `&`, `^`, `%`, `"`, `?`, `|` or a space in it is data,
/// never a command or an argument — `SEE_MASK_DOENVSUBST` is left out so `%NAME%` is not
/// expanded either. The launch runs on a detached throw-away thread, since the call is
/// synchronous and `open_url` runs on the iced event-loop thread, which must not wait on the
/// shell. An empty or whitespace-only address is not an address: nothing may be launched.
#[cfg(target_os = "windows")]
fn shell_open(address: &str) {
    if address.trim().is_empty() {
        return;
    }
    let address = address.to_owned();
    // The NUL-terminated UTF-16 spelling the Win32 API takes; an interior NUL would end the
    // string the shell sees.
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
/// apartment was just initialised: the single-threaded one the API documents for itself, which
/// some shell extensions require. Returns the `GetLastError` code when the shell did not open
/// the address.
///
/// `SEE_MASK_NOASYNC` is the one `fMask` flag needed: the API requires it of a caller without a
/// message loop that does not outlive the call. No `SEE_MASK_*` suppression flag is set —
/// whatever the shell shows for an address it cannot open is its own, and the code is logged.
#[cfg(target_os = "windows")]
fn shell_execute_address(address: &[u16]) -> Option<u32> {
    use windows_sys::Win32::Foundation::{FALSE, GetLastError};
    use windows_sys::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
    };
    use windows_sys::Win32::UI::Shell::{SEE_MASK_NOASYNC, SHELLEXECUTEINFOW, ShellExecuteExW};
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

    // `CoInitializeEx` takes the flags as an unsigned word, while `windows-sys` types the
    // constants as the signed `COINIT` alias.
    let coinit = u32::try_from(COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)
        .expect("COINIT flags are small positives");
    // SAFETY: `pv_reserved` is required to be null, and the apartment is the one
    // the API's own documentation names.
    let apartment = unsafe { CoInitializeEx(std::ptr::null(), coinit) };
    // SAFETY: all-zero is this struct's "nothing optional set" form. `cbSize`,
    // `fMask`, `lpVerb`, `lpFile`, `lpParameters` and `nShow` are written below;
    // every remaining member is an output, or an optional input whose NULL/zero
    // means "not set".
    let mut info: SHELLEXECUTEINFOW = unsafe { std::mem::zeroed() };
    info.cbSize = u32::try_from(std::mem::size_of::<SHELLEXECUTEINFOW>())
        .expect("shell execute info fits in u32");
    info.fMask = SEE_MASK_NOASYNC;
    info.lpVerb = std::ptr::null();
    info.lpFile = address.as_ptr();
    info.lpParameters = std::ptr::null();
    info.nShow = SW_SHOWNORMAL;
    // SAFETY: `info` is fully initialised and its `lpFile` borrows `address`,
    // which outlives the call.
    let failed = unsafe { ShellExecuteExW(&raw mut info) } == FALSE;
    // SAFETY: `GetLastError` takes no arguments, and it is read before any other
    // call can overwrite the error the failed launch set.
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

    /// The map a workspace read reports for a comma-separated `names` list.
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

    fn map_keys(dash: &Dashboard) -> Vec<&str> {
        let mut keys: Vec<&str> = dash.workspaces.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }

    fn resolved_pair(dash: &Dashboard) -> Option<(String, String)> {
        dash.resolved_workspace()
            .map(|(name, path)| (name.to_string(), path.to_string()))
    }

    fn assert_workspace_state(
        dash: &Dashboard,
        selection: Option<&str>,
        workspaces: &str,
        name: &str,
    ) {
        let selected = dash.selected_workspace_name.as_deref();
        assert_eq!(selected, selection, "case {name}");
        let keys = map_keys(dash);
        assert_eq!(keys.join(","), workspaces, "case {name}");
        let resolved = selection
            .filter(|selected| keys.contains(selected))
            .map(|selected| (selected.to_string(), format!("/p/{selected}")));
        assert_eq!(resolved_pair(dash), resolved, "case {name}");
        assert_eq!(dash.pushed_workspace, resolved, "case {name}");
        let options = managed_workspace_options(&dash.workspaces);
        let error = dash.workspaces_error.as_deref();
        let picker = options.is_empty().then_some(error).flatten();
        assert_eq!(dash.picker_failure(&options), picker, "case {name}");
    }

    fn empty_board() -> board::BoardMessage {
        board::BoardMessage::Refreshed {
            tickets: Vec::new(),
            generation: 0,
        }
    }

    fn board_with_a_ticket() -> board::BoardMessage {
        board::BoardMessage::Refreshed {
            tickets: vec![TicketFixture::new("T-1", TicketPhase::Backlog).build()],
            generation: 0,
        }
    }

    fn failed_board() -> board::BoardMessage {
        board::BoardMessage::RefreshError {
            error: "db down".to_string(),
            generation: 0,
        }
    }

    fn resize(width: f32, height: f32) -> Message {
        Message::WindowEvent(
            iced::window::Id::unique(),
            window::Event::Resized(iced::Size::new(width, height)),
        )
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

    fn reloaded(names: &str, generation: u64) -> Message {
        Message::WorkspacesReloaded {
            workspaces: ws_map(names),
            generation,
        }
    }

    fn reload_failed(error: &str, generation: u64) -> Message {
        Message::WorkspacesReloadFailed {
            error: error.to_string(),
            generation,
        }
    }

    fn workspace_deleted(removed: &str, moved_to: Option<&str>) -> Message {
        let done = (removed.to_string(), moved_to.map(str::to_string));
        let result = workspaces::WorkspacesMessage::DeleteResult(Ok(done));
        Message::Settings(settings::SettingsMessage::WorkspaceMsg(result))
    }

    fn assert_surfaces(dash: &mut Dashboard, shown: bool, name: &str) {
        if shown {
            assert!(dash.resolved_workspace().is_some(), "case {name}");
            assert!(dash.footer_git_entry().is_some(), "case {name}");
            assert!(dash.page_available(Page::Editor), "case {name}");
            let _ = dash.open_diff_modal(None);
            assert!(dash.show_diff_modal, "case {name}");
            return;
        }
        assert_eq!(dash.resolved_workspace(), None, "case {name}");
        assert!(!dash.page_available(Page::Editor), "case {name}");
        assert!(dash.page_available(Page::Home), "case {name}");
        assert_eq!(dash.page, Page::Home, "case {name}: left for Home");
        let _ = dash.navigate_to(Page::Editor);
        assert_eq!(dash.page, Page::Home, "case {name}: and stays");
        assert!(dash.footer_git_entry().is_none(), "case {name}");
        assert_eq!(dash.pushed_workspace, None, "case {name}");
        let _ = dash.open_diff_modal(None);
        assert!(!dash.show_diff_modal, "case {name}: no change view");
    }

    /// The start-up width: settled once, and only by a board read that applied.
    #[test]
    fn start_up_width_cases() {
        enum Drive {
            /// The outcome reaches the board state alone, as a dispatched read's does.
            Direct(board::BoardMessage),
            /// A board read delivered through the dashboard.
            Outcome(board::BoardMessage),
            /// A resize delivered through the dashboard.
            Resize(f32, f32),
            /// A newer read is dispatched, so the outcome that follows is stale.
            Refresh,
        }
        use Drive::*;
        let default = Some(iced::Size::new(DEFAULT_WINDOW_WIDTH, DEFAULT_WINDOW_HEIGHT));
        let saved = WindowState {
            width: 1000.0,
            height: 700.0,
            x: 10,
            y: 10,
            restored: true,
        };
        for (name, window, steps, expected) in [
            (
                "an empty board fits the narrow opening",
                None,
                vec![Direct(empty_board())],
                ("awaiting", None),
            ),
            (
                "a drawn column takes the width back",
                None,
                vec![Direct(board_with_a_ticket())],
                ("awaiting", default),
            ),
            (
                "a failed read keeps the width",
                None,
                vec![Direct(failed_board())],
                ("awaiting", default),
            ),
            (
                "a read that applied settles it",
                None,
                vec![Outcome(empty_board())],
                ("settled", None),
            ),
            (
                "a stale outcome decides nothing",
                None,
                vec![Refresh, Outcome(empty_board())],
                ("awaiting", default),
            ),
            (
                "the rounded width stays owed",
                None,
                vec![Resize(857.0, 760.0), Resize(857.0, 760.0)],
                ("owed", default),
            ),
            (
                "a height-only drag is not a width",
                None,
                vec![Resize(857.0, 760.0), Resize(857.0, 700.0)],
                ("owed", Some(iced::Size::new(DEFAULT_WINDOW_WIDTH, 700.0))),
            ),
            (
                "a width the user drags is the user's",
                None,
                vec![Resize(857.0, 760.0), Resize(900.0, 760.0)],
                ("settled", None),
            ),
            (
                "a saved geometry is its own answer",
                Some(saved),
                vec![Outcome(board_with_a_ticket())],
                ("settled", None),
            ),
        ] {
            let window = window.unwrap_or_default();
            let mut dash = Dashboard::loading(&window, &screen::Desktop::default());
            dash.ready = true;
            assert_eq!(dash.geometry.size, window.opening_size(None), "case {name}");
            for step in steps {
                match step {
                    Direct(read) => drop(dash.board_state.update(read)),
                    Outcome(read) => drop(dash.update(Message::Board(read))),
                    Resize(width, height) => drop(dash.update(resize(width, height))),
                    Refresh => drop(dash.board_state.refresh()),
                }
            }
            let state = match dash.geometry.startup_width {
                StartupWidth::Settled => "settled",
                StartupWidth::AwaitingReport => "awaiting",
                StartupWidth::Owed => "owed",
            };
            let taken = dash.take_startup_width();
            assert_eq!((state, taken), expected, "case {name}");
            assert_eq!(dash.take_startup_width(), None, "case {name}: once");
        }
    }

    /// The start-up width's target is the fresh size, so the work area's cap reaches the widen too.
    #[test]
    fn the_start_up_width_follows_the_work_area() {
        let desktop = screen::Desktop {
            monitors: None,
            work_area: Some(iced::Rectangle {
                x: 0.0,
                y: 0.0,
                width: 1400.0,
                height: 900.0,
            }),
        };
        let mut dash = Dashboard::loading(&WindowState::default(), &desktop);
        dash.ready = true;
        // The narrow opening: 1120 - 1120 * 3/10, under the minimum width's floor.
        let opening = dash.geometry.size;
        assert!(
            (opening.width - MIN_WINDOW_WIDTH).abs() < 0.01
                && (opening.height - 720.0).abs() < 0.01,
            "{opening:?}"
        );
        drop(dash.board_state.update(board_with_a_ticket()));
        assert_eq!(
            dash.take_startup_width(),
            Some(iced::Size::new(1120.0, 720.0)),
            "the capped widen"
        );
    }

    /// The monitors a test desktop has, primary first: the primary at the origin with a menu bar
    /// above its work area, one to its left with a negative origin, and one to its right.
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

    /// A window whose geometry was read from the state file.
    fn saved_at(x: i32, y: i32) -> WindowState {
        WindowState {
            width: 1000.0,
            height: 700.0,
            x,
            y,
            restored: true,
        }
    }

    /// A saved position opens where it was saved, on every monitor of the desktop — the one with a
    /// negative origin and the second monitor included.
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

    /// A saved position on no monitor at all opens at the primary work area's own corner.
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

    /// A monitor list we could not read leaves the saved position as it is: a window is never moved
    /// because we could not ask where the monitors are. A readable list with no work area still
    /// moves a rejected position onto the primary monitor, which is the first of the list.
    #[test]
    fn an_unreadable_monitor_list_keeps_the_saved_position() {
        let saved = iced::Point::new(100.0, 4000.0);
        let window = saved_at(100, 4000);
        let unreadable = screen::Desktop {
            monitors: None,
            ..desktop()
        };
        assert_eq!(window.opening_origin(&unreadable), saved, "no monitor list");
        let no_work_area = screen::Desktop {
            monitors: desktop().monitors,
            work_area: None,
        };
        assert_eq!(
            window.opening_origin(&no_work_area),
            iced::Point::new(0.0, 0.0),
            "the primary monitor's own corner"
        );
    }

    /// A position that was never reported is not a placement: a fresh window — and a state file
    /// holding the value the exit path writes for one — keeps the value it opens at today rather
    /// than the work area's corner.
    #[test]
    fn a_fresh_window_keeps_its_own_placement() {
        let fresh = iced::Point::new(-1.0, -1.0);
        assert_eq!(
            WindowState::default().opening_origin(&desktop()),
            fresh,
            "a fresh window's value"
        );
        assert_eq!(
            saved_at(-1, -1).opening_origin(&desktop()),
            fresh,
            "a file the exit path wrote for a window nobody moved"
        );
    }

    /// The place Windows parks a minimized window is not a position the owner chose.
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
        /// window opened, which the platform cannot be asked for from a test thread.
        static ATTACHED: std::cell::RefCell<Option<screen::Desktop>> =
            const { std::cell::RefCell::new(None) };
    }

    /// The read a test installs: [`ATTACHED`] when it set one, and an unreadable list otherwise.
    fn attached() -> screen::Desktop {
        ATTACHED
            .with(|slot| slot.borrow().clone())
            .unwrap_or_default()
    }

    /// A report outside the cached monitors asks the platform for the list again — a display
    /// attached since is not in the start-up snapshot — and the look is throttled rather than
    /// taken once: the drag that leaves every monitor reports many positions, and a display
    /// attached while it is under way must still be found.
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
        // last known, never accepted because no list came back.
        ATTACHED.with(|slot| *slot.borrow_mut() = None);
        drop(dash.update(moved(9000.0, 9000.0)));
        assert_eq!(
            dash.geometry.position, on_the_new_display,
            "an unreadable list leaves the cached one in place"
        );
    }

    /// The look is throttled: the rest of a drag that leaves every monitor does not ask again, and
    /// a recorded move arms the next look.
    #[test]
    fn the_look_at_the_monitor_list_is_throttled() {
        let mut dash = Dashboard::loading(&saved_at(100, 200), &desktop());
        dash.geometry.read_monitors = attached;
        drop(dash.update(opened(Some(iced::Point::new(100.0, 200.0)))));
        // A look that has only just happened: the throttle holds whatever the clock does while the
        // test runs, so the assertion does not rest on two updates landing inside one second.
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

    /// A minimized window reports 0×0, which is not a size the owner chose.
    #[test]
    fn a_zero_size_report_does_not_replace_the_size() {
        let size = iced::Size::new(1000.0, 700.0);
        let mut dash = Dashboard::loading(&saved_at(100, 200), &screen::Desktop::default());
        assert_eq!(dash.geometry.size, size, "the saved size");
        drop(dash.update(resize(0.0, 0.0)));
        assert_eq!(dash.geometry.size, size, "before the window opened");
        drop(dash.update(opened(Some(iced::Point::new(100.0, 200.0)))));
        drop(dash.update(resize(0.0, 0.0)));
        assert_eq!(dash.geometry.size, size, "and after it opened");
    }

    /// A state file written before this rule existed for a window minimized before quitting holds
    /// a 0×0 size. That is no size at all: the window opens as a fresh one does — and the exit path
    /// then heals the file with the size it really has. The position in the same file is still a
    /// placement.
    #[test]
    fn a_poisoned_zero_size_opens_as_a_fresh_window_does() {
        let poisoned = WindowState {
            width: 0.0,
            height: 0.0,
            x: 100,
            y: 200,
            restored: true,
        };
        let desktop = desktop();
        let work_area = desktop.work_area_size();
        assert!(
            !poisoned.has_saved_size(),
            "0×0 is not a size the owner left"
        );
        assert_eq!(
            poisoned.opening_size(work_area),
            WindowState::default().opening_size(work_area),
            "the size a fresh window opens with"
        );
        assert_eq!(
            poisoned.opening_origin(&desktop),
            iced::Point::new(100.0, 200.0),
            "the position beside it is still a placement"
        );
        assert!(
            matches!(
                Dashboard::loading(&poisoned, &desktop)
                    .geometry
                    .startup_width,
                StartupWidth::AwaitingReport
            ),
            "a window with no saved size gets the fresh window's width dance"
        );
    }

    /// The platform reports its own opening placement again right after creating the window; that
    /// echo is not a move, so a saved position that could not be used is not overwritten by the
    /// fallback the window actually opened at.
    #[test]
    fn the_platforms_echo_of_the_opening_position_is_not_a_move() {
        let saved = iced::Point::new(100.0, 4000.0);
        let mut dash = Dashboard::loading(&saved_at(100, 4000), &desktop());
        assert_eq!(
            dash.geometry.position, saved,
            "the stored position is the saved one"
        );
        let fallback = iced::Point::new(0.0, 25.0);
        drop(dash.update(opened(Some(fallback))));
        drop(dash.update(moved(fallback.x, fallback.y)));
        assert_eq!(
            dash.geometry.position, saved,
            "the platform's echo of its own placement is not a move"
        );
        drop(dash.update(moved(300.0, 300.0)));
        assert_eq!(
            dash.geometry.position,
            iced::Point::new(300.0, 300.0),
            "a real move is recorded"
        );
    }

    /// Before the window opens, a reported position is the platform placing it.
    #[test]
    fn a_move_before_the_window_opens_is_the_platform_placing_it() {
        let saved = iced::Point::new(100.0, 200.0);
        let mut dash = Dashboard::loading(&saved_at(100, 200), &desktop());
        drop(dash.update(moved(400.0, 400.0)));
        assert_eq!(dash.geometry.position, saved, "nothing has opened yet");
    }

    /// The conversation's first load hangs off the app opening, never off a workspace selection.
    #[tokio::test]
    async fn the_app_opening_loads_the_conversation() {
        let (log_store, _logs_dir) = crate::open_test_store!(LogStore, "logs");

        let mut dash = ready_dashboard();
        let generation = dash.home_state.history_generation();
        let _ = dash.update(Message::Boot(Ok(log_store)));
        assert_eq!(
            dash.home_state.history_generation(),
            generation.wrapping_add(1),
            "opening the app must issue the conversation's load"
        );
    }

    /// The provider picker covers the window: the footer, the shortcuts and the dashboard's own
    /// dialogs behind it do nothing while it is up, and its own messages still reach it.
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

    /// A footer entry of a given width, for the plan's arithmetic: the element it draws is
    /// irrelevant to what the plan decides.
    fn footer_entry_of(width: f32) -> FooterEntry<'static> {
        FooterEntry {
            width,
            element: Space::new().width(width).into(),
        }
    }

    /// The footer gives way in order: the git block and the voice status first, then the two
    /// pipeline switches, and only then the picker's own label. The protected entries — Settings,
    /// the update entry, the failure pill and the running-agent badges — are not in the plan at
    /// all: they are always drawn.
    #[test]
    fn the_footer_gives_way_in_order() {
        let parts = FooterParts {
            head: vec![footer_entry_of(30.0), footer_entry_of(30.0)],
            picker: Some(200.0),
            toggles: vec![footer_entry_of(30.0), footer_entry_of(30.0)],
            git: Some(footer_entry_of(300.0)),
            voice: Some(footer_entry_of(150.0)),
            agents: vec![footer_entry_of(30.0)],
        };
        let all = FooterPlan {
            picker: Some(200.0),
            toggles: true,
            git: true,
            voice: true,
        };
        // Exactly the room it needs: nothing gives way.
        let full = parts.width(&all);
        assert_eq!(footer_plan(&parts, full), all);

        // A pixel short, and the git block goes first.
        let without_git = FooterPlan { git: false, ..all };
        assert_eq!(footer_plan(&parts, full - 1.0), without_git);
        assert_eq!(footer_plan(&parts, parts.width(&without_git)), without_git);

        // Then the voice status.
        let without_voice = FooterPlan {
            voice: false,
            ..without_git
        };
        assert_eq!(
            footer_plan(&parts, parts.width(&without_git) - 1.0),
            without_voice
        );

        // Then the two switches, the pipeline's only in-window ones.
        let protected = FooterPlan {
            picker: None,
            toggles: false,
            git: false,
            voice: false,
        };
        let without_toggles = FooterPlan {
            toggles: false,
            ..without_voice
        };
        assert_eq!(
            footer_plan(&parts, parts.width(&without_voice) - 1.0),
            without_toggles
        );
        assert_eq!(
            footer_plan(&parts, parts.width(&without_toggles)),
            without_toggles
        );

        // Nothing else is left to give, so the picker's own label takes what the protected
        // entries leave — the gap before it included — and it never turns negative.
        let rest = parts.width(&FooterPlan {
            picker: Some(0.0),
            ..protected
        });
        let shortened = footer_plan(&parts, rest + 150.0);
        assert_eq!(shortened.picker, Some(150.0));
        assert!(parts.width(&shortened) <= rest + 150.0, "the plan fits");
        // It never goes below its own minimum footprint.
        assert_eq!(
            footer_plan(&parts, rest + 100.0).picker,
            Some(WORKSPACE_PICKER_WIDTH)
        );
    }

    /// At the minimum window width a long workspace name still gets its picker's own width and
    /// the pipeline's two switches stay: the git block is what gives way.
    #[test]
    fn the_minimum_window_keeps_the_picker_and_the_switches() {
        let picker = workspace_picker_width(&[widgets::PickOption {
            value: "long".to_string(),
            label: "a-longer-workspace-name".to_string(),
        }]);
        let parts = FooterParts {
            head: vec![footer_entry_of(30.0), footer_entry_of(30.0)],
            picker: Some(picker),
            toggles: vec![footer_entry_of(30.0), footer_entry_of(30.0)],
            git: Some(footer_entry_of(420.0)),
            voice: Some(footer_entry_of(200.0)),
            agents: vec![footer_entry_of(30.0)],
        };
        let plan = footer_plan(&parts, MIN_WINDOW_WIDTH);
        assert_eq!(plan.picker, Some(picker), "the picker's own width");
        assert!(plan.toggles, "the pipeline's switches are kept");
        assert!(!plan.git, "the git block gave way");
        assert!(plan.voice, "the voice status is still there");
    }

    /// The Editor's and Automations' chords resolve through the physical key, like the
    /// dashboard's other shortcuts.
    #[test]
    fn the_editor_and_automations_chords_are_dashboard_shortcuts() {
        let character = |c: &str| keyboard::Key::Character(c.into());
        let physical = keyboard::key::Physical::Code(keyboard::key::Code::KeyO);
        assert_eq!(
            dashboard_shortcut(&character("o"), keyboard::Modifiers::COMMAND, physical),
            Some(DashboardShortcut::Editor)
        );
        assert_eq!(
            dashboard_shortcut(
                &character("i"),
                keyboard::Modifiers::COMMAND,
                keyboard::key::Physical::Code(keyboard::key::Code::KeyI)
            ),
            Some(DashboardShortcut::Automations)
        );
        assert_eq!(
            dashboard_shortcut(
                &character("o"),
                keyboard::Modifiers::COMMAND | keyboard::Modifiers::SHIFT,
                physical
            ),
            None,
            "shift is not part of the chord"
        );
    }

    /// Cmd/Ctrl+O opens the Editor and Cmd/Ctrl+I the Automations page — and neither fires while a
    /// dialog of the window is open.
    #[test]
    fn the_chords_open_their_pages_and_respect_dialogs() {
        let mut dash = ready_dashboard();
        dash.workspaces = ws_map("ws1");
        drop(dash.apply_workspace_selection("ws1"));

        drop(dash.update(Message::OpenAutomations));
        assert_eq!(dash.page, Page::Automations);
        drop(dash.update(Message::OpenEditor));
        assert_eq!(dash.page, Page::Editor);

        // A dialog of the window owns the keyboard: the chord does nothing.
        dash.show_update_confirm = true;
        drop(dash.update(Message::OpenAutomations));
        assert_eq!(dash.page, Page::Editor, "the dialog holds the page");

        // A dialog of the page itself counts too.
        drop(dash.update(Message::EscapePressed));
        assert!(!dash.show_update_confirm, "Escape closed the dialog");
        assert_eq!(dash.page, Page::Editor, "and the page stayed");
        drop(dash.update(Message::EscapePressed));
        assert_eq!(dash.page, Page::Home, "nothing left to close: the chat");
        drop(dash.update(Message::Board(board::BoardMessage::OpenModal(
            "T-1".to_string(),
        ))));
        assert!(dash.board_state.is_modal_open(), "the ticket modal is open");
        drop(dash.update(Message::OpenEditor));
        assert_eq!(dash.page, Page::Home, "the ticket modal holds it too");
        drop(dash.update(Message::EscapePressed));
        assert!(!dash.board_state.is_modal_open(), "Escape closed it");

        // The mid-pipeline cancel confirmation is raised from a board card, with no ticket modal
        // behind it: it is a page dialog too, and Escape dismisses it without leaving the chat.
        drop(
            dash.update(Message::Board(board::BoardMessage::TicketUpserted(
                TicketFixture::new("T-1", TicketPhase::InDevelopment).build(),
            ))),
        );
        drop(
            dash.update(Message::Board(board::BoardMessage::RequestCancel(
                "T-1".to_string(),
            ))),
        );
        assert!(
            !dash.board_state.is_modal_open() && dash.board_state.cancel_confirm_open(),
            "the confirmation stands alone"
        );
        drop(dash.update(Message::OpenAutomations));
        assert_eq!(dash.page, Page::Home, "the confirmation holds it");
        drop(dash.update(Message::EscapePressed));
        drop(dash.update(Message::OpenAutomations));
        assert_eq!(dash.page, Page::Automations, "Escape dismissed it");

        // The stop confirmation is drawn by the Running Agents page alone: it holds the chords
        // there, and nowhere else.
        dash.pending_stop = Some(running::StopTarget::Launch("run-1".to_string()));
        dash.page = Page::RunningAgents;
        drop(dash.update(Message::OpenAutomations));
        assert_eq!(dash.page, Page::RunningAgents, "the confirmation holds it");
        dash.page = Page::Settings;
        drop(dash.update(Message::OpenAutomations));
        assert_eq!(
            dash.page,
            Page::Automations,
            "off its page it holds nothing"
        );
    }

    /// The Editor's chord stays silent while no managed workspace resolves; Automations needs no
    /// workspace and opens either way.
    #[test]
    fn the_editor_chord_needs_a_workspace_and_automations_does_not() {
        let mut dash = ready_dashboard();
        drop(dash.update(Message::OpenEditor));
        assert_eq!(dash.page, Page::Home, "nothing to edit: nothing happens");
        drop(dash.update(Message::OpenAutomations));
        assert_eq!(dash.page, Page::Automations);
    }

    /// Escape leads back to the chat from every page that is not it, and never from it.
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

    /// The window's top-left corner holds one control, never two: the back button on every page but
    /// the chat, and on the chat the hide control where the platform has one — so the page leaves
    /// the corner clear exactly when a control floats there.
    #[test]
    fn the_corner_control_follows_the_page() {
        for page in [
            Page::Editor,
            Page::Automations,
            Page::Settings,
            Page::Sessions,
            Page::Logs,
            Page::RunningAgents,
        ] {
            assert!(
                Dashboard::floating_corner_control(page).is_some(),
                "{page:?} carries the back button"
            );
        }
        assert_eq!(
            Dashboard::floating_corner_control(Page::Home).is_some(),
            cfg!(any(target_os = "macos", target_os = "windows")),
            "the chat carries the hide control only where the platform has one"
        );
    }

    /// The gate follows the configuration: no provider opens the picker, a configured one closes
    /// it — whichever route configured or removed it.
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

    /// A boot with no provider opens the picker on the spot: a fresh install never shows a chat.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn a_boot_without_a_provider_opens_the_picker() {
        let (log_store, _logs_dir) = crate::open_test_store!(LogStore, "logs");
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _ = crate::config::CONFIG.set_string_field(crate::config::CONFIG_KEY_PROVIDER_KEY, "");
        let _ =
            crate::config::CONFIG.set_string_field(crate::config::CONFIG_KEY_PROVIDER_ENDPOINT, "");
        let mut dash = ready_dashboard();

        drop(dash.update(Message::Boot(Ok(log_store))));
        assert!(
            dash.provider_picker_open(),
            "a fresh install opens on the picker"
        );
    }

    /// The gate waits for a save in flight: the choice's rows are mirrored into `CONFIG` one at a
    /// time, so a tick between them must not close the picker on a half-applied choice. The
    /// picker's own answer is what closes it.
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

    enum ReloadStep {
        Booting,
        /// The map a read already left in the state.
        Map(&'static str),
        Select(&'static str),
        /// A newer reload is in flight: the generation the next outcome is measured against.
        Bump(u64),
        /// A reload outcome, through the dashboard.
        Read(Result<&'static str, &'static str>, u64),
        /// The boot read's outcome, applied directly.
        Boot(Result<&'static str, &'static str>, &'static str, bool, u64),
    }

    /// The reload state machine: a read replaces the map and the Settings list, never the live
    /// selection.
    #[test]
    fn workspace_reload_cases() {
        use ReloadStep::*;
        let read = |names: &'static str, dispatched: u64| Read(Ok(names), dispatched);
        let failed = |error: &'static str, dispatched: u64| Read(Err(error), dispatched);
        let boot_failed = |error: &'static str, restored, remember, dispatched| {
            Boot(Err(error), restored, remember, dispatched)
        };
        for (name, steps, (selection, error, workspaces, settings)) in [
            (
                "a known selection resolves",
                vec![Map("ws1,ws2"), Select("ws2")],
                (Some("ws2"), None, "ws1,ws2", ""),
            ),
            (
                "a reload replaces the map and leaves an unknown name standing",
                vec![Map("ws1,ws2"), Select("ws2"), read("ws1,ws3", 0)],
                (Some("ws2"), None, "ws1,ws3", "ws1,ws3"),
            ),
            (
                "a reload whose map holds the selection leaves it",
                vec![Map("ws3"), Select("ws3"), read("ws3", 0)],
                (Some("ws3"), None, "ws3", "ws3"),
            ),
            (
                "a boot-restored selection stands",
                vec![Select("mahbot"), read("mahbot", 0)],
                (Some("mahbot"), None, "mahbot", "mahbot"),
            ),
            (
                "a reload syncs the Settings list",
                vec![read("beta,alpha", 0)],
                (Some("personal:admin"), None, "alpha,beta", "alpha,beta"),
            ),
            (
                "a superseded failure and map change nothing",
                vec![Bump(2), failed("db down", 1), read("ws2", 1)],
                (None, None, "ws1", ""),
            ),
            (
                "a failed reload keeps the map and says why",
                vec![failed("db down", 0)],
                (None, Some("db down"), "ws1", "ws1"),
            ),
            (
                "a reload after a failure clears it",
                vec![failed("db down", 0), read("ws2", 0)],
                (Some("personal:admin"), None, "ws2", "ws2"),
            ),
            (
                "a failed boot read completes",
                vec![
                    Booting,
                    boot_failed("boot read failed", "personal:admin", false, 0),
                ],
                (Some("personal:admin"), Some("boot read failed"), "", ""),
            ),
            (
                "a late boot read is dropped",
                vec![
                    Booting,
                    Map("ws1"),
                    Bump(1),
                    boot_failed("boot read failed", "personal:admin", false, 0),
                ],
                (Some("personal:admin"), None, "ws1", ""),
            ),
        ] {
            let mut dash = ready_dashboard();
            dash.workspaces = ws_map("ws1");
            for step in steps {
                match step {
                    Booting => {
                        dash = Dashboard::loading(
                            &WindowState::default(),
                            &screen::Desktop::default(),
                        );
                    }
                    Map(names) => dash.workspaces = ws_map(names),
                    Select(selected) => drop(dash.apply_workspace_selection(selected)),
                    Bump(generation) => dash.workspaces_reload_gen = generation,
                    Read(Ok(names), dispatched) => drop(dash.update(reloaded(names, dispatched))),
                    Read(Err(error), dispatched) => {
                        drop(dash.update(reload_failed(error, dispatched)));
                    }
                    Boot(Ok(names), restored, remember, dispatched) => {
                        let map = ws_map(names);
                        drop(dash.apply_boot_workspaces(Ok(map), restored, remember, dispatched));
                    }
                    Boot(Err(error), restored, remember, dispatched) => {
                        let failure = Err(error.to_string());
                        drop(dash.apply_boot_workspaces(failure, restored, remember, dispatched));
                    }
                }
            }
            assert_workspace_state(&dash, selection, workspaces, name);
            assert_eq!(dash.workspaces_error.as_deref(), error, "case {name}");
            let listed = dash.settings_state.workspaces_state.workspaces.iter();
            let synced: Vec<&str> = listed.map(|ws| ws.name.as_str()).collect();
            assert_eq!(synced.join(","), settings, "case {name}: settings");
        }
    }

    #[derive(Clone, Copy)]
    enum SelectionStep {
        /// Another map than the family's two projects.
        Map(&'static str),
        Select(&'static str),
        /// A pick in the footer, which writes the choice back.
        Switch(&'static str),
        /// A pick that applies at once, superseding any read-back.
        Activate(&'static str),
        /// A read-back, at the generation it was dispatched at.
        Sync(u64, Option<&'static str>),
        /// A newer read is dispatched.
        Bump(u64),
        /// The boot read's map, its restored name and whether that pick is written back.
        Boot(&'static str, &'static str, bool, u64),
        /// A reload whose map arrives after the selection.
        Reload(&'static str, u64),
    }

    type SelectionExpected<'a> = (Option<&'a str>, u64, &'a str);
    type SelectionCase<'a> = (&'a str, &'a [SelectionStep], SelectionExpected<'a>);
    use SelectionStep::*;

    const SELECTION_CASES: &[SelectionCase<'static>] = &[
        (
            "an external switch is adopted",
            &[Select("ws1"), Sync(0, Some("ws2"))],
            (Some("ws2"), 0, "ws1,ws2"),
        ),
        (
            "a pick supersedes a read dispatched before it",
            &[Select("ws1"), Switch("ws1"), Sync(0, Some("ws2"))],
            (Some("ws1"), 1, "ws1,ws2"),
        ),
        (
            "a failed read changes nothing and a stale one cannot land last",
            &[
                Select("ws1"),
                Sync(0, None),
                Sync(0, Some("ws1")),
                Bump(1),
                Sync(0, Some("ws2")),
            ],
            (Some("ws1"), 1, "ws1,ws2"),
        ),
        (
            "a stored name the map lacks is adopted, and a reload does not settle it",
            &[Select("ws1"), Sync(0, Some("late")), Reload("ws1", 0)],
            (Some("late"), 0, "ws1"),
        ),
        (
            "a personal answer does not displace a project",
            &[
                Select("ws1"),
                Sync(0, Some("late")),
                Sync(0, Some("personal:admin")),
            ],
            (Some("late"), 0, "ws1,ws2"),
        ),
        (
            "with no project left the personal answer stands",
            &[
                Select("ws1"),
                Sync(0, Some("late")),
                Map(""),
                Sync(0, Some("personal:admin")),
            ],
            (Some("personal:admin"), 0, ""),
        ),
        (
            "activate applies at once and supersedes a read-back",
            &[Select("ws1"), Activate("ws2")],
            (Some("ws2"), 1, "ws1,ws2"),
        ),
        (
            "activate skips a name the map lacks",
            &[Select("ws1"), Activate("late")],
            (Some("late"), 1, "ws1,ws2"),
        ),
        (
            "a boot pick that is not written back supersedes nothing",
            &[Boot("ws1", "ws1", false, 0)],
            (Some("ws1"), 0, "ws1"),
        ),
        (
            "a written-back boot pick supersedes a read-back in flight",
            &[Boot("ws1", "ws1", true, 0)],
            (Some("ws1"), 1, "ws1"),
        ),
        (
            "boot without the workspace map pushes nothing",
            &[Boot("", "ws1", false, 0)],
            (Some("ws1"), 0, ""),
        ),
        (
            "the reload that resolves the unchanged selection re-pushes it",
            &[Boot("", "ws1", false, 0), Reload("ws1", 0)],
            (Some("ws1"), 0, "ws1"),
        ),
    ];

    /// Only the selection's own entry points change it, and a superseded read-back never reverts
    /// a pick.
    #[test]
    fn workspace_selection_cases() {
        use SelectionStep::*;
        for &(name, steps, (selection, generation, workspaces)) in SELECTION_CASES {
            let mut dash = ready_dashboard();
            dash.workspaces = ws_map("ws1,ws2");
            for &step in steps {
                match step {
                    Map(names) => dash.workspaces = ws_map(names),
                    Select(selected) => drop(dash.apply_workspace_selection(selected)),
                    Switch(name) => drop(dash.select_workspace(name)),
                    Activate(name) => drop(dash.activate_workspace(name)),
                    Sync(dispatched, name) => drop(dash.update(Message::ActiveWorkspaceSynced {
                        generation: dispatched,
                        name: name.map(str::to_string),
                    })),
                    Bump(dispatched) => dash.active_workspace_gen = dispatched,
                    Boot(names, restored, remember, dispatched) => {
                        let map = ws_map(names);
                        drop(dash.apply_boot_workspaces(Ok(map), restored, remember, dispatched));
                    }
                    Reload(names, dispatched) => drop(dash.update(reloaded(names, dispatched))),
                }
            }
            assert_workspace_state(&dash, selection, workspaces, name);
            assert_eq!(dash.active_workspace_gen, generation, "case {name}");
            let resolved = dash.resolved_workspace().is_some();
            let personal = selection.is_some_and(|s| s.starts_with("personal:"));
            let written = selection.is_some_and(|s| dash.selection_persistable(s));
            assert_eq!(written, resolved || personal, "case {name}: writable");
        }
    }

    /// The footer picker is as wide as the longest name it lists: names that already fit keep
    /// today's 140 px, and a longer one takes its own advance — 0.6 em per glyph at 16 px — plus
    /// the text-size of handle and the 8 px padding a pick_list draws around its label.
    #[test]
    fn the_workspace_picker_fits_its_longest_name() {
        let options = |labels: &[&str]| -> Vec<widgets::PickOption> {
            labels
                .iter()
                .map(|label| widgets::PickOption {
                    value: (*label).to_string(),
                    label: (*label).to_string(),
                })
                .collect()
        };
        for (name, labels, expected) in [
            (
                "names that fit keep today's width",
                &["mahbot", "mahbot-docs"][..],
                140.0,
            ),
            ("a 14-glyph name", &["mahbot", "mahbot-landing"][..], 166.4),
            (
                "a 19-glyph name",
                &["mahbot", "mahbot-integrations"][..],
                214.4,
            ),
        ] {
            let width = workspace_picker_width(&options(labels));
            assert!(
                (width - expected).abs() < 0.01,
                "{name}: {width} px, not {expected}"
            );
        }
    }

    /// A selection resolves only to a managed workspace in the loaded map with a usable path.
    #[test]
    fn workspace_resolution_cases() {
        enum Probe {
            /// What the footer resolves one selection to.
            Dash(Option<&'static str>),
            /// What the fallback resolves a stored name to while `personal:alice` exists.
            Fallback(Option<&'static str>),
            Options,
        }
        use Probe::*;
        let map = &[("ws1", "/p/ws1"), ("pathless", "")][..];
        let projects = &[
            ("ws1", "/p/ws1"),
            ("ws2", "/p/ws2"),
            ("personal:alice", "/p/personal:alice"),
        ][..];
        let mixed = &[
            ("personal:admin", "/p/personal:admin"),
            ("ws1", "/p/ws1"),
            ("ws2", "/p/ws2"),
        ][..];
        for (name, workspaces, probe, expected) in [
            (
                "a personal selection resolves nothing",
                map,
                Dash(Some("personal:admin")),
                "",
            ),
            (
                "a name missing from the map resolves nothing",
                map,
                Dash(Some("gone")),
                "",
            ),
            (
                "an entry without a path resolves nothing",
                map,
                Dash(Some("pathless")),
                "",
            ),
            ("an empty name resolves nothing", map, Dash(Some("")), ""),
            ("no selection resolves nothing", map, Dash(None), ""),
            (
                "a managed workspace with a path resolves",
                map,
                Dash(Some("ws1")),
                "ws1 /p/ws1",
            ),
            (
                "a stored project stands",
                projects,
                Fallback(Some("ws2")),
                "ws2",
            ),
            (
                "a dangling name lands on the first project",
                projects,
                Fallback(Some("gone")),
                "ws1",
            ),
            (
                "no stored name lands on the first project",
                projects,
                Fallback(None),
                "ws1",
            ),
            (
                "with no project at all it is personal",
                &[],
                Fallback(Some("gone")),
                "personal:alice",
            ),
            (
                "a personal row is never offered",
                mixed,
                Options,
                "ws1, ws2",
            ),
        ] {
            let mut map: HashMap<String, Workspace> = HashMap::new();
            for (name, path) in workspaces {
                map.insert((*name).to_string(), ws_at(name, path));
            }
            let observed = match probe {
                Dash(selection) => {
                    let mut dash = ready_dashboard();
                    dash.workspaces = map;
                    dash.selected_workspace_name = selection.map(str::to_string);
                    let pair = resolved_pair(&dash);
                    pair.map_or_else(String::new, |(name, path)| format!("{name} {path}"))
                }
                Fallback(selection) => {
                    let selected = resolve_workspace_selection(&map, selection, "personal:alice");
                    selected.clone()
                }
                Options => {
                    let options = managed_workspace_options(&map);
                    let offered: Vec<&str> = options.iter().map(|o| o.value.as_str()).collect();
                    offered.join(", ")
                }
            };
            assert_eq!(observed, expected, "case {name}");
        }
    }

    enum SurfaceStep {
        /// Another map than the family's one project.
        Map(&'static str),
        Select(&'static str),
        Navigate(Page),
        /// A deleted project and where the store moved the selection to.
        Delete(&'static str, Option<&'static str>),
        Toggle,
        OpenDiff,
    }

    enum SurfaceSee {
        Shown,
        Hidden,
        /// A deletion: where the desktop moved and what it said.
        Moved(Option<&'static str>, Option<&'static str>),
    }

    /// The workspace-scoped surfaces follow the resolution, and a deleted project says where the
    /// desktop moved.
    #[test]
    fn workspace_scoped_surface_cases() {
        use SurfaceSee as See;
        use SurfaceStep::*;
        for (name, steps, see) in [
            (
                "a resolved selection shows the surfaces",
                vec![Select("ws1")],
                See::Shown,
            ),
            (
                "a personal selection hides them",
                vec![
                    Select("ws1"),
                    Navigate(Page::Editor),
                    Select("personal:admin"),
                ],
                See::Hidden,
            ),
            (
                "a name missing from the map hides them, the toggle included",
                vec![Select("ws1"), Select("gone"), Toggle],
                See::Hidden,
            ),
            (
                "a resolved selection brings them back",
                vec![Select("personal:admin"), Select("ws1")],
                See::Shown,
            ),
            (
                "a delete that left the desktop where it is says nothing",
                vec![
                    Map("ws1,ws2,ws3"),
                    Select("ws1"),
                    Delete("ws2", Some("ws1")),
                ],
                See::Moved(Some("ws1"), None),
            ),
            (
                "a delete that moved it says where",
                vec![
                    Map("ws1,ws2,ws3"),
                    Select("ws1"),
                    Delete("ws2", Some("ws3")),
                ],
                See::Moved(Some("ws3"), Some("Project ws2 removed — ws3 is active")),
            ),
            (
                "the active project's own deletion applies at once",
                vec![
                    Map("ws1,ws2,ws3"),
                    Select("ws1"),
                    Delete("ws2", Some("ws3")),
                    Delete("ws3", Some("ws1")),
                ],
                See::Moved(Some("ws1"), Some("Project ws3 removed — ws1 is active")),
            ),
            (
                "the last project leaves the desktop personal",
                vec![Map("ws1,ws2,ws3"), Select("ws1"), Delete("ws1", None)],
                See::Moved(
                    Some("personal:admin"),
                    Some("Project ws1 removed — the personal folder is active"),
                ),
            ),
            (
                "losing the resolution closes the change view",
                vec![Select("ws1"), OpenDiff, Select("personal:admin")],
                See::Hidden,
            ),
        ] {
            let mut dash = ready_dashboard();
            dash.workspaces = ws_map("ws1");
            for step in steps {
                match step {
                    Map(names) => dash.workspaces = ws_map(names),
                    Select(selected) => drop(dash.apply_workspace_selection(selected)),
                    Navigate(page) => drop(dash.navigate_to(page)),
                    Toggle => drop(dash.update(Message::Toggle(ToggleKind::Pause))),
                    OpenDiff => drop(dash.open_diff_modal(None)),
                    Delete(removed, moved_to) => {
                        drop(dash.update(workspace_deleted(removed, moved_to)));
                    }
                }
            }
            let said = match see {
                See::Moved(selection, message) => {
                    assert_eq!(dash.selected_workspace_name.as_deref(), selection, "{name}");
                    let moved = selection.filter(|name| dash.workspaces.contains_key(*name));
                    let resolved = dash.resolved_workspace().map(|(name, _)| name);
                    assert_eq!(resolved, moved, "case {name}: resolved");
                    message.map(|m| (m, ToastKind::Success))
                }
                see => {
                    assert_surfaces(&mut dash, matches!(see, See::Shown), name);
                    None
                }
            };
            let last = dash.toasts.last().map(|t| (t.message.as_str(), t.kind));
            assert_eq!(last, said, "case {name}");
        }
    }

    /// A foreign project's commit opens read-only without re-pointing the picked workspace's own
    /// change view.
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

    /// A workspace switch never touches the ticket sidebar's load failure or in-progress search.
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

    /// The DB-sourced boot resolution: a stored project present in the map is restored and
    /// nothing is written; a stored value naming no existing project lands on the fallback — the
    /// first in the footer switcher's order — and that pick is remembered.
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
        // The guard restores the shared seeded admin row even when an assertion
        // below panics.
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

            // A stored value no project carries → the fallback project, and the
            // pick is remembered so the next read cannot undo it.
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
