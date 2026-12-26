//! Sessions dashboard page — view and manage conversation sessions. The dashboard's Cmd+K shortcut
//! is the only way in.
//!
//! The list is a live projection of the registry: a session whose agent is running is pinned to the
//! top for as long as it runs, and rows are re-read on every runtime tick ([`session_rows`]).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

use crate::ChatMessage;
use crate::Workspace;
use crate::session::SessionMetadata;

use iced::widget::{
    Column, Id, Space, button, column, container, responsive, row, scrollable, text,
};
use iced::{Alignment, Element, Length, Task};

use iced_fonts::lucide;
use std::path::{Path, PathBuf};

use super::ToastMessage;
use super::media_markers;
use super::menus::{ContextMenu, MenuItem};
use super::session_view::preview::{
    BodyText, MAX_PREVIEW_LINES, MessageMeasure, measure_message, re_measure, width_bucket,
};
use super::session_view::{self, ParsedBody, SessionEntry, ToolCallEntry};
use super::theme;
use super::widgets::{self, BubbleSide, align_bubble, selectable_text};

/// Fraction of the transcript row width a chat bubble occupies (FillPortion 3 of a 3:1 row).
const BUBBLE_BODY_RATIO: f32 = 0.75;

/// Delay before a click-scheduled collapse applies: the widget's double-click window plus a
/// margin.
const COLLAPSE_COMMIT_DELAY: Duration =
    widgets::DOUBLE_CLICK_WINDOW.saturating_add(Duration::from_millis(50));

/// Max characters for the card title before an ellipsis.
const CARD_TITLE_MAX_CHARS: usize = 32;

/// Max characters of the branch identifier inside a custom-role card title (half the title budget).
const CARD_TITLE_BRANCH_MAX_CHARS: usize = CARD_TITLE_MAX_CHARS / 2;

struct TranscriptCtx<'a> {
    entries: &'a [SessionEntry],
    entry_md: &'a [Option<ParsedBody>],
    /// Root folder of the conversation's workspace; a relative file marker resolves against it.
    workspace_root: Option<&'a Path>,
    expanded: &'a HashSet<(usize, usize)>,
    measure_cache: &'a RefCell<HashMap<(usize, usize), MessageMeasure>>,
    text_width: f32,
    truncatable: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum SessionsMessage {
    Settled(Result<Vec<SessionMetadata>, String>),
    SelectSession(String),
    SessionMessages(String, Vec<ChatMessage>),
    SessionError {
        key: String,
        error: String,
    },
    ToggleExpand(usize, usize),

    /// The second click of a double-click on a collapsible element: cancel the scheduled collapse.
    ToggleCancel(usize, usize),

    ToggleCommit(usize, usize),

    ScrollChanged(scrollable::Viewport),

    LinkClicked(String),

    /// A `[FILE:…]` marker was clicked: reveal `target` in the file manager.
    RevealFile {
        target: String,
        workspace: Option<PathBuf>,
    },

    FileRevealed(Result<(), String>),

    Toast(ToastMessage),
    DeleteSession(String),
    /// A session delete finished — remove it from the list. The bool is whether a row was removed.
    SessionDeleted(String, bool),

    /// Truncate the selected session: remove the ledger from this index on.
    TruncateSession(usize),
    /// A session truncate finished: the store removed `deleted` rows starting at the stored row
    /// ledger entry `entry` was built from (at truncate time).
    SessionTruncated {
        key: String,
        entry: usize,
        deleted: usize,
    },

    RuntimeChanged,
}

#[derive(Debug, Clone)]
struct CachedSessionItem {
    agent_id: String,
    /// Agent role parsed from the metadata role string (`None` renders the fallback).
    role: Option<crate::Role>,
    title: String,
    workspace_name: Option<String>,
    custom_role: Option<String>,
    custom_identifier: Option<String>,
    /// Pre-formatted message count, `None` for a running agent whose first message is not stored
    /// yet.
    msg_count_label: Option<String>,
    token_label: Option<String>,
    last_activity: chrono::DateTime<chrono::Utc>,
    timestamp_label: String,
    activity: SessionActivity,
}

/// What a session's agent is doing right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SessionActivity {
    Idle,
    Working,
    /// A registered agent was frozen by a workspace pause, so the row keeps its normal place.
    Paused,
}

impl CachedSessionItem {
    /// The row's title as the list shows it: a custom-role session by its role and branch, a worker
    /// branch as `Worker · <branch>`, a managed workspace's manager or maintainer by its managed
    /// name.
    fn display_title(&self, workspaces: &HashMap<String, Workspace>) -> String {
        match (self.role, self.custom_role.as_deref()) {
            (Some(crate::Role::Custom), Some(name)) => {
                custom_role_title(name, self.custom_identifier.as_deref())
            }
            (Some(crate::Role::Worker), None) => match self.custom_identifier.as_deref() {
                Some(branch) => format!("Worker{}", branch_suffix(branch)),
                None => self.title.clone(),
            },
            (Some(role @ (crate::Role::Manager | crate::Role::Maintainer)), _) => self
                .workspace_name
                .as_deref()
                .and_then(|name| workspaces.get(name))
                .map_or_else(
                    || role.display_label().to_string(),
                    |ws| crate::util::truncate(&ws.name, CARD_TITLE_MAX_CHARS),
                ),
            _ => self.title.clone(),
        }
    }
}

fn branch_suffix(identifier: &str) -> String {
    format!(
        " · {}",
        crate::util::truncate(identifier, CARD_TITLE_BRANCH_MAX_CHARS)
    )
}

/// Card title for a custom-role row: the compact `name · branch` spelling under the title budget.
fn custom_role_title(name: &str, identifier: Option<&str>) -> String {
    let Some(identifier) = identifier else {
        return crate::util::truncate(name, CARD_TITLE_MAX_CHARS);
    };
    let suffix = branch_suffix(identifier);
    let room = CARD_TITLE_MAX_CHARS - suffix.chars().count();
    format!("{}{suffix}", crate::util::truncate(name, room))
}

/// The display labels a conversation's columns give a session row.
struct SessionLabels {
    role: Option<crate::Role>,
    title: String,
    workspace_name: Option<String>,
    custom_role: Option<String>,
    custom_identifier: Option<String>,
}

/// How a conversation's columns become the session list's display labels.
fn session_labels(session: &SessionMetadata) -> SessionLabels {
    use crate::conversations::Kind;
    let kind = Kind::parse(&session.kind);
    let role = kind
        .and_then(|kind| kind.derived_role(&session.role))
        .or_else(|| session.role.parse::<crate::Role>().ok());
    let workspace_name = if kind == Some(Kind::Assistant) {
        if session.account.is_empty() {
            None
        } else {
            Some(format!("personal:{}", session.account))
        }
    } else {
        Some(session.workspace.clone()).filter(|name| !name.is_empty())
    };
    let custom_role = if matches!(kind, Some(Kind::Role | Kind::RoleBranch | Kind::RoleRun))
        && !session.role.is_empty()
    {
        Some(session.role.clone())
    } else {
        None
    };
    let custom_identifier =
        if matches!(kind, Some(Kind::Branch | Kind::RoleBranch)) && !session.name.is_empty() {
            Some(session.name.clone())
        } else {
            None
        };
    let title = match kind {
        Some(Kind::Assistant) => {
            if session.account.is_empty() {
                "Assistant".to_string()
            } else {
                session.account.clone()
            }
        }
        Some(Kind::Manager | Kind::Maintainer) => {
            if session.workspace.is_empty() {
                "Manager".to_string()
            } else {
                session.workspace.clone()
            }
        }
        Some(Kind::Branch) => session.name.clone(),
        Some(Kind::Role | Kind::RoleBranch) => {
            if session.role.is_empty() {
                session.name.clone()
            } else {
                session.role.clone()
            }
        }
        Some(Kind::Stage) => {
            if session.ticket.is_empty() {
                "Stage".to_string()
            } else {
                session.ticket.clone()
            }
        }
        Some(Kind::Chain) => "Chain".to_string(),
        Some(Kind::Cleanup) => "Cleanup".to_string(),
        Some(Kind::Discovery) => "Discovery".to_string(),
        _ => [
            session.name.as_str(),
            session.role.as_str(),
            session.workspace.as_str(),
            session.account.as_str(),
            session.kind.as_str(),
        ]
        .into_iter()
        .find(|value| !value.is_empty())
        .unwrap_or_default()
        .to_string(),
    };
    SessionLabels {
        role,
        title,
        workspace_name,
        custom_role,
        custom_identifier,
    }
}

/// The session list's rows, in display order: working agents pinned into a leading block, both
/// blocks ordered by last activity, with the agent id breaking ties. A registered agent whose first
/// message is not stored yet gets a synthesised row from what the registry knows.
fn session_rows(
    sessions: &[SessionMetadata],
    agents: &[crate::agent::registry::AgentHandle],
    now: chrono::DateTime<chrono::Local>,
) -> Vec<CachedSessionItem> {
    let mut live: HashMap<&str, &crate::agent::registry::AgentHandle> = agents
        .iter()
        .map(|handle| (handle.agent_id.as_str(), handle))
        .collect();
    let mut rows: Vec<CachedSessionItem> = Vec::with_capacity(sessions.len() + agents.len());
    for session in sessions {
        let handle = live.remove(session.agent_id.as_str());
        let activity = session_activity(handle);
        let labels = session_labels(session);
        rows.push(CachedSessionItem {
            agent_id: session.agent_id.clone(),
            role: labels.role,
            title: crate::util::truncate(&labels.title, CARD_TITLE_MAX_CHARS),
            workspace_name: labels.workspace_name,
            custom_role: labels.custom_role,
            custom_identifier: labels.custom_identifier,
            msg_count_label: Some(format!("{} msgs", session.message_count)),
            token_label: session.token_length.map(theme::format_compact_tokens),
            last_activity: session.last_activity,
            timestamp_label: theme::format_relative_time(&session.last_activity.to_rfc3339(), now),
            activity,
        });
    }
    for handle in live.into_values() {
        let activity = session_activity(Some(handle));
        let workspace_name = Some(handle.workspace_name.clone()).filter(|n| !n.is_empty());
        let title = workspace_name
            .as_deref()
            .and_then(crate::users::personal_user_name)
            .unwrap_or(handle.workspace_name.as_str());
        rows.push(CachedSessionItem {
            agent_id: handle.agent_id.clone(),
            role: handle.role.parse::<crate::Role>().ok(),
            title: crate::util::truncate(title, CARD_TITLE_MAX_CHARS),
            workspace_name,
            custom_role: handle.role_name.clone(),
            custom_identifier: None,
            msg_count_label: None,
            token_label: None,
            last_activity: handle.started_at,
            timestamp_label: theme::format_relative_time(&handle.started_at.to_rfc3339(), now),
            activity,
        });
    }
    let pinned = |row: &CachedSessionItem| row.activity == SessionActivity::Working;
    rows.sort_by(|a, b| {
        pinned(b)
            .cmp(&pinned(a))
            .then_with(|| b.last_activity.cmp(&a.last_activity))
            .then_with(|| a.agent_id.cmp(&b.agent_id))
    });
    rows
}

fn session_activity(handle: Option<&crate::agent::registry::AgentHandle>) -> SessionActivity {
    match handle {
        Some(handle) if handle.paused => SessionActivity::Paused,
        Some(_) => SessionActivity::Working,
        None => SessionActivity::Idle,
    }
}

/// The root a transcript's relative `[FILE:…]` markers resolve against.
fn workspace_root_for(name: &str, workspaces: &HashMap<String, Workspace>) -> Option<PathBuf> {
    if let Some(user) = crate::users::personal_user_name(name) {
        return Some(crate::users::personal_workspace_path(user));
    }
    workspaces
        .get(name)
        .map(|ws| PathBuf::from(&ws.path))
        .or_else(|| Path::new(name).is_absolute().then(|| PathBuf::from(name)))
}

pub(crate) struct SessionsState {
    sessions: super::common::PolledList<SessionMetadata>,
    selected_session: Option<String>,
    entries: Vec<SessionEntry>,
    entry_md: Vec<Option<ParsedBody>>,
    workspace_root: Option<PathBuf>,
    /// For each entry, the index of the stored `sessions` row it was built from; pending unreadable
    /// lines use `messages.len()`, one past the last stored row, so `truncate_from` there deletes
    /// nothing. `None` before the first stored load and after any live merge — those indices are
    /// in-memory history positions.
    entry_rows: Option<Vec<usize>>,
    selected_loading: bool,
    selected_error: Option<String>,
    /// Elements the user expanded, keyed by (entry index, element index within entry): 0 =
    /// body/narration, 1 = thinking block, 2+j = tool block and result block of call `j`. Cleared
    /// on session switch.
    expanded: HashSet<(usize, usize)>,
    /// Expanded elements whose click-scheduled collapse is waiting out the double-click window: the
    /// second click of a double-click cancels it. Cleared on session switch.
    pending_collapses: HashSet<(usize, usize)>,
    /// Per-element collapse measurement cache, keyed like `expanded`. Mutated during layout, hence
    /// `RefCell`.
    measure_cache: RefCell<HashMap<(usize, usize), MessageMeasure>>,
    /// Cached session list display data, rebuilt whenever the row set changes.
    cached_session_items: Vec<CachedSessionItem>,
    /// A read was asked for while one was in flight, so one more follows the settled one.
    refresh_pending: bool,

    /// Stable scrollable ID for the transcript area, preserving scroll position across rebuilds.
    scrollable_id: Id,
    auto_scroll_enabled: bool,
}

impl SessionsState {
    pub(crate) fn new() -> Self {
        Self {
            sessions: super::common::PolledList::new(),
            selected_session: None,
            entries: Vec::new(),
            entry_md: Vec::new(),
            workspace_root: None,
            entry_rows: None,
            selected_loading: false,
            selected_error: None,
            expanded: HashSet::new(),
            pending_collapses: HashSet::new(),
            measure_cache: RefCell::new(HashMap::new()),
            cached_session_items: Vec::new(),
            refresh_pending: false,
            scrollable_id: Id::new("session_transcript_scroll"),
            auto_scroll_enabled: false,
        }
    }

    /// Re-read the session list: entering the page, every runtime tick, and after a delete or
    /// truncation. A read already in flight queues one more, so the last change of a burst is never
    /// lost.
    pub(crate) fn refresh(&mut self) -> Task<SessionsMessage> {
        if !self.sessions.begin() {
            self.refresh_pending = true;
            return Task::none();
        }
        Task::perform(
            async {
                crate::session::store()
                    .list_sessions_with_metadata_checked()
                    .await
                    .map_err(|e| e.to_string())
            },
            SessionsMessage::Settled,
        )
    }

    /// Escape: drop the open session. `true` when one was open.
    pub(crate) fn escape(&mut self) -> (bool, Task<SessionsMessage>) {
        let open = self.selected_session.is_some();
        self.clear_selection();
        (open, Task::none())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per transcript interaction; the per-session selection bookkeeping is only readable inline"
    )]
    pub(crate) fn update(
        &mut self,
        msg: SessionsMessage,
        workspaces: &HashMap<String, Workspace>,
    ) -> Task<SessionsMessage> {
        match msg {
            SessionsMessage::Settled(result) => {
                self.sessions.settle(result);
                if self.adopt_workspace_root(workspaces) {
                    self.entry_md = session_view::parse_entry_bodies(
                        &self.entries,
                        self.workspace_root.as_deref(),
                    );
                }
                self.rebuild_session_cache();
                // Changes that landed while this read was in flight are older than the reply.
                if std::mem::take(&mut self.refresh_pending) {
                    return self.refresh();
                }
                Task::none()
            }
            SessionsMessage::SelectSession(key) => {
                self.selected_session = Some(key.clone());
                self.selected_loading = true;
                self.selected_error = None;
                self.expanded.clear();
                self.pending_collapses.clear();
                // The measurement cache is cleared in SessionMessages when the new session's
                // messages arrive.
                Task::perform(
                    async move {
                        let store = crate::session::store();
                        match store.load_checked(&key).await {
                            Ok(messages) => Ok::<_, (String, String)>((key, messages)),
                            Err(e) => Err((key, e.to_string())),
                        }
                    },
                    |res| match res {
                        Ok((key, messages)) => SessionsMessage::SessionMessages(key, messages),
                        Err((key, error)) => SessionsMessage::SessionError { key, error },
                    },
                )
            }
            SessionsMessage::SessionMessages(key, messages) => {
                if self.selected_session.as_deref() == Some(&key) {
                    let (mut entries, mut rows) =
                        session_view::build_ledger_with_sources(&messages);
                    // An unreadable message's row is written by the next turn; until then the line
                    // itself stands in.
                    let pending = crate::session::unreadable::pending_lines(&key);
                    if !pending.is_empty() {
                        let (lines, _) = session_view::build_ledger_with_sources(&pending);
                        rows.extend(std::iter::repeat_n(messages.len(), lines.len()));
                        entries.extend(lines);
                    }
                    self.entries = entries;
                    self.entry_rows = Some(rows);
                    self.adopt_workspace_root(workspaces);
                    self.entry_md = session_view::parse_entry_bodies(
                        &self.entries,
                        self.workspace_root.as_deref(),
                    );
                    self.measure_cache.borrow_mut().clear();
                    self.pending_collapses.clear();
                    self.selected_loading = false;
                    self.selected_error = None;
                    return iced::widget::operation::snap_to_end(self.scrollable_id.clone());
                }
                Task::none()
            }
            SessionsMessage::SessionError { key, error } => {
                if self.selected_session.as_deref() == Some(&key) {
                    self.selected_error = Some(error);
                    self.selected_loading = false;
                }
                Task::none()
            }
            SessionsMessage::ScrollChanged(viewport) => {
                // The fit check must stay first: `relative_offset` divides by the content height.
                self.auto_scroll_enabled = viewport.content_bounds().height
                    <= viewport.bounds().height
                    || viewport.relative_offset().y >= 0.99;
                Task::none()
            }
            SessionsMessage::ToggleExpand(i, j) => self.handle_toggle_expand(i, j),
            SessionsMessage::ToggleCancel(i, j) => {
                // Double-click word/line selection: the scheduled collapse is canceled.
                self.pending_collapses.remove(&(i, j));
                Task::none()
            }
            SessionsMessage::ToggleCommit(i, j) => {
                if self.pending_collapses.remove(&(i, j)) {
                    self.expanded.remove(&(i, j));
                }
                Task::none()
            }
            SessionsMessage::DeleteSession(key) => Task::perform(
                async move {
                    let store = crate::session::store();
                    let deleted = store.delete(&key).await.map_err(|e| e.to_string())?;
                    Ok::<_, String>((key, deleted))
                },
                |res| match res {
                    Ok((key, deleted)) => SessionsMessage::SessionDeleted(key, deleted),
                    Err(e) => SessionsMessage::Toast(ToastMessage::Error(e)),
                },
            ),
            SessionsMessage::SessionDeleted(key, deleted) => {
                self.sessions.entries_mut().retain(|s| s.agent_id != key);
                self.rebuild_session_cache();
                if self.selected_session.as_deref() == Some(&key) {
                    self.clear_selection();
                }
                // A read in flight may predate the delete and would put the row back.
                let refresh = self.refresh();
                // Only claim a "Deleted" success when a real row removal happened.
                let toast = if deleted {
                    Task::done(SessionsMessage::Toast(ToastMessage::Deleted))
                } else {
                    Task::none()
                };
                Task::batch([refresh, toast])
            }
            SessionsMessage::TruncateSession(entry) => {
                let Some(key) = self.selected_session.clone() else {
                    return Task::none();
                };
                // The stored row the entry was built from; without one the cut is a no-op.
                let Some(row) = self
                    .entry_rows
                    .as_ref()
                    .and_then(|rows| rows.get(entry).copied())
                else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        let deleted = crate::session::store()
                            .truncate_from(&key, row)
                            .await
                            .map_err(|e| e.to_string())?;
                        Ok::<_, String>((key, entry, deleted))
                    },
                    |res| match res {
                        Ok((key, entry, deleted)) => SessionsMessage::SessionTruncated {
                            key,
                            entry,
                            deleted,
                        },
                        Err(e) => SessionsMessage::Toast(ToastMessage::Error(e)),
                    },
                )
            }
            SessionsMessage::SessionTruncated {
                key,
                entry,
                deleted,
            } => {
                if deleted == 0 {
                    return Task::none();
                }
                if let Some(session) = self
                    .sessions
                    .entries_mut()
                    .iter_mut()
                    .find(|s| s.agent_id == key)
                {
                    session.message_count = session.message_count.saturating_sub(deleted);
                }
                self.rebuild_session_cache();
                // A live merge while the truncate was in flight cleared `entry_rows`: `entry` then
                // indexes in-memory history, not stored rows, so the live transcript is left alone
                // until the next merge or reselect.
                if self.selected_session.as_deref() == Some(key.as_str())
                    && self.entry_rows.is_some()
                {
                    self.entries.truncate(entry);
                    self.entry_md.truncate(entry);
                    if let Some(rows) = self.entry_rows.as_mut() {
                        rows.truncate(entry);
                    }
                    self.expanded.retain(|(i, _)| *i < entry);
                    self.pending_collapses.retain(|(i, _)| *i < entry);
                    self.measure_cache
                        .borrow_mut()
                        .retain(|(i, _), _| *i < entry);
                }
                self.refresh()
            }
            SessionsMessage::RuntimeChanged => self.on_runtime_changed(workspaces),
            SessionsMessage::Toast(_) | SessionsMessage::LinkClicked(_) => Task::none(),
            SessionsMessage::RevealFile { target, workspace } => Task::perform(
                // The reveal stats and spawns a launcher: keep it out of the update thread.
                async move { media_markers::reveal_file_marker(&target, workspace.as_deref()) },
                SessionsMessage::FileRevealed,
            ),
            SessionsMessage::FileRevealed(result) => match result {
                Ok(()) => Task::none(),
                Err(error) => Task::done(SessionsMessage::Toast(ToastMessage::Error(error))),
            },
        }
    }

    // Expanding applies immediately, collapsing waits out the double-click window.
    fn handle_toggle_expand(&mut self, i: usize, j: usize) -> Task<SessionsMessage> {
        let key = (i, j);
        if self.expanded.contains(&key) {
            self.pending_collapses.insert(key);
            Task::perform(
                async { tokio::time::sleep(COLLAPSE_COMMIT_DELAY).await },
                move |()| SessionsMessage::ToggleCommit(i, j),
            )
        } else {
            self.expanded.insert(key);
            Task::none()
        }
    }

    fn clear_selection(&mut self) {
        self.selected_session = None;
        self.entries.clear();
        self.entry_md.clear();
        self.entry_rows = None;
        self.workspace_root = None;
        self.selected_loading = false;
        self.selected_error = None;
        self.expanded.clear();
        self.pending_collapses.clear();
        self.auto_scroll_enabled = false;
        self.measure_cache.borrow_mut().clear();
    }

    fn rebuild_session_cache(&mut self) {
        let items = session_rows(
            self.sessions.entries(),
            &crate::agent::registry::AGENT_REGISTRY.list(),
            chrono::Local::now(),
        );
        self.cached_session_items = items;
    }

    fn on_runtime_changed(
        &mut self,
        workspaces: &HashMap<String, Workspace>,
    ) -> Task<SessionsMessage> {
        self.rebuild_session_cache();
        Task::batch([self.merge_selected_transcript(workspaces), self.refresh()])
    }

    fn selected_workspace_root(&self, workspaces: &HashMap<String, Workspace>) -> Option<PathBuf> {
        self.selected_session
            .as_deref()
            .and_then(|key| {
                self.sessions
                    .entries()
                    .iter()
                    .find(|session| session.agent_id == key)
            })
            .map(|session| {
                if session.kind == crate::conversations::Kind::Assistant.as_str() {
                    format!("personal:{}", session.account)
                } else {
                    session.workspace.clone()
                }
            })
            .filter(|folder| !folder.is_empty())
            .and_then(|folder| workspace_root_for(&folder, workspaces))
    }

    fn adopt_workspace_root(&mut self, workspaces: &HashMap<String, Workspace>) -> bool {
        let root = self.selected_workspace_root(workspaces);
        if root == self.workspace_root {
            return false;
        }
        self.workspace_root = root;
        self.measure_cache.borrow_mut().clear();
        true
    }

    /// Merge the selected session's live transcript into the view while its agent is running.
    ///
    /// Append-oriented and diffed by the longest common entry prefix, so markdown re-parsing is
    /// limited to the changed tail and measurement-cache keys of unchanged entries stay valid.
    fn merge_selected_transcript(
        &mut self,
        workspaces: &HashMap<String, Workspace>,
    ) -> Task<SessionsMessage> {
        let Some(ref key) = self.selected_session else {
            return Task::none();
        };
        if self.selected_loading {
            return Task::none();
        }
        let Some(snapshot) = crate::agent::registry::AGENT_REGISTRY.snapshot(key) else {
            return Task::none();
        };
        let mut live = session_view::build_ledger(&snapshot.history);
        // A pending unreadable line is not in the in-memory history yet, so it is shown here.
        let pending = crate::session::unreadable::pending_lines(key);
        if !pending.is_empty() {
            live.extend(session_view::build_ledger(&pending));
        }
        // A workspace resolved after the first load re-parses the whole ledger.
        let root_changed = self.adopt_workspace_root(workspaces);
        let common = if root_changed {
            0
        } else {
            common_entry_prefix(&self.entries, &live)
        };
        if common == self.entries.len() && common == live.len() {
            return Task::none();
        }
        self.measure_cache
            .borrow_mut()
            .retain(|(i, _), _| *i < common);
        self.entries = live;
        // Live history positions, not stored rows: the merged ledger has no stored ids.
        self.entry_rows = None;
        self.entry_md.truncate(common);
        self.entry_md.extend(session_view::parse_entry_bodies(
            &self.entries[common..],
            self.workspace_root.as_deref(),
        ));

        // Live updates only auto-scroll when the user was already following.
        if self.auto_scroll_enabled {
            iced::widget::operation::snap_to_end(self.scrollable_id.clone())
        } else {
            Task::none()
        }
    }

    #[expect(clippy::too_many_lines)]
    pub(crate) fn view(
        &self,
        workspaces: &HashMap<String, Workspace>,
    ) -> Element<'_, SessionsMessage> {
        let mut content = column![];

        content = widgets::push_error_banner_inset(content, self.sessions.error());

        if !self.sessions.loaded() {
            content = content.push(widgets::scroll_h_inset(widgets::loading_text()));
        } else if !self.cached_session_items.is_empty() {
            let mut session_list = Column::new().spacing(theme::SPACE_4);
            for item in &self.cached_session_items {
                let is_selected = self.selected_session.as_deref() == Some(&item.agent_id);

                let mut title_row = iced::widget::Row::new()
                    .width(Length::Fill)
                    .spacing(theme::SPACE_6)
                    .align_y(Alignment::Center);
                if let Some(role) = item.role {
                    title_row = title_row.push(
                        theme::role_icon(&role)
                            .size(theme::TEXT_14)
                            .color(theme::role_badge_color_for(&role).0),
                    );
                }
                let title_color = if is_selected {
                    theme::ACCENT
                } else {
                    theme::TEXT_PRIMARY
                };
                title_row = title_row.push(
                    text(item.display_title(workspaces))
                        .size(theme::TEXT_13)
                        .color(title_color),
                );
                match item.activity {
                    SessionActivity::Working => {
                        title_row = title_row
                            .push(Space::new().width(Length::Fill))
                            .push(super::activity_dot());
                    }
                    // A frozen agent produces nothing: its row keeps its place.
                    SessionActivity::Paused => {
                        title_row = title_row
                            .push(Space::new().width(Length::Fill))
                            .push(text("paused").size(theme::TEXT_11).color(theme::TEXT_MUTED));
                    }
                    SessionActivity::Idle => {}
                }

                // A synthesised row (a run whose first message is not stored yet) has no stored
                // session.
                let count_label = item
                    .msg_count_label
                    .as_deref()
                    .or((item.activity == SessionActivity::Working).then_some("working"));

                let card = container(
                    column![
                        row![
                            button(
                                container(
                                    column![
                                        title_row,
                                        {
                                            // Meta row: messages left / tokens center / timestamp
                                            // right.
                                            let mut meta_row =
                                                iced::widget::Row::new().width(Length::Fill);
                                            if let Some(count) = count_label {
                                                meta_row = meta_row.push(widgets::secondary_text(
                                                    count,
                                                    theme::TEXT_11,
                                                ));
                                            }
                                            meta_row =
                                                meta_row.push(Space::new().width(Length::Fill));
                                            if let Some(token) = &item.token_label {
                                                meta_row = meta_row.push(widgets::secondary_text(
                                                    token,
                                                    theme::TEXT_11,
                                                ));
                                            }
                                            meta_row.push(Space::new().width(Length::Fill)).push(
                                                widgets::secondary_text(
                                                    &item.timestamp_label,
                                                    theme::TEXT_11,
                                                ),
                                            )
                                        },
                                        text(&item.agent_id)
                                            .size(theme::TEXT_11)
                                            .color(theme::TEXT_MUTED),
                                    ]
                                    .width(Length::Fill)
                                    .spacing(theme::SPACE_2),
                                )
                                .padding(theme::PAD_6)
                                .width(Length::Fill),
                            )
                            .width(Length::Fill)
                            .style(theme::button_text)
                            .on_press(SessionsMessage::SelectSession(item.agent_id.clone())),
                        ]
                        .width(Length::Fill)
                        .align_y(Alignment::Center),
                    ]
                    .spacing(theme::SPACE_2),
                )
                .style(theme::surface_card_style);

                let sess_row: Element<'_, SessionsMessage> = if item.msg_count_label.is_some() {
                    ContextMenu::new(
                        card,
                        vec![MenuItem::with_icon(
                            iced_fonts::lucide::advanced_text::trash,
                            "Delete".into(),
                            SessionsMessage::DeleteSession(item.agent_id.clone()),
                        )],
                    )
                    .into()
                } else {
                    card.into()
                };

                session_list = session_list.push(sess_row);
            }

            let session_scroll =
                widgets::vscroll_sized(session_list, Length::Fixed(350.0), Length::Shrink);

            // Transcript on the right side, wrapped in `responsive` so the bubble width is
            // measured.
            let workspace_root = self.workspace_root.as_deref();
            let transcript: iced::Element<'_, SessionsMessage> = if self.selected_loading {
                iced::widget::container(widgets::loading_text())
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .padding(theme::PAD_16)
                    .into()
            } else if let Some(err) = self.selected_error.as_deref() {
                container(widgets::error_banner_fill(err))
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .padding(theme::PAD_16)
                    .into()
            } else if self.selected_session.is_some() {
                // Truncate targets stored rows and is offered only on an idle session.
                let truncatable = self.entry_rows.is_some()
                    && self
                        .selected_session
                        .as_deref()
                        .is_some_and(|key| !crate::agent::registry::AGENT_REGISTRY.contains(key));
                let entries = &self.entries;
                let entry_md = &self.entry_md;
                let expanded = &self.expanded;
                let measure_cache = &self.measure_cache;
                let scrollable_id = self.scrollable_id.clone();
                responsive(move |size| {
                    // The transcript scrollable wrapper adds 8px padding per side, so the content
                    // width is narrower.
                    let text_width = ((size.width - 16.0) * BUBBLE_BODY_RATIO - 24.0).max(0.0);
                    let ctx = TranscriptCtx {
                        entries,
                        entry_md,
                        workspace_root,
                        expanded,
                        measure_cache,
                        text_width,
                        truncatable,
                    };
                    container(render_transcript(&ctx, &scrollable_id))
                        .width(Length::Fill)
                        .height(Length::Fill)
                        .padding([theme::PAD_8, 0.0])
                        .into()
                })
                .into()
            } else {
                container(
                    text("Select a session to view transcript.")
                        .size(theme::TEXT_13)
                        .color(theme::TEXT_MUTED),
                )
                .width(Length::Fill)
                .height(Length::Fill)
                .padding(theme::PAD_16)
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .into()
            };

            content = content.push(
                row![
                    session_scroll,
                    Space::new().width(theme::SPACE_12),
                    transcript
                ]
                .height(Length::Fill),
            );
        } else if self.sessions.error().is_none() {
            // A failed read must not masquerade as a legitimately empty list.
            content = content.push(widgets::empty_state_placeholder(
                lucide::layout_dashboard::<iced::Theme, iced::Renderer>(),
                "No sessions",
                theme::TEXT_MUTED,
            ));
        }

        widgets::page_with_dialog(content, widgets::no_dialog())
    }
}

fn common_entry_prefix(old: &[SessionEntry], new: &[SessionEntry]) -> usize {
    old.iter().zip(new).take_while(|(a, b)| a == b).count()
}

fn author_label<'a>(role: crate::ChatRole) -> Option<Element<'a, SessionsMessage>> {
    let name = match role {
        crate::ChatRole::System => "System",
        crate::ChatRole::User => "User",
        crate::ChatRole::Tool => "Tool",
        crate::ChatRole::Assistant => return None,
    };
    let label = widgets::secondary_text(name, theme::TEXT_11);
    Some(align_bubble(label, BubbleSide::Left))
}

fn bubble_row(
    role: crate::ChatRole,
    body: Column<'_, SessionsMessage>,
    menu: Option<MenuItem<SessionsMessage>>,
) -> Element<'_, SessionsMessage> {
    let assistant = matches!(role, crate::ChatRole::Assistant);
    let side = if assistant {
        BubbleSide::Right
    } else {
        BubbleSide::Left
    };
    let bubble: Element<'_, SessionsMessage> = container(body)
        .padding(theme::PAD_10)
        .style(theme::chat_bubble_style(assistant))
        .width(Length::FillPortion(3))
        .into();
    let bubble: Element<'_, SessionsMessage> = match menu {
        Some(item) => ContextMenu::new(bubble, vec![item]).into(),
        None => bubble,
    };
    let mut row = Column::new().spacing(theme::SPACE_2);
    if let Some(label) = author_label(role) {
        row = row.push(label);
    }
    row.push(align_bubble(bubble, side)).into()
}

/// Resolve the collapse measurement for an element at the current `text_width`, measuring on cache
/// miss.
///
/// A cache hit with the same content length and `font_size` is reused when its width bucket still
/// matches, re-measured via [`re_measure`] when only the bucket moved, and otherwise replaced.
#[expect(
    clippy::float_cmp,
    reason = "font sizes are theme constants passed verbatim; exact identity is intended"
)]
fn element_measurement(
    measure_cache: &RefCell<HashMap<(usize, usize), MessageMeasure>>,
    key: (usize, usize),
    text_width: f32,
    need_preview: bool,
    content: &str,
    font_size: f32,
    body: BodyText<'_>,
) -> (u32, Option<String>) {
    let bucket = width_bucket(text_width);
    let mut cache = measure_cache.borrow_mut();
    let same_body =
        |m: &MessageMeasure| m.source.len() == content.len() && m.font_size == font_size;
    let m = cache
        .entry(key)
        .or_insert_with(|| measure_message(content, body, text_width, font_size));
    if !same_body(m) {
        *m = measure_message(content, body, text_width, font_size);
    } else if m.width_bucket != bucket {
        *m = re_measure(m, text_width);
    }
    (
        m.wrapped_lines,
        if need_preview {
            m.preview.clone()
        } else {
            None
        },
    )
}

/// The 3-line preview when the element is collapsed, the expanded element otherwise.
fn collapsible_text_block(
    collapses: bool,
    is_expanded: bool,
    preview: Option<String>,
    color: iced::Color,
    size: f32,
    font: iced::Font,
    expanded: Element<'_, SessionsMessage>,
) -> Element<'_, SessionsMessage> {
    if !collapses || is_expanded {
        return expanded;
    }
    let Some(preview) = preview else {
        return expanded;
    };
    column![
        selectable_text(preview, color).size(size).font(font),
        lucide::ellipsis::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_11)
            .color(theme::TEXT_MUTED),
    ]
    .spacing(theme::SPACE_2)
    .into()
}

/// Wrap an element in the click-to-toggle area when it can collapse.
fn click_toggle(
    key: (usize, usize),
    active: bool,
    el: Element<'_, SessionsMessage>,
) -> Element<'_, SessionsMessage> {
    if active {
        widgets::click_to_toggle(
            el,
            SessionsMessage::ToggleExpand(key.0, key.1),
            SessionsMessage::ToggleCancel(key.0, key.1),
        )
    } else {
        el
    }
}

/// The collapse state of one element: whether the user expanded it, whether it renders more than
/// [`MAX_PREVIEW_LINES`] wrapped lines, and its measured 3-line preview.
fn collapse_state(
    ctx: &TranscriptCtx<'_>,
    key: (usize, usize),
    content: &str,
    font_size: f32,
    body: BodyText<'_>,
) -> (bool, bool, Option<String>) {
    let is_expanded = ctx.expanded.contains(&key);
    let (wrapped_lines, preview) = element_measurement(
        ctx.measure_cache,
        key,
        ctx.text_width,
        !is_expanded,
        content,
        font_size,
        body,
    );
    (is_expanded, wrapped_lines > MAX_PREVIEW_LINES, preview)
}

fn thinking_block<'a>(
    ctx: &TranscriptCtx<'a>,
    key: (usize, usize),
    content: &'a str,
) -> Element<'a, SessionsMessage> {
    let (is_expanded, collapses, preview) = collapse_state(
        ctx,
        key,
        content,
        theme::MARKDOWN_TEXT_SIZE,
        BodyText::Plain,
    );
    let header = row![
        lucide::brain::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_11)
            .color(theme::TEXT_MUTED),
        text("Thinking")
            .size(theme::TEXT_11)
            .color(theme::TEXT_MUTED),
    ]
    .spacing(theme::SPACE_4)
    .align_y(Alignment::Center);
    let body = collapsible_text_block(
        collapses,
        is_expanded,
        preview,
        theme::TEXT_MUTED,
        theme::TEXT_11,
        theme::FONT_REGULAR,
        selectable_text(content, theme::TEXT_MUTED)
            .size(theme::TEXT_11)
            .into(),
    );
    let whole: Element<'a, SessionsMessage> = column![header, body].spacing(theme::SPACE_4).into();
    click_toggle(key, collapses, whole)
}

/// The message/narration body with the 3-line collapse rule.
fn body_block<'a>(
    ctx: &TranscriptCtx<'a>,
    key: (usize, usize),
    content: &'a str,
    md: Option<&'a ParsedBody>,
    is_narration: bool,
) -> Element<'a, SessionsMessage> {
    let size = if is_narration {
        theme::NARRATION_TEXT_SIZE
    } else {
        theme::MARKDOWN_TEXT_SIZE
    };
    // A body with no parsed form — promoted reasoning, an unparsed message — drawn as plain text.
    let body = if md.is_some() {
        BodyText::Markdown(ctx.workspace_root)
    } else {
        BodyText::Plain
    };
    let (is_expanded, collapses, preview) = collapse_state(ctx, key, content, size, body);
    let font = if is_narration {
        theme::FONT_ITALIC
    } else {
        theme::FONT_REGULAR
    };
    let plain = || {
        selectable_text(content, theme::TEXT_PRIMARY)
            .size(size)
            .font(font)
            .into()
    };
    let expanded: Element<'a, SessionsMessage> = if let Some(parsed) = md {
        let settings = if is_narration {
            theme::narration_markdown_settings()
        } else {
            theme::markdown_settings()
        };
        let workspace = ctx.workspace_root;
        let link_message = move |url: String| match media_markers::file_link_target(&url) {
            Some(target) => SessionsMessage::RevealFile {
                target: target.to_string(),
                workspace: workspace.map(Path::to_path_buf),
            },
            None => SessionsMessage::LinkClicked(url),
        };
        media_markers::body(
            &parsed.attachments,
            &parsed.items,
            settings,
            link_message,
            plain,
        )
    } else {
        plain()
    };
    let el = collapsible_text_block(
        collapses,
        is_expanded,
        preview,
        theme::TEXT_PRIMARY,
        size,
        font,
        expanded,
    );
    click_toggle(key, collapses, el)
}

fn render_tool_round<'a>(
    ctx: &TranscriptCtx<'a>,
    i: usize,
    narration: Option<&'a str>,
    reasoning: Option<&'a str>,
    calls: &'a [ToolCallEntry],
) -> Element<'a, SessionsMessage> {
    let md = ctx.entry_md.get(i).and_then(|m| m.as_ref());
    let mut bubble_col = Column::new().spacing(theme::SPACE_4);

    if let Some(reasoning) = session_view::promoted_reasoning(narration, reasoning) {
        // The reasoning IS the narration for this round: render it in the narration's place.
        bubble_col = bubble_col.push(body_block(ctx, (i, 0), reasoning, None, true));
    } else {
        if let Some(reasoning) = reasoning {
            bubble_col = bubble_col.push(thinking_block(ctx, (i, 1), reasoning));
        }
        if let Some(narration) = narration {
            bubble_col = bubble_col.push(body_block(ctx, (i, 0), narration, md, true));
        }
    }

    for (j, call) in calls.iter().enumerate() {
        let key = (i, 2 + j);
        // Measured at `MARKDOWN_TEXT_SIZE` though rendered at `TEXT_11` — the err-toward-collapsing
        // bias.
        let result_state = call
            .result
            .as_deref()
            .filter(|result| !result.is_empty())
            .map(|result| {
                collapse_state(ctx, key, result, theme::MARKDOWN_TEXT_SIZE, BodyText::Plain)
            });
        // Only a result that actually collapses makes the tool block a click target.
        let collapses = result_state
            .as_ref()
            .is_some_and(|(_, collapses, _)| *collapses);
        // The tool block is wrapped in a click-to-toggle (not a button) so the whole block is the
        // target.
        let tool_block = container(session_view::tool_block(
            &call.tool,
            session_view::ToolBlockView::Full,
        ))
        .width(Length::Fill)
        .padding([theme::PAD_2, theme::PAD_4]);
        bubble_col = bubble_col.push(click_toggle(key, collapses, tool_block.into()));

        if let (Some(result), Some((is_expanded, collapses, preview))) =
            (call.result.as_deref(), result_state)
        {
            let expanded = selectable_text(result, theme::TEXT_SECONDARY)
                .size(theme::TEXT_11)
                .into();
            let el = collapsible_text_block(
                collapses,
                is_expanded,
                preview,
                theme::TEXT_SECONDARY,
                theme::TEXT_11,
                theme::FONT_REGULAR,
                expanded,
            );
            bubble_col = bubble_col.push(click_toggle(key, collapses, el));
        } else {
            // Empty or missing ToolResult record: the explicit placeholder.
            bubble_col = bubble_col.push(
                row![
                    lucide::arrow_down_to_line::<iced::Theme, iced::Renderer>()
                        .size(theme::TEXT_11)
                        .color(theme::TEXT_MUTED),
                    widgets::secondary_text("(no result)", theme::TEXT_10),
                ]
                .spacing(theme::SPACE_4)
                .align_y(Alignment::Center),
            );
        }
    }

    // One bubble for the whole round, same container as assistant text rounds.
    bubble_row(crate::ChatRole::Assistant, bubble_col, None)
}

fn render_entry<'a>(ctx: &TranscriptCtx<'a>, i: usize) -> Option<Element<'a, SessionsMessage>> {
    let entry = &ctx.entries[i];
    match entry {
        SessionEntry::Message {
            role,
            content,
            thinking,
        } => {
            if thinking.is_none() && content.is_none() {
                // Nothing to show but the author: the row is the author label.
                return author_label(*role);
            }
            let mut bubble_col = Column::new().spacing(theme::SPACE_4);
            if let Some(thinking) = thinking {
                bubble_col = bubble_col.push(thinking_block(ctx, (i, 1), thinking));
            }
            if let Some(content) = content {
                let md = ctx.entry_md.get(i).and_then(Option::as_ref);
                bubble_col = bubble_col.push(body_block(ctx, (i, 0), content, md, false));
            }
            let menu = (ctx.truncatable && matches!(role, crate::ChatRole::User))
                .then(|| MenuItem::new("Truncate".into(), SessionsMessage::TruncateSession(i)));
            Some(bubble_row(*role, bubble_col, menu))
        }
        SessionEntry::ToolRound {
            narration,
            reasoning,
            calls,
        } => Some(render_tool_round(
            ctx,
            i,
            narration.as_deref(),
            reasoning.as_deref(),
            calls,
        )),
    }
}

fn render_transcript<'a>(
    ctx: &TranscriptCtx<'a>,
    scrollable_id: &Id,
) -> Element<'a, SessionsMessage> {
    if ctx.entries.is_empty() {
        return text("No messages in this session.")
            .size(theme::TEXT_13)
            .color(theme::TEXT_MUTED)
            .into();
    }
    let mut items = Column::new().spacing(widgets::CHAT_VERTICAL_RHYTHM);
    for i in 0..ctx.entries.len() {
        if let Some(entry) = render_entry(ctx, i) {
            items = items.push(entry);
        }
    }
    widgets::vscroll_tracked(
        items,
        Length::Fill,
        Length::Fill,
        scrollable_id.clone(),
        SessionsMessage::ScrollChanged,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChatRole;

    fn msg(role: ChatRole, content: Option<&str>) -> SessionEntry {
        SessionEntry::Message {
            role,
            content: content.map(str::to_string),
            thinking: None,
        }
    }

    #[test]
    fn a_session_of_real_content_draws() {
        let long_word = "😀".repeat(800);
        let long_block = "Zeile mit Umlauten äöü ß\n".repeat(40);
        let multi_byte = concat!(
            "emoji 👩‍👩‍👧‍👦 and 𝕳𝖊𝖑𝖑𝖔, Hebrew שלום, Arabic مرحبا, CJK 漢字仮名交じり, ",
            "a zero-width \u{200b} joiner, a control \u{7}, combining e\u{301}\u{302}\u{303}",
        );
        let entries = [
            msg(ChatRole::User, Some(multi_byte)),
            msg(ChatRole::Assistant, Some(long_word.as_str())),
            msg(ChatRole::System, Some(long_block.as_str())),
            SessionEntry::Message {
                role: ChatRole::Assistant,
                content: Some(multi_byte.to_string()),
                thinking: Some(long_block.clone()),
            },
            SessionEntry::ToolRound {
                narration: Some(long_block.clone()),
                reasoning: Some(multi_byte.to_string()),
                calls: vec![ToolCallEntry {
                    tool_call_id: "call-1".to_string(),
                    tool: crate::agent::registry::RunningTool {
                        name: "shell".to_string(),
                        args: vec![("command".to_string(), long_word.clone())],
                    },
                    result: Some(long_block.clone()),
                }],
            },
        ];
        let entry_md = session_view::parse_entry_bodies(&entries, None);

        let mut collapsed = false;
        for text_width in [120.0, 300.0, 1400.0] {
            let expanded = HashSet::new();
            let cache = RefCell::new(HashMap::new());
            let ctx = TranscriptCtx {
                entries: &entries,
                entry_md: &entry_md,
                workspace_root: None,
                expanded: &expanded,
                measure_cache: &cache,
                text_width,
                truncatable: false,
            };
            for i in 0..entries.len() {
                render_entry(&ctx, i);
            }
            collapsed |= cache.borrow().values().any(|m| m.preview.is_some());
            // The same content at a moved width bucket: every cached entry is re-measured.
            let wider = TranscriptCtx {
                text_width: text_width + 200.0,
                ..ctx
            };
            for i in 0..entries.len() {
                render_entry(&wider, i);
            }
        }
        assert!(
            collapsed,
            "the long content must collapse, so the preview path ran"
        );
    }

    fn session_meta(agent_id: &str, message_count: usize) -> SessionMetadata {
        SessionMetadata {
            agent_id: agent_id.to_string(),
            last_activity: chrono::Utc::now(),
            message_count,
            token_length: None,
            kind: "assistant".to_string(),
            role: String::new(),
            name: String::new(),
            workspace: String::new(),
            account: "assistant".to_string(),
            ticket: String::new(),
        }
    }

    fn selected_state(entry_rows: Option<Vec<usize>>) -> SessionsState {
        let mut state = SessionsState::new();
        state.sessions.settle(Ok(vec![session_meta("agent-a", 3)]));
        state.selected_session = Some("agent-a".to_string());
        state.entries = vec![
            msg(ChatRole::User, Some("one")),
            msg(ChatRole::Assistant, Some("two")),
            msg(ChatRole::User, Some("three")),
        ];
        state.entry_md = vec![None, None, None];
        state.entry_rows = entry_rows;
        state.expanded.insert((2, 0));
        state.rebuild_session_cache();
        state
    }

    #[test]
    fn a_truncate_with_stored_rows_cuts_the_ledger_at_the_entry() {
        let mut state = selected_state(Some(vec![0, 1, 2]));
        let _ = state.update(
            SessionsMessage::SessionTruncated {
                key: "agent-a".to_string(),
                entry: 1,
                deleted: 2,
            },
            &HashMap::new(),
        );
        assert_eq!(state.entries.len(), 1);
        assert_eq!(state.entry_md.len(), 1);
        assert_eq!(state.entry_rows.as_deref(), Some(&[0][..]));
        assert!(state.expanded.is_empty());
        assert_eq!(state.sessions.entries()[0].message_count, 1);
        assert_eq!(
            state.cached_session_items[0].msg_count_label.as_deref(),
            Some("1 msgs")
        );
    }

    #[test]
    fn a_truncate_after_a_live_merge_leaves_the_live_transcript_alone() {
        let mut state = selected_state(None);
        let _ = state.update(
            SessionsMessage::SessionTruncated {
                key: "agent-a".to_string(),
                entry: 1,
                deleted: 2,
            },
            &HashMap::new(),
        );
        assert_eq!(state.entries.len(), 3);
        assert_eq!(state.entry_md.len(), 3);
        assert!(state.expanded.contains(&(2, 0)));
        assert_eq!(state.sessions.entries()[0].message_count, 1);
        assert_eq!(
            state.cached_session_items[0].msg_count_label.as_deref(),
            Some("1 msgs")
        );
    }

    fn label_meta(
        kind: &str,
        role: &str,
        name: &str,
        workspace: &str,
        account: &str,
        ticket: &str,
    ) -> SessionMetadata {
        SessionMetadata {
            agent_id: "agent-label".to_string(),
            last_activity: chrono::Utc::now(),
            message_count: 1,
            token_length: None,
            kind: kind.to_string(),
            role: role.to_string(),
            name: name.to_string(),
            workspace: workspace.to_string(),
            account: account.to_string(),
            ticket: ticket.to_string(),
        }
    }

    #[test]
    fn session_labels_come_from_the_conversation_columns() {
        let assistant = session_labels(&label_meta("assistant", "", "", "", "alice", ""));
        assert_eq!(assistant.role, Some(crate::Role::Assistant));
        assert_eq!(assistant.title, "alice");
        assert_eq!(assistant.workspace_name.as_deref(), Some("personal:alice"));
        assert!(assistant.custom_role.is_none());
        assert!(assistant.custom_identifier.is_none());

        let nameless_assistant = session_labels(&label_meta("assistant", "", "", "", "", ""));
        assert_eq!(nameless_assistant.title, "Assistant");
        assert!(nameless_assistant.workspace_name.is_none());

        let manager = session_labels(&label_meta("manager", "", "", "project", "admin", ""));
        assert_eq!(manager.role, Some(crate::Role::Manager));
        assert_eq!(manager.title, "project");
        assert_eq!(manager.workspace_name.as_deref(), Some("project"));

        let empty_manager = session_labels(&label_meta("manager", "", "", "", "admin", ""));
        assert_eq!(empty_manager.title, "Manager");
        assert!(empty_manager.workspace_name.is_none());

        let branch = session_labels(&label_meta("branch", "", "fix_bug", "project", "admin", ""));
        assert_eq!(branch.role, Some(crate::Role::Worker));
        assert_eq!(branch.title, "fix_bug");
        assert_eq!(branch.custom_identifier.as_deref(), Some("fix_bug"));

        let role_branch = session_labels(&label_meta(
            "role-branch",
            "writer",
            "draft",
            "project",
            "admin",
            "",
        ));
        assert_eq!(role_branch.role, Some(crate::Role::Custom));
        assert_eq!(role_branch.title, "writer");
        assert_eq!(role_branch.custom_role.as_deref(), Some("writer"));
        assert_eq!(role_branch.custom_identifier.as_deref(), Some("draft"));

        let role = session_labels(&label_meta(
            "role", "writer", "record", "project", "admin", "",
        ));
        assert_eq!(role.title, "writer");
        assert_eq!(role.custom_role.as_deref(), Some("writer"));
        assert!(role.custom_identifier.is_none());

        let stage = session_labels(&label_meta(
            "stage", "engineer", "", "project", "admin", "t-7",
        ));
        assert_eq!(stage.role, Some(crate::Role::Engineer));
        assert_eq!(stage.title, "t-7");

        let chain = session_labels(&label_meta("chain", "", "", "project", "admin", ""));
        assert_eq!(chain.role, None);
        assert_eq!(chain.title, "Chain");

        let cleanup = session_labels(&label_meta("cleanup", "", "", "project", "admin", ""));
        assert_eq!(cleanup.role, Some(crate::Role::Sanitation));
        assert_eq!(cleanup.title, "Cleanup");

        let discovery = session_labels(&label_meta("discovery", "", "", "project", "admin", ""));
        assert_eq!(discovery.role, Some(crate::Role::Discovery));
        assert_eq!(discovery.title, "Discovery");

        let run = session_labels(&label_meta(
            "run", "analyst", "question", "project", "admin", "",
        ));
        assert_eq!(run.role, Some(crate::Role::Analyst));
        assert_eq!(run.title, "question");
        assert_eq!(run.workspace_name.as_deref(), Some("project"));

        let unknown = session_labels(&label_meta("future-kind", "", "", "", "", ""));
        assert_eq!(unknown.title, "future-kind");
    }
}
