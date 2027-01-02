//! Agents page — the one page for every running agent and every stored conversation session.
//!
//! The list spans the full width until a session is selected: it lists the Active section (live
//! agent cards, re-read on its own clock) above the Sessions list (stored sessions, newest first);
//! selecting a session splits the page into the list on the left and the transcript on the right.
//! Cmd/Ctrl+K and the corner running indicator are the ways in.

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

mod active;
mod label;

/// Fraction of the transcript row width a chat bubble occupies (FillPortion 3 of a 3:1 row).
const BUBBLE_BODY_RATIO: f32 = 0.75;

/// Delay before a click-scheduled collapse applies: the widget's double-click window plus a
/// margin.
const COLLAPSE_COMMIT_DELAY: Duration =
    widgets::DOUBLE_CLICK_WINDOW.saturating_add(Duration::from_millis(50));

struct TranscriptCtx<'a> {
    entries: &'a [SessionEntry],
    entry_md: &'a [Option<ParsedBody>],
    /// Roots the markers resolve in, and whether the owning account is the admin.
    marker_roots: &'a [PathBuf],
    admin: bool,
    expanded: &'a HashSet<(usize, usize)>,
    measure_cache: &'a RefCell<HashMap<(usize, usize), MessageMeasure>>,
    text_width: f32,
    truncatable: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum AgentsMessage {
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

    /// A `[FILE:…]` marker was clicked: reveal `target` in the file manager under the transcript's
    /// marker rule.
    RevealFile {
        target: String,
        roots: Vec<PathBuf>,
        admin: bool,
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

    /// Stop pressed on an agent card; the target's key is never rendered.
    StopRequest(active::StopTarget),
    /// The stop dialog's danger button — start the async stop.
    StopConfirmed,
    /// Keep/Dismiss (or Escape/backdrop) — close with no effect.
    StopDismissed,
    /// The async stop finished; carries the toast outcome.
    StopFinished(Result<String, String>),
    /// Re-read the session list and the active rows.
    Tick,
    /// The active rows the tick read.
    ActiveRows(Result<Vec<active::ActiveRow>, String>),
    /// The selected guest account's own task-workspace roots finished reading.
    GuestRoots {
        account: String,
        signature: Vec<String>,
        roots: Vec<PathBuf>,
    },
    RuntimeChanged,
}

#[derive(Debug, Clone)]
struct CachedSessionItem {
    agent_id: String,
    role: Option<crate::Role>,
    title: String,
    msg_count_label: String,
    token_label: Option<String>,
    timestamp_label: String,
}

/// The session list's rows, newest activity first, with the agent id breaking ties.
fn session_rows(
    sessions: &[SessionMetadata],
    now: chrono::DateTime<chrono::Local>,
) -> Vec<CachedSessionItem> {
    let mut ordered: Vec<&SessionMetadata> = sessions.iter().collect();
    ordered.sort_by(|a, b| {
        b.last_activity
            .cmp(&a.last_activity)
            .then_with(|| a.agent_id.cmp(&b.agent_id))
    });
    ordered
        .into_iter()
        .map(|session| {
            let conv = label::ConversationRef::from_session(session);
            CachedSessionItem {
                agent_id: session.agent_id.clone(),
                role: label::role(&conv),
                title: label::card_title(&conv),
                msg_count_label: format!("{} msgs", session.message_count),
                token_label: session.token_length.map(theme::format_compact_tokens),
                timestamp_label: theme::format_relative_time(
                    &session.last_activity.to_rfc3339(),
                    now,
                ),
            }
        })
        .collect()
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

/// Wrap `content` in a right-click Delete menu for its stored session.
fn delete_menu<'a>(
    content: impl Into<Element<'a, AgentsMessage>>,
    agent_id: String,
) -> Element<'a, AgentsMessage> {
    ContextMenu::new(
        content,
        vec![MenuItem::with_icon(
            iced_fonts::lucide::advanced_text::trash,
            "Delete".into(),
            AgentsMessage::DeleteSession(agent_id),
        )],
    )
    .into()
}

/// The Sessions list: stored sessions minus those already shown in the Active section.
fn listed_sessions<'a>(
    items: &'a [CachedSessionItem],
    active_ids: &HashSet<String>,
) -> Vec<&'a CachedSessionItem> {
    items
        .iter()
        .filter(|item| !active_ids.contains(&item.agent_id))
        .collect()
}

/// The selected session's owning account and workspace root.
#[derive(Default)]
struct SelectedSessionContext {
    account: Option<String>,
    root: Option<PathBuf>,
}

pub(crate) struct AgentsState {
    sessions: super::common::PolledList<SessionMetadata>,
    active_rows: super::common::PolledList<active::ActiveRow>,
    /// The active-work stop awaiting confirmation; its key is never rendered.
    pending_stop: Option<active::StopTarget>,
    selected_session: Option<String>,
    entries: Vec<SessionEntry>,
    entry_md: Vec<Option<ParsedBody>>,
    workspace_root: Option<PathBuf>,
    /// Roots the transcript's markers resolve in: the session workspace, plus the guest's own for a
    /// guest account.
    marker_roots: Vec<PathBuf>,
    /// The selected session's owning account is the admin (the desktop owner's side).
    admin: bool,
    /// The guest account whose task-workspace roots `guest_task_roots` holds.
    guest_roots_account: Option<String>,
    /// The workspace keys the guest's roots were last read for.
    guest_roots_signature: Vec<String>,
    /// The selected guest account's own task-workspace roots, read asynchronously.
    guest_task_roots: Vec<PathBuf>,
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

impl AgentsState {
    pub(crate) fn new() -> Self {
        Self {
            sessions: super::common::PolledList::new(),
            active_rows: super::common::PolledList::new(),
            pending_stop: None,
            selected_session: None,
            entries: Vec::new(),
            entry_md: Vec::new(),
            workspace_root: None,
            marker_roots: Vec::new(),
            admin: true,
            guest_roots_account: None,
            guest_roots_signature: Vec::new(),
            guest_task_roots: Vec::new(),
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

    /// Re-read the session list. A read already in flight queues one more when `requeue` (a
    /// change landed), so the last change of a burst is never lost; a poll passes `false` so a slow
    /// read is never re-issued back to back.
    fn refresh_sessions(&mut self, requeue: bool) -> Task<AgentsMessage> {
        if !self.sessions.begin() {
            if requeue {
                self.refresh_pending = true;
            }
            return Task::none();
        }
        Task::perform(
            async {
                crate::session::store()
                    .list_sessions_with_metadata_checked()
                    .await
                    .map_err(|e| e.to_string())
            },
            AgentsMessage::Settled,
        )
    }

    /// Re-read the active rows on the page's clock.
    fn refresh_active(&mut self) -> Task<AgentsMessage> {
        if !self.active_rows.begin() {
            return Task::none();
        }
        Task::perform(active::active_rows(), AgentsMessage::ActiveRows)
    }

    /// Re-read both lists: entering the page, and after a delete, truncation or runtime change.
    fn refresh(&mut self) -> Task<AgentsMessage> {
        Task::batch([self.refresh_sessions(true), self.refresh_active()])
    }

    /// Poll both lists on the page's clock; a read already in flight is left to finish.
    fn poll(&mut self) -> Task<AgentsMessage> {
        Task::batch([self.refresh_sessions(false), self.refresh_active()])
    }

    /// The Active empty placeholder shows only after a successful read, never while loading or
    /// after a failure.
    fn active_placeholder_allowed(&self) -> bool {
        self.active_rows.loaded() && self.active_rows.error().is_none()
    }

    /// The Sessions empty placeholder shows only after a successful read, never after a failure.
    fn sessions_placeholder_allowed(&self) -> bool {
        self.sessions.loaded() && self.sessions.error().is_none()
    }

    /// Entering the page: merge the selected live transcript and refresh both lists.
    pub(crate) fn enter(&mut self, workspaces: &HashMap<String, Workspace>) -> Task<AgentsMessage> {
        let merge = self.merge_selected_transcript(workspaces);
        let refresh = self.refresh();
        let roots = self.refresh_guest_roots(workspaces);
        Task::batch([merge, refresh, roots])
    }

    /// Escape: dismiss the pending stop confirmation first, then drop the open session. `true`
    /// when something was closed.
    pub(crate) fn escape(&mut self) -> (bool, Task<AgentsMessage>) {
        if self.pending_stop.take().is_some() {
            return (true, Task::none());
        }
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
        msg: AgentsMessage,
        workspaces: &HashMap<String, Workspace>,
    ) -> Task<AgentsMessage> {
        match msg {
            AgentsMessage::Settled(result) => {
                self.sessions.settle(result);
                if self.adopt_session_context(workspaces) {
                    self.entry_md = session_view::parse_entry_bodies(
                        &self.entries,
                        &self.marker_roots,
                        self.admin,
                    );
                }
                self.rebuild_session_cache();
                let roots = self.refresh_guest_roots(workspaces);
                // Changes that landed while this read was in flight are older than the reply.
                if std::mem::take(&mut self.refresh_pending) {
                    return Task::batch([self.refresh_sessions(true), roots]);
                }
                roots
            }
            AgentsMessage::SelectSession(key) => {
                self.selected_session = Some(key.clone());
                self.selected_loading = true;
                self.selected_error = None;
                self.expanded.clear();
                self.pending_collapses.clear();
                self.guest_roots_account = None;
                self.guest_roots_signature.clear();
                self.guest_task_roots.clear();
                // The measurement cache is cleared in SessionMessages when the new session's
                // messages arrive.
                let load = Task::perform(
                    async move {
                        let store = crate::session::store();
                        match store.load_checked(&key).await {
                            Ok(messages) => Ok::<_, (String, String)>((key, messages)),
                            Err(e) => Err((key, e.to_string())),
                        }
                    },
                    |res| match res {
                        Ok((key, messages)) => AgentsMessage::SessionMessages(key, messages),
                        Err((key, error)) => AgentsMessage::SessionError { key, error },
                    },
                );
                Task::batch([load, self.refresh_guest_roots(workspaces)])
            }
            AgentsMessage::SessionMessages(key, messages) => {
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
                    self.adopt_session_context(workspaces);
                    self.entry_md = session_view::parse_entry_bodies(
                        &self.entries,
                        &self.marker_roots,
                        self.admin,
                    );
                    self.measure_cache.borrow_mut().clear();
                    self.pending_collapses.clear();
                    self.selected_loading = false;
                    self.selected_error = None;
                    let snap = iced::widget::operation::snap_to_end(self.scrollable_id.clone());
                    let roots = self.refresh_guest_roots(workspaces);
                    // A live agent with no stored messages shows its live transcript right away.
                    if crate::agent::registry::AGENT_REGISTRY.contains(&key) {
                        return Task::batch([
                            self.merge_selected_transcript(workspaces),
                            snap,
                            roots,
                        ]);
                    }
                    return Task::batch([snap, roots]);
                }
                Task::none()
            }
            AgentsMessage::GuestRoots {
                account,
                signature,
                roots,
            } => {
                if self.guest_roots_account.as_deref() == Some(account.as_str())
                    && self.guest_roots_signature == signature
                {
                    self.guest_task_roots = roots;
                    if self.adopt_session_context(workspaces) {
                        self.entry_md = session_view::parse_entry_bodies(
                            &self.entries,
                            &self.marker_roots,
                            self.admin,
                        );
                    }
                }
                Task::none()
            }
            AgentsMessage::SessionError { key, error } => {
                if self.selected_session.as_deref() == Some(&key) {
                    self.selected_error = Some(error);
                    self.selected_loading = false;
                }
                Task::none()
            }
            AgentsMessage::ScrollChanged(viewport) => {
                // The fit check must stay first: `relative_offset` divides by the content height.
                self.auto_scroll_enabled = viewport.content_bounds().height
                    <= viewport.bounds().height
                    || viewport.relative_offset().y >= 0.99;
                Task::none()
            }
            AgentsMessage::ToggleExpand(i, j) => self.handle_toggle_expand(i, j),
            AgentsMessage::ToggleCancel(i, j) => {
                // Double-click word/line selection: the scheduled collapse is canceled.
                self.pending_collapses.remove(&(i, j));
                Task::none()
            }
            AgentsMessage::ToggleCommit(i, j) => {
                if self.pending_collapses.remove(&(i, j)) {
                    self.expanded.remove(&(i, j));
                }
                Task::none()
            }
            AgentsMessage::DeleteSession(key) => Task::perform(
                async move {
                    let store = crate::session::store();
                    let deleted = store.delete(&key).await.map_err(|e| e.to_string())?;
                    Ok::<_, String>((key, deleted))
                },
                |res| match res {
                    Ok((key, deleted)) => AgentsMessage::SessionDeleted(key, deleted),
                    Err(e) => AgentsMessage::Toast(ToastMessage::Error(e)),
                },
            ),
            AgentsMessage::SessionDeleted(key, deleted) => {
                self.sessions.entries_mut().retain(|s| s.agent_id != key);
                self.rebuild_session_cache();
                if self.selected_session.as_deref() == Some(&key) {
                    self.clear_selection();
                }
                // A read in flight may predate the delete and would put the row back.
                let refresh = self.refresh();
                // Only claim a "Deleted" success when a real row removal happened.
                let toast = if deleted {
                    Task::done(AgentsMessage::Toast(ToastMessage::Deleted))
                } else {
                    Task::none()
                };
                Task::batch([refresh, toast])
            }
            AgentsMessage::TruncateSession(entry) => {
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
                        Ok((key, entry, deleted)) => AgentsMessage::SessionTruncated {
                            key,
                            entry,
                            deleted,
                        },
                        Err(e) => AgentsMessage::Toast(ToastMessage::Error(e)),
                    },
                )
            }
            AgentsMessage::SessionTruncated {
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
            AgentsMessage::RuntimeChanged => {
                self.rebuild_session_cache();
                Task::batch([self.merge_selected_transcript(workspaces), self.refresh()])
            }
            AgentsMessage::StopRequest(target) => {
                // Confirmation only; the target's key is never displayed.
                self.pending_stop = Some(target);
                Task::none()
            }
            AgentsMessage::StopConfirmed => {
                let Some(target) = self.pending_stop.take() else {
                    return Task::none();
                };
                // Fire the run's signal and stop its row, silently: only the GUI gets a toast.
                let key = target.key;
                Task::perform(
                    async move {
                        match crate::cancel::cancel_research_run(&key).await {
                            Ok(crate::cancel::CancelOutcome::Signalled) => Ok(
                                "Stopped — agents signalled; the work is cancelled.".to_string(),
                            ),
                            Ok(crate::cancel::CancelOutcome::Swept) => {
                                Ok("Stopped — the row is stopped.".to_string())
                            }
                            Err(e) => {
                                tracing::warn!(
                                    key = %key,
                                    error = %e,
                                    "Run cancel failed"
                                );
                                Err(format!("could not stop the work: {e}"))
                            }
                        }
                    },
                    AgentsMessage::StopFinished,
                )
            }
            AgentsMessage::StopDismissed => {
                self.pending_stop = None;
                Task::none()
            }
            AgentsMessage::StopFinished(result) => match result {
                Ok(text) => Task::done(AgentsMessage::Toast(ToastMessage::SuccessMsg(text))),
                Err(text) => Task::done(AgentsMessage::Toast(ToastMessage::Error(text))),
            },
            AgentsMessage::Tick => self.poll(),
            AgentsMessage::ActiveRows(result) => {
                self.active_rows.settle(result);
                Task::none()
            }
            AgentsMessage::Toast(_) | AgentsMessage::LinkClicked(_) => Task::none(),
            AgentsMessage::RevealFile {
                target,
                roots,
                admin,
            } => Task::perform(
                // The reveal stats and spawns a launcher: keep it out of the update thread.
                async move { media_markers::reveal_file_marker(&target, &roots, admin) },
                AgentsMessage::FileRevealed,
            ),
            AgentsMessage::FileRevealed(result) => match result {
                Ok(()) => Task::none(),
                Err(error) => Task::done(AgentsMessage::Toast(ToastMessage::Error(error))),
            },
        }
    }

    // Expanding applies immediately, collapsing waits out the double-click window.
    fn handle_toggle_expand(&mut self, i: usize, j: usize) -> Task<AgentsMessage> {
        let key = (i, j);
        if self.expanded.contains(&key) {
            self.pending_collapses.insert(key);
            Task::perform(
                async { tokio::time::sleep(COLLAPSE_COMMIT_DELAY).await },
                move |()| AgentsMessage::ToggleCommit(i, j),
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
        self.marker_roots.clear();
        self.admin = true;
        self.guest_roots_account = None;
        self.guest_roots_signature.clear();
        self.guest_task_roots.clear();
        self.selected_loading = false;
        self.selected_error = None;
        self.expanded.clear();
        self.pending_collapses.clear();
        self.auto_scroll_enabled = false;
        self.measure_cache.borrow_mut().clear();
    }

    fn rebuild_session_cache(&mut self) {
        self.cached_session_items = session_rows(self.sessions.entries(), chrono::Local::now());
    }

    /// The selected session's owning account and workspace root: a live agent's, else the stored
    /// session's. An empty account is the product's own admin-side pipeline work.
    fn selected_session_context(
        &self,
        workspaces: &HashMap<String, Workspace>,
    ) -> SelectedSessionContext {
        let Some(key) = self.selected_session.as_deref() else {
            return SelectedSessionContext::default();
        };
        // A live agent knows its workspace before its first message is stored.
        if let Some(handle) = crate::agent::registry::AGENT_REGISTRY
            .list()
            .into_iter()
            .find(|handle| handle.agent_id == key)
        {
            return SelectedSessionContext {
                account: Some(handle.account),
                root: (!handle.workspace_path.is_empty())
                    .then(|| PathBuf::from(handle.workspace_path)),
            };
        }
        let Some(session) = self
            .sessions
            .entries()
            .iter()
            .find(|session| session.agent_id == key)
        else {
            return SelectedSessionContext::default();
        };
        let folder = if session.kind == crate::conversations::Kind::Assistant.as_str() {
            format!("personal:{}", session.account)
        } else {
            session.workspace.clone()
        };
        SelectedSessionContext {
            account: Some(session.account.clone()),
            root: (!folder.is_empty())
                .then(|| workspace_root_for(&folder, workspaces))
                .flatten(),
        }
    }

    /// The selected guest's workspace keys as the session list and live agents currently name
    /// them: a change means its task-workspace roots may have changed.
    fn guest_workspace_signature(&self, account: &str) -> Vec<String> {
        let mut keys: Vec<String> = self
            .sessions
            .entries()
            .iter()
            .filter(|session| session.account == account && !session.workspace.is_empty())
            .map(|session| session.workspace.clone())
            .collect();
        keys.extend(
            crate::agent::registry::AGENT_REGISTRY
                .list()
                .into_iter()
                .filter(|handle| handle.account == account && !handle.workspace_path.is_empty())
                .map(|handle| handle.workspace_path),
        );
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Read the selected guest account's own task-workspace roots, clearing a previous account's
    /// roots when the selection changes so one guest's folders never leak into another's rule.
    /// The store is read only when the account or its workspace keys change, not on every poll.
    fn refresh_guest_roots(
        &mut self,
        workspaces: &HashMap<String, Workspace>,
    ) -> Task<AgentsMessage> {
        let Some(account) = self
            .selected_session_context(workspaces)
            .account
            .filter(|account| !crate::users::marker_admin(account))
        else {
            self.guest_roots_account = None;
            self.guest_roots_signature.clear();
            self.guest_task_roots.clear();
            return Task::none();
        };
        let signature = self.guest_workspace_signature(&account);
        if self.guest_roots_account.as_deref() == Some(account.as_str())
            && self.guest_roots_signature == signature
        {
            return Task::none();
        }
        if self.guest_roots_account.as_deref() != Some(account.as_str()) {
            self.guest_task_roots.clear();
        }
        self.guest_roots_account = Some(account.clone());
        self.guest_roots_signature.clone_from(&signature);
        Task::perform(
            async move {
                let roots = crate::users::own_task_workspace_roots(&account).await;
                (account, signature, roots)
            },
            |(account, signature, roots)| AgentsMessage::GuestRoots {
                account,
                signature,
                roots,
            },
        )
    }

    fn adopt_session_context(&mut self, workspaces: &HashMap<String, Workspace>) -> bool {
        let SelectedSessionContext { account, root } = self.selected_session_context(workspaces);
        let account = account.as_deref().unwrap_or("");
        let admin = crate::users::marker_admin(account);
        let context: Vec<PathBuf> = root.iter().cloned().collect();
        let guest_task_roots: &[PathBuf] = if admin { &[] } else { &self.guest_task_roots };
        let roots = crate::users::compose_marker_roots(account, &context, guest_task_roots);
        if root == self.workspace_root && admin == self.admin && roots == self.marker_roots {
            return false;
        }
        self.workspace_root = root;
        self.admin = admin;
        self.marker_roots = roots;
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
    ) -> Task<AgentsMessage> {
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
        let root_changed = self.adopt_session_context(workspaces);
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
            &self.marker_roots,
            self.admin,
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
    ) -> Element<'_, AgentsMessage> {
        let stored: HashSet<String> = self
            .sessions
            .entries()
            .iter()
            .map(|session| session.agent_id.clone())
            .collect();
        let active_ids: HashSet<String> = crate::agent::registry::AGENT_REGISTRY
            .list()
            .into_iter()
            .map(|handle| handle.agent_id)
            .collect();

        // Left column: the Active section above the Sessions list.
        let compact = self.selected_session.is_some();
        let mut left = Column::new().spacing(theme::SPACE_8);
        left = left.push(widgets::secondary_text("Active", theme::TEXT_11));
        left = widgets::push_error_banner(left, self.active_rows.error());
        left = left.push(active::section(
            workspaces,
            self.active_rows.entries(),
            self.selected_session.as_deref(),
            &stored,
            self.active_placeholder_allowed(),
            compact,
        ));
        // Live registry work renders immediately; the loading line only covers an empty first read.
        if !self.active_rows.loaded() && crate::agent::registry::AGENT_REGISTRY.list().is_empty() {
            left = left.push(widgets::scroll_h_inset(widgets::loading_text()));
        }
        left = left.push(Space::new().height(theme::SPACE_12));
        left = left.push(widgets::secondary_text("Sessions", theme::TEXT_11));
        left = widgets::push_error_banner(left, self.sessions.error());
        if !self.sessions.loaded() {
            left = left.push(widgets::scroll_h_inset(widgets::loading_text()));
        } else {
            let items = listed_sessions(&self.cached_session_items, &active_ids);
            if items.is_empty() {
                if self.sessions_placeholder_allowed() {
                    left = left.push(
                        container(widgets::empty_state_placeholder(
                            lucide::layout_dashboard::<iced::Theme, iced::Renderer>(),
                            "No sessions",
                            theme::TEXT_MUTED,
                        ))
                        .height(Length::Fixed(120.0)),
                    );
                }
            } else {
                let mut session_list = Column::new().spacing(theme::SPACE_4);
                for item in items {
                    let is_selected =
                        self.selected_session.as_deref() == Some(item.agent_id.as_str());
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
                        text(item.title.clone())
                            .size(theme::TEXT_13)
                            .color(title_color),
                    );
                    // Meta row: messages left / tokens center / timestamp right.
                    let mut meta_row = iced::widget::Row::new().width(Length::Fill);
                    meta_row = meta_row.push(widgets::secondary_text(
                        item.msg_count_label.clone(),
                        theme::TEXT_11,
                    ));
                    meta_row = meta_row.push(Space::new().width(Length::Fill));
                    if let Some(token) = &item.token_label {
                        meta_row =
                            meta_row.push(widgets::secondary_text(token.clone(), theme::TEXT_11));
                    }
                    meta_row = meta_row.push(Space::new().width(Length::Fill)).push(
                        widgets::secondary_text(item.timestamp_label.clone(), theme::TEXT_11),
                    );

                    let card = container(
                        button(
                            container(
                                column![
                                    title_row,
                                    meta_row,
                                    text(item.agent_id.clone())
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
                        .on_press(AgentsMessage::SelectSession(item.agent_id.clone())),
                    )
                    .style(theme::surface_card_style);
                    // Every listed row is a stored session, so Delete is always offered.
                    let sess_row: Element<'_, AgentsMessage> =
                        delete_menu(card, item.agent_id.clone());
                    session_list = session_list.push(sess_row);
                }
                left = left.push(session_list);
            }
        }
        let left_scroll = widgets::vscroll_sized(
            left,
            if compact {
                Length::Fixed(350.0)
            } else {
                Length::Fill
            },
            Length::Shrink,
        );

        let content: Element<'_, AgentsMessage> = if compact {
            // Transcript on the right side, wrapped in `responsive` so the bubble width is
            // measured.
            let marker_roots = self.marker_roots.as_slice();
            let admin = self.admin;
            let transcript: iced::Element<'_, AgentsMessage> = if self.selected_loading {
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
            } else {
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
                        marker_roots,
                        admin,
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
            };
            row![left_scroll, Space::new().width(theme::SPACE_12), transcript]
                .height(Length::Fill)
                .into()
        } else {
            left_scroll
        };
        let confirm_layer = if let Some(target) = self.pending_stop.as_ref() {
            active::stop_confirm_dialog(target)
        } else {
            widgets::no_dialog()
        };
        widgets::page_with_dialog(content, confirm_layer)
    }
}

fn common_entry_prefix(old: &[SessionEntry], new: &[SessionEntry]) -> usize {
    old.iter().zip(new).take_while(|(a, b)| a == b).count()
}

fn author_label<'a>(role: crate::ChatRole) -> Option<Element<'a, AgentsMessage>> {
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
    body: Column<'_, AgentsMessage>,
    menu: Option<MenuItem<AgentsMessage>>,
) -> Element<'_, AgentsMessage> {
    let assistant = matches!(role, crate::ChatRole::Assistant);
    let side = if assistant {
        BubbleSide::Right
    } else {
        BubbleSide::Left
    };
    let bubble: Element<'_, AgentsMessage> = container(body)
        .padding(theme::PAD_10)
        .style(theme::chat_bubble_style(assistant))
        .width(Length::FillPortion(3))
        .into();
    let bubble: Element<'_, AgentsMessage> = match menu {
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
    expanded: Element<'_, AgentsMessage>,
) -> Element<'_, AgentsMessage> {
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
    el: Element<'_, AgentsMessage>,
) -> Element<'_, AgentsMessage> {
    if active {
        widgets::click_to_toggle(
            el,
            AgentsMessage::ToggleExpand(key.0, key.1),
            AgentsMessage::ToggleCancel(key.0, key.1),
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
) -> Element<'a, AgentsMessage> {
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
    let whole: Element<'a, AgentsMessage> = column![header, body].spacing(theme::SPACE_4).into();
    click_toggle(key, collapses, whole)
}

/// The message/narration body with the 3-line collapse rule.
fn body_block<'a>(
    ctx: &TranscriptCtx<'a>,
    key: (usize, usize),
    content: &'a str,
    md: Option<&'a ParsedBody>,
    is_narration: bool,
) -> Element<'a, AgentsMessage> {
    let size = if is_narration {
        theme::NARRATION_TEXT_SIZE
    } else {
        theme::MARKDOWN_TEXT_SIZE
    };
    // A body with no parsed form — promoted reasoning, an unparsed message — drawn as plain text.
    let body = match md {
        Some(parsed) => BodyText::Preprocessed(&parsed.display_text),
        None => BodyText::Plain,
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
    let expanded: Element<'a, AgentsMessage> = if let Some(parsed) = md {
        let settings = if is_narration {
            theme::narration_markdown_settings()
        } else {
            theme::markdown_settings()
        };
        let roots = ctx.marker_roots.to_vec();
        let admin = ctx.admin;
        let reveal_message = move |target: String| AgentsMessage::RevealFile {
            target,
            roots: roots.clone(),
            admin,
        };
        media_markers::body(
            &parsed.attachments,
            &parsed.items,
            settings,
            AgentsMessage::LinkClicked,
            reveal_message,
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
) -> Element<'a, AgentsMessage> {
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

fn render_entry<'a>(ctx: &TranscriptCtx<'a>, i: usize) -> Option<Element<'a, AgentsMessage>> {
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
                .then(|| MenuItem::new("Truncate".into(), AgentsMessage::TruncateSession(i)));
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
) -> Element<'a, AgentsMessage> {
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
        AgentsMessage::ScrollChanged,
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
        let entry_md = session_view::parse_entry_bodies(&entries, &[], true);

        let mut collapsed = false;
        for text_width in [120.0, 300.0, 1400.0] {
            let expanded = HashSet::new();
            let cache = RefCell::new(HashMap::new());
            let ctx = TranscriptCtx {
                entries: &entries,
                entry_md: &entry_md,
                marker_roots: &[],
                admin: true,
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

    fn selected_state(entry_rows: Option<Vec<usize>>) -> AgentsState {
        let mut state = AgentsState::new();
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
    fn a_guest_transcript_includes_its_task_workspace_roots() {
        let mut state = AgentsState::new();
        let mut meta = session_meta("agent-a", 1);
        meta.account = "guest".to_string();
        state.sessions.settle(Ok(vec![meta]));
        state.selected_session = Some("agent-a".to_string());
        let task_dir = tempfile::tempdir().unwrap();
        let task_root = crate::stored_workspace_path(task_dir.path());
        state.guest_roots_account = Some("guest".to_string());
        state.guest_task_roots = vec![task_root.clone()];
        assert!(state.adopt_session_context(&HashMap::new()));
        assert!(!state.admin);
        assert!(state.marker_roots.contains(&task_root));
        assert!(state.marker_roots.contains(&crate::stored_workspace_path(
            &crate::users::personal_workspace_path("guest")
        )));
    }

    #[test]
    fn guest_roots_refresh_tracks_account_and_workspace_changes_only() {
        let guest = format!("guest_sig_{}", crate::generate_id());
        let mut state = AgentsState::new();
        let mut first = session_meta("agent-a", 1);
        first.account = guest.clone();
        first.workspace = "task-a".to_string();
        state.sessions.settle(Ok(vec![first]));
        state.selected_session = Some("agent-a".to_string());
        state.guest_roots_account = Some(guest.clone());
        state.guest_roots_signature = vec!["task-a".to_string()];
        state.guest_task_roots = vec![PathBuf::from("/guest-task-a")];
        let _ = state.refresh_guest_roots(&HashMap::new());
        assert_eq!(state.guest_roots_account.as_deref(), Some(guest.as_str()));
        assert_eq!(
            state.guest_task_roots,
            vec![PathBuf::from("/guest-task-a")],
            "an unchanged workspace set keeps the guest's task roots"
        );
        let mut second = session_meta("agent-b", 1);
        second.account = guest.clone();
        second.workspace = "task-b".to_string();
        state.sessions.settle(Ok(vec![
            {
                let mut meta = session_meta("agent-a", 1);
                meta.account = guest.clone();
                meta.workspace = "task-a".to_string();
                meta
            },
            second,
        ]));
        assert_eq!(
            state.guest_workspace_signature(&guest),
            vec!["task-a".to_string(), "task-b".to_string()]
        );
        let _ = state.refresh_guest_roots(&HashMap::new());
        assert_eq!(
            state.guest_roots_signature,
            vec!["task-a".to_string(), "task-b".to_string()],
            "a changed workspace set is tracked and re-queried"
        );
    }

    #[test]
    fn changing_the_selected_guest_clears_the_previous_task_roots() {
        let mut state = AgentsState::new();
        let mut first = session_meta("agent-a", 1);
        first.account = "guest-a".to_string();
        let mut second = session_meta("agent-b", 1);
        second.account = "guest-b".to_string();
        state.sessions.settle(Ok(vec![first, second]));
        state.selected_session = Some("agent-b".to_string());
        state.guest_roots_account = Some("guest-a".to_string());
        state.guest_task_roots = vec![PathBuf::from("/old-guest-root")];
        let _ = state.refresh_guest_roots(&HashMap::new());
        assert_eq!(state.guest_roots_account.as_deref(), Some("guest-b"));
        assert!(
            state.guest_task_roots.is_empty(),
            "one guest's roots never survive into another's rule"
        );
    }

    #[test]
    fn a_truncate_with_stored_rows_cuts_the_ledger_at_the_entry() {
        let mut state = selected_state(Some(vec![0, 1, 2]));
        let _ = state.update(
            AgentsMessage::SessionTruncated {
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
        assert_eq!(state.cached_session_items[0].msg_count_label, "1 msgs");
    }

    #[test]
    fn a_truncate_after_a_live_merge_leaves_the_live_transcript_alone() {
        let mut state = selected_state(None);
        let _ = state.update(
            AgentsMessage::SessionTruncated {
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
        assert_eq!(state.cached_session_items[0].msg_count_label, "1 msgs");
    }
    #[test]
    fn escape_closes_the_stop_confirmation_then_the_selection() {
        let mut state = selected_state(Some(vec![0, 1, 2]));
        state.pending_stop = Some(active::StopTarget {
            key: "row-1".to_string(),
        });
        let (closed, _) = state.escape();
        assert!(closed);
        assert!(
            state.pending_stop.is_none(),
            "stop confirmation closes first"
        );
        assert_eq!(
            state.selected_session.as_deref(),
            Some("agent-a"),
            "the selection stays until the next Escape"
        );
        let (closed, _) = state.escape();
        assert!(closed);
        assert!(
            state.selected_session.is_none(),
            "the selection clears next"
        );
        let (closed, _) = state.escape();
        assert!(!closed, "nothing left to close");
    }
    #[test]
    fn the_sessions_list_excludes_sessions_shown_in_active() {
        let mut state = AgentsState::new();
        state.sessions.settle(Ok(vec![
            session_meta("agent-a", 3),
            session_meta("agent-b", 2),
        ]));
        state.rebuild_session_cache();
        let active: HashSet<String> = ["agent-a".to_string()].into_iter().collect();
        let listed = listed_sessions(&state.cached_session_items, &active);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].agent_id, "agent-b");
    }
    #[test]
    fn a_failed_read_surfaces_its_error_and_suppresses_the_empty_state() {
        let mut state = AgentsState::new();
        assert!(!state.active_placeholder_allowed(), "not loaded yet");
        assert!(!state.sessions_placeholder_allowed(), "not loaded yet");
        state
            .active_rows
            .settle(Err("active read failed".to_string()));
        state
            .sessions
            .settle(Err("session read failed".to_string()));
        assert_eq!(state.active_rows.error(), Some("active read failed"));
        assert_eq!(state.sessions.error(), Some("session read failed"));
        assert!(!state.active_placeholder_allowed());
        assert!(!state.sessions_placeholder_allowed());
        state.active_rows.settle(Ok(Vec::new()));
        state.sessions.settle(Ok(Vec::new()));
        assert!(state.active_placeholder_allowed());
        assert!(state.sessions_placeholder_allowed());
    }
    #[test]
    fn a_poll_does_not_requeue_an_in_flight_sessions_read() {
        let mut state = AgentsState::new();
        assert!(state.sessions.begin());
        let _ = state.poll();
        assert!(!state.refresh_pending, "a tick never loops a slow read");
        let _ = state.refresh();
        assert!(state.refresh_pending, "a real change queues one more read");
    }
}
