//! Git state — branch info, sync, diff stats, branch modal, owned by the Dashboard as one
//! `GitState` and driven by [`Message::Git`](super::Message::Git).

use super::dialog;
use super::theme;
use super::widgets;

use crate::git::commands::{
    DestinationProbe, DiffStats, GitFileStatus, GitPushDestination, GitRemoteState, GitSyncReport,
    GitWorktreeSnapshot,
};
use crate::git::failure::{GitFailure, GitStep};

use iced::widget::{Column, Space, button, column, container, row, text};
use iced::{Alignment, Element, Length, Task};

use fff_search::{WatchId, WatchOptions};

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Broadcast for file-change events: the watcher thread sends non-blocking, the subscription turns
/// it into [`GitMessage::FileChanged`]. Capacity only bounds retention: a receiver slower than the
/// buffer sees a `Lagged` error instead of the dropped events.
pub(super) static FILE_CHANGE_TX: OnceLock<tokio::sync::broadcast::Sender<()>> = OnceLock::new();

/// Initialise the broadcast before iced runs: a missing source yields an immediately-ending stream,
/// which iced's subscription tracker never re-spawns.
pub(super) fn init_file_change_tx() {
    let _ = file_change_tx();
}

fn file_change_tx() -> &'static tokio::sync::broadcast::Sender<()> {
    FILE_CHANGE_TX.get_or_init(|| tokio::sync::broadcast::channel(64).0)
}

const LOCAL_REFRESH_MIN_INTERVAL: Duration = Duration::from_millis(300);

pub(crate) const REMOTE_REFRESH_INTERVAL: Duration = Duration::from_secs(60);

/// Bounded wait for a lazily-created engine's watcher: one registration per selection, no retry.
const WATCH_READY_WAIT: Duration = Duration::from_secs(30);

pub(super) fn nowhere_message(reason: &str) -> String {
    format!("Nowhere to push: {reason}")
}

const GIT_SYNC_TARGET: &str = "git-sync";

/// The toast for a finished sync: git's report, or the reason nothing was pushed.
fn sync_toast(report: GitSyncReport) -> super::ToastMessage {
    let output = report.output.trim();
    match report.not_pushed {
        Some(reason) => super::ToastMessage::Warning(if output.is_empty() {
            nowhere_message(&reason)
        } else {
            format!("Sync completed:\n{output}\n{}", nowhere_message(&reason))
        }),
        None if output.is_empty() => super::ToastMessage::SuccessMsg("Sync completed".to_string()),
        None => super::ToastMessage::SuccessMsg(format!("Sync completed:\n{output}")),
    }
}

/// The toast for a failed sync, shown as-is (the message opens with the failed step) and naming a
/// workspace that is no longer on screen.
fn failure_toast(
    workspace: &str,
    failure: &GitFailure,
    same_workspace: bool,
) -> super::ToastMessage {
    let message = failure.toast();
    super::ToastMessage::SyncFailure(if same_workspace {
        message
    } else {
        format!("{workspace}: {message}")
    })
}

/// Git state owned by the Dashboard, driven by [`GitMessage`].
pub struct GitState {
    workspace_path: Option<PathBuf>,
    diff_stats: Option<DiffStats>,
    file_statuses: HashMap<String, GitFileStatus>,
    current_branch: Option<String>,
    remote: Option<GitRemoteState>,

    show_branch_modal: bool,
    branch_search_query: super::common::SingleLineEditorState,
    local_branches: Vec<String>,
    syncing: bool,
    branch_error: Option<String>,
    new_branch_name: super::common::SingleLineEditorState,

    /// The last sync-path failure on this branch, shown in the modal in full: the toast expires and
    /// the tooltip cannot be read at length.
    last_sync_failure: Option<GitFailure>,
    /// Identity of the press in flight: only its own result releases [`Self::syncing`].
    sync_press: Option<u64>,
    /// The next press identity: monotonic, never reset, so no two presses share one.
    sync_press_seq: u64,
    /// The reason already filed in the logs per workspace: the probe runs on a timer, so one reason
    /// is filed once — again only when it changes or after a success.
    filed_failure: HashMap<String, String>,

    /// Selected workspace's name, which resolves its
    /// [`SharedFilePicker`](fff_search::SharedFilePicker) watch; `Some` exactly when
    /// [`Self::has_filesystem_path`] is.
    workspace_name: Option<String>,
    /// One-shot: a current-generation snapshot applied and [`Self::take_status_forward`] owes the
    /// editor its statuses.
    statuses_dirty: bool,
    /// Generation for local refreshes: a result applies only while its captured value is current.
    local_generation: u64,
    remote_generation: u64,
    /// Generation for the file-change watch, bumped only when the selection changes: a registration
    /// applies only while its captured value is current, so a refresh never discards one.
    watch_generation: u64,
    /// When the last event-driven local refresh ran: the throttle gate for bursts of change events.
    last_local_refresh: Option<Instant>,
    /// An event arrived inside the throttle window and its refresh is still owed.
    local_refresh_pending: bool,
    /// When the last remote sync ran; a workspace switch does not defer the timer.
    last_remote_refresh: Option<Instant>,
    /// The active file-change watch subscription id; `Some` only after a watch was registered.
    watch_id: Option<WatchId>,
}

/// Messages for the git sub-state, wrapped by the Dashboard and routed to [`GitState::update`].
#[derive(Debug, Clone)]
pub enum GitMessage {
    /// A worktree snapshot with its refresh generation; a superseded one is discarded, `Err` keeps
    /// the last-known-good, and either outcome owes the editor a forward.
    WorktreeSnapshot(u64, Result<GitWorktreeSnapshot, String>),
    CurrentBranch(u64, Result<String, String>),
    /// Remote state with its generation: in-sync is a genuine result, `Ok(None)` means `HEAD` names
    /// no branch, `Err` keeps the last-known-good.
    RemoteState(u64, Result<Option<GitRemoteState>, String>),

    /// A watcher file-change event; the local refresh is throttled here.
    FileChanged,
    /// A manual commit: ref-only (`HEAD` + `.git/index`), so the watcher never reports it.
    RefreshAfterCommit,
    /// A pipeline auto-commit; carries the repo path so only the displayed workspace refreshes.
    PipelineCommit(PathBuf),

    /// 60s tick: remote sync plus a local status refresh, the recovery path for ref-only changes
    /// that raise no file-change event.
    PeriodicSyncTick,
    /// The deferred timer: fires the owed refresh, or reschedules when a newer event restarted the
    /// window; a stale firing is a no-op.
    DeferredLocalRefresh,
    /// A deferred watch registration with its watch generation and workspace name; a superseded one
    /// is discarded and its watch released.
    WatchRegistered(u64, String, Result<WatchId, String>),

    ListBranches(Result<Vec<String>, String>),

    OpenModal,
    CloseModal,

    BranchQueryChanged(super::editor_widget::EditorAction),

    Sync,
    /// A press finished; `workspace`/`branch` are what it was pressed for, so a result after a
    /// switch is never misattributed.
    SyncResult {
        id: u64,
        workspace: String,
        branch: Option<String>,
        result: Result<GitSyncReport, GitFailure>,
    },
    /// Copy the remembered failure's full text.
    CopyFailure,

    Switch(String),
    SwitchResult(Result<(), String>),

    Create,
    CreateBranchResult(Result<(), String>),
    NewBranchNameChanged(super::editor_widget::EditorAction),

    Toast(super::ToastMessage),
}

impl GitState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            workspace_path: None,
            diff_stats: None,
            file_statuses: HashMap::new(),
            current_branch: None,
            remote: None,
            show_branch_modal: false,
            branch_search_query: super::common::SingleLineEditorState::new(""),
            local_branches: Vec::new(),
            syncing: false,
            branch_error: None,
            new_branch_name: super::common::SingleLineEditorState::new(""),
            last_sync_failure: None,
            sync_press: None,
            sync_press_seq: 0,
            filed_failure: HashMap::new(),
            workspace_name: None,
            statuses_dirty: false,
            local_generation: 0,
            remote_generation: 0,
            watch_generation: 0,
            last_local_refresh: None,
            local_refresh_pending: false,
            last_remote_refresh: None,
            watch_id: None,
        }
    }

    #[must_use]
    pub fn diff_stats(&self) -> Option<DiffStats> {
        self.diff_stats
    }

    #[must_use]
    pub fn current_branch(&self) -> Option<&str> {
        self.current_branch.as_deref()
    }

    #[must_use]
    pub fn remote_state(&self) -> Option<&GitRemoteState> {
        let state = self.remote.as_ref()?;
        (self.current_branch.as_deref() == Some(state.branch.as_str())).then_some(state)
    }

    #[must_use]
    pub fn is_syncing(&self) -> bool {
        self.syncing
    }

    #[must_use]
    pub fn is_modal_open(&self) -> bool {
        self.show_branch_modal
    }

    /// Whether the selection resolved to a workspace path: git can proceed and the editor toolbar
    /// may render. Set only by [`Self::set_workspace_path`].
    #[must_use]
    pub fn has_filesystem_path(&self) -> bool {
        self.workspace_path.is_some()
    }

    /// Clear cached git info and the remembered sync failure, keeping `workspace_path`, the watch
    /// and throttle state, and the per-workspace filed-failure record. Bumps both generations so
    /// in-flight results are discarded.
    pub fn clear(&mut self) {
        self.diff_stats = None;
        self.file_statuses.clear();
        self.statuses_dirty = false;
        self.current_branch = None;
        self.remote = None;
        self.local_branches.clear();
        self.branch_search_query.clear();
        self.branch_error = None;
        self.show_branch_modal = false;
        self.new_branch_name.clear();
        self.syncing = false;
        // A failure belongs to the branch that produced it; a press in flight for the old workspace
        // no longer owns the control.
        self.last_sync_failure = None;
        self.sync_press = None;
        self.local_generation += 1;
        self.remote_generation += 1;
    }

    /// Set the workspace name and path and eagerly refresh its git info, clearing cached state
    /// first. Re-registers the watch (one deferred attempt, no retry). `name` is `Some` only for a
    /// resolved workspace.
    pub fn set_workspace_path(
        &mut self,
        name: Option<String>,
        path: Option<String>,
    ) -> Task<GitMessage> {
        self.unwatch_current();
        self.clear();
        self.workspace_name = name;
        self.workspace_path = path.map(PathBuf::from);
        self.watch_generation += 1;
        self.last_local_refresh = None;
        self.local_refresh_pending = false;
        let watch_task = self.try_register_watch();
        match &self.workspace_path {
            Some(p) => {
                // Stamp the throttle so a watcher echo does not double-fire; the remote timer is
                // NOT reset, since a switch must not defer the fetch.
                self.last_local_refresh = Some(Instant::now());
                Task::batch([
                    Self::refresh_local(p.clone(), self.local_generation),
                    Self::refresh_remote(p.clone(), self.remote_generation, false),
                    watch_task,
                ])
            }
            None => watch_task,
        }
    }

    /// Resolve the statuses to forward to the editor once, resetting the one-shot flag; `None` when
    /// nothing is pending. The name travels so the editor can drop a forward that no longer matches
    /// its selected workspace.
    pub(crate) fn take_status_forward(
        &mut self,
    ) -> Option<(Option<String>, HashMap<String, GitFileStatus>)> {
        if !self.statuses_dirty {
            return None;
        }
        self.statuses_dirty = false;
        Some((self.workspace_name.clone(), self.file_statuses.clone()))
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: GitMessage) -> Task<GitMessage> {
        match msg {
            GitMessage::WorktreeSnapshot(generation, result) => {
                // Only current-generation snapshots apply; `Err` keeps the last-known-good so the
                // toolbar does not flicker, and either outcome flags the statuses so the editor's
                // in-flight flag never sticks. Skipping the forward for a stale one is safe: the
                // newer refresh forwards its own.
                if generation == self.local_generation {
                    if let Ok(snapshot) = result {
                        self.diff_stats = Some(snapshot.stats);
                        self.file_statuses = snapshot.file_statuses;
                    }
                    self.statuses_dirty = true;
                }
                Task::none()
            }
            GitMessage::CurrentBranch(generation, result) => {
                if generation == self.local_generation
                    && let Ok(branch) = result
                {
                    // A failure belongs to the branch checked out then.
                    if self
                        .current_branch
                        .as_deref()
                        .is_some_and(|known| known != branch)
                    {
                        self.last_sync_failure = None;
                    }
                    self.current_branch = Some(branch);
                }
                Task::none()
            }
            GitMessage::RemoteState(generation, result) => {
                if generation == self.remote_generation
                    && let Ok(state) = result
                {
                    // The probe describes the branch it asked for, so a state that arrived after
                    // the branch changed is not attributable here. Before the branch resolves, the
                    // generation is the evidence — gating on an unknown branch would drop the first
                    // failure after a selection.
                    let same_branch = state.as_ref().is_some_and(|state| {
                        self.current_branch
                            .as_deref()
                            .is_none_or(|known| known == state.branch)
                    });
                    if let Some(GitPushDestination::Target(target)) =
                        state.as_ref().map(|state| &state.push)
                        && same_branch
                    {
                        match &target.probe {
                            DestinationProbe::Unknown {
                                failure: Some(failure),
                            } => self.remember_probe_failure(failure),
                            // A probe that answered is the success that makes a later failure of
                            // the same reason news again; one that never ran proves nothing.
                            DestinationProbe::Carries | DestinationProbe::Absent => {
                                if let Some(workspace) = &self.workspace_name {
                                    self.filed_failure.remove(workspace);
                                }
                            }
                            DestinationProbe::Unknown { failure: None } => {}
                        }
                    }
                    self.remote = state;
                }
                Task::none()
            }

            GitMessage::FileChanged => self.on_file_changed(),
            // A commit is ref-only and the watcher never reports it: refresh promptly.
            GitMessage::RefreshAfterCommit => self.refresh_after_git_op(),
            GitMessage::PipelineCommit(path) => {
                // Refresh only for the displayed workspace: another one's commit must not spawn
                // git.
                if self.workspace_path.as_deref() == Some(path.as_path()) {
                    self.refresh_after_git_op()
                } else {
                    Task::none()
                }
            }

            GitMessage::PeriodicSyncTick => {
                // Remote sync plus a local status refresh, so ref-only changes that never reach the
                // watcher surface. Clearing the owed refresh avoids a deferred one firing right
                // after.
                let now = Instant::now();
                if self
                    .last_remote_refresh
                    .is_none_or(|t| now.duration_since(t) >= REMOTE_REFRESH_INTERVAL)
                {
                    self.last_remote_refresh = Some(now);
                    self.refresh_both(now, true)
                } else {
                    Task::none()
                }
            }
            GitMessage::DeferredLocalRefresh => {
                // Overlapping timers are safe: the pending flag makes a stale firing a no-op.
                if !self.local_refresh_pending {
                    return Task::none();
                }
                let now = Instant::now();
                match self.fire_local_refresh(now) {
                    Some(task) => task,
                    None if self.workspace_path.is_none() => {
                        self.local_refresh_pending = false;
                        Task::none()
                    }
                    None => {
                        // A newer event restarted the window — reschedule.
                        self.arm_deferred_refresh(now)
                    }
                }
            }
            GitMessage::WatchRegistered(generation, workspace, result) => {
                // Only current-generation registrations apply: a selection change may have
                // superseded this one. Release a watch it still created, or it leaks and keeps
                // firing file-change events.
                if generation != self.watch_generation {
                    if let Ok(id) = result
                        && let Some(entry) = crate::workspace_index::get_engine_by_name(&workspace)
                    {
                        let _ = entry.picker.unwatch(id);
                    }
                    return Task::none();
                }
                match result {
                    Ok(id) => {
                        self.watch_id = Some(id);
                        tracing::debug!(?id, workspace = %workspace, "file-change watch registered");
                    }
                    Err(e) => {
                        // No retry: the workspace stays unwatched until the next switch
                        // re-attempts.
                        tracing::warn!(
                            error = %e,
                            workspace = %workspace,
                            "file-change watch registration failed — workspace stays unwatched \
                             until the next workspace switch",
                        );
                    }
                }
                Task::none()
            }

            GitMessage::ListBranches(result) => {
                match result {
                    Ok(branches) => self.local_branches = branches,
                    Err(e) => self.branch_error = Some(e),
                }
                Task::none()
            }

            GitMessage::OpenModal => {
                self.show_branch_modal = true;
                self.branch_search_query.clear();
                self.branch_error = None;
                let ws_path = self.workspace_path.clone();
                Task::perform(
                    async move {
                        match ws_path {
                            Some(path) => {
                                let out = crate::git::commands::run_git_command(
                                    &path,
                                    &["branch", "--format=%(refname:short)"],
                                )
                                .await
                                .map_err(|e| e.to_string())?;
                                Ok(out.lines().map(ToString::to_string).collect())
                            }
                            None => Ok(Vec::new()),
                        }
                    },
                    GitMessage::ListBranches,
                )
            }
            GitMessage::CloseModal => {
                self.show_branch_modal = false;
                Task::none()
            }

            GitMessage::BranchQueryChanged(action) => {
                editor_action(&mut self.branch_search_query, action)
            }

            GitMessage::Sync => {
                if self.syncing {
                    return Task::none();
                }
                // A press needs a workspace; the branch only attributes the result and may not have
                // resolved yet.
                let (Some(path), Some(workspace)) =
                    (self.workspace_path.clone(), self.workspace_name.clone())
                else {
                    return Task::none();
                };
                let branch = self.current_branch.clone();
                self.syncing = true;
                self.sync_press_seq += 1;
                let id = self.sync_press_seq;
                self.sync_press = Some(id);
                Task::perform(
                    async move { crate::git::commands::run_git_sync(&path).await },
                    move |result| GitMessage::SyncResult {
                        id,
                        workspace,
                        branch,
                        result,
                    },
                )
            }
            GitMessage::SyncResult {
                id,
                workspace,
                branch,
                result,
            } => {
                // Only the press in flight releases its control: an abandoned press must not
                // re-enable a newer one, nor leave it disabled.
                if self.sync_press == Some(id) {
                    self.sync_press = None;
                    self.syncing = false;
                }
                // The result belongs to the workspace and branch that produced it: toasted and
                // filed there. Only the modal is scoped to the screen.
                let same_workspace = self.workspace_name.as_deref() == Some(workspace.as_str());
                let on_screen = same_workspace
                    && branch
                        .as_deref()
                        .is_none_or(|pressed| self.current_branch.as_deref() == Some(pressed));
                match result {
                    Ok(report) => {
                        // Success ends the remembered failure: a later recurrence is news again.
                        self.filed_failure.remove(&workspace);
                        if !on_screen {
                            return Task::done(GitMessage::Toast(sync_toast(report)));
                        }
                        self.last_sync_failure = None;
                        Task::batch([
                            Task::done(GitMessage::Toast(sync_toast(report))),
                            // A sync moved refs and possibly files: refresh, since the watcher is
                            // silent to refs.
                            self.refresh_after_git_op(),
                        ])
                    }
                    Err(failure) => {
                        self.file_failure(&workspace, &failure);
                        // A press's own result replaces what the modal showed.
                        if on_screen {
                            self.last_sync_failure = Some(failure.clone());
                        }
                        Task::done(GitMessage::Toast(failure_toast(
                            &workspace,
                            &failure,
                            same_workspace,
                        )))
                    }
                }
            }
            GitMessage::CopyFailure => self
                .last_sync_failure
                .as_ref()
                .map_or_else(Task::none, |failure| {
                    iced::clipboard::write(failure.message())
                }),

            GitMessage::Switch(branch) => {
                if self.syncing {
                    return Task::none();
                }
                self.branch_op_task(branch, false, GitMessage::SwitchResult)
            }
            GitMessage::SwitchResult(result) => self.finish_branch_op(result, "Switched branch"),

            GitMessage::Create => {
                if self.syncing {
                    return Task::none();
                }
                let branch = self.new_branch_name.text();
                if branch.trim().is_empty() {
                    self.branch_error = Some("Branch name cannot be empty".to_string());
                    return Task::none();
                }
                self.branch_op_task(
                    branch.trim().to_string(),
                    true,
                    GitMessage::CreateBranchResult,
                )
            }
            GitMessage::CreateBranchResult(result) => {
                self.finish_branch_op(result, "Created and switched to new branch")
            }
            GitMessage::NewBranchNameChanged(action) => {
                editor_action(&mut self.new_branch_name, action)
            }

            GitMessage::Toast(_) => Task::none(),
        }
    }

    /// The remembered sync failure for the branch modal, with a copy control; the text is already
    /// scrubbed and length-capped.
    fn failure_block(&self) -> Element<'_, GitMessage> {
        let Some(failure) = self.last_sync_failure.as_ref() else {
            return container(text("")).into();
        };
        column![
            row![
                text("Last sync failure")
                    .size(theme::TEXT_12)
                    .color(theme::STATUS_ERROR),
                Space::new().width(Length::Fill),
                button(
                    text("Copy")
                        .size(theme::TEXT_11)
                        .color(theme::TEXT_SECONDARY),
                )
                .padding([theme::PAD_2, theme::PAD_6])
                .style(theme::button_text)
                .on_press(GitMessage::CopyFailure),
            ]
            .align_y(Alignment::Center),
            super::widgets::vscroll_sized(
                super::widgets::selectable_text(failure.message(), theme::STATUS_ERROR)
                    .size(theme::TEXT_12)
                    .width(Length::Fill),
                Length::Fill,
                Length::Fixed(96.0),
            ),
        ]
        .spacing(theme::SPACE_4)
        .into()
    }

    /// Keep the probe's failure for the modal and file it. It never replaces a press's own result,
    /// while a press replaces whatever was there.
    fn remember_probe_failure(&mut self, failure: &GitFailure) {
        let presses_own = self
            .last_sync_failure
            .as_ref()
            .is_some_and(|kept| kept.step() != GitStep::Probe);
        if !presses_own {
            self.last_sync_failure = Some(failure.clone());
        }
        let Some(workspace) = self.workspace_name.clone() else {
            return;
        };
        self.file_failure(&workspace, failure);
    }

    /// File the failure in the product's logs, attributed to the `workspace` it belongs to (not
    /// necessarily the one on screen) and once per distinct cause; the reason is already scrubbed
    /// and capped.
    fn file_failure(&mut self, workspace: &str, failure: &GitFailure) {
        let key = failure.dedupe_key();
        if self.filed_failure.get(workspace) == Some(&key) {
            return;
        }
        crate::logs::record_warn_row(
            GIT_SYNC_TARGET,
            &failure.message(),
            serde_json::json!({
                "step": failure.step().label(),
                "kind": failure.kind().label(),
                "remote": failure.remote(),
            }),
            workspace,
        );
        self.filed_failure.insert(workspace.to_string(), key);
    }

    fn finish_branch_op(
        &mut self,
        result: Result<(), String>,
        success_msg: &str,
    ) -> Task<GitMessage> {
        self.syncing = false;
        match result {
            Ok(()) => {
                self.show_branch_modal = false;
                // The failure belonged to the branch checked out then.
                self.last_sync_failure = None;
                // A switch moved refs and possibly files: refresh, since the watcher is silent to
                // refs.
                let refresh = self.refresh_after_git_op();
                Task::batch([
                    Task::done(GitMessage::Toast(super::ToastMessage::SuccessMsg(
                        success_msg.to_string(),
                    ))),
                    refresh,
                ])
            }
            Err(e) => {
                self.branch_error = Some(e);
                Task::none()
            }
        }
    }

    /// Render the branch dialog content, unwrapped: the Dashboard puts it in a centered dialog so
    /// the close message matches the overlay stack.
    pub fn view(&self) -> Element<'_, GitMessage> {
        let search_input = super::widgets::single_line_editor(
            &self.branch_search_query.buffer,
            "Search branches…",
            false,
            Length::Fill,
            Some(iced::widget::Id::new("git_branch_search")),
            GitMessage::BranchQueryChanged,
        );

        let query = self.branch_search_query.text();
        let filtered: Vec<&str> = if query.is_empty() {
            self.local_branches.iter().map(String::as_str).collect()
        } else {
            let q = query.to_lowercase();
            self.local_branches
                .iter()
                .map(String::as_str)
                .filter(|b| b.to_lowercase().contains(&q))
                .collect()
        };

        let branch_items: Vec<Element<'_, GitMessage>> = filtered
            .iter()
            .map(|&branch| {
                button(text(branch).size(theme::TEXT_14).color(theme::TEXT_PRIMARY))
                    .padding([theme::PAD_6, theme::PAD_4])
                    .width(Length::Fill)
                    .style(theme::button_text)
                    .on_press_maybe(if self.syncing {
                        None
                    } else {
                        Some(GitMessage::Switch(branch.to_string()))
                    })
                    .into()
            })
            .collect();

        let list = super::widgets::vscroll_sized(
            Column::with_children(branch_items).spacing(theme::SPACE_2),
            Length::Fill,
            Length::Fixed(300.0),
        );

        let error_elem: Element<'_, GitMessage> = if let Some(ref err) = self.branch_error {
            super::widgets::scroll_h_inset(
                text(err).size(theme::TEXT_12).color(theme::STATUS_ERROR),
            )
        } else {
            container(text("")).into()
        };

        // The last sync failure in full: the toast expires and the tooltip cannot be read at
        // length.
        let failure_elem = self.failure_block();

        let create_input = super::widgets::single_line_editor(
            &self.new_branch_name.buffer,
            "New branch name…",
            true,
            Length::Fill,
            Some(iced::widget::Id::new("git_new_branch")),
            |action| match action {
                super::editor_widget::EditorAction::Submit => GitMessage::Create,
                other => GitMessage::NewBranchNameChanged(other),
            },
        );

        let create_btn = button(
            text("Create & Switch")
                .size(theme::TEXT_14)
                .color(theme::TEXT_PRIMARY),
        )
        .padding([theme::PAD_6, theme::PAD_12])
        .style(theme::button_secondary)
        .on_press_maybe(if self.syncing {
            None
        } else {
            Some(GitMessage::Create)
        });

        column![
            dialog::dialog_title_row(widgets::section_heading("Branches"), GitMessage::CloseModal),
            Space::new().height(8),
            search_input,
            Space::new().height(8),
            list,
            error_elem,
            failure_elem,
            Space::new().height(8),
            row![create_input, create_btn]
                .spacing(theme::SPACE_8)
                .align_y(Alignment::Center),
        ]
        .spacing(0)
        .width(Length::Fill)
        .into()
    }
}

/// Apply an editor action, honouring focus navigation before the field consumes it.
fn editor_action(
    editor: &mut super::common::SingleLineEditorState,
    action: super::editor_widget::EditorAction,
) -> Task<GitMessage> {
    if let Some(task) = super::common::focus_navigation_task(&action) {
        return task;
    }
    editor.apply_action(action);
    Task::none()
}

/// One deferred attempt to register the file-change watch, blocking off the UI thread until the
/// watcher is ready. Reuses an engine an agent search already created (the common path). No retry
/// loop: the caller warns and the workspace stays unwatched until the next switch.
///
/// The callback runs on the watcher's dedicated thread and must only do a non-blocking send — never
/// lock the picker (deadlock).
async fn register_watch_task(name: String, path: String) -> Result<WatchId, String> {
    tokio::task::spawn_blocking(move || {
        let entry = match crate::workspace_index::get_engine_by_name(&name) {
            Some(entry) => entry,
            None => crate::workspace_index::get_or_init_engine(&name, std::path::Path::new(&path))?,
        };
        if !entry.picker.wait_for_watcher(WATCH_READY_WAIT) {
            return Err(format!(
                "watcher not ready within {}s for workspace {name}",
                WATCH_READY_WAIT.as_secs()
            ));
        }
        let picker = entry.picker.clone();
        let tx = file_change_tx().clone();
        picker
            .watch("", WatchOptions::default(), move |_id, _events| {
                let _ = tx.send(());
            })
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("watch registration task join error: {e}"))?
}

impl GitState {
    /// Refresh the local working-tree state (diff stats, statuses, branch); a transient failure
    /// leaves the last-known-good values untouched.
    fn refresh_local(path: PathBuf, generation: u64) -> Task<GitMessage> {
        if crate::git::commands::resolve_git_top_level(&path).is_none() {
            return Task::none();
        }

        let stats_path = path.clone();
        let stats_task = Task::perform(
            async move {
                crate::git::commands::run_git_worktree_snapshot(&stats_path)
                    .await
                    .map_err(|e| e.to_string())
            },
            move |res| GitMessage::WorktreeSnapshot(generation, res),
        );

        let branch_path = path;
        let branch_task = Task::perform(
            async move {
                crate::git::commands::run_git_current_branch(&branch_path)
                    .await
                    .map_err(|e| e.to_string())
            },
            move |res| GitMessage::CurrentBranch(generation, res),
        );

        Task::batch([stats_task, branch_task])
    }

    /// Best-effort `git fetch` (when `fetch` is set) then the branch's remote state. A fetch
    /// failure is logged at debug and the state still computed. A destination that is not the
    /// tracked remote is asked directly, so its count never depends on what was fetched.
    fn refresh_remote(path: PathBuf, generation: u64, fetch: bool) -> Task<GitMessage> {
        if crate::git::commands::resolve_git_top_level(&path).is_none() {
            return Task::none();
        }
        Task::perform(
            async move {
                if fetch {
                    if let Err(e) = crate::git::commands::run_git_fetch(&path).await {
                        tracing::debug!(error = %e, path = %path.display(), "git fetch failed");
                    }
                }
                crate::git::commands::run_git_remote_state(&path)
                    .await
                    .map_err(|e| e.to_string())
            },
            move |res| GitMessage::RemoteState(generation, res),
        )
    }

    /// Coalesce bursts into at most one local refresh per [`LOCAL_REFRESH_MIN_INTERVAL`].
    fn on_file_changed(&mut self) -> Task<GitMessage> {
        let now = Instant::now();
        match self.fire_local_refresh(now) {
            Some(task) => task,
            None if self.workspace_path.is_some() => {
                self.local_refresh_pending = true;
                self.arm_deferred_refresh(now)
            }
            None => Task::none(),
        }
    }

    /// Arm the timer for the remaining window (floored at 1 ms); the fallback degrades a violated
    /// invariant instead of panicking the update loop.
    fn arm_deferred_refresh(&self, now: Instant) -> Task<GitMessage> {
        debug_assert!(
            self.last_local_refresh.is_some(),
            "window not elapsed implies throttle set"
        );
        let remaining = self
            .last_local_refresh
            .map_or(Duration::from_millis(1), |last| {
                LOCAL_REFRESH_MIN_INTERVAL
                    .saturating_sub(now.duration_since(last))
                    .max(Duration::from_millis(1))
            });
        // The sleep is built at first poll inside the block: eagerly it would panic off the
        // runtime.
        Task::perform(async move { tokio::time::sleep(remaining).await }, |()| {
            GitMessage::DeferredLocalRefresh
        })
    }

    /// Fire the local refresh if the window elapsed, recording the throttle and bumping the
    /// generation; [`None`] leaves it to the deferred timer.
    fn fire_local_refresh(&mut self, now: Instant) -> Option<Task<GitMessage>> {
        if self
            .last_local_refresh
            .is_none_or(|t| now.duration_since(t) >= LOCAL_REFRESH_MIN_INTERVAL)
        {
            // Only advance the throttle with a workspace to refresh: a path-less one would consume
            // it for nothing.
            let path = self.workspace_path.clone()?;
            self.last_local_refresh = Some(now);
            self.local_refresh_pending = false;
            self.local_generation += 1;
            Some(Self::refresh_local(path, self.local_generation))
        } else {
            None
        }
    }

    /// Spawn a branch switch (or create-and-switch), leaving [`Self::syncing`] to the caller. A
    /// missing workspace path records `branch_error` instead, preserving the visible result without
    /// spawning anything.
    fn branch_op_task(
        &mut self,
        branch: String,
        create: bool,
        done: fn(Result<(), String>) -> GitMessage,
    ) -> Task<GitMessage> {
        let Some(path) = self.workspace_path.clone() else {
            self.branch_error = Some("No workspace path".to_string());
            return Task::none();
        };
        self.syncing = true;
        Task::perform(
            async move {
                let mut args = vec!["switch"];
                if create {
                    args.push("-c");
                }
                args.push(branch.as_str());
                crate::git::commands::run_git_command(&path, &args)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(())
            },
            done,
        )
    }

    /// Full local and remote refresh: bumps both generations (discarding in-flight results), stamps
    /// the throttle and clears the owed refresh. Without a workspace path the generations are still
    /// bumped and the throttle stamped, but nothing is spawned.
    fn refresh_both(&mut self, now: Instant, fetch: bool) -> Task<GitMessage> {
        self.local_generation += 1;
        self.remote_generation += 1;
        self.last_local_refresh = Some(now);
        self.local_refresh_pending = false;
        let Some(path) = self.workspace_path.clone() else {
            return Task::none();
        };
        Task::batch([
            Self::refresh_local(path.clone(), self.local_generation),
            Self::refresh_remote(path, self.remote_generation, fetch),
        ])
    }

    /// Refresh local and remote state after a git operation (the watcher is silent to ref-only
    /// changes), stamping the throttle so the echo coalesces.
    fn refresh_after_git_op(&mut self) -> Task<GitMessage> {
        self.refresh_both(Instant::now(), false)
    }

    fn unwatch_current(&mut self) {
        let Some(name) = self.workspace_name.clone() else {
            return;
        };
        let Some(id) = self.watch_id.take() else {
            return;
        };
        if let Some(entry) = crate::workspace_index::get_engine_by_name(&name) {
            let _ = entry.picker.unwatch(id);
        }
    }

    /// Register the watch on the current picker, requiring a resolved (name, path) pair. ONE
    /// deferred attempt: if the watcher is not ready within [`WATCH_READY_WAIT`], the message
    /// carries the error.
    fn try_register_watch(&mut self) -> Task<GitMessage> {
        let (Some(name), Some(path)) = (
            self.workspace_name.clone(),
            self.workspace_path
                .clone()
                .map(|p| p.to_string_lossy().to_string()),
        ) else {
            return Task::none();
        };
        let generation = self.watch_generation;
        Task::perform(register_watch_task(name.clone(), path), move |res| {
            GitMessage::WatchRegistered(generation, name.clone(), res)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::git::commands::{GitPushDestination, GitPushTarget};
    use crate::git::failure::GitFailureKind;

    fn state_with_gen(generation: u64) -> GitState {
        let mut s = GitState::new();
        s.local_generation = generation;
        s.remote_generation = generation;
        s
    }

    fn probe_state(failure: Option<GitFailure>) -> GitRemoteState {
        GitRemoteState {
            branch: "main".into(),
            behind: 0,
            push: GitPushDestination::Target(GitPushTarget {
                remote: "origin".into(),
                commits: 1,
                probe: DestinationProbe::Unknown { failure },
            }),
        }
    }

    /// A press's failure stays until the next press; a probe failure never buries it.
    #[test]
    fn test_press_failure_outlives_probe_failure() {
        let mut s = state_with_gen(7);
        s.workspace_path = Some(PathBuf::from("/nonexistent"));
        s.workspace_name = Some("ws".into());
        let press = GitFailure::new(
            GitStep::Push,
            Some("origin"),
            GitFailureKind::UpdateRejected,
            "! [rejected] main -> main (fetch first)",
        );
        let probe = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "fatal: Authentication failed",
        );

        let _ = s.update(GitMessage::CurrentBranch(7, Ok("main".into())));
        let _ = s.update(GitMessage::Sync);
        let id = s.sync_press.expect("the press is in flight");
        let _ = s.update(GitMessage::SyncResult {
            id,
            workspace: "ws".into(),
            branch: Some("main".into()),
            result: Err(press.clone()),
        });
        let _ = s.update(GitMessage::RemoteState(
            7,
            Ok(Some(probe_state(Some(probe.clone())))),
        ));
        assert_eq!(
            s.last_sync_failure,
            Some(press),
            "the press's own result is kept"
        );

        // A press that succeeds is the next attempt: the failure is over.
        let _ = s.update(GitMessage::Sync);
        let id = s.sync_press.expect("the press is in flight");
        let _ = s.update(GitMessage::SyncResult {
            id,
            workspace: "ws".into(),
            branch: Some("main".into()),
            result: Ok(GitSyncReport {
                output: "Everything up-to-date".into(),
                not_pushed: None,
            }),
        });
        assert_eq!(s.last_sync_failure, None);

        // With nothing remembered the probe's failure is shown; a successful press bumped the
        // generation it must match.
        let generation = s.remote_generation;
        let _ = s.update(GitMessage::RemoteState(
            generation,
            Ok(Some(probe_state(Some(probe.clone())))),
        ));
        assert_eq!(s.last_sync_failure, Some(probe));

        // A branch switch is not the branch that failed: the modal stops showing it.
        let generation = s.local_generation;
        let _ = s.update(GitMessage::CurrentBranch(generation, Ok("next".into())));
        assert_eq!(s.last_sync_failure, None);
    }

    /// The first probe failure after a switch is kept though the branch has not resolved yet.
    #[test]
    fn test_first_probe_failure_before_branch_resolves_is_kept() {
        let mut s = state_with_gen(7);
        s.workspace_name = Some("ws".into());
        let failure = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "fatal: Authentication failed",
        );
        let _ = s.update(GitMessage::RemoteState(
            7,
            Ok(Some(probe_state(Some(failure.clone())))),
        ));
        assert_eq!(s.last_sync_failure, Some(failure));
        assert!(s.filed_failure.contains_key("ws"));
    }

    #[test]
    fn test_commit_refreshes_the_toolbar() {
        struct Case {
            name: &'static str,
            workspace: &'static str,
            msg: GitMessage,
            refreshed: bool,
        }
        let cases: &[Case] = &[
            Case {
                name: "refresh_after_commit",
                workspace: "/nonexistent",
                msg: GitMessage::RefreshAfterCommit,
                refreshed: true,
            },
            Case {
                name: "pipeline_commit_for_the_displayed_workspace",
                workspace: "/some/ws",
                msg: GitMessage::PipelineCommit(PathBuf::from("/some/ws")),
                refreshed: true,
            },
            Case {
                name: "pipeline_commit_for_another_workspace",
                workspace: "/some/ws",
                msg: GitMessage::PipelineCommit(PathBuf::from("/other/ws")),
                refreshed: false,
            },
        ];

        for case in cases {
            let name = case.name;
            let mut s = GitState::new();
            s.workspace_path = Some(PathBuf::from(case.workspace));
            s.local_refresh_pending = true;
            let before_local = s.local_generation;
            let before_remote = s.remote_generation;
            let _ = s.update(case.msg.clone());
            if case.refreshed {
                assert!(
                    s.last_local_refresh.is_some(),
                    "case {name}: the local refresh was stamped"
                );
                assert!(
                    !s.local_refresh_pending,
                    "case {name}: the owed refresh was claimed"
                );
                assert_eq!(
                    s.local_generation,
                    before_local + 1,
                    "case {name}: the local generation bumped"
                );
                assert_eq!(
                    s.remote_generation,
                    before_remote + 1,
                    "case {name}: the remote generation bumped"
                );
            } else {
                assert_eq!(
                    s.local_generation, before_local,
                    "case {name}: the local generation is kept"
                );
                assert_eq!(
                    s.remote_generation, before_remote,
                    "case {name}: the remote generation is kept"
                );
            }
        }
    }

    /// The watch generation moves only on a selection change, so a refresh never supersedes a
    /// pending registration; a superseded one is not adopted.
    #[test]
    fn test_watch_generation_bumps_only_on_selection_change() {
        let mut s = GitState::new();
        let _ = s.set_workspace_path(Some("ws".into()), Some("/nonexistent".into()));
        assert_eq!(s.watch_generation, 1);
        s.clear();
        assert_eq!(s.watch_generation, 1, "clear keeps the watch");

        let _ = s.update(GitMessage::FileChanged);
        let _ = s.update(GitMessage::PeriodicSyncTick);
        assert_ne!(s.local_generation, 0, "refreshes bump the local generation");
        assert_eq!(s.watch_generation, 1, "refreshes keep the watch generation");

        let _ = s.update(GitMessage::WatchRegistered(0, "ws".into(), Ok(WatchId(7))));
        assert_eq!(s.watch_id, None, "a superseded registration is not adopted");
        let _ = s.update(GitMessage::WatchRegistered(1, "ws".into(), Ok(WatchId(7))));
        assert_eq!(s.watch_id, Some(WatchId(7)));
    }
}
