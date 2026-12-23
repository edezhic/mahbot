//! Workspaces dashboard page.

use crate::Workspace;
use crate::workspace_profile::{BUILTIN, Edit, NONE, Profile, Runs, Slot, SlotRole, Staffing};

use iced::Task;

use std::collections::{BTreeMap, HashMap};

use super::common::SingleLineEditorState;
use super::editor_widget::EditorAction;
use super::widgets::PickOption;

#[derive(Debug, Clone)]
#[expect(private_interfaces)] // ProfileLoaded is deliberately pub(crate) (see gui/mod.rs Message)
pub enum WorkspacesMessage {
    DeleteWorkspace(String),
    ConfirmDelete(String),
    CancelDelete,
    DeleteResult(String, Result<(), String>),
    Reanalyze(String),
    ReanalyzeResult(Result<(), String>),

    OpenSettings(String),
    /// The name rides the message so both arms can drop an answer the owner has moved on from.
    SettingsProfileOpened(String, Result<ProfileLoaded, String>),
    /// The corner cross, which always closes.
    SettingsDiscard,
    /// Escape or a click outside the dialog: close it only when neither half is unsaved.
    SettingsDismiss,

    DiagnosticsFieldEdited(String, usize, EditorAction),
    SaveDiagnostics(String),
    DiagnosticsSaved(String, Result<(), String>),
    RediscoverDiagnostics(String),
    RediscoverDiagnosticsResult(String, Result<(), String>),

    Escape,

    Toast(super::ToastMessage),

    ProfileRolePicked(Slot, String),
    ProfileCriteriaEdited(Slot, super::editor_widget::EditorAction),
    SaveProfile,
    ResetProfile,
    /// On success the profile half re-reads what was actually stored.
    ProfileWritten(String, Result<(), String>),
}

pub struct WorkspacesState {
    pub(crate) workspaces: Vec<Workspace>,
    /// Resolved when the list is synced: parsing belongs to the data boundary, not to every frame.
    pub(crate) profile_states: HashMap<String, crate::workspace_profile::ProfileState>,
    pub(crate) load_state: super::common::AsyncLoadState,
    pub(crate) delete_target: Option<String>,

    pub(crate) settings: Option<WorkspaceSettings>,
    /// An answer for any other workspace is stale: the owner closed the dialog or opened another
    /// row.
    pending_profile: Option<String>,
}

pub(crate) struct WorkspaceSettings {
    pub(crate) workspace: String,
    pub(crate) diagnostics: DiagnosticsDraft,
    /// The profile half; `None` while its read is out, or after the read failed.
    pub(crate) profile: Option<ProfileEditor>,
    pub(crate) profile_error: Option<String>,
}

impl WorkspaceSettings {
    fn is_dirty(&self) -> bool {
        self.diagnostics.is_dirty() || self.profile.as_ref().is_some_and(ProfileEditor::is_dirty)
    }
}

pub(crate) struct DiagnosticsDraft {
    pub(crate) buffers: [SingleLineEditorState; crate::DiagnosticsCommands::COMMAND_COUNT],
    saved: [String; crate::DiagnosticsCommands::COMMAND_COUNT],
    pub(crate) busy: bool,
    pub(crate) error: Option<String>,
}

impl DiagnosticsDraft {
    /// A non-empty blob that fails to parse must surface instead of rendering as "(skipped)".
    fn from_row(row: &Workspace) -> Self {
        let commands = match row
            .diagnostics
            .as_deref()
            .filter(|json| !json.trim().is_empty())
        {
            Some(json) => match serde_json::from_str::<crate::DiagnosticsCommands>(json) {
                Ok(commands) => Some(commands),
                Err(error) => {
                    return Self {
                        error: Some(format!("failed to parse saved diagnostics: {error}")),
                        ..Self::empty()
                    };
                }
            },
            None => None,
        };
        let saved: [String; crate::DiagnosticsCommands::COMMAND_COUNT] = commands.map_or_else(
            || [const { String::new() }; crate::DiagnosticsCommands::COMMAND_COUNT],
            |commands| {
                std::array::from_fn(|i| {
                    commands.commands()[i]
                        .1
                        .map_or_else(String::new, ToString::to_string)
                })
            },
        );
        Self {
            buffers: std::array::from_fn(|i| SingleLineEditorState::new(&saved[i])),
            saved,
            busy: false,
            error: None,
        }
    }

    fn empty() -> Self {
        Self {
            buffers: std::array::from_fn(|_| SingleLineEditorState::new("")),
            saved: [const { String::new() }; crate::DiagnosticsCommands::COMMAND_COUNT],
            busy: false,
            error: None,
        }
    }

    fn texts(&self) -> [String; crate::DiagnosticsCommands::COMMAND_COUNT] {
        std::array::from_fn(|i| self.buffers[i].text())
    }

    fn is_dirty(&self) -> bool {
        self.texts() != self.saved
    }

    fn rebaseline(&mut self) {
        self.saved = self.texts();
    }
}

/// What the profile half's loader read, on its way through a [`WorkspacesMessage`]: the editor's
/// text buffers are not `Clone`, so the loader hands over what [`ProfileEditor::new`] builds them
/// from.
#[derive(Debug, Clone)]
pub(crate) struct ProfileLoaded {
    pub(crate) unconfirmed: bool,
    /// The dialog offers only the whole-profile reset.
    pub(crate) unreadable: Option<String>,
    profile: Profile,
    roles: BTreeMap<Slot, SlotRole>,
    custom_roles: Vec<String>,
}

/// It keeps no copy of the stored document: a save applies its edits to the document as it is then,
/// so an entry the dialog cannot represent survives and a change made meanwhile is kept.
pub(crate) struct ProfileEditor {
    pub(crate) workspace: String,
    pub(crate) unreadable: Option<String>,
    pub(crate) unconfirmed: bool,
    pub(crate) slots: Vec<SlotEditor>,
    pub(crate) error: Option<String>,
    pub(crate) busy: bool,
}

pub(crate) struct SlotEditor {
    pub(crate) slot: Slot,
    pub(crate) runs: String,
    pub(crate) origin: String,
    opened: String,
    /// The picker's value now — the stored staffing until the owner picks another.
    pub(crate) staffing: String,
    /// A stored name whose role was deleted since stays here, marked, so the picker shows what is
    /// stored.
    pub(crate) options: Vec<PickOption>,
    pub(crate) criteria: Option<CriteriaEditor>,
}

/// The list in force, where it came from, and the editor seeded with the owner's text.
pub(crate) struct CriteriaEditor {
    /// The editor's widget id, so a refused dismissal can put the caret back where a click took it.
    pub(crate) id: String,
    pub(crate) origin: String,
    /// Typing replaces the shipped list, adds one to a role that judges by its own instructions, or
    /// fills a slot that is not running.
    pub(crate) placeholder: &'static str,
    pub(crate) in_force: String,
    seed: String,
    pub(crate) buffer: super::editor_widget::EditorBuffer,
    pub(crate) undo: super::common::UndoStack,
}

impl ProfileEditor {
    fn new(workspace: String, read: ProfileLoaded) -> Self {
        let slots = Slot::ALL
            .iter()
            .filter_map(|slot| {
                read.roles
                    .get(slot)
                    .map(|role| SlotEditor::new(*slot, &read.profile, role, &read.custom_roles))
            })
            .collect();
        Self {
            workspace,
            unreadable: read.unreadable,
            unconfirmed: read.unconfirmed,
            slots,
            error: None,
            busy: false,
        }
    }

    fn edits(&self) -> Vec<Edit> {
        let mut edits = Vec::new();
        for entry in &self.slots {
            if entry.staffing != entry.opened {
                edits.push(Edit::Role {
                    slot: entry.slot,
                    role: entry.staffing.clone(),
                });
            }
            if let Some(criteria) = &entry.criteria {
                let text = criteria.buffer.text();
                if text != criteria.seed {
                    edits.push(Edit::Criteria {
                        slot: entry.slot,
                        text,
                    });
                }
            }
        }
        edits
    }

    fn is_dirty(&self) -> bool {
        !self.edits().is_empty()
    }

    fn first_criteria_id(&self) -> Option<String> {
        self.slots
            .iter()
            .find_map(|entry| entry.criteria.as_ref().map(|criteria| criteria.id.clone()))
    }
}

impl SlotEditor {
    fn new(slot: Slot, profile: &Profile, role: &SlotRole, roles: &[String]) -> Self {
        let builtin = slot.builtin().as_str();
        let runs = match role.runs() {
            Runs::Builtin => format!("runs the built-in {builtin}"),
            Runs::Custom(name) => format!("runs your custom role '{name}'"),
            Runs::Deleted(deleted) => format!(
                "runs the built-in {builtin} — the custom role '{deleted}' no longer exists"
            ),
            Runs::Waiting(name) => {
                format!("waits — the custom role '{name}' could not be read")
            }
            Runs::Dropped => "is not staffed".to_string(),
        };
        let staffing = match profile.staffing(slot) {
            Staffing::Builtin => BUILTIN.to_string(),
            Staffing::Dropped => NONE.to_string(),
            Staffing::Custom(name) => name,
        };
        // A shipped role is the absence of an entry, so it is always the default.
        let origin = if staffing == BUILTIN {
            "built-in default".to_string()
        } else {
            "set by you".to_string()
        };
        let mut options = vec![PickOption {
            value: BUILTIN.to_string(),
            label: format!("{BUILTIN} ({builtin})"),
        }];
        options.extend(roles.iter().map(|name| PickOption {
            value: name.clone(),
            label: name.clone(),
        }));
        if slot.droppable() {
            options.push(PickOption {
                value: NONE.to_string(),
                label: "not staffed".to_string(),
            });
        }
        if !options.iter().any(|option| option.value == staffing) {
            options.insert(
                1,
                PickOption {
                    label: format!("{staffing} (no longer exists)"),
                    value: staffing.clone(),
                },
            );
        }
        Self {
            slot,
            runs,
            origin,
            opened: staffing.clone(),
            staffing,
            options,
            criteria: slot
                .judges_by_criteria()
                .then(|| CriteriaEditor::new(slot, profile, role)),
        }
    }
}

const SHIPPED_PLACEHOLDER: &str = "The shipped list is in force — type here to replace it";

impl CriteriaEditor {
    /// Read through the same [`Profile::criteria_read`] the round's prompt uses, so the owner is
    /// never shown a list the round does not judge by.
    fn new(slot: Slot, profile: &Profile, role: &SlotRole) -> Self {
        use crate::workspace_profile::CriteriaSource;

        let read = profile.criteria_read(slot, role);
        let seed = profile.criteria(slot).unwrap_or_default().to_string();
        let (origin, placeholder) = match &read.source {
            CriteriaSource::Owner => (
                "yours".to_string(),
                "Clearing this restores the shipped list",
            ),
            CriteriaSource::Shipped => ("the shipped list".to_string(), SHIPPED_PLACEHOLDER),
            CriteriaSource::OwnInstructions => (
                "this role judges by its own instructions".to_string(),
                "This role judges by its own instructions — type here to add a list it also meets",
            ),
            CriteriaSource::Waiting(name) => (
                format!("not in force — the stage waits for '{name}'"),
                "Type a list to use when the stage runs",
            ),
            CriteriaSource::Dropped => (
                "not staffed — kept for when it is".to_string(),
                "Type a list to use when it is staffed again",
            ),
        };
        Self {
            id: format!("workspace_profile_{}_criteria", slot.token()),
            origin,
            placeholder,
            // Only a list the editor does not hold needs the box above it: the owner's text is in
            // the editor itself, and a waiting or dropped stage keeps exactly that text.
            in_force: match read.source {
                CriteriaSource::Shipped => read.text,
                _ => String::new(),
            },
            buffer: super::editor_widget::EditorBuffer::with_text(
                &seed,
                Some(super::highlight::HighlightLanguage::Markdown),
            ),
            seed,
            undo: super::common::UndoStack::new(),
        }
    }
}

async fn workspace_named(name: &str) -> Result<Workspace, String> {
    crate::workspace::get_by_name(name)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("no managed workspace named '{name}'"))
}

/// Applied to the document as it is now, so a change made meanwhile through the assistant or the
/// command line survives, and so does an entry the dialog cannot represent.
async fn save_profile(name: String, edits: Vec<Edit>) -> Result<(), String> {
    let ws = workspace_named(&name).await?;
    crate::workspace_profile::apply(&ws, edits)
        .await
        .map_err(|e| e.to_string())
}

/// A document this build cannot parse is the half's own error, not a failed open, and it is
/// reported whatever the workspace's confirmation says — [`crate::workspace_profile::read`] reads
/// an unconfirmed workspace leniently and would swallow it.
async fn read_profile(name: &str) -> Result<ProfileLoaded, String> {
    let ws = workspace_named(name).await?;
    let (profile, unreadable) = match Profile::resolve(ws.profile.as_deref()) {
        Ok(profile) => (profile, None),
        Err(error) => (Profile::default(), Some(error.to_string())),
    };
    let mut roles = BTreeMap::new();
    let mut custom_roles = Vec::new();
    if unreadable.is_none() {
        custom_roles = crate::custom_role::list()
            .await
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|role| role.name)
            .collect();
        for slot in Slot::ALL {
            roles.insert(slot, profile.staffed(slot).await);
        }
    }
    Ok(ProfileLoaded {
        unconfirmed: !ws.profile_confirmed,
        unreadable,
        profile,
        roles,
        custom_roles,
    })
}

impl WorkspacesState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            workspaces: Vec::new(),
            profile_states: HashMap::new(),
            load_state: super::common::AsyncLoadState::new(),
            delete_target: None,
            settings: None,
            pending_profile: None,
        }
    }

    pub(crate) fn dialog_open(&self) -> bool {
        self.settings.is_some() || self.delete_target.is_some()
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: WorkspacesMessage) -> Task<WorkspacesMessage> {
        // Allow match_same_arms: separate variants share one handling body after initial
        // processing.
        #[expect(clippy::match_same_arms)]
        match msg {
            WorkspacesMessage::DeleteWorkspace(name) => {
                self.delete_target = Some(name);
                Task::none()
            }
            WorkspacesMessage::ConfirmDelete(name) => {
                self.delete_target = None;
                let workspace_name = name.clone();
                Task::perform(
                    async move {
                        crate::workspace::store()
                            .delete(&name)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    move |result| WorkspacesMessage::DeleteResult(workspace_name.clone(), result),
                )
            }
            WorkspacesMessage::CancelDelete => {
                self.delete_target = None;
                Task::none()
            }
            WorkspacesMessage::DeleteResult(name, Ok(())) => {
                self.load_state.clear_error();
                Task::done(WorkspacesMessage::Toast(super::ToastMessage::SuccessMsg(
                    format!("Workspace '{name}' deleted"),
                )))
            }
            WorkspacesMessage::DeleteResult(_name, Err(e)) => {
                self.load_state.fail(e.clone());
                Task::done(WorkspacesMessage::Toast(super::ToastMessage::Error(e)))
            }
            WorkspacesMessage::Reanalyze(name) => Task::perform(
                async move {
                    crate::workspace::store()
                        .rediscover(&name)
                        .await
                        .map_err(|e| e.to_string())
                },
                WorkspacesMessage::ReanalyzeResult,
            ),
            WorkspacesMessage::ReanalyzeResult(Ok(())) => Task::none(),
            WorkspacesMessage::ReanalyzeResult(Err(e)) => {
                self.load_state.fail(e.clone());
                Task::done(WorkspacesMessage::Toast(super::ToastMessage::Error(e)))
            }
            WorkspacesMessage::OpenSettings(name) => {
                let Some(row) = self.workspaces.iter().find(|w| w.name == name) else {
                    return Task::none();
                };
                self.settings = Some(WorkspaceSettings {
                    workspace: name.clone(),
                    diagnostics: DiagnosticsDraft::from_row(row),
                    profile: None,
                    profile_error: None,
                });
                self.pending_profile = Some(name.clone());
                let asked = name.clone();
                Task::perform(async move { read_profile(&name).await }, move |result| {
                    WorkspacesMessage::SettingsProfileOpened(asked, result)
                })
            }
            WorkspacesMessage::SettingsProfileOpened(workspace, Ok(read)) => {
                if self.pending_profile.as_deref() != Some(workspace.as_str()) {
                    return Task::none();
                }
                self.pending_profile = None;
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == workspace
                {
                    settings.profile = Some(ProfileEditor::new(workspace, read));
                    settings.profile_error = None;
                }
                Task::none()
            }
            WorkspacesMessage::SettingsProfileOpened(workspace, Err(e)) => {
                // A failure for a closed dialog or a superseded row must not consume the pending
                // marker that later click owns.
                if self.pending_profile.as_deref() != Some(workspace.as_str()) {
                    return Task::none();
                }
                self.pending_profile = None;
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == workspace
                {
                    settings.profile = None;
                    settings.profile_error = Some(e);
                }
                Task::none()
            }
            WorkspacesMessage::SettingsDiscard => {
                self.settings = None;
                self.pending_profile = None;
                Task::none()
            }
            // Escape and a click outside are not ways out of unsaved edits: only the corner cross
            // is.
            WorkspacesMessage::SettingsDismiss => self.dismiss_settings(),

            WorkspacesMessage::DiagnosticsFieldEdited(name, idx, action) => {
                if let Some(task) = super::common::focus_navigation_task(&action) {
                    return task;
                }
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == name
                    && idx < crate::DiagnosticsCommands::COMMAND_COUNT
                {
                    settings.diagnostics.buffers[idx].apply_action(action);
                }
                Task::none()
            }
            WorkspacesMessage::SaveDiagnostics(name) => {
                let Some(settings) = self.settings.as_mut() else {
                    return Task::none();
                };
                if settings.workspace != name {
                    return Task::none();
                }
                settings.diagnostics.busy = true;
                settings.diagnostics.error = None;
                let commands =
                    crate::DiagnosticsCommands::from_buffers(&settings.diagnostics.texts());
                let name_for_task = name.clone();
                Task::perform(
                    async move {
                        crate::workspace::store()
                            .set_diagnostics(&name_for_task, &commands)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    move |result| WorkspacesMessage::DiagnosticsSaved(name, result),
                )
            }
            WorkspacesMessage::DiagnosticsSaved(name, Ok(())) => {
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == name
                {
                    settings.diagnostics.busy = false;
                    settings.diagnostics.error = None;
                    settings.diagnostics.rebaseline();
                }
                Task::none()
            }
            WorkspacesMessage::DiagnosticsSaved(name, Err(e)) => {
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == name
                {
                    settings.diagnostics.busy = false;
                    settings.diagnostics.error = Some(e.clone());
                }
                Task::done(WorkspacesMessage::Toast(super::ToastMessage::Error(e)))
            }
            WorkspacesMessage::RediscoverDiagnostics(name) => {
                let Some(settings) = self.settings.as_mut() else {
                    return Task::none();
                };
                if settings.workspace != name {
                    return Task::none();
                }
                // The dialog closes when the re-discover lands, so a dirty profile half would go
                // with it: refuse instead.
                if settings
                    .profile
                    .as_ref()
                    .is_some_and(ProfileEditor::is_dirty)
                {
                    return Task::done(WorkspacesMessage::Toast(super::ToastMessage::Warning(
                        "Save or discard the profile before re-discovering the commands"
                            .to_string(),
                    )));
                }
                settings.diagnostics.busy = true;
                settings.diagnostics.error = None;
                let name_for_task = name.clone();
                Task::perform(
                    async move {
                        crate::workspace::store()
                            .rediscover_diagnostics(&name_for_task)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    move |result| WorkspacesMessage::RediscoverDiagnosticsResult(name, result),
                )
            }
            WorkspacesMessage::RediscoverDiagnosticsResult(name, Ok(())) => {
                // Closing keeps no draft alive to write over what the background detector stores.
                if self.settings.as_ref().is_some_and(|s| s.workspace == name) {
                    self.settings = None;
                    self.pending_profile = None;
                }
                Task::none()
            }
            WorkspacesMessage::RediscoverDiagnosticsResult(name, Err(e)) => {
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == name
                {
                    settings.diagnostics.busy = false;
                    settings.diagnostics.error = Some(e.clone());
                }
                Task::done(WorkspacesMessage::Toast(super::ToastMessage::Error(e)))
            }

            WorkspacesMessage::ProfileRolePicked(slot, role) => {
                // A change now would be dropped by the re-read: refuse instead of losing it.
                if let Some(editor) = self.settings.as_mut().and_then(|s| s.profile.as_mut())
                    && !editor.busy
                    && let Some(entry) = editor.slots.iter_mut().find(|entry| entry.slot == slot)
                {
                    entry.staffing = role;
                }
                Task::none()
            }
            WorkspacesMessage::ProfileCriteriaEdited(slot, action) => {
                let Some(editor) = self.settings.as_mut().and_then(|s| s.profile.as_mut()) else {
                    return Task::none();
                };
                if editor.busy {
                    return Task::none();
                }
                let Some(criteria) = editor
                    .slots
                    .iter_mut()
                    .find(|entry| entry.slot == slot)
                    .and_then(|entry| entry.criteria.as_mut())
                else {
                    return Task::none();
                };
                // Never cut at the cap: the write refuses an over-long text and the dialog shows
                // the refusal.
                super::common::apply_editor_action(
                    &mut criteria.buffer,
                    &mut criteria.undo,
                    action,
                );
                Task::none()
            }
            WorkspacesMessage::SaveProfile => {
                let Some(settings) = self.settings.as_mut() else {
                    return Task::none();
                };
                let Some(editor) = settings.profile.as_mut() else {
                    return Task::none();
                };
                editor.error = None;
                // Refused, not discarded by the editor that replaces this one.
                editor.busy = true;
                let name = editor.workspace.clone();
                let edits = editor.edits();
                if edits.is_empty() {
                    // Nothing changed: re-read rather than write, which would bump the timestamp.
                    settings.profile = None;
                    settings.profile_error = None;
                    self.pending_profile = Some(name.clone());
                    let asked = name.clone();
                    return Task::perform(
                        async move { read_profile(&name).await },
                        move |result| WorkspacesMessage::SettingsProfileOpened(asked, result),
                    );
                }
                let reopen = name.clone();
                Task::perform(save_profile(name, edits), move |result| {
                    WorkspacesMessage::ProfileWritten(reopen.clone(), result)
                })
            }
            WorkspacesMessage::ProfileWritten(workspace, result) => {
                self.finish_profile(workspace, result)
            }
            WorkspacesMessage::ResetProfile => {
                let Some(editor) = self.settings.as_mut().and_then(|s| s.profile.as_mut()) else {
                    return Task::none();
                };
                editor.error = None;
                editor.busy = true;
                let name = editor.workspace.clone();
                let reopen = name.clone();
                Task::perform(
                    async move {
                        crate::workspace_profile::reset(&name)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    move |result| WorkspacesMessage::ProfileWritten(reopen.clone(), result),
                )
            }

            // One dismissal closes one surface — the topmost open one — and leaves the others
            // alone.
            WorkspacesMessage::Escape => {
                if self.settings.is_some() {
                    self.dismiss_settings()
                } else {
                    self.delete_target = None;
                    Task::none()
                }
            }
            WorkspacesMessage::Toast(_) => Task::none(),
        }
    }

    /// The one place that decides what "unsaved" means for a dismissal; a refused one puts the
    /// caret back where a click outside took it.
    fn dismiss_settings(&mut self) -> Task<WorkspacesMessage> {
        let Some(settings) = self.settings.as_ref() else {
            return Task::none();
        };
        if !settings.is_dirty() {
            self.settings = None;
            self.pending_profile = None;
            return Task::none();
        }
        let profile_dirty = settings
            .profile
            .as_ref()
            .is_some_and(ProfileEditor::is_dirty);
        let id = if profile_dirty {
            settings
                .profile
                .as_ref()
                .and_then(ProfileEditor::first_criteria_id)
        } else {
            Some(format!("diagnostics:{}:0", settings.workspace))
        };
        id.map_or_else(Task::none, |id| {
            iced::widget::operation::focus(iced::widget::Id::from(id))
        })
    }

    /// On success the profile half re-reads; the diagnostics draft is left alone.
    fn finish_profile(
        &mut self,
        workspace: String,
        result: Result<(), String>,
    ) -> Task<WorkspacesMessage> {
        let Some(settings) = self.settings.as_mut() else {
            // The dialog closed while the write was out, so the refusal is reported in the section.
            if let Err(e) = result {
                self.load_state.fail(e);
            }
            return Task::none();
        };
        if settings.workspace != workspace {
            return Task::none();
        }
        match result {
            Ok(()) => {
                settings.profile = None;
                settings.profile_error = None;
                self.pending_profile = Some(workspace.clone());
                let asked = workspace.clone();
                Task::perform(
                    async move { read_profile(&workspace).await },
                    move |result| WorkspacesMessage::SettingsProfileOpened(asked, result),
                )
            }
            Err(e) => {
                if let Some(editor) = settings.profile.as_mut() {
                    editor.busy = false;
                    editor.error = Some(e);
                }
                Task::none()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_with_diagnostics(diagnostics: Option<String>) -> WorkspacesState {
        let mut state = WorkspacesState::new();
        state.workspaces.push(Workspace {
            name: "ws".to_string(),
            diagnostics,
            ..Workspace::default()
        });
        state
    }

    fn profile_read() -> ProfileLoaded {
        let profile = Profile::default();
        ProfileLoaded {
            unconfirmed: false,
            unreadable: None,
            roles: Slot::ALL
                .iter()
                .map(|slot| {
                    (
                        *slot,
                        SlotRole::Run(crate::workspace_profile::Staffed::builtin(*slot)),
                    )
                })
                .collect(),
            custom_roles: vec!["helper".to_string()],
            profile,
        }
    }

    fn opened_settings(state: &mut WorkspacesState) {
        let _ = state.update(WorkspacesMessage::OpenSettings("ws".to_string()));
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Ok(profile_read()),
        ));
    }

    /// The lock lasts until the re-read lands, not just until the write returns.
    #[test]
    fn the_dialog_stays_locked_until_the_reopened_profile_lands() {
        let mut state = state_with_diagnostics(None);
        opened_settings(&mut state);
        // The profile re-read must not drop a diagnostics draft the owner typed.
        let _ = state.update(WorkspacesMessage::DiagnosticsFieldEdited(
            "ws".to_string(),
            0,
            EditorAction::Insert('!'),
        ));
        let _ = state.update(WorkspacesMessage::ProfileCriteriaEdited(
            Slot::Tester,
            EditorAction::Insert('!'),
        ));
        let _ = state.update(WorkspacesMessage::SaveProfile);
        assert!(
            state
                .settings
                .as_ref()
                .and_then(|settings| settings.profile.as_ref())
                .expect("open")
                .busy,
            "the save is still out"
        );

        let _ = state.update(WorkspacesMessage::ProfileWritten("ws".to_string(), Ok(())));
        assert!(
            state.settings.as_ref().expect("open").profile.is_none(),
            "the profile half is being re-read"
        );
        assert!(
            state
                .settings
                .as_ref()
                .expect("open")
                .diagnostics
                .is_dirty(),
            "the re-read must not drop the diagnostics draft"
        );

        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Ok(profile_read()),
        ));
        let editor = state
            .settings
            .as_ref()
            .and_then(|settings| settings.profile.as_ref())
            .expect("reopened");
        assert!(!editor.busy, "the reopened half takes edits again");
        assert!(
            editor.edits().is_empty(),
            "it shows what was stored, not the discarded draft"
        );
    }

    /// A dialog the owner closed does not reopen, and a row opened after the read started does not
    /// show the first one's stages.
    #[test]
    fn a_profile_read_that_lands_after_the_owner_moved_on_is_dropped() {
        let mut state = state_with_diagnostics(None);

        // Discarded while the read was in flight.
        let _ = state.update(WorkspacesMessage::OpenSettings("ws".to_string()));
        let _ = state.update(WorkspacesMessage::SettingsDiscard);
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Ok(profile_read()),
        ));
        assert!(
            state.settings.is_none(),
            "a dialog the owner closed must not reopen"
        );

        // Another row opened while this read was in flight.
        state.workspaces.push(Workspace {
            name: "other".to_string(),
            ..Workspace::default()
        });
        let _ = state.update(WorkspacesMessage::OpenSettings("other".to_string()));
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Ok(profile_read()),
        ));
        assert!(
            state.settings.as_ref().expect("open").profile.is_none(),
            "the stale answer must not fill the wrong workspace's half"
        );

        // The read that is still wanted has to open, so the marker it owns must survive.
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Err("the store is busy".to_string()),
        ));
        assert_eq!(
            state.pending_profile.as_deref(),
            Some("other"),
            "the newer read still owns the dialog"
        );
        assert!(
            state
                .settings
                .as_ref()
                .expect("open")
                .profile_error
                .is_none(),
            "a stale failure must not land in the open dialog"
        );
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "other".to_string(),
            Ok(profile_read()),
        ));
        assert!(
            state.settings.as_ref().expect("open").profile.is_some(),
            "the read the owner is waiting for still opens"
        );

        // The answer for the row actually asked for opens.
        let _ = state.update(WorkspacesMessage::OpenSettings("ws".to_string()));
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Ok(profile_read()),
        ));
        assert!(state.settings.as_ref().expect("open").profile.is_some());
    }
}
