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
    DeleteResult(Result<(String, Option<String>), String>),
    Reanalyze(String),
    ReanalyzeResult(Result<(), String>),

    /// Open the combined settings dialog for a workspace: its diagnostics commands from the row,
    /// and its profile from the store. The backdrop covers the page, so it is the only surface
    /// reachable until it closes.
    OpenSettings(String),
    /// The workspace the profile read was for, and its answer — or the failure, in which case the
    /// dialog stays open with the diagnostics half usable and `profile_error` set. The name rides
    /// the message so both arms can drop an answer the owner has moved on from.
    SettingsProfileOpened(String, Result<ProfileLoaded, String>),
    /// Close the dialog and drop every draft: the corner cross, which always closes.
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

    /// A stage's picker changed: the value is the option's own (`builtin`, `none` or a role name).
    ProfileRolePicked(Slot, String),
    ProfileCriteriaEdited(Slot, super::editor_widget::EditorAction),
    SaveProfile,
    /// Return the whole profile to the default — the only action an unreadable document offers.
    ResetProfile,
    /// A save or a reset landed: the workspace it was for, and whether it was written. On success
    /// the profile half re-reads, so it shows what was actually stored.
    ProfileWritten(String, Result<(), String>),
}

pub struct WorkspacesState {
    pub(crate) workspaces: Vec<Workspace>,
    /// Each workspace's profile state, resolved when the list is synced: parsing the stored
    /// profile JSON belongs to the data boundary, not to every frame of the render.
    pub(crate) profile_states: HashMap<String, crate::workspace_profile::ProfileState>,
    pub(crate) load_state: super::common::AsyncLoadState,
    pub(crate) delete_target: Option<String>,

    /// The open settings dialog, or nothing — one at a time, so both halves' drafts live here
    /// rather than in a per-workspace map.
    pub(crate) settings: Option<WorkspaceSettings>,
    /// The workspace whose profile half is being read: an answer for any other is stale — the
    /// owner closed the dialog or opened another row while the read was in flight.
    pending_profile: Option<String>,
}

/// The combined settings dialog: a workspace's diagnostics commands and its profile in one
/// surface, reached by the row's one settings button.
pub(crate) struct WorkspaceSettings {
    pub(crate) workspace: String,
    pub(crate) diagnostics: DiagnosticsDraft,
    /// The profile half; `None` while its read is out, or after the read failed.
    pub(crate) profile: Option<ProfileEditor>,
    /// Why the profile half could not be read; the diagnostics half stays usable.
    pub(crate) profile_error: Option<String>,
}

impl WorkspaceSettings {
    fn is_dirty(&self) -> bool {
        self.diagnostics.is_dirty() || self.profile.as_ref().is_some_and(ProfileEditor::is_dirty)
    }
}

/// The diagnostics half's draft: one buffer per command category, and the stored commands it
/// compares against.
pub(crate) struct DiagnosticsDraft {
    pub(crate) buffers: [SingleLineEditorState; crate::DiagnosticsCommands::COMMAND_COUNT],
    /// The stored commands as the view opened (and after each successful save): what `is_dirty`
    /// compares against.
    saved: [String; crate::DiagnosticsCommands::COMMAND_COUNT],
    pub(crate) busy: bool,
    pub(crate) error: Option<String>,
}

impl DiagnosticsDraft {
    /// Seed the buffers from the row's stored blob. An absent or empty blob is legitimately empty;
    /// a non-empty blob that fails to parse must surface instead of rendering as the "(skipped)"
    /// placeholders.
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

/// What the profile half's loader read, on its way through a [`WorkspacesMessage`]: the editor
/// holds text buffers, which are not `Clone`, so the loader hands over what the controls are built
/// from and [`ProfileEditor::new`] builds them.
#[derive(Debug, Clone)]
pub(crate) struct ProfileLoaded {
    /// Whether the profile still waits for the owner's confirmation, without which the workspace's
    /// pipeline does not run.
    pub(crate) unconfirmed: bool,
    /// `Some` when the stored document cannot be read at all: the dialog says so and offers only
    /// the whole-profile reset.
    pub(crate) unreadable: Option<String>,
    /// The profile in force, and who runs each stage.
    profile: Profile,
    roles: BTreeMap<Slot, SlotRole>,
    /// The custom roles the pickers offer, by name.
    custom_roles: Vec<String>,
}

/// The settings dialog's profile half: one row per stage, and the last refusal or failure. It keeps
/// no copy of the stored document: a save applies its edits to the document as it is then, so an
/// entry the dialog cannot represent survives and a change made meanwhile is not overwritten.
pub(crate) struct ProfileEditor {
    /// The workspace the half is for — what a save and a reset write to.
    pub(crate) workspace: String,
    /// Why the stored document cannot be read, when it cannot: the dialog reports it and offers
    /// only the whole-profile reset.
    pub(crate) unreadable: Option<String>,
    /// Whether the profile still waits for confirmation — an edit takes effect only after it.
    pub(crate) unconfirmed: bool,
    pub(crate) slots: Vec<SlotEditor>,
    pub(crate) error: Option<String>,
    pub(crate) busy: bool,
}

/// One stage's controls: what runs it, the picker that changes it, and — for verification's roles —
/// the criteria editor.
pub(crate) struct SlotEditor {
    pub(crate) slot: Slot,
    /// What runs the stage, as a sentence: the built-in role, the owner's custom role, or why the
    /// stage is not running.
    pub(crate) runs: String,
    /// Where the staffing in force came from: the owner, or the shipped default.
    pub(crate) origin: String,
    /// The staffing as stored — what a save compares the picker against.
    opened: String,
    /// The picker's value now — the stored staffing until the owner picks another.
    pub(crate) staffing: String,
    /// The picker's options: the shipped role, every custom role, and `none` for the reviewer. A
    /// stored name whose role was deleted since stays here, marked, so the picker shows what is
    /// stored instead of an empty selection.
    pub(crate) options: Vec<PickOption>,
    /// Verification's two roles alone judge by a list.
    pub(crate) criteria: Option<CriteriaEditor>,
}

/// A verification role's criteria: the list in force, where it came from, and the editor seeded with
/// the owner's own text.
pub(crate) struct CriteriaEditor {
    /// The editor's widget id, so a refused dismissal can put the caret back where a click outside
    /// took it.
    pub(crate) id: String,
    /// Where the list in force comes from.
    pub(crate) origin: String,
    /// What an empty buffer says: typing replaces the shipped list, adds a list to a role that
    /// judges by its own instructions, or fills a slot that is not running.
    pub(crate) placeholder: &'static str,
    /// The list in force, shown beside the editor — empty when the editor itself holds it (the
    /// owner's own text) or when there is none.
    pub(crate) in_force: String,
    /// The owner's stored text the buffer starts from; clearing it restores the shipped list.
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

    /// The edits this half would write: a stage whose pick differs from what was opened, and a
    /// criteria buffer whose text differs from its seed. An untouched half produces none, so a
    /// save of it writes nothing.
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

    /// The first criteria editor's id — where a refused dismissal puts the caret back.
    fn first_criteria_id(&self) -> Option<String> {
        self.slots
            .iter()
            .find_map(|entry| entry.criteria.as_ref().map(|criteria| criteria.id.clone()))
    }
}

impl SlotEditor {
    /// One stage's controls, from the role that runs it and the profile in force.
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
        // A shipped role is the absence of an entry, so it is always the default rather than the
        // owner's choice.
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

/// What an empty criteria buffer says while the shipped list is in force.
const SHIPPED_PLACEHOLDER: &str = "The shipped list is in force — type here to replace it";

impl CriteriaEditor {
    /// The criteria editor for a verification slot, read through the same
    /// [`Profile::criteria_read`] the round's prompt and the read-back use — so the owner is never
    /// shown a list the round does not judge by, and the empty buffer says what typing would do.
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
            // Only a list the editor does not hold needs the box above it: the owner's own text is
            // in the editor itself, and a waiting or dropped stage keeps exactly that text.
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

/// The workspace a profile operation names, or the refusal both entry points spell.
async fn workspace_named(name: &str) -> Result<Workspace, String> {
    crate::workspace::get_by_name(name)
        .await
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("no managed workspace named '{name}'"))
}

/// Write the profile half's edits: applied to the document as it is now, so a change made meanwhile
/// through the assistant or the command line survives, and so does an entry the dialog cannot
/// represent.
async fn save_profile(name: String, edits: Vec<Edit>) -> Result<(), String> {
    let ws = workspace_named(&name).await?;
    crate::workspace_profile::apply(&ws, edits)
        .await
        .map_err(|e| e.to_string())
}

/// Read what the profile half shows: the stored document's state and every stage resolved against
/// the custom roles that exist. A document this build cannot parse is the half's own error — the
/// owner still needs the reset — so it is not a failed open, and it is reported whatever the
/// workspace's confirmation says: [`crate::workspace_profile::read`] reads an unconfirmed workspace
/// leniently and would swallow it.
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

    /// Whether the workspace settings dialog or the delete confirmation is open.
    pub(crate) fn dialog_open(&self) -> bool {
        self.settings.is_some() || self.delete_target.is_some()
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: WorkspacesMessage) -> Task<WorkspacesMessage> {
        // Allow match_same_arms: separate error variants that happen to share the same
        // error-handling body after initial processing (e.g. logging variant info). Narrowing
        // per-arm would duplicate the handler across variants.
        #[expect(clippy::match_same_arms)]
        match msg {
            WorkspacesMessage::DeleteWorkspace(name) => {
                self.delete_target = Some(name);
                Task::none()
            }
            WorkspacesMessage::ConfirmDelete(name) => {
                self.delete_target = None;
                Task::perform(
                    async move {
                        crate::workspace::store()
                            .delete(&name)
                            .await
                            .map(|moved_to| (name, moved_to))
                            .map_err(|e| e.to_string())
                    },
                    WorkspacesMessage::DeleteResult,
                )
            }
            WorkspacesMessage::CancelDelete => {
                self.delete_target = None;
                Task::none()
            }
            WorkspacesMessage::DeleteResult(Ok(_)) => {
                self.load_state.clear_error();
                Task::none()
            }
            WorkspacesMessage::DeleteResult(Err(e)) => {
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
                // An answer for a dialog the owner has since closed, or for a row opened after
                // this read started, is dropped rather than showing the wrong workspace's stages.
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
                // The same guard as the success arm: a failure for a dialog the owner has closed,
                // or for a row superseded by a later click, belongs to nobody — and must not
                // consume the pending marker that later click owns.
                if self.pending_profile.as_deref() != Some(workspace.as_str()) {
                    return Task::none();
                }
                self.pending_profile = None;
                if let Some(settings) = self.settings.as_mut()
                    && settings.workspace == workspace
                {
                    // The view stays open: the diagnostics half is local and stays usable.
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
                // Saving one half never closes the dialog: the other half's draft is still the
                // owner's.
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
                // with it: refuse instead. The diagnostics half is what the command replaces.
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
                // The store cleared the commands and detection lands in the background: closing
                // the dialog keeps no draft of ours alive to write over what the detector stores.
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
                // A save in flight is about to rebuild these controls from what was stored, so a
                // change made now would be dropped by the re-read: refuse it instead of losing it.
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
                // the refusal, so the owner sees what a save would do instead of losing the tail.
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
                // The controls stay locked until the re-read lands, so an edit typed during the
                // write or the read is refused instead of discarded by the editor that replaces
                // this one.
                editor.busy = true;
                let name = editor.workspace.clone();
                let edits = editor.edits();
                if edits.is_empty() {
                    // Nothing changed: re-read rather than write, which would only bump the row's
                    // timestamp. Only the profile half is replaced; the diagnostics draft stays.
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

            // One dismissal closes one surface — the topmost that is open — and leaves the others
            // alone. Unsaved settings survive it.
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

    /// Close the dialog unless either half holds something unsaved — the one place that decides
    /// what "unsaved" means for a dismissal. A refused dismissal puts the caret back in the first
    /// editor of a dirty half: a click outside has just taken it away.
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

    /// A save and a reset both land here: on success the profile half re-reads, so it shows what
    /// was actually stored; the diagnostics draft is left alone.
    fn finish_profile(
        &mut self,
        workspace: String,
        result: Result<(), String>,
    ) -> Task<WorkspacesMessage> {
        let Some(settings) = self.settings.as_mut() else {
            // The dialog closed while the write was out — the corner cross always closes — so the
            // refusal has no view to land in and is reported in the section instead of being lost.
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
                // A refusal changes nothing: the half stays open with the owner's values in place.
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

    /// A profile half's contents, as the loader would hand them over: three stages on their shipped
    /// roles, and one custom role to pick.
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

    /// Open the combined dialog for "ws" and land its profile read.
    fn opened_settings(state: &mut WorkspacesState) {
        let _ = state.update(WorkspacesMessage::OpenSettings("ws".to_string()));
        let _ = state.update(WorkspacesMessage::SettingsProfileOpened(
            "ws".to_string(),
            Ok(profile_read()),
        ));
    }

    /// The lock a save takes lasts until the re-read lands, not just until the write returns: the
    /// re-read replaces the editor too, so an edit typed while it is out would be lost the same way.
    #[test]
    fn the_dialog_stays_locked_until_the_reopened_profile_lands() {
        let mut state = state_with_diagnostics(None);
        opened_settings(&mut state);
        // A diagnostics draft the owner typed: the profile re-read must not drop it.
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

        // The write landed; the re-read it started is still out.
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

    /// A read that lands after the owner moved on is dropped: a dialog the owner closed does not
    /// reopen, and a row opened after the read started does not show the first one's stages.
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

        // A failure for the superseded row must not consume the marker the newer row owns — the
        // read that is still wanted has to open.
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
