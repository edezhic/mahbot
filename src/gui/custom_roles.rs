//! Custom roles area state: the admin-defined agent records, the create/edit window and the pending
//! deletion. The list changes only through admin actions, so it is read on navigation and after
//! every mutation, never polled.

use crate::custom_role::{self, CustomRole, CustomRoleBehavior};

use iced::Task;

use super::editor_widget::{EditorAction, EditorBuffer};

#[derive(Debug, Clone)]
pub(crate) enum CustomRolesMessage {
    Refresh,
    Refreshed(Result<Vec<CustomRole>, String>),
    OpenCreate,
    OpenEdit(String),
    CloseEditor,
    Name(EditorAction),
    Prompt(EditorAction),
    SetBehavior(CustomRoleBehavior),
    ToggleTool(String),
    ToggleToolKind { tool: String, kind: String },
    ToggleScript(String),
    ScriptsLoaded(Result<Vec<String>, String>),
    SubmitEditor,
    SubmitResult(Result<(), String>),
    DeleteRequest(String),
    ConfirmDelete,
    DismissDelete,
    DeleteResult(Result<(), String>),
}

pub(crate) struct CustomRolesState {
    pub(crate) roles: Vec<CustomRole>,
    pub(crate) loaded: bool,
    pub(crate) error: Option<String>,
    pub(crate) scripts: Vec<String>,
    pub(crate) editor: Option<RoleEditor>,
    pub(crate) delete_target: Option<String>,
}

pub(crate) struct RoleEditor {
    /// `Some(name)` when editing; the name cannot then change.
    pub(crate) original: Option<String>,
    pub(crate) name: EditorBuffer,
    pub(crate) prompt: EditorBuffer,
    pub(crate) behavior: CustomRoleBehavior,
    pub(crate) tools: Vec<String>,
    /// The tool catalogue, captured when the window opened: it reads CONFIG, so it is not rebuilt
    /// per render.
    pub(crate) catalog: Vec<&'static str>,
    pub(crate) scripts: Vec<String>,
    pub(crate) in_flight: bool,
    pub(crate) error: Option<String>,
}

impl RoleEditor {
    /// A window opened on the given record (or on an empty one for a create).
    fn new(
        original: Option<String>,
        name: &str,
        prompt: &str,
        behavior: CustomRoleBehavior,
        tools: Vec<String>,
        scripts: Vec<String>,
    ) -> Self {
        // A role name is one line: newlines never enter the field.
        let name_buffer = EditorBuffer::with_text(name, None);
        name_buffer.set_single_line(true);
        let catalog = crate::Role::custom_role_tool_catalog();
        // The stored names are kept as they are: one this installation cannot serve stays marked,
        // so an open-and-save never drops it.
        Self {
            original,
            name: name_buffer,
            prompt: EditorBuffer::with_text(prompt, None),
            behavior,
            tools,
            catalog,
            scripts,
            in_flight: false,
            error: None,
        }
    }

    /// The kinds of `tool` the record holds, in interface order; a bare entry holds the narrowest.
    /// Read leniently, as the launch path does, so one unparsable entry drops itself alone.
    pub(crate) fn held_kinds(&self, tool: &str) -> Vec<String> {
        crate::tools::grants::parse_lossy(crate::tools::grants::Holder::Role, &self.tools)
            .into_iter()
            .find(|g| g.tool() == Some(tool))
            .map(|grant| {
                crate::tools::grants::held_kinds(crate::tools::grants::Holder::Role, &grant)
            })
            .unwrap_or_default()
    }

    /// Toggle one kind through [`crate::tools::grants::toggle`], which owns the grammar and order.
    fn toggle_kind(&mut self, tool: &str, kind: &str) {
        self.tools = crate::tools::grants::toggle(
            crate::tools::grants::Holder::Role,
            &self.tools,
            tool,
            kind,
        );
    }

    /// Toggle one script: each is its own `custom:<script>` entry.
    fn toggle_script(&mut self, name: &str) {
        let entry = crate::tools::grants::script_entry(name);
        match self.tools.iter().position(|held| held == &entry) {
            Some(at) => {
                self.tools.remove(at);
            }
            None => self.tools.push(entry),
        }
    }
}

impl CustomRolesState {
    pub(crate) const fn new() -> Self {
        Self {
            roles: Vec::new(),
            loaded: false,
            error: None,
            scripts: Vec::new(),
            editor: None,
            delete_target: None,
        }
    }

    #[allow(clippy::unused_self)]
    pub(crate) fn refresh(&self) -> Task<CustomRolesMessage> {
        Task::batch([
            Task::perform(custom_role::list(), |res| {
                CustomRolesMessage::Refreshed(res.map_err(|e| e.to_string()))
            }),
            // The scripts present now, read with the records so picker and list share a moment.
            Task::perform(crate::tools::custom::script_names(), |res| {
                CustomRolesMessage::ScriptsLoaded(res.map_err(|e| e.to_string()))
            }),
        ])
    }

    pub(crate) fn close_dialogs(&mut self) {
        self.editor = None;
        self.delete_target = None;
    }

    pub(crate) fn dialog_open(&self) -> bool {
        self.editor.is_some() || self.delete_target.is_some()
    }

    #[expect(clippy::too_many_lines)]
    pub(crate) fn update(&mut self, msg: CustomRolesMessage) -> Task<CustomRolesMessage> {
        match msg {
            CustomRolesMessage::Refresh => self.refresh(),
            CustomRolesMessage::Refreshed(Ok(roles)) => {
                self.roles = roles;
                self.loaded = true;
                // A successful read replaces the previous failure.
                self.error = None;
                Task::none()
            }
            CustomRolesMessage::Refreshed(Err(e)) => {
                // A failed read keeps the roles already listed and replaces only the error.
                self.error = Some(e);
                Task::none()
            }
            CustomRolesMessage::OpenCreate => {
                self.editor = Some(RoleEditor::new(
                    None,
                    "",
                    "",
                    CustomRoleBehavior::Continuous,
                    Vec::new(),
                    self.scripts.clone(),
                ));
                Task::none()
            }
            CustomRolesMessage::OpenEdit(name) => {
                // The window is filled from the list: a name it no longer holds opens nothing.
                if let Some(role) = self.roles.iter().find(|r| r.name == name) {
                    self.editor = Some(RoleEditor::new(
                        Some(role.name.clone()),
                        &role.name,
                        &role.prompt,
                        role.behavior,
                        role.tools.clone(),
                        self.scripts.clone(),
                    ));
                }
                Task::none()
            }
            CustomRolesMessage::CloseEditor => {
                self.editor = None;
                Task::none()
            }
            CustomRolesMessage::Name(action) => {
                if let Some(editor) = &self.editor {
                    // The window's buffers are their own state.
                    editor.name.perform_action(action);
                }
                Task::none()
            }
            CustomRolesMessage::Prompt(action) => {
                if let Some(editor) = &self.editor {
                    editor.prompt.perform_action(action);
                }
                Task::none()
            }
            CustomRolesMessage::SetBehavior(behavior) => {
                if let Some(editor) = &mut self.editor {
                    editor.behavior = behavior;
                }
                Task::none()
            }
            CustomRolesMessage::ToggleTool(name) => {
                if let Some(editor) = &mut self.editor {
                    // An entry is identified by its tool name: unticking an entry this installation
                    // cannot serve must remove it rather than add a second one. A script entry
                    // names a script, never a tool, so it is never touched here.
                    match editor.tools.iter().position(|entry| {
                        !crate::tools::grants::is_script_entry(entry)
                            && crate::tools::grants::tool_name(entry) == name.as_str()
                    }) {
                        Some(at) => {
                            editor.tools.remove(at);
                        }
                        None => editor.tools.push(name),
                    }
                }
                Task::none()
            }
            CustomRolesMessage::ToggleToolKind { tool, kind } => {
                if let Some(editor) = &mut self.editor {
                    editor.toggle_kind(&tool, &kind);
                }
                Task::none()
            }
            CustomRolesMessage::ToggleScript(name) => {
                if let Some(editor) = &mut self.editor {
                    editor.toggle_script(&name);
                }
                Task::none()
            }
            CustomRolesMessage::ScriptsLoaded(Ok(scripts)) => {
                self.scripts = scripts;
                // An open window follows the read: a script deleted meanwhile shows as unavailable.
                if let Some(editor) = &mut self.editor {
                    editor.scripts.clone_from(&self.scripts);
                }
                Task::none()
            }
            CustomRolesMessage::ScriptsLoaded(Err(e)) => {
                // The picker keeps the last loaded set; a save validates against the disk.
                tracing::warn!(error = %e, "Failed to read the shared folder's scripts");
                Task::none()
            }
            CustomRolesMessage::SubmitEditor => {
                let Some(editor) = &mut self.editor else {
                    return Task::none();
                };
                // A double submit never goes out.
                if editor.in_flight {
                    return Task::none();
                }
                // Nothing is validated here: the record's validators are the authority.
                let name = editor.name.text().trim().to_string();
                let prompt = editor.prompt.text();
                let tools = editor.tools.clone();
                let behavior = editor.behavior;
                // An edit addresses the record by its opened name and never renames.
                let original = editor.original.clone();
                editor.in_flight = true;
                Task::perform(
                    async move {
                        let saved = match &original {
                            Some(target) => {
                                custom_role::update(
                                    target,
                                    Some(&prompt),
                                    Some(&tools),
                                    Some(behavior),
                                )
                                .await
                            }
                            None => custom_role::create(&name, &prompt, &tools, behavior).await,
                        };
                        saved.map_err(|e| e.to_string())
                    },
                    CustomRolesMessage::SubmitResult,
                )
            }
            CustomRolesMessage::SubmitResult(Ok(())) => {
                self.editor = None;
                self.error = None;
                // The list is re-read, so the saved record shows what the store holds.
                Task::done(CustomRolesMessage::Refresh)
            }
            CustomRolesMessage::SubmitResult(Err(e)) => {
                if let Some(editor) = &mut self.editor {
                    editor.in_flight = false;
                    editor.error = Some(e);
                }
                Task::none()
            }
            CustomRolesMessage::DeleteRequest(name) => {
                self.delete_target = Some(name);
                Task::none()
            }
            CustomRolesMessage::ConfirmDelete => {
                let Some(name) = self.delete_target.take() else {
                    return Task::none();
                };
                Task::perform(
                    async move {
                        crate::workspace_profile::delete_role(&name)
                            .await
                            .map_err(|e| e.to_string())
                    },
                    CustomRolesMessage::DeleteResult,
                )
            }
            CustomRolesMessage::DismissDelete => {
                self.delete_target = None;
                Task::none()
            }
            CustomRolesMessage::DeleteResult(Ok(())) => {
                self.error = None;
                Task::done(CustomRolesMessage::Refresh)
            }
            CustomRolesMessage::DeleteResult(Err(e)) => {
                self.error = Some(e);
                Task::none()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CustomRolesMessage::{
        CloseEditor, OpenCreate, OpenEdit, ScriptsLoaded, SubmitEditor, SubmitResult, ToggleScript,
        ToggleTool,
    };

    const ANALYST: &str = "analyst";

    fn role(name: &str) -> CustomRole {
        CustomRole {
            name: name.to_string(),
            prompt: format!("prompt of {name}"),
            tools: vec!["web_search".to_string()],
            behavior: CustomRoleBehavior::OneOff,
        }
    }

    /// Each script is its own entry: marking two keeps both, and a script named like a tool is a
    /// different entry.
    #[test]
    fn script_marks_are_individual_entries() {
        let mut state = CustomRolesState::new();
        let _ = state.update(CustomRolesMessage::Refreshed(Ok(vec![role(ANALYST)])));
        let _ = state.update(OpenEdit(ANALYST.to_string()));

        let _ = state.update(ToggleScript("weather".to_string()));
        let _ = state.update(ToggleScript("read".to_string()));
        let _ = state.update(ToggleTool("read".to_string()));
        let tools = &state.editor.as_ref().expect("the window stays open").tools;
        assert_eq!(
            tools,
            &["web_search", "custom:weather", "custom:read", "read"],
            "a script and a tool of the same name are two entries"
        );

        let _ = state.update(ToggleScript("weather".to_string()));
        let tools = &state.editor.as_ref().expect("the window stays open").tools;
        assert_eq!(tools, &["web_search", "custom:read", "read"]);

        let _ = state.update(ScriptsLoaded(Ok(vec!["weather".to_string()])));
        assert_eq!(
            state
                .editor
                .as_ref()
                .expect("the window stays open")
                .scripts,
            ["weather"],
            "an open window follows the read"
        );
    }

    #[test]
    fn test_editor_window_transitions() {
        let mut state = CustomRolesState::new();
        let _ = state.update(CustomRolesMessage::Refreshed(Ok(vec![role(ANALYST)])));
        let _ = state.update(OpenEdit(ANALYST.to_string()));
        let opened = state.editor.as_ref().expect("the window is open");
        assert_eq!(
            opened.original.as_deref(),
            Some(ANALYST),
            "opening: original"
        );
        assert_eq!(opened.name.text(), ANALYST, "opening: name");
        assert_eq!(opened.prompt.text(), "prompt of analyst", "opening: prompt");
        assert_eq!(
            opened.behavior,
            CustomRoleBehavior::OneOff,
            "opening: behaviour"
        );
        // The marks come from the stored record before any toggle.
        assert_eq!(opened.tools, ["web_search"], "opening: stored marks");
        let _ = state.update(ToggleTool("web_search".to_string()));
        let _ = state.update(ToggleTool("read".to_string()));
        let tools = &state.editor.as_ref().expect("the window stays open").tools;
        assert_eq!(tools, &["read"], "opening: marks after toggles");
        let _ = state.update(CloseEditor);
        assert!(state.editor.is_none(), "opening: window closed");

        let mut state = CustomRolesState::new();
        let _ = state.update(CustomRolesMessage::Refreshed(Ok(vec![role(ANALYST)])));
        let _ = state.update(OpenCreate);
        state.editor.as_mut().expect("the window is open").in_flight = true;
        let _ = state.update(SubmitEditor);
        let pending = state.editor.as_ref().expect("the window stays open");
        assert!(pending.in_flight, "submit: a submit is not doubled");
        let _ = state.update(SubmitResult(Err("nope".to_string())));
        let failed = state
            .editor
            .as_ref()
            .expect("the window stays open after a failed submit");
        assert!(!failed.in_flight, "submit: in flight");
        assert_eq!(failed.error.as_deref(), Some("nope"), "submit: error");
    }
}
