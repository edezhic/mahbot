//! Custom roles area state: the admin-defined agent records — the list, the create/edit window's
//! state and the pending deletion (rendered by [`super::settings`]). The list only changes through
//! the admin's own actions, so it is read on navigation and after every mutation, never polled.

use crate::custom_role::{self, CustomRole, CustomRoleBehavior};

use iced::Task;

use super::editor_widget::{EditorAction, EditorBuffer};

#[derive(Debug, Clone)]
pub(crate) enum CustomRolesMessage {
    /// Read the list from the store.
    Refresh,
    /// A read finished. `Err` keeps the last loaded list on screen.
    Refreshed(Result<Vec<CustomRole>, String>),
    /// Open the window on an empty record.
    OpenCreate,
    /// Open the window on the named record.
    OpenEdit(String),
    /// Close the create/edit window.
    CloseEditor,
    /// A shared-editor action on the name field.
    Name(EditorAction),
    /// A shared-editor action on the prompt editor.
    Prompt(EditorAction),
    /// Pick how the role branches when a launch does not name one.
    SetBehavior(CustomRoleBehavior),
    /// Mark or unmark one tool of the catalogue.
    ToggleTool(String),
    /// Mark or unmark one KIND of a catalog tool that has a kind vocabulary.
    ToggleToolKind { tool: String, kind: String },
    /// Mark or unmark one script of the admin's shared folder.
    ToggleScript(String),
    /// The scripts present in the shared folder finished reading. `Err` keeps the last loaded set.
    ScriptsLoaded(Result<Vec<String>, String>),
    /// Submit the open window: create the record, or save the edited one.
    SubmitEditor,
    /// Result of a submit. An error keeps the window open with it.
    SubmitResult(Result<(), String>),
    /// Open the delete confirmation for the named record.
    DeleteRequest(String),
    /// Delete the record the confirmation is open for.
    ConfirmDelete,
    /// Close the delete confirmation without deleting.
    DismissDelete,
    /// Result of a delete. An error is shown by the section's banner.
    DeleteResult(Result<(), String>),
}

pub(crate) struct CustomRolesState {
    pub(crate) roles: Vec<CustomRole>,
    pub(crate) loaded: bool,
    pub(crate) error: Option<String>,
    /// The custom-tool scripts present in the admin's shared folder, as of the last read.
    pub(crate) scripts: Vec<String>,
    /// The open create/edit window; `None` when closed.
    pub(crate) editor: Option<RoleEditor>,
    /// The role name a delete confirmation is open for; `None` when closed.
    pub(crate) delete_target: Option<String>,
}

pub(crate) struct RoleEditor {
    /// `Some(name)` when editing an existing record (the name then cannot be changed).
    pub(crate) original: Option<String>,
    pub(crate) name: EditorBuffer,
    pub(crate) prompt: EditorBuffer,
    pub(crate) behavior: CustomRoleBehavior,
    pub(crate) tools: Vec<String>,
    /// The tool catalogue the picker offers, captured when the window opened: it constructs the
    /// tool objects and reads CONFIG, so it must not be rebuilt on every render pass.
    pub(crate) catalog: Vec<&'static str>,
    /// The custom-tool scripts the shared folder held at the last read — loaded with the page's
    /// role list and refreshed while the window is open.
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
        // The stored names are kept as they are: a name this installation cannot serve right now
        // stays marked, so a mere open-and-save never drops it, and the picker shows it as
        // unavailable so it can still be removed deliberately.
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

    /// The kinds of `tool` the record currently holds, in interface order. A bare entry holds the
    /// tool's narrowest kind. The read is the lenient one the launch path uses
    /// ([`crate::tools::grants::parse_lossy`]): one unparsable entry drops itself alone.
    pub(crate) fn held_kinds(&self, tool: &str) -> Vec<String> {
        crate::tools::grants::parse_lossy(&self.tools)
            .into_iter()
            .find(|g| g.tool() == Some(tool))
            .map(|grant| crate::tools::grants::held_kinds(&grant))
            .unwrap_or_default()
    }

    /// Mark or unmark one kind of a tool with a kind vocabulary — a thin call to
    /// [`crate::tools::grants::toggle`], which owns the grammar and the interface order.
    fn toggle_kind(&mut self, tool: &str, kind: &str) {
        self.tools = crate::tools::grants::toggle(&self.tools, tool, kind);
    }

    /// Mark or unmark one script: each script is its own entry (`custom:<script>`), so several sit
    /// in one list and none collapses into another.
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
            // The scripts a role may be handed are the ones present now, read with the records so
            // the picker's choices and the list on screen come from the same moment.
            Task::perform(crate::tools::custom::script_names(), |res| {
                CustomRolesMessage::ScriptsLoaded(res.map_err(|e| e.to_string()))
            }),
        ])
    }

    /// Dismiss the open window and the delete confirmation (Escape).
    pub(crate) fn close_dialogs(&mut self) {
        self.editor = None;
        self.delete_target = None;
    }

    /// Whether the editor or the delete confirmation is open.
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
                // The list is the source the window is filled from: a name it no longer holds
                // opens nothing.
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
                    // The window's buffers are their own state, so an action applies directly.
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
                    // An entry is identified by its tool name: unticking an entry this
                    // installation cannot serve must remove it rather than add a second one. A
                    // script entry names a script, never a tool, so it is never touched here.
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
                // A window already open follows the read: a script deleted while it was open is
                // then shown as unavailable rather than vanishing from the record.
                if let Some(editor) = &mut self.editor {
                    editor.scripts.clone_from(&self.scripts);
                }
                Task::none()
            }
            CustomRolesMessage::ScriptsLoaded(Err(e)) => {
                // The picker keeps the last loaded set; a save still validates against the disk.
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
                // Nothing is validated here: the record's own validators are the authority.
                let name = editor.name.text().trim().to_string();
                let prompt = editor.prompt.text();
                let tools = editor.tools.clone();
                let behavior = editor.behavior;
                // An edit addresses the record by the name it was opened on — it never renames.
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
                // The list is re-read, so the saved record shows what the store now holds.
                Task::done(CustomRolesMessage::Refresh)
            }
            CustomRolesMessage::SubmitResult(Err(e)) => {
                // The window stays open on what it holds, with the reason.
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
                // The card leaves through the re-read.
                Task::done(CustomRolesMessage::Refresh)
            }
            CustomRolesMessage::DeleteResult(Err(e)) => {
                // The record is still there — the banner says why it stayed.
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
        ToggleTool, ToggleToolKind,
    };

    const ANALYST: &str = "analyst";
    const ANALYZE: &str = "analyze";

    fn role(name: &str) -> CustomRole {
        CustomRole {
            name: name.to_string(),
            prompt: format!("prompt of {name}"),
            tools: vec!["web_search".to_string()],
            behavior: CustomRoleBehavior::OneOff,
        }
    }

    const AFTER_DEEP: &[&str] = &["analyze:quick,deep", "web_search"];
    const AFTER_QUICK: &[&str] = &["analyze:deep", "web_search"];
    const BARE: &[&str] = &["web_search", "analyze"];
    const GONE: &[&str] = &["web_search"];

    /// The kind picker reads and writes the stored grant grammar.
    #[test]
    fn kind_marks_track_the_stored_entries() {
        struct Case {
            name: &'static str,
            kind: Option<&'static str>,
            tools: &'static [&'static str],
            held_kinds: &'static str,
        }

        let mut state = CustomRolesState::new();
        let mut analyst = role(ANALYST);
        analyst.tools = ["analyze", "web_search"].map(String::from).to_vec();
        let _ = state.update(CustomRolesMessage::Refreshed(Ok(vec![analyst])));
        let _ = state.update(OpenEdit(ANALYST.to_string()));

        let opened: &[(&str, &str, &str)] = &[
            ("the stored entry", "analyze", "quick"),
            ("a kindless tool", "web_search", ""),
            ("an unheld tool", "read", ""),
        ];
        let editor = state.editor.as_ref().expect("the window is open");
        for &(name, tool, kinds) in opened {
            assert_eq!(
                editor.held_kinds(tool).join(","),
                kinds,
                "case {name}: held kinds"
            );
        }

        let cases: &[Case] = &[
            Case {
                name: "second kind",
                kind: Some("deep"),
                tools: AFTER_DEEP,
                held_kinds: "quick,deep",
            },
            Case {
                name: "implied kind",
                kind: Some("quick"),
                tools: AFTER_QUICK,
                held_kinds: "deep",
            },
            Case {
                name: "last kind",
                kind: Some("deep"),
                tools: GONE,
                held_kinds: "",
            },
            Case {
                name: "absent entry",
                kind: None,
                tools: BARE,
                held_kinds: "quick",
            },
            Case {
                name: "bare leaves",
                kind: None,
                tools: GONE,
                held_kinds: "",
            },
        ];

        for case in cases {
            let name = case.name;
            let msg = match case.kind {
                Some(kind) => ToggleToolKind {
                    tool: ANALYZE.to_string(),
                    kind: kind.to_string(),
                },
                None => ToggleTool(ANALYZE.to_string()),
            };
            let _ = state.update(msg);
            let editor = state.editor.as_ref().expect("the window is open");
            assert_eq!(editor.tools, case.tools, "case {name}: entries");
            assert_eq!(
                editor.held_kinds(ANALYZE).join(","),
                case.held_kinds,
                "case {name}"
            );
        }
    }

    /// Each script is its own entry in the same list: marking two keeps both, unmarking one leaves
    /// the other, and a script named like a tool is a different entry from that tool. A script read
    /// while the window is open updates the choices it offers.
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
