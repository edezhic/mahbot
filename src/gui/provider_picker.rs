//! The provider picker: the whole-window first step of a fresh install.
//!
//! The dashboard opens on it whenever no provider is configured (see
//! [`crate::config::provider_configured`]) and shows nothing else until a choice is stored — no
//! rail, no footer, no page, no shortcut. Three options in one fixed order: OpenRouter (the
//! recommended one), OpenCode, and a custom endpoint; selecting one reveals only its own fields.
//! A confirmed choice is stored by [`crate::onboarding::apply_provider_choice`] and the picker
//! closes, which is where the onboarding's second step — the Assistant's greeting — starts.

use super::common::SingleLineEditorState;
use super::editor_widget::EditorAction;
use super::{theme, widgets};
use iced::widget::{Space, button, checkbox, column, container, markdown, mouse_area, row, text};
use iced::{Alignment, Element, Length, Task};
use iced_fonts::lucide;
use strum::EnumCount;

/// The picker's instruction copy, rendered as markdown so its links open in the browser.
const OPENROUTER_NOTE: &str =
    "Copy a key from [your OpenRouter keys](https://openrouter.ai/keys) and paste it here.";
const OPENCODE_NOTE: &str = "Copy a key from the [OpenCode console](https://opencode.ai/console/account) and paste it \
     here.";
const OPENCODE_REGION_NOTE: &str = "DeepSeek is served only after the global region is switched on in the console's settings — \
     [this page](https://opencode.ai/docs/console/go) describes it. Without it, use GLM.";

/// Which of the three providers the picker shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    OpenRouter,
    OpenCode,
    Custom,
}

/// One editable field, so an editor action and a reveal toggle name their target. Its declaration
/// position is its index into [`State::fields`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumCount)]
pub enum Field {
    OpenRouterKey,
    OpenCodeKey,
    Endpoint,
    EndpointKey,
    Model,
}

impl Field {
    /// The editor's id, and whether its text is masked.
    fn slot(self) -> (&'static str, bool) {
        match self {
            Self::OpenRouterKey => ("provider-picker:openrouter-key", true),
            Self::OpenCodeKey => ("provider-picker:opencode-key", true),
            Self::Endpoint => ("provider-picker:endpoint", false),
            Self::EndpointKey => ("provider-picker:endpoint-key", true),
            Self::Model => ("provider-picker:model", false),
        }
    }

    fn id(self) -> iced::widget::Id {
        iced::widget::Id::from(self.slot().0)
    }

    fn masked(self) -> bool {
        self.slot().1
    }
}

#[derive(Debug, Clone)]
pub enum Message {
    Select(Choice),
    Field {
        field: Field,
        action: EditorAction,
    },
    ToggleReveal(Field),
    DeepSeek(bool),
    Confirm,
    /// A stored choice's answer: a failure leaves the picker open with what went wrong.
    Confirmed(Result<(), String>),
    /// A link in one of the notes; intercepted by the dashboard, which opens it in the browser.
    LinkClicked(String),
    /// A press on the picker's heading: the dashboard turns it into the window drag it owns.
    DragWindow,
}

pub struct State {
    choice: Choice,
    /// The editable fields, indexed by [`Field`].
    fields: [SingleLineEditorState; Field::COUNT],
    /// Checked picks DeepSeek (which needs the console's global region) over GLM.
    opencode_deepseek: bool,
    /// The instruction paragraphs, parsed once: their links are markdown.
    openrouter_note: Vec<markdown::Item>,
    opencode_note: Vec<markdown::Item>,
    opencode_region_note: Vec<markdown::Item>,
    /// The masked field currently shown in plain text.
    revealed: Option<Field>,
    phase: Phase,
}

/// Where the picker is in its one save: the form stays editable until Confirm, and a refused store
/// leaves it open with what went wrong.
#[derive(Debug, PartialEq, Eq)]
enum Phase {
    Editing,
    Saving,
    Done,
    Failed(String),
}

impl State {
    #[must_use]
    pub fn new() -> Self {
        Self {
            choice: Choice::OpenRouter,
            fields: std::array::from_fn(|_| SingleLineEditorState::new("")),
            opencode_deepseek: false,
            openrouter_note: markdown::parse(OPENROUTER_NOTE).collect(),
            opencode_note: markdown::parse(OPENCODE_NOTE).collect(),
            opencode_region_note: markdown::parse(OPENCODE_REGION_NOTE).collect(),
            revealed: None,
            phase: Phase::Editing,
        }
    }

    /// The choice as it stands, or `None` while a field it requires is empty — the confirm
    /// button's only enabled state.
    fn choice(&self) -> Option<crate::onboarding::ProviderChoice> {
        match self.choice {
            Choice::OpenRouter => {
                let key = crate::config::trimmed_or_none(&self.text(Field::OpenRouterKey))?;
                Some(crate::onboarding::ProviderChoice::OpenRouter { key })
            }
            Choice::OpenCode => {
                let key = crate::config::trimmed_or_none(&self.text(Field::OpenCodeKey))?;
                Some(crate::onboarding::ProviderChoice::OpenCode {
                    key,
                    deepseek: self.opencode_deepseek,
                })
            }
            Choice::Custom => Some(crate::onboarding::ProviderChoice::Custom {
                endpoint: crate::config::trimmed_or_none(&self.text(Field::Endpoint))?,
                key: self.text(Field::EndpointKey).trim().to_string(),
                model: crate::config::trimmed_or_none(&self.text(Field::Model))?,
            }),
        }
    }

    fn text(&self, field: Field) -> String {
        self.fields[field as usize].text()
    }

    /// Whether the choice was stored and the dashboard should close the picker.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Whether a store is in flight: the gate must not read the configuration while a choice is
    /// half-mirrored into it.
    #[must_use]
    pub fn is_saving(&self) -> bool {
        self.phase == Phase::Saving
    }

    /// An edit answers the refusal that was on screen.
    fn clear_refusal(&mut self) {
        if matches!(self.phase, Phase::Failed(_)) {
            self.phase = Phase::Editing;
        }
    }

    pub fn update(&mut self, message: Message) -> Task<Message> {
        // The answer names the choice it stored: nothing may change while a save is in flight.
        if self.is_saving() && !matches!(&message, Message::Confirmed(_)) {
            return Task::none();
        }
        match message {
            Message::Select(choice) => {
                self.choice = choice;
                self.revealed = None;
                self.clear_refusal();
                Task::none()
            }
            Message::Field { field, action } => {
                if let Some(task) = super::common::focus_navigation_task(&action) {
                    return task;
                }
                self.clear_refusal();
                // Enter in a filled form confirms it; an incomplete one does nothing.
                if matches!(action, EditorAction::Submit) && self.choice().is_some() {
                    return Task::done(Message::Confirm);
                }
                self.field_mut(field).apply_action(action);
                Task::none()
            }
            Message::ToggleReveal(field) => {
                self.revealed = if self.revealed == Some(field) {
                    None
                } else {
                    Some(field)
                };
                self.clear_refusal();
                Task::none()
            }
            Message::DeepSeek(on) => {
                self.opencode_deepseek = on;
                self.clear_refusal();
                Task::none()
            }
            Message::Confirm => {
                let Some(choice) = self.choice() else {
                    return Task::none();
                };
                self.phase = Phase::Saving;
                Task::perform(
                    async move {
                        crate::onboarding::apply_provider_choice(&choice)
                            .await
                            .map_err(|e| format!("{e:#}"))
                    },
                    Message::Confirmed,
                )
            }
            Message::Confirmed(result) => {
                self.phase = match result {
                    Ok(()) => Phase::Done,
                    Err(error) => Phase::Failed(error),
                };
                Task::none()
            }
            // Both are dashboard concerns, handled before this point: a link opens in the browser
            // (see `Message::as_link_url`), a heading press drags the window.
            Message::LinkClicked(_) | Message::DragWindow => Task::none(),
        }
    }

    fn field_mut(&mut self, field: Field) -> &mut SingleLineEditorState {
        &mut self.fields[field as usize]
    }

    pub fn view(&self) -> Element<'_, Message> {
        // The heading is the window's drag handle: a whole-surface drag area would take a press
        // inside a field for a move instead of a caret.
        let heading = column![
            text("Choose your model provider")
                .size(theme::TEXT_24)
                .color(theme::TEXT_PRIMARY),
            text(
                "MahBot runs your agents on a language model. Pick where its requests go — you \
                 can change this later in Settings."
            )
            .size(theme::TEXT_13)
            .color(theme::TEXT_SECONDARY),
        ]
        .width(Length::Fill)
        .spacing(theme::SPACE_6);
        let heading: Element<'_, Message> =
            mouse_area(heading).on_press(Message::DragWindow).into();

        let mut body = column![
            heading,
            self.openrouter_card(),
            self.opencode_card(),
            self.custom_card(),
        ]
        .spacing(theme::SPACE_12);
        if let Phase::Failed(error) = &self.phase {
            body = body.push(
                text(error.as_str())
                    .size(theme::TEXT_12)
                    .color(theme::STATUS_ERROR),
            );
        }
        body = body
            .push(Space::new().height(theme::SPACE_4))
            .push(self.confirm());

        // A 720px reading column, centered and scrollable: the window's minimum height is shorter
        // than the three options.
        let column = container(body)
            .width(Length::Fill)
            .max_width(720.0)
            .padding(theme::PAGE_PADDING);
        container(widgets::vscroll(
            container(column).width(Length::Fill).center_x(Length::Fill),
        ))
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::base_container_style)
        .into()
    }

    /// One option: a selectable header, its summary, and — once selected — its fields.
    fn card<'a>(
        &'a self,
        choice: Choice,
        title: &'a str,
        summary: &'a str,
        fields: Element<'a, Message>,
    ) -> Element<'a, Message> {
        let selected = self.choice == choice;
        let mut header = row![
            text(title).size(theme::TEXT_16).color(if selected {
                theme::ACCENT_LIGHT
            } else {
                theme::TEXT_PRIMARY
            }),
            Space::new().width(Length::Fill),
        ]
        .align_y(Alignment::Center)
        .spacing(theme::SPACE_8);
        if choice == Choice::OpenRouter {
            header = header.push(widgets::badge_pill(
                "Recommended".to_string(),
                (theme::ACCENT, theme::ACCENT_DIM),
                widgets::PILL_COMPACT,
            ));
        }
        let marker: Element<'_, Message> = if selected {
            lucide::circle_check::<iced::Theme, iced::Renderer>()
                .size(theme::TEXT_16)
                .color(theme::ACCENT)
                .into()
        } else {
            lucide::circle::<iced::Theme, iced::Renderer>()
                .size(theme::TEXT_16)
                .color(theme::TEXT_MUTED)
                .into()
        };
        header = header.push(marker);

        let mut content = column![
            mouse_area(
                column![
                    header,
                    text(summary)
                        .size(theme::TEXT_12)
                        .color(theme::TEXT_SECONDARY)
                ]
                .spacing(theme::SPACE_4)
            )
            .on_press(Message::Select(choice))
        ]
        .spacing(theme::SPACE_10);
        if selected {
            content = content.push(fields);
        }

        container(content)
            .width(Length::Fill)
            .padding(theme::PAD_16)
            .style(move |_| {
                theme::container_style(
                    theme::BG_ELEVATED,
                    8.0,
                    1.0,
                    if selected {
                        theme::ACCENT
                    } else {
                        theme::BORDER_STRONG
                    },
                )
            })
            .into()
    }

    fn openrouter_card(&self) -> Element<'_, Message> {
        self.card(
            Choice::OpenRouter,
            "OpenRouter",
            "One key for every model MahBot ships with. The recommended choice.",
            column![
                Self::labeled(
                    "OpenRouter API key",
                    self.editor(Field::OpenRouterKey, "sk-or-v1-...")
                ),
                note(&self.openrouter_note),
            ]
            .spacing(theme::SPACE_8)
            .into(),
        )
    }

    fn opencode_card(&self) -> Element<'_, Message> {
        self.card(
            Choice::OpenCode,
            "OpenCode",
            "DeepSeek and GLM through OpenCode's inference API.",
            column![
                Self::labeled(
                    "OpenCode API key",
                    self.editor(Field::OpenCodeKey, "Paste your key")
                ),
                note(&self.opencode_note),
                note(&self.opencode_region_note),
                checkbox(self.opencode_deepseek)
                    .label("Use DeepSeek V4.1 Flash")
                    .text_size(theme::TEXT_12)
                    .style(theme::checkbox_style)
                    .on_toggle(Message::DeepSeek),
                text(
                    "Unchecked, both chat model slots use GLM-5.3 Flash, which needs no extra \
                     account setup."
                )
                .size(theme::TEXT_11)
                .color(theme::TEXT_MUTED),
            ]
            .spacing(theme::SPACE_8)
            .into(),
        )
    }

    fn custom_card(&self) -> Element<'_, Message> {
        self.card(
            Choice::Custom,
            "A custom endpoint",
            "Any OpenAI-compatible chat-completions server — llama.cpp, vLLM, or your own.",
            column![
                Self::labeled(
                    "Endpoint URL",
                    self.editor(Field::Endpoint, "http://127.0.0.1:8080/v1")
                ),
                Self::labeled(
                    "API key (optional)",
                    self.editor(Field::EndpointKey, "Leave empty for keyless servers")
                ),
                Self::labeled("Model", self.editor(Field::Model, "qwen3.8-27b")),
            ]
            .spacing(theme::SPACE_8)
            .into(),
        )
    }

    fn labeled<'a>(label: &'a str, field: Element<'a, Message>) -> Element<'a, Message> {
        column![
            text(label)
                .size(theme::TEXT_12)
                .color(theme::TEXT_SECONDARY),
            field,
        ]
        .spacing(theme::SPACE_4)
        .into()
    }

    /// One field's editor: a masked one for a credential, a plain one otherwise.
    fn editor<'a>(&'a self, field: Field, placeholder: &'a str) -> Element<'a, Message> {
        let buffer = &self.fields[field as usize].buffer;
        if field.masked() {
            widgets::password_field_editor(
                buffer,
                placeholder,
                self.revealed == Some(field),
                Length::Fill,
                false,
                Some(field.id()),
                move |action| Message::Field { field, action },
                Message::ToggleReveal(field),
            )
        } else {
            widgets::single_line_editor(
                buffer,
                placeholder,
                true,
                Length::Fill,
                Some(field.id()),
                move |action| Message::Field { field, action },
            )
        }
    }

    fn confirm(&self) -> Element<'_, Message> {
        let label = match self.choice {
            Choice::OpenRouter => "Use OpenRouter",
            Choice::OpenCode => "Use OpenCode",
            Choice::Custom => "Use this endpoint",
        };
        button(text(if self.is_saving() { "Saving…" } else { label }).size(theme::TEXT_14))
            .style(theme::button_primary)
            .padding([theme::PAD_10, theme::PAD_24])
            .on_press_maybe(
                (!self.is_saving() && self.choice().is_some()).then_some(Message::Confirm),
            )
            .into()
    }
}

/// One instruction paragraph; a link in it opens in the browser.
fn note(items: &[markdown::Item]) -> Element<'_, Message> {
    super::selectable::markdown::view(items, theme::markdown_settings()).map(Message::LinkClicked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_text(state: &mut State, field: Field, text: &str) {
        state.field_mut(field).set_text(text);
    }

    /// The confirm control is enabled exactly when the selected option's required fields are
    /// filled: the key for the two keyed providers, and the URL and the model for a custom
    /// endpoint — whose key stays optional, so a keyless local server is still a supported
    /// install.
    #[test]
    fn confirming_needs_the_selected_option_s_required_fields() {
        let mut state = State::new();
        assert_eq!(
            state.choice,
            Choice::OpenRouter,
            "OpenRouter is the recommended default"
        );
        assert!(state.choice().is_none(), "no key yet");

        set_text(&mut state, Field::OpenRouterKey, "  sk-or-v1-abc  ");
        assert_eq!(
            state.choice(),
            Some(crate::onboarding::ProviderChoice::OpenRouter {
                key: "sk-or-v1-abc".to_string()
            })
        );

        state.choice = Choice::OpenCode;
        assert!(
            state.choice().is_none(),
            "the OpenCode option needs its own key"
        );
        set_text(&mut state, Field::OpenCodeKey, "oc-key");
        assert_eq!(
            state.choice(),
            Some(crate::onboarding::ProviderChoice::OpenCode {
                key: "oc-key".to_string(),
                deepseek: false,
            }),
            "the checkbox starts unchecked: GLM"
        );
        drop(state.update(Message::DeepSeek(true)));
        assert_eq!(
            state.choice(),
            Some(crate::onboarding::ProviderChoice::OpenCode {
                key: "oc-key".to_string(),
                deepseek: true,
            })
        );

        state.choice = Choice::Custom;
        assert!(
            state.choice().is_none(),
            "a custom endpoint needs its URL and model"
        );
        set_text(&mut state, Field::Endpoint, "http://127.0.0.1:8080/v1");
        assert!(state.choice().is_none(), "the model is still missing");
        set_text(&mut state, Field::Model, "qwen3.8-27b");
        assert_eq!(
            state.choice(),
            Some(crate::onboarding::ProviderChoice::Custom {
                endpoint: "http://127.0.0.1:8080/v1".to_string(),
                key: String::new(),
                model: "qwen3.8-27b".to_string(),
            }),
            "a keyless custom endpoint is complete without a key"
        );
    }

    /// A refused store keeps the picker up with what went wrong; only a stored choice closes it,
    /// and an edit answers the refusal.
    #[test]
    fn a_failed_store_keeps_the_picker_open() {
        let mut state = State::new();
        set_text(&mut state, Field::OpenRouterKey, "sk-or-v1-abc");

        drop(state.update(Message::Confirmed(Err(
            "Provider endpoint must be a valid URL".to_string(),
        ))));
        assert!(!state.is_done());
        assert_eq!(
            state.phase,
            Phase::Failed("Provider endpoint must be a valid URL".to_string())
        );

        drop(state.update(Message::Field {
            field: Field::OpenRouterKey,
            action: EditorAction::Paste("x".to_string()),
        }));
        assert_eq!(state.phase, Phase::Editing);

        drop(state.update(Message::Confirmed(Ok(()))));
        assert!(state.is_done());
        assert_eq!(state.phase, Phase::Done);
    }

    /// Nothing changes while a save is in flight: the answer names the choice it stored, so a
    /// selection made meanwhile is dropped rather than closing the picker on a choice it never
    /// stored.
    #[test]
    fn a_save_in_flight_freezes_the_form() {
        let mut state = State::new();
        set_text(&mut state, Field::OpenRouterKey, "sk-or-v1-abc");
        drop(state.update(Message::Confirm));
        assert!(state.is_saving());

        drop(state.update(Message::Select(Choice::Custom)));
        assert_eq!(state.choice, Choice::OpenRouter, "the stored choice stands");

        drop(state.update(Message::Confirmed(Ok(()))));
        assert!(state.is_done());
    }

    /// Switching options shows the next card's fields as they are: a credential revealed on the
    /// previous card is masked again.
    #[test]
    fn switching_options_hides_a_revealed_key() {
        let mut state = State::new();
        drop(state.update(Message::ToggleReveal(Field::OpenRouterKey)));
        assert_eq!(state.revealed, Some(Field::OpenRouterKey));

        drop(state.update(Message::Select(Choice::OpenCode)));
        assert_eq!(state.revealed, None);
    }
}
