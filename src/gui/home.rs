//! Home page — native GUI chat with the Assistant in the admin's personal workspace. The
//! workspace picker selects where the work that follows runs — never the conversation.

use crate::ChatDirection;
use crate::Role;
use crate::audio::voice::RecordingEvent;
use crate::channels::ReplyReference;
use crate::channels::chat_history::ChatHistoryEntry;
use crate::channels::reply::agent_author_label;
use crate::util::normalize_reply_text;
use chrono::{DateTime, Utc};
use futures_util::SinkExt;
use iced::widget::rule;
use iced::widget::{
    Column, Id, Space, button, column, container, mouse_area, row, scrollable, text, tooltip,
};
use iced::{Alignment, Element, Length, Task};
use iced_fonts::lucide;
use std::collections::HashSet;
use std::sync::Arc;

use super::ToastMessage;
use super::common::MAX_INPUT_CHARS;
use super::menus::{ContextMenu, MenuItem};
use super::theme;
use super::widgets::{BubbleSide, align_bubble};

const DEDUP_PRUNE_THRESHOLD: usize = 500;

const DEDUP_RETAIN: usize = 200;

const DRAFT_SETTLE_MS: u64 = 700;

const FOCUS_TICK: std::time::Duration = std::time::Duration::from_millis(50);

pub(super) const CHAT_SCROLL_ID: Id = Id::new("home_chat_scroll");

const CHAT_COMPOSER_ID: Id = Id::new("home_chat_composer");

#[derive(Debug, Clone)]
struct DisplayMessage {
    /// Row id in storage, `None` for an on-screen-only entry; only the `Some` ones a load replaces.
    pub id: Option<i64>,
    pub message_id: String,
    pub content: String,
    pub direction: ChatDirection,
    pub agent_role: Option<String>,
    /// For the time label and reconciliation: the stored row's own, or the event's instant.
    pub timestamp: Option<String>,
    pub reply_reference: Option<ReplyReference>,
    pub md_items: Vec<iced::widget::markdown::Item>,
    pub attachments: Vec<super::media_markers::MediaAttachment>,
    /// An optimistic placeholder the `ChatEvent::Message` handler replaces.
    pub is_optimistic: bool,
}

/// Build a [`DisplayMessage`] from raw parts: media-preprocessed content and parsed markdown
/// (skipped for divider rows). Markers resolve against the admin's personal workspace; a reference
/// target, or a file that has gone, becomes an attachment.
#[expect(clippy::too_many_arguments)]
fn display_message(
    id: Option<i64>,
    message_id: String,
    content: String,
    direction: ChatDirection,
    agent_role: Option<String>,
    timestamp: Option<String>,
    reply_reference: Option<ReplyReference>,
    is_optimistic: bool,
) -> DisplayMessage {
    let (md_items, attachments) = if direction == ChatDirection::Divider {
        (Vec::new(), Vec::new())
    } else {
        let workspace = HomeState::conversation_workspace_path();
        super::media_markers::parse_body(&content, Some(&workspace))
    };
    DisplayMessage {
        id,
        message_id,
        content,
        direction,
        agent_role,
        timestamp,
        reply_reference,
        md_items,
        attachments,
        is_optimistic,
    }
}

impl From<ChatHistoryEntry> for DisplayMessage {
    fn from(entry: ChatHistoryEntry) -> Self {
        let ChatHistoryEntry {
            id,
            message_id,
            content,
            direction,
            agent_role,
            timestamp,
            reply_reference,
            ..
        } = entry;
        display_message(
            Some(id),
            message_id,
            content,
            direction,
            agent_role,
            timestamp,
            reply_reference,
            false,
        )
    }
}

fn refused_toast(refused: &[String]) -> Task<HomeMessage> {
    if refused.is_empty() {
        return Task::none();
    }
    Task::done(HomeMessage::Toast(ToastMessage::Warning(
        refused.join("\n"),
    )))
}

/// The onboarding's second step, the Assistant's greeting, as a task: fired after each history load
/// and when the provider picker closes. `kickoff_onboarding` no-ops unless a provider is
/// configured.
pub(crate) fn onboarding_kickoff_task() -> Task<HomeMessage> {
    Task::perform(
        async { crate::onboarding::kickoff_onboarding(crate::users::ADMIN_USER_NAME).await },
        |_res| HomeMessage::OnboardingKickoffDone,
    )
}

/// Remove a send's staged copy on the runtime: it can land while a large copy runs, so it must not
/// hold the update thread.
fn discard_staged(dirs: Vec<String>) {
    if dirs.is_empty() {
        return;
    }
    tokio::spawn(async move { super::attachment::discard(&dirs).await });
}

/// Open the platform's file chooser for the attach button: several files, no type filter, a folder
/// ignored. Native modal, so it runs on a blocking thread; with no portal and no `zenity` the
/// button does nothing.
async fn pick_attachment_files() -> Result<Option<Vec<std::path::PathBuf>>, String> {
    tokio::task::spawn_blocking(|| rfd::FileDialog::new().pick_files())
        .await
        .map_err(|error| format!("The file chooser could not be opened: {error}"))
}

/// Derive the [`ReplyReference`] for a reply-to action: user messages resolve to the admin's name,
/// agent messages use the shared author-label derivation. Author and snippet get angle brackets
/// stripped.
#[must_use]
fn reply_reference_for(
    direction: ChatDirection,
    agent_role: Option<&str>,
    content: &str,
) -> ReplyReference {
    let author = if direction == ChatDirection::User {
        crate::users::ADMIN_USER_NAME.to_string()
    } else {
        agent_author_label(agent_role)
    };
    ReplyReference::new(
        author.replace(['<', '>'], ""),
        normalize_reply_text(content),
    )
}

fn reply_lead_row(reply: &ReplyReference) -> iced::widget::Row<'_, HomeMessage> {
    row![
        lucide::reply::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_12)
            .color(theme::ACCENT),
        text(&reply.snippet)
            .size(theme::TEXT_11)
            .color(theme::TEXT_MUTED),
    ]
    .spacing(theme::SPACE_4)
    .align_y(Alignment::Center)
}

fn reply_preview(reply: &ReplyReference) -> Element<'_, HomeMessage> {
    let dismiss = button(
        lucide::x::<iced::Theme, iced::Renderer>()
            .size(theme::composer_icon(theme::TEXT_12))
            .color(theme::TEXT_MUTED),
    )
    .on_press(HomeMessage::CancelReply)
    .style(theme::icon_button_style(false))
    .padding(theme::PAD_2);
    container(
        reply_lead_row(reply)
            .push(Space::new().width(Length::Fill))
            .push(dismiss),
    )
    .padding([theme::PAD_4, theme::PAD_8])
    .style(theme::surface_container_style)
    .width(Length::Fill)
    .into()
}

fn attach_control(disabled: bool) -> Element<'static, HomeMessage> {
    super::widgets::icon_tooltip_button(
        lucide::paperclip::<iced::Theme, iced::Renderer>()
            .size(theme::composer_icon(theme::TEXT_14))
            .color(if disabled {
                theme::TEXT_MUTED
            } else {
                theme::TEXT_SECONDARY
            }),
        "attach files",
        (!disabled).then_some(HomeMessage::PickAttachments),
        theme::PAD_3,
        theme::icon_button_style(disabled),
        tooltip::Position::Top,
    )
}

/// The composer action toolbar beyond the send button: voice controls, then attach. `recording` is
/// the caller's single derivation of "the composer owns a running recording".
fn composer_controls(
    voice_status: &crate::audio::voice::VoiceStatus,
    recording: bool,
    draining: bool,
) -> Vec<Element<'static, HomeMessage>> {
    let mut controls = if recording {
        vec![recording_dot(), cancel_recording_control()]
    } else {
        vec![mic_control(voice_status)]
    };
    controls.push(attach_control(draining));
    controls
}

fn mic_control(voice_status: &crate::audio::voice::VoiceStatus) -> Element<'static, HomeMessage> {
    // The mic is busy while the pipeline owns it for a recording or transcription: it must not look
    // active when a new recording would be rejected.
    let mic_busy = voice_status.mic_busy();

    super::widgets::icon_tooltip_button(
        lucide::mic::<iced::Theme, iced::Renderer>()
            .size(theme::composer_icon(theme::TEXT_14))
            .color(if mic_busy {
                theme::TEXT_MUTED
            } else {
                theme::TEXT_SECONDARY
            }),
        "record voice message",
        (!mic_busy).then_some(HomeMessage::StartVoiceRecording),
        theme::PAD_3,
        theme::icon_button_style(mic_busy),
        tooltip::Position::Top,
    )
}

fn recording_dot() -> Element<'static, HomeMessage> {
    container(super::pulse::pulse_dot(
        theme::composer_icon(theme::TEXT_10),
        theme::STATUS_ERROR,
    ))
    .padding(theme::PAD_5)
    .into()
}

/// Drops the running recording, whichever way it started; the field keeps its text and attachments.
fn cancel_recording_control() -> Element<'static, HomeMessage> {
    super::widgets::icon_tooltip_button(
        lucide::circle_x::<iced::Theme, iced::Renderer>()
            .size(theme::composer_icon(theme::TEXT_14))
            .color(theme::TEXT_SECONDARY),
        "cancel recording",
        Some(HomeMessage::StopVoiceRecordingDiscard),
        theme::PAD_3,
        theme::icon_button_style(false),
        tooltip::Position::Top,
    )
}

#[derive(Debug, Clone)]
pub enum HomeMessage {
    /// The selected workspace changed. Recorded only: the conversation does not depend on it.
    WorkspaceChanged(String),
    InputChanged(super::editor_widget::EditorAction),
    Attach {
        attachments: Vec<super::attachment::Attachment>,
        refused: Vec<String>,
    },
    PickAttachments,
    AttachmentsPicked(Result<Option<Vec<std::path::PathBuf>>, String>),
    RemoveAttachment(usize),
    FocusComposerOnce,
    SendMessage,
    /// The attachments are staged (or the copy failed) and the send continues here, off the update
    /// thread. `generation` names the send; `voice` is the dictated part it leads with.
    Staged {
        generation: u64,
        voice: Option<String>,
        text: String,
        attachments: Vec<super::attachment::Attachment>,
        result: Result<super::attachment::Staged, String>,
    },
    /// The send's durable acceptance finished: `Ok` means the message was recorded and handed to
    /// the pipeline; an `Err` gives the composer its text, files and bubble back.
    Delivered {
        generation: u64,
        text: String,
        attachments: Vec<super::attachment::Attachment>,
        optimistic_id: Option<String>,
        has_voice: bool,
        result: Result<(), String>,
    },
    /// The conversation loaded in one read. `generation` is the counter the read was issued under:
    /// a result whose generation is no longer current is dropped.
    HistoryLoaded {
        entries: Vec<ChatHistoryEntry>,
        generation: u64,
    },
    HistoryLoadError {
        generation: u64,
        error: String,
    },
    ChatEvent(crate::ChatEvent),
    StreamLagged,
    ScrollChanged(scrollable::Viewport),
    LinkClicked(String),
    FileRevealed(Result<(), String>),
    ClearChat,
    CopyMessage(String),
    /// Reply to a message: capture its author and snippet as the pending reference and focus the
    /// composer. Carries only what derives them, not the parsed [`DisplayMessage`].
    ReplyTo {
        direction: ChatDirection,
        agent_role: Option<String>,
        content: String,
    },
    CancelReply,
    /// A draft debounce settled — persist it. `generation` was captured when the edit was staged; a
    /// settle that no longer matches is dropped.
    DraftSaveSettled {
        generation: u64,
    },
    ChatCleared,
    ChatClearError(String),
    /// Toast to show via Dashboard, which intercepts it; never reaches Home's update handler.
    Toast(ToastMessage),
    TypingTick,
    /// Timeout safety net: auto-clear `sending` after 30 s, generation-guarded so a stale timeout
    /// cannot disturb a fresh send.
    SendingTimeout(u64),
    StartVoiceRecording,
    StopVoiceRecordingDiscard,
    /// A voice recording's progress: the field is committed when it stops, the message goes out
    /// once the transcript joins it.
    VoiceRecording(RecordingEvent),
    OnboardingKickoffDone,
    /// The chat's empty background was pressed: drag the window where the title bar is hidden.
    DragWindow,
    /// A message bubble swallowed a press so the drag surface beneath it does not start a drag.
    Noop,
}

pub struct HomeState {
    selected_workspace: Option<String>,
    /// Load counter: a superseded generation is dropped, so a slow load never overwrites a newer
    /// one.
    history_gen: u64,
    messages: Vec<DisplayMessage>,
    seen_ids: HashSet<String>,
    editor_content: super::editor_widget::EditorBuffer,
    /// Files and images for the next send; a draft is text and its reply only, never these.
    attachments: Vec<super::attachment::Attachment>,
    /// The composer takes the keyboard once the page has been drawn: focus applies to the frame
    /// already on screen, so it is sent one tick later.
    pending_focus: bool,
    sending: bool,
    typing: bool,
    typing_tick_state: u8,
    /// Names the send in flight so a stale result is ignored: bumped on a timeout and on a clear.
    sending_gen: u64,
    auto_scroll_enabled: bool,
    undo_stack: super::common::UndoStack,
    /// {author, snippet} being replied to; `Some` while the preview shows, cleared on send, cancel
    /// or clear.
    pending_reply: Option<ReplyReference>,
    drafts: Arc<crate::channels::chat_draft::DraftStore>,
    draft_save: super::common::DebounceState,
    /// Failure of the last read, rendered in place of the empty-chat hint so it is never mistaken
    /// for an empty history; cleared on the next success.
    history_error: Option<String>,
    /// The message a recording owns, from its start until the transcript joins it. The dot, the
    /// cancel control and the send press all read it, so they cannot disagree.
    voice_message: Option<VoiceMessage>,
    voice_notice_at: Option<std::time::Instant>,
    /// When the composer last posted a lost-message notice: a discard must not silence a failure.
    voice_error_at: Option<std::time::Instant>,
}

#[derive(Debug)]
enum VoiceMessage {
    /// A recording owns the field: a press commits it, the transcript completes the message.
    Recording,
    /// The press took the field's content; the message waits for the transcript (see
    /// [`HomeState::in_flight`]).
    Committed {
        text: String,
        attachments: Vec<super::attachment::Attachment>,
    },
}

/// A voice notice the composer posts and the window it counts against — the pipeline's own split
/// between discards and failures.
#[derive(Clone, Copy)]
enum VoiceNotice {
    Discarded(&'static str),
    Failed(&'static str),
}

/// A sent message's content: the dictated part (with the spoken marker), the attachment markers,
/// then the typed text, blank-line separated.
fn compose_content(voice: Option<&str>, markers: &str, text: &str) -> String {
    voice
        .into_iter()
        .chain([markers, text])
        .filter(|block| !block.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// The instant a stored timestamp names, or `None` when absent; compared as instants, not text —
/// `db::now()` strings vary in fractional digits and carry an offset, so their text order is only
/// accidentally the clock's.
fn instant(timestamp: Option<&str>) -> Option<DateTime<Utc>> {
    timestamp.and_then(|ts| crate::db::parse_utc_timestamp(ts).ok())
}

/// The chat's empty background drags the window where the title bar is hidden; on a platform
/// with a title bar the element passes through unchanged.
fn drag_surface(element: Element<'_, HomeMessage>) -> Element<'_, HomeMessage> {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        mouse_area(element).on_press(HomeMessage::DragWindow).into()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        element
    }
}

impl HomeState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            selected_workspace: None,
            history_gen: 0,
            messages: Vec::new(),
            seen_ids: HashSet::new(),
            editor_content: super::editor_widget::EditorBuffer::with_text(
                "",
                Some(super::highlight::HighlightLanguage::Markdown),
            ),
            attachments: Vec::new(),
            pending_focus: false,
            sending: false,
            typing: false,
            typing_tick_state: 0,
            sending_gen: 0,
            auto_scroll_enabled: true,
            undo_stack: super::common::UndoStack::new(),
            pending_reply: None,
            drafts: crate::channels::chat_draft::DraftStore::global().clone(),
            draft_save: super::common::DebounceState::new(),
            history_error: None,
            voice_message: None,
            voice_notice_at: None,
            voice_error_at: None,
        }
    }

    /// Whether `workspace` is the admin's personal workspace, the only one the conversation lives
    /// in.
    fn is_admin_personal_workspace(workspace: &str) -> bool {
        crate::users::personal_user_name(workspace).is_some_and(crate::users::is_admin_name)
    }

    /// The conversation's workspace: the admin's personal space, where the Assistant is pinned.
    fn conversation_workspace() -> String {
        crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME)
    }

    /// The conversation's root: a relative marker target names a file in the admin's workspace.
    fn conversation_workspace_path() -> std::path::PathBuf {
        crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME)
    }

    /// Open the app's own conversation: restore the draft and load. The load hangs off the screen
    /// opening, never off a selection arriving.
    pub fn open(&mut self) -> Task<HomeMessage> {
        self.restore_draft();
        self.arm_composer_focus();
        self.refresh_history()
    }

    /// Take the keyboard next frame, so a paste lands in the input without a click first.
    pub(super) fn arm_composer_focus(&mut self) {
        // The field takes the text-selection shortcuts; a transcript block left active must not
        // also take them.
        super::selectable::deactivate();
        self.pending_focus = true;
    }

    /// Load the conversation, independent of the selected workspace. One read carries all the cap
    /// keeps: nothing older exists.
    fn refresh_history(&mut self) -> Task<HomeMessage> {
        self.history_gen = self.history_gen.wrapping_add(1);
        let generation = self.history_gen;
        let workspace = Self::conversation_workspace();
        Task::perform(
            async move {
                let store = crate::channels::chat_history::store();
                store
                    .load_conversation(crate::users::ADMIN_USER_NAME, &workspace)
                    .await
                    .map_err(|e| e.to_string())
            },
            move |result| match result {
                Ok(entries) => HomeMessage::HistoryLoaded {
                    entries,
                    generation,
                },
                Err(e) => HomeMessage::HistoryLoadError {
                    generation,
                    error: e,
                },
            },
        )
    }

    /// Replace the stored history with `entries`, keeping what is on screen but not stored and
    /// never showing anything twice. Issues no task: the caller batches the snap and onboarding
    /// check.
    fn replace_stored_history(&mut self, entries: Vec<ChatHistoryEntry>) {
        let mut kept: Vec<DisplayMessage> = std::mem::take(&mut self.messages)
            .into_iter()
            .filter(|m| m.id.is_none())
            .collect();
        let stored: Vec<DisplayMessage> = entries.into_iter().map(DisplayMessage::from).collect();
        // Anything the page carries goes in favour of the stored copy: a live arrival and a
        // confirmed pending send both show under the pipeline's id.
        let stored_ids: HashSet<&str> = stored.iter().map(|m| m.message_id.as_str()).collect();
        // A pending send shows under its local id, and a lag can drop exactly its confirmation,
        // leaving the bubble while the page brings the row back under the pipeline's id.
        kept.retain(|msg| {
            if stored_ids.contains(msg.message_id.as_str()) {
                return false;
            }
            // Only a pending send is reconciled, and only against a bubble carrying its instant;
            // with nothing to compare, the bubble stays.
            if !msg.is_optimistic {
                return true;
            }
            let Some(sent_at) = instant(msg.timestamp.as_deref()) else {
                return true;
            };
            !stored.iter().any(|s| {
                s.direction == ChatDirection::User
                    && s.content == msg.content
                    && instant(s.timestamp.as_deref()).is_some_and(|at| at >= sent_at)
            })
        });
        // Kept messages go back where they belong: an unstored arrival and a pending send carry
        // their instant and go before the first newer stored message.
        let mut merged = stored;
        for msg in kept {
            let at = instant(msg.timestamp.as_deref()).and_then(|ts| {
                merged
                    .iter()
                    .position(|m| instant(m.timestamp.as_deref()).is_some_and(|t| t > ts))
            });
            merged.insert(at.unwrap_or(merged.len()), msg);
        }
        self.messages = merged;
        self.seen_ids.clear();
        self.seen_ids
            .extend(self.messages.iter().map(|m| m.message_id.clone()));
    }

    /// Snapshot the composer (text + reply) into the draft store and schedule a debounced persist;
    /// the in-memory mutation is synchronous, so the draft is always current.
    fn capture_draft(&mut self) -> Task<HomeMessage> {
        let text = self.editor_content.text();
        let reply = self.pending_reply.clone();
        self.drafts.set(text, reply);
        self.draft_save
            .trigger(DRAFT_SETTLE_MS)
            .map(|generation| HomeMessage::DraftSaveSettled { generation })
    }

    fn restore_draft(&mut self) {
        let draft = self.drafts.get();
        self.editor_content.set_text(&draft.text);
        self.pending_reply = draft.reply;
    }

    fn drop_draft(&mut self) {
        self.drafts.remove();
        self.drafts.clone().persist_async();
    }

    fn maybe_snap(&self) -> Task<HomeMessage> {
        if self.auto_scroll_enabled {
            iced::widget::operation::snap_to_end(CHAT_SCROLL_ID)
        } else {
            Task::none()
        }
    }

    /// Replace an optimistic placeholder with the confirmed message: swaps in the real
    /// [`DisplayMessage`], marks the canonical ID as seen, clears `sending`, returns
    /// `Some(snap_task)`. `None` when nothing was replaced — a stored copy already on screen is the
    /// same message and is dropped instead.
    #[expect(clippy::too_many_arguments)]
    fn replace_optimistic(
        &mut self,
        optimistic_id: Option<&str>,
        message_id: &str,
        content: &str,
        direction: ChatDirection,
        agent_role: Option<&str>,
        timestamp: Option<&str>,
        reply_reference: Option<ReplyReference>,
    ) -> Option<Task<HomeMessage>> {
        if let Some(opt_id) = optimistic_id {
            if let Some(pos) = self
                .messages
                .iter()
                .position(|m| m.is_optimistic && m.message_id == *opt_id)
            {
                // The canonical copy is already shown: the bubble goes.
                if self.seen_ids.contains(message_id) {
                    self.messages.remove(pos);
                    self.sending = false;
                    return Some(self.maybe_snap());
                }
                // Fall back to the bubble's reference when the confirmed event carries none.
                let reply = reply_reference.or_else(|| self.messages[pos].reply_reference.clone());
                self.messages[pos] = display_message(
                    None,
                    message_id.to_string(),
                    content.to_string(),
                    direction,
                    agent_role.map(std::string::ToString::to_string),
                    timestamp.map(std::string::ToString::to_string),
                    reply,
                    false,
                );
                self.seen_ids.insert(message_id.to_string());
                // The user's own message confirmed: clear `sending` so the button re-enables.
                self.sending = false;
                return Some(self.maybe_snap());
            }
        }
        None
    }

    /// `true` when the ID was already seen (the caller bails). A fresh ID goes into `seen_ids`,
    /// pruned past [`DEDUP_PRUNE_THRESHOLD`] to [`DEDUP_RETAIN`].
    fn try_dedup(&mut self, message_id: &str) -> bool {
        if self.seen_ids.contains(message_id) {
            return true;
        }
        self.seen_ids.insert(message_id.to_string());

        if self.seen_ids.len() > DEDUP_PRUNE_THRESHOLD {
            let retain: HashSet<String> = self
                .messages
                .iter()
                .rev()
                .take(DEDUP_RETAIN)
                .map(|m| m.message_id.clone())
                .collect();
            self.seen_ids.retain(|id| retain.contains(id));
        }
        false
    }

    /// An agent reply clears `typing` and `sending`; the admin's own echo clears `sending` only.
    /// Does nothing outside the conversation's own workspace.
    fn update_sending_state(&mut self, direction: ChatDirection, user_name: &str, workspace: &str) {
        if !Self::is_admin_personal_workspace(workspace) {
            return;
        }
        if !crate::users::is_admin_name(user_name) {
            return;
        }

        self.sending = false;
        if direction == ChatDirection::Agent {
            self.typing = false;
        }
    }

    /// Append a message if it belongs to the conversation — the admin's own chat in their personal
    /// workspace — so what is shown live cannot disagree with a later load. Does nothing when
    /// `user_name` is not the admin or `workspace` is not the conversation's own; call
    /// [`maybe_snap()`](Self::maybe_snap) unconditionally after this.
    #[expect(clippy::too_many_arguments)]
    fn append_message(
        &mut self,
        user_name: &str,
        workspace: &str,
        message_id: String,
        content: String,
        direction: ChatDirection,
        agent_role: Option<String>,
        timestamp: Option<String>,
        reply_reference: Option<ReplyReference>,
    ) {
        if !crate::users::is_admin_name(user_name) {
            return;
        }
        if !Self::is_admin_personal_workspace(workspace) {
            return;
        }

        self.messages.push(display_message(
            None,
            message_id,
            content,
            direction,
            agent_role,
            timestamp,
            reply_reference,
            false,
        ));
    }

    #[expect(clippy::too_many_lines)]
    pub fn view(&self, draining: bool) -> Element<'_, HomeMessage> {
        let chat_area = if self.messages.is_empty() {
            let empty_hint = if self.selected_workspace.is_none() {
                "No workspace selected."
            } else {
                "No messages yet. Type something below to start."
            };
            // A failed read renders in place of the empty hint and stays until a successful one
            // replaces it — a log line is not enough.
            let body: Element<'_, HomeMessage> = if let Some(err) = &self.history_error {
                super::widgets::error_banner(err)
            } else {
                text(empty_hint)
                    .color(theme::TEXT_SECONDARY)
                    .size(theme::TEXT_13)
                    .into()
            };
            container(body)
                .width(Length::Fill)
                .height(Length::Fill)
                .center_x(Length::Fill)
                .center_y(Length::Fill)
                .style(theme::base_container_style)
                .into()
        } else {
            let mut children: Vec<Element<'_, HomeMessage>> = self
                .messages
                .iter()
                .map(|msg| {
                    if msg.direction == ChatDirection::Divider {
                        let label: Element<'_, HomeMessage> = container(
                            text("─ Session cleared ─")
                                .color(theme::TEXT_MUTED)
                                .size(theme::TEXT_12),
                        )
                        .center_x(Length::Fill)
                        .into();

                        let divider_rule = |_: &iced::Theme| rule::Style {
                            color: theme::TEXT_MUTED,
                            radius: 0.0.into(),
                            fill_mode: rule::FillMode::Padded(0),
                            snap: true,
                        };

                        let divider = column![
                            rule::horizontal(1).style(divider_rule),
                            label,
                            rule::horizontal(1).style(divider_rule),
                        ]
                        .spacing(theme::SPACE_4)
                        .padding(theme::PAD_8)
                        .width(Length::Fill);

                        return divider.into();
                    }

                    let is_user = msg.direction == ChatDirection::User;

                    // Two blocks: the attachments above the whole text. Nothing draws a picture
                    // inline, so no text is swallowed.
                    let content: Element<'_, HomeMessage> = super::media_markers::body(
                        &msg.attachments,
                        &msg.md_items,
                        theme::markdown_settings(),
                        HomeMessage::LinkClicked,
                        // Nothing parsed: the raw content stands in.
                        || {
                            super::widgets::selectable_text(&msg.content, theme::TEXT_PRIMARY)
                                .size(theme::TEXT_13)
                                .into()
                        },
                    );

                    let bubble_body: Element<'_, HomeMessage> = if is_user {
                        content
                    } else {
                        let maybe_role = msg
                            .agent_role
                            .as_deref()
                            .map(crate::channels::reply::strip_agent_role_suffix)
                            .and_then(|stripped| stripped.parse::<Role>().ok());
                        if let Some(role) = maybe_role {
                            let (icon_color, _) = theme::role_badge_color_for(&role);
                            let icon = theme::role_icon(&role)
                                .size(theme::TEXT_14)
                                .color(icon_color);
                            let mut icon_row = row![icon]
                                .align_y(Alignment::Center)
                                .spacing(theme::SPACE_6);
                            if let Some(ts) = msg.timestamp.as_deref() {
                                let label = theme::format_relative_time(ts, chrono::Local::now());
                                if !label.is_empty() {
                                    icon_row = icon_row.push(
                                        text(label)
                                            .size(theme::TEXT_11)
                                            .color(theme::TEXT_SECONDARY),
                                    );
                                }
                            }
                            column![icon_row, content].spacing(theme::SPACE_4).into()
                        } else {
                            content
                        }
                    };

                    let bubble = container(bubble_body)
                        .padding(theme::PAD_10)
                        .style(theme::bubble_style(
                            if is_user {
                                theme::BG_ELEVATED
                            } else {
                                theme::BG_SURFACE
                            },
                            Some(theme::TEXT_PRIMARY),
                        ))
                        .width(Length::FillPortion(3));

                    // Quote header for a replied-to message, above the bubble inside the same
                    // context-menu region so a reply stays tied to its target: the glyph and
                    // snippet.
                    let bubble_region: Element<'_, HomeMessage> =
                        if let Some(reply) = &msg.reply_reference {
                            column![reply_lead_row(reply), bubble.width(Length::Fill),]
                                .spacing(theme::SPACE_4)
                                .width(Length::FillPortion(3))
                                .into()
                        } else {
                            bubble.into()
                        };

                    // Per-bubble menu: copy the raw markdown and reply (hidden on optimistic
                    // placeholders). Wrapping only the bubble, not the align_bubble row, keeps the
                    // spacer a fall-through for the outer menu.
                    let mut menu_items = vec![MenuItem::new(
                        "Copy message".into(),
                        HomeMessage::CopyMessage(msg.content.clone()),
                    )];
                    if !msg.is_optimistic {
                        menu_items.push(MenuItem::with_icon(
                            iced_fonts::lucide::advanced_text::reply,
                            "Reply".into(),
                            HomeMessage::ReplyTo {
                                direction: msg.direction,
                                agent_role: msg.agent_role.clone(),
                                content: msg.content.clone(),
                            },
                        ));
                    }
                    let bubble_region: Element<'_, HomeMessage> =
                        mouse_area(bubble_region).on_press(HomeMessage::Noop).into();
                    let bubble: Element<'_, HomeMessage> =
                        ContextMenu::new(bubble_region, menu_items).into();

                    align_bubble(
                        bubble,
                        if is_user {
                            BubbleSide::Left
                        } else {
                            BubbleSide::Right
                        },
                    )
                })
                .collect();

            if self.typing {
                let dots = match self.typing_tick_state {
                    1 => "..",
                    2 => "...",
                    _ => ".",
                };
                let typing_dots = text(dots).size(20).color(theme::TEXT_MUTED);
                let typing_bubble: Element<'_, HomeMessage> = container(typing_dots)
                    .padding(theme::PAD_10)
                    .style(theme::bubble_style(theme::BG_SURFACE, None))
                    .width(Length::FillPortion(3))
                    .into();

                children.push(align_bubble(
                    mouse_area(typing_bubble).on_press(HomeMessage::Noop),
                    BubbleSide::Right,
                ));
            }

            // A failed read must not leave the transcript looking current: the failure stays above
            // the messages until a read succeeds.
            if let Some(err) = &self.history_error {
                children.insert(
                    0,
                    super::widgets::scroll_h_inset(super::widgets::error_banner(err)),
                );
            }

            super::widgets::page_bare(super::widgets::vscroll_tracked(
                Column::with_children(children)
                    .spacing(super::widgets::CHAT_VERTICAL_RHYTHM)
                    .padding([theme::PAD_8, 0.0]),
                Length::Fill,
                Length::Fill,
                CHAT_SCROLL_ID,
                HomeMessage::ScrollChanged,
            ))
        };
        let chat_area = drag_surface(chat_area);

        let voice_status = crate::audio::voice::get_status();
        let recording = matches!(self.voice_message, Some(VoiceMessage::Recording));

        let controls: Vec<Element<'_, HomeMessage>> =
            composer_controls(&voice_status, recording, draining);

        // The composer strip matches the BG_BASE chat pane so the space around the rounded bubble
        // blends with the page; the 8px inset matches the chat scrollable wrapper's.
        let composer: Element<'_, HomeMessage> = super::widgets::chat_composer(
            &self.editor_content,
            HomeMessage::InputChanged,
            HomeMessage::SendMessage,
            "Type a message... (Enter to send, Shift+Enter for newline)",
            super::widgets::ChatComposerOptions {
                sending: self.in_flight() || draining,
                min_height: 44.0,
                max_height: 330.0,
                controls,
                grey_on_empty: self.attachments.is_empty() && !recording,
                send_tooltip: if recording {
                    "stop recording and send"
                } else {
                    "send text message"
                },
                id: Some(CHAT_COMPOSER_ID),
                attachments_on_paste: true,
            },
        );

        // Attachment chips sit above the input bubble only while something is attached; picture
        // tiles are taller, so the row centres on their middle.
        let composer: Element<'_, HomeMessage> = if self.attachments.is_empty() {
            composer
        } else {
            let chips = row(self
                .attachments
                .iter()
                .enumerate()
                .map(|(index, attachment)| {
                    super::attachment::chip(attachment, HomeMessage::RemoveAttachment(index))
                }))
            .spacing(theme::SPACE_6)
            .align_y(Alignment::Center)
            .wrap();
            column![chips, composer].spacing(theme::SPACE_6).into()
        };

        let input_area: Element<'_, HomeMessage> = container(composer)
            .style(theme::base_container_style)
            .padding(
                iced::Padding::from([0.0, theme::PAD_8])
                    .bottom(super::widgets::CHAT_VERTICAL_RHYTHM),
            )
            .width(Length::Fill)
            .into();

        let reply_preview: Element<'_, HomeMessage> = match &self.pending_reply {
            Some(reply) => reply_preview(reply),
            None => Space::new().height(0).into(),
        };

        column![chat_area, reply_preview, input_area,]
            .align_x(Alignment::End)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    pub fn subscription(&self) -> iced::Subscription<HomeMessage> {
        let mut subs = vec![iced::Subscription::run(chat_stream_producer)];

        // Subscribe the typing tick only while the user types, to avoid waking the runtime at 2 Hz
        // when idle.
        if self.typing {
            subs.push(iced::Subscription::run(typing_tick));
        }

        // The focus tick lives only until the composer has taken the keyboard.
        if self.pending_focus {
            subs.push(iced::time::every(FOCUS_TICK).map(|_| HomeMessage::FocusComposerOnce));
        }

        // A running recording's progress — the dot pulses on its own clock, so no tick subscription
        // is needed.
        subs.push(iced::Subscription::run(voice_recording_stream));

        iced::Subscription::batch(subs)
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: HomeMessage) -> Task<HomeMessage> {
        match msg {
            HomeMessage::WorkspaceChanged(ws_name) => {
                self.selected_workspace = Some(ws_name);
                Task::none()
            }
            HomeMessage::InputChanged(action) => match action {
                super::editor_widget::EditorAction::PasteAttachments {
                    attachments,
                    refused,
                } => self.attach(attachments, &refused),
                action => {
                    let changes_text = action.changes_text();
                    super::common::apply_editor_action(
                        &mut self.editor_content,
                        &mut self.undo_stack,
                        action,
                    );
                    if changes_text {
                        self.capture_draft()
                    } else {
                        Task::none()
                    }
                }
            },
            HomeMessage::Attach {
                attachments,
                refused,
            } => self.attach(attachments, &refused),
            HomeMessage::PickAttachments => {
                Task::perform(pick_attachment_files(), HomeMessage::AttachmentsPicked)
            }
            HomeMessage::AttachmentsPicked(result) => {
                self.arm_composer_focus();
                match result {
                    Ok(Some(paths)) => {
                        let (attachments, refused) = super::attachment::intake(paths);
                        self.attach(attachments, &refused)
                    }
                    Ok(None) => Task::none(),
                    Err(error) => Task::done(HomeMessage::Toast(ToastMessage::Error(error))),
                }
            }
            HomeMessage::RemoveAttachment(index) => {
                if index < self.attachments.len() {
                    self.attachments.remove(index);
                }
                Task::none()
            }
            HomeMessage::FocusComposerOnce => {
                if !self.pending_focus {
                    return Task::none();
                }
                self.pending_focus = false;
                iced::widget::operation::focus(CHAT_COMPOSER_ID)
            }
            HomeMessage::SendMessage => self.send_message(),
            HomeMessage::Staged {
                generation,
                voice,
                text,
                attachments,
                result,
            } => {
                if generation != self.sending_gen {
                    // A send cleared while its copy ran: nothing will deliver it, so the staged
                    // copy and its files go back.
                    if let Ok(staged) = &result {
                        discard_staged(staged.dirs.clone());
                    }
                    self.restore_attachments(attachments);
                    return Task::none();
                }
                match result {
                    Ok(staged) => self.deliver(voice.as_deref(), &text, staged, attachments),
                    Err(error) => {
                        // Nothing of this send reached the transcript, so there is no bubble to
                        // remove — and a dictated part it carried is gone with it.
                        self.send_failed(
                            &text,
                            attachments,
                            None,
                            voice.is_some(),
                            HomeMessage::Toast(ToastMessage::Warning(error)),
                        )
                    }
                }
            }
            HomeMessage::Delivered {
                generation,
                text,
                attachments,
                optimistic_id,
                has_voice,
                result,
            } => {
                if generation != self.sending_gen {
                    return Task::none();
                }
                match result {
                    Ok(()) => {
                        self.pending_reply = None;
                        Task::none()
                    }
                    Err(error) => {
                        tracing::error!(%error, "Home: failed to send message");
                        self.send_failed(
                            &text,
                            attachments,
                            optimistic_id.as_deref(),
                            has_voice,
                            Self::send_refused_toast(),
                        )
                    }
                }
            }
            HomeMessage::HistoryLoaded {
                entries,
                generation,
            } => {
                // A superseded load belongs to a transcript the page has left.
                if generation != self.history_gen {
                    return Task::none();
                }
                self.history_error = None;
                self.replace_stored_history(entries);
                Task::batch([self.maybe_snap(), onboarding_kickoff_task()])
            }
            HomeMessage::HistoryLoadError { generation, error } => {
                tracing::warn!(error = %error, "Home: failed to load chat history");
                // A superseded load's failure must not paint itself over the current transcript.
                if generation == self.history_gen {
                    self.history_error = Some(error);
                }
                Task::none()
            }
            HomeMessage::ClearChat => {
                self.messages.clear();
                self.seen_ids.clear();
                self.sending = false;
                // A voice message the cleared chat waited for goes with it, as does a capturing
                // one.
                if let Some(VoiceMessage::Recording) = std::mem::take(&mut self.voice_message) {
                    crate::audio::voice::send_command(
                        crate::audio::voice::VoiceCommand::StopRecordingDiscard,
                    );
                }
                // A copy staged for the cleared conversation must not deliver into the fresh one.
                self.sending_gen = self.sending_gen.wrapping_add(1);
                self.typing = false;
                self.typing_tick_state = 0;
                self.pending_reply = None;
                self.history_error = None;
                // A load in flight describes the dropped transcript: superseding it keeps it from
                // landing in front of the reload.
                self.history_gen = self.history_gen.wrapping_add(1);
                // A deliberate clear shows the reset conversation from its bottom.
                self.auto_scroll_enabled = true;
                let draft = self.capture_draft();
                let sender = crate::users::ADMIN_USER_NAME.to_string();
                let clear_task = Task::perform(
                    async move {
                        // Clear the session the admin actually talks to — the same resolution as
                        // routing and the chat /clear command: the workspace comes from the admin's
                        // DB record, never the GUI picker.
                        let (effective_role, ws) =
                            crate::users::resolve_session_target(&sender).await;
                        // Fail-closed: a failed abandon aborts the clear, so no divider is
                        // inserted.
                        if let Err(e) = crate::session::clear_session(
                            &sender,
                            effective_role.as_str(),
                            &ws.name,
                        )
                        .await
                        {
                            tracing::warn!(
                                user = %sender,
                                error = %e,
                                "Home: clear failed — session kept"
                            );
                            return Err(e.to_string());
                        }
                        let store = crate::channels::chat_history::store();
                        match store.insert_divider(&sender, &ws.name).await {
                            Ok(()) => Ok(()),
                            Err(e) => {
                                tracing::warn!(
                                    user = %sender,
                                    workspace = %ws.name,
                                    error = %e,
                                    "Home: failed to insert chat divider"
                                );
                                Err(e.to_string())
                            }
                        }
                    },
                    |result| match result {
                        Ok(()) => HomeMessage::ChatCleared,
                        Err(e) => HomeMessage::ChatClearError(e),
                    },
                );
                Task::batch([draft, clear_task])
            }
            HomeMessage::ChatCleared => {
                // ClearChat already emptied the list and this reloads; drop any pending reply.
                self.pending_reply = None;
                let toast = Task::done(HomeMessage::Toast(ToastMessage::SuccessMsg(
                    "Session cleared".to_string(),
                )));
                Task::batch([self.refresh_history(), toast])
            }
            HomeMessage::CopyMessage(content) => {
                // Raw markdown copy — no toast, matching the editor's copy-path context menu.
                iced::clipboard::write(content)
            }
            HomeMessage::ReplyTo {
                direction,
                agent_role,
                content,
            } => {
                self.pending_reply = Some(reply_reference_for(
                    direction,
                    agent_role.as_deref(),
                    &content,
                ));
                let draft = self.capture_draft();
                // Refocus the composer so the reply can be typed at once; the field takes the
                // text-selection shortcuts with the keyboard.
                super::selectable::deactivate();
                Task::batch([
                    iced::widget::operation::focus::<HomeMessage>(CHAT_COMPOSER_ID),
                    draft,
                ])
            }
            HomeMessage::CancelReply => {
                self.pending_reply = None;
                self.capture_draft()
            }
            HomeMessage::DraftSaveSettled { generation } => {
                if self.draft_save.should_process(generation) {
                    self.drafts.clone().persist_async();
                }
                Task::none()
            }
            HomeMessage::ChatClearError(e) => {
                Task::done(HomeMessage::Toast(ToastMessage::Error(e)))
            }
            HomeMessage::ChatEvent(event) => match event {
                crate::ChatEvent::Message {
                    message_id,
                    user_name,
                    content,
                    direction,
                    timestamp,
                    channel: _,
                    agent_role,
                    workspace,
                    optimistic_id,
                    reply_reference,
                    ..
                } => {
                    if let Some(task) = self.replace_optimistic(
                        optimistic_id.as_deref(),
                        &message_id,
                        &content,
                        direction,
                        agent_role.as_deref(),
                        Some(timestamp.as_str()),
                        reply_reference.clone(),
                    ) {
                        return task;
                    }

                    // Sending/typing is cleared before the dedup: a confirmation a load already
                    // brought in is dropped below and must still free the composer.
                    self.update_sending_state(direction, &user_name, &workspace);

                    if self.try_dedup(&message_id) {
                        return Task::none();
                    }

                    self.append_message(
                        &user_name,
                        &workspace,
                        message_id,
                        content,
                        direction,
                        agent_role,
                        Some(timestamp),
                        reply_reference,
                    );

                    self.maybe_snap()
                }
                crate::ChatEvent::Typing {
                    user_name,
                    is_typing,
                    workspace,
                } => {
                    // Only the admin, in the conversation's own workspace, shows a typing
                    // indicator.
                    if crate::users::is_admin_name(&user_name)
                        && Self::is_admin_personal_workspace(&workspace)
                    {
                        self.typing = is_typing;
                        if is_typing {
                            self.typing_tick_state = 0;
                        }
                    }
                    Task::none()
                }
            },
            HomeMessage::StreamLagged => {
                // Resync through the one load path; clearing `sending` is the safety net for a
                // response the lag swallowed.
                self.sending = false;
                self.refresh_history()
            }
            HomeMessage::ScrollChanged(viewport) => {
                // The fit check must stay first: `relative_offset` divides by the height
                // difference, so a fitting transcript reads as not-pinned (exact fit is 0/0).
                self.auto_scroll_enabled = viewport.content_bounds().height
                    <= viewport.bounds().height
                    || viewport.relative_offset().y >= 0.99;
                Task::none()
            }
            HomeMessage::Toast(_) => {
                // Nothing to schedule: a toast carries no page state.
                Task::none()
            }
            HomeMessage::LinkClicked(url) => {
                if let Some(target) = super::media_markers::file_link_target(&url) {
                    let target = target.to_string();
                    let workspace = HomeState::conversation_workspace_path();
                    Task::perform(
                        async move {
                            super::media_markers::reveal_file_marker(&target, Some(&workspace))
                        },
                        HomeMessage::FileRevealed,
                    )
                } else {
                    super::open_url(&url);
                    Task::none()
                }
            }
            HomeMessage::FileRevealed(result) => match result {
                Ok(()) => Task::none(),
                Err(error) => Task::done(HomeMessage::Toast(ToastMessage::Error(error))),
            },
            HomeMessage::TypingTick => {
                if self.typing {
                    self.typing_tick_state = (self.typing_tick_state + 1) % 3;
                }
                Task::none()
            }
            HomeMessage::SendingTimeout(generation) => {
                if generation == self.sending_gen && self.sending {
                    self.sending = false;
                }
                Task::none()
            }
            HomeMessage::StartVoiceRecording => {
                // A window the composer already owns belongs to a running recording, so this press
                // adds nothing.
                if self.voice_message.is_some() {
                    return Task::none();
                }
                // Best-effort pre-flight check from the pipeline (the single source for the
                // blocked-state mapping); the pipeline stays the authoritative guard.
                if let Some(msg) = crate::audio::voice::recording_blocked_reason() {
                    return Task::done(HomeMessage::Toast(ToastMessage::Warning(msg.to_string())));
                }
                // The recording's message owns the field from here: a press commits it, the
                // pipeline's outcome resolves it.
                if !crate::audio::voice::send_command(
                    crate::audio::voice::VoiceCommand::StartRecording,
                ) {
                    return Task::none();
                }
                self.voice_message = Some(VoiceMessage::Recording);
                Task::none()
            }
            HomeMessage::StopVoiceRecordingDiscard => {
                // Only a still-capturing recording can be discarded: dropping audio after the
                // commit would strand that message.
                if !matches!(self.voice_message, Some(VoiceMessage::Recording)) {
                    return Task::none();
                }
                // The composer drops its own message window, so nothing waits for this recording —
                // and this control goes with the window.
                self.voice_message = None;
                crate::audio::voice::send_command(
                    crate::audio::voice::VoiceCommand::StopRecordingDiscard,
                );
                Task::none()
            }
            HomeMessage::VoiceRecording(event) => self.voice_recording(event),
            HomeMessage::OnboardingKickoffDone | HomeMessage::DragWindow | HomeMessage::Noop => {
                Task::none()
            }
        }
    }

    /// Send button or Enter. While a recording owns the field, the press belongs to its message.
    fn send_message(&mut self) -> Task<HomeMessage> {
        if self.voice_message.is_some() {
            return self.send_voice_message();
        }
        let (text, attachments) = match self.take_composer_content(false) {
            Ok(taken) => taken,
            Err(task) => return task,
        };
        self.send_taken(None, text, attachments)
    }

    /// A press while a recording owns the field: commit what it holds and stop the recording, so
    /// its transcript joins that message. A press after the commit does nothing.
    fn send_voice_message(&mut self) -> Task<HomeMessage> {
        if matches!(self.voice_message, Some(VoiceMessage::Committed { .. })) {
            return Task::none();
        }
        if let Err(refusal) = self.commit_voice_content() {
            return refusal;
        }
        if crate::audio::voice::send_command(crate::audio::voice::VoiceCommand::StopRecordingSend) {
            return Task::none();
        }
        // Nothing took the stop, so no transcript will join the message: give the field back.
        if let Some(VoiceMessage::Committed { text, attachments }) = self.voice_message.take() {
            return self.send_failed(&text, attachments, None, true, Self::send_refused_toast());
        }
        Task::none()
    }

    /// Commit the field to the recording's message: its content leaves the composer and waits for
    /// the transcript. Idempotent, so the recording's own stop after a press finds it done.
    fn commit_voice_content(&mut self) -> Result<(), Task<HomeMessage>> {
        if !matches!(self.voice_message, Some(VoiceMessage::Recording)) {
            return Ok(());
        }
        let (text, attachments) = self.take_composer_content(true)?;
        self.voice_message = Some(VoiceMessage::Committed { text, attachments });
        Ok(())
    }

    /// Take the composer's content for a send: validate it and empty the field. `has_voice` says
    /// the send carries a dictated part, content on its own.
    fn take_composer_content(
        &mut self,
        has_voice: bool,
    ) -> Result<(String, Vec<super::attachment::Attachment>), Task<HomeMessage>> {
        let text = self.editor_content.text();
        let trimmed = super::common::send_guard(
            &text,
            self.in_flight(),
            // Attachments alone are a message, and so is a recording; the length limit applies to
            // the typed text only.
            super::common::SendRules::Chat {
                has_content: has_voice || !self.attachments.is_empty(),
            },
            |count| {
                Task::done(HomeMessage::Toast(ToastMessage::Warning(format!(
                    "Message too long: {count} characters (maximum {MAX_INPUT_CHARS}). Please shorten your message and try again."
                ))))
            },
        )?;

        if self.selected_workspace.is_none() {
            tracing::warn!("Home: attempted to send message without a workspace selected");
            return Err(Task::none());
        }

        // A command is read from the message's first character, and attachment markers lead the
        // text; a dictated part needs no guard, as the spoken marker opens the message.
        if trimmed.starts_with('/') && !self.attachments.is_empty() {
            return Err(Task::done(HomeMessage::Toast(ToastMessage::Warning(
                "A command cannot carry attachments. Send them in a message of their own."
                    .to_string(),
            ))));
        }

        // The send owns its text and files from here: a failed copy cannot lose what is typed while
        // it runs.
        self.editor_content.clear();
        self.undo_stack.clear();
        self.drop_draft();
        Ok((trimmed.to_string(), std::mem::take(&mut self.attachments)))
    }

    /// Stage a taken send's attachments and hand the message to the pipeline. Staging copies up to
    /// the file cap, so it runs as a task and the send continues in [`HomeMessage::Staged`].
    fn send_taken(
        &mut self,
        voice: Option<String>,
        text: String,
        attachments: Vec<super::attachment::Attachment>,
    ) -> Task<HomeMessage> {
        // The send is in flight: the composer stays locked through the copy until the message is
        // acknowledged.
        self.sending = true;
        if attachments.is_empty() {
            return self.deliver(
                voice.as_deref(),
                &text,
                super::attachment::Staged::default(),
                attachments,
            );
        }

        // Up to the attachment cap is copied here, off the update thread so the window keeps
        // painting. The timeout guard covers the copy and names this send.
        let timeout = self.sending_timeout_task();
        let generation = self.sending_gen;
        let staging = attachments.clone();
        Task::batch([
            timeout,
            Task::perform(
                async move { super::attachment::stage(&staging).await },
                move |result| HomeMessage::Staged {
                    generation,
                    voice,
                    text,
                    attachments,
                    result,
                },
            ),
        ])
    }

    /// Whether a send is in flight: an ordinary one, or a voice message awaiting its transcript. A
    /// voice send puts nothing on the wire, so the committed message locks the composer instead,
    /// with no timeout — transcribing may take as long as the recording did.
    fn in_flight(&self) -> bool {
        self.sending || matches!(self.voice_message, Some(VoiceMessage::Committed { .. }))
    }

    fn restore_attachments(&mut self, mut attachments: Vec<super::attachment::Attachment>) {
        attachments.append(&mut self.attachments);
        self.attachments = attachments;
    }

    /// Give a send that never reached the pipeline back: the attachments, the typed text when
    /// nothing was typed since (as a draft too), and no bubble left.
    fn restore_send(
        &mut self,
        text: &str,
        attachments: Vec<super::attachment::Attachment>,
        optimistic_id: Option<&str>,
    ) -> Task<HomeMessage> {
        self.sending = false;
        self.restore_attachments(attachments);
        if let Some(id) = optimistic_id {
            self.messages
                .retain(|message| !(message.is_optimistic && message.message_id == id));
        }
        if !self.editor_content.text().is_empty() {
            return Task::none();
        }
        self.editor_content.set_text(text);
        self.capture_draft()
    }

    fn attach(
        &mut self,
        attachments: Vec<super::attachment::Attachment>,
        refused: &[String],
    ) -> Task<HomeMessage> {
        self.attachments.extend(attachments);
        refused_toast(refused)
    }

    /// Hand a validated message to the pipeline: its content (see [`compose_content`]), an
    /// optimistic bubble, and the pending reply cleared once queued. The composer was cleared when
    /// the send started, so a send that is not queued gives text and files back
    /// ([`Self::restore_send`]) — the dictated part cannot come back, and its loss is reported.
    fn deliver(
        &mut self,
        voice: Option<&str>,
        trimmed: &str,
        staged: super::attachment::Staged,
        attachments: Vec<super::attachment::Attachment>,
    ) -> Task<HomeMessage> {
        let sender = crate::users::ADMIN_USER_NAME.to_string();

        let super::attachment::Staged { dirs, markers } = staged;
        let content = compose_content(voice, &markers, trimmed);

        // An optimistic ID lets the page show the user's message at once. A command is read only
        // when it leads the message and is NOT optimistically shown: the control plane answers it
        // before the GUI broadcast, so the confirmation never arrives.
        let is_command = voice.is_none() && markers.is_empty() && trimmed.starts_with('/');
        let optimistic_id = if is_command {
            None
        } else {
            Some(crate::generate_id())
        };

        // Push the optimistic message so the user sees it without the round-trip; the pending reply
        // attaches to the bubble so the quote header renders live.
        if let Some(ref opt_id) = optimistic_id {
            let reply = self.pending_reply.clone();
            // Carries the instant it was sent, which the load reconciles against the stored copy.
            self.messages.push(display_message(
                None,
                opt_id.clone(),
                content.clone(),
                ChatDirection::User,
                None,
                Some(crate::db::now()),
                reply,
                true,
            ));
        }

        // Capture the pending reply for the confirmed message — a command (no bubble) still carries
        // it to the ChatEvent. Cleared only after the send is queued.
        let reply = self.pending_reply.clone();

        let mut msg = crate::channels::ChannelMessage::new(sender.clone(), "gui", content);
        msg.reply_target = sender;
        msg.workspace = self.selected_workspace.clone().unwrap_or_default();
        msg.attachment_dirs = dirs;
        msg.optimistic_id.clone_from(&optimistic_id);
        msg.reply_reference = reply;
        msg.dictated = voice.is_some();

        let Some(tx) = crate::GUI_MESSAGE_TX.get().cloned() else {
            tracing::error!("Home: GUI_MESSAGE_TX not initialized");
            discard_staged(msg.attachment_dirs);
            return self.send_failed(
                trimmed,
                attachments,
                msg.optimistic_id.as_deref(),
                voice.is_some(),
                Self::send_refused_toast(),
            );
        };
        let timeout = self.sending_timeout_task();
        let generation = self.sending_gen;
        let send_text = trimmed.to_string();
        let send_attachments = attachments;
        let send_optimistic = optimistic_id;
        let has_voice = voice.is_some();
        // Durably accept the message before it enters the in-memory pipeline channel: a stop
        // between the two keeps the row for the next boot's replay. A send that never reaches the
        // pipeline gives its staged copy back and the composer what it cleared.
        let accepted = Task::perform(
            async move {
                let dirs = msg.attachment_dirs.clone();
                let mut msg = msg;
                if let Err(err) = crate::channels::inbound::accept(&mut msg).await {
                    tracing::warn!(%err, "Home: could not record an accepted message");
                    discard_staged(dirs);
                    return Err(format!("could not record the message: {err}"));
                }
                let inbound_id = msg.inbound_id.clone();
                if let Err(error) = tx.send(msg) {
                    tracing::error!("Home: failed to send message via GUI_MESSAGE_TX: {error}");
                    if let Some(id) = inbound_id.as_deref()
                        && let Err(err) = crate::channels::inbound::remove(id).await
                    {
                        tracing::warn!(
                            id,
                            %err,
                            "Home: could not drop an unsent message's acceptance record"
                        );
                    }
                    discard_staged(dirs);
                    return Err(format!("failed to send message: {error}"));
                }
                Ok(())
            },
            move |result| HomeMessage::Delivered {
                generation,
                text: send_text.clone(),
                attachments: send_attachments.clone(),
                optimistic_id: send_optimistic.clone(),
                has_voice,
                result,
            },
        );
        Task::batch([timeout, self.maybe_snap(), accepted])
    }

    /// Give a send that could not go out back to the composer, report `why`, and the lost dictated
    /// part.
    fn send_failed(
        &mut self,
        text: &str,
        attachments: Vec<super::attachment::Attachment>,
        optimistic_id: Option<&str>,
        has_voice: bool,
        why: HomeMessage,
    ) -> Task<HomeMessage> {
        let restored = self.restore_send(text, attachments, optimistic_id);
        let lost = if has_voice {
            self.voice_notice(VoiceNotice::Failed(
                crate::audio::voice::VOICE_UNSENT_NOTICE,
            ))
        } else {
            Task::none()
        };
        Task::batch([restored, Task::done(why), lost])
    }

    fn send_refused_toast() -> HomeMessage {
        HomeMessage::Toast(ToastMessage::Error(
            "The message could not be sent. Try again.".to_string(),
        ))
    }

    /// Report a recording's outcome, at most one of its class per
    /// [`crate::audio::voice::NOTICE_INTERVAL`]: a rapid repeat cannot become a stream, and a
    /// discard cannot silence a failure.
    fn voice_notice(&mut self, notice: VoiceNotice) -> Task<HomeMessage> {
        let (at, message) = match notice {
            VoiceNotice::Discarded(message) => (&mut self.voice_notice_at, message),
            VoiceNotice::Failed(message) => (&mut self.voice_error_at, message),
        };
        if at.is_some_and(|last| last.elapsed() < crate::audio::voice::NOTICE_INTERVAL) {
            return Task::none();
        }
        *at = Some(std::time::Instant::now());
        Task::future(crate::audio::voice::broadcast_notice(message)).discard()
    }

    /// Take in a recording's progress. Every outcome resolves the message it owns: the transcript
    /// completes it, a silent recording leaves the field's content, a lost one gives the field
    /// back.
    fn voice_recording(&mut self, event: RecordingEvent) -> Task<HomeMessage> {
        match event {
            // A recording began. One message at a time: a window still committed to an earlier
            // recording cannot take a second transcript, so this one is dropped.
            RecordingEvent::Started => {
                if matches!(self.voice_message, Some(VoiceMessage::Committed { .. })) {
                    crate::audio::voice::send_command(
                        crate::audio::voice::VoiceCommand::StopRecordingDiscard,
                    );
                } else if self.voice_message.is_none() {
                    self.voice_message = Some(VoiceMessage::Recording);
                }
                Task::none()
            }
            // A stopped recording: a press may already have committed the field, and the cap and
            // the wake word's silence stop one no press did. A refused commit keeps the field.
            RecordingEvent::Stopped => match self.commit_voice_content() {
                Ok(()) => Task::none(),
                Err(refusal) => refusal,
            },
            RecordingEvent::Transcript(transcript) => match self.voice_message.take() {
                Some(VoiceMessage::Committed { text, attachments }) => {
                    self.send_taken(Some(transcript), text, attachments)
                }
                Some(VoiceMessage::Recording) => self.voice_notice(VoiceNotice::Failed(
                    crate::audio::voice::VOICE_UNSENT_NOTICE,
                )),
                None => Task::none(),
            },
            // The recording caught nothing: the field's content, if any, goes out as an ordinary
            // message; an empty one is told the recording was discarded.
            RecordingEvent::NoSpeech => {
                self.send_without_words(Some(crate::audio::voice::NO_SPEECH_NOTICE))
            }
            RecordingEvent::Failed(notice) => match self.voice_message.take() {
                Some(VoiceMessage::Committed { text, attachments }) => {
                    let restored = self.restore_send(&text, attachments, None);
                    Task::batch([restored, self.voice_notice(VoiceNotice::Failed(notice))])
                }
                // Never committed: only the recording is lost, and the notice names why.
                Some(VoiceMessage::Recording) => self.voice_notice(VoiceNotice::Failed(notice)),
                None => Task::none(),
            },
            // A start that did not take: the window closes and a press-committed message can never
            // get a transcript, so the field's content goes out.
            RecordingEvent::NotStarted => self.send_without_words(None),
        }
    }

    /// Resolve a recording that brought no words: what the press committed goes out as an ordinary
    /// message, an empty one reported as discarded when `discard` names the notice.
    fn send_without_words(&mut self, discard: Option<&'static str>) -> Task<HomeMessage> {
        match self.voice_message.take() {
            Some(VoiceMessage::Committed { text, attachments })
                if !text.is_empty() || !attachments.is_empty() =>
            {
                self.send_taken(None, text, attachments)
            }
            Some(VoiceMessage::Committed { .. }) => match discard {
                Some(notice) => self.voice_notice(VoiceNotice::Discarded(notice)),
                None => Task::none(),
            },
            Some(VoiceMessage::Recording) | None => Task::none(),
        }
    }

    /// Arm the 30-second `SendingTimeout` guard: auto-clear `sending` if it stays true, the
    /// generation stopping a stale timeout from clearing a new send.
    fn sending_timeout_task(&mut self) -> Task<HomeMessage> {
        self.sending_gen = self.sending_gen.wrapping_add(1);
        let generation = self.sending_gen;
        Task::perform(
            async move {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                HomeMessage::SendingTimeout(generation)
            },
            |msg| msg,
        )
    }
}

/// Stream producer for chat events from CHAT_BROADCAST.
fn chat_stream_producer() -> impl futures_util::Stream<Item = HomeMessage> {
    super::common::broadcast_stream_producer(16, &crate::CHAT_BROADCAST, |output, item| {
        let msg = match item {
            Some(event) => HomeMessage::ChatEvent(event),
            None => HomeMessage::StreamLagged,
        };
        Box::pin(async move {
            let _ = output.send(msg).await;
        })
    })
}

/// Stream producer for a recording's progress: the composer commits the field as it stops.
fn voice_recording_stream() -> impl futures_util::Stream<Item = HomeMessage> {
    super::common::broadcast_stream_producer(16, &crate::audio::voice::RECORDING, |output, item| {
        Box::pin(async move {
            if let Some(event) = item {
                let _ = output.send(HomeMessage::VoiceRecording(event)).await;
            }
        })
    })
}

fn typing_tick() -> impl futures_util::Stream<Item = HomeMessage> {
    iced::stream::channel(
        1,
        move |mut output: iced::futures::channel::mpsc::Sender<HomeMessage>| async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                if output.send(HomeMessage::TypingTick).await.is_err() {
                    break;
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::super::editor_widget::{EditorAction, EditorBuffer};
    use super::super::highlight::HighlightLanguage;
    use super::*;

    #[test]
    fn a_sent_message_orders_its_dictated_part_first() {
        let spoken = "🔊✍️ spoken";
        assert_eq!(compose_content(Some(spoken), "", ""), spoken);
        let ordered = "🔊✍️ spoken\n\n[IMAGE:/a.png]\n\ntyped";
        assert_eq!(
            compose_content(Some(spoken), "[IMAGE:/a.png]", "typed"),
            ordered
        );
        assert_eq!(
            compose_content(None, "[IMAGE:/a.png]", "typed"),
            "[IMAGE:/a.png]\n\ntyped"
        );
    }

    fn make_home_state(workspace: &str) -> HomeState {
        let mut state = HomeState::new();
        // Hermetic draft store bound to a throwaway temp dir so tests never touch the real draft
        // file.
        state.drafts = hermetic_draft_store();
        state.selected_workspace = Some(workspace.to_string());
        state
    }

    fn stored_entry(id: i64, message_id: &str, content: &str) -> ChatHistoryEntry {
        ChatHistoryEntry {
            id,
            message_id: message_id.to_string(),
            content: content.to_string(),
            direction: ChatDirection::User,
            agent_role: None,
            timestamp: None,
            reply_reference: None,
        }
    }

    fn timestamped_entry(
        id: i64,
        message_id: &str,
        content: &str,
        timestamp: &str,
    ) -> ChatHistoryEntry {
        let mut entry = stored_entry(id, message_id, content);
        entry.timestamp = Some(timestamp.to_string());
        entry
    }

    /// A draft store on a unique throwaway file in one shared test temp dir.
    fn hermetic_draft_store() -> Arc<crate::channels::chat_draft::DraftStore> {
        static DIR: std::sync::LazyLock<tempfile::TempDir> =
            std::sync::LazyLock::new(|| tempfile::tempdir().unwrap());
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::channels::chat_draft::DraftStore::at(Some(
            DIR.path().join(format!("draft-{n}.json")),
        ))
    }

    #[test]
    fn the_chat_has_one_draft_and_a_workspace_switch_leaves_it_alone() {
        let mut state = make_home_state("ws1");
        let _ = state.update(HomeMessage::InputChanged(EditorAction::Insert('h')));
        assert_eq!(state.drafts.get().text, "h");

        for picker in ["ws2", "ws1"] {
            let _ = state.update(HomeMessage::WorkspaceChanged(picker.to_string()));
            assert_eq!(state.editor_content.text(), "h", "case {picker}: text kept");
            assert_eq!(state.drafts.get().text, "h", "case {picker}: one draft");
        }
    }

    #[test]
    fn failed_reads_stay_set_until_a_successful_load() {
        let mut state = HomeState::new();
        let g = state.history_gen;
        let error = |error: &str, generation: u64| HomeMessage::HistoryLoadError {
            generation,
            error: error.to_string(),
        };
        let loaded = |entries: Vec<ChatHistoryEntry>, generation: u64| HomeMessage::HistoryLoaded {
            entries,
            generation,
        };

        let _ = state.update(error("db down", g));
        assert_eq!(state.history_error.as_deref(), Some("db down"));
        let _ = state.update(error("stale", g.wrapping_sub(1)));
        assert_eq!(state.history_error.as_deref(), Some("db down"));

        let _ = state.update(loaded(Vec::new(), g.wrapping_sub(1)));
        assert_eq!(state.history_error.as_deref(), Some("db down"));
        assert!(
            state.messages.is_empty(),
            "a superseded load replaces nothing"
        );

        let _ = state.update(loaded(Vec::new(), g));
        assert!(state.history_error.is_none());

        let _ = state.update(error("db down", g));
        assert!(state.history_error.is_some());
        let in_flight = state.history_gen;
        let _ = state.update(HomeMessage::ClearChat);
        assert!(state.history_error.is_none());
        let _ = state.update(loaded(vec![stored_entry(1, "old-1", "old")], in_flight));
        assert!(state.messages.is_empty(), "a pre-clear load lands nowhere");
    }

    fn make_msg(
        message_id: &str,
        content: &str,
        direction: ChatDirection,
        agent_role: Option<&str>,
        is_optimistic: bool,
    ) -> DisplayMessage {
        DisplayMessage {
            id: None,
            message_id: message_id.to_string(),
            content: content.to_string(),
            direction,
            agent_role: agent_role.map(String::from),
            timestamp: None,
            reply_reference: None,
            md_items: Vec::new(),
            attachments: Vec::new(),
            is_optimistic,
        }
    }

    /// A message the page keeps but the store does not: a live arrival or a pending send, with its
    /// own instant and id.
    fn seed_msg(
        message_id: &str,
        content: &str,
        direction: ChatDirection,
        timestamp: Option<&str>,
        is_optimistic: bool,
        db_id: Option<i64>,
    ) -> DisplayMessage {
        let mut message = make_msg(message_id, content, direction, None, is_optimistic);
        message.timestamp = timestamp.map(str::to_string);
        message.id = db_id;
        message
    }

    fn bubble(id: &str, content: &str) -> DisplayMessage {
        make_msg(id, content, ChatDirection::User, None, true)
    }

    fn live(id: &str, content: &str, direction: ChatDirection) -> DisplayMessage {
        make_msg(id, content, direction, None, false)
    }

    #[test]
    fn append_message_takes_only_the_conversations_own_messages() {
        let admin = crate::users::ADMIN_USER_NAME;
        // (case, (user, workspace or `None` for the conversation's own, direction, agent role),
        // what the page holds afterwards)
        let cases = [
            (
                "the admin's own message is appended",
                (admin, None, ChatDirection::User, None),
                Some(("msg-1", "Hello!", None)),
            ),
            (
                "another user's message is filtered out",
                ("bob", Some("ws1"), ChatDirection::User, None),
                None,
            ),
            (
                "a managed workspace's message is never the conversation's",
                (admin, Some("ws2"), ChatDirection::User, None),
                None,
            ),
            (
                "an agent response carries its role",
                (admin, None, ChatDirection::Agent, Some("engineer")),
                Some(("msg-agent", "Agent answer", Some("engineer"))),
            ),
        ];
        for (name, setup, expected) in cases {
            let (user, workspace, direction, role) = setup;
            let mut state = make_home_state("ws1");
            let workspace = workspace.map_or_else(
                || crate::users::personal_workspace_name(admin),
                str::to_string,
            );
            let (id, content) = expected.map_or(("msg-1", "Hello!"), |(id, text, _)| (id, text));
            state.append_message(
                user,
                &workspace,
                id.to_string(),
                content.to_string(),
                direction,
                role.map(str::to_string),
                None,
                None,
            );
            assert_eq!(
                state.messages.len(),
                usize::from(expected.is_some()),
                "case {name}: appended"
            );
            if let (Some(message), Some((id, text, role))) = (state.messages.first(), expected) {
                assert_eq!(message.message_id, id, "case {name}: id");
                assert_eq!(message.content, text, "case {name}: content");
                assert_eq!(message.direction, direction, "case {name}: direction");
                assert_eq!(message.agent_role.as_deref(), role, "case {name}: role");
            }
        }
    }

    #[test]
    fn live_work_follows_the_conversation_not_the_selection() {
        let personal = HomeState::conversation_workspace();
        let message = |workspace: &str, id: &str| {
            HomeMessage::ChatEvent(crate::ChatEvent::Message {
                message_id: id.to_string(),
                user_name: crate::users::ADMIN_USER_NAME.to_string(),
                content: format!("from {workspace}"),
                direction: ChatDirection::Agent,
                timestamp: crate::db::now(),
                channel: "gui".to_string(),
                agent_role: Some("assistant".to_string()),
                workspace: workspace.to_string(),
                optimistic_id: None,
                reply_reference: None,
            })
        };
        let typing = |workspace: &str| {
            HomeMessage::ChatEvent(crate::ChatEvent::Typing {
                user_name: crate::users::ADMIN_USER_NAME.to_string(),
                is_typing: true,
                workspace: workspace.to_string(),
            })
        };

        // The project the picker selects is where the work that follows runs — not where the
        // conversation's live traffic lands.
        let mut state = make_home_state("ws1");
        state.sending = true;
        let _ = state.update(message("ws1", "project-1"));
        let _ = state.update(typing("ws1"));
        assert!(state.messages.is_empty(), "a project's message is filtered");
        assert!(!state.typing && state.sending, "nor is its typing cue");
        let _ = state.update(message(&personal, "own-1"));
        let _ = state.update(typing(&personal));
        assert_eq!(state.messages[0].message_id, "own-1");
        assert!(state.typing, "the conversation's own typing cue is shown");
        assert!(!state.sending, "its own live traffic clears the send");
    }

    fn stored(id: &str, content: &str, db_id: i64) -> DisplayMessage {
        seed_msg(id, content, ChatDirection::User, None, false, Some(db_id))
    }

    fn unstored(id: &str, content: &str, at: &str) -> DisplayMessage {
        seed_msg(id, content, ChatDirection::Agent, Some(at), false, None)
    }

    fn pending(id: &str, content: &str, at: &str) -> DisplayMessage {
        seed_msg(id, content, ChatDirection::User, Some(at), true, None)
    }

    struct ReloadCase {
        name: &'static str,
        on_screen: Vec<DisplayMessage>,
        seen: &'static [&'static str],
        stored: &'static [(i64, &'static str, &'static str, Option<&'static str>)],
        page: &'static [(&'static str, &'static str)],
        stored_ids: Option<&'static [Option<i64>]>,
        optimistic: Option<&'static [bool]>,
    }
    #[test]
    fn a_reload_reconciles_the_stored_history_with_what_is_on_screen() {
        use ChatDirection::Agent;
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        const EARLIER: &str = "2026-01-01T09:00:00.000000000+00:00";
        let cases = [
            ReloadCase {
                name: "the stored page replaces the stored and keeps the rest",
                on_screen: vec![
                    live("live-1", "live", Agent),
                    stored("old-1", "old", 1),
                    bubble("opt-1", "optimistic"),
                ],
                seen: &["live-1", "old-1", "opt-1"],
                stored: &[(1, "old-1", "old", None), (2, "new-2", "new", None)],
                page: &[
                    ("old-1", "old"),
                    ("new-2", "new"),
                    ("live-1", "live"),
                    ("opt-1", "optimistic"),
                ],
                stored_ids: Some(&[Some(1), Some(2), None, None]),
                optimistic: Some(&[false, false, false, true]),
            },
            ReloadCase {
                name: "a kept unstored message goes back among the stored ones",
                on_screen: vec![unstored("unstored-1", "intro", SENT)],
                seen: &[],
                stored: &[(5, "reply", "the reply", Some(LATER))],
                page: &[("unstored-1", "intro"), ("reply", "the reply")],
                stored_ids: None,
                optimistic: None,
            },
            ReloadCase {
                name: "a lost confirmation does not double a pending send",
                on_screen: vec![
                    pending("opt-1", "hello", SENT),
                    live("live-1", "later", Agent),
                ],
                seen: &[],
                stored: &[(9, "pipeline-9", "hello", Some(SENT))],
                page: &[("pipeline-9", "hello"), ("live-1", "later")],
                stored_ids: None,
                optimistic: None,
            },
            ReloadCase {
                name: "an older row of the same text is not the pending send's copy",
                on_screen: vec![pending("opt-2", "hello", SENT)],
                seen: &[],
                stored: &[(1, "old-1", "hello", Some(EARLIER))],
                page: &[("old-1", "hello"), ("opt-2", "hello")],
                stored_ids: None,
                optimistic: None,
            },
            ReloadCase {
                name: "a reload never doubles history",
                on_screen: vec![live("in-flight", "text", Agent)],
                seen: &["in-flight"],
                stored: &[(5, "in-flight", "text", None)],
                page: &[("in-flight", "text")],
                stored_ids: Some(&[Some(5)]),
                optimistic: None,
            },
        ];
        for case in cases {
            let name = case.name;
            let entries = case.stored.iter().map(|(id, mid, content, at)| match at {
                Some(at) => timestamped_entry(*id, mid, content, at),
                None => stored_entry(*id, mid, content),
            });
            let mut state = HomeState::new();
            state.messages = case.on_screen;
            state.seen_ids = case.seen.iter().map(|id| (*id).to_string()).collect();
            let g = state.history_gen;
            let loaded = HomeMessage::HistoryLoaded {
                entries: entries.collect(),
                generation: g,
            };
            let _ = state.update(loaded);
            let got: Vec<(&str, &str)> = state
                .messages
                .iter()
                .map(|m| (m.message_id.as_str(), m.content.as_str()))
                .collect();
            assert_eq!(got, case.page, "case {name}: the page");
            let ids: HashSet<&str> = got.iter().map(|(id, _)| *id).collect();
            assert_eq!(ids.len(), got.len(), "case {name}: no duplicated ids");
            if let Some(stored_ids) = case.stored_ids {
                let got: Vec<Option<i64>> = state.messages.iter().map(|m| m.id).collect();
                assert_eq!(got, stored_ids, "case {name}: stored row ids");
            }
            if let Some(optimistic) = case.optimistic {
                let got: Vec<bool> = state.messages.iter().map(|m| m.is_optimistic).collect();
                assert_eq!(got, optimistic, "case {name}: optimistic flags");
            }
        }
    }

    #[test]
    fn send_message_sends_only_non_blank_text_and_returns_an_untaken_send() {
        let cases = [
            ("empty content", ""),
            ("whitespace-only content", "   "),
            (
                "within limit, nothing takes the send, so it comes back",
                "hello world",
            ),
        ];
        for (name, text) in cases {
            let mut state = make_home_state("ws1");
            let draft = EditorBuffer::with_text(text, Some(HighlightLanguage::Markdown));
            state.editor_content = draft;
            let _task = state.send_message();
            assert!(!state.sending, "case {name}: not left sending");
            assert_eq!(state.editor_content.text(), text, "case {name}: returned");
            let optimistic = state.messages.iter().any(|m| m.is_optimistic);
            assert!(!optimistic, "case {name}: no optimistic bubble");
        }
    }

    /// Put the composer where a mic press leaves it: a recording owns the field holding `text`. The
    /// returned receiver stands in for the pipeline, so a press's stop is taken.
    fn a_recording_owns_the_field(
        state: &mut HomeState,
        text: &str,
    ) -> tokio::sync::mpsc::UnboundedReceiver<crate::audio::voice::VoiceCommand> {
        state.editor_content = EditorBuffer::with_text(text, Some(HighlightLanguage::Markdown));
        state.voice_message = Some(VoiceMessage::Recording);
        crate::audio::voice::install_test_command_receiver()
    }

    /// The page after a press on a recording's field, and the pipeline's end.
    fn pressed(
        text: &str,
    ) -> (
        HomeState,
        tokio::sync::mpsc::UnboundedReceiver<crate::audio::voice::VoiceCommand>,
    ) {
        let mut state = make_home_state("ws1");
        let pipeline = a_recording_owns_the_field(&mut state, text);
        let _press = state.send_message();
        (state, pipeline)
    }

    #[test]
    #[serial_test::serial(voice)]
    fn a_lost_recording_gives_the_field_back() {
        let (mut state, _pipeline) = pressed("hello");
        let _task = state.voice_recording(RecordingEvent::Failed(
            crate::audio::voice::VOICE_UNSENT_NOTICE,
        ));
        assert!(state.voice_message.is_none());
        assert_eq!(state.editor_content.text(), "hello", "the field comes back");
        assert!(!state.sending);
        assert!(state.voice_error_at.is_some(), "the loss is reported");
    }
}
