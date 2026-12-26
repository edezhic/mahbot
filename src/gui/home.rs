//! Home page — native GUI chat with the Assistant in the admin's personal workspace.

use crate::ChatDirection;
use crate::Role;
use crate::audio::voice::RecordingEvent;
use crate::chat::ChatMessage;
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

const TYPING_TICK: std::time::Duration = std::time::Duration::from_millis(500);

/// One history page: the default load and each "Load older" request.
const HISTORY_PAGE: i64 = crate::chat::DEFAULT_LIMIT;

/// The most rows the page loads in total before "Load older" goes away.
const HISTORY_CEILING: i64 = crate::chat::MAX_LIMIT;

pub(super) const CHAT_SCROLL_ID: Id = Id::new("home_chat_scroll");

const CHAT_COMPOSER_ID: Id = Id::new("home_chat_composer");

/// One burst part's parsed markdown and attachments.
#[derive(Debug, Clone)]
struct DisplayPart {
    text: String,
    md_items: Vec<iced::widget::markdown::Item>,
    attachments: Vec<super::media_markers::MediaAttachment>,
}

#[derive(Debug, Clone)]
struct DisplayMessage {
    /// Row id in `messages`; optimistic placeholders live in a negative local range.
    pub id: i64,
    /// The visible text: burst parts joined by their divider, never the service separator.
    pub content: String,
    pub direction: ChatDirection,
    pub role: Option<String>,
    /// For the time label and reconciliation: the stored row's own, or the event's instant.
    pub timestamp: Option<String>,
    pub reply_to: Option<i64>,
    pub parts: Vec<DisplayPart>,
    /// An optimistic placeholder the `ChatEvent::Message` handler replaces.
    pub is_optimistic: bool,
    /// Row status on user rows when non-empty (`done`, `queued`, `running`, …).
    pub status: Option<String>,
    /// The normalized snippet shown when this message is replied to.
    pub text_for_quote: String,
}

/// Build a [`DisplayMessage`] from raw parts: each burst part is parsed on its own so the service
/// separator line never reaches the view. Markers resolve against the admin's personal workspace;
/// a reference target, or a file that has gone, becomes an attachment.
#[expect(clippy::too_many_arguments)]
fn display_message(
    id: i64,
    content: &str,
    direction: ChatDirection,
    role: Option<String>,
    timestamp: Option<String>,
    reply_to: Option<i64>,
    status: Option<String>,
    is_optimistic: bool,
) -> DisplayMessage {
    let workspace = HomeState::conversation_workspace_path();
    let parts = crate::chat::burst_parts(content)
        .into_iter()
        .map(|part| {
            let (md_items, attachments) = super::media_markers::parse_body(part, Some(&workspace));
            DisplayPart {
                text: part.to_string(),
                md_items,
                attachments,
            }
        })
        .collect();
    let text_for_quote =
        normalize_reply_text(&content.replace(crate::channels::GROUP_PART_SEPARATOR, "\n"));
    DisplayMessage {
        id,
        content: crate::chat::human_text(content),
        direction,
        role,
        timestamp,
        reply_to,
        parts,
        is_optimistic,
        status,
        text_for_quote,
    }
}

impl From<ChatMessage> for DisplayMessage {
    fn from(message: ChatMessage) -> Self {
        let direction = if message.direction == crate::chat::DIRECTION_USER {
            ChatDirection::User
        } else if message.direction == crate::chat::DIRECTION_SYSTEM {
            ChatDirection::System
        } else {
            ChatDirection::Agent
        };
        display_message(
            message.id,
            &message.display,
            direction,
            message.role,
            Some(message.created_at),
            message.reply_to,
            (!message.status.is_empty()).then_some(message.status),
            false,
        )
    }
}

/// The pending reply-to: the target row id and the snippet shown in the composer preview.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingReply {
    id: i64,
    snippet: String,
}

/// Whether `user_name`'s traffic in `workspace` belongs to the admin's own conversation: the admin,
/// in their personal workspace — the only one the conversation lives in.
fn in_admin_conversation(user_name: &str, workspace: &str) -> bool {
    crate::users::is_admin_name(user_name)
        && crate::users::personal_user_name(workspace).is_some_and(crate::users::is_admin_name)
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
    Task::future(async {
        crate::onboarding::kickoff_onboarding(crate::users::ADMIN_USER_NAME).await
    })
    .discard()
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

fn reply_lead_row(snippet: &str) -> iced::widget::Row<'_, HomeMessage> {
    row![
        lucide::reply::<iced::Theme, iced::Renderer>()
            .size(theme::TEXT_12)
            .color(theme::ACCENT),
        text(snippet).size(theme::TEXT_11).color(theme::TEXT_MUTED),
    ]
    .spacing(theme::SPACE_4)
    .align_y(Alignment::Center)
}

fn reply_preview(reply: &PendingReply) -> Element<'_, HomeMessage> {
    let dismiss = button(
        lucide::x::<iced::Theme, iced::Renderer>()
            .size(theme::composer_icon(theme::TEXT_12))
            .color(theme::TEXT_MUTED),
    )
    .on_press(HomeMessage::CancelReply)
    .style(theme::icon_button_style(false))
    .padding(theme::PAD_2);
    container(
        reply_lead_row(&reply.snippet)
            .push(Space::new().width(Length::Fill))
            .push(dismiss),
    )
    .padding([theme::PAD_4, theme::PAD_8])
    .style(theme::surface_container_style)
    .width(Length::Fill)
    .into()
}

/// The thin muted rule drawn between a message's burst parts.
fn divider_rule(_: &iced::Theme) -> rule::Style {
    rule::Style {
        color: theme::TEXT_MUTED,
        radius: 0.0.into(),
        fill_mode: rule::FillMode::Padded(0),
        snap: true,
    }
}

/// A composer toolbar icon button, muted and inert when `on_press` is `None`.
fn composer_icon_button(
    icon: iced::widget::text::Text<'static, iced::Theme, iced::Renderer>,
    tooltip: &'static str,
    on_press: Option<HomeMessage>,
) -> Element<'static, HomeMessage> {
    let disabled = on_press.is_none();
    super::widgets::icon_tooltip_button(
        icon.size(theme::composer_icon(theme::TEXT_14))
            .color(if disabled {
                theme::TEXT_MUTED
            } else {
                theme::TEXT_SECONDARY
            }),
        tooltip,
        on_press,
        theme::PAD_3,
        theme::icon_button_style(disabled),
        tooltip::Position::Top,
    )
}

fn attach_control(disabled: bool) -> Element<'static, HomeMessage> {
    composer_icon_button(
        lucide::paperclip::<iced::Theme, iced::Renderer>(),
        "attach files",
        (!disabled).then_some(HomeMessage::PickAttachments),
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

    composer_icon_button(
        lucide::mic::<iced::Theme, iced::Renderer>(),
        "record voice message",
        (!mic_busy).then_some(HomeMessage::StartVoiceRecording),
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
    composer_icon_button(
        lucide::circle_x::<iced::Theme, iced::Renderer>(),
        "cancel recording",
        Some(HomeMessage::StopVoiceRecordingDiscard),
    )
}

#[derive(Debug, Clone)]
pub enum HomeMessage {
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
        optimistic_id: Option<i64>,
        has_voice: bool,
        result: Result<(), String>,
    },
    /// The conversation loaded in one read. `generation` is the counter the read was issued under:
    /// a result whose generation is no longer current is dropped.
    HistoryLoaded {
        entries: Vec<ChatMessage>,
        generation: u64,
    },
    HistoryLoadError {
        generation: u64,
        error: String,
    },
    /// Load one page older than the oldest loaded row.
    LoadOlder,
    OlderLoaded {
        entries: Vec<ChatMessage>,
        generation: u64,
    },
    OlderLoadError {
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
    /// Reply to a message: remember its row id and normalized snippet and focus the composer.
    ReplyTo {
        id: i64,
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
    /// The chat's empty background was pressed: drag the window where the title bar is hidden.
    DragWindow,
    /// A message bubble swallowed a press so the drag surface beneath it does not start a drag.
    Noop,
}

pub struct HomeState {
    /// Load counter: a superseded generation is dropped, so a slow load never overwrites a newer
    /// one.
    history_gen: u64,
    /// Load-older counter: bumped by every older request, refresh and clear.
    older_gen: u64,
    older_loading: bool,
    /// Whether an older page exists and the 1000-row ceiling is not reached.
    older_has_more: bool,
    /// Stored rows loaded in the current history window.
    loaded_history_rows: i64,
    messages: Vec<DisplayMessage>,
    seen_ids: HashSet<i64>,
    /// Next negative local optimistic id.
    next_optimistic_id: i64,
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
    /// The row being replied to; `Some` while a reply is pending, cleared on send, cancel or
    /// clear.
    pending_reply: Option<PendingReply>,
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
            history_gen: 0,
            older_gen: 0,
            older_loading: false,
            older_has_more: false,
            loaded_history_rows: 0,
            messages: Vec::new(),
            seen_ids: HashSet::new(),
            next_optimistic_id: 0,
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

    /// The conversation's workspace: the admin's personal space, where the Assistant is pinned.
    fn conversation_workspace() -> String {
        crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME)
    }

    /// The conversation's root: a relative marker target names a file in the admin's workspace.
    fn conversation_workspace_path() -> std::path::PathBuf {
        crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME)
    }

    /// Open the app's own conversation: restore the draft and load.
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

    /// Load the conversation's latest page.
    fn refresh_history(&mut self) -> Task<HomeMessage> {
        self.history_gen = self.history_gen.wrapping_add(1);
        self.older_gen = self.older_gen.wrapping_add(1);
        self.older_loading = false;
        let generation = self.history_gen;
        let user = crate::users::ADMIN_USER_NAME.to_string();
        Task::perform(
            async move {
                crate::chat::history(&crate::chat::HistoryQuery {
                    user,
                    limit: Some(HISTORY_PAGE),
                    before: None,
                    after: None,
                    thread: None,
                })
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

    /// Whether the "Load older" control should be shown: an older page exists and the ceiling is
    /// not reached.
    fn load_older_visible(&self) -> bool {
        self.older_has_more && self.loaded_history_rows < HISTORY_CEILING
    }

    /// Request one page older than the oldest loaded row.
    fn load_older(&mut self) -> Task<HomeMessage> {
        if self.older_loading || !self.load_older_visible() {
            return Task::none();
        }
        let Some(oldest) = self
            .messages
            .iter()
            .find(|m| !m.is_optimistic)
            .map(|m| m.id)
        else {
            return Task::none();
        };
        self.older_gen = self.older_gen.wrapping_add(1);
        let generation = self.older_gen;
        self.older_loading = true;
        let user = crate::users::ADMIN_USER_NAME.to_string();
        // Never request past the ceiling: the last page may be shorter than a full page.
        let limit = HISTORY_PAGE.min(HISTORY_CEILING - self.loaded_history_rows);
        Task::perform(
            async move {
                crate::chat::history(&crate::chat::HistoryQuery {
                    user,
                    limit: Some(limit),
                    before: Some(oldest),
                    after: None,
                    thread: None,
                })
                .await
                .map_err(|e| e.to_string())
            },
            move |result| match result {
                Ok(entries) => HomeMessage::OlderLoaded {
                    entries,
                    generation,
                },
                Err(e) => HomeMessage::OlderLoadError {
                    generation,
                    error: e,
                },
            },
        )
    }

    /// The "Load older" control, disabled while a page is in flight.
    fn load_older_control(&self) -> Option<Element<'_, HomeMessage>> {
        if !self.load_older_visible() {
            return None;
        }
        let loading = self.older_loading;
        let label = if loading { "Loading…" } else { "Load older" };
        let on_press = (!loading).then_some(HomeMessage::LoadOlder);
        Some(
            container(
                button(text(label).size(theme::TEXT_12).color(theme::TEXT_MUTED))
                    .on_press_maybe(on_press)
                    .style(theme::icon_button_style(loading))
                    .padding(theme::PAD_4),
            )
            .width(Length::Fill)
            .center_x(Length::Fill)
            .into(),
        )
    }

    /// Prepend one older history page, never duplicating a row already loaded.
    fn prepend_older(&mut self, entries: Vec<ChatMessage>) {
        let returned = i64::try_from(entries.len()).unwrap_or(i64::MAX);
        let mut older: Vec<DisplayMessage> = entries
            .into_iter()
            .map(DisplayMessage::from)
            .filter(|m| !self.seen_ids.contains(&m.id))
            .collect();
        let added = i64::try_from(older.len()).unwrap_or(i64::MAX);
        self.seen_ids.extend(older.iter().map(|m| m.id));
        older.append(&mut self.messages);
        self.messages = older;
        self.loaded_history_rows = self.loaded_history_rows.saturating_add(added);
        self.older_has_more =
            returned == HISTORY_PAGE && self.loaded_history_rows < HISTORY_CEILING;
        self.older_loading = false;
        self.refresh_pending_reply_snippet();
    }

    /// Keep the pending reply's snippet in step with the loaded rows: a target not loaded shows no
    /// preview while its id stays for the send.
    fn refresh_pending_reply_snippet(&mut self) {
        let Some(id) = self.pending_reply.as_ref().map(|reply| reply.id) else {
            return;
        };
        let snippet = self
            .messages
            .iter()
            .find(|m| m.id == id)
            .map(|m| m.text_for_quote.clone())
            .unwrap_or_default();
        if let Some(reply) = &mut self.pending_reply {
            reply.snippet = snippet;
        }
    }

    /// The normalized snippet of the loaded row a bubble replies to, if it is on screen.
    fn reply_quote(&self, reply_to: Option<i64>) -> Option<&str> {
        reply_to
            .and_then(|id| self.messages.iter().find(|m| m.id == id))
            .map(|m| m.text_for_quote.as_str())
    }

    fn fresh_optimistic_id(&mut self) -> i64 {
        self.next_optimistic_id -= 1;
        self.next_optimistic_id
    }

    /// Replace the stored history with `entries`, keeping what is on screen but not stored and
    /// never showing anything twice. Issues no task: the caller batches the snap and onboarding
    /// check.
    fn replace_stored_history(&mut self, entries: Vec<ChatMessage>) {
        let count = i64::try_from(entries.len()).unwrap_or(i64::MAX);
        let stored: Vec<DisplayMessage> = entries.into_iter().map(DisplayMessage::from).collect();
        // Anything the page carries goes in favour of the stored copy: a live arrival and a
        // confirmed pending send both show under the pipeline's id.
        let stored_ids: HashSet<i64> = stored.iter().map(|m| m.id).collect();
        let mut kept: Vec<DisplayMessage> = std::mem::take(&mut self.messages)
            .into_iter()
            .filter(|m| !stored_ids.contains(&m.id))
            .collect();
        // A pending send shows under its local id, and a lag can drop exactly its confirmation,
        // leaving the bubble while the page brings the row back under the pipeline's id.
        kept.retain(|msg| {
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
        self.seen_ids.extend(self.messages.iter().map(|m| m.id));
        // A refresh keeps the older pages already loaded: count every loaded stored row, so
        // load-older resumes after them and never overshoots the ceiling.
        self.loaded_history_rows =
            i64::try_from(self.messages.iter().filter(|m| !m.is_optimistic).count())
                .unwrap_or(i64::MAX);
        self.older_has_more = count == HISTORY_PAGE && self.loaded_history_rows < HISTORY_CEILING;
        self.older_loading = false;
        self.refresh_pending_reply_snippet();
    }

    /// Snapshot the composer (text + reply) into the draft store and schedule a debounced persist;
    /// the in-memory mutation is synchronous, so the draft is always current.
    fn capture_draft(&mut self) -> Task<HomeMessage> {
        let text = self.editor_content.text();
        let reply = self.pending_reply.as_ref().map(|r| r.id);
        self.drafts.set(text, reply);
        self.draft_save
            .trigger(DRAFT_SETTLE_MS)
            .map(|generation| HomeMessage::DraftSaveSettled { generation })
    }

    fn restore_draft(&mut self) {
        let draft = self.drafts.get();
        self.editor_content.set_text(&draft.text);
        self.pending_reply = draft.reply.map(|id| PendingReply {
            id,
            snippet: String::new(),
        });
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
    /// [`DisplayMessage`], marks the canonical id as seen, clears `sending`, returns
    /// `Some(snap_task)`. A stored copy already on screen means the placeholder is removed instead.
    /// `None` only when no optimistic placeholder matched.
    #[expect(clippy::too_many_arguments)]
    fn replace_optimistic(
        &mut self,
        optimistic_id: Option<i64>,
        message_id: i64,
        content: &str,
        direction: ChatDirection,
        role: Option<&str>,
        timestamp: Option<&str>,
        reply_to: Option<i64>,
    ) -> Option<Task<HomeMessage>> {
        let opt_id = optimistic_id?;
        let pos = self
            .messages
            .iter()
            .position(|m| m.is_optimistic && m.id == opt_id)?;
        // The canonical copy is already shown: the bubble goes.
        if self.seen_ids.contains(&message_id) {
            self.messages.remove(pos);
            self.sending = false;
            return Some(self.maybe_snap());
        }
        // Fall back to the bubble's reply target when the confirmed event carries none.
        let reply_to = reply_to.or(self.messages[pos].reply_to);
        self.messages[pos] = display_message(
            message_id,
            content,
            direction,
            role.map(str::to_string),
            timestamp.map(str::to_string),
            reply_to,
            None,
            false,
        );
        self.seen_ids.insert(message_id);
        // The user's own message confirmed: clear `sending` so the button re-enables.
        self.sending = false;
        Some(self.maybe_snap())
    }

    /// `true` when the id was already seen (the caller bails). A fresh id goes into `seen_ids`,
    /// pruned past [`DEDUP_PRUNE_THRESHOLD`] to [`DEDUP_RETAIN`].
    fn try_dedup(&mut self, message_id: i64) -> bool {
        if self.seen_ids.contains(&message_id) {
            return true;
        }
        self.seen_ids.insert(message_id);

        if self.seen_ids.len() > DEDUP_PRUNE_THRESHOLD {
            let retain: HashSet<i64> = self
                .messages
                .iter()
                .rev()
                .take(DEDUP_RETAIN)
                .map(|m| m.id)
                .collect();
            self.seen_ids.retain(|id| retain.contains(id));
        }
        false
    }

    /// A live message clears `sending`; `typing` is driven only by `ChatEvent::Typing`, so a
    /// mid-turn system notice does not hide the working indicator. Does nothing for a non-admin
    /// user or outside the conversation's own workspace.
    fn update_sending_state(&mut self, user_name: &str, workspace: &str) {
        if !in_admin_conversation(user_name, workspace) {
            return;
        }

        self.sending = false;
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
        message_id: i64,
        content: &str,
        direction: ChatDirection,
        role: Option<String>,
        timestamp: Option<String>,
        reply_to: Option<i64>,
    ) {
        if !in_admin_conversation(user_name, workspace) {
            return;
        }

        self.messages.push(display_message(
            message_id, content, direction, role, timestamp, reply_to, None, false,
        ));
    }

    #[expect(clippy::too_many_lines)]
    pub fn view(&self, draining: bool) -> Element<'_, HomeMessage> {
        let chat_area = if self.messages.is_empty() {
            // A failed read renders in place of the empty hint and stays until a successful one
            // replaces it — a log line is not enough.
            let body: Element<'_, HomeMessage> = if let Some(err) = &self.history_error {
                super::widgets::error_banner(err)
            } else {
                super::widgets::secondary_text(
                    "No messages yet. Type something below to start.",
                    theme::TEXT_13,
                )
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
            let mut children: Vec<Element<'_, HomeMessage>> = Vec::new();
            if let Some(control) = self.load_older_control() {
                children.push(control);
            }
            children.extend(self.messages.iter().map(|msg| {
                let is_user = msg.direction == ChatDirection::User;

                // Each burst part is its own markdown block, with a thin divider between parts.
                let mut parts: Vec<Element<'_, HomeMessage>> =
                    Vec::with_capacity(msg.parts.len() * 2);
                for (index, part) in msg.parts.iter().enumerate() {
                    if index > 0 {
                        parts.push(rule::horizontal(1).style(divider_rule).into());
                    }
                    parts.push(super::media_markers::body(
                        &part.attachments,
                        &part.md_items,
                        theme::markdown_settings(),
                        HomeMessage::LinkClicked,
                        // Nothing parsed: the raw part stands in.
                        || {
                            super::widgets::selectable_text(&part.text, theme::TEXT_PRIMARY)
                                .size(theme::TEXT_13)
                                .into()
                        },
                    ));
                }
                let content: Element<'_, HomeMessage> = Column::with_children(parts)
                    .spacing(theme::SPACE_6)
                    .width(Length::Fill)
                    .into();

                let bubble_body: Element<'_, HomeMessage> = if is_user {
                    match msg.status.as_deref().filter(|status| !status.is_empty()) {
                        Some(status) => column![
                            content,
                            super::widgets::secondary_text(status, theme::TEXT_11),
                        ]
                        .spacing(theme::SPACE_4)
                        .into(),
                        None => content,
                    }
                } else {
                    let maybe_role = if msg.direction == ChatDirection::Agent {
                        msg.role
                            .as_deref()
                            .and_then(|role| role.parse::<Role>().ok())
                    } else {
                        None
                    };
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
                                icon_row = icon_row
                                    .push(super::widgets::secondary_text(label, theme::TEXT_11));
                            }
                        }
                        column![icon_row, content].spacing(theme::SPACE_4).into()
                    } else {
                        content
                    }
                };

                let bubble = container(bubble_body)
                    .padding(theme::PAD_10)
                    .style(theme::chat_bubble_style(is_user))
                    .width(Length::FillPortion(3));

                // Quote header for a replied-to message, above the bubble inside the same
                // context-menu region so a reply stays tied to its target: the glyph and snippet.
                let bubble_region: Element<'_, HomeMessage> =
                    if let Some(snippet) = self.reply_quote(msg.reply_to) {
                        column![reply_lead_row(snippet), bubble.width(Length::Fill)]
                            .spacing(theme::SPACE_4)
                            .width(Length::FillPortion(3))
                            .into()
                    } else {
                        bubble.into()
                    };

                // Per-bubble menu: copy the raw markdown and reply (reply hidden on optimistic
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
                        HomeMessage::ReplyTo { id: msg.id },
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
            }));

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
                id: CHAT_COMPOSER_ID,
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
            Some(reply) if !reply.snippet.is_empty() => reply_preview(reply),
            _ => Space::new().height(0).into(),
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
            subs.push(iced::time::every(TYPING_TICK).map(|_| HomeMessage::TypingTick));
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
                            optimistic_id,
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
            HomeMessage::LoadOlder => self.load_older(),
            HomeMessage::OlderLoaded {
                entries,
                generation,
            } => {
                // A superseded older page belongs to a transcript the page has left.
                if generation != self.older_gen {
                    return Task::none();
                }
                self.prepend_older(entries);
                Task::none()
            }
            HomeMessage::OlderLoadError { generation, error } => {
                if generation != self.older_gen {
                    return Task::none();
                }
                self.older_loading = false;
                tracing::warn!(error = %error, "Home: failed to load older messages");
                Task::done(HomeMessage::Toast(ToastMessage::Warning(format!(
                    "Could not load older messages: {error}"
                ))))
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
                self.older_gen = self.older_gen.wrapping_add(1);
                self.older_loading = false;
                self.older_has_more = false;
                self.loaded_history_rows = 0;
                // A deliberate clear shows the reset conversation from its bottom.
                self.auto_scroll_enabled = true;
                let draft = self.capture_draft();
                let sender = crate::users::ADMIN_USER_NAME.to_string();
                let clear_task = Task::perform(
                    async move {
                        // Fail-closed: a failed clear aborts the reload, so the session stays.
                        if let Err(e) = crate::session::clear_session(&sender).await {
                            tracing::warn!(
                                user = %sender,
                                error = %e,
                                "Home: clear failed — session kept"
                            );
                            return Err(e.to_string());
                        }
                        Ok(())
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
                // Raw markdown copy — no toast.
                iced::clipboard::write(content)
            }
            HomeMessage::ReplyTo { id } => {
                let Some(snippet) = self
                    .messages
                    .iter()
                    .find(|m| m.id == id)
                    .map(|m| m.text_for_quote.clone())
                else {
                    return Task::none();
                };
                self.pending_reply = Some(PendingReply { id, snippet });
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
                    role,
                    workspace,
                    optimistic_id,
                    reply_to,
                } => {
                    if let Some(task) = self.replace_optimistic(
                        optimistic_id,
                        message_id,
                        &content,
                        direction,
                        role.as_deref(),
                        Some(timestamp.as_str()),
                        reply_to,
                    ) {
                        return task;
                    }

                    // Sending is cleared before the dedup: a confirmation a load already brought in
                    // is dropped below and must still free the composer.
                    self.update_sending_state(&user_name, &workspace);

                    if self.try_dedup(message_id) {
                        return Task::none();
                    }

                    self.append_message(
                        &user_name,
                        &workspace,
                        message_id,
                        &content,
                        direction,
                        role,
                        Some(timestamp),
                        reply_to,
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
                    if in_admin_conversation(&user_name, &workspace) {
                        self.typing = is_typing;
                        if is_typing {
                            self.typing_tick_state = 0;
                        }
                    }
                    Task::none()
                }
            },
            HomeMessage::StreamLagged => {
                // Resync through the one load path; clearing `sending` and `typing` is the safety
                // net for a response or stop-event the lag swallowed.
                self.sending = false;
                self.typing = false;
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
            HomeMessage::DragWindow | HomeMessage::Noop => Task::none(),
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

        // A command is read from the message's first character, and attachment markers lead the
        // text; the guard applies to the whole composer content, dictated part included.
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
        optimistic_id: Option<i64>,
    ) -> Task<HomeMessage> {
        self.sending = false;
        self.restore_attachments(attachments);
        if let Some(id) = optimistic_id {
            self.messages
                .retain(|message| !(message.is_optimistic && message.id == id));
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
            Some(self.fresh_optimistic_id())
        };

        // Push the optimistic message so the user sees it without the round-trip; the pending reply
        // attaches to the bubble so the quote header renders live.
        let reply_to_row = self.pending_reply.as_ref().map(|reply| reply.id);
        if let Some(opt_id) = optimistic_id {
            // Carries the instant it was sent, which the load reconciles against the stored copy.
            self.messages.push(display_message(
                opt_id,
                &content,
                ChatDirection::User,
                None,
                Some(crate::db::now()),
                reply_to_row,
                None,
                true,
            ));
        }

        let mut msg = crate::channels::ChannelMessage::new(sender.clone(), "gui", content);
        msg.reply_target = sender;
        msg.workspace = Self::conversation_workspace();
        msg.attachment_dirs = dirs;
        msg.optimistic_id = optimistic_id;
        msg.reply_to_row = reply_to_row;
        msg.dictated = voice.is_some();

        let Some(tx) = crate::GUI_MESSAGE_TX.get().cloned() else {
            tracing::error!("Home: GUI_MESSAGE_TX not initialized");
            discard_staged(msg.attachment_dirs);
            return self.send_failed(
                trimmed,
                attachments,
                msg.optimistic_id,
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
                optimistic_id: send_optimistic,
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
        optimistic_id: Option<i64>,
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

    fn make_home_state() -> HomeState {
        let mut state = HomeState::new();
        // Hermetic draft store bound to a throwaway temp dir so tests never touch the real draft
        // file.
        state.drafts = hermetic_draft_store();
        state
    }

    fn chat_message(
        id: i64,
        content: &str,
        direction: &'static str,
        timestamp: &str,
    ) -> ChatMessage {
        ChatMessage {
            id,
            direction,
            display: content.to_string(),
            created_at: timestamp.to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: id,
            role: None,
        }
    }

    fn stored_entry(id: i64, content: &str) -> ChatMessage {
        chat_message(
            id,
            content,
            crate::chat::DIRECTION_USER,
            "2026-01-01T00:00:00+00:00",
        )
    }

    fn timestamped_entry(id: i64, content: &str, timestamp: &str) -> ChatMessage {
        chat_message(id, content, crate::chat::DIRECTION_USER, timestamp)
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
    fn the_chat_has_one_draft() {
        let mut state = make_home_state();
        let _ = state.update(HomeMessage::InputChanged(EditorAction::Insert('h')));
        assert_eq!(state.editor_content.text(), "h");
        assert_eq!(state.drafts.get().text, "h");
    }

    #[test]
    fn failed_reads_stay_set_until_a_successful_load() {
        let mut state = HomeState::new();
        let g = state.history_gen;
        let error = |error: &str, generation: u64| HomeMessage::HistoryLoadError {
            generation,
            error: error.to_string(),
        };
        let loaded = |entries: Vec<ChatMessage>, generation: u64| HomeMessage::HistoryLoaded {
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
        let _ = state.update(loaded(vec![stored_entry(1, "old")], in_flight));
        assert!(state.messages.is_empty(), "a pre-clear load lands nowhere");
    }

    fn make_msg(
        id: i64,
        content: &str,
        direction: ChatDirection,
        role: Option<&str>,
        is_optimistic: bool,
    ) -> DisplayMessage {
        display_message(
            id,
            content,
            direction,
            role.map(str::to_string),
            None,
            None,
            None,
            is_optimistic,
        )
    }

    /// A message the page keeps but the store does not: a live arrival or a pending send, with its
    /// own instant and id.
    fn seed_msg(
        id: i64,
        content: &str,
        direction: ChatDirection,
        timestamp: Option<&str>,
        is_optimistic: bool,
    ) -> DisplayMessage {
        let mut message = make_msg(id, content, direction, None, is_optimistic);
        message.timestamp = timestamp.map(str::to_string);
        message
    }

    fn bubble(id: i64, content: &str) -> DisplayMessage {
        make_msg(id, content, ChatDirection::User, None, true)
    }

    fn live(id: i64, content: &str, direction: ChatDirection) -> DisplayMessage {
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
                Some((1_i64, "Hello!", None)),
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
                Some((2_i64, "Agent answer", Some("engineer"))),
            ),
        ];
        for (name, setup, expected) in cases {
            let (user, workspace, direction, role) = setup;
            let mut state = make_home_state();
            let workspace = workspace.map_or_else(
                || crate::users::personal_workspace_name(admin),
                str::to_string,
            );
            let (id, content) = expected.map_or((1, "Hello!"), |(id, text, _)| (id, text));
            state.append_message(
                user,
                &workspace,
                id,
                content,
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
                assert_eq!(message.id, id, "case {name}: id");
                assert_eq!(message.content, text, "case {name}: content");
                assert_eq!(message.direction, direction, "case {name}: direction");
                assert_eq!(message.role.as_deref(), role, "case {name}: role");
            }
        }
    }

    #[test]
    fn live_work_follows_the_conversation_workspace() {
        let personal = HomeState::conversation_workspace();
        let message = |workspace: &str, id: i64| {
            HomeMessage::ChatEvent(crate::ChatEvent::Message {
                message_id: id,
                user_name: crate::users::ADMIN_USER_NAME.to_string(),
                content: format!("from {workspace}"),
                direction: ChatDirection::Agent,
                timestamp: crate::db::now(),
                channel: "gui".to_string(),
                role: Some("assistant".to_string()),
                workspace: workspace.to_string(),
                optimistic_id: None,
                reply_to: None,
            })
        };
        let typing = |workspace: &str| {
            HomeMessage::ChatEvent(crate::ChatEvent::Typing {
                user_name: crate::users::ADMIN_USER_NAME.to_string(),
                is_typing: true,
                workspace: workspace.to_string(),
            })
        };

        // The conversation's live traffic lands only in the admin's personal workspace, never in a
        // managed project's.
        let mut state = make_home_state();
        state.sending = true;
        let _ = state.update(message("ws1", 1));
        let _ = state.update(typing("ws1"));
        assert!(state.messages.is_empty(), "a project's message is filtered");
        assert!(!state.typing && state.sending, "nor is its typing cue");
        let _ = state.update(message(&personal, 2));
        let _ = state.update(typing(&personal));
        assert_eq!(state.messages[0].id, 2);
        assert!(state.typing, "the conversation's own typing cue is shown");
        assert!(!state.sending, "its own live traffic clears the send");
    }

    #[test]
    fn stream_lag_clears_typing_and_sending() {
        let mut state = make_home_state();
        state.sending = true;
        state.typing = true;
        let _ = state.update(HomeMessage::StreamLagged);
        assert!(!state.typing && !state.sending);
    }

    fn stored(id: i64, content: &str) -> DisplayMessage {
        seed_msg(id, content, ChatDirection::User, None, false)
    }

    fn unstored(id: i64, content: &str, at: &str) -> DisplayMessage {
        seed_msg(id, content, ChatDirection::Agent, Some(at), false)
    }

    fn pending(id: i64, content: &str, at: &str) -> DisplayMessage {
        seed_msg(id, content, ChatDirection::User, Some(at), true)
    }

    struct ReloadCase {
        name: &'static str,
        on_screen: Vec<DisplayMessage>,
        stored: &'static [(i64, &'static str, Option<&'static str>)],
        page: &'static [(i64, &'static str)],
        ids: Option<&'static [i64]>,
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
                    live(3, "live", Agent),
                    stored(1, "old"),
                    bubble(-1, "optimistic"),
                ],
                stored: &[(1, "old", None), (2, "new", None)],
                page: &[(1, "old"), (2, "new"), (3, "live"), (-1, "optimistic")],
                ids: Some(&[1, 2, 3, -1]),
                optimistic: Some(&[false, false, false, true]),
            },
            ReloadCase {
                name: "a kept unstored message goes back among the stored ones",
                on_screen: vec![unstored(10, "intro", SENT)],
                stored: &[(5, "the reply", Some(LATER))],
                page: &[(10, "intro"), (5, "the reply")],
                ids: None,
                optimistic: None,
            },
            ReloadCase {
                name: "a lost confirmation does not double a pending send",
                on_screen: vec![pending(-1, "hello", SENT), live(10, "later", Agent)],
                stored: &[(9, "hello", Some(SENT))],
                page: &[(9, "hello"), (10, "later")],
                ids: None,
                optimistic: None,
            },
            ReloadCase {
                name: "an older row of the same text is not the pending send's copy",
                on_screen: vec![pending(-2, "hello", SENT)],
                stored: &[(1, "hello", Some(EARLIER))],
                page: &[(1, "hello"), (-2, "hello")],
                ids: None,
                optimistic: None,
            },
            ReloadCase {
                name: "a reload never doubles history",
                on_screen: vec![live(5, "text", Agent)],
                stored: &[(5, "text", None)],
                page: &[(5, "text")],
                ids: Some(&[5]),
                optimistic: None,
            },
        ];
        for case in cases {
            let name = case.name;
            let entries = case.stored.iter().map(|(id, content, at)| match at {
                Some(at) => timestamped_entry(*id, content, at),
                None => stored_entry(*id, content),
            });
            let mut state = HomeState::new();
            state.messages = case.on_screen;
            let g = state.history_gen;
            let loaded = HomeMessage::HistoryLoaded {
                entries: entries.collect(),
                generation: g,
            };
            let _ = state.update(loaded);
            let got: Vec<(i64, &str)> = state
                .messages
                .iter()
                .map(|m| (m.id, m.content.as_str()))
                .collect();
            assert_eq!(got, case.page, "case {name}: the page");
            let ids: HashSet<i64> = got.iter().map(|(id, _)| *id).collect();
            assert_eq!(ids.len(), got.len(), "case {name}: no duplicated ids");
            if let Some(ids) = case.ids {
                let got: Vec<i64> = state.messages.iter().map(|m| m.id).collect();
                assert_eq!(got, ids, "case {name}: row ids");
            }
            if let Some(optimistic) = case.optimistic {
                let got: Vec<bool> = state.messages.iter().map(|m| m.is_optimistic).collect();
                assert_eq!(got, optimistic, "case {name}: optimistic flags");
            }
        }
    }

    #[test]
    fn burst_parts_render_separately_and_never_show_the_service_separator() {
        let content = format!(
            "first{}second{}third",
            crate::channels::GROUP_PART_SEPARATOR,
            crate::channels::GROUP_PART_SEPARATOR
        );
        let message = display_message(
            1,
            &content,
            ChatDirection::Agent,
            Some("assistant".to_string()),
            None,
            None,
            None,
            false,
        );
        let texts: Vec<&str> = message
            .parts
            .iter()
            .map(|part| part.text.as_str())
            .collect();
        assert_eq!(texts, ["first", "second", "third"]);
        assert!(
            message
                .parts
                .iter()
                .all(|part| !part.text.contains("--- next message ---")),
            "the service separator line never reaches a part"
        );
        assert_eq!(message.content, "first\n\n---\n\nsecond\n\n---\n\nthird");
        assert!(
            !message.content.contains("--- next message ---"),
            "copying a message never copies the hidden service separator"
        );
        assert_eq!(message.text_for_quote, "first second third");
    }

    #[test]
    fn optimistic_ids_are_negative_and_replaced_by_the_row_id() {
        let mut state = make_home_state();
        let opt = state.fresh_optimistic_id();
        assert_eq!(opt, -1);
        assert_eq!(state.fresh_optimistic_id(), -2);
        state.messages.push(display_message(
            opt,
            "hello",
            ChatDirection::User,
            None,
            Some("2026-01-01T10:00:00+00:00".to_string()),
            None,
            None,
            true,
        ));
        let task = state.replace_optimistic(
            Some(opt),
            42,
            "hello",
            ChatDirection::User,
            None,
            Some("2026-01-01T10:00:01+00:00"),
            None,
        );
        assert!(task.is_some());
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].id, 42);
        assert!(!state.messages[0].is_optimistic);
        assert!(state.seen_ids.contains(&42));

        // Already seen: the placeholder goes instead of doubling the row.
        state.sending = true;
        state.messages.push(display_message(
            -2,
            "dup",
            ChatDirection::User,
            None,
            None,
            None,
            None,
            true,
        ));
        state.seen_ids.insert(43);
        let task =
            state.replace_optimistic(Some(-2), 43, "dup", ChatDirection::User, None, None, None);
        assert!(task.is_some());
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].id, 42);
        assert!(!state.sending);
    }

    #[test]
    fn reply_to_uses_the_row_id_and_quotes_only_loaded_targets() {
        let mut state = make_home_state();
        state.messages.push(display_message(
            7,
            "target text",
            ChatDirection::Agent,
            Some("assistant".to_string()),
            None,
            None,
            None,
            false,
        ));
        state.messages.push(display_message(
            8,
            "reply text",
            ChatDirection::User,
            None,
            None,
            Some(7),
            None,
            false,
        ));
        assert_eq!(state.reply_quote(Some(7)), Some("target text"));
        assert_eq!(state.reply_quote(Some(99)), None);
        assert_eq!(state.reply_quote(None), None);

        let _ = state.update(HomeMessage::ReplyTo { id: 7 });
        assert_eq!(
            state.pending_reply,
            Some(PendingReply {
                id: 7,
                snippet: "target text".to_string(),
            })
        );
        assert_eq!(state.drafts.get().reply, Some(7));

        // A restored id not among the loaded rows keeps the id but shows no preview.
        state.messages.clear();
        state.refresh_pending_reply_snippet();
        assert_eq!(
            state.pending_reply,
            Some(PendingReply {
                id: 7,
                snippet: String::new(),
            })
        );
        state.drafts.set("restored".to_string(), Some(7));
        state.restore_draft();
        assert_eq!(
            state.pending_reply,
            Some(PendingReply {
                id: 7,
                snippet: String::new(),
            })
        );
        assert_eq!(state.editor_content.text(), "restored");
    }

    #[test]
    fn load_older_prepends_pages_and_stops_at_the_ceiling() {
        let mut state = make_home_state();
        state.messages = vec![stored(100, "newest")];
        state.seen_ids.insert(100);
        state.older_has_more = true;
        state.loaded_history_rows = HISTORY_PAGE;
        let page: Vec<ChatMessage> = (70..100)
            .map(|id| stored_entry(id, &format!("row {id}")))
            .collect();
        let generation = state.older_gen;
        let _ = state.update(HomeMessage::OlderLoaded {
            entries: page,
            generation,
        });
        assert_eq!(state.messages.len(), 31);
        assert_eq!(state.messages[0].id, 70);
        assert_eq!(state.messages[30].id, 100);
        assert_eq!(state.loaded_history_rows, HISTORY_PAGE * 2);
        assert!(state.older_has_more, "a full page leaves more to load");
        assert!(state.load_older_visible());

        // A stale generation is dropped.
        let stale = generation.wrapping_sub(1);
        let _ = state.update(HomeMessage::OlderLoaded {
            entries: vec![stored_entry(69, "stale")],
            generation: stale,
        });
        assert_eq!(state.messages.len(), 31);

        // Fewer than a full page: no older rows remain.
        state.older_gen = state.older_gen.wrapping_add(1);
        let generation = state.older_gen;
        let short: Vec<ChatMessage> = (60..69)
            .map(|id| stored_entry(id, &format!("row {id}")))
            .collect();
        let _ = state.update(HomeMessage::OlderLoaded {
            entries: short,
            generation,
        });
        assert!(!state.older_has_more);
        assert!(!state.load_older_visible());

        // At the 1000-row ceiling the control is gone even if more rows exist.
        state.older_has_more = true;
        state.loaded_history_rows = HISTORY_CEILING;
        assert!(!state.load_older_visible());
        assert!(state.load_older_control().is_none());
    }

    #[test]
    fn system_messages_map_to_the_system_direction_and_clear_sending_not_typing() {
        let mut state = make_home_state();
        state.sending = true;
        state.typing = true;
        let _ = state.update(HomeMessage::ChatEvent(crate::ChatEvent::Message {
            message_id: 12,
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            content: "system notice".to_string(),
            direction: ChatDirection::System,
            timestamp: crate::db::now(),
            channel: "gui".to_string(),
            role: Some("assistant".to_string()),
            workspace: HomeState::conversation_workspace(),
            optimistic_id: None,
            reply_to: None,
        }));
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].direction, ChatDirection::System);
        assert_eq!(state.messages[0].role.as_deref(), Some("assistant"));
        assert!(!state.sending, "a system notice clears the send");
        assert!(
            state.typing,
            "a mid-turn notice leaves the working indicator"
        );

        let _ = state.update(HomeMessage::ChatEvent(crate::ChatEvent::Typing {
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            is_typing: false,
            workspace: HomeState::conversation_workspace(),
        }));
        assert!(!state.typing, "only the turn's own Typing=false ends it");

        let system = chat_message(
            5,
            "notice",
            crate::chat::DIRECTION_SYSTEM,
            "2026-01-01T00:00:01+00:00",
        );
        assert_eq!(
            DisplayMessage::from(system).direction,
            ChatDirection::System
        );

        let mut user = chat_message(
            6,
            "done text",
            crate::chat::DIRECTION_USER,
            "2026-01-01T00:00:02+00:00",
        );
        user.status = "done".to_string();
        let display = DisplayMessage::from(user);
        assert_eq!(display.id, 6);
        assert_eq!(display.status.as_deref(), Some("done"));
    }

    #[test]
    fn clear_chat_adds_no_divider_and_reloads_history() {
        let mut state = make_home_state();
        state.messages = vec![stored(1, "hello")];
        state.seen_ids.insert(1);
        state.pending_reply = Some(PendingReply {
            id: 1,
            snippet: "hello".to_string(),
        });
        let generation = state.history_gen;
        let _ = state.update(HomeMessage::ClearChat);
        assert!(state.messages.is_empty());
        assert!(state.pending_reply.is_none());
        assert_ne!(
            state.history_gen, generation,
            "the reload supersedes the old read"
        );
        assert!(!state.older_has_more);
        assert_eq!(state.loaded_history_rows, 0);
        let _ = state.update(HomeMessage::ChatCleared);
        assert!(state.messages.is_empty(), "clear adds no divider row");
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
            let mut state = make_home_state();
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
        let mut state = make_home_state();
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
