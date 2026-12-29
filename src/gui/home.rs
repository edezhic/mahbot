//! Home page — native GUI chat with the Assistant in the admin's personal workspace.
//!
//! Everything the page reads or changes travels through the typed surface boundary: history and
//! sends by request, live messages, typing and voice availability by subscription. Only local
//! state (drafts, the composer, attachment previews) stays in this process.

use crate::ChatDirection;
use crate::Role;
use crate::audio::voice::ClientRecorder;
use crate::surface::{
    ChatHistoryQuery, ChatMessage, ChatSendOutcome, ChatSendRequest, ChatSnapshot, MediaKind,
    MediaRef, MediaUpload, MessagePart, SubscriptionTopic, SurfaceEvent, SurfaceOp,
    SurfaceSnapshot, VoiceAvailability,
};
use crate::util::normalize_reply_text;
use chrono::{DateTime, Utc};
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
use super::media_markers::HeadImageKey;
use super::menus::{ContextMenu, MenuItem};
use super::theme;
use super::widgets::{BubbleSide, align_bubble};

const DEDUP_PRUNE_THRESHOLD: usize = 500;

const DEDUP_RETAIN: usize = 200;

const DRAFT_SETTLE_MS: u64 = 700;

const FOCUS_TICK: std::time::Duration = std::time::Duration::from_millis(50);

const TYPING_TICK: std::time::Duration = std::time::Duration::from_millis(500);

/// The ordinary send guard: auto-clear `sending` if a text/attachment send stays in flight.
const SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// The voice-send guard: covers the head's upload and speech transcription bound.
const VOICE_SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(11);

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
    attachments: Vec<super::media_markers::SurfaceAttachment>,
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
    /// An optimistic placeholder the matching correlation replaces.
    pub is_optimistic: bool,
    /// Row status, from the stored row or a live status update; only `failed` renders a caption.
    pub status: Option<String>,
    /// The normalized snippet shown when this message is replied to.
    pub text_for_quote: String,
    /// The send's correlation key, on an optimistic placeholder only.
    pub correlation: Option<String>,
}

impl DisplayMessage {
    /// The typed text of the message, without its media labels: what a pending send reconciles
    /// against when the stored copy's media name changed during enrichment.
    fn typed_text(&self) -> String {
        self.parts
            .iter()
            .map(|part| part.text.as_str())
            .collect::<Vec<_>>()
            .join(crate::chat::BURST_DIVIDER)
    }

    /// The media kinds this message carries, in part order.
    fn media_kinds(&self) -> Vec<MediaKind> {
        self.media_refs()
            .into_iter()
            .map(|media| media.kind)
            .collect()
    }

    /// The media references this message carries, in part order.
    fn media_refs(&self) -> Vec<&MediaRef> {
        self.parts
            .iter()
            .flat_map(|part| part.attachments.iter())
            .map(|attachment| &attachment.media)
            .collect()
    }

    /// The status caption a user message shows: only `failed` deserves attention, while normal
    /// states and `stopped` stay silent.
    fn failed_caption(&self) -> Option<&'static str> {
        (self.status.as_deref() == Some("failed")).then_some("failed")
    }

    /// Whether a stored user message is the durable copy of a pending send whose correlation was
    /// lost. Enrichment can prepend annotations to the stored text, rename the media, add extracted
    /// images or drop a transcribed/failed attachment; the typed text stays its tail and the media
    /// kinds stay related (equal, or one side's kinds contained in the other's).
    fn reconciles_with(&self, pending: &DisplayMessage) -> bool {
        if self.direction != ChatDirection::User {
            return false;
        }
        let mut pending_media = pending.media_kinds();
        let mut stored_media = self.media_kinds();
        pending_media.sort_by_key(|kind| kind.as_str());
        stored_media.sort_by_key(|kind| kind.as_str());
        let same_media = pending_media == stored_media;
        let stored_text = self.typed_text();
        let pending_text = pending.typed_text();
        if same_media {
            if stored_text == pending_text {
                return true;
            }
            return if pending_text.is_empty() {
                !pending_media.is_empty()
            } else {
                stored_text.ends_with(&pending_text)
            };
        }
        // Different media kinds reconcile only when enrichment changed the text too, so a
        // text-only message with the same text never absorbs a pending media send.
        if stored_text == pending_text {
            return false;
        }
        let added = !pending_media.is_empty() && is_sub_multiset(&pending_media, &stored_media);
        let dropped = is_sub_multiset(&stored_media, &pending_media);
        if !added && !dropped {
            return false;
        }
        // A text-only stored message must still explain where the pending media went: audio and
        // video are annotation-only, while a dropped file or image leaves its name in the note.
        if stored_media.is_empty() && !dropped_media_explained(&stored_text, pending) {
            return false;
        }
        pending_text.is_empty() || stored_text.ends_with(&pending_text)
    }
}

/// Whether every kind in `sub` occurs at least as many times in `sup`.
fn is_sub_multiset(sub: &[MediaKind], sup: &[MediaKind]) -> bool {
    let mut remaining = sup.to_vec();
    sub.iter().all(|kind| {
        let Some(pos) = remaining.iter().position(|candidate| candidate == kind) else {
            return false;
        };
        remaining.remove(pos);
        true
    })
}

/// Whether a text-only stored message's prefix explains every pending media being gone: audio and
/// video are annotation-only (their markers are stripped), while a dropped file or image leaves its
/// name in the enrichment note.
fn dropped_media_explained(stored_text: &str, pending: &DisplayMessage) -> bool {
    let pending_text = pending.typed_text();
    let prefix = stored_text
        .strip_suffix(pending_text.as_str())
        .unwrap_or(stored_text);
    pending.media_refs().into_iter().all(|media| {
        matches!(media.kind, MediaKind::Audio | MediaKind::Video)
            || (!media.name.is_empty() && prefix.contains(&media.name))
    })
}

/// Build a plain [`DisplayMessage`] from marker-free content, for tests and simple rows.
#[cfg(test)]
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
    let md_items = super::media_markers::parse_markdown(content);
    DisplayMessage {
        id,
        content: content.to_string(),
        direction,
        role,
        timestamp,
        reply_to,
        parts: vec![DisplayPart {
            text: content.to_string(),
            md_items,
            attachments: Vec::new(),
        }],
        is_optimistic,
        status,
        text_for_quote: normalize_reply_text(content),
        correlation: None,
    }
}

/// Build the optimistic bubble of a send: the typed text and the uploaded media references, one
/// part, carrying the send's correlation key.
fn optimistic_message(
    id: i64,
    text: &str,
    media: Vec<MediaRef>,
    reply_to: Option<i64>,
    correlation: String,
) -> DisplayMessage {
    let part = MessagePart {
        text: text.to_string(),
        media,
    };
    let plain = part.plain_text();
    let md_items = super::media_markers::parse_markdown(&part.text);
    let attachments = super::media_markers::attachments_from_refs(&part.media);
    DisplayMessage {
        id,
        content: plain.clone(),
        direction: ChatDirection::User,
        role: None,
        timestamp: Some(crate::db::now()),
        reply_to,
        parts: vec![DisplayPart {
            text: part.text,
            md_items,
            attachments,
        }],
        is_optimistic: true,
        status: None,
        text_for_quote: normalize_reply_text(&plain),
        correlation: Some(correlation),
    }
}

impl From<ChatMessage> for DisplayMessage {
    fn from(message: ChatMessage) -> Self {
        let plain = message.plain_text();
        let parts = message
            .parts
            .into_iter()
            .map(|part| {
                let md_items = super::media_markers::parse_markdown(&part.text);
                let attachments = super::media_markers::attachments_from_refs(&part.media);
                DisplayPart {
                    text: part.text,
                    md_items,
                    attachments,
                }
            })
            .collect();
        DisplayMessage {
            id: message.id,
            content: plain.clone(),
            direction: message.direction,
            role: message.role,
            timestamp: Some(message.created_at),
            reply_to: message.reply_to,
            parts,
            is_optimistic: false,
            status: (!message.status.is_empty()).then_some(message.status),
            text_for_quote: normalize_reply_text(&plain),
            correlation: None,
        }
    }
}

/// The pending reply-to: the target row id and the snippet shown in the composer preview.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingReply {
    id: i64,
    snippet: String,
}

fn refused_toast(refused: &[String]) -> Task<HomeMessage> {
    if refused.is_empty() {
        return Task::none();
    }
    Task::done(HomeMessage::Toast(ToastMessage::Warning(
        refused.join("\n"),
    )))
}

/// The account's chat history for one query.
async fn request_history(query: ChatHistoryQuery) -> Result<Vec<ChatMessage>, String> {
    super::surface_client::request(SurfaceOp::ChatHistory { query })
        .await?
        .into_chat_history()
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
    voice: VoiceAvailability,
    recording: bool,
    draining: bool,
) -> Vec<Element<'static, HomeMessage>> {
    let mut controls = if recording {
        vec![recording_dot(), cancel_recording_control()]
    } else {
        vec![mic_control(voice, draining)]
    };
    controls.push(attach_control(draining));
    controls
}

fn mic_control(voice: VoiceAvailability, draining: bool) -> Element<'static, HomeMessage> {
    // The head is transcribing or the app is draining: a new recording would be rejected or lost.
    let mic_enabled = !voice.transcribing && !draining;
    composer_icon_button(
        lucide::mic::<iced::Theme, iced::Renderer>(),
        "record voice message",
        mic_enabled.then_some(HomeMessage::StartVoiceRecording),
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

/// Drops the running recording; the field keeps its text and attachments.
fn cancel_recording_control() -> Element<'static, HomeMessage> {
    composer_icon_button(
        lucide::circle_x::<iced::Theme, iced::Renderer>(),
        "cancel recording",
        Some(HomeMessage::StopVoiceRecordingDiscard),
    )
}

#[derive(Debug, Clone)]
pub(crate) enum HomeMessage {
    InputChanged(super::editor_widget::EditorAction),
    /// Pending attachments from a drop or paste: uploaded before they join the composer.
    Attach {
        attachments: Vec<super::attachment::PendingAttachment>,
        refused: Vec<String>,
    },
    /// The attachments finished uploading (or were refused).
    AttachmentsUploaded {
        generation: u64,
        attachments: Vec<super::attachment::Attachment>,
        refused: Vec<String>,
    },
    PickAttachments,
    AttachmentsPicked(Result<Option<Vec<std::path::PathBuf>>, String>),
    RemoveAttachment(usize),
    FocusComposerOnce,
    SendMessage,
    /// A send finished (or failed): `Ok` is the head's typed outcome; an `Err` gives the composer
    /// its text, files and bubble back.
    SendFinished {
        generation: u64,
        correlation: String,
        text: String,
        attachments: Vec<super::attachment::Attachment>,
        optimistic_id: Option<i64>,
        has_voice: bool,
        result: Result<ChatSendOutcome, String>,
    },
    /// The subscription's initial snapshot: the latest history page, typing and voice availability.
    ChatSnapshot(ChatSnapshot),
    /// A live event from the chat subscription.
    SurfaceEvent(SurfaceEvent),
    /// The subscription could not be started; shown as the history error banner.
    SubscriptionError(String),
    /// One head image finished loading (or failed); clears the in-flight marker and redraws.
    MediaFetched {
        key: HeadImageKey,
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
    /// The microphone opened (or failed to): the recorder joins the composer or a toast reports why.
    VoiceRecordingStarted {
        result: Result<Arc<ClientRecorder>, String>,
        generation: u64,
    },
    /// The recording hit its length cap and stopped capturing; `recorder` names the session.
    VoiceRecordingCapped {
        capped: bool,
        recorder: Arc<ClientRecorder>,
    },
    StopVoiceRecordingDiscard,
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
    /// Attachment uploads in flight; a send waits until none is left so no picked file is missed.
    uploads_in_flight: usize,
    /// Names the upload batch: bumped by a chat clear so a late upload does not join the fresh
    /// composer.
    uploads_gen: u64,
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
    /// The client-side microphone recording, from its start until it is stopped or discarded.
    recording: Option<Arc<ClientRecorder>>,
    /// The microphone is being opened off the UI thread; a second press waits for it.
    recording_starting: bool,
    /// Names the pending recording start so a clear or discard drops a late recorder.
    recording_gen: u64,
    /// A capped recording waits for an in-flight upload to finish before it is sent.
    capped_send_pending: bool,
    /// The head's cached voice availability, fed by the snapshot and `VoiceStatus` events.
    voice: VoiceAvailability,
    /// Head image keys being fetched now, so one picture is not requested twice.
    media_in_flight: HashSet<HeadImageKey>,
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
            uploads_in_flight: 0,
            uploads_gen: 0,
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
            recording: None,
            recording_starting: false,
            recording_gen: 0,
            capped_send_pending: false,
            voice: VoiceAvailability {
                model_present: false,
                model_loaded: false,
                transcribing: false,
            },
            media_in_flight: HashSet::new(),
        }
    }

    /// Open the app's own conversation: restore the draft; the subscription's snapshot loads the
    /// history.
    pub fn open(&mut self) -> Task<HomeMessage> {
        self.restore_draft();
        self.arm_composer_focus();
        Task::none()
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
        Task::perform(
            request_history(ChatHistoryQuery {
                limit: Some(HISTORY_PAGE),
                before: None,
                after: None,
                thread: None,
            }),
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
        // Never request past the ceiling: the last page may be shorter than a full page.
        let limit = HISTORY_PAGE.min(HISTORY_CEILING - self.loaded_history_rows);
        Task::perform(
            request_history(ChatHistoryQuery {
                limit: Some(limit),
                before: Some(oldest),
                after: None,
                thread: None,
            }),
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
                s.reconciles_with(msg)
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

    /// Reconcile a durable message with an optimistic placeholder carrying `correlation`: swaps in
    /// the real [`DisplayMessage`], marks the canonical id as seen and clears `sending`. A stored
    /// copy already on screen means the placeholder is removed instead. `None` when no placeholder
    /// matched.
    fn reconcile_optimistic(
        &mut self,
        message: &ChatMessage,
        correlation: Option<&str>,
    ) -> Option<Task<HomeMessage>> {
        let correlation = correlation?;
        let pos = self
            .messages
            .iter()
            .position(|m| m.is_optimistic && m.correlation.as_deref() == Some(correlation))?;
        if self.seen_ids.contains(&message.id) {
            self.messages.remove(pos);
            self.sending = false;
            return Some(self.maybe_snap());
        }
        let mut display = DisplayMessage::from(message.clone());
        // Keep the placeholder's reply target when the durable row carries none.
        if display.reply_to.is_none() {
            display.reply_to = self.messages[pos].reply_to;
        }
        self.messages[pos] = display;
        self.seen_ids.insert(message.id);
        self.sending = false;
        Some(self.maybe_snap())
    }

    /// Apply a row's new status to an on-screen bubble. Returns `true` when the row is loaded; a
    /// row outside the page is left alone (its status arrives with a history read).
    fn update_message_status(&mut self, message_id: i64, status: &str) -> bool {
        let Some(message) = self.messages.iter_mut().find(|m| m.id == message_id) else {
            return false;
        };
        message.status = (!status.is_empty()).then(|| status.to_string());
        true
    }

    /// Append a durable message unless its id was already seen.
    fn append_durable(&mut self, message: ChatMessage) -> bool {
        if self.try_dedup(message.id) {
            return false;
        }
        self.messages.push(DisplayMessage::from(message));
        true
    }

    /// Fetch every head image on screen that is neither cached nor already in flight, returning the
    /// tasks that report each result as [`HomeMessage::MediaFetched`].
    fn fetch_missing_images(&mut self) -> Task<HomeMessage> {
        let mut tasks = Vec::new();
        for message in &self.messages {
            for part in &message.parts {
                for attachment in &part.attachments {
                    let Some(super::media_markers::ImageSource::Head(key)) = &attachment.image
                    else {
                        continue;
                    };
                    if super::media_markers::head_image_cached(key)
                        || !self.media_in_flight.insert(key.clone())
                    {
                        continue;
                    }
                    let fetch_key = key.clone();
                    let msg_key = key.clone();
                    tasks.push(Task::perform(
                        async move { super::media_markers::fetch_image(fetch_key).await },
                        move |result| HomeMessage::MediaFetched {
                            key: msg_key.clone(),
                            result,
                        },
                    ));
                }
            }
        }
        Task::batch(tasks)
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
                    parts.push(super::media_markers::surface_body(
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
                    match msg.failed_caption() {
                        Some(caption) => column![
                            content,
                            text(caption)
                                .size(theme::TEXT_11)
                                .color(theme::STATUS_ERROR),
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

        let recording = self.recording.is_some();

        let controls: Vec<Element<'_, HomeMessage>> =
            composer_controls(self.voice, recording, draining);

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
        let mut subs = vec![iced::Subscription::run(chat_surface_stream)];

        // Subscribe the typing tick only while the user types, to avoid waking the runtime at 2 Hz
        // when idle.
        if self.typing {
            subs.push(iced::time::every(TYPING_TICK).map(|_| HomeMessage::TypingTick));
        }

        // The focus tick lives only until the composer has taken the keyboard.
        if self.pending_focus {
            subs.push(iced::time::every(FOCUS_TICK).map(|_| HomeMessage::FocusComposerOnce));
        }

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
            HomeMessage::AttachmentsUploaded {
                generation,
                attachments,
                refused,
            } => {
                if generation != self.uploads_gen {
                    let media_ids = attachments
                        .iter()
                        .map(|attachment| attachment.media.id.clone())
                        .collect();
                    return Task::batch([
                        Task::perform(super::surface_client::discard_media(media_ids), |()| {
                            HomeMessage::Noop
                        }),
                        refused_toast(&refused),
                    ]);
                }
                self.uploads_in_flight = self.uploads_in_flight.saturating_sub(1);
                let attached = self.attach_ready(attachments, &refused);
                Task::batch([attached, self.flush_capped_send()])
            }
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
                if index >= self.attachments.len() {
                    return Task::none();
                }
                let removed = self.attachments.remove(index);
                if self.in_flight() {
                    // A send in flight may still reference this media id; leave the staged upload
                    // for the temp sweep instead of discarding it under the send.
                    return Task::none();
                }
                Task::perform(
                    super::surface_client::discard_media(vec![removed.media.id]),
                    |()| HomeMessage::Noop,
                )
            }
            HomeMessage::FocusComposerOnce => {
                if !self.pending_focus {
                    return Task::none();
                }
                self.pending_focus = false;
                iced::widget::operation::focus(CHAT_COMPOSER_ID)
            }
            HomeMessage::SendMessage => self.send_message(),
            HomeMessage::SendFinished {
                generation,
                correlation,
                text,
                attachments,
                optimistic_id,
                has_voice,
                result,
            } => {
                if generation != self.sending_gen {
                    return Task::none();
                }
                let task = match result {
                    Ok(ChatSendOutcome::Accepted {
                        message,
                        correlation: returned_correlation,
                        duplicate: _,
                        resync,
                        notices: _,
                    }) => {
                        self.pending_reply = None;
                        let key = returned_correlation.as_deref().unwrap_or(&correlation);
                        let task =
                            if let Some(task) = self.reconcile_optimistic(&message, Some(key)) {
                                let fetch = self.fetch_missing_images();
                                Task::batch([task, fetch])
                            } else {
                                self.sending = false;
                                let appended = self.append_durable(message);
                                let mut tasks = vec![self.fetch_missing_images()];
                                if appended {
                                    tasks.push(self.maybe_snap());
                                }
                                Task::batch(tasks)
                            };
                        if resync {
                            Task::batch([task, self.refresh_history()])
                        } else {
                            task
                        }
                    }
                    Ok(ChatSendOutcome::UnknownAccount) => {
                        self.sending = false;
                        let restored = self.restore_send(
                            &text,
                            attachments,
                            optimistic_id,
                            Some(&correlation),
                        );
                        Task::batch([restored, Task::done(Self::send_refused_toast(has_voice))])
                    }
                    Err(error) => {
                        tracing::warn!(%error, "Home: failed to send message");
                        let restored = self.restore_send(
                            &text,
                            attachments,
                            optimistic_id,
                            Some(&correlation),
                        );
                        Task::batch([restored, Task::done(Self::send_refused_toast(has_voice))])
                    }
                };
                Task::batch([task, self.flush_capped_send()])
            }
            HomeMessage::ChatSnapshot(snapshot) => {
                self.history_error = None;
                self.replace_stored_history(snapshot.messages);
                self.typing = snapshot.typing;
                if snapshot.typing {
                    self.typing_tick_state = 0;
                }
                self.voice = snapshot.voice;
                Task::batch([self.maybe_snap(), self.fetch_missing_images()])
            }
            HomeMessage::SurfaceEvent(event) => self.apply_surface_event(event),
            HomeMessage::SubscriptionError(error) => {
                tracing::warn!(%error, "Home: chat subscription failed");
                self.history_error = Some(error);
                // The stream resubscribes with backoff on its own; load the history independently
                // so the page is not left empty until the next snapshot.
                self.refresh_history()
            }
            HomeMessage::MediaFetched { key, result } => {
                self.media_in_flight.remove(&key);
                if let Err(error) = result {
                    tracing::debug!(media_id = %key.media_id, %error, "Home: image could not be loaded");
                }
                Task::none()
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
                Task::batch([self.maybe_snap(), self.fetch_missing_images()])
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
                self.fetch_missing_images()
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
                // A recording in progress goes with the cleared conversation, including one whose
                // microphone is still opening.
                self.recording_gen = self.recording_gen.wrapping_add(1);
                self.recording_starting = false;
                if let Some(recorder) = self.recording.take() {
                    recorder.discard();
                }
                self.capped_send_pending = false;
                // A send in flight for the cleared conversation must not deliver into the fresh
                // one.
                self.sending_gen = self.sending_gen.wrapping_add(1);
                // An attachment upload in flight belongs to the cleared conversation too.
                self.uploads_gen = self.uploads_gen.wrapping_add(1);
                self.uploads_in_flight = 0;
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
                let clear_task = Task::perform(
                    async move {
                        // Fail-closed: a failed clear aborts the reload, so the session stays.
                        super::surface_client::request(SurfaceOp::ChatClear)
                            .await
                            .map(|_| ())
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
                if let Some(media_id) = super::media_markers::file_link_target(&url) {
                    let media_id = media_id.to_string();
                    Task::perform(
                        async move { crate::surface::link().open_media(media_id).await },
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
                self.flush_capped_send()
            }
            HomeMessage::StartVoiceRecording => {
                // A recording the composer already owns, or a head transcription, belongs to the
                // running flow: this press adds nothing.
                if self.recording.is_some() || self.in_flight() || self.voice.transcribing {
                    return Task::none();
                }
                self.recording_gen = self.recording_gen.wrapping_add(1);
                let generation = self.recording_gen;
                self.recording_starting = true;
                Task::perform(
                    async { ClientRecorder::start().await.map(Arc::new) },
                    move |result| HomeMessage::VoiceRecordingStarted { result, generation },
                )
            }
            HomeMessage::VoiceRecordingStarted { result, generation } => {
                if generation != self.recording_gen {
                    if let Ok(recorder) = result {
                        recorder.discard();
                    }
                    return Task::none();
                }
                self.recording_starting = false;
                match result {
                    Ok(recorder) => {
                        if self.recording.is_some() {
                            recorder.discard();
                            return Task::none();
                        }
                        self.recording = Some(Arc::clone(&recorder));
                        let wait = Arc::clone(&recorder);
                        Task::perform(async move { wait.capped().await }, move |capped| {
                            HomeMessage::VoiceRecordingCapped {
                                capped,
                                recorder: Arc::clone(&recorder),
                            }
                        })
                    }
                    Err(error) => Task::done(HomeMessage::Toast(ToastMessage::Error(error))),
                }
            }
            HomeMessage::VoiceRecordingCapped { capped, recorder } => {
                if !capped
                    || !self
                        .recording
                        .as_ref()
                        .is_some_and(|current| Arc::ptr_eq(current, &recorder))
                {
                    return Task::none();
                }
                // An upload still in flight: send once it lands instead of claiming to send now.
                if self.uploads_in_flight > 0 || self.in_flight() {
                    self.capped_send_pending = true;
                    return Task::none();
                }
                self.send_capped_recording()
            }
            HomeMessage::StopVoiceRecordingDiscard => {
                self.capped_send_pending = false;
                self.recording_gen = self.recording_gen.wrapping_add(1);
                self.recording_starting = false;
                if let Some(recorder) = self.recording.take() {
                    recorder.discard();
                }
                Task::none()
            }
            HomeMessage::DragWindow | HomeMessage::Noop => Task::none(),
        }
    }

    /// Apply one chat subscription event idempotently: reconcile an optimistic send by correlation,
    /// update an existing row's status in place, append a fresh row, update typing and voice
    /// availability, or resync on a gap.
    fn apply_surface_event(&mut self, event: SurfaceEvent) -> Task<HomeMessage> {
        match event {
            SurfaceEvent::ChatMessage {
                message,
                correlation,
            } => {
                if let Some(task) = self.reconcile_optimistic(&message, correlation.as_deref()) {
                    let fetch = self.fetch_missing_images();
                    return Task::batch([task, fetch]);
                }
                // A same-id event updates an on-screen row in place instead of reappending it.
                if self.update_message_status(message.id, &message.status) {
                    return Task::none();
                }
                let appended = self.append_durable(message);
                if !appended {
                    return Task::none();
                }
                Task::batch([self.maybe_snap(), self.fetch_missing_images()])
            }
            SurfaceEvent::ChatMessageStatus { message_id, status } => {
                self.update_message_status(message_id, &status);
                Task::none()
            }
            SurfaceEvent::ChatTyping { typing } => {
                self.typing = typing;
                if typing {
                    self.typing_tick_state = 0;
                }
                Task::none()
            }
            SurfaceEvent::ChatResync => {
                // Resync through the one load path; clearing `sending` and `typing` is the safety
                // net for a response the lag swallowed.
                self.sending = false;
                self.typing = false;
                self.refresh_history()
            }
            SurfaceEvent::VoiceStatus { availability } => {
                self.voice = availability;
                Task::none()
            }
            SurfaceEvent::TicketUpserted { .. }
            | SurfaceEvent::TicketDeleted { .. }
            | SurfaceEvent::BoardResync
            | SurfaceEvent::ActiveAgents { .. } => Task::none(),
        }
    }

    /// Send button or Enter. While a recording owns the field, the press belongs to its message.
    fn send_message(&mut self) -> Task<HomeMessage> {
        if self.recording.is_some() {
            return self.send_voice_message();
        }
        let (text, attachments) = match self.take_composer_content(false) {
            Ok(taken) => taken,
            Err(task) => return task,
        };
        self.send_taken(text, attachments)
    }

    /// A press while a recording owns the field: stop the recorder, upload its WAV to the head,
    /// then send the typed text, the recording and the attachments as one message. No optimistic
    /// bubble: the head transcribes and posts the durable row.
    fn send_voice_message(&mut self) -> Task<HomeMessage> {
        let Some(recorder) = self.recording.take() else {
            return Task::none();
        };
        let (text, attachments) = match self.take_composer_content(true) {
            Ok(taken) => taken,
            Err(task) => {
                self.recording = Some(recorder);
                return task;
            }
        };
        self.capped_send_pending = false;
        let correlation = crate::generate_id();
        let reply_to = self.pending_reply.as_ref().map(|reply| reply.id);
        let media_refs: Vec<MediaRef> = attachments.iter().map(|a| a.media.clone()).collect();
        self.sending = true;
        let timeout = self.sending_timeout_task(VOICE_SEND_TIMEOUT);
        let generation = self.sending_gen;
        let send_correlation = correlation.clone();
        let msg_correlation = correlation;
        let send_text = text.clone();
        let msg_text = text;
        let msg_attachments = attachments;
        let send = Task::perform(
            async move {
                let wav = recorder.stop().await;
                let voice_ref =
                    super::surface_client::request(SurfaceOp::MediaUpload(MediaUpload {
                        kind: MediaKind::Voice,
                        name: "voice.wav".to_string(),
                        mime: None,
                        bytes: wav,
                    }))
                    .await?
                    .into_media_upload()?;
                let mut media = vec![voice_ref];
                media.extend(media_refs);
                super::surface_client::request(SurfaceOp::ChatSend(ChatSendRequest {
                    parts: vec![crate::surface::ChatSendPart {
                        text: send_text,
                        media,
                        ..crate::surface::ChatSendPart::default()
                    }],
                    reply_to,
                    idempotency_key: Some(send_correlation.clone()),
                    channel: Some("gui".to_string()),
                    correlation: Some(send_correlation),
                    ..ChatSendRequest::default()
                }))
                .await?
                .into_chat_send()
            },
            move |result| HomeMessage::SendFinished {
                generation,
                correlation: msg_correlation.clone(),
                text: msg_text.clone(),
                attachments: msg_attachments.clone(),
                optimistic_id: None,
                has_voice: true,
                result,
            },
        );
        Task::batch([timeout, send])
    }

    /// Send a capped recording once the composer has nothing in flight, if one is waiting.
    fn flush_capped_send(&mut self) -> Task<HomeMessage> {
        if self.capped_send_pending && self.uploads_in_flight == 0 && !self.in_flight() {
            return self.send_capped_recording();
        }
        Task::none()
    }

    /// Auto-send a recording that reached its length cap, with the one warning toast.
    fn send_capped_recording(&mut self) -> Task<HomeMessage> {
        self.capped_send_pending = false;
        let send = self.send_voice_message();
        if !self.sending {
            return send;
        }
        Task::batch([
            send,
            Task::done(HomeMessage::Toast(ToastMessage::Warning(
                "Voice recording reached the maximum length — sending it now.".to_string(),
            ))),
        ])
    }

    /// Take the composer's content for a send: validate it and empty the field. `has_voice` says
    /// the send carries a dictated part, content on its own.
    fn take_composer_content(
        &mut self,
        has_voice: bool,
    ) -> Result<(String, Vec<super::attachment::Attachment>), Task<HomeMessage>> {
        if self.uploads_in_flight > 0 {
            return Err(Task::done(HomeMessage::Toast(ToastMessage::Warning(
                "Attachments are still uploading — try again in a moment.".to_string(),
            ))));
        }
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

    /// Hand a validated send to the surface: push the optimistic bubble, arm the timeout guard and
    /// request the send with a fresh correlation/idempotency key.
    fn send_taken(
        &mut self,
        text: String,
        attachments: Vec<super::attachment::Attachment>,
    ) -> Task<HomeMessage> {
        let correlation = crate::generate_id();
        let reply_to_row = self.pending_reply.as_ref().map(|reply| reply.id);
        let media_refs: Vec<MediaRef> = attachments.iter().map(|a| a.media.clone()).collect();
        let optimistic_id = self.fresh_optimistic_id();
        self.messages.push(optimistic_message(
            optimistic_id,
            &text,
            media_refs.clone(),
            reply_to_row,
            correlation.clone(),
        ));
        self.sending = true;
        let timeout = self.sending_timeout_task(SEND_TIMEOUT);
        let generation = self.sending_gen;
        let fetch = self.fetch_missing_images();
        let send_correlation = correlation.clone();
        let msg_correlation = correlation;
        let send_text = text.clone();
        let msg_text = text;
        let msg_attachments = attachments;
        let send = Task::perform(
            async move {
                super::surface_client::request(SurfaceOp::ChatSend(ChatSendRequest {
                    parts: vec![crate::surface::ChatSendPart {
                        text: send_text,
                        media: media_refs,
                        ..crate::surface::ChatSendPart::default()
                    }],
                    reply_to: reply_to_row,
                    idempotency_key: Some(send_correlation.clone()),
                    channel: Some("gui".to_string()),
                    correlation: Some(send_correlation),
                    ..ChatSendRequest::default()
                }))
                .await?
                .into_chat_send()
            },
            move |result| HomeMessage::SendFinished {
                generation,
                correlation: msg_correlation.clone(),
                text: msg_text.clone(),
                attachments: msg_attachments.clone(),
                optimistic_id: Some(optimistic_id),
                has_voice: false,
                result,
            },
        );
        Task::batch([timeout, self.maybe_snap(), fetch, send])
    }

    /// Whether a send is in flight: the composer stays locked until its outcome arrives.
    fn in_flight(&self) -> bool {
        self.sending || self.recording_starting
    }

    fn restore_attachments(&mut self, mut attachments: Vec<super::attachment::Attachment>) {
        attachments.append(&mut self.attachments);
        self.attachments = attachments;
    }

    /// Give a send that never went out back: the attachments, the typed text when nothing was typed
    /// since (as a draft too), and no optimistic bubble left.
    fn restore_send(
        &mut self,
        text: &str,
        attachments: Vec<super::attachment::Attachment>,
        optimistic_id: Option<i64>,
        correlation: Option<&str>,
    ) -> Task<HomeMessage> {
        self.sending = false;
        self.restore_attachments(attachments);
        self.messages.retain(|message| {
            !(message.is_optimistic
                && (Some(message.id) == optimistic_id
                    || correlation.is_some_and(|key| message.correlation.as_deref() == Some(key))))
        });
        if !self.editor_content.text().is_empty() {
            return Task::none();
        }
        self.editor_content.set_text(text);
        self.capture_draft()
    }

    /// Upload the pending attachments off the update thread; [`HomeMessage::AttachmentsUploaded`]
    /// joins the ready ones to the composer and reports the refused.
    fn attach(
        &mut self,
        attachments: Vec<super::attachment::PendingAttachment>,
        refused: &[String],
    ) -> Task<HomeMessage> {
        if attachments.is_empty() {
            return refused_toast(refused);
        }
        self.uploads_in_flight += 1;
        let generation = self.uploads_gen;
        let refused = refused.to_vec();
        Task::perform(
            super::attachment::upload(attachments),
            move |(attachments, more_refused)| HomeMessage::AttachmentsUploaded {
                generation,
                attachments,
                refused: [refused.as_slice(), more_refused.as_slice()].concat(),
            },
        )
    }

    /// Join uploaded attachments to the composer and report any refusals.
    fn attach_ready(
        &mut self,
        attachments: Vec<super::attachment::Attachment>,
        refused: &[String],
    ) -> Task<HomeMessage> {
        self.attachments.extend(attachments);
        refused_toast(refused)
    }

    fn send_refused_toast(has_voice: bool) -> HomeMessage {
        if has_voice {
            HomeMessage::Toast(ToastMessage::Warning(
                "The message could not be sent. The voice part was not sent and cannot be restored."
                    .to_string(),
            ))
        } else {
            HomeMessage::Toast(ToastMessage::Error(
                "The message could not be sent. Try again.".to_string(),
            ))
        }
    }

    /// Arm the `SendingTimeout` guard: auto-clear `sending` if it stays true, the generation
    /// stopping a stale timeout from clearing a new send.
    fn sending_timeout_task(&mut self, timeout: std::time::Duration) -> Task<HomeMessage> {
        self.sending_gen = self.sending_gen.wrapping_add(1);
        let generation = self.sending_gen;
        Task::perform(
            async move {
                tokio::time::sleep(timeout).await;
                HomeMessage::SendingTimeout(generation)
            },
            |msg| msg,
        )
    }
}

/// Stream producer for the chat subscription: its snapshot first, then every surface event. A
/// subscribe failure becomes a message that shows the error.
fn chat_surface_stream() -> impl futures_util::Stream<Item = HomeMessage> + 'static {
    super::surface_client::subscribe(
        SubscriptionTopic::Chat,
        SurfaceSnapshot::into_chat,
        HomeMessage::ChatSnapshot,
        HomeMessage::SurfaceEvent,
        HomeMessage::SubscriptionError,
    )
}

#[cfg(test)]
mod tests {
    use super::super::editor_widget::{EditorAction, EditorBuffer};
    use super::super::highlight::HighlightLanguage;
    use super::*;

    fn make_home_state() -> HomeState {
        let mut state = HomeState::new();
        // Hermetic draft store bound to a throwaway temp dir so tests never touch the real draft
        // file.
        state.drafts = hermetic_draft_store();
        state
    }

    fn surface_message(
        id: i64,
        content: &str,
        direction: ChatDirection,
        timestamp: &str,
    ) -> ChatMessage {
        ChatMessage {
            id,
            direction,
            role: None,
            created_at: timestamp.to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: id,
            parts: vec![MessagePart {
                text: content.to_string(),
                media: Vec::new(),
            }],
        }
    }

    fn stored_entry(id: i64, content: &str) -> ChatMessage {
        surface_message(
            id,
            content,
            ChatDirection::User,
            "2026-01-01T00:00:00+00:00",
        )
    }

    fn timestamped_entry(id: i64, content: &str, timestamp: &str) -> ChatMessage {
        surface_message(id, content, ChatDirection::User, timestamp)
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
    fn surface_parts_render_separately_and_never_show_the_service_separator() {
        let message = ChatMessage {
            id: 1,
            direction: ChatDirection::Agent,
            role: Some("assistant".to_string()),
            created_at: "2026-01-01T00:00:00+00:00".to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: 1,
            parts: vec![
                MessagePart {
                    text: "first".to_string(),
                    media: Vec::new(),
                },
                MessagePart {
                    text: "second".to_string(),
                    media: Vec::new(),
                },
                MessagePart {
                    text: "third".to_string(),
                    media: Vec::new(),
                },
            ],
        };
        let message = DisplayMessage::from(message);
        let texts: Vec<&str> = message
            .parts
            .iter()
            .map(|part| part.text.as_str())
            .collect();
        assert_eq!(texts, ["first", "second", "third"]);
        assert_eq!(message.content, "first\n\n---\n\nsecond\n\n---\n\nthird");
        assert!(
            !message.content.contains("--- next message ---"),
            "copying a message never copies the hidden service separator"
        );
        assert_eq!(
            message.text_for_quote,
            normalize_reply_text(&message.content)
        );
    }

    #[test]
    fn optimistic_ids_are_negative_and_replaced_by_correlation() {
        let mut state = make_home_state();
        let opt = state.fresh_optimistic_id();
        assert_eq!(opt, -1);
        assert_eq!(state.fresh_optimistic_id(), -2);
        state.messages.push(optimistic_message(
            opt,
            "hello",
            Vec::new(),
            None,
            "corr-1".to_string(),
        ));
        state.sending = true;
        let event = HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessage {
            message: surface_message(
                42,
                "hello",
                ChatDirection::User,
                "2026-01-01T10:00:01+00:00",
            ),
            correlation: Some("corr-1".to_string()),
        });
        let _ = state.update(event);
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].id, 42);
        assert!(!state.messages[0].is_optimistic);
        assert!(state.seen_ids.contains(&42));
        assert!(!state.sending);

        // Already seen: the placeholder goes instead of doubling the row.
        state.sending = true;
        state.messages.push(optimistic_message(
            -2,
            "dup",
            Vec::new(),
            None,
            "corr-2".to_string(),
        ));
        state.seen_ids.insert(43);
        let event = HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessage {
            message: surface_message(43, "dup", ChatDirection::User, "2026-01-01T10:00:02+00:00"),
            correlation: Some("corr-2".to_string()),
        });
        let _ = state.update(event);
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].id, 42);
        assert!(!state.sending);
    }

    #[test]
    fn live_messages_dedup_by_id_and_typing_and_voice_follow_events() {
        let mut state = make_home_state();
        let message = || {
            surface_message(
                5,
                "answer",
                ChatDirection::Agent,
                "2026-01-01T00:00:00+00:00",
            )
        };
        for _ in 0..2 {
            let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessage {
                message: message(),
                correlation: None,
            }));
        }
        assert_eq!(state.messages.len(), 1, "a repeated id is appended once");

        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatTyping {
            typing: true,
        }));
        assert!(state.typing);
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatTyping {
            typing: false,
        }));
        assert!(!state.typing);

        let availability = VoiceAvailability {
            model_present: true,
            model_loaded: true,
            transcribing: true,
        };
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::VoiceStatus {
            availability,
        }));
        assert_eq!(state.voice, availability);
    }

    #[test]
    fn chat_resync_clears_typing_and_sending() {
        let mut state = make_home_state();
        state.sending = true;
        state.typing = true;
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatResync));
        assert!(!state.typing && !state.sending);
    }

    #[test]
    fn chat_snapshot_replaces_history_and_sets_state() {
        let mut state = make_home_state();
        state.history_error = Some("old error".to_string());
        let availability = VoiceAvailability {
            model_present: true,
            model_loaded: false,
            transcribing: false,
        };
        let snapshot = ChatSnapshot {
            messages: vec![stored_entry(1, "hello")],
            typing: true,
            voice: availability,
        };
        let _ = state.update(HomeMessage::ChatSnapshot(snapshot));
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].content, "hello");
        assert!(state.history_error.is_none());
        assert!(state.typing);
        assert_eq!(state.voice, availability);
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

        // A superseded generation is dropped.
        let superseded = generation.wrapping_sub(1);
        let _ = state.update(HomeMessage::OlderLoaded {
            entries: vec![stored_entry(69, "stale")],
            generation: superseded,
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
    fn system_messages_map_to_the_system_direction_and_keep_typing() {
        let mut state = make_home_state();
        state.sending = true;
        state.typing = true;
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessage {
            message: ChatMessage {
                id: 12,
                direction: ChatDirection::System,
                role: Some("assistant".to_string()),
                created_at: crate::db::now(),
                finished_at: None,
                channel: "gui".to_string(),
                status: String::new(),
                reply_to: None,
                thread: 12,
                parts: vec![MessagePart {
                    text: "system notice".to_string(),
                    media: Vec::new(),
                }],
            },
            correlation: None,
        }));
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].direction, ChatDirection::System);
        assert_eq!(state.messages[0].role.as_deref(), Some("assistant"));
        assert!(
            state.typing,
            "a mid-turn notice leaves the working indicator"
        );

        let mut user = surface_message(
            6,
            "done text",
            ChatDirection::User,
            "2026-01-01T00:00:02+00:00",
        );
        for status in ["queued", "running", "done", "stopped", ""] {
            user.status = status.to_string();
            assert_eq!(
                DisplayMessage::from(user.clone()).failed_caption(),
                None,
                "the {status:?} state shows no caption"
            );
        }
        user.status = "failed".to_string();
        let display = DisplayMessage::from(user);
        assert_eq!(display.status.as_deref(), Some("failed"));
        assert_eq!(display.failed_caption(), Some("failed"));
    }

    #[test]
    fn live_status_events_update_the_existing_bubble_in_place() {
        let mut state = make_home_state();
        let mut first = surface_message(
            7,
            "will fail",
            ChatDirection::User,
            "2026-01-01T00:00:00+00:00",
        );
        first.status = "queued".to_string();
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessage {
            message: first,
            correlation: None,
        }));
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].failed_caption(), None);

        // A status event updates the loaded row without appending a second one.
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessageStatus {
            message_id: 7,
            status: "failed".to_string(),
        }));
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].status.as_deref(), Some("failed"));
        assert_eq!(state.messages[0].failed_caption(), Some("failed"));

        // A same-id message event is applied as an in-place update too, not a duplicate row.
        let mut done = surface_message(
            7,
            "will fail",
            ChatDirection::User,
            "2026-01-01T00:00:00+00:00",
        );
        done.status = "done".to_string();
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessage {
            message: done,
            correlation: None,
        }));
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].failed_caption(), None);

        // A row outside the loaded page is left alone.
        let _ = state.update(HomeMessage::SurfaceEvent(SurfaceEvent::ChatMessageStatus {
            message_id: 999,
            status: "failed".to_string(),
        }));
        assert_eq!(state.messages.len(), 1);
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
    fn send_message_sends_only_non_blank_text_and_shows_an_optimistic_bubble() {
        for (name, text) in [("empty content", ""), ("whitespace-only content", "   ")] {
            let mut state = make_home_state();
            state.editor_content = EditorBuffer::with_text(text, Some(HighlightLanguage::Markdown));
            let _task = state.send_message();
            assert!(!state.sending, "case {name}: not left sending");
            assert_eq!(state.editor_content.text(), text, "case {name}: unchanged");
            assert!(
                !state.messages.iter().any(|m| m.is_optimistic),
                "case {name}: no optimistic bubble"
            );
        }

        let mut state = make_home_state();
        state.editor_content =
            EditorBuffer::with_text("hello world", Some(HighlightLanguage::Markdown));
        let _task = state.send_message();
        assert!(state.sending);
        assert_eq!(state.editor_content.text(), "");
        assert_eq!(state.messages.len(), 1);
        assert!(state.messages[0].is_optimistic);
        assert_eq!(state.messages[0].content, "hello world");
        assert!(state.messages[0].correlation.is_some());
    }

    #[test]
    fn optimistic_bubble_carries_media_labels_and_refs() {
        let mut state = make_home_state();
        let media = MediaRef {
            id: "m1".to_string(),
            kind: MediaKind::Image,
            name: "photo.png".to_string(),
            mime: Some("image/png".to_string()),
            size: 3,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        state.attachments = vec![super::super::attachment::Attachment {
            media,
            preview: super::super::attachment::Preview::None,
        }];
        state.editor_content = EditorBuffer::with_text("look", Some(HighlightLanguage::Markdown));
        let _task = state.send_message();
        assert_eq!(state.messages.len(), 1);
        let bubble = &state.messages[0];
        assert_eq!(bubble.content, "🖼️ photo.png\nlook");
        assert_eq!(bubble.parts[0].attachments.len(), 1);
        assert_eq!(bubble.parts[0].attachments[0].media.id, "m1");
        assert_eq!(
            bubble.parts[0].attachments[0].image,
            Some(super::super::media_markers::ImageSource::Head(
                HeadImageKey {
                    media_id: "m1".to_string(),
                    modified: 0,
                }
            ))
        );
    }

    #[test]
    fn send_finished_reconciles_or_restores_the_composer() {
        let mut state = make_home_state();
        state.sending = true;
        state.sending_gen = 7;
        state.messages.push(optimistic_message(
            -1,
            "hello",
            Vec::new(),
            None,
            "corr-a".to_string(),
        ));
        let accepted = ChatSendOutcome::Accepted {
            message: surface_message(9, "hello", ChatDirection::User, "2026-01-01T00:00:01+00:00"),
            correlation: Some("corr-a".to_string()),
            duplicate: false,
            resync: false,
            notices: Vec::new(),
        };
        let _ = state.update(HomeMessage::SendFinished {
            generation: 7,
            correlation: "corr-a".to_string(),
            text: "hello".to_string(),
            attachments: Vec::new(),
            optimistic_id: Some(-1),
            has_voice: false,
            result: Ok(accepted),
        });
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].id, 9);
        assert!(!state.messages[0].is_optimistic);
        assert!(!state.sending);
        assert!(state.pending_reply.is_none());

        // A failed send gives the composer its text and removes the bubble.
        state.sending = true;
        state.sending_gen = 8;
        state.messages.push(optimistic_message(
            -2,
            "retry me",
            Vec::new(),
            None,
            "corr-b".to_string(),
        ));
        let _ = state.update(HomeMessage::SendFinished {
            generation: 8,
            correlation: "corr-b".to_string(),
            text: "retry me".to_string(),
            attachments: Vec::new(),
            optimistic_id: Some(-2),
            has_voice: false,
            result: Err("network down".to_string()),
        });
        assert_eq!(state.messages.len(), 1, "the failed bubble goes");
        assert_eq!(state.editor_content.text(), "retry me");
        assert!(!state.sending);
    }

    #[test]
    fn unknown_account_restores_the_composer() {
        let mut state = make_home_state();
        state.sending = true;
        state.sending_gen = 3;
        let _ = state.update(HomeMessage::SendFinished {
            generation: 3,
            correlation: "corr-voice".to_string(),
            text: "typed".to_string(),
            attachments: Vec::new(),
            optimistic_id: None,
            has_voice: true,
            result: Ok(ChatSendOutcome::UnknownAccount),
        });
        assert!(!state.sending);
        assert_eq!(state.editor_content.text(), "typed");
    }

    #[test]
    fn media_fetched_clears_the_in_flight_marker() {
        let mut state = make_home_state();
        let key = HeadImageKey {
            media_id: "m1".to_string(),
            modified: 0,
        };
        state.media_in_flight.insert(key.clone());
        let _ = state.update(HomeMessage::MediaFetched {
            key,
            result: Ok(()),
        });
        assert!(state.media_in_flight.is_empty());
    }

    #[test]
    fn pending_media_send_reconciles_after_the_stored_copy_renames_the_media() {
        let mut state = make_home_state();
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        let optimistic_media = MediaRef {
            id: "m-upload".to_string(),
            kind: MediaKind::Image,
            name: "photo.png".to_string(),
            mime: Some("image/png".to_string()),
            size: 3,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        let mut pending = optimistic_message(
            -1,
            "look",
            vec![optimistic_media],
            None,
            "corr-media".to_string(),
        );
        pending.timestamp = Some(SENT.to_string());
        state.messages.push(pending);
        let stored = ChatMessage {
            id: 9,
            direction: ChatDirection::User,
            role: None,
            created_at: LATER.to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: 9,
            parts: vec![MessagePart {
                text: "look".to_string(),
                media: vec![MediaRef {
                    id: "m-copy".to_string(),
                    kind: MediaKind::Image,
                    name: "upload_123.png".to_string(),
                    mime: Some("image/png".to_string()),
                    size: 3,
                    modified: 0,
                    source: crate::surface::MediaSource::Head,
                }],
            }],
        };
        let generation = state.history_gen;
        let _ = state.update(HomeMessage::HistoryLoaded {
            entries: vec![stored],
            generation,
        });
        assert_eq!(state.messages.len(), 1);
        assert_eq!(state.messages[0].id, 9);
        assert!(!state.messages[0].is_optimistic);
    }

    #[test]
    fn pending_media_send_does_not_reconcile_with_a_text_only_message() {
        let mut state = make_home_state();
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        let optimistic_media = MediaRef {
            id: "m-upload".to_string(),
            kind: MediaKind::Image,
            name: "photo.png".to_string(),
            mime: Some("image/png".to_string()),
            size: 3,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        let mut pending = optimistic_message(
            -1,
            "look",
            vec![optimistic_media],
            None,
            "corr-media".to_string(),
        );
        pending.timestamp = Some(SENT.to_string());
        state.messages.push(pending);
        let stored = ChatMessage {
            id: 9,
            direction: ChatDirection::User,
            role: None,
            created_at: LATER.to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: 9,
            parts: vec![MessagePart {
                text: "look".to_string(),
                media: Vec::new(),
            }],
        };
        let generation = state.history_gen;
        let _ = state.update(HomeMessage::HistoryLoaded {
            entries: vec![stored],
            generation,
        });
        assert_eq!(
            state.messages.len(),
            2,
            "the pending media send keeps its bubble"
        );
        assert!(state.messages.iter().any(|m| m.is_optimistic));
    }

    #[test]
    fn pending_media_send_does_not_reconcile_with_an_annotated_text_only_message() {
        let mut state = make_home_state();
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        let optimistic_media = MediaRef {
            id: "m-upload".to_string(),
            kind: MediaKind::Image,
            name: "photo.png".to_string(),
            mime: Some("image/png".to_string()),
            size: 3,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        let mut pending = optimistic_message(
            -1,
            "look",
            vec![optimistic_media],
            None,
            "corr-media".to_string(),
        );
        pending.timestamp = Some(SENT.to_string());
        state.messages.push(pending);
        let stored = ChatMessage {
            id: 10,
            direction: ChatDirection::User,
            role: None,
            created_at: LATER.to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: 10,
            parts: vec![MessagePart {
                text: "Note: an annotation\n\nlook".to_string(),
                media: Vec::new(),
            }],
        };
        let generation = state.history_gen;
        let _ = state.update(HomeMessage::HistoryLoaded {
            entries: vec![stored],
            generation,
        });
        assert_eq!(
            state.messages.len(),
            2,
            "an annotated text-only message never absorbs a pending media send"
        );
        assert!(state.messages.iter().any(|m| m.is_optimistic));
    }

    #[test]
    fn clearing_the_chat_discards_a_late_attachment_upload() {
        let mut state = make_home_state();
        state.uploads_in_flight = 1;
        let _ = state.update(HomeMessage::ClearChat);
        assert_eq!(state.uploads_in_flight, 0);
        let stale_generation = state.uploads_gen.wrapping_sub(1);
        let attachment = super::super::attachment::Attachment {
            media: MediaRef {
                id: "m-upload".to_string(),
                kind: MediaKind::File,
                name: "note.txt".to_string(),
                mime: None,
                size: 3,
                modified: 0,
                source: crate::surface::MediaSource::Head,
            },
            preview: super::super::attachment::Preview::None,
        };
        let _ = state.update(HomeMessage::AttachmentsUploaded {
            generation: stale_generation,
            attachments: vec![attachment],
            refused: Vec::new(),
        });
        assert!(
            state.attachments.is_empty(),
            "a stale upload does not join the fresh composer"
        );
    }

    #[test]
    fn pending_text_only_send_does_not_reconcile_with_a_media_message() {
        let mut state = make_home_state();
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        let mut pending = optimistic_message(-1, "look", Vec::new(), None, "corr-text".to_string());
        pending.timestamp = Some(SENT.to_string());
        state.messages.push(pending);
        let stored = ChatMessage {
            id: 12,
            direction: ChatDirection::User,
            role: None,
            created_at: LATER.to_string(),
            finished_at: None,
            channel: "gui".to_string(),
            status: String::new(),
            reply_to: None,
            thread: 12,
            parts: vec![MessagePart {
                text: "look".to_string(),
                media: vec![MediaRef {
                    id: "m-copy".to_string(),
                    kind: MediaKind::Image,
                    name: "photo.png".to_string(),
                    mime: Some("image/png".to_string()),
                    size: 3,
                    modified: 0,
                    source: crate::surface::MediaSource::Head,
                }],
            }],
        };
        let generation = state.history_gen;
        let _ = state.update(HomeMessage::HistoryLoaded {
            entries: vec![stored],
            generation,
        });
        assert_eq!(
            state.messages.len(),
            2,
            "the pending text-only send keeps its bubble"
        );
        assert!(state.messages.iter().any(|m| m.is_optimistic));
    }

    #[test]
    fn pending_file_send_reconciles_when_enrichment_prepends_an_annotation() {
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        let file = MediaRef {
            id: "m-upload".to_string(),
            kind: MediaKind::File,
            name: "note.txt".to_string(),
            mime: Some("text/plain".to_string()),
            size: 3,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        for (typed, stored_text) in [
            ("look", "[File note.txt: extracted text follows]\n\nlook"),
            ("", "[File note.txt: extracted text follows]"),
        ] {
            let mut state = make_home_state();
            let mut pending =
                optimistic_message(-1, typed, vec![file.clone()], None, "corr-file".to_string());
            pending.timestamp = Some(SENT.to_string());
            state.messages.push(pending);
            let stored = ChatMessage {
                id: 11,
                direction: ChatDirection::User,
                role: None,
                created_at: LATER.to_string(),
                finished_at: None,
                channel: "gui".to_string(),
                status: String::new(),
                reply_to: None,
                thread: 11,
                parts: vec![MessagePart {
                    text: stored_text.to_string(),
                    media: vec![MediaRef {
                        id: "m-copy".to_string(),
                        kind: MediaKind::File,
                        name: "upload_123.txt".to_string(),
                        mime: Some("text/plain".to_string()),
                        size: 3,
                        modified: 0,
                        source: crate::surface::MediaSource::Head,
                    }],
                }],
            };
            let generation = state.history_gen;
            let _ = state.update(HomeMessage::HistoryLoaded {
                entries: vec![stored],
                generation,
            });
            assert_eq!(state.messages.len(), 1, "typed {typed:?}");
            assert_eq!(state.messages[0].id, 11);
            assert!(!state.messages[0].is_optimistic);
        }
    }

    #[test]
    fn pending_media_send_reconciles_when_enrichment_adds_or_drops_media() {
        const SENT: &str = "2026-01-01T10:00:00.000000000+00:00";
        const LATER: &str = "2026-01-01T10:00:05.000000000+00:00";
        let media = |id: &str, kind: MediaKind, name: &str| MediaRef {
            id: id.to_string(),
            kind,
            name: name.to_string(),
            mime: None,
            size: 3,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        let cases = [
            (
                "look",
                media("m-file", MediaKind::File, "note.txt"),
                "[File note.txt: extracted text follows]\n\nlook",
                vec![
                    media("m-copy", MediaKind::File, "upload_1.txt"),
                    media("m-img", MediaKind::Image, "page.png"),
                ],
            ),
            (
                "listen",
                media("m-audio", MediaKind::Audio, "note.mp3"),
                "transcribed\n\nlisten",
                Vec::new(),
            ),
        ];
        for (typed, pending_media, stored_text, stored_media) in cases {
            let mut state = make_home_state();
            let mut pending =
                optimistic_message(-1, typed, vec![pending_media], None, "corr".to_string());
            pending.timestamp = Some(SENT.to_string());
            state.messages.push(pending);
            let stored = ChatMessage {
                id: 21,
                direction: ChatDirection::User,
                role: None,
                created_at: LATER.to_string(),
                finished_at: None,
                channel: "gui".to_string(),
                status: String::new(),
                reply_to: None,
                thread: 21,
                parts: vec![MessagePart {
                    text: stored_text.to_string(),
                    media: stored_media,
                }],
            };
            let generation = state.history_gen;
            let _ = state.update(HomeMessage::HistoryLoaded {
                entries: vec![stored],
                generation,
            });
            assert_eq!(state.messages.len(), 1, "typed {typed:?}");
            assert_eq!(state.messages[0].id, 21);
        }
    }
}
