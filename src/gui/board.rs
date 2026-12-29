use std::collections::HashSet;

use crate::pipeline::board::{TicketComment, TicketLabel};
use crate::surface::{
    BoardFilter, BoardSnapshot, CommitStats, SubscriptionTopic, SurfaceEvent, SurfaceOp,
    SurfaceSnapshot, Ticket, TicketPhase,
};

use iced::widget::{Column, Row, Space, button, column, container, markdown, row, text, tooltip};
use iced::{Alignment, Element, Length, Task};

use iced_fonts::lucide;

use super::common::MAX_INPUT_CHARS;
use super::dialog;
use super::theme;
use super::widgets::{
    self, PILL_COMPACT, PILL_MODAL, PillMetrics, badge_pill, diff_stats_row, selectable_text,
    tooltip_hint,
};

#[derive(Debug, Clone)]
#[expect(clippy::large_enum_variant)]
pub(crate) enum BoardMessage {
    Refreshed {
        tickets: Vec<Ticket>,
        generation: u64,
    },
    /// A failed board read, carrying the board generation captured at dispatch so a stale failure
    /// is dropped.
    RefreshError {
        error: String,
        generation: u64,
    },
    /// The subscription's snapshot: replaces on recovery, otherwise merges by freshness.
    Snapshot(BoardSnapshot),
    /// The subscription could not be started; shown as the board load error.
    SubscriptionError(String),
    /// A live event from the board subscription.
    SurfaceEvent(SurfaceEvent),
    TicketDetails(Box<Ticket>),
    DetailError(String),
    /// CDC-driven re-fetch of the open ticket detail ([`BoardState::refresh_selected_ticket`]).
    /// Unlike `TicketDetails`, it is non-destructive: an in-progress comment draft survives.
    TicketDetailsRefreshed(u64, Box<Ticket>),
    /// The CDC-driven detail refresh failed. Kept separate from `DetailError` so a stale error
    /// cannot clear `selected_loading` mid-open.
    TicketDetailsRefreshError(u64, String),
    PerformAction(String, TicketPhase), // ticket_id, new_phase
    ActionResult(Result<(), String>),

    /// The cancel action on a ticket: a mid-pipeline (implementation-phase) ticket opens the
    /// confirmation modal, otherwise the cancel executes directly. `PerformAction` re-checks at
    /// execution, so the real pause decision is always authoritative.
    RequestCancel(String),
    ConfirmCancel(String),
    DismissCancel,

    OpenModal(String),

    CloseModal,

    LinkClicked(String),

    Toast(super::ToastMessage),

    ArchiveAllCompleted,

    ArchiveAllCompletedResult(Result<u64, String>),

    ArchiveTicket(String),

    FetchCommitStats(String),
    CommitStatsLoaded(String, u64, Result<CommitStats, String>),

    ViewCommitDiff {
        commit_hash: String,
        workspace_name: String,
    },

    ToggleCommentExpand(usize),

    CommentInputChanged(super::editor_widget::EditorAction),
    SendComment,
    CommentSent(u64, Result<(), String>),

    SearchInputChanged(super::editor_widget::EditorAction),
    SearchResults(Vec<Ticket>, u64),
    SearchError(String, u64),
    SearchCleared,
}

pub struct BoardState {
    pub(crate) tickets: Vec<Ticket>,
    pub(crate) load_state: super::common::AsyncLoadState,
    selected_ticket: Option<Ticket>,
    selected_loading: bool,
    action_loading: Option<String>,
    description_md: Option<Vec<markdown::Item>>,
    comments_md: Vec<(usize, Vec<markdown::Item>)>,
    /// Bumped on every refresh request by [`Self::refresh`]; a read outcome applies only while its
    /// generation still matches, so an older read cannot overwrite the newest.
    board_generation: u64,
    /// Ticket ids a CDC delta archived since the last baseline, so a snapshot read before it cannot
    /// re-add them.
    pub(crate) delta_removed_ids: HashSet<String>,
    /// True on a lag recovery, so the snapshot replaces the board. Cleared on the first snapshot.
    pub(crate) replace_on_refresh: bool,
    /// True after a subscription failure, until the recovery snapshot arrives: that snapshot is
    /// authoritative and replaces the board, so tickets deleted during the outage cannot remain.
    subscription_recovering: bool,
    commit_stats: Option<CommitStats>,
    commit_stats_error: Option<String>,
    commit_stats_loading: bool,
    commit_stats_generation: u64,
    /// Ticket awaiting mid-pipeline cancel confirmation; the cancel only runs on
    /// [`BoardMessage::ConfirmCancel`].
    pending_cancel: Option<String>,
    expanded_comments: HashSet<usize>,
    detail_error: Option<String>,
    detail_refresh_in_flight: bool,

    comment_input: super::editor_widget::EditorBuffer,
    sending_comment: bool,
    /// Whether the comment input is focused (for Escape-key blur). Tracking is imperfect: a natural
    /// focus loss does not clear it, so the first Escape blurs instead of closing — a second one
    /// always closes, the limit of Iced 0.14's widget focus API.
    comment_focused: bool,
    /// Bumped when the modal context changes (close or ticket switch), so a stale comment callback
    /// is detected in `CommentSent`.
    comment_generation: u64,
    undo_stack: super::common::UndoStack,

    pub(crate) search_query: super::common::SingleLineEditorState,
    pub(crate) search_results: Vec<Ticket>,
    pub(crate) search_error: Option<String>,
    pub(crate) search_generation: u64,
}

impl BoardState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tickets: Vec::new(),
            load_state: super::common::AsyncLoadState::new(),
            selected_ticket: None,
            selected_loading: false,
            action_loading: None,
            description_md: None,
            comments_md: Vec::new(),
            board_generation: 0,
            delta_removed_ids: HashSet::new(),
            replace_on_refresh: false,
            subscription_recovering: false,
            commit_stats: None,
            commit_stats_error: None,
            commit_stats_loading: false,
            commit_stats_generation: 0,
            pending_cancel: None,
            expanded_comments: HashSet::new(),
            detail_error: None,
            detail_refresh_in_flight: false,
            comment_input: super::editor_widget::EditorBuffer::with_text(
                "",
                Some(super::highlight::HighlightLanguage::Markdown),
            ),
            sending_comment: false,
            comment_focused: false,
            comment_generation: 0,
            undo_stack: super::common::UndoStack::new(),
            search_query: super::common::SingleLineEditorState::new(""),
            search_results: Vec::new(),
            search_error: None,
            search_generation: 0,
        }
    }

    /// Dismiss the mid-pipeline cancel confirmation without touching the ticket, shared by Escape
    /// and the modal's own dismiss actions.
    fn dismiss_pending_cancel(&mut self) {
        self.pending_cancel = None;
    }

    /// Whether `ticket_id` sits in a mid-pipeline (implementation) phase, read from the freshest
    /// synchronous state: the open detail modal's `selected_ticket`, then the search results (the
    /// cards the user sees), then the board list. Decides between the confirmation modal and a
    /// single-click cancel; `PerformAction` re-checks the phase at execution, so the pause decision
    /// is authoritative regardless of staleness here.
    fn cancel_confirmation_needed(&self, ticket_id: &str) -> bool {
        self.selected_ticket
            .as_ref()
            .filter(|t| t.id == ticket_id)
            .or_else(|| self.search_results.iter().find(|t| t.id == ticket_id))
            .or_else(|| self.tickets.iter().find(|t| t.id == ticket_id))
            .is_some_and(|t| t.phase.is_pipeline_occupied())
    }

    fn reset_modal(&mut self) {
        self.dismiss_pending_cancel();
        self.selected_ticket = None;
        self.selected_loading = false;
        self.detail_error = None;
        self.description_md = None;
        self.comments_md.clear();
        self.expanded_comments.clear();
        self.commit_stats = None;
        self.commit_stats_error = None;
        self.commit_stats_loading = false;
        self.commit_stats_generation += 1;
        self.reset_comment_state();
    }

    fn reset_comment_state(&mut self) {
        self.comment_input.clear();
        self.sending_comment = false;
        self.comment_focused = false;
        self.comment_generation += 1;
        self.undo_stack.clear();
    }

    /// Whether a read outcome carrying `generation` is the board's current read — the shape both
    /// [`BoardMessage::Refreshed`] and [`BoardMessage::RefreshError`] apply through, so a caller
    /// can tell an applied read from one that lost its race.
    pub(crate) fn applied_read(&self, generation: u64) -> bool {
        generation == self.board_generation
    }

    /// Request a full board snapshot; bumps [`Self::board_generation`] so only the newest one
    /// applies.
    pub fn refresh(&mut self) -> Task<BoardMessage> {
        self.board_generation += 1;
        let generation = self.board_generation;
        Task::perform(
            async move {
                super::surface_client::request(SurfaceOp::BoardList {
                    filter: BoardFilter::default(),
                })
                .await?
                .into_board_list()
            },
            move |res| match res {
                Ok(tickets) => BoardMessage::Refreshed {
                    tickets,
                    generation,
                },
                Err(error) => BoardMessage::RefreshError { error, generation },
            },
        )
    }

    /// The board subscription: the initial snapshot, then every live ticket event.
    pub fn subscription() -> iced::Subscription<BoardMessage> {
        iced::Subscription::run(board_surface_stream)
    }

    /// Whether the board has been read and holds no ticket — the one state in which the Home page
    /// omits its ticket column.
    pub(crate) fn has_nothing_to_show(&self) -> bool {
        self.load_state.has_loaded() && self.load_state.error().is_none() && self.tickets.is_empty()
    }

    /// Escape: dismiss the cancel confirmation, then the focused comment input, then the ticket
    /// modal; `true` when one of them was dismissed.
    pub(crate) fn escape(&mut self) -> (bool, Task<BoardMessage>) {
        if self.pending_cancel.is_some() {
            self.dismiss_pending_cancel();
            (true, Task::none())
        } else if self.comment_focused {
            self.comment_focused = false;
            (true, Task::none())
        } else if self.is_modal_open() {
            self.reset_modal();
            (true, Task::none())
        } else {
            (false, Task::none())
        }
    }

    /// Apply one board subscription event idempotently.
    fn apply_surface_event(&mut self, event: SurfaceEvent) -> Task<BoardMessage> {
        match event {
            SurfaceEvent::TicketUpserted { ticket } => self.apply_surface_upsert(ticket),
            SurfaceEvent::TicketDeleted { ticket_id } => {
                let detail = if self
                    .selected_ticket
                    .as_ref()
                    .is_some_and(|t| t.id == ticket_id)
                {
                    self.refresh_selected_ticket()
                } else {
                    Task::none()
                };
                self.tickets.retain(|t| t.id != ticket_id);
                self.delta_removed_ids.insert(ticket_id);
                detail
            }
            SurfaceEvent::BoardResync => {
                // The stream lagged, so our delta-derived state may be wrong: mark a replace so
                // the recovery snapshot is authoritative.
                self.replace_on_refresh = true;
                self.refresh()
            }
            SurfaceEvent::ChatMessage { .. }
            | SurfaceEvent::ChatMessageStatus { .. }
            | SurfaceEvent::ChatTyping { .. }
            | SurfaceEvent::ChatResync
            | SurfaceEvent::VoiceStatus { .. }
            | SurfaceEvent::ActiveAgents { .. } => Task::none(),
        }
    }

    /// Apply one live ticket: the ticket is accepted only when it is at least as fresh as the
    /// cached copy. An open detail whose ticket changed refreshes from the head.
    fn apply_surface_upsert(&mut self, ticket: Ticket) -> Task<BoardMessage> {
        let detail = if self
            .selected_ticket
            .as_ref()
            .is_some_and(|t| t.id == ticket.id && t.updated_at != ticket.updated_at)
        {
            self.refresh_selected_ticket()
        } else {
            Task::none()
        };
        if let Some(cached) = self.tickets.iter().find(|t| t.id == ticket.id)
            && Self::is_at_least_as_fresh(cached, &ticket)
        {
            return detail;
        }
        self.delta_removed_ids.remove(&ticket.id);
        if let Some(pos) = self.tickets.iter().position(|t| t.id == ticket.id) {
            self.tickets[pos] = ticket;
        } else {
            self.tickets.push(ticket);
        }
        detail
    }

    /// Apply a baseline snapshot: authoritative on a lag recovery (`replace_on_refresh`), which
    /// also clears `delta_removed_ids`; otherwise merged per ticket by `updated_at` freshness, so
    /// an out-of-order snapshot never clobbers a newer delta and a newer one recovers a lost delta.
    ///
    /// A ticket `delta_removed_ids` holds is never re-added, and a board ticket **absent** from the
    /// snapshot is kept: an omission is ambiguous, and dropping it risks a permanent loss.
    fn apply_refreshed(&mut self, tickets: Vec<Ticket>) {
        if self.replace_on_refresh {
            self.tickets = tickets;
            self.delta_removed_ids.clear();
            self.replace_on_refresh = false;
        } else {
            let mut merged: Vec<Ticket> = Vec::with_capacity(tickets.len());
            for snap in tickets {
                if self.delta_removed_ids.contains(&snap.id) {
                    continue;
                }
                match self.tickets.iter().find(|t| t.id == snap.id) {
                    Some(cur) => merged.push(if Self::is_at_least_as_fresh(cur, &snap) {
                        cur.clone()
                    } else {
                        snap
                    }),
                    None => merged.push(snap),
                }
            }
            for cur in &self.tickets {
                if !merged.iter().any(|t| t.id == cur.id) {
                    merged.push(cur.clone());
                }
            }
            self.tickets = merged;
        }
        self.load_state.clear_error();
        self.load_state.finish_loading();
    }

    /// Whether `cached` is at least as fresh as `snap` by parsed RFC 3339 `updated_at`, falling
    /// back to lexicographic comparison so a malformed timestamp cannot panic.
    fn is_at_least_as_fresh(cached: &Ticket, snap: &Ticket) -> bool {
        let a = crate::db::parse_utc_timestamp(&cached.updated_at);
        let b = crate::db::parse_utc_timestamp(&snap.updated_at);
        match (a, b) {
            (Ok(a), Ok(b)) => a >= b,
            _ => cached.updated_at >= snap.updated_at,
        }
    }

    /// Re-fetch the open ticket detail (CDC-driven). No-ops while the initial modal load is in
    /// flight, while a comment send is in progress (its snapshot would predate the optimistic
    /// push — `CommentSent` refetches on completion), or while a previous refresh is in flight.
    fn refresh_selected_ticket(&mut self) -> Task<BoardMessage> {
        if self.selected_loading || self.sending_comment || self.detail_refresh_in_flight {
            return Task::none();
        }
        let Some(ticket) = &self.selected_ticket else {
            return Task::none();
        };
        self.detail_refresh_in_flight = true;
        let id = ticket.id.clone();
        let generation = self.comment_generation;
        Task::perform(Self::load_ticket(id), move |res| match res {
            Ok(Some(ticket)) => BoardMessage::TicketDetailsRefreshed(generation, Box::new(ticket)),
            Ok(None) => {
                BoardMessage::TicketDetailsRefreshError(generation, "Ticket not found".into())
            }
            Err(e) => BoardMessage::TicketDetailsRefreshError(generation, e),
        })
    }

    fn parse_comments_md(comments: &[TicketComment]) -> Vec<(usize, Vec<markdown::Item>)> {
        comments
            .iter()
            .enumerate()
            .map(|(i, c)| (i, markdown::parse(&c.content).collect()))
            .collect()
    }

    /// Apply fresh ticket detail to the modal: rebuild the markdown caches, replace the selected
    /// ticket, and reconcile commit stats — an unchanged (project, commit) pair keeps the loaded
    /// stats (the refresh is event-driven, so an unconditional fetch would hammer the git CLI and
    /// flash "Loading commit stats"), a changed or new one refetches, gated on the hash being
    /// `Some` so a hash can never leave the loading state stuck.
    ///
    /// Callers must have verified the incoming ticket belongs to the open modal (id + generation
    /// guards); the comment input, undo stack and generation counter stay the caller's.
    fn apply_ticket_display(&mut self, ticket: Ticket) -> Task<BoardMessage> {
        self.detail_error = None;
        self.description_md = if ticket.description.is_empty() {
            None
        } else {
            Some(markdown::parse(&ticket.description).collect())
        };
        self.comments_md = Self::parse_comments_md(&ticket.comments);
        // Commit statistics belong to a (project, commit) pair: two projects can share git history.
        let stats_current = self.selected_ticket.as_ref().is_some_and(|t| {
            t.workspace_name == ticket.workspace_name && t.commit_hash == ticket.commit_hash
        });
        let ticket_id = ticket.id.clone();
        let has_hash = ticket.commit_hash.is_some();
        self.selected_ticket = Some(ticket);

        if !stats_current && has_hash {
            self.commit_stats = None;
            self.commit_stats_error = None;
            self.commit_stats_loading = true;
            self.commit_stats_generation += 1;
            Task::done(BoardMessage::FetchCommitStats(ticket_id))
        } else if !has_hash {
            self.commit_stats = None;
            self.commit_stats_error = None;
            self.commit_stats_loading = false;
            Task::none()
        } else {
            Task::none()
        }
    }

    fn available_actions(phase: TicketPhase) -> Vec<TicketPhase> {
        match phase {
            TicketPhase::Queued => vec![TicketPhase::Planning, TicketPhase::Cancelled],
            TicketPhase::Planning => vec![
                TicketPhase::Queued,
                TicketPhase::Backlog,
                TicketPhase::Cancelled,
            ],
            TicketPhase::Failed | TicketPhase::Backlog | TicketPhase::Analysis => {
                vec![TicketPhase::Queued, TicketPhase::Cancelled]
            }
            TicketPhase::Done | TicketPhase::Cancelled => vec![],
            _ => vec![TicketPhase::Cancelled],
        }
    }

    /// Map an action's target phase to its lucide icon (16px) and tooltip; the trailing pair is an
    /// exhaustiveness fallback for phases that have no action of their own.
    fn action_icon_and_tooltip<'a>(
        target: TicketPhase,
    ) -> (
        iced::widget::Text<'a, iced::Theme, iced::Renderer>,
        &'static str,
    ) {
        match target {
            TicketPhase::Cancelled => (lucide::circle_x(), "cancel ticket"),
            TicketPhase::Planning => (lucide::pause(), "move to planning"),
            TicketPhase::Queued => (lucide::play(), "queued"),
            TicketPhase::Backlog => (lucide::rotate_ccw(), "back to backlog"),
            _ => (lucide::circle_check(), "move phase"),
        }
    }

    /// Build a row of icon-only action buttons, 16px icons with 4px spacing. Cancel renders by
    /// phase: the shared compact gray button while the ticket is not pipeline-occupied, the red
    /// `circle_x` once it is. `is_disabled` dims every button to [`theme::TEXT_MUTED`].
    fn action_icon_row<'a>(
        ticket_id: &str,
        current_phase: TicketPhase,
        actions: &[TicketPhase],
        is_disabled: bool,
    ) -> Row<'a, BoardMessage> {
        let mut icon_row = Row::new()
            .spacing(theme::SPACE_4)
            .align_y(Alignment::Center);
        for &target in actions {
            let is_cancel = target == TicketPhase::Cancelled;
            if is_cancel && !current_phase.is_pipeline_occupied() {
                icon_row = icon_row.push(widgets::compact_x_button(
                    theme::TEXT_SECONDARY,
                    theme::TEXT_12,
                    iced::Padding {
                        top: 7.0,
                        bottom: 7.0,
                        left: 12.0,
                        right: 12.0,
                    },
                    if is_disabled {
                        None
                    } else {
                        Some(BoardMessage::RequestCancel(ticket_id.to_string()))
                    },
                    Some("cancel ticket"),
                ));
                continue;
            }
            let (icon, tooltip_text) = Self::action_icon_and_tooltip(target);
            let icon_color = if is_disabled {
                theme::TEXT_MUTED
            } else if is_cancel {
                theme::STATUS_ERROR
            } else {
                theme::TEXT_PRIMARY
            };
            let style_fn: fn(
                &iced::Theme,
                iced::widget::button::Status,
            ) -> iced::widget::button::Style = if is_cancel {
                theme::button_text_danger
            } else {
                theme::button_text
            };
            icon_row = icon_row.push(widgets::icon_tooltip_button(
                icon.size(widgets::ACTION_ICON_SIZE).color(icon_color),
                tooltip_text,
                if is_disabled {
                    None
                } else if is_cancel {
                    // Cancels go through the eligibility gate first (`RequestCancel`).
                    Some(BoardMessage::RequestCancel(ticket_id.to_string()))
                } else {
                    Some(BoardMessage::PerformAction(ticket_id.to_string(), target))
                },
                button::DEFAULT_PADDING,
                style_fn,
                tooltip::Position::Top,
            ));
        }
        icon_row
    }

    fn phase_badge<'a>(phase: TicketPhase, metrics: PillMetrics) -> Element<'a, BoardMessage> {
        let (fg, bg) = theme::ticket_phase_color(phase);
        let pill = badge_pill(phase.display_name(), (fg, bg), metrics);
        tooltip_hint(pill, "Current phase")
    }

    fn priority_badge<'a>(priority: i64, metrics: PillMetrics) -> Element<'a, BoardMessage> {
        let (fg, bg) = theme::ticket_priority_color(priority);
        let pill = badge_pill(format!("P{priority}"), (fg, bg), metrics);
        tooltip_hint(pill, "Priority")
    }

    fn label_badge<'a>(label: TicketLabel, metrics: PillMetrics) -> Element<'a, BoardMessage> {
        let (fg, bg) = theme::ticket_label_color(label);
        badge_pill(label.to_string(), (fg, bg), metrics)
    }

    fn bounce_badge<'a>(
        bounce_count: i64,
        icon_size: f32,
        text_size: f32,
    ) -> Option<Element<'a, BoardMessage>> {
        if bounce_count <= 0 {
            return None;
        }
        let count = usize::try_from(bounce_count).unwrap_or(0);
        let color = if count > crate::pipeline::BOUNCE_BADGE_WARNING_THRESHOLD {
            theme::STATUS_WARNING
        } else {
            theme::TEXT_SECONDARY
        };
        let indicator = row![
            lucide::rotate_ccw::<iced::Theme, iced::Renderer>()
                .size(icon_size)
                .color(color),
            text(format!("{bounce_count}")).size(text_size).color(color),
        ]
        .spacing(theme::SPACE_2)
        .align_y(Alignment::Center);
        let tooltip_text = format!(
            "Verification bounces: {bounce_count} (max {})",
            crate::pipeline::MAX_BOUNCES,
        );
        Some(tooltip_hint(indicator, tooltip_text))
    }

    /// How many of this ticket's prerequisites are still unfulfilled. A missing prerequisite counts
    /// as fulfilled (missing = archived = fulfilled).
    fn unfulfilled_prereq_count(&self, ticket: &Ticket) -> (usize, Vec<String>) {
        if ticket.prerequisites.is_empty() {
            return (0, Vec::new());
        }
        let phase_map: std::collections::HashMap<&str, TicketPhase> = self
            .tickets
            .iter()
            .map(|t| (t.id.as_str(), t.phase))
            .collect();
        let mut unfulfilled_ids = Vec::new();
        for prereq_id in &ticket.prerequisites {
            let is_unfulfilled = match phase_map.get(prereq_id.as_str()) {
                Some(phase) => !phase.is_unblocking(),
                None => false, // missing = archived = fulfilled
            };
            if is_unfulfilled {
                unfulfilled_ids.push(prereq_id.clone());
            }
        }
        let count = unfulfilled_ids.len();
        (count, unfulfilled_ids)
    }

    async fn load_ticket(id: String) -> Result<Option<Ticket>, String> {
        super::surface_client::request(SurfaceOp::BoardGet {
            ticket_id: id,
            managed_only: false,
        })
        .await?
        .into_board_get()
    }

    fn fetch_ticket(id: String) -> Task<BoardMessage> {
        Task::perform(Self::load_ticket(id), |res| match res {
            Ok(Some(ticket)) => BoardMessage::TicketDetails(Box::new(ticket)),
            Ok(None) => BoardMessage::DetailError("Ticket not found".into()),
            Err(e) => BoardMessage::DetailError(e),
        })
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: BoardMessage) -> Task<BoardMessage> {
        match msg {
            BoardMessage::Refreshed {
                tickets,
                generation,
            } => {
                // Stale-generation guard: a superseded snapshot must not clobber the current list.
                if self.applied_read(generation) {
                    self.apply_refreshed(tickets);
                }
                Task::none()
            }
            BoardMessage::RefreshError { error, generation } => {
                // Stale-result guard, mirroring `Refreshed`.
                if self.applied_read(generation) {
                    self.load_state.fail(error);
                }
                Task::none()
            }
            BoardMessage::Snapshot(snapshot) => {
                let authoritative = self.subscription_recovering || self.replace_on_refresh;
                if self.subscription_recovering {
                    // The snapshot taken when the subscription came back is authoritative: replace
                    // so tickets deleted during the outage cannot remain on the board.
                    self.subscription_recovering = false;
                    self.replace_on_refresh = true;
                }
                if authoritative {
                    // A refresh started before this authoritative baseline must not land after it
                    // and merge back a ticket archived during the outage.
                    self.board_generation += 1;
                }
                // Otherwise merged by freshness like any baseline, so an older snapshot cannot
                // clobber a newer refresh.
                self.apply_refreshed(snapshot.tickets);
                Task::none()
            }
            BoardMessage::SubscriptionError(error) => {
                self.load_state.fail(error);
                self.subscription_recovering = true;
                self.replace_on_refresh = true;
                // The stream resubscribes with backoff on its own; refresh the board snapshot so
                // the page is not left stale until the next snapshot.
                self.refresh()
            }
            BoardMessage::SurfaceEvent(event) => self.apply_surface_event(event),
            BoardMessage::OpenModal(id) => {
                self.selected_loading = true;
                self.detail_error = None;
                self.comment_generation += 1;
                Self::fetch_ticket(id)
            }
            BoardMessage::CloseModal => {
                self.reset_modal();
                Task::none()
            }
            BoardMessage::TicketDetails(ticket) => {
                let ticket = *ticket;
                let stats_task = self.apply_ticket_display(ticket);
                self.selected_loading = false;
                self.reset_comment_state();
                stats_task
            }
            BoardMessage::TicketDetailsRefreshed(generation, ticket) => {
                let ticket = *ticket;
                self.detail_refresh_in_flight = false;
                if generation != self.comment_generation {
                    return Task::none();
                }
                if self.sending_comment || self.selected_ticket.is_none() {
                    return Task::none();
                }
                self.apply_ticket_display(ticket)
            }
            BoardMessage::TicketDetailsRefreshError(generation, e) => {
                self.detail_refresh_in_flight = false;
                if generation != self.comment_generation {
                    return Task::none();
                }
                // Keep the last known good detail visible; unlike `DetailError`, this never clears
                // `selected_loading`.
                self.detail_error = Some(e);
                Task::none()
            }
            BoardMessage::DetailError(e) => {
                self.detail_error = Some(e);
                self.selected_loading = false;
                Task::none()
            }
            BoardMessage::PerformAction(ticket_id, phase) => {
                self.action_loading = Some(ticket_id.clone());
                Task::perform(
                    async move {
                        let op = if phase == TicketPhase::Cancelled {
                            SurfaceOp::TicketCancel { ticket_id }
                        } else {
                            SurfaceOp::TicketTransition { ticket_id, phase }
                        };
                        super::surface_client::request(op).await.map(|_| ())
                    },
                    BoardMessage::ActionResult,
                )
            }
            BoardMessage::ActionResult(Ok(())) => {
                self.action_loading = None;
                let refresh = self.refresh();
                let detail_refetch = self
                    .selected_ticket
                    .as_ref()
                    .map(|t| t.id.clone())
                    .map_or(Task::none(), Self::fetch_ticket);
                let toast = Task::done(BoardMessage::Toast(super::ToastMessage::Saved));
                Task::batch([refresh, detail_refetch, toast])
            }
            BoardMessage::ActionResult(Err(e)) => {
                self.action_loading = None;
                Task::done(BoardMessage::Toast(super::ToastMessage::Error(e)))
            }
            BoardMessage::RequestCancel(ticket_id) => {
                // Synchronous eligibility check against the freshest cached state; `PerformAction`
                // re-checks the phase at execution, so no async fetch is needed.
                if self.cancel_confirmation_needed(&ticket_id) {
                    self.pending_cancel = Some(ticket_id);
                    Task::none()
                } else {
                    Task::done(BoardMessage::PerformAction(
                        ticket_id,
                        TicketPhase::Cancelled,
                    ))
                }
            }
            BoardMessage::ConfirmCancel(ticket_id) => {
                self.pending_cancel = None;
                Task::done(BoardMessage::PerformAction(
                    ticket_id,
                    TicketPhase::Cancelled,
                ))
            }
            BoardMessage::DismissCancel => {
                self.dismiss_pending_cancel();
                Task::none()
            }
            BoardMessage::ToggleCommentExpand(i) => {
                if !self.expanded_comments.remove(&i) {
                    self.expanded_comments.insert(i);
                }
                Task::none()
            }
            BoardMessage::CommentInputChanged(action) => {
                self.comment_focused = true;
                super::common::apply_editor_action(
                    &mut self.comment_input,
                    &mut self.undo_stack,
                    action,
                );
                Task::none()
            }
            BoardMessage::SendComment => {
                let text = self.comment_input.text();
                let trimmed = match super::common::send_guard(
                    &text,
                    self.sending_comment,
                    super::common::SendRules::Board,
                    |count| {
                        Task::done(BoardMessage::Toast(super::ToastMessage::Warning(format!(
                            "Comment too long: {count} characters (maximum {MAX_INPUT_CHARS}). \
                                 Please shorten your comment."
                        ))))
                    },
                ) {
                    Ok(t) => t.to_string(),
                    Err(task) => return task,
                };

                let Some(ticket_id) = self.selected_ticket.as_ref().map(|t| t.id.clone()) else {
                    return Task::none();
                };

                let role = crate::agent_messages::user_sender(crate::users::ADMIN_USER_NAME);
                let now = crate::db::now();
                let content = trimmed;

                if let Some(ref mut ticket) = self.selected_ticket {
                    ticket.comments.push(crate::pipeline::board::TicketComment {
                        role: role.clone(),
                        role_name: None,
                        content: content.clone(),
                        created_at: now,
                    });
                    self.comments_md = Self::parse_comments_md(&ticket.comments);
                }

                self.sending_comment = true;
                self.comment_input.clear();
                self.undo_stack.clear();
                let generation = self.comment_generation;

                Task::perform(
                    async move {
                        let result = super::surface_client::request(SurfaceOp::TicketComment {
                            ticket_id,
                            content,
                            managed_only: false,
                        })
                        .await
                        .map(|_| ());
                        (generation, result)
                    },
                    |(g, result)| BoardMessage::CommentSent(g, result),
                )
            }
            BoardMessage::CommentSent(generation, result) => {
                if generation != self.comment_generation {
                    self.sending_comment = false;
                    return Task::none();
                }
                self.sending_comment = false;
                if let Err(e) = &result {
                    tracing::warn!(error = %e, "Board: failed to add comment");
                }
                let refresh = match self.selected_ticket.as_ref() {
                    Some(ticket) => Self::fetch_ticket(ticket.id.clone()),
                    None => Task::none(),
                };
                let toast = match (&result, self.selected_ticket.as_ref()) {
                    (Ok(()), Some(_)) => Task::done(BoardMessage::Toast(
                        super::ToastMessage::SuccessMsg("Comment added.".into()),
                    )),
                    (Ok(()), None) => Task::none(),
                    (Err(e), _) => Task::done(BoardMessage::Toast(super::ToastMessage::Error(
                        format!("Failed to add comment: {e}"),
                    ))),
                };
                Task::batch([refresh, toast])
            }
            BoardMessage::LinkClicked(_)
            | BoardMessage::Toast(_)
            | BoardMessage::ViewCommitDiff { .. } => {
                // Intercepted by the Dashboard before reaching board_state.update(); the arms stay
                // for match exhaustiveness.
                Task::none()
            }
            BoardMessage::ArchiveAllCompleted => Task::perform(
                async move {
                    super::surface_client::request(SurfaceOp::TicketArchiveAllCompleted {
                        workspace: None,
                    })
                    .await?
                    .into_archive_all_count()
                },
                BoardMessage::ArchiveAllCompletedResult,
            ),
            BoardMessage::ArchiveAllCompletedResult(Ok(count)) => {
                let toast = Task::done(BoardMessage::Toast(super::ToastMessage::SuccessMsg(
                    format!(
                        "Archived {count} ticket{} across all workspaces",
                        if count == 1 { "" } else { "s" }
                    ),
                )));
                Task::batch([self.refresh(), toast])
            }
            BoardMessage::ArchiveAllCompletedResult(Err(e)) => {
                Task::done(BoardMessage::Toast(super::ToastMessage::Error(e)))
            }
            BoardMessage::ArchiveTicket(ticket_id) => {
                self.action_loading = Some(ticket_id.clone());
                Task::perform(
                    async move {
                        super::surface_client::request(SurfaceOp::TicketArchive { ticket_id })
                            .await
                            .map(|_| ())
                    },
                    BoardMessage::ActionResult,
                )
            }
            BoardMessage::FetchCommitStats(ticket_id) => {
                let Some(ticket) = &self.selected_ticket else {
                    return Task::none();
                };
                if ticket.commit_hash.is_none() {
                    return Task::none();
                }
                let generation = self.commit_stats_generation;
                let request_id = ticket_id.clone();
                let msg_id = ticket_id;
                Task::perform(
                    async move {
                        super::surface_client::request(SurfaceOp::CommitStats {
                            ticket_id: request_id,
                        })
                        .await?
                        .into_commit_stats()
                    },
                    move |res| BoardMessage::CommitStatsLoaded(msg_id.clone(), generation, res),
                )
            }
            BoardMessage::CommitStatsLoaded(id, generation, result) => {
                if self.selected_ticket.as_ref().map(|t| t.id.as_str()) != Some(id.as_str())
                    || generation != self.commit_stats_generation
                {
                    return Task::none();
                }
                self.commit_stats_loading = false;
                match result {
                    Ok(stats) => {
                        self.commit_stats = Some(stats);
                        self.commit_stats_error = None;
                    }
                    Err(e) => {
                        self.commit_stats = None;
                        self.commit_stats_error = Some(e);
                    }
                }
                Task::none()
            }

            BoardMessage::SearchInputChanged(action) => {
                if let Some(task) = super::common::focus_navigation_task(&action) {
                    return task;
                }
                let changes_text = action.changes_text();
                self.search_query.apply_action(action);
                if !changes_text {
                    return Task::none();
                }
                let query = self.search_query.text();
                self.search_generation += 1;

                if query.is_empty() {
                    self.search_results.clear();
                    self.search_error = None;
                    return Task::none();
                }

                let generation = self.search_generation;
                Task::perform(
                    async move {
                        // Debounce 300 ms so rapid typing doesn't trigger per-keystroke DB hits.
                        // In-flight tasks from earlier keystrokes are NOT cancelled — they run to
                        // completion and their results are discarded by the generation guard.
                        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                        super::surface_client::request(SurfaceOp::BoardSearch { query, limit: 20 })
                            .await?
                            .into_board_search()
                    },
                    move |res| match res {
                        Ok(tickets) => BoardMessage::SearchResults(tickets, generation),
                        Err(e) => BoardMessage::SearchError(e, generation),
                    },
                )
            }
            BoardMessage::SearchResults(tickets, generation) => {
                if generation == self.search_generation {
                    self.search_results = tickets;
                    self.search_error = None;
                }
                Task::none()
            }
            BoardMessage::SearchError(e, generation) => {
                if generation == self.search_generation {
                    self.search_results.clear();
                    self.search_error = Some(e);
                }
                Task::none()
            }
            BoardMessage::SearchCleared => {
                self.search_query.clear();
                self.search_results.clear();
                self.search_error = None;
                self.search_generation += 1;
                Task::none()
            }
        }
    }

    pub(crate) fn board_sections(tickets: &[Ticket]) -> [Vec<&Ticket>; 4] {
        crate::pipeline::board::BoardStore::board_sections(tickets)
    }

    #[expect(clippy::too_many_lines)]
    pub fn render_ticket_card<'a>(&'a self, ticket: &'a Ticket) -> Element<'a, BoardMessage> {
        let is_action_disabled = self.action_loading.as_deref() == Some(&ticket.id);

        let actions = Self::available_actions(ticket.phase);
        let mut icon_row =
            Self::action_icon_row(&ticket.id, ticket.phase, &actions, is_action_disabled);
        if actions.is_empty() {
            icon_row = icon_row.push(widgets::ghost_icon_button());
        }

        let (unfulfilled_count, unfulfilled_ids) = self.unfulfilled_prereq_count(ticket);

        let mut badge_row = row![
            Self::priority_badge(ticket.priority, PILL_COMPACT),
            Self::label_badge(ticket.label, PILL_COMPACT),
            Self::phase_badge(ticket.phase, PILL_COMPACT),
        ]
        .spacing(theme::SPACE_6);

        if let Some(bounce) =
            Self::bounce_badge(ticket.bounce_count, theme::TEXT_12, theme::TEXT_10)
        {
            badge_row = badge_row.push(bounce);
        }

        if unfulfilled_count > 0 {
            let tooltip_text = format!("Blocked by: {}", unfulfilled_ids.join(", "));
            let pause_icon = lucide::pause::<iced::Theme, iced::Renderer>()
                .size(theme::TEXT_12)
                .color(theme::STATUS_WARNING);
            let count_text = text(format!("{unfulfilled_count}"))
                .size(theme::TEXT_10)
                .color(theme::STATUS_WARNING);
            let indicator = row![pause_icon, count_text]
                .spacing(theme::SPACE_2)
                .align_y(Alignment::Center);
            badge_row = badge_row.push(tooltip_hint(indicator, tooltip_text));
        }

        // Inline commit stats: +added/−removed, zero-valued sides hidden.
        if let Some(hash) = &ticket.commit_hash {
            let added = ticket.lines_added.unwrap_or(0);
            let removed = ticket.lines_removed.unwrap_or(0);
            let stats_parts = row![
                widgets::secondary_text("\u{2387} ", theme::TEXT_10),
                diff_stats_row::<BoardMessage>(added, removed, 10.0),
            ]
            .spacing(0)
            .align_y(Alignment::Center);
            let stats_button = widgets::icon_tooltip_button(
                stats_parts,
                "ticket commit diff",
                Some(BoardMessage::ViewCommitDiff {
                    commit_hash: hash.clone(),
                    workspace_name: ticket.workspace_name.clone(),
                }),
                [theme::PAD_2, theme::PAD_6],
                theme::button_text,
                tooltip::Position::Top,
            );
            badge_row = badge_row.push(stats_button);
        }

        badge_row = badge_row.push(Space::new().width(Length::Fill));
        badge_row = badge_row.push(icon_row);

        if matches!(ticket.phase, TicketPhase::Done | TicketPhase::Cancelled) && !ticket.is_archived
        {
            let archive_btn = widgets::icon_tooltip_button(
                lucide::archive::<iced::Theme, iced::Renderer>()
                    .size(widgets::ACTION_ICON_SIZE)
                    .color(theme::TEXT_MUTED),
                "archive ticket",
                if is_action_disabled {
                    None
                } else {
                    Some(BoardMessage::ArchiveTicket(ticket.id.clone()))
                },
                button::DEFAULT_PADDING,
                theme::button_text,
                tooltip::Position::Top,
            );
            badge_row = badge_row.push(archive_btn);
        }

        let mut card_children: Vec<Element<'_, BoardMessage>> = vec![tooltip_hint(
            button(
                column![
                    text(&ticket.title)
                        .size(theme::TEXT_13)
                        .color(theme::TEXT_PRIMARY),
                    widgets::secondary_text(&ticket.id, theme::TEXT_10),
                ]
                .spacing(theme::SPACE_2),
            )
            .padding(iced::Padding::new(theme::PAD_8).bottom(theme::PAD_2))
            .width(Length::Fill)
            .style(theme::button_text)
            .on_press(BoardMessage::OpenModal(ticket.id.clone())),
            "open ticket details",
        )];

        card_children.push(
            badge_row
                .align_y(Alignment::Center)
                .padding([0.0, theme::PAD_8])
                .into(),
        );

        let card = Column::from_vec(card_children)
            .spacing(0)
            .width(Length::Fill);

        container(card)
            .style(theme::elevated_card_style)
            .width(Length::Fill)
            .into()
    }

    pub(crate) const fn is_modal_open(&self) -> bool {
        self.selected_ticket.is_some() || self.selected_loading || self.detail_error.is_some()
    }

    fn modal_dialog<'a>(
        content: impl Into<Element<'a, BoardMessage>>,
        width: f32,
    ) -> Element<'a, BoardMessage> {
        let dialog = dialog::dialog_shell(content, width, 24.0);

        widgets::modal_backdrop(dialog, BoardMessage::CloseModal, 0.5)
    }

    /// Render the ticket-detail modal overlay. Always a two-layer `Stack`, both slots type-stable,
    /// so the outer shape never changes when the confirmation is shown: child 0's tag stays stable
    /// and the detail subtree keeps its transient widget state.
    #[must_use]
    pub fn render_modal_overlay(&self) -> Element<'_, BoardMessage> {
        let detail_layer = if self.is_modal_open() {
            if self.selected_loading {
                Self::modal_dialog(
                    column![
                        widgets::secondary_text("Loading details\u{2026}", theme::TEXT_16),
                        Space::new().height(12),
                        widgets::secondary_text(
                            "Fetching ticket information\u{2026}",
                            theme::TEXT_13
                        ),
                    ]
                    .align_x(Alignment::Center),
                    400.0,
                )
            } else if self.selected_ticket.is_none()
                && let Some(ref err) = self.detail_error
            {
                Self::modal_dialog(
                    column![
                        text("Failed to load ticket")
                            .size(theme::TEXT_16)
                            .color(theme::STATUS_ERROR),
                        Space::new().height(12),
                        widgets::secondary_text(err, theme::TEXT_13),
                        Space::new().height(16),
                        button(
                            text("Close")
                                .size(theme::TEXT_13)
                                .color(theme::TEXT_PRIMARY)
                                .align_x(Alignment::Center),
                        )
                        .style(theme::button_secondary)
                        .on_press(BoardMessage::CloseModal),
                    ]
                    .align_x(Alignment::Center),
                    400.0,
                )
            } else {
                Self::modal_dialog(self.modal_detail(), 720.0)
            }
        } else {
            widgets::no_dialog()
        };

        let confirm_layer = if let Some(ref ticket_id) = self.pending_cancel {
            Self::cancel_confirm_dialog(ticket_id)
        } else {
            widgets::no_dialog()
        };

        // Stack sizes from its first child: with the modal closed `detail_layer` is a zero-size
        // placeholder, so the stack needs explicit Fill sizing or the confirm layer collapses to
        // 0x0.
        iced::widget::stack([detail_layer, confirm_layer])
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    /// Build the mid-pipeline cancel confirmation dialog. The listed consequences are real as of
    /// the eligibility check; `PerformAction` re-pauses authoritatively at execution, so the cancel
    /// transition itself is unconditional.
    fn cancel_confirm_dialog(ticket_id: &str) -> Element<'_, BoardMessage> {
        widgets::modal_backdrop(
            dialog::confirm_dialog(
                dialog::dialog_title(format!("Cancel ticket {ticket_id}?")),
                dialog::dialog_body([
                    "This ticket is in the middle of the development pipeline. Confirming will:",
                    "• cancel the ticket immediately — it is archived \
                     automatically afterwards;\n\
                     • end the running stage and stop its analysis rounds — the current tool \
                     may finish, but no further work happens and no result is delivered;\n\
                     • leave uncommitted changes in the working tree — not \
                     committed, not reverted;\n\
                     • pause the workspace pipeline — no pipeline stage advances until you \
                     manually resume it; a discovery pass and research analysts keep running, \
                     and an analysis round already running finishes, its result waiting for \
                     the resume.",
                ]),
                [
                    dialog::DialogAction::secondary("Keep ticket", BoardMessage::DismissCancel),
                    dialog::DialogAction::danger(
                        "Cancel ticket",
                        BoardMessage::ConfirmCancel(ticket_id.to_string()),
                    ),
                ],
            ),
            BoardMessage::DismissCancel,
            0.5,
        )
    }

    fn modal_detail(&self) -> Element<'_, BoardMessage> {
        let Some(ticket) = &self.selected_ticket else {
            return text("No ticket selected.")
                .size(theme::TEXT_13)
                .color(theme::TEXT_MUTED)
                .into();
        };

        let is_action_disabled = self.action_loading.as_deref() == Some(&ticket.id);

        let mut sections: Vec<Element<'_, BoardMessage>> = Vec::new();
        sections.push(Self::render_header_metadata(ticket, is_action_disabled));

        if let Some(el) = Self::render_commit_stats(
            ticket,
            self.commit_stats.as_ref(),
            self.commit_stats_loading,
            self.commit_stats_error.as_deref(),
        ) {
            sections.push(el);
        }

        if let Some(el) = Self::render_description(ticket, self.description_md.as_deref()) {
            sections.push(Space::new().height(8).into());
            sections.push(el);
        }

        if let Some(el) = Self::render_comments(ticket, &self.expanded_comments, &self.comments_md)
        {
            sections.push(Space::new().height(12).into());
            sections.push(widgets::secondary_text("Comments:", theme::TEXT_16).into());
            sections.push(el);
        }

        let scrollable_content = widgets::vscroll(
            Column::from_vec(sections)
                .spacing(theme::SPACE_4)
                .width(Length::Fill),
        );

        let input_area = self.render_comment_input();

        column![scrollable_content, input_area,]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    /// Relative timestamp label, falling back to the absolute format when the stored value is
    /// unparseable. Callers comparing labels should pass one shared `now`.
    fn relative_timestamp(ts: &str, now: chrono::DateTime<chrono::Local>) -> String {
        let relative = theme::format_relative_time(ts, now);
        if relative.is_empty() {
            theme::format_timestamp(ts)
        } else {
            relative
        }
    }

    fn render_header_metadata(
        ticket: &Ticket,
        is_action_disabled: bool,
    ) -> Element<'_, BoardMessage> {
        let actions = Self::available_actions(ticket.phase);
        let icon_row =
            Self::action_icon_row(&ticket.id, ticket.phase, &actions, is_action_disabled);

        let now = chrono::Local::now();
        let created = Self::relative_timestamp(&ticket.created_at, now);
        let updated = Self::relative_timestamp(&ticket.updated_at, now);

        let show_updated = created.is_empty() || created != updated;

        let sep = || -> Element<'_, BoardMessage> {
            widgets::secondary_text(" · ", theme::TEXT_12).into()
        };
        let mut meta_els: Vec<Element<'_, BoardMessage>> = vec![
            widgets::secondary_text(&ticket.id, theme::TEXT_12).into(),
            sep(),
            widgets::secondary_text(
                format!("Workspace: {}", ticket.workspace_name),
                theme::TEXT_12,
            )
            .into(),
            sep(),
            widgets::secondary_text(format!("Created: {created}"), theme::TEXT_12).into(),
        ];
        if show_updated {
            meta_els.extend([
                sep(),
                widgets::secondary_text(format!("Updated: {updated}"), theme::TEXT_12).into(),
            ]);
        }

        let mut secondary: Vec<String> = Vec::new();
        if !ticket.prerequisites.is_empty() {
            secondary.push(format!(
                "Prerequisites: {}",
                ticket.prerequisites.join(", ")
            ));
        }
        if let Some(ref supersedes) = ticket.supersedes {
            secondary.push(format!("Supersedes: {supersedes}"));
        }
        if let Some(ref superseded_by) = ticket.superseded_by {
            secondary.push(format!("Superseded by: {superseded_by}"));
        }

        let first_row: Element<'_, BoardMessage> =
            Row::from_vec(meta_els).align_y(Alignment::Center).into();

        let metadata_block: Element<'_, BoardMessage> = if secondary.is_empty() {
            first_row
        } else {
            let second_row: Element<'_, BoardMessage> =
                widgets::secondary_text(secondary.join(" · "), theme::TEXT_12).into();
            column![first_row, second_row]
                .spacing(theme::SPACE_2)
                .into()
        };

        column![
            text(&ticket.title)
                .size(theme::TEXT_16)
                .color(theme::TEXT_PRIMARY)
                .font(theme::FONT_BOLD),
            metadata_block,
            {
                let mut badges = vec![
                    Self::priority_badge(ticket.priority, PILL_MODAL),
                    Self::label_badge(ticket.label, PILL_MODAL),
                    Self::phase_badge(ticket.phase, PILL_MODAL),
                ];
                if let Some(bounce) =
                    Self::bounce_badge(ticket.bounce_count, theme::TEXT_14, theme::TEXT_12)
                {
                    badges.push(bounce);
                }
                badges.push(Space::new().width(Length::Fill).into());
                badges.push(icon_row.into());
                // `Fill` on the row, not just the spacer: a `Shrink` row sizes from its children.
                Row::from_vec(badges)
                    .width(Length::Fill)
                    .align_y(Alignment::Center)
                    .spacing(theme::SPACE_8)
                    .padding([theme::PAD_4, 0.0])
            },
        ]
        .spacing(theme::SPACE_4)
        .into()
    }

    fn render_commit_stats<'a>(
        ticket: &'a Ticket,
        stats: Option<&'a CommitStats>,
        loading: bool,
        error: Option<&'a str>,
    ) -> Option<Element<'a, BoardMessage>> {
        let hash = ticket.commit_hash.as_ref()?;

        if loading {
            return Some(
                column![Space::new().height(8), widgets::loading_text(),]
                    .spacing(theme::SPACE_4)
                    .into(),
            );
        }

        let Some(stats) = stats else {
            let error = error?;
            return Some(
                column![
                    Space::new().height(8),
                    text(format!("Commit stats unavailable: {error}"))
                        .size(theme::TEXT_12)
                        .color(theme::STATUS_WARNING),
                ]
                .spacing(theme::SPACE_4)
                .into(),
            );
        };

        let total_additions: i64 = stats.files.iter().map(|f| f.additions).sum();
        let total_deletions: i64 = stats.files.iter().map(|f| f.deletions).sum();
        let file_count = stats.files.len();
        let mut summary_parts: Vec<Element<'_, BoardMessage>> = Vec::new();
        summary_parts.push(widgets::secondary_text(format!("{hash:.8}"), theme::TEXT_11).into());
        summary_parts.push(Space::new().width(theme::SPACE_6).into());
        summary_parts.push(
            widgets::secondary_text(
                format!(
                    "{file_count} file{} changed",
                    if file_count == 1 { "" } else { "s" }
                ),
                theme::TEXT_11,
            )
            .into(),
        );
        summary_parts
            .push(diff_stats_row::<BoardMessage>(total_additions, total_deletions, 11.0).into());
        let summary_header = container(
            row(summary_parts)
                .spacing(theme::SPACE_4)
                .align_y(Alignment::Center),
        )
        .padding([theme::PAD_4, theme::PAD_8])
        .width(Length::Fill);

        let mut file_col = Column::new().spacing(theme::SPACE_2);
        for f in &stats.files {
            file_col = file_col.push(
                row![
                    container(text(&f.path).size(theme::TEXT_11).font(theme::FONT_REGULAR))
                        .width(Length::Fixed(400.0))
                        .clip(true),
                    Space::new().width(Length::Fill),
                    diff_stats_row::<BoardMessage>(f.additions, f.deletions, 11.0),
                ]
                .align_y(Alignment::Center),
            );
        }

        Some(
            column![
                summary_header,
                container(file_col)
                    .padding([theme::PAD_4, theme::PAD_8])
                    .style(theme::surface_card_style),
            ]
            .spacing(theme::SPACE_4)
            .into(),
        )
    }

    fn render_description<'a>(
        ticket: &'a Ticket,
        description_md: Option<&'a [markdown::Item]>,
    ) -> Option<Element<'a, BoardMessage>> {
        if ticket.description.is_empty() {
            return None;
        }

        Some(if let Some(items) = description_md {
            container(widgets::vscroll_sized(
                super::selectable::markdown::view(items, theme::markdown_settings())
                    .map(BoardMessage::LinkClicked),
                Length::Fill,
                Length::Shrink,
            ))
            .width(Length::Fill)
            .padding([theme::PAD_10, theme::PAD_2])
            .style(theme::chat_bubble_style(false))
            .into()
        } else {
            container(
                selectable_text(&ticket.description, theme::TEXT_PRIMARY).size(theme::TEXT_13),
            )
            .width(Length::Fill)
            .padding(theme::PAD_10)
            .style(theme::chat_bubble_style(false))
            .into()
        })
    }

    fn render_comment_input(&self) -> Element<'_, BoardMessage> {
        container(super::widgets::chat_composer(
            &self.comment_input,
            BoardMessage::CommentInputChanged,
            BoardMessage::SendComment,
            "Add a comment… (Enter to send, Shift+Enter for newline)",
            super::widgets::ChatComposerOptions {
                sending: self.sending_comment,
                min_height: 44.0,
                max_height: 132.0,
                controls: Vec::new(),
                // Board keeps its legacy always-active send button; Home greys it on empty input.
                grey_on_empty: false,
                send_tooltip: "send comment",
                id: iced::widget::Id::new("board_comment_composer"),
                attachments_on_paste: false,
            },
        ))
        .width(Length::Fill)
        .into()
    }

    /// A comment's author mark: the custom role by name, the shipped role's icon, or the bare name.
    /// A custom role is always text, since names like `engineer` are legal.
    fn comment_author(
        comment: &crate::pipeline::board::TicketComment,
    ) -> Element<'_, BoardMessage> {
        if let Some(name) = comment.role_name.as_deref() {
            return widgets::secondary_text(name, theme::TEXT_11).into();
        }
        if let Some((icon, color)) = theme::comment_author_icon(&comment.role) {
            return icon.size(theme::TEXT_14).color(color).into();
        }
        // User comments show the bare user name; "system" and legacy labels render as plain muted
        // text.
        let label = comment.role.strip_prefix("user:").unwrap_or(&comment.role);
        widgets::secondary_text(label, theme::TEXT_11).into()
    }

    fn render_comments<'a>(
        ticket: &'a Ticket,
        expanded: &'a HashSet<usize>,
        comments_md: &'a [(usize, Vec<markdown::Item>)],
    ) -> Option<Element<'a, BoardMessage>> {
        if ticket.comments.is_empty() {
            return None;
        }

        let mut cmt_col = Column::new().spacing(theme::SPACE_12);
        for (i, comment) in ticket.comments.iter().enumerate().rev() {
            let is_diag = comment.role == crate::agent::role::DIAGNOSTICS_ROLE;
            let is_expanded = expanded.contains(&i);

            let summary = if is_diag {
                comment
                    .content
                    .rfind("\n---\n")
                    .map(|pos| &comment.content[pos + 5..])
            } else {
                None
            };

            let comment_content: Element<'_, BoardMessage> = if is_diag && !is_expanded {
                selectable_text(
                    summary.unwrap_or(&comment.content).trim(),
                    theme::TEXT_PRIMARY,
                )
                .size(theme::TEXT_13)
                .into()
            } else if let Some((_, items)) = comments_md.iter().find(|(idx, _)| *idx == i) {
                super::selectable::markdown::view(items, theme::markdown_settings())
                    .map(BoardMessage::LinkClicked)
            } else {
                selectable_text(&comment.content, theme::TEXT_PRIMARY)
                    .size(theme::TEXT_13)
                    .into()
            };

            let toggle_button: Option<Element<'_, BoardMessage>> = if is_diag {
                let (icon, label) = if is_expanded {
                    (
                        lucide::chevron_up::<iced::Theme, iced::Renderer>().size(theme::TEXT_12),
                        " Collapse",
                    )
                } else {
                    (
                        lucide::chevron_down::<iced::Theme, iced::Renderer>().size(theme::TEXT_12),
                        " Show full output",
                    )
                };
                Some(
                    button(
                        row![
                            icon.color(theme::TEXT_SECONDARY),
                            widgets::secondary_text(label, theme::TEXT_11),
                        ]
                        .spacing(theme::SPACE_2)
                        .align_y(Alignment::Center),
                    )
                    .style(theme::button_text)
                    .on_press(BoardMessage::ToggleCommentExpand(i))
                    .into(),
                )
            } else {
                None
            };

            let mut header = row![Self::comment_author(comment)]
                .align_y(Alignment::Center)
                .spacing(theme::SPACE_6);
            let ts = theme::format_relative_time(&comment.created_at, chrono::Local::now());
            if !ts.is_empty() {
                header = header.push(widgets::secondary_text(ts, theme::TEXT_11));
            }

            let mut comment_col = Column::new().spacing(theme::SPACE_4);
            comment_col = comment_col.push(header);
            comment_col = comment_col.push(comment_content);
            if let Some(btn) = toggle_button {
                comment_col = comment_col.push(btn);
            }

            cmt_col = cmt_col.push(
                container(comment_col)
                    .width(Length::Fill)
                    .padding(theme::PAD_10)
                    .style(theme::chat_bubble_style(false)),
            );
        }

        Some(cmt_col.into())
    }
}

/// Stream producer for the board subscription: its snapshot first, then every surface event. A
/// subscribe failure becomes a message that shows the error.
fn board_surface_stream() -> impl futures_util::Stream<Item = BoardMessage> {
    super::surface_client::subscribe(
        SubscriptionTopic::Board,
        SurfaceSnapshot::into_board,
        BoardMessage::Snapshot,
        BoardMessage::SurfaceEvent,
        BoardMessage::SubscriptionError,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::TicketFixture;

    fn make_board_state() -> BoardState {
        let mut state = BoardState::new();
        state.selected_ticket = Some(TicketFixture::new("T-1", TicketPhase::Backlog).build());
        state
    }

    fn make_ticket(id: &str, phase: TicketPhase) -> Ticket {
        TicketFixture::new(id, phase).build()
    }

    #[test]
    fn ticket_upsert_accepts_other_workspaces_and_dedupes_by_id() {
        let mut state = BoardState::new();
        let mut other = make_ticket("T-a", TicketPhase::Backlog);
        other.workspace_name = "other_ws".into();
        let _ = state.apply_surface_upsert(other);
        assert_eq!(
            state.tickets.len(),
            1,
            "a ticket of any workspace is accepted"
        );

        let ticket = make_ticket("T-1", TicketPhase::InDevelopment);
        let _ = state.apply_surface_upsert(ticket.clone());
        assert_eq!(state.tickets.len(), 2);
        let _ = state.apply_surface_upsert(ticket);
        assert_eq!(state.tickets.len(), 2);
    }

    #[test]
    fn an_older_upsert_never_clobbers_a_newer_cached_ticket() {
        let mut state = BoardState::new();
        let mut fresh = make_ticket("T-1", TicketPhase::InDevelopment);
        fresh.updated_at = "2026-01-01T10:00:05+00:00".to_string();
        let _ = state.apply_surface_upsert(fresh);
        let mut outdated = make_ticket("T-1", TicketPhase::Backlog);
        outdated.updated_at = "2026-01-01T10:00:00+00:00".to_string();
        let _ = state.apply_surface_upsert(outdated);
        assert_eq!(state.tickets[0].phase, TicketPhase::InDevelopment);

        let mut newer = make_ticket("T-1", TicketPhase::Done);
        newer.updated_at = "2026-01-01T10:00:09+00:00".to_string();
        let _ = state.apply_surface_upsert(newer);
        assert_eq!(state.tickets[0].phase, TicketPhase::Done);
    }

    #[test]
    fn ticket_deleted_removes_and_records_the_id() {
        let mut state = BoardState::new();
        let _ = state.apply_surface_upsert(make_ticket("T-1", TicketPhase::Backlog));
        let _ = state.update(BoardMessage::SurfaceEvent(SurfaceEvent::TicketDeleted {
            ticket_id: "T-1".to_string(),
        }));
        assert!(state.tickets.is_empty());
        assert!(state.delta_removed_ids.contains("T-1"));
    }

    #[test]
    fn an_older_snapshot_never_clobbers_a_newer_refresh() {
        let mut state = BoardState::new();
        let mut fresh = make_ticket("T-1", TicketPhase::Queued);
        fresh.updated_at = "2026-01-01T10:00:05+00:00".to_string();
        let generation = state.board_generation;
        let _ = state.update(BoardMessage::Refreshed {
            tickets: vec![fresh],
            generation,
        });
        let mut stale = make_ticket("T-1", TicketPhase::Backlog);
        stale.updated_at = "2026-01-01T10:00:00+00:00".to_string();
        let _ = state.update(BoardMessage::Snapshot(BoardSnapshot {
            tickets: vec![stale],
        }));
        assert_eq!(state.tickets.len(), 1);
        assert_eq!(state.tickets[0].phase, TicketPhase::Queued);
        assert!(state.load_state.has_loaded());
    }

    #[test]
    fn a_lag_recovery_snapshot_replaces_and_clears_removed_ids() {
        let mut state = BoardState::new();
        state.delta_removed_ids.insert("T-old".to_string());
        state.replace_on_refresh = true;
        let _ = state.update(BoardMessage::Snapshot(BoardSnapshot {
            tickets: vec![make_ticket("T-1", TicketPhase::Queued)],
        }));
        assert_eq!(state.tickets.len(), 1);
        assert_eq!(state.tickets[0].id, "T-1");
        assert!(state.delta_removed_ids.is_empty());
        assert!(!state.replace_on_refresh);
        assert!(state.load_state.has_loaded());
    }

    #[test]
    fn a_subscription_recovery_snapshot_replaces_the_board() {
        let mut state = BoardState::new();
        let _ = state.apply_surface_upsert(make_ticket("T-gone", TicketPhase::Queued));
        let _ = state.update(BoardMessage::SubscriptionError("stream lost".to_string()));
        let in_flight = state.board_generation;
        let _ = state.update(BoardMessage::Snapshot(BoardSnapshot {
            tickets: vec![make_ticket("T-kept", TicketPhase::Queued)],
        }));
        assert_eq!(state.tickets.len(), 1);
        assert_eq!(state.tickets[0].id, "T-kept");
        // A refresh started before the authoritative snapshot must not land after it.
        let _ = state.update(BoardMessage::Refreshed {
            tickets: vec![make_ticket("T-gone", TicketPhase::Queued)],
            generation: in_flight,
        });
        assert_eq!(state.tickets.len(), 1);
        assert_eq!(state.tickets[0].id, "T-kept");
    }

    #[test]
    fn refresh_error_is_visible_until_a_successful_refresh() {
        let mut state = make_board_state();

        let _ = state.update(BoardMessage::RefreshError {
            error: "db down".to_string(),
            generation: state.board_generation,
        });
        assert_eq!(state.load_state.error(), Some("db down"));
        assert!(!state.load_state.has_loaded());

        // A failure carrying a stale generation must not overwrite the current list's load state.
        let stale_generation = state.board_generation.wrapping_sub(1);
        let _ = state.update(BoardMessage::RefreshError {
            error: "stale".to_string(),
            generation: stale_generation,
        });
        assert_eq!(state.load_state.error(), Some("db down"));

        let _ = state.update(BoardMessage::Refreshed {
            tickets: Vec::new(),
            generation: state.board_generation,
        });
        assert!(state.load_state.error().is_none());
        assert!(state.load_state.has_loaded());
    }
}
