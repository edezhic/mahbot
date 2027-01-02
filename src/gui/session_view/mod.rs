//! Shared agent-session rendering layer — components for the Agents page.

use iced::widget::markdown;

pub(crate) use crate::session::ledger::{
    SessionEntry, ToolCallEntry, build_ledger, build_ledger_with_sources,
};

use super::media_markers;

pub(crate) mod preview;
mod render;

pub(crate) use render::{MAX_TOOL_TOOLTIP_WIDTH, ToolBlockView, tool_block};

/// A transcript body parsed for display: its markdown items, the attachments in body order
/// (drawn as one block above the text, a file row's click revealing it), and the plain-text
/// rendition a collapsed preview measures without resolving the markers again on the render path.
pub(crate) struct ParsedBody {
    pub items: Vec<markdown::Item>,
    pub attachments: Vec<media_markers::MediaAttachment>,
    pub display_text: String,
}

/// Per-entry markdown parse: Message → content, ToolRound → narration; `None` = nothing to render;
/// `roots` anchor the marker targets and `admin` is the owning account's side of the marker rule.
pub(crate) fn parse_entry_bodies(
    entries: &[SessionEntry],
    roots: &[std::path::PathBuf],
    admin: bool,
) -> Vec<Option<ParsedBody>> {
    entries
        .iter()
        .map(|entry| {
            let display = match entry {
                SessionEntry::Message { content, .. } => content.as_deref()?,
                SessionEntry::ToolRound { narration, .. } => narration.as_deref()?,
            };
            let (items, attachments, display_text) =
                media_markers::parse_body(display, roots, admin);
            Some(ParsedBody {
                items,
                attachments,
                display_text,
            })
        })
        .collect()
}

/// The reasoning promoted into a tool round's narration slot when the assistant text is empty;
/// render-only, so the ledger and the replay keep their empty text.
pub(crate) fn promoted_reasoning<'a>(
    narration: Option<&'a str>,
    reasoning: Option<&'a str>,
) -> Option<&'a str> {
    match reasoning {
        Some(reasoning) if narration.is_none_or(|n| n.trim().is_empty()) => Some(reasoning),
        _ => None,
    }
}
