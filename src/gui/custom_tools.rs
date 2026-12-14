//! Custom tools area of the Settings page — the admin's tool files, read-only.
//!
//! An unparseable header is listed as not usable rather than skipped; the folder is re-read once a
//! second while the page is open.

use iced::Task;

use crate::tools::custom::ToolListing;

use super::common::PolledList;

#[derive(Debug, Clone)]
pub(crate) enum CustomToolsMessage {
    Tick,
    /// A read finished; `Err` keeps the last list.
    Refreshed(Result<Vec<ToolListing>, String>),
    OpenDetails(String),
    CloseDetails,
}

pub(crate) struct CustomToolsState {
    /// The polled listing the area renders.
    pub(crate) list: PolledList<ToolListing>,
    /// The open window's tool name; a read replaces the list wholesale, so it follows a name.
    details: Option<String>,
}

impl CustomToolsState {
    pub(crate) const fn new() -> Self {
        Self {
            list: PolledList::new(),
            details: None,
        }
    }

    pub(crate) fn refresh(&mut self) -> Task<CustomToolsMessage> {
        if !self.list.begin() {
            return Task::none();
        }
        Task::perform(
            crate::tools::custom::list_tool_listings(),
            CustomToolsMessage::Refreshed,
        )
    }

    pub(crate) fn update(&mut self, message: CustomToolsMessage) -> Task<CustomToolsMessage> {
        match message {
            CustomToolsMessage::Tick => self.refresh(),
            CustomToolsMessage::OpenDetails(name) => {
                self.details = Some(name);
                Task::none()
            }
            CustomToolsMessage::CloseDetails => {
                self.close_details();
                Task::none()
            }
            CustomToolsMessage::Refreshed(result) => {
                self.list.settle(result);
                // Re-derive the selection: a tool the read dropped must not resurrect its window.
                self.details = self.details().map(|tool| tool.name().to_owned());
                Task::none()
            }
        }
    }

    pub(crate) fn close_details(&mut self) {
        self.details = None;
    }

    /// The tool the window shows, `None` when unlisted.
    pub(crate) fn details(&self) -> Option<&ToolListing> {
        let name = self.details.as_deref()?;
        self.list.entries().iter().find(|l| l.name() == name)
    }

    pub(crate) fn dialog_open(&self) -> bool {
        self.details().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dropped tool closes its window, and a later read must not reopen it.
    #[test]
    fn a_read_that_drops_the_open_tool_closes_its_window() {
        let mut state = CustomToolsState::new();
        let _ = state.update(CustomToolsMessage::Refreshed(Ok(weather())));
        let _ = state.update(CustomToolsMessage::OpenDetails("weather".to_string()));
        assert!(state.details().is_some());

        let _ = state.update(CustomToolsMessage::Refreshed(Ok(Vec::new())));
        let _ = state.update(CustomToolsMessage::Refreshed(Ok(weather())));
        assert!(state.details().is_none());
    }

    fn weather() -> Vec<ToolListing> {
        vec![ToolListing::Broken("weather".to_string())]
    }
}
