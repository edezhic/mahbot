//! The workspace-stop notice text: how a technical death of a stage reaches the workspace's
//! Manager.
//!
//! A stage death pauses the workspace and leaves one note row in the Manager's conversation
//! (written by the stage engine in the same transaction as the pause). This module owns only the
//! rendered text — the prose lives in `src/prompt/pipeline/`.

use crate::pipeline::board::TicketPhase;
use crate::prompt::{load_prompt, load_prompt_sections, substitute};

/// The stage whose technical death stopped the workspace.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stage {
    Analysis,
    Development,
    Verification,
    Sanitation,
}

impl Stage {
    #[must_use]
    pub(crate) const fn of_phase(phase: TicketPhase) -> Option<Self> {
        match phase {
            TicketPhase::Analysis => Some(Self::Analysis),
            TicketPhase::InDevelopment => Some(Self::Development),
            TicketPhase::Verification => Some(Self::Verification),
            TicketPhase::InSanitation => Some(Self::Sanitation),
            _ => None,
        }
    }

    #[must_use]
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Analysis => "Analysis",
            Self::Development => "Development",
            Self::Verification => "Verification",
            Self::Sanitation => "Sanitation",
        }
    }
}

/// Render the workspace-stop notice for a death that stopped the workspace. The failure is the one
/// that stopped the workspace; the pause facts come from the workspace's real paused state (the
/// first section when paused, the second when not).
#[must_use]
pub(crate) fn render_workspace_stop(
    workspace_name: &str,
    ticket_id: &str,
    ticket_title: &str,
    stage: Stage,
    cause: &str,
    paused: bool,
) -> String {
    let facts = load_prompt_sections("pipeline/workspace_stop_pause_facts.md");
    let pause_facts = facts.get(usize::from(!paused)).cloned().unwrap_or_default();
    substitute(
        &load_prompt("pipeline/workspace_stop_notification.md"),
        &[
            ("{{stage}}", stage.name()),
            ("{{workspace_name}}", workspace_name),
            ("{{ticket_id}}", ticket_id),
            ("{{ticket_title}}", ticket_title),
            ("{{failure_details}}", cause.trim()),
            ("{{pause_facts}}", &pause_facts),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_the_stage_ticket_and_cause_into_the_notice() {
        let text = render_workspace_stop(
            "ws",
            "ws-1",
            "A ticket",
            Stage::Development,
            "the engineer slot failed",
            true,
        );
        assert!(text.contains("Development stage"), "{text}");
        assert!(text.contains("ws-1"), "{text}");
        assert!(text.contains("A ticket"), "{text}");
        assert!(text.contains("the engineer slot failed"), "{text}");
        assert!(text.contains("paused right now"), "{text}");
        assert!(!text.contains("{{"), "all placeholders filled: {text}");
    }

    #[test]
    fn a_not_paused_workspace_gets_the_not_paused_facts() {
        let text = render_workspace_stop(
            "ws",
            "ws-1",
            "A ticket",
            Stage::Development,
            "the engineer slot failed",
            false,
        );
        assert!(text.contains("The workspace is not paused now"), "{text}");
        assert!(!text.contains("paused right now"), "{text}");
    }

    #[test]
    fn maps_working_phases_to_their_stage() {
        assert_eq!(
            Stage::of_phase(TicketPhase::InSanitation),
            Some(Stage::Sanitation)
        );
        assert_eq!(Stage::of_phase(TicketPhase::Done), None);
    }
}
