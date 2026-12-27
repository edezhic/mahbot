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

/// How a failed participant's attempt ended, as the notice states it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Outcome {
    NoAnswer,
    VerdictUnreadable,
    DidNotFinish,
}

impl Outcome {
    fn phrase(self) -> String {
        let index = match self {
            Self::NoAnswer => 0,
            Self::VerdictUnreadable => 1,
            Self::DidNotFinish => 2,
        };
        load_prompt_sections("pipeline/workspace_stop_outcomes.md")
            .get(index)
            .cloned()
            .unwrap_or_default()
    }
}

/// One failed participant's block in the workspace-stop notice.
#[derive(Debug, Clone)]
pub(crate) struct FailureBlock {
    pub label: String,
    pub outcome: Outcome,
    pub class: Option<String>,
    pub attempts: Option<usize>,
    pub error: String,
}

impl FailureBlock {
    /// The one block of a death that is not a participant failure: the stage's own label,
    /// the reason as the error text, and no classification.
    #[must_use]
    pub(crate) fn stage(stage: Stage, outcome: Outcome, reason: &str) -> Self {
        let stage_name = stage.name();
        let label = substitute(
            &load_prompt("pipeline/workspace_stop_stage_label.md"),
            &[("{{stage}}", stage_name)],
        )
        .trim()
        .to_string();
        Self {
            label,
            outcome,
            class: None,
            attempts: None,
            error: crate::util::failure_detail(reason, "workspace stop"),
        }
    }
}

/// Render the workspace-stop notice for a death that stopped the workspace. Each failure block
/// renders its label, outcome, classification, attempts and error; the pause facts come from the
/// workspace's real paused state (the first section when paused, the second when not).
#[must_use]
pub(crate) fn render_workspace_stop_blocks(
    workspace_name: &str,
    ticket_id: &str,
    ticket_title: &str,
    stage: Stage,
    blocks: &[FailureBlock],
    paused: bool,
) -> String {
    let template = load_prompt("pipeline/workspace_stop_failure_block.md");
    let rendered: Vec<String> = blocks
        .iter()
        .map(|block| {
            let classification_line = match &block.class {
                Some(class) => substitute(
                    &load_prompt("pipeline/workspace_stop_classification_line.md"),
                    &[("{{class}}", class.as_str())],
                ),
                None => load_prompt("pipeline/workspace_stop_no_classification.md"),
            };
            let classification_line = classification_line.trim().to_string();
            let attempts_line = match block.attempts {
                Some(attempts) => {
                    let attempts_text = attempts.to_string();
                    format!(
                        "{}\n",
                        substitute(
                            &load_prompt("pipeline/workspace_stop_attempts_line.md"),
                            &[("{{attempts}}", attempts_text.as_str())],
                        )
                        .trim()
                    )
                }
                None => String::new(),
            };
            let outcome = block.outcome.phrase();
            substitute(
                &template,
                &[
                    ("{{label}}", block.label.as_str()),
                    ("{{outcome}}", outcome.as_str()),
                    ("{{classification_line}}", classification_line.as_str()),
                    ("{{attempts_line}}", attempts_line.as_str()),
                    ("{{error}}", block.error.trim()),
                ],
            )
            .trim()
            .to_string()
        })
        .collect();
    let failure_details = rendered.join("\n\n");
    let facts = load_prompt_sections("pipeline/workspace_stop_pause_facts.md");
    let pause_facts = facts.get(usize::from(!paused)).cloned().unwrap_or_default();
    substitute(
        &load_prompt("pipeline/workspace_stop_notification.md"),
        &[
            ("{{stage}}", stage.name()),
            ("{{workspace_name}}", workspace_name),
            ("{{ticket_id}}", ticket_id),
            ("{{ticket_title}}", ticket_title),
            ("{{failure_details}}", failure_details.as_str()),
            ("{{pause_facts}}", &pause_facts),
        ],
    )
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
    let block = FailureBlock::stage(stage, Outcome::DidNotFinish, cause);
    render_workspace_stop_blocks(
        workspace_name,
        ticket_id,
        ticket_title,
        stage,
        &[block],
        paused,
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

    #[test]
    fn renders_a_known_failure_block_verbatim() {
        let block = FailureBlock {
            label: "analyst 1".to_string(),
            outcome: Outcome::NoAnswer,
            class: Some("transport".to_string()),
            attempts: Some(3),
            error: "the call failed".to_string(),
        };
        let text =
            render_workspace_stop_blocks("ws", "ws-1", "A ticket", Stage::Analysis, &[block], true);
        assert!(
            text.contains(
                "analyst 1 — produced no answer\n\
                 Classification: transport.\n\
                 Attempts before giving up: 3.\n\
                 Error: the call failed"
            ),
            "{text}"
        );
        assert!(!text.contains("{{"), "all placeholders filled: {text}");
    }

    #[test]
    fn an_unknown_classification_and_unknown_attempts_are_rendered_explicitly() {
        let block = FailureBlock {
            label: "engineer".to_string(),
            outcome: Outcome::VerdictUnreadable,
            class: None,
            attempts: None,
            error: "parse_failed: bad json".to_string(),
        };
        let text = render_workspace_stop_blocks(
            "ws",
            "ws-1",
            "A ticket",
            Stage::Development,
            &[block],
            false,
        );
        assert!(
            text.contains(
                "engineer — produced an answer but its verdict could not be read\n\
                 The product recorded no classification for this failure.\n\
                 Error: parse_failed: bad json"
            ),
            "{text}"
        );
        assert!(!text.contains("Attempts before giving up"), "{text}");
    }

    #[test]
    fn outcome_phrases_match_their_prompt_sections() {
        assert_eq!(Outcome::NoAnswer.phrase(), "produced no answer");
        assert_eq!(
            Outcome::VerdictUnreadable.phrase(),
            "produced an answer but its verdict could not be read"
        );
        assert_eq!(Outcome::DidNotFinish.phrase(), "did not finish");
    }

    #[test]
    fn renders_multiple_blocks_and_a_stage_block() {
        let blocks = vec![
            FailureBlock {
                label: "analyst 1".to_string(),
                outcome: Outcome::NoAnswer,
                class: Some("transport".to_string()),
                attempts: Some(2),
                error: "first error".to_string(),
            },
            FailureBlock::stage(
                Stage::Sanitation,
                Outcome::NoAnswer,
                "the verdict was missing",
            ),
        ];
        let text = render_workspace_stop_blocks(
            "ws",
            "ws-1",
            "A ticket",
            Stage::Sanitation,
            &blocks,
            true,
        );
        let first = "analyst 1 — produced no answer\n\
                     Classification: transport.\n\
                     Attempts before giving up: 2.\n\
                     Error: first error";
        let second = "Sanitation stage — produced no answer\n\
                      The product recorded no classification for this failure.\n\
                      Error: the verdict was missing";
        assert!(text.contains(&format!("{first}\n\n{second}")), "{text}");
    }
}
