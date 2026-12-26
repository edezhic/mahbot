//! InSanitation phase helpers — the sanitation slot's prompt and its verdict comment.

use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, substitute};
use crate::{Role, SanitationVerdict};

use super::SlotSpec;

/// The comment role sanitation records under.
pub(crate) const STAGE: &str = "sanitation";

/// The single sanitation slot: the current ticket, the untracked/new files, and the verdict
/// extraction instruction. Returns no slots when there is no git repository to audit or git
/// reports no new or untracked files — the pass goes straight to Done without a comment. A failure
/// to list the files keeps the slot, rendering the no-untracked notice so the agent still judges
/// the tree.
pub(crate) async fn slots(ws: &crate::Workspace, ticket: &Ticket) -> Vec<SlotSpec> {
    if !super::git_usable(ws).await {
        return Vec::new();
    }
    let untracked_files =
        match crate::git::commands::list_new_or_untracked_files(ws.as_path()).await {
            Ok(files) if files.is_empty() => return Vec::new(),
            Ok(files) => files
                .iter()
                .map(|path| format!("- {path}"))
                .collect::<Vec<_>>()
                .join("\n"),
            Err(_) => load_prompt("pipeline/sanitation_no_untracked.md"),
        };
    let base = substitute(
        &load_prompt("sanitation.md"),
        &[
            ("{{ticket_title}}", &ticket.title),
            ("{{ticket_description}}", &ticket.description),
            ("{{untracked_files}}", &untracked_files),
        ],
    );
    let extraction = load_prompt("extraction/sanitation.md");
    vec![SlotSpec {
        role: Role::Sanitation.as_str().to_string(),
        task: format!("{base}\n\n{extraction}"),
        cohort: "sanitation".to_string(),
    }]
}

/// Parse the sanitation verdict from the slot's answer.
pub(crate) fn parse_verdict(answer: &str) -> Result<SanitationVerdict, String> {
    super::verdict::parse_json(answer)
}

/// The `extract` schema a sanitation slot row carries: the answer is transformed into a
/// [`SanitationVerdict`] before the row settles.
#[must_use]
pub(crate) fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "pass": { "type": "boolean" },
            "garbage_files": { "type": "array", "items": { "type": "string" } },
            "rationale": { "type": "string" }
        },
        "required": ["pass", "rationale"],
        "additionalProperties": false
    })
}

/// The pass comment: the model's own rationale.
pub(crate) fn pass_comment(verdict: &SanitationVerdict) -> String {
    verdict.rationale.trim().to_string()
}

/// The failure comment: the garbage list and rationale rendered into the shared asset.
pub(crate) fn failed_comment(verdict: &SanitationVerdict) -> String {
    let garbage_list = verdict.garbage_files.join("\n- ");
    substitute(
        &load_prompt("pipeline/sanitation_failed_comment.md"),
        &[
            ("{{garbage_list}}", &garbage_list),
            ("{{rationale}}", &verdict.rationale),
        ],
    )
}
