//! What one agent invocation works for: the single descriptor every dispatch path builds, instead
//! of threading the ticket, the parent key and the parent label separately. A ticket is one kind of
//! work: a stage round, an analyze round, a research run, a branch launch, a chain step and an
//! ungrouped turn are the others.
//!
//! Two things are deliberately not universal. [`WorkUnit::Turn`] answers `None` from
//! [`WorkUnit::parent`], which the Running Agents view reads as a workspace singleton. A round
//! another agent dispatched inside a ticket carries the id and title but not the board row, because
//! only the dispatcher's own turn renders the ticket block.

use std::sync::Arc;

use crate::agent::registry::ParentKey;
use crate::pipeline::board::Ticket;

pub(crate) enum WorkUnit {
    /// A board ticket: a stage round, or a round dispatched inside one. `board` is the row when the
    /// dispatcher holds it, shared so a stage's roster reads one row.
    Ticket {
        id: String,
        title: Option<String>,
        board: Option<Arc<Ticket>>,
    },
    /// A parallel analyze round; `label` is its question.
    AnalyzeRound { id: String, label: String },
    /// A research run; `label` is its question.
    Research { id: String, label: String },
    /// A branch launch; `id` is the launch's agent id.
    Launch { id: String, label: String },
    /// One chain step; `label` is the chain's original task.
    Chain { id: String, label: String },
    /// An ordinary turn: a direct chat, a discovery pass, a maintenance pass.
    Turn,
}

impl WorkUnit {
    /// The board row, when the dispatcher holds it; a round dispatched inside a ticket has none.
    #[must_use]
    pub(crate) fn ticket(&self) -> Option<&Ticket> {
        match self {
            Self::Ticket { board, .. } => board.as_deref(),
            _ => None,
        }
    }

    /// The ticket's id, whether or not the row is held; `None` for every other kind of work.
    #[must_use]
    pub(crate) fn ticket_id(&self) -> Option<&str> {
        match self {
            Self::Ticket { id, .. } => Some(id),
            _ => None,
        }
    }

    /// The Running Agents group header; an empty label is no label.
    #[must_use]
    pub(crate) fn label(&self) -> Option<&str> {
        let label = match self {
            Self::Ticket { title, .. } => title.as_deref(),
            Self::AnalyzeRound { label, .. }
            | Self::Research { label, .. }
            | Self::Launch { label, .. }
            | Self::Chain { label, .. } => Some(label.as_str()),
            Self::Turn => None,
        }?;
        (!label.is_empty()).then_some(label)
    }

    /// The DIRECT PARENT INVOCATION grouping key; `None` for a plain turn.
    #[must_use]
    pub(crate) fn parent(&self) -> Option<ParentKey> {
        match self {
            Self::Ticket { id, .. } => Some(ParentKey::Ticket(id.clone())),
            Self::AnalyzeRound { id, .. } => Some(ParentKey::AnalyzeRound(id.clone())),
            Self::Research { id, .. } => Some(ParentKey::Research(id.clone())),
            Self::Launch { id, .. } => Some(ParentKey::Launch(id.clone())),
            Self::Chain { id, .. } => Some(ParentKey::Chain(id.clone())),
            Self::Turn => None,
        }
    }

    /// The work a dispatcher holding the row hands to an agent; the row is shared, not cloned.
    pub(crate) fn of_ticket(ticket: Arc<Ticket>) -> Self {
        Self::Ticket {
            id: ticket.id.clone(),
            title: Some(ticket.title.clone()),
            board: Some(ticket),
        }
    }

    /// The work a dispatched round inherits: the caller's key and label. A ticket-parented round
    /// gets the id and title but not the row. No caller grouping is a plain turn.
    pub(crate) fn of_parent(parent: Option<ParentKey>, label: Option<String>) -> Self {
        match parent {
            Some(ParentKey::Ticket(id)) => Self::Ticket {
                id,
                title: label,
                board: None,
            },
            Some(ParentKey::AnalyzeRound(id)) => Self::AnalyzeRound {
                id,
                label: label.unwrap_or_default(),
            },
            Some(ParentKey::Research(id)) => Self::Research {
                id,
                label: label.unwrap_or_default(),
            },
            Some(ParentKey::Launch(id)) => Self::Launch {
                id,
                label: label.unwrap_or_default(),
            },
            Some(ParentKey::Chain(id)) => Self::Chain {
                id,
                label: label.unwrap_or_default(),
            },
            None => Self::Turn,
        }
    }
}

/// Whether a workspace pause stops this run — the freeze's own line, not the folder's. Every
/// round held on a ticket stops, editing or reading, plus the maintainer's pass, a launch and a
/// chain step; a launched analysis, a research run's analysts and synthesis worker and a discovery
/// pass run on. The line is the work, not the role: a research run's cleanup deletes the folder, so
/// it stops. The Manager's triage is exempt so the pause notice stays deliverable, and an unknown
/// role stops.
#[must_use]
pub(crate) fn stops_on_pause(parent: Option<&ParentKey>, role: &str) -> bool {
    if role == crate::Role::Manager.as_str() {
        return false;
    }
    // One role test shared by both arms.
    let reads = |reading: &[crate::Role]| {
        matches!(
            role.parse::<crate::Role>(),
            Ok(parsed) if reading.contains(&parsed)
        )
    };
    match parent {
        Some(ParentKey::AnalyzeRound(_)) => false,
        // A research run's analysts and synthesis worker read; its cleanup step writes, as does an
        // unknown role string.
        Some(ParentKey::Research(_)) => !reads(&[crate::Role::Analyst, crate::Role::Worker]),
        Some(_) => true,
        None => !reads(&[crate::Role::Discovery]),
    }
}

/// Whether a run takes the folder's single-writer hold: two agents that edit the tree cannot share
/// one folder, because each overwrites the other's edits. It is [`stops_on_pause`]'s line narrowed
/// to the roles that edit ([`role_edits_tree`]); a reader holds nothing and waits for nothing.
#[must_use]
pub(crate) fn holds_folder_for(parent: Option<&ParentKey>, role: &str, edits_tree: bool) -> bool {
    stops_on_pause(parent, role) && edits_tree
}

/// Whether a role edits the tree: an engineer, a sanitation step, a worker, a custom role and the
/// admin Assistant do; an analyst, a reviewer and the functional tester (they run the product, not
/// edit it), discovery, the maintainer and the Manager's triage read — by what an agent does, not
/// by the tools it holds.
#[must_use]
pub(crate) fn role_edits_tree(role: crate::Role) -> bool {
    !matches!(
        role,
        crate::Role::Analyst
            | crate::Role::Reviewer
            | crate::Role::Qa
            | crate::Role::Discovery
            | crate::Role::Maintainer
            | crate::Role::Manager
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pause's line and the folder's line differ.
    #[test]
    fn a_pause_stops_every_ticket_round_and_only_editors_hold_the_folder() {
        use crate::Role;
        let ticket = Some(ParentKey::Ticket("t1".to_string()));
        let round = Some(ParentKey::AnalyzeRound("r1".to_string()));
        let run = Some(ParentKey::Research("run1".to_string()));
        let holds = |parent: Option<&ParentKey>, role: Role| {
            holds_folder_for(parent, role.as_str(), role_edits_tree(role))
        };

        for reading in [Role::Analyst, Role::Reviewer, Role::Qa] {
            assert!(
                stops_on_pause(ticket.as_ref(), reading.as_str()),
                "the {reading} stage stops on a pause"
            );
            assert!(
                !holds(ticket.as_ref(), reading),
                "the {reading} stage reads: it holds nothing"
            );
        }
        for editing in [Role::Engineer, Role::Sanitation, Role::Worker] {
            assert!(holds(ticket.as_ref(), editing));
        }
        assert!(!stops_on_pause(round.as_ref(), Role::Analyst.as_str()));
        assert!(!holds(round.as_ref(), Role::Analyst));
        assert!(!stops_on_pause(run.as_ref(), Role::Worker.as_str()));
        assert!(!holds(run.as_ref(), Role::Worker));
        assert!(
            holds(run.as_ref(), Role::Sanitation),
            "a research run's cleanup deletes the run's folder: it holds"
        );
        assert!(!holds(None, Role::Discovery));
        assert!(stops_on_pause(None, Role::Maintainer.as_str()));
        assert!(
            !holds(None, Role::Maintainer),
            "the maintainer reads the tree and files tickets: it holds nothing"
        );
        assert!(!holds(None, Role::Manager));
        assert!(holds(None, Role::Worker));
        assert!(
            stops_on_pause(None, "no-such-role"),
            "the rule fails closed"
        );
    }
}
