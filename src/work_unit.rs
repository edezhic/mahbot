//! What one agent invocation works for: the single descriptor every dispatch path builds and the
//! Running Agents view reads. A ticket is one kind of work: a stage round, an analyze round, a
//! research run, a branch launch, a chain step and an ungrouped turn are the others.
//!
//! [`WorkUnit::Ticket`] carries the board row snapshot when the dispatcher holds it (its phase is
//! load-bearing), and the id and title alone otherwise. [`WorkUnit::Turn`] is a workspace singleton.

use std::sync::Arc;

use crate::pipeline::board::Ticket;

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) enum WorkUnit {
    /// A board ticket: a stage round, or a round dispatched inside one. `board` is the row when the
    /// dispatcher holds it, shared so a stage's roster reads one row.
    Ticket {
        id: String,
        title: Option<String>,
        #[serde(skip)]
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

/// Work is identified by its kind and key; a label or a refreshed snapshot does not make a second
/// invocation.
impl PartialEq for WorkUnit {
    fn eq(&self, other: &Self) -> bool {
        self.token() == other.token() && self.key() == other.key()
    }
}

impl WorkUnit {
    #[must_use]
    fn token(&self) -> &'static str {
        match self {
            Self::Ticket { .. } => "ticket",
            Self::AnalyzeRound { .. } => "analyze",
            Self::Research { .. } => "research",
            Self::Launch { .. } => "launch",
            Self::Chain { .. } => "chain",
            Self::Turn => "turn",
        }
    }

    /// The payload this work is keyed by; empty for a plain turn.
    #[must_use]
    pub(crate) fn key(&self) -> &str {
        match self {
            Self::Ticket { id, .. }
            | Self::AnalyzeRound { id, .. }
            | Self::Research { id, .. }
            | Self::Launch { id, .. }
            | Self::Chain { id, .. } => id,
            Self::Turn => "",
        }
    }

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

    /// The work a dispatcher holding the row hands to an agent; the row is shared, not cloned.
    pub(crate) fn of_ticket(ticket: Arc<Ticket>) -> Self {
        Self::Ticket {
            id: ticket.id.clone(),
            title: Some(ticket.title.clone()),
            board: Some(ticket),
        }
    }

    #[must_use]
    #[cfg(test)]
    pub(crate) fn ticket_of(id: impl Into<String>) -> Self {
        Self::Ticket {
            id: id.into(),
            title: None,
            board: None,
        }
    }

    #[must_use]
    pub(crate) fn analyze_round(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self::AnalyzeRound {
            id: id.into(),
            label: label.into(),
        }
    }

    #[must_use]
    pub(crate) fn research(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self::Research {
            id: id.into(),
            label: label.into(),
        }
    }

    #[must_use]
    pub(crate) fn launch(id: impl Into<String>) -> Self {
        Self::Launch {
            id: id.into(),
            label: String::new(),
        }
    }

    #[must_use]
    pub(crate) fn chain(id: impl Into<String>) -> Self {
        Self::Chain {
            id: id.into(),
            label: String::new(),
        }
    }
}

/// Whether a workspace pause stops this run — the freeze's own line. Every round held on a ticket
/// stops, editing or reading, plus the maintainer's pass, a launch and a chain step; a launched
/// analysis, a research run's analysts and synthesis worker and a discovery pass run on. The line
/// is the work, not the role: a research run's cleanup deletes the folder, so it stops. The
/// Manager's triage is exempt so the pause notice stays deliverable, and an unknown role stops.
#[must_use]
pub(crate) fn stops_on_pause(work: &WorkUnit, role: &str) -> bool {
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
    match work {
        WorkUnit::AnalyzeRound { .. } => false,
        // A research run's analysts and synthesis worker read; its cleanup step writes, as does an
        // unknown role string.
        WorkUnit::Research { .. } => !reads(&[crate::Role::Analyst, crate::Role::Worker]),
        WorkUnit::Turn => !reads(&[crate::Role::Discovery]),
        WorkUnit::Ticket { .. } | WorkUnit::Launch { .. } | WorkUnit::Chain { .. } => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pause stops every ticket round and the work that edits or cleans a workspace, while
    /// reading outside a ticket runs on.
    #[test]
    fn a_pause_stops_every_ticket_round_and_the_writing_work() {
        use crate::Role;
        let ticket = WorkUnit::ticket_of("t1");
        let round = WorkUnit::analyze_round("r1", "");
        let run = WorkUnit::research("run1", "");

        for role in [Role::Analyst, Role::Reviewer, Role::Qa] {
            assert!(
                stops_on_pause(&ticket, role.as_str()),
                "the {role} stage stops on a pause"
            );
        }
        for role in [Role::Engineer, Role::Sanitation, Role::Worker] {
            assert!(stops_on_pause(&ticket, role.as_str()));
        }
        assert!(!stops_on_pause(&round, Role::Analyst.as_str()));
        assert!(!stops_on_pause(&run, Role::Worker.as_str()));
        assert!(
            stops_on_pause(&run, Role::Sanitation.as_str()),
            "a research run's cleanup deletes the run's folder: it stops"
        );
        assert!(!stops_on_pause(&WorkUnit::Turn, Role::Discovery.as_str()));
        assert!(stops_on_pause(&WorkUnit::Turn, Role::Maintainer.as_str()));
        assert!(!stops_on_pause(&WorkUnit::Turn, "manager"));
        assert!(stops_on_pause(&WorkUnit::Turn, "worker"));
        assert!(
            stops_on_pause(&WorkUnit::Turn, "no-such-role"),
            "the rule fails closed"
        );
    }
}
