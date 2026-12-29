//! The shared conversation label and icon rule: one derivation used by both the Active section and
//! the Sessions list, from a conversation's columns plus the active-work detail (a stage's phase, a
//! run's analysis mode).

use super::active::ActiveRow;
use crate::conversations::Kind;
use crate::session::SessionMetadata;

/// Max characters for a card title before an ellipsis.
const CARD_TITLE_MAX_CHARS: usize = 32;

/// Max characters of the branch identifier inside a card title (half the title budget).
const CARD_TITLE_BRANCH_MAX_CHARS: usize = CARD_TITLE_MAX_CHARS / 2;

/// Everything a conversation's label and icon derive from.
pub(crate) struct ConversationRef<'a> {
    pub kind: Option<Kind>,
    pub kind_raw: &'a str,
    pub role: &'a str,
    pub name: &'a str,
    pub workspace: &'a str,
    pub account: &'a str,
    pub ticket: &'a str,
    /// Row text: last-resort label for a row with no conversation kind.
    pub text: &'a str,
    /// Active-work detail: a stage's phase, a run's analysis mode.
    pub phase: Option<&'a str>,
    pub analysis: Option<&'a str>,
}

impl<'a> ConversationRef<'a> {
    #[must_use]
    pub(crate) fn from_session(s: &'a SessionMetadata) -> Self {
        Self {
            kind: Kind::parse(&s.kind),
            kind_raw: &s.kind,
            role: &s.role,
            name: &s.name,
            workspace: &s.workspace,
            account: &s.account,
            ticket: &s.ticket,
            text: "",
            phase: None,
            analysis: None,
        }
    }

    #[must_use]
    pub(crate) fn from_row(row: &'a ActiveRow) -> Self {
        Self {
            kind: Kind::parse(&row.kind),
            kind_raw: &row.kind,
            role: &row.role,
            name: &row.name,
            workspace: &row.workspace,
            account: &row.account,
            ticket: &row.ticket,
            text: &row.text,
            phase: row
                .work
                .as_ref()
                .and_then(|work| work.get("phase"))
                .and_then(serde_json::Value::as_str),
            analysis: crate::agent_messages::work_analysis(&row.work),
        }
    }
}

/// The role a conversation runs as: its kind's derived role first, else the role column itself.
#[must_use]
pub(crate) fn role(conv: &ConversationRef) -> Option<crate::Role> {
    conv.kind
        .and_then(|kind| kind.derived_role(conv.role))
        .or_else(|| conv.role.parse::<crate::Role>().ok())
}

fn first(parts: &[&str]) -> String {
    parts
        .iter()
        .copied()
        .find(|part| !part.is_empty())
        .map(str::to_string)
        .unwrap_or_default()
}

/// A shipped role's ticket heading: the ticket id shown in place of the workspace.
fn ticket_heading<'a>(conv: &ConversationRef<'a>) -> Option<&'a str> {
    match conv.kind {
        Some(Kind::StageSlot | Kind::RunAgent)
            if !conv.ticket.is_empty() && role(conv).is_some_and(|r| r != crate::Role::Custom) =>
        {
            Some(conv.ticket)
        }
        _ => None,
    }
}

/// A stage's label: its ticket and phase, whichever are present.
fn stage_title(ticket: &str, phase: &str) -> String {
    match (ticket.is_empty(), phase.is_empty()) {
        (false, false) => format!("[{ticket}] {phase}"),
        (false, true) => format!("[{ticket}]"),
        (true, false) => phase.to_string(),
        (true, true) => "Stage".to_string(),
    }
}

/// The full, untruncated title of a conversation.
#[must_use]
pub(crate) fn title(conv: &ConversationRef) -> String {
    match conv.kind {
        Some(Kind::Assistant) => {
            if conv.account.is_empty() {
                "Assistant".to_string()
            } else {
                conv.account.to_string()
            }
        }
        Some(Kind::Manager) => {
            if conv.workspace.is_empty() {
                "Manager".to_string()
            } else {
                conv.workspace.to_string()
            }
        }
        Some(Kind::Maintainer) => {
            if conv.workspace.is_empty() {
                "Maintainer".to_string()
            } else {
                conv.workspace.to_string()
            }
        }
        Some(Kind::Branch) => {
            if conv.name.is_empty() {
                "Worker".to_string()
            } else {
                format!("Worker · {}", conv.name)
            }
        }
        Some(Kind::Role | Kind::RoleBranch | Kind::RoleRun) => {
            if conv.role.is_empty() {
                first(&[conv.name])
            } else if conv.kind == Some(Kind::RoleBranch) && !conv.name.is_empty() {
                format!("{} · {}", conv.role, conv.name)
            } else {
                conv.role.to_string()
            }
        }
        Some(Kind::Stage) => stage_title(conv.ticket, conv.phase.unwrap_or("")),
        // A shipped role shows its ticket when it has one, else the workspace it worked in; a
        // custom role has no icon of its own, so its name stays the title.
        Some(Kind::StageSlot | Kind::RunAgent) => {
            if let Some(ticket) = ticket_heading(conv) {
                ticket.to_string()
            } else if role(conv).is_some_and(|r| r != crate::Role::Custom)
                && !conv.workspace.is_empty()
            {
                conv.workspace.to_string()
            } else {
                first(&[
                    conv.name,
                    conv.role,
                    conv.workspace,
                    conv.account,
                    conv.kind_raw,
                ])
            }
        }
        Some(Kind::Run) => match conv.analysis {
            Some("deep") => "Research".to_string(),
            Some("quick") => "Analysis".to_string(),
            _ => {
                let fallback = first(&[conv.name, conv.role, conv.workspace, conv.account]);
                if fallback.is_empty() {
                    "Run".to_string()
                } else {
                    fallback
                }
            }
        },
        Some(Kind::Chain) => "Chain".to_string(),
        Some(Kind::Cleanup) => "Cleanup".to_string(),
        Some(Kind::Discovery) => "Discovery".to_string(),
        None => first(&[
            conv.name,
            conv.role,
            conv.text,
            conv.workspace,
            conv.account,
            conv.kind_raw,
        ]),
    }
}

/// A card's compact heading: its text and whether the text is the ticket id.
pub(crate) struct CardHeading {
    pub title: String,
    pub is_ticket: bool,
}

/// The compact card title under [`CARD_TITLE_MAX_CHARS`], keeping the branch suffix for branch
/// conversations. A ticket heading is shown in full.
#[must_use]
pub(crate) fn card_heading(conv: &ConversationRef) -> CardHeading {
    if let Some(ticket) = ticket_heading(conv) {
        return CardHeading {
            title: ticket.to_string(),
            is_ticket: true,
        };
    }
    CardHeading {
        title: compact_title(conv),
        is_ticket: false,
    }
}

#[must_use]
pub(crate) fn card_title(conv: &ConversationRef) -> String {
    card_heading(conv).title
}

fn compact_title(conv: &ConversationRef) -> String {
    let base = match conv.kind {
        Some(Kind::Branch) => Some("Worker"),
        Some(Kind::RoleBranch) if !conv.role.is_empty() => Some(conv.role),
        _ => None,
    };
    if let Some(base) = base
        && !conv.name.is_empty()
    {
        let suffix = format!(
            " · {}",
            crate::util::truncate(conv.name, CARD_TITLE_BRANCH_MAX_CHARS)
        );
        let room = CARD_TITLE_MAX_CHARS - suffix.chars().count();
        return format!("{}{suffix}", crate::util::truncate(base, room));
    }
    crate::util::truncate(&title(conv), CARD_TITLE_MAX_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(
        kind: &str,
        role: &str,
        name: &str,
        workspace: &str,
        account: &str,
        ticket: &str,
    ) -> SessionMetadata {
        SessionMetadata {
            agent_id: "agent-label".to_string(),
            last_activity: chrono::Utc::now(),
            message_count: 1,
            token_length: None,
            kind: kind.to_string(),
            role: role.to_string(),
            name: name.to_string(),
            workspace: workspace.to_string(),
            account: account.to_string(),
            ticket: ticket.to_string(),
        }
    }

    fn bare(kind: Kind) -> ConversationRef<'static> {
        ConversationRef {
            kind: Some(kind),
            kind_raw: "",
            role: "",
            name: "",
            workspace: "",
            account: "",
            ticket: "",
            text: "",
            phase: None,
            analysis: None,
        }
    }

    fn active_row(kind: &str, name: &str, workspace: &str, account: &str) -> ActiveRow {
        ActiveRow {
            id: 1,
            parent: None,
            addressee: "conv-1".to_string(),
            text: String::new(),
            workspace: workspace.to_string(),
            kind: kind.to_string(),
            role: String::new(),
            name: name.to_string(),
            ticket: String::new(),
            account: account.to_string(),
            work: None,
        }
    }

    #[test]
    fn every_kind_gets_its_own_title_and_role() {
        use crate::Role;
        let roles: &[(&str, &str, Option<Role>)] = &[
            ("assistant", "", Some(Role::Assistant)),
            ("manager", "", Some(Role::Manager)),
            ("maintainer", "", Some(Role::Maintainer)),
            ("branch", "", Some(Role::Worker)),
            ("role", "writer", Some(Role::Custom)),
            ("role-branch", "", Some(Role::Custom)),
            ("role-run", "", Some(Role::Custom)),
            ("stage", "engineer", Some(Role::Engineer)),
            ("stage", "", None),
            ("stage-slot", "engineer", Some(Role::Engineer)),
            ("stage-slot", "", Some(Role::Custom)),
            ("run-agent", "analyst", Some(Role::Analyst)),
            ("run-agent", "", Some(Role::Worker)),
            ("chain", "", None),
            ("cleanup", "", Some(Role::Sanitation)),
            ("discovery", "", Some(Role::Discovery)),
            ("future-kind", "", None),
        ];
        for &(kind, role_col, expected) in roles {
            let s = session(kind, role_col, "", "", "", "");
            assert_eq!(
                role(&ConversationRef::from_session(&s)),
                expected,
                "role for {kind}"
            );
        }

        let titles: &[(&str, &str, &str, &str, &str, &str, &str)] = &[
            ("assistant", "", "", "", "alice", "", "alice"),
            ("assistant", "", "", "", "", "", "Assistant"),
            ("manager", "", "", "project", "admin", "", "project"),
            ("manager", "", "", "", "admin", "", "Manager"),
            ("maintainer", "", "", "project", "admin", "", "project"),
            ("maintainer", "", "", "", "admin", "", "Maintainer"),
            ("role", "writer", "record", "project", "admin", "", "writer"),
            (
                "role-run", "writer", "record", "project", "admin", "", "writer",
            ),
            (
                "stage-slot",
                "engineer",
                "slot",
                "project",
                "admin",
                "t-7",
                "t-7",
            ),
            ("stage-slot", "engineer", "slot", "", "admin", "t-7", "t-7"),
            ("stage-slot", "engineer", "slot", "", "admin", "", "slot"),
            (
                "stage-slot",
                "writer",
                "",
                "project",
                "admin",
                "t-7",
                "writer",
            ),
            ("stage-slot", "writer", "", "project", "admin", "", "writer"),
            ("stage-slot", "", "", "", "", "", "stage-slot"),
            (
                "run-agent",
                "analyst",
                "agent",
                "project",
                "admin",
                "t-9",
                "t-9",
            ),
            (
                "run-agent",
                "analyst",
                "agent",
                "project",
                "admin",
                "",
                "project",
            ),
            ("run-agent", "analyst", "agent", "", "admin", "", "agent"),
            ("run-agent", "", "", "", "", "", "run-agent"),
            ("chain", "", "", "project", "admin", "", "Chain"),
            ("cleanup", "", "", "project", "admin", "", "Cleanup"),
            ("discovery", "", "", "project", "admin", "", "Discovery"),
            ("future-kind", "", "", "", "", "", "future-kind"),
        ];
        for &(kind, role_col, name, workspace, account, ticket, expected) in titles {
            let s = session(kind, role_col, name, workspace, account, ticket);
            assert_eq!(
                title(&ConversationRef::from_session(&s)),
                expected,
                "title for {kind}"
            );
        }
    }

    #[test]
    fn stage_titles_combine_ticket_and_phase() {
        let stage = |ticket, phase| ConversationRef {
            ticket,
            phase,
            ..bare(Kind::Stage)
        };
        assert_eq!(
            role(&ConversationRef {
                role: "engineer",
                ..bare(Kind::Stage)
            }),
            Some(crate::Role::Engineer)
        );
        assert_eq!(title(&stage("t-1", None)), "[t-1]");
        assert_eq!(
            title(&stage("t-1", Some("in_development"))),
            "[t-1] in_development"
        );
        assert_eq!(title(&stage("", Some("in_development"))), "in_development");
        assert_eq!(title(&stage("", None)), "Stage");
    }

    #[test]
    fn run_titles_follow_the_analysis_mode() {
        assert_eq!(
            title(&ConversationRef {
                analysis: Some("deep"),
                ..bare(Kind::Run)
            }),
            "Research"
        );
        assert_eq!(
            title(&ConversationRef {
                analysis: Some("quick"),
                ..bare(Kind::Run)
            }),
            "Analysis"
        );
        assert_eq!(title(&bare(Kind::Run)), "Run");
        // A stored session carries no analysis detail: its name is the title.
        assert_eq!(
            title(&ConversationRef {
                name: "question",
                ..bare(Kind::Run)
            }),
            "question"
        );
    }

    #[test]
    fn branch_card_titles_keep_the_branch_suffix_under_the_budget() {
        let title_of = |kind: &str, role_col: &str, name: &str| {
            let s = session(kind, role_col, name, "project", "admin", "");
            title(&ConversationRef::from_session(&s))
        };
        assert_eq!(title_of("branch", "", "fix_bug"), "Worker · fix_bug");
        assert_eq!(title_of("branch", "", ""), "Worker");
        assert_eq!(title_of("role-branch", "writer", "draft"), "writer · draft");
        assert_eq!(title_of("role-branch", "", "draft"), "draft");

        let card = |kind: &str, role_col: &str, name: &str| {
            let s = session(kind, role_col, name, "project", "admin", "");
            card_title(&ConversationRef::from_session(&s))
        };
        assert_eq!(card("branch", "", "fix_bug"), "Worker · fix_bug");
        let long_name = "a_very_long_branch_identifier";
        let branch_card = card("branch", "", long_name);
        assert!(
            branch_card.chars().count() <= CARD_TITLE_MAX_CHARS
                && branch_card.starts_with("Worker · "),
            "{branch_card}"
        );
        let role_card = card("role-branch", "a_very_long_custom_role_name", long_name);
        assert!(
            role_card.chars().count() <= CARD_TITLE_MAX_CHARS && role_card.contains(" · "),
            "{role_card}"
        );
    }

    #[test]
    fn a_ticket_heading_is_kept_in_full() {
        let long_ticket = "a_very_long_workspace_name-1234-fix";
        let s = session(
            "stage-slot",
            "engineer",
            "slot",
            "a_very_long_workspace_name",
            "admin",
            long_ticket,
        );
        let conv = ConversationRef::from_session(&s);
        assert_eq!(title(&conv), long_ticket);
        assert_eq!(card_title(&conv), long_ticket);
        let heading = card_heading(&conv);
        assert_eq!(heading.title, long_ticket);
        assert!(heading.is_ticket);
        assert_eq!(ticket_heading(&conv), Some(long_ticket));
    }

    #[test]
    fn a_row_and_a_session_of_the_same_conversation_label_alike() {
        let s = session("branch", "", "fix_bug", "project", "admin", "");
        let row = active_row("branch", "fix_bug", "project", "admin");
        let from_session = ConversationRef::from_session(&s);
        let from_row = ConversationRef::from_row(&row);
        assert_eq!(title(&from_session), title(&from_row));
        assert_eq!(role(&from_session), role(&from_row));
        assert_eq!(card_title(&from_session), card_title(&from_row));
    }

    #[test]
    fn an_active_row_carries_phase_and_analysis_detail() {
        let row = ActiveRow {
            kind: "stage".to_string(),
            role: "engineer".to_string(),
            ticket: "proj-3".to_string(),
            text: "do the task".to_string(),
            work: Some(serde_json::json!({ "phase": "in_development" })),
            ..active_row("stage", "", "ws", "")
        };
        let conv = ConversationRef::from_row(&row);
        assert_eq!(title(&conv), "[proj-3] in_development");
        assert_eq!(role(&conv), Some(crate::Role::Engineer));

        let run = ActiveRow {
            kind: "run".to_string(),
            role: String::new(),
            ticket: String::new(),
            work: Some(serde_json::json!({ "analysis": "deep" })),
            ..row
        };
        assert_eq!(title(&ConversationRef::from_row(&run)), "Research");

        let orphan = ActiveRow {
            kind: String::new(),
            role: String::new(),
            work: None,
            ..run
        };
        assert_eq!(title(&ConversationRef::from_row(&orphan)), "do the task");
    }
}
