//! InDevelopment phase module — the engineer implements the ticket.

use std::fmt::Write;
use std::sync::Arc;

use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, substitute};
use crate::workspace_profile::Slot;
use crate::{Agent, Role, Workspace};

use super::{
    StageRunKind, TicketPhase, TransitionCtx, comment_and_transition_or_bail, guard_job_phase,
    guard_stage, info, notice, pause_freezing, run_stage_agent, sync_phase_job_task, warn,
};

pub(crate) async fn run(ticket: Arc<Ticket>, ws: Workspace, job_id: String) {
    if guard_job_phase(&ticket.id, TicketPhase::InDevelopment, &job_id).await {
        return;
    }
    dispatch_engineer(ticket, ws, &job_id).await;
}

/// Build the engineer's work prompt: comments after the engineer's last comment are bounce feedback
/// to address, otherwise the plain implement prompt. A first dispatch has no prior engineer
/// comment, so the rest is baseline context in `<current-ticket>`.
///
/// `custom_role` selects the prompt: `implement.md` names tools that role may not hold, and the
/// stage never tells a role to use a tool it does not have.
pub(super) fn engineer_work_message(ticket: &Ticket, custom_role: bool) -> String {
    let feedback: Vec<&str> = ticket
        .comments
        .iter()
        .rposition(|c| c.role == Role::Engineer.as_str())
        .map(|i| {
            ticket
                .comments
                .iter()
                .skip(i + 1)
                .map(|c| c.content.as_str())
                .collect()
        })
        .unwrap_or_default();

    if feedback.is_empty() {
        load_prompt(if custom_role {
            "implement_custom_role.md"
        } else {
            "implement.md"
        })
    } else {
        substitute(
            &load_prompt("pipeline/bounce_feedback.md"),
            &[("{{feedback}}", &feedback.join("\n---\n"))],
        )
    }
}

async fn dispatch_engineer(ticket: Arc<Ticket>, ws: Workspace, job_id: &str) {
    // Staffing is resolved before the work message: the shipped prompt names tools that a custom
    // role may not hold.
    let profile = crate::workspace_profile::read(&ws).profile;
    let Some(staffed) = super::stage_staffing(&profile, &ws, Slot::InDevelopment, &ticket.id).await
    else {
        return;
    };
    let message = engineer_work_message(&ticket, staffed.name().is_some());
    let conn = &crate::session::store().conn;
    sync_phase_job_task(conn, &ticket.id, job_id, &message).await;
    run_stage_agent(
        &ticket,
        &ws,
        job_id,
        &message,
        StageRunKind::Engineer,
        &staffed,
    )
    .await;
}

async fn engineer_comment_text(agent: &mut Agent, raw: &str) -> String {
    let ticket_id = agent
        .work
        .ticket_id()
        .map_or_else(|| "?".to_string(), str::to_string);
    let policy = crate::retry::RetryPolicy::comment();
    let extraction_prompt = load_prompt("extraction/engineer.md");
    let summary = match agent
        .extract_verdict::<crate::EngineerSummary>(&extraction_prompt, None, Some(&policy))
        .await
    {
        Ok(summary) => summary,
        Err(e) => {
            warn!(
                ticket = %ticket_id,
                error = %e,
                "Engineer summary extraction failed — using raw response for ticket comment"
            );
            return raw.to_string();
        }
    };
    let items: Vec<&str> = summary
        .items
        .iter()
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .collect();
    if items.is_empty() {
        warn!(
            ticket = %ticket_id,
            "Engineer summary extraction returned no usable items — using raw response for ticket comment"
        );
        return raw.to_string();
    }
    let mut out = String::new();
    for item in items {
        let _ = write!(out, "\n- {}", item.replace('\n', " "));
    }
    let reported: Vec<&str> = summary
        .reported
        .iter()
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty())
        .collect();
    if !reported.is_empty() {
        out.push_str("\n\n### Reported");
        for entry in reported {
            let _ = write!(out, "\n- {}", entry.replace('\n', " "));
        }
    }
    let synopsis = summary.summary.as_deref().unwrap_or("").trim();
    if !synopsis.is_empty() {
        let _ = write!(out, "\n\n### Summary\n{synopsis}");
    }
    crate::util::failure_detail(&out, "engineer summary comment")
}

/// Engineer post-run tail: guards, failure handling, pause, transition.
pub(crate) async fn finalize_engineer_stage(
    ticket: &Ticket,
    agent: &mut Agent,
    response: Option<&str>,
    job_id: &str,
    role_name: Option<&str>,
    paused: bool,
) {
    if guard_stage(
        &ticket.id,
        TicketPhase::InDevelopment,
        "Engineer",
        response,
        job_id,
    )
    .await
    {
        return;
    }

    // Success: transition to Verification; the puller creates the phase job.
    if let Some(text) = response {
        let comment_text = engineer_comment_text(agent, text).await;
        comment_and_transition_or_bail(
            TransitionCtx::buffered(
                ticket,
                TicketPhase::InDevelopment,
                TicketPhase::Verification,
                "Engineer",
                Role::Engineer.as_str(),
            ),
            Role::Engineer.as_str(),
            role_name,
            &comment_text,
            "Engineer finished — transitioned ticket",
        )
        .await;
        let _ = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await;
        return;
    }

    handle_engineer_failure(ticket, agent, job_id, paused).await;
}

async fn handle_engineer_failure(ticket: &Ticket, agent: &Agent, job_id: &str, paused: bool) {
    // A workspace-pause is NOT a failure — leave the job for the unpause re-drive.
    if paused {
        pause_freezing(ticket, job_id).await;
        return;
    }

    if agent.stop() == Some(crate::stop::StopReason::Cancelled) {
        info!(ticket = %ticket.id, "Engineer run interrupted by a code-driven cancellation — leaving the ticket for the replacement run");
        return;
    }

    // Hard failure: the pause and its notice are one commit; no ticket comment.
    let terms = match agent.failure.clone() {
        Some(error) => notice::Terms::new(
            agent.failure_class,
            agent.failure_attempts,
            crate::util::failure_detail(&error, "engineer failure"),
        ),
        None => notice::Terms::plain("the engineer produced no output"),
    };
    notice::stop_workspace(
        ticket,
        notice::Stage::Development,
        notice::Cause::Engineer { terms },
        job_id,
    )
    .await;

    if crate::shutdown::aborting() {
        info!(
            ticket = %ticket.id,
            "Engineer failure cut short by shutdown/drain after the pause — job stays launched for boot resume",
        );
        return;
    }

    info!(
        ticket = %ticket.id,
        "Engineer hard failure — workspace paused, ticket reset for a fresh development attempt"
    );
    let _ = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await;
}
