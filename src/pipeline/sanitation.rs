//! InSanitation phase module — inspect new/untracked files before commit.

use std::sync::Arc;

use crate::outcome::Outcome;
use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, substitute};
use crate::workspace_profile::Slot;
use crate::{Agent, Role, Workspace};

use super::{
    BoardStore, StageRunKind, TicketPhase, TransitionCtx, board, bounce_to_development,
    clear_implementation_roster, error, guard_job_phase, guard_stage, info,
    list_new_or_untracked_files, notice, pause_freezing, reset_phase_attempt, run_git_status,
    run_stage_agent, sync_phase_job_task, warn, with_comment_and_transition,
};

pub(crate) async fn run(ticket: Arc<Ticket>, ws: Workspace, job_id: String) {
    if guard_job_phase(&ticket.id, TicketPhase::InSanitation, &job_id).await {
        return;
    }
    dispatch_sanitation(ticket, ws, &job_id).await;
}

/// Transition a ticket to Done without writing a comment row, and delete any launched phase
/// jobs. Git-related Done cases (no git, not a repo, clean tree) use this so the fallback stays
/// silent in ticket history; `reason` keeps the cause in the log.
async fn transition_ticket_to_done_no_comment(ticket: &Ticket, source: TicketPhase, reason: &str) {
    if matches!(
        with_comment_and_transition(
            TransitionCtx::notifying(
                ticket,
                source,
                TicketPhase::Done,
                "Finalize",
                Role::Sanitation.as_str(),
            ),
            async |_tx| Ok(()),
        )
        .await,
        Outcome::Done
    ) {
        info!(ticket = %ticket.id, "{reason}");
        let _ = crate::jobs::complete_ticket_phase_jobs(&crate::session::store().conn, &ticket.id)
            .await;
    }
}

/// Why the workspace has no usable repository — git not installed, or the root not a repo — or
/// `None` when it has one. Both halves are the precondition for every git read and the commit.
async fn missing_repo_reason(ws: &Workspace) -> Option<&'static str> {
    if !crate::git::commands::git_is_installed().await {
        return Some("Git not installed — moving to Done without commit");
    }
    if !crate::git::commands::is_git_repo(ws.as_path()) {
        return Some("Not a git repo — moving to Done without commit");
    }
    None
}

fn commit_message(ticket: &Ticket) -> String {
    format!("{}{}", ticket.label.commit_prefix(), ticket.title)
}

/// Shared sanitation finalize tail: clear the implementation roster and finalize the ticket at
/// Done via its git status. A Done transition that declines — the ticket was moved externally,
/// or the transition errored — is not a round failure.
///
/// `Err` carries the full failure chain (including the git process output) when the repository
/// state could not be read or the commit failed; the caller stops the round. `Ok(())` means the
/// finalize ran to its end.
async fn finalize_sanitation_ticket(
    ticket: &Ticket,
    ws: &Workspace,
    job_id: &str,
) -> Result<(), String> {
    clear_implementation_roster(&crate::session::store().conn, job_id, &ticket.id).await;
    let phase = TicketPhase::InSanitation;

    if let Some(reason) = missing_repo_reason(ws).await {
        transition_ticket_to_done_no_comment(ticket, phase, reason).await;
        return Ok(());
    }

    let porcelain = run_git_status(ws.as_path())
        .await
        .map_err(|e| format!("{e:#}"))?;

    if porcelain.trim().is_empty() {
        transition_ticket_to_done_no_comment(
            ticket,
            phase,
            "Clean working tree — moving to Done without commit",
        )
        .await;
        return Ok(());
    }

    match crate::git::commands::run_git_commit(ws.as_path(), &commit_message(ticket)).await {
        Ok(commit_info) => {
            // A pipeline auto-commit is a ref-only change the file watcher never reports, so
            // notify the GUI to refresh the footer instead of waiting for the remote timer.
            crate::git::commands::notify_git_commit(ws.as_path());
            finalize_commit_and_transition(ticket, commit_info, phase).await;
            Ok(())
        }
        Err(e) => Err(format!("{e:#}")),
    }
}

/// The round's tail: finalize the ticket at Done, or stop the round when the repository state
/// could not be read or the commit failed — a round that cannot finish must never leave its
/// phase job behind for the puller to re-drive.
async fn finish_or_stop(ticket: &Ticket, ws: &Workspace, job_id: &str) {
    if let Err(cause) = finalize_sanitation_ticket(ticket, ws, job_id).await {
        stop_sanitation_round(ticket, job_id, &cause).await;
    }
}

/// Stop a sanitation round that could not finish: the full cause in the log and in the Manager
/// notice, the workspace frozen, the phase job deleted. The ticket stays in `InSanitation` and
/// the round re-drives on unpause — in the same session, so it may go back to development
/// instead of straight to the commit. This death has its own notice and gains no second one.
async fn stop_sanitation_round(ticket: &Ticket, job_id: &str, cause: &str) {
    error!(
        ticket = %ticket.id,
        error = %cause,
        "Sanitation round could not finish — stopping the round and freezing the workspace"
    );

    reset_phase_attempt(
        ticket,
        TicketPhase::InSanitation,
        job_id,
        Some(notice::Cause::SanitationStop {
            terms: notice::Terms::plain(crate::util::failure_detail(cause, "sanitation failure")),
        }),
    )
    .await;
}

/// A sanitation round that died without a usable verdict: the agent never answered, or its verdict
/// could not be read. The cut-short flag is read BEFORE the reset — the reset's own cancellation of
/// this round must not turn a failure into the cancellation it looks like afterwards — and only a
/// genuine death is reported.
async fn reset_sanitation_attempt(
    ticket: &Ticket,
    agent: &Agent,
    job_id: &str,
    produced: notice::Produced,
    terms: notice::Terms,
) {
    let death = (!agent.cut_short()).then(|| {
        notice::Cause::Participants(vec![notice::Member {
            label: "sanitation agent".to_string(),
            produced,
            terms,
        }])
    });
    reset_phase_attempt(ticket, TicketPhase::InSanitation, job_id, death).await;
}

/// After a successful `git commit`, persist the metadata and transition the ticket to Done
/// atomically.
async fn finalize_commit_and_transition(
    ticket: &Ticket,
    commit_info: crate::git::commands::CommitInfo,
    source: TicketPhase,
) {
    let phase_label = source.as_ref();

    crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(&ticket.id);

    let log_label = format!(
        "finalize Done transition from {phase_label} ({})",
        commit_info.short_hash(),
    );

    if matches!(
        with_comment_and_transition(
            TransitionCtx::notifying(
                ticket,
                source,
                TicketPhase::Done,
                &log_label,
                Role::Sanitation.as_str(),
            ),
            async |tx| {
                BoardStore::set_commit_info_tx(
                    tx,
                    &ticket.id,
                    &commit_info.hash,
                    commit_info.lines_added,
                    commit_info.lines_removed,
                )
                .await?;
                Ok(())
            },
        )
        .await,
        Outcome::Done
    ) {
        info!(ticket = %ticket.id, "Committed {}, moving to Done", commit_info.short_hash());
        let _ = crate::jobs::complete_ticket_phase_jobs(&crate::session::store().conn, &ticket.id)
            .await;
    }
}

/// The sanitation post-run tail. `role_name` is the custom role that staffs the stage, which the
/// pass comment is written beside; `None` for the shipped sanitation agent.
pub(crate) async fn finalize_sanitation_stage(
    ticket: &Ticket,
    agent: &mut Agent,
    response: Option<&str>,
    job_id: &str,
    ws: &Workspace,
    role_name: Option<&str>,
    paused: bool,
) {
    if guard_stage(
        &ticket.id,
        TicketPhase::InSanitation,
        "Sanitation",
        response,
        job_id,
    )
    .await
    {
        return;
    }
    // A cooperative pause-freeze (only possible with no agent response) leaves the job in place.
    if paused {
        pause_freezing(ticket, job_id).await;
        return;
    }
    if response.is_none() {
        warn!(
            ticket = %ticket.id,
            agent_id = %agent.agent_id,
            "Sanitation agent returned no output — resetting for a fresh attempt"
        );
        let error = agent
            .failure
            .as_deref()
            .unwrap_or("the sanitation agent produced no output");
        let terms = notice::Terms::new(
            agent.failure_class,
            agent.failure_attempts,
            crate::util::failure_detail(error, "sanitation agent failure"),
        );
        reset_sanitation_attempt(ticket, agent, job_id, notice::Produced::NoAnswer, terms).await;
        return;
    }

    let extraction_prompt = crate::prompt::load_prompt("extraction/sanitation.md");
    match agent
        .extract_verdict::<crate::SanitationVerdict>(&extraction_prompt, None, None)
        .await
    {
        Ok(verdict) => {
            process_sanitation_verdict(ticket, job_id, verdict, ws, role_name).await;
        }
        Err(failure) => {
            warn!(
                ticket = %ticket.id,
                agent_id = %agent.agent_id,
                error = %failure,
                "Failed to extract sanitation verdict — resetting for a fresh attempt"
            );
            reset_sanitation_attempt(
                ticket,
                agent,
                job_id,
                notice::Produced::UnreadableVerdict,
                notice::Terms::of_extraction(&failure),
            )
            .await;
        }
    }
}

async fn dispatch_sanitation(ticket: Arc<Ticket>, ws: Workspace, job_id: &str) {
    // Who staffs sanitation, resolved before the round's prologue: an assignment that cannot be
    // read, or one that edits a folder another editor holds, waits for a later tick instead of
    // re-running that prologue every tick.
    let profile = crate::workspace_profile::read(&ws).profile;
    let Some(staffed) = super::stage_staffing(&profile, &ws, Slot::InSanitation, &ticket.id).await
    else {
        return;
    };
    let untracked_files = match list_new_or_untracked_files(ws.as_path()).await {
        Ok(files) if files.is_empty() => {
            // No new/untracked files — skip the sanitation agent and commit straight to Done (no
            // bounce budget consumed). The skip is silent in ticket history.
            finish_or_stop(&ticket, &ws, job_id).await;
            return;
        }
        Ok(files) => files.join("\n"),
        Err(e) => {
            let Some(reason) = missing_repo_reason(&ws).await else {
                // A genuine repository-state read failure: stop the round rather than let the
                // agent inspect a placeholder list and commit the tree uninspected.
                stop_sanitation_round(&ticket, job_id, &format!("{e:#}")).await;
                return;
            };
            // No usable repository: the agent round proceeds without a file list and the
            // finalize moves the ticket to Done without a commit.
            warn!(
                ticket = %ticket.id,
                error = %e,
                reason,
                "Failed to list untracked files — proceeding without a file list",
            );
            String::from("(could not list untracked files)")
        }
    };

    let prompt = substitute(
        &crate::prompt::load_prompt("sanitation.md"),
        &[
            ("{{ticket_title}}", &ticket.title),
            ("{{ticket_description}}", &ticket.description),
            ("{{untracked_files}}", &untracked_files),
        ],
    );

    let conn = &crate::session::store().conn;
    sync_phase_job_task(conn, &ticket.id, job_id, &prompt).await;

    run_stage_agent(
        &ticket,
        &ws,
        job_id,
        &prompt,
        StageRunKind::Sanitation,
        &staffed,
    )
    .await;
}

async fn process_sanitation_verdict(
    ticket: &Ticket,
    job_id: &str,
    verdict: crate::SanitationVerdict,
    ws: &Workspace,
    role_name: Option<&str>,
) {
    if verdict.pass {
        let passed_suffix = if verdict.garbage_files.is_empty() {
            ""
        } else {
            " (files reviewed)"
        };
        let comment = format!(
            "🧹 Sanitation passed{passed_suffix}: {rationale}",
            rationale = verdict.rationale
        );
        if let Err(e) = board()
            .add_comment(&ticket.id, Role::Sanitation.as_str(), role_name, &comment)
            .await
        {
            warn!(ticket = %ticket.id, error = %e, "Failed to record sanitation pass comment");
        }
        finish_or_stop(ticket, ws, job_id).await;
    } else {
        let garbage_list = verdict.garbage_files.join("\n- ");
        let comment = substitute(
            &load_prompt("pipeline/sanitation_failed_comment.md"),
            &[
                ("{{garbage_list}}", &garbage_list),
                ("{{rationale}}", &verdict.rationale),
            ],
        );
        bounce_to_development(
            ticket,
            TicketPhase::InSanitation,
            "Sanitation",
            super::Author {
                role: Role::Sanitation.as_str(),
                name: role_name,
            },
            Role::Sanitation.as_str(),
            &comment,
            job_id,
        )
        .await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::board::TicketLabel;
    use crate::util::test::TicketFixture;

    #[test]
    fn the_commit_subject_carries_the_ticket_label() {
        let ticket = |label| {
            TicketFixture::new("t1", TicketPhase::InSanitation)
                .title("Remove the dead helper")
                .label(label)
                .build()
        };
        for (label, prefix) in [
            (TicketLabel::Feat, "[feat] "),
            (TicketLabel::Fix, "[fix] "),
            (TicketLabel::Maint, "[maint] "),
        ] {
            assert_eq!(
                commit_message(&ticket(label)),
                format!("{prefix}Remove the dead helper")
            );
        }
    }
}
