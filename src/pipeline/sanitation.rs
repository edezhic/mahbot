//! InSanitation phase module — inspect new/untracked files before commit.

use std::sync::Arc;

use crate::outcome::Outcome;
use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, substitute};
use crate::workspace_profile::Staffed;
use crate::{Agent, Role, Workspace};

use super::{
    BoardStore, StageRunKind, TicketPhase, TransitionCtx, board, bounce_to_development, error,
    guard_job_phase, guard_stage, info, list_new_or_untracked_files, notice, pause_freezing,
    reset_phase_attempt, run_git_status, run_stage_agent, sync_phase_job_task, warn,
    with_comment_and_transition,
};

pub(crate) async fn run(ticket: Arc<Ticket>, ws: Workspace, job_id: String) {
    if guard_job_phase(&ticket.id, TicketPhase::InSanitation, &job_id).await {
        return;
    }
    dispatch_sanitation(ticket, ws, &job_id).await;
}

/// Done without a comment row, deleting any launched phase jobs: the git fallbacks stay silent in
/// ticket history.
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

/// Why there is no usable repository — git missing, or the root not a repo — or `None`.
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

/// Clear the roster, then finalize at Done from the git status. A declining transition is not a
/// round failure; `Err` carries the full chain.
async fn finalize_sanitation_ticket(
    ticket: &Ticket,
    ws: &Workspace,
    job_id: &str,
) -> Result<(), String> {
    if let Err(e) =
        crate::jobs::clear_launched_agents_for_job(&crate::session::store().conn, job_id).await
    {
        warn!(
            ticket = %ticket.id,
            job = %job_id,
            error = %e,
            "Failed to clear running agents on stage handoff"
        );
    }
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
            // A pipeline auto-commit is a ref-only change the watcher never reports: tell the GUI
            // footer.
            crate::git::commands::notify_git_commit(ws.as_path());
            finalize_commit_and_transition(ticket, commit_info, phase).await;
            Ok(())
        }
        Err(e) => Err(format!("{e:#}")),
    }
}

/// Finalize at Done, or stop the round: one that cannot finish must never leave its phase job
/// behind.
async fn finish_or_stop(ticket: &Ticket, ws: &Workspace, job_id: &str) {
    if let Err(cause) = finalize_sanitation_ticket(ticket, ws, job_id).await {
        stop_sanitation_round(ticket, job_id, &cause).await;
    }
}

/// Stop a round that could not finish: the cause logged and noticed, the workspace frozen, the
/// phase job deleted; the ticket re-drives on unpause.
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

/// A round that died without a usable verdict: the cut-short flag is read BEFORE the reset, whose
/// own cancellation must not turn a failure into a cancellation.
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

/// After a successful `git commit`: persist its metadata and move the ticket to Done in one tx.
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

/// `role_name` is the custom role staffing the stage, written beside the pass comment; `None` for
/// the shipped agent.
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
    // No slot: the stage runs the shipped sanitation role.
    let staffed = Staffed::fixed(Role::Sanitation);
    let untracked_files = match list_new_or_untracked_files(ws.as_path()).await {
        Ok(files) if files.is_empty() => {
            // No new/untracked files — commit straight to Done without the agent, no bounce budget.
            finish_or_stop(&ticket, &ws, job_id).await;
            return;
        }
        Ok(files) => files.join("\n"),
        Err(e) => {
            let Some(reason) = missing_repo_reason(&ws).await else {
                // A genuine read failure: stop the round rather than let the agent inspect a
                // placeholder list.
                stop_sanitation_round(&ticket, job_id, &format!("{e:#}")).await;
                return;
            };
            // No usable repository: the round proceeds without a file list, and Done comes without
            // a commit.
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
