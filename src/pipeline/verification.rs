//! Verification phase helpers — the reviewer and tester slots' prompts and the consolidated
//! verification comment.

use std::fmt::Write as _;
use std::path::Path;

use tracing::{debug, warn};

use crate::git::commands::{
    has_unstaged_changes, run_git_add_all, run_git_head, run_git_status, run_git_worktree_identity,
    run_git_worktree_snapshot, run_git_write_tree,
};
use crate::pipeline::board::Ticket;
use crate::prompt::{deal_sections, load_prompt, load_prompt_sections, substitute};
use crate::workspace_profile::{Profile, Slot, Staffed};
use crate::{DiagnosticsCommands, Role, Workspace};

use super::SlotSpec;

/// The comment role the consolidated verification is recorded under.
pub(crate) const STAGE: &str = "Verification";

/// Rendered ahead of the verdict when the reviewers were staffed but not dispatched (content
/// unchanged).
pub(crate) const SKIPPED_REVIEW_NOTE: &str = "\
**Code review skipped** — the content is identical to what the reviewers were \
last handed on this ticket (same commit, same working tree, no changes since), \
so they were not dispatched again. The functional check still ran.\n\n";

/// The content identity the reviewers were handed (`HEAD` plus the tree), read before the cohorts
/// run; on resume, after whatever the interrupted attempt left.
pub(crate) struct ReviewBase {
    pub head: String,
    pub tree: String,
}

/// One reviewer slot: the review prompt filled with the engineer's response, the commands brief
/// and the approval criteria, and its strided share of the review angles. The verdict is extracted
/// from the answer after the round by the row's schema.
pub(crate) fn reviewer_slot(
    ticket: &Ticket,
    profile: &Profile,
    staffed: &Staffed,
    commands_brief: &str,
    k: usize,
    count: usize,
) -> SlotSpec {
    let criteria = criteria_block(profile, Slot::Reviewer, staffed);
    let response = engineer_response(ticket);
    let base = substitute(
        &load_prompt("review.md"),
        &[
            ("{{agent_response}}", &response),
            ("{{project_commands}}", commands_brief),
            ("{{criteria}}", &criteria),
        ],
    );
    let angles = deal_sections(&load_prompt_sections("review_angles.md"), count, k);
    SlotSpec {
        role: super::staffed_role_name(staffed),
        task: format!("{base}\n\n{angles}"),
        cohort: "reviewer".to_string(),
    }
}

/// The single functional-tester slot: the QA prompt filled with the engineer's response, the
/// commands brief and the approval criteria, and the QA angles. The verdict is extracted from the
/// answer after the round by the row's schema.
pub(crate) fn tester_slot(
    ticket: &Ticket,
    profile: &Profile,
    staffed: &Staffed,
    commands_brief: &str,
) -> SlotSpec {
    let criteria = criteria_block(profile, Slot::Tester, staffed);
    let response = engineer_response(ticket);
    let base = substitute(
        &load_prompt("qa.md"),
        &[
            ("{{agent_response}}", &response),
            ("{{project_commands}}", commands_brief),
            ("{{criteria}}", &criteria),
        ],
    );
    let angles = deal_sections(&load_prompt_sections("qa_angles.md"), 1, 0);
    SlotSpec {
        role: super::staffed_role_name(staffed),
        task: format!("{base}\n\n{angles}"),
        cohort: "tester".to_string(),
    }
}

/// The project-commands brief for the verification prompts: the commands in order, or the notice
/// that none run.
pub(crate) fn commands_brief(commands: Option<&DiagnosticsCommands>) -> String {
    let Some(commands) = commands.filter(|c| !c.is_empty()) else {
        return load_prompt("pipeline/round_commands_none.md");
    };
    let list = commands
        .commands()
        .iter()
        .filter_map(|(label, cmd)| cmd.map(|cmd| format!("- {label}: `{cmd}`")))
        .collect::<Vec<_>>()
        .join("\n");
    substitute(
        &load_prompt("pipeline/round_commands.md"),
        &[("{{commands}}", &list)],
    )
}

/// The approval criteria a prompt carries: the owner's text, the shipped list for a shipped role,
/// or the role's own instructions. Never empty.
fn criteria_block(profile: &Profile, slot: Slot, staffed: &Staffed) -> String {
    let body = profile.judged_by(slot, staffed).map_or_else(
        || {
            load_prompt("criteria_own_instructions.md")
                .trim()
                .to_string()
        },
        |judged| judged.text().to_string(),
    );
    substitute(
        &load_prompt("criteria_section.md"),
        &[("{{criteria}}", &body)],
    )
}

/// The engineer's latest comment: the response the reviewers and tester judge.
fn engineer_response(ticket: &Ticket) -> String {
    ticket
        .comments
        .iter()
        .rev()
        .find(|c| c.role == Role::Engineer.as_str())
        .map_or_else(
            || {
                load_prompt("pipeline/no_engineer_response.md")
                    .trim()
                    .to_string()
            },
            |c| c.content.clone(),
        )
}

/// Read the content identity the reviewers are handed (`HEAD` plus the tree), before the cohorts
/// run; an unreadable repository leaves no base.
pub(crate) async fn read_review_base(ws: &Workspace) -> Option<ReviewBase> {
    match run_git_worktree_identity(ws.as_path()).await {
        Ok((head, tree)) => Some(ReviewBase { head, tree }),
        Err(e) => {
            debug!(
                workspace = %ws.name,
                error = %e,
                "Could not read the reviewed content identity",
            );
            None
        }
    }
}

/// Whether the code review may be skipped: the tree is identical to the recorded reviewed base. A
/// git failure is fail-open.
pub(crate) async fn skip_review_for_identical_content(ticket: &Ticket, ws: &Workspace) -> bool {
    if !super::git_usable(ws).await {
        return false;
    }
    match compute_review_skip(ticket, ws.as_path()).await {
        Ok(skip) => skip,
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                error = %e,
                "Git status check failed for skip-review — dispatching the reviewers",
            );
            false
        }
    }
}

fn should_skip_review(
    reviewed_head: Option<&str>,
    reviewed_tree: Option<&str>,
    current_head: Option<&str>,
    current_tree: Option<&str>,
    porcelain: &str,
) -> bool {
    let (Some(base_head), Some(base_tree), Some(head), Some(tree)) =
        (reviewed_head, reviewed_tree, current_head, current_tree)
    else {
        return false;
    };
    head == base_head && tree == base_tree && !has_unstaged_changes(porcelain)
}

async fn compute_review_skip(ticket: &Ticket, repo_path: &Path) -> anyhow::Result<bool> {
    let porcelain = run_git_status(repo_path).await?;
    let head = run_git_head(repo_path).await.ok();
    let tree = run_git_write_tree(repo_path).await.ok();
    if (head.is_none() || tree.is_none()) && ticket.reviewed_head.is_some() {
        warn!(
            ticket = %ticket.id,
            head = head.is_some(),
            tree = tree.is_some(),
            "Could not compute full content identity — dispatching the reviewers",
        );
    }
    Ok(should_skip_review(
        ticket.reviewed_head.as_deref(),
        ticket.reviewed_tree.as_deref(),
        head.as_deref(),
        tree.as_deref(),
        &porcelain,
    ))
}

async fn working_tree_churn(repo_path: &Path) -> anyhow::Result<i64> {
    let snapshot = run_git_worktree_snapshot(repo_path).await?;
    // An unborn HEAD is not a valid churn baseline: `Err` lets the caller default the base.
    if snapshot.unborn_head {
        anyhow::bail!("Repository has no commits — no churn baseline");
    }
    // Churn calibration uses only exact line counts; the untracked file-count must NOT influence
    // it.
    Ok(snapshot.stats.added + snapshot.stats.removed)
}

/// Compute the reviewer count: churn calibrates the band (1 up to
/// [`crate::pipeline::verdict::DEFAULT_REVIEW_COUNT_LOW_CHURN`] changed lines, 2 below
/// [`crate::pipeline::verdict::DEFAULT_REVIEW_COUNT_HIGH_CHURN`], `MAX_REVIEWERS` from there),
/// the priority floor applies on top, and unmeasurable churn falls back to
/// [`crate::pipeline::verdict::DEFAULT_REVIEW_COUNT_UNMEASURABLE`].
///
/// Always between one reviewer and the ceiling: an empty cohort would be indistinguishable from the
/// identical-content skip, which the *plan* decides.
pub(crate) async fn compute_reviewer_count(ticket: &Ticket, repo_path: &Path) -> usize {
    use crate::pipeline::verdict::{
        DEFAULT_REVIEW_COUNT_UNMEASURABLE, review_agent_count, review_base_from_signals,
    };

    let base = match working_tree_churn(repo_path).await {
        Ok(total) => {
            let base = review_base_from_signals(total);
            debug!(
                ticket = %ticket.id,
                total_churn = total,
                reviewer_base = base,
                "Reviewer count calibration: base {base} from total churn",
            );
            base
        }
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                error = %e,
                "Could not compute working-tree churn — reviewer base defaults to {DEFAULT_REVIEW_COUNT_UNMEASURABLE}",
            );
            DEFAULT_REVIEW_COUNT_UNMEASURABLE
        }
    };
    review_agent_count(base, ticket.priority)
}

/// Stage the working tree for the next round's skip check, returning whether staging was attempted
/// and succeeded.
///
/// `git add -A` runs here and only here: the next round's skip check reads HEAD and the *index*, so
/// the index must end a recorded round holding the working tree. It runs BEFORE the board
/// transition, so the next stage (sanitation, or a re-dispatched development round) never overlaps
/// it on the repository index.
///
/// A verification round reads, so an agent may be editing the tree while it runs, and what is
/// staged is the tree as it then stands.
pub(crate) async fn stage_reviewed_tree(ws: &Workspace, ticket_id: &str, review_ran: bool) -> bool {
    if !review_ran || !super::git_usable(ws).await {
        return false;
    }
    if let Err(e) = run_git_add_all(ws.as_path()).await {
        warn!(
            ticket = %ticket_id,
            error = %e,
            "Failed to stage changes after review — reviewed base not recorded",
        );
        return false;
    }
    true
}

/// Write the ticket's reviewed base from the identity read before the round, once the round's tree
/// was staged and its outcome was applied (pass OR bounce). A staging failure leaves the base
/// unrecorded — fail-open, so the next round re-reviews.
pub(crate) async fn record_reviewed_base(
    ticket_id: &str,
    base: Option<&ReviewBase>,
    staged_and_applied: bool,
) {
    if !staged_and_applied {
        return;
    }
    let Some(base) = base else {
        warn!(
            ticket = %ticket_id,
            "Could not read the reviewed content before the round — reviewed base not recorded",
        );
        return;
    };
    if let Err(e) = super::board::store()
        .set_reviewed_base(ticket_id, Some(&base.head), Some(&base.tree))
        .await
    {
        warn!(
            ticket = %ticket_id,
            error = %e,
            "Failed to record reviewed base — later rounds will re-review",
        );
    } else {
        debug!(ticket = %ticket_id, "Recorded reviewed base after verification");
    }
}

/// The project-commands result: the comment section recording the run, and whether every command
/// passed (vacuously true when none is configured).
pub(crate) struct ProjectCommands {
    pub section: String,
    pub passed: bool,
}

/// Run the workspace's project commands in order, stopping at the first failure. The judgement is
/// the exit status alone (`Some(0)` passes); output is kept for the comment but never read to
/// decide. Runs concurrently with the verification slots; the pass owns the future, so dropping
/// the pass cancels the run. `Ok(None)` means the workspace paused before the next command
/// started: the pass hands over and re-runs the commands on resume.
pub(crate) async fn run_project_commands(
    commands: Option<&DiagnosticsCommands>,
    ws: &crate::Workspace,
) -> anyhow::Result<Option<ProjectCommands>> {
    let Some(commands) = commands.filter(|c| !c.is_empty()) else {
        return Ok(Some(ProjectCommands {
            section: String::new(),
            passed: true,
        }));
    };
    let mut lines = String::new();
    let mut failed_label: Option<&str> = None;
    for (label, cmd) in commands.commands() {
        let Some(cmd) = cmd else {
            continue;
        };
        if crate::workspace::paused_now(&ws.name)
            .await
            .unwrap_or(false)
        {
            return Ok(None);
        }
        let started = std::time::Instant::now();
        let elapsed = || started.elapsed().as_secs_f64();
        match crate::tools::shell::ShellTool::new(crate::tools::shell::ShellMode::Full)
            .execute_with_status(ws, serde_json::json!({ "command": cmd }))
            .await
        {
            Ok((_output, Some(0))) => {
                let _ = writeln!(lines, "- {label} (`{cmd}`): PASSED in {:.1}s", elapsed());
            }
            Ok((output, exit_code)) => {
                failed_command_record(&mut lines, label, cmd, elapsed(), exit_code, &output);
                failed_label = Some(label);
                break;
            }
            Err(e) => {
                write_failed(&mut lines, label, cmd, elapsed(), "", &e.to_string());
                failed_label = Some(label);
                break;
            }
        }
    }
    let footer = match failed_label {
        Some(label) => format!("{} `{label}`", load_prompt("pipeline/commands_failed.md")),
        None => load_prompt("pipeline/commands_passed.md"),
    };
    Ok(Some(ProjectCommands {
        section: format!("**Project commands**\n\n{}\n\n{footer}", lines.trim_end()),
        passed: failed_label.is_none(),
    }))
}

/// One failed command's record: the exit status, then the output naming the failure, cut to the
/// failure lines and their context when it is long.
fn failed_command_record(
    lines: &mut String,
    label: &str,
    cmd: &str,
    elapsed: f64,
    exit_code: Option<i32>,
    output: &str,
) {
    let suffix = exit_code.map_or_else(
        || " (terminated by signal)".to_string(),
        |code| format!(" (exit status {code})"),
    );
    let output = output.trim();
    let display = if output.is_empty() {
        "(no output)".to_string()
    } else {
        crate::util::excerpt::failure_excerpt(output)
    };
    write_failed(lines, label, cmd, elapsed, &suffix, &display);
}

/// Write a failed command's record: the verdict line, then its text in a fence no backtick run can
/// close.
fn write_failed(
    lines: &mut String,
    label: &str,
    cmd: &str,
    elapsed: f64,
    suffix: &str,
    text: &str,
) {
    let longest = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat((longest + 1).max(3));
    let _ = writeln!(
        lines,
        "- {label} (`{cmd}`): FAILED in {elapsed:.1}s{suffix}\n\n{fence}\n{text}\n{fence}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::board::{TicketLabel, TicketPhase};

    fn ticket_with_priority(priority: i64) -> Ticket {
        Ticket {
            id: "ticket-1".to_string(),
            title: "T".to_string(),
            description: "D".to_string(),
            phase: TicketPhase::Verification,
            last_transition_actor: String::new(),
            workspace_name: "ws".to_string(),
            created_at: String::new(),
            updated_at: String::new(),
            comments: Vec::new(),
            prerequisites: Vec::new(),
            supersedes: None,
            superseded_by: None,
            commit_hash: None,
            lines_added: None,
            lines_removed: None,
            reporter: "manager".to_string(),
            is_archived: false,
            priority,
            label: TicketLabel::Feat,
            reviewed_head: None,
            reviewed_tree: None,
            done_at: None,
            bounce_count: 0,
        }
    }

    #[test]
    fn should_skip_review_only_on_identical_content_and_a_clean_tree() {
        assert!(should_skip_review(
            Some("head"),
            Some("tree"),
            Some("head"),
            Some("tree"),
            ""
        ));
        assert!(
            should_skip_review(
                Some("head"),
                Some("tree"),
                Some("head"),
                Some("tree"),
                "M  src/lib.rs\n"
            ),
            "a staged-only change keeps the tree identical and may skip"
        );
        assert!(
            !should_skip_review(
                Some("head"),
                Some("tree"),
                Some("head"),
                Some("tree"),
                " M src/lib.rs\n"
            ),
            "an unstaged change must dispatch the reviewers"
        );
        assert!(!should_skip_review(
            Some("head"),
            Some("tree"),
            Some("other"),
            Some("tree"),
            ""
        ));
        assert!(!should_skip_review(
            Some("head"),
            Some("tree"),
            Some("head"),
            Some("other"),
            ""
        ));
        assert!(!should_skip_review(
            None,
            Some("tree"),
            Some("head"),
            Some("tree"),
            ""
        ));
        assert!(!should_skip_review(
            Some("head"),
            Some("tree"),
            None,
            Some("tree"),
            ""
        ));
    }

    /// Reviewer count scales with changed lines: 1 up to 2000, 2 below 10000, 3 from there.
    #[tokio::test]
    async fn review_count_calibrates_on_working_tree_churn() {
        let (_dir, repo_path) = crate::util::test::init_temp_repo_unstored();
        let mut ticket = ticket_with_priority(1);
        assert_eq!(compute_reviewer_count(&ticket, &repo_path).await, 1);

        std::fs::write(repo_path.join("test.txt"), "x\n".repeat(2001)).unwrap();
        assert_eq!(compute_reviewer_count(&ticket, &repo_path).await, 2);
        ticket.priority = 0;
        assert_eq!(compute_reviewer_count(&ticket, &repo_path).await, 2);

        std::fs::write(repo_path.join("test.txt"), "x\n".repeat(10_000)).unwrap();
        assert_eq!(compute_reviewer_count(&ticket, &repo_path).await, 3);
    }

    /// Unmeasurable churn falls back to 2 reviewers, not the ceiling.
    #[tokio::test]
    async fn unmeasurable_churn_falls_back_to_two_reviewers() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut ticket = ticket_with_priority(1);
        assert_eq!(
            compute_reviewer_count(&ticket, dir.path()).await,
            2,
            "a non-git folder has no measurable churn and gets 2 reviewers"
        );
        ticket.priority = 0;
        assert_eq!(
            compute_reviewer_count(&ticket, dir.path()).await,
            2,
            "the P0 floor still applies to the 2-reviewer fallback"
        );
    }
}
