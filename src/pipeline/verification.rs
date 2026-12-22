//! The `verification` stage runs the workspace's project commands, the read-only code reviewers and
//! the single functional tester together on one phase job, producing ONE consolidated comment and
//! one advance/bounce decision. Project commands are the round's own work, not a roster slot, and a
//! failure's record carries the output naming it ([`failed_command_record`]).
//!
//! Cohorts are told apart by stored `agents.kind` labels, never slot order, and a roster of another
//! shape is never resumed. The identical-content skip, churn-calibrated reviewer count and
//! reviewed-base recording are reviewer-only: the tester is never skipped.
//!
//! Staffing comes from the workspace's profile: the shipped role, a custom role in its place, or —
//! reviewers alone — nobody. The round bounces on any failed project command or any verdict under
//! [`PASS_SCORE`].

use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use crate::git::commands::{
    has_unstaged_changes, run_git_add_all, run_git_head, run_git_status, run_git_worktree_snapshot,
    run_git_write_tree,
};
use crate::outcome::Outcome;
use crate::pipeline::board::Ticket;
use crate::prompt::{load_prompt, load_prompt_sections, substitute};
use crate::tools::shell::{ShellMode, ShellTool};
use crate::util::excerpt::failure_excerpt;
use crate::workspace_profile::{Profile, Slot, SlotRole, Staffed};
use crate::{DiagnosticsCommands, Role, Workspace};

use super::{
    AgentSlot, ExtractionMode, MemberOutcome, ParallelVerdict, TicketPhase, TransitionCtx,
    agent_slot_from_roster_row, bounce_to_development, build_agent_slots, build_round_grouping,
    comment_and_transition, debug, guard_job_phase, info, insert_round_slots, notice,
    pause_freezing, read_roster_or_bail, rearm_resumed_slots, render_joint_comment,
    reset_phase_attempt, run_parallel_agents, sync_phase_job_task, warn,
};

pub(crate) const STAGE: &str = "Verification";

const ACTIVE_PHASE: TicketPhase = TicketPhase::Verification;

const SUCCESS_PHASE: TicketPhase = TicketPhase::InSanitation;

/// The functional tester runs exactly one agent per round; no round may run without it.
const TESTER_COUNT: usize = 1;

/// Rendered ahead of the verdict when the reviewers were staffed but not dispatched (content
/// unchanged).
const SKIPPED_REVIEW_NOTE: &str = "\
**Code review skipped** — the content is identical to what the reviewers were \
last handed on this ticket (same commit, same working tree, no changes since), \
so they were not dispatched again. The functional check still ran.\n\n";

/// The score a verdict must reach to pass; below it the round bounces.
const PASS_SCORE: u8 = 9;

/// Static metadata for one cohort: its slot, work prompt, angle supplements and extraction prompt.
#[derive(Copy, Clone)]
struct Cohort {
    slot: Slot,
    kind: crate::jobs::AgentKind,
    prompt_template: &'static str,
    angles_path: &'static str,
    extraction_prompt_path: &'static str,
}

/// Read-only code reviewers; the cohort size is calibrated per round.
const REVIEWER: Cohort = Cohort {
    slot: Slot::Reviewer,
    kind: crate::jobs::AgentKind::Reviewer,
    prompt_template: "review.md",
    angles_path: "review_angles.md",
    extraction_prompt_path: "extraction/reviewer.md",
};

/// The functional tester — the participant that may run the product.
const TESTER: Cohort = Cohort {
    slot: Slot::Tester,
    kind: crate::jobs::AgentKind::Tester,
    prompt_template: "qa.md",
    angles_path: "qa_angles.md",
    extraction_prompt_path: "extraction/qa.md",
};

impl Cohort {
    /// The round's work prompt with the response, the commands brief and the approval criteria.
    fn prompt(self, ticket: &Ticket, commands_brief: &str, criteria_block: &str) -> String {
        substitute(
            &load_prompt(self.prompt_template),
            &[
                ("{{agent_response}}", engineer_response(ticket)),
                ("{{project_commands}}", commands_brief),
                ("{{criteria}}", criteria_block),
            ],
        )
    }

    fn angles(self) -> Vec<String> {
        load_prompt_sections(self.angles_path)
    }

    fn extraction_prompt(self) -> String {
        load_prompt(self.extraction_prompt_path)
    }

    /// This participant's name: the tester is its only member, reviewers are numbered by slot.
    fn label(self, slot: &AgentSlot) -> String {
        match self.kind {
            crate::jobs::AgentKind::Tester => "functional tester".to_string(),
            _ => format!("code reviewer {}", slot.idx + 1),
        }
    }
}

/// The approval criteria a prompt carries: the owner's text, the shipped list for a shipped role,
/// or the role's own instructions. Never empty.
fn criteria_block(profile: &Profile, cohort: Cohort, staffed: &Staffed) -> String {
    let body = profile.judged_by(cohort.slot, staffed).map_or_else(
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

fn engineer_response(ticket: &Ticket) -> &str {
    ticket
        .comments
        .iter()
        .rev()
        .find(|c| c.role == Role::Engineer.as_str())
        .map_or("(no output)", |c| c.content.as_str())
}

/// Record the profile a fresh round runs on, on its job row; best-effort.
async fn record_round_profile(ticket: &Ticket, job_id: &str, profile: &Profile) {
    if let Err(e) = crate::jobs::set_round_profile(job_id, &profile.to_json()).await {
        warn!(
            ticket = %ticket.id,
            job = %job_id,
            error = %e,
            "Failed to record the round's profile — the round runs on it anyway",
        );
    }
}

/// The profile the round runs on: a resumed round keeps the recorded one, a fresh one reads live.
async fn round_profile(ws: &Workspace, ticket: &Ticket, job_id: &str, resume: bool) -> Profile {
    if resume {
        resumed_round_profile(ws, ticket, job_id).await
    } else {
        crate::workspace_profile::read(ws).profile
    }
}

async fn resumed_round_profile(ws: &Workspace, ticket: &Ticket, job_id: &str) -> Profile {
    let live = crate::workspace_profile::read(ws).profile;
    match crate::jobs::round_profile(job_id).await {
        Ok(Some(recorded)) => crate::workspace_profile::Profile::from_json(&recorded)
            .unwrap_or_else(|e| {
                warn!(
                    ticket = %ticket.id,
                    job = %job_id,
                    error = %e,
                    "Unreadable round profile — finishing the round on the live profile",
                );
                live
            }),
        Ok(None) => live,
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                job = %job_id,
                error = %e,
                "Failed to read the round's profile — finishing it on the live profile",
            );
            live
        }
    }
}

/// Run the stage on a phase job: build a fresh round, or resume the one in the job's roster.
pub(crate) async fn run(ticket: Arc<Ticket>, ws: Workspace, job_id: String) {
    if guard_job_phase(&ticket.id, ACTIVE_PHASE, &job_id).await {
        return;
    }
    // Read the project commands once before dispatch: unreadable is a technical failure, since the
    // round cannot be judged.
    let commands = match crate::workspace::store().get_diagnostics(&ws.name).await {
        Ok(Some(cmds)) if !cmds.is_empty() => Some(cmds),
        Ok(_) => None,
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                error = %e,
                "Failed to load the workspace's project commands — resetting for a fresh attempt",
            );
            reset_phase_attempt(
                &ticket,
                ACTIVE_PHASE,
                &job_id,
                Some(notice::Cause::ProjectCommands {
                    terms: notice::Terms::plain(crate::util::failure_detail(
                        &format!("{e:#}"),
                        "project commands load failure",
                    )),
                }),
            )
            .await;
            return;
        }
    };
    let Some(roster) = read_roster_or_bail(&ticket.id, &job_id).await else {
        return;
    };
    let resume = !roster.is_empty();
    let profile = round_profile(&ws, &ticket, &job_id, resume).await;
    // An unreadable assignment waits a tick.
    let Some(staffing) = round_staffing(&profile).await else {
        return;
    };
    if !resume {
        record_round_profile(&ticket, &job_id, &profile).await;
    }
    let plan = if resume {
        let reviewer_name = staffing
            .reviewer
            .as_ref()
            .and_then(|staffed| staffed.name());
        let reviewers = roster
            .iter()
            .filter(|row| row.kind == REVIEWER.kind.as_str());
        let testers = roster.iter().filter(|row| row.kind == TESTER.kind.as_str());
        if !super::roster_matches_staffing(reviewers, reviewer_name)
            || !super::roster_matches_staffing(testers, staffing.tester.name())
        {
            warn!(
                ticket = %ticket.id,
                job = %job_id,
                "Roster written by another staffing — re-driving the round from scratch",
            );
            let _ = crate::jobs::terminalize_job(&crate::session::store().conn, &job_id).await;
            return;
        }
        let Some(plan) = RoundPlan::from_roster(&roster) else {
            // A roster of another shape is never resumed: dropping the job makes the poller
            // re-create it and re-run the round whole.
            warn!(
                ticket = %ticket.id,
                job = %job_id,
                rows = roster.len(),
                kinds = %roster.iter().map(|r| r.kind.as_str()).collect::<Vec<_>>().join(","),
                "Unreadable verification roster — re-driving the round from scratch",
            );
            let _ = crate::jobs::terminalize_job(&crate::session::store().conn, &job_id).await;
            return;
        };
        plan
    } else {
        // A roster write failure leaves the job with no plan: bail and let the poller re-drive it.
        let Some(plan) = RoundPlan::fresh(
            &ticket,
            &ws,
            &job_id,
            commands.as_ref(),
            &profile,
            &staffing,
        )
        .await
        else {
            return;
        };
        plan
    };
    execute_round(ticket, ws, job_id, plan, resume, commands, staffing).await;
}

/// Who staffs the two cohorts: the reviewer when the profile keeps one, and the always-present
/// tester — one value, so they cannot be swapped.
struct RoundStaffing {
    reviewer: Option<Staffed>,
    tester: Staffed,
}

/// Staffing, or `None` when the round must wait: the reviewer may be dropped and the tester may
/// not; an unreadable role waits.
async fn round_staffing(profile: &Profile) -> Option<RoundStaffing> {
    // An unreadable reviewer is not a dropped one: the round waits rather than drop the review the
    // owner asked for.
    let reviewer = match profile.staffed(Slot::Reviewer).await {
        SlotRole::Run(staffed) => Some(staffed),
        SlotRole::Dropped => None,
        SlotRole::Waiting(_) => return None,
    };
    let tester = profile.staffed(Slot::Tester).await.run()?;
    Some(RoundStaffing { reviewer, tester })
}

/// One round's dispatch plan; the reviewer cohort is empty exactly when the code review does not
/// run.
struct RoundPlan {
    reviewers: Vec<AgentSlot>,
    testers: Vec<AgentSlot>,
}

impl RoundPlan {
    /// Build a fresh round: calibrated reviewers (none when dropped or already checked) plus the
    /// always-present tester.
    async fn fresh(
        ticket: &Ticket,
        ws: &Workspace,
        job_id: &str,
        commands: Option<&DiagnosticsCommands>,
        profile: &Profile,
        staffing: &RoundStaffing,
    ) -> Option<Self> {
        let commands_brief = commands_brief(commands);
        let tester_prompt = TESTER.prompt(
            ticket,
            &commands_brief,
            &criteria_block(profile, TESTER, &staffing.tester),
        );
        // The profile decides staffing; the identical-content rule decides this round. Neither ever
        // skips the tester.
        let (reviewer_prompt, reviewers) = match &staffing.reviewer {
            None => {
                info!(
                    ticket = %ticket.id,
                    "The workspace profile staffs verification without reviewers — dispatching \
                     the functional tester only",
                );
                (None, Vec::new())
            }
            Some(reviewer) => {
                if skip_review_for_identical_content(ticket, ws).await {
                    info!(
                        ticket = %ticket.id,
                        "Content identical to the reviewed base — dispatching the functional \
                         tester only",
                    );
                    (None, Vec::new())
                } else {
                    let prompt = REVIEWER.prompt(
                        ticket,
                        &commands_brief,
                        &criteria_block(profile, REVIEWER, reviewer),
                    );
                    let slots = build_agent_slots(
                        &ticket.id,
                        &reviewer.stage_role_token(),
                        &prompt,
                        &REVIEWER.angles(),
                        0,
                        compute_reviewer_count(ticket, ws.as_path()).await,
                    );
                    (Some(prompt), slots)
                }
            }
        };
        // The tester's idx only orders the roster and the Running Agents view; cohorts are
        // identified by roster kind.
        let testers = build_agent_slots(
            &ticket.id,
            &staffing.tester.stage_role_token(),
            &tester_prompt,
            &TESTER.angles(),
            i64::try_from(reviewers.len()).unwrap_or(i64::MAX),
            TESTER_COUNT,
        );

        let task = reviewer_prompt.as_deref().unwrap_or(&tester_prompt);
        sync_phase_job_task(&crate::session::store().conn, &ticket.id, job_id, task).await;
        let cohorts = [
            (
                REVIEWER.kind,
                staffing
                    .reviewer
                    .as_ref()
                    .and_then(|staffed| staffed.name()),
                reviewers.as_slice(),
            ),
            (TESTER.kind, staffing.tester.name(), testers.as_slice()),
        ];
        if let Err(e) = insert_round_slots(job_id, &cohorts).await {
            warn!(
                ticket = %ticket.id,
                job = %job_id,
                error = %e,
                "Failed to write the verification roster — round not started",
            );
            return None;
        }
        Some(Self { reviewers, testers })
    }

    /// Split a stored roster into cohorts by row labels, never slot order.
    ///
    /// `None` unless it carries exactly [`TESTER_COUNT`] tester row and no other kind.
    fn from_roster(roster: &[crate::jobs::AgentRow]) -> Option<Self> {
        let cohort = |kind: crate::jobs::AgentKind| -> Vec<AgentSlot> {
            roster
                .iter()
                .filter(|row| row.kind == kind.as_str())
                .map(agent_slot_from_roster_row)
                .collect()
        };
        let reviewers = cohort(REVIEWER.kind);
        let testers = cohort(TESTER.kind);
        if testers.len() != TESTER_COUNT || reviewers.len() + testers.len() != roster.len() {
            return None;
        }
        Some(Self { reviewers, testers })
    }
}

/// The content identity the reviewers were handed (`HEAD` plus the tree), read before the cohorts
/// run; on resume, after whatever the interrupted attempt left.
struct ReviewBase {
    head: String,
    tree: String,
}

/// The project-commands brief for the prompts: the commands in order, or the notice that none run.
fn commands_brief(commands: Option<&DiagnosticsCommands>) -> String {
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

/// The project-commands result: the comment section recording the run, and whether every command
/// passed (vacuously true when none is configured).
struct ProjectCommands {
    section: String,
    passed: bool,
}

/// Run the project commands in order, stopping at the first failure, alongside the cohorts. A
/// command that changes the tree is part of the round.
///
/// The judgement is the exit status alone (`Some(0)` passes); output is kept for the comment but
/// never read to decide, and a failure's record keeps the lines naming it.
///
/// The freeze reaches them here: the pause is read before each command; `Ok(None)` stops the round,
/// `Err` is no freeze.
async fn run_project_commands(
    commands: Option<&DiagnosticsCommands>,
    ws: &Workspace,
) -> anyhow::Result<Option<ProjectCommands>> {
    let Some(commands) = commands.filter(|c| !c.is_empty()) else {
        // No commands configured is configuration, not the change under review.
        return Ok(Some(ProjectCommands {
            section: String::new(),
            passed: true,
        }));
    };

    let mut lines = String::new();
    let mut failed_at: Option<&str> = None;
    for (label, cmd) in commands.commands() {
        let Some(cmd) = cmd else {
            continue;
        };
        if crate::launch::paused(ws).await? {
            return Ok(None);
        }
        let started = std::time::Instant::now();
        let elapsed = || started.elapsed().as_secs_f64();
        match ShellTool::new(ShellMode::Full)
            .unfiltered()
            .execute_with_status(ws, serde_json::json!({ "command": cmd }))
            .await
        {
            Ok((_output, Some(0))) => {
                let _ = writeln!(lines, "- {label} (`{cmd}`): PASSED in {:.1}s", elapsed());
            }
            Ok((output, exit_code)) => {
                failed_command_record(&mut lines, label, cmd, elapsed(), exit_code, &output);
                failed_at = Some(label);
                break;
            }
            Err(e) => {
                write_failed(&mut lines, label, cmd, elapsed(), "", &e.to_string());
                failed_at = Some(label);
                break;
            }
        }
    }

    let footer = match failed_at {
        Some(label) => format!("{} `{label}`", load_prompt("pipeline/commands_failed.md")),
        None => load_prompt("pipeline/commands_passed.md"),
    };
    Ok(Some(ProjectCommands {
        section: format!("**Project commands**\n\n{}\n\n{footer}", lines.trim_end()),
        passed: failed_at.is_none(),
    }))
}

/// One failed command's record: the exit status, then the output naming the failure, inline because
/// the record must stand on its own. Output that fits is kept whole; longer is cut to the failure
/// lines and their context ([`failure_excerpt`]), never to a positional head and tail that a middle
/// failure would not survive.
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
        failure_excerpt(output)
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

/// Run one round: cohorts and project commands together, then one verdict. The reviewer is absent
/// when the profile drops the code review; the tester is always resolved, because the functional
/// check is never dropped.
#[expect(clippy::too_many_lines)]
async fn execute_round(
    ticket: Arc<Ticket>,
    ws: Workspace,
    job_id: String,
    plan: RoundPlan,
    resume: bool,
    commands: Option<DiagnosticsCommands>,
    staffing: RoundStaffing,
) {
    if resume {
        let cohorts: [&[AgentSlot]; 2] = [&plan.reviewers, &plan.testers];
        rearm_resumed_slots(&ticket.id, &job_id, "verification", &cohorts).await;
    }
    let reviewer_count = plan.reviewers.len();
    let tester_count = plan.testers.len();
    let command_count = commands.as_ref().map_or(0, |c| {
        c.commands().iter().filter(|(_, cmd)| cmd.is_some()).count()
    });
    debug!(
        ticket = %ticket.id,
        "Dispatching {reviewer_count} reviewer(s), {tester_count} tester(s) and {command_count} project command(s) in parallel",
    );

    // A code review that did not run has neither content nor slots, and one answer covers both, so
    // a round can never record reviewed content nobody reviewed — a resumed round can carry
    // roster rows the live profile no longer staffs, so the two halves must not be decided apart.
    // The identity is read BEFORE either cohort runs, never the tree the tester may touch; an
    // unreadable repository leaves no base.
    let review = if staffing.reviewer.is_some() && !plan.reviewers.is_empty() {
        CodeReview::Ran {
            base: match crate::git::commands::run_git_worktree_identity(ws.as_path()).await {
                Ok((head, tree)) => Some(ReviewBase { head, tree }),
                Err(e) => {
                    debug!(
                        ticket = %ticket.id,
                        error = %e,
                        "Could not read the reviewed content identity",
                    );
                    None
                }
            },
        }
    } else if staffing.reviewer.is_some() {
        CodeReview::Skipped
    } else {
        CodeReview::Absent
    };

    let reviewers = async {
        match &staffing.reviewer {
            Some(staffed) if review.ran() => {
                dispatch_cohort(
                    &ticket,
                    &ws,
                    REVIEWER,
                    staffed,
                    &plan.reviewers,
                    &job_id,
                    resume,
                )
                .await
            }
            _ => (Vec::new(), false),
        }
    };
    let ((reviewer_results, reviewer_paused), (tester_results, tester_paused), commands) = tokio::join!(
        reviewers,
        dispatch_cohort(
            &ticket,
            &ws,
            TESTER,
            &staffing.tester,
            &plan.testers,
            &job_id,
            resume
        ),
        run_project_commands(commands.as_ref(), &ws),
    );

    if guard_job_phase(&ticket.id, ACTIVE_PHASE, &job_id).await {
        return;
    }
    // A pause-freeze is NOT a technical failure: leave the job for the unpause re-drive.
    let frozen = reviewer_paused || tester_paused;
    let commands = match commands {
        // A pause that cannot be read is not one: reset the round rather than park it for a
        // re-drive that cannot come.
        Err(e) => {
            warn!(
                ticket = %ticket.id,
                error = %e,
                "Could not read the workspace's pause — resetting for a fresh attempt",
            );
            reset_phase_attempt(&ticket, ACTIVE_PHASE, &job_id, None).await;
            return;
        }
        Ok(Some(commands)) if !frozen => commands,
        Ok(_) => {
            pause_freezing(&ticket, &job_id).await;
            return;
        }
    };
    // The custom role the comment is written beside: the one both cohorts share, or none when two
    // judged.
    let reviewer_name = staffing
        .reviewer
        .as_ref()
        .and_then(|staffed| staffed.name());
    let tester_name = staffing.tester.name();
    let (role_name, staff_line) = match (reviewer_name, tester_name) {
        (Some(reviewed), Some(tested)) if reviewed != tested => (
            None,
            Some(format!(
                "Reviewed by `{reviewed}` · Tested by `{tested}`\n\n"
            )),
        ),
        (reviewed, tested) => (reviewed.or(tested), None),
    };
    let results: Vec<Labelled> = reviewer_results
        .iter()
        .chain(&tester_results)
        .cloned()
        .collect();
    process_round_verdicts(
        &ws,
        &ticket,
        &results,
        review,
        &job_id,
        &commands,
        &RoundRoles {
            role_name,
            staff_line: staff_line.as_deref(),
            grouping_role: staffing.tester.role(),
            grouping_role_name: tester_name,
        },
    )
    .await;
}

type Labelled = (String, MemberOutcome);

/// Dispatch one cohort on the shared phase job, named per slot; no slot means nothing to dispatch.
async fn dispatch_cohort(
    ticket: &Arc<Ticket>,
    ws: &Workspace,
    cohort: Cohort,
    staffed: &Staffed,
    slots: &[AgentSlot],
    job_id: &str,
    resume: bool,
) -> (Vec<Labelled>, bool) {
    if slots.is_empty() {
        return (Vec::new(), false);
    }
    let (outcomes, paused) = run_parallel_agents(
        ticket,
        ws,
        staffed,
        &cohort.extraction_prompt(),
        ExtractionMode::ScoreVerdict,
        job_id,
        slots,
        ACTIVE_PHASE,
        resume,
    )
    .await;
    let named = slots
        .iter()
        .zip(outcomes)
        .map(|(slot, outcome)| (cohort.label(slot), outcome))
        .collect();
    (named, paused)
}

/// The custom role(s) the record is written beside: the shared one, the line naming two, and the
/// tester's grouping role.
struct RoundRoles<'a> {
    role_name: Option<&'a str>,
    staff_line: Option<&'a str>,
    grouping_role: Role,
    grouping_role_name: Option<&'a str>,
}

/// The code review a round ran: the identity handed, the identical-content skip, or nothing when
/// not staffed.
enum CodeReview {
    /// The reviewers were dispatched; the identity they were handed.
    Ran { base: Option<ReviewBase> },
    /// Staffed, but the content is identical to what they last read.
    Skipped,
    /// The profile does not staff the code review.
    Absent,
}

impl CodeReview {
    /// Whether the reviewers were dispatched; decided here, never by whether a note is present.
    fn ran(&self) -> bool {
        matches!(self, Self::Ran { .. })
    }
}

/// The round's ONE comment: the project commands, then the verdict; two different custom roles are
/// named on a line of their own.
fn round_comment(staff_line: &str, commands: &ProjectCommands, verdict: &str) -> String {
    if commands.section.is_empty() {
        format!("{staff_line}{verdict}")
    } else {
        format!("{staff_line}{}\n\n---\n\n{verdict}", commands.section)
    }
}

/// Build the comment, decide pass/fail, update the phase, and record the reviewed base if the
/// transition applied.
async fn process_round_verdicts(
    ws: &Workspace,
    ticket: &Ticket,
    results: &[Labelled],
    review: CodeReview,
    job_id: &str,
    commands: &ProjectCommands,
    roles: &RoundRoles<'_>,
) {
    // Two failure classes: a participant that did NOT complete (NoResponse/ParseFailed) is a hard
    // technical failure — reset, no bounce budget. One that completed with issues bounces to
    // development and consumes budget.
    let technical_failure = results
        .iter()
        .any(|(_, outcome)| outcome.verdict.is_technical_failure());
    let verdicts: Vec<ParallelVerdict> = results
        .iter()
        .map(|(_, outcome)| outcome.verdict.clone())
        .collect();
    // The rework condition is the verdicts OR the project commands.
    let rework_failure = !technical_failure && round_fails(commands.passed, &verdicts);

    if crate::shutdown::aborting() {
        info!(
            ticket = %ticket.id,
            stage = STAGE,
            "Verification round cut short by drain — job stays launched for boot resume",
        );
        return;
    }

    if technical_failure {
        // Hard technical failure: the merged round is destroyed and re-driven as a unit.
        warn!(
            ticket = %ticket.id,
            stage = STAGE,
            "Verification round hit a technical participant failure — resetting for a fresh attempt",
        );
        // One notice per stage death; cancellations and bails are not deaths.
        let failed: Vec<notice::Member> = results
            .iter()
            .filter_map(|(label, outcome)| notice::Member::of(label, outcome))
            .collect();
        let death = (!failed.is_empty()).then_some(notice::Cause::Participants(failed));
        reset_phase_attempt(ticket, ACTIVE_PHASE, job_id, death).await;
        return;
    }

    // The round's one artifact: the consolidated comment, with the skipped-code-review note when
    // reviewers were staffed but not dispatched.
    let (round, outcome) = build_round_grouping(
        STAGE,
        &verdicts,
        // The record is labelled under the tester's badge, so the grouping pass runs as the role
        // that staffs the tester.
        roles.grouping_role,
        roles.grouping_role_name,
        !review.ran(),
        ws,
        &ticket.id,
        &ticket.title,
    )
    .await;
    let mut verdict = render_joint_comment(
        &round,
        &outcome,
        &crate::consensus::ItemTable::new(&round.issues),
    );
    if matches!(&review, CodeReview::Skipped) {
        verdict.insert_str(0, SKIPPED_REVIEW_NOTE);
    }
    let comment = round_comment(roles.staff_line.unwrap_or(""), commands, &verdict);

    // Stage BEFORE the transition: once the board move is visible, the next stage (sanitation, or a
    // re-dispatched development round on a bounce) may start, and its git work must not overlap
    // this staging on the repository index.
    let staged = stage_reviewed_tree(ws, &ticket.id, &review).await;
    let transitioned = if rework_failure {
        matches!(
            bounce_to_development(
                ticket,
                ACTIVE_PHASE,
                STAGE,
                super::Author {
                    role: STAGE,
                    name: roles.role_name,
                },
                ACTIVE_PHASE.as_ref(),
                &comment,
                job_id,
            )
            .await,
            Outcome::Done
        )
    } else {
        apply_clean_round(ticket, &comment, job_id, roles.role_name).await
    };
    if let CodeReview::Ran { base } = review {
        // Tied to the code review having run: the recording makes the identical-content rule fire
        // later; the tester's verdict must never stand in.
        record_reviewed_base(&ticket.id, base.as_ref(), transitioned && staged).await;
    }
}

/// Apply the clean pass: write the comment, transition to sanitation, delete the phase job; `false`
/// if the phase moved concurrently.
async fn apply_clean_round(
    ticket: &Ticket,
    comment: &str,
    job_id: &str,
    role_name: Option<&str>,
) -> bool {
    if !matches!(
        comment_and_transition(
            TransitionCtx::buffered(
                ticket,
                ACTIVE_PHASE,
                SUCCESS_PHASE,
                STAGE,
                ACTIVE_PHASE.as_ref(),
            ),
            STAGE,
            role_name,
            comment,
        )
        .await,
        Outcome::Done
    ) {
        return false;
    }
    info!(ticket = %ticket.id, "{STAGE}: passed");
    let _ = crate::jobs::terminalize_job(&crate::session::store().conn, job_id).await;
    true
}

/// Whether the round must bounce: a failed command, or a verdict under [`PASS_SCORE`].
fn round_fails(commands_passed: bool, verdicts: &[ParallelVerdict]) -> bool {
    !commands_passed
        || verdicts
            .iter()
            .any(|verdict| matches!(verdict, ParallelVerdict::Verdict(v) if v.score < PASS_SCORE))
}

/// Whether git is usable for the reviewer cohort; the tester never consults it.
async fn git_available(ws: &Workspace) -> bool {
    crate::git::commands::git_is_installed().await
        && crate::git::commands::is_git_repo(ws.as_path())
}

/// Whether the code review may be skipped: the tree is identical to the recorded reviewed base. A
/// git failure is fail-open.
async fn skip_review_for_identical_content(ticket: &Ticket, ws: &Workspace) -> bool {
    if !git_available(ws).await {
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
    let (Some(base_head), Some(base_tree)) = (reviewed_head, reviewed_tree) else {
        return false;
    };
    let (Some(head), Some(tree)) = (current_head, current_tree) else {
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
async fn stage_reviewed_tree(ws: &Workspace, ticket_id: &str, review: &CodeReview) -> bool {
    if !review.ran() || !git_available(ws).await {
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
async fn record_reviewed_base(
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
    if let Err(e) = super::board()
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A failure after ~28 KB of noise: the record carries the lines naming it, never the
    /// positional head.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_failing_project_command_records_the_lines_that_name_the_failure() {
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::workspace::test_ws(dir.path());
        std::fs::write(
            dir.path().join("fail.sh"),
            "for i in $(seq 1 800); do echo \"checking item $i of the suite\"; done\n\
             echo '---- test_add stdout ----'\n\
             echo \"thread 'test_add' panicked at src/lib.rs:10:5:\"\n\
             echo 'assertion `left == right` failed'\n\
             for i in $(seq 1 400); do echo \"cleanup note $i\"; done\n\
             exit 101\n",
        )
        .unwrap();
        let commands = DiagnosticsCommands {
            unit_test: Some("sh fail.sh".to_string()),
            ..Default::default()
        };

        let record = run_project_commands(Some(&commands), &ws)
            .await
            .expect("the pause was read")
            .expect("the round ran");

        assert!(!record.passed);
        assert!(
            record.section.contains("(exit status 101)"),
            "{}",
            record.section
        );
        for needle in [
            "---- test_add stdout ----",
            "thread 'test_add' panicked at src/lib.rs:10:5:",
            "assertion `left == right` failed",
        ] {
            assert!(
                record.section.contains(needle),
                "the record lacks {needle:?}:\n{}",
                record.section
            );
        }
        assert!(
            !record.section.contains("checking item 1 of the suite"),
            "the record must not spend its room on the output's head:\n{}",
            record.section
        );
        assert!(
            record.section.contains("lines omitted"),
            "a partial record says so:\n{}",
            record.section
        );
    }

    /// A command's own output cannot end the block: the fence grows past its backticks.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_record_fences_output_that_holds_backticks() {
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::workspace::test_ws(dir.path());
        std::fs::write(
            dir.path().join("fence.sh"),
            "printf 'error: a block\\n```\\ninside the output\\n```\\n'\nexit 1\n",
        )
        .unwrap();
        let commands = DiagnosticsCommands {
            unit_test: Some("sh fence.sh".to_string()),
            ..Default::default()
        };

        let record = run_project_commands(Some(&commands), &ws)
            .await
            .expect("the pause was read")
            .expect("the round ran");

        assert!(record.section.contains("````"), "{}", record.section);
        assert!(
            record.section.contains("inside the output"),
            "{}",
            record.section
        );
    }

    /// A freeze stops the commands before the first runs: the round is left for the unpause
    /// re-drive.
    #[cfg(unix)]
    #[serial_test::serial]
    #[tokio::test]
    async fn a_frozen_workspace_runs_no_project_command() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let ws = crate::util::test::create_test_workspace(
            dir.path().to_str().unwrap(),
            "frozen_commands_ws",
        )
        .await;
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");
        let marker = dir.path().join("ran");
        let commands = DiagnosticsCommands {
            unit_test: Some(format!("touch {}", marker.display())),
            ..Default::default()
        };

        assert!(
            run_project_commands(Some(&commands), &ws)
                .await
                .expect("the pause was read")
                .is_none(),
            "a frozen workspace runs no command"
        );
        assert!(!marker.exists(), "and nothing was written to the folder");
    }

    /// Every prompt a cohort names is embedded, so a typo fails here, not at the first render.
    #[test]
    fn every_cohort_prompt_asset_is_embedded() {
        for cohort in [REVIEWER, TESTER] {
            for asset in [
                cohort.prompt_template,
                cohort.angles_path,
                cohort.extraction_prompt_path,
                cohort
                    .slot
                    .criteria_asset()
                    .expect("a verification slot has a shipped approval list"),
            ] {
                assert!(
                    crate::prompt::prompt_asset(asset).is_some(),
                    "{asset} is not an embedded prompt asset"
                );
            }
        }
    }

    /// The criteria a prompt carries: the owner's text wins, the shipped list fills a shipped role,
    /// a custom role gets none.
    #[tokio::test]
    #[serial_test::serial]
    async fn approval_criteria_follow_the_owner_and_the_staffing() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;

        let owned = Profile::resolve(Some(
            r#"{"roles":{},"criteria":{"reviewer":"no dead code"}}"#,
        ))
        .unwrap();
        assert_eq!(
            criteria_block(&owned, REVIEWER, &Staffed::builtin(Slot::Reviewer)),
            "## Approval criteria\n\nno dead code",
            "the owner's list replaces the shipped one and keeps the section's heading"
        );

        let shipped = criteria_block(&Profile::default(), TESTER, &Staffed::builtin(Slot::Tester));
        assert!(
            shipped.starts_with("## Approval criteria\n")
                && shipped.contains("fulfill the ticket's requested behavior"),
            "a shipped slot carries the shipped list: {shipped}"
        );
        let shipped_review = criteria_block(
            &Profile::default(),
            REVIEWER,
            &Staffed::builtin(Slot::Reviewer),
        );
        assert!(
            shipped_review.contains("structural regression"),
            "the reviewer's shipped list is its own: {shipped_review}"
        );

        let name = format!("criteria_judge_{}", crate::generate_suffix());
        crate::custom_role::create(
            &name,
            "judge it yourself",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the custom role");
        let profile = Profile::resolve(Some(&format!(
            r#"{{"roles":{{"reviewer":"{name}"}},"criteria":{{}}}}"#
        )))
        .expect("a legal profile");
        let staffed = profile
            .staffed(Slot::Reviewer)
            .await
            .run()
            .expect("the custom role staffs the reviewer");
        let own = criteria_block(&profile, REVIEWER, &staffed);
        assert!(
            own.starts_with("## Approval criteria\n")
                && own.contains("the instructions you were given")
                && !own.contains("structural regression"),
            "a custom role judges by its own instructions, and the section the scoring band names \
             is still there: {own}"
        );
    }

    /// A resumed round finishes on the profile it started with, so a mid-round edit cannot change
    /// its criteria.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_resumed_round_reads_the_profile_it_recorded() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("round_profile")
                .to_string_lossy(),
            "round_profile_ws",
        )
        .await;
        let board = crate::pipeline::board::store();
        let id =
            crate::util::test::make_ticket(board, &ws, "A ticket", TicketPhase::Verification).await;
        let ticket = crate::util::test::expect_ticket(board, &id).await;
        let job_id = &format!("round_profile_job_{}", crate::generate_suffix());
        crate::util::test::JobRowBuilder::new(
            &crate::session::store().conn,
            job_id,
            "verification",
            "reviewer",
            &ws.name,
        )
        .timestamps(crate::db::now())
        .insert()
        .await
        .expect("seed the round's job row");

        // The round starts under one profile and the workspace is edited to another mid-round.
        let started = Profile::resolve(Some(r#"{"roles":{},"criteria":{"tester":"be kind"}}"#))
            .expect("a legal profile");
        crate::jobs::set_round_profile(job_id, &started.to_json())
            .await
            .expect("record the round's profile");
        crate::workspace::store()
            .set_profile(
                &ws.name,
                Some(r#"{"roles":{},"criteria":{"tester":"be strict"}}"#),
            )
            .await
            .expect("edit the workspace's profile mid-round");
        let edited = crate::workspace::store()
            .get_by_name(&ws.name)
            .await
            .expect("read the workspace")
            .expect("the workspace exists");

        assert_eq!(
            resumed_round_profile(&edited, &ticket, job_id).await,
            started,
            "the resumed round finishes on the criteria it began with"
        );
        let live = Profile::resolve(edited.profile.as_deref()).expect("the live profile");
        record_round_profile(&ticket, job_id, &live).await;
        assert_eq!(
            crate::jobs::round_profile(job_id)
                .await
                .expect("read the round's profile")
                .map(|json| Profile::from_json(&json).expect("a readable record")),
            Some(live),
            "a fresh round records the live profile"
        );
    }

    /// Reviewer count scales with changed lines: 1 up to 2000, 2 below 10000, 3 from there.
    #[test]
    fn review_count_scales_with_change_volume() {
        use crate::pipeline::verdict::{review_agent_count, review_base_from_signals};

        for (churn, expected) in [
            (0, 1),
            (2000, 1),
            (2001, 2),
            (9999, 2),
            (10000, 3),
            (50000, 3),
        ] {
            assert_eq!(
                review_base_from_signals(churn),
                expected,
                "churn {churn} calibrates to {expected} reviewer(s)"
            );
        }
        assert_eq!(
            review_agent_count(1, 0),
            2,
            "P0 keeps the two-reviewer floor"
        );
        assert_eq!(
            review_agent_count(1, 1),
            1,
            "a non-P0 ticket keeps the band"
        );
        assert_eq!(
            review_agent_count(3, 0),
            3,
            "the floor never exceeds the ceiling"
        );
    }

    /// Unmeasurable churn falls back to 2 reviewers, not the ceiling.
    #[tokio::test]
    async fn unmeasurable_churn_falls_back_to_two_reviewers() {
        let dir = tempfile::TempDir::new().unwrap();
        let mut ticket =
            crate::util::test::TicketFixture::new("unmeasurable_churn", TicketPhase::Verification)
                .build();
        ticket.priority = 1;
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
