//! AnalyzeTool — dispatches parallel analysts at `quick` (one round) or `deep` (the multi-round
//! investigation, [`super::research`]).
//!
//! Dispatch-only and always asynchronous: analysts are read-only, and every call returns an
//! acknowledgement while its result is injected into the dispatching session at the next round
//! boundary if its turn is still running — a later result starts a new turn, while a ticket stage
//! or the maintainer holds its turn open for it — as an `<analyze-tool-result>` message. There is
//! no cancel action: a round is ended through the `agents` tool's `stop`.
//!
//! A holder with both depths declares `depth`; a fixed-depth holder does not. The Engineer,
//! Manager, Maintainer and a guest Assistant run `quick`; the admin Assistant runs both and alone
//! accepts `place` (a managed workspace name or absolute path) for `quick`, moving that call's
//! execution root; a `place` on `deep` is refused outright. Mechanics and refusals live in
//! [`super::delegation`].
//!
//! Two decorrelated analysts per round report claim-level findings; [`crate::consensus`] groups
//! them and computes agreement brackets in code. Disputed groups get an optional annotation-only
//! verification round, appended as `## Verification`. Fail-open throughout, except a round the
//! caller cancels: its partial findings never become a result and it is never delivered (see
//! [`crate::cancel`]).

use crate::address::AgentAddress;
use crate::agent::{run_agent, run_default_agent};
use crate::outcome::Outcome;
use crate::prompt::{load_prompt, load_prompt_sections, substitute};
use crate::tools::custom::AccountTools;
use crate::{Agent, ChatMessage, DEFAULT_MAX_TOKENS, Role, Workspace};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::time::Duration;

const PARALLEL_ANALYST_COUNT: usize = 2;

/// `quick` is one round; `deep` the multi-round investigation whose report arrives hours later.
/// [`Self::ALL`] is in interface order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AnalyzeDepth {
    Quick,
    Deep,
}

impl AnalyzeDepth {
    pub const ARG: &'static str = "depth";

    pub const ALL: [Self; 2] = [Self::Quick, Self::Deep];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Deep => "deep",
        }
    }

    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|depth| depth.as_str() == value)
    }
}

pub struct AnalyzeTool {
    /// The role the tool was built for, so a guest's Assistant shares the shipped constructor.
    pub caller_role: Role,
    /// The depths this holder may call. A single depth is never declared as a choice argument.
    pub(crate) kinds: Vec<AnalyzeDepth>,
    /// Whether `place` is accepted — the admin Assistant and any custom role holding `quick`.
    pub(crate) accepts_place: bool,
}

impl AnalyzeTool {
    fn quick_only(caller_role: Role) -> Self {
        Self {
            caller_role,
            kinds: vec![AnalyzeDepth::Quick],
            accepts_place: false,
        }
    }

    #[must_use]
    pub fn engineer() -> Self {
        Self::quick_only(Role::Engineer)
    }

    #[must_use]
    pub fn maintainer() -> Self {
        Self::quick_only(Role::Maintainer)
    }

    #[must_use]
    pub fn manager() -> Self {
        Self::quick_only(Role::Manager)
    }

    #[must_use]
    pub fn guest() -> Self {
        Self::quick_only(Role::Assistant)
    }

    /// Both depths plus `place` (honoured for `quick` only). Only the admin Assistant holds this
    /// form.
    #[must_use]
    pub fn admin() -> Self {
        Self {
            caller_role: Role::Assistant,
            kinds: vec![AnalyzeDepth::Quick, AnalyzeDepth::Deep],
            accepts_place: true,
        }
    }

    /// A custom role's granted depths, with `place` iff `quick` is held.
    #[must_use]
    pub fn granted(kinds: &[AnalyzeDepth]) -> Self {
        let kinds = kinds.to_vec();
        let accepts_place = kinds.contains(&AnalyzeDepth::Quick);
        Self {
            caller_role: Role::Custom,
            kinds,
            accepts_place,
        }
    }
}

impl AnalyzeTool {
    /// Run one round. `stops` is whether the holder also has `agents` `stop` — the acknowledgement
    /// names that door only to a caller that can use it.
    pub(crate) async fn execute(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
        stops: bool,
    ) -> Result<String> {
        let message = super::get_dispatch_message(&args)?;
        let depth = super::chosen_kind(
            &args,
            AnalyzeDepth::ARG,
            &self.kinds,
            AnalyzeDepth::as_str,
            AnalyzeDepth::parse,
        )?;

        match depth {
            AnalyzeDepth::Quick => {
                // Only a quick round takes `place`, and only a durable background round can honour
                // it; a refused place never falls back. A pipeline stage may point the round at a
                // directory inside its own managed workspace; anyone else cannot enter one.
                let place = if self.accepts_place {
                    let allow = crate::launch::in_pipeline_stage().then_some(ws);
                    super::delegation::resolve(
                        super::delegation::DelegationKind::Analyze,
                        &args,
                        allow,
                    )
                    .await?
                } else {
                    None
                };
                let job_id = crate::generate_id();
                // Rows are durable BEFORE the acknowledgement, so an unacknowledged call is never
                // dispatched twice; the round then runs as a resume of its own rows.
                let caller = crate::agent::current_agent_id();
                spawn_round(
                    ws,
                    place.as_ref(),
                    message,
                    self.caller_role,
                    &job_id,
                    caller.as_deref(),
                )
                .await?;
                let delivery = ws.clone();
                let exec_dir = place.as_ref().map(|p| p.path.clone());
                let id = job_id.clone();
                tokio::spawn(async move {
                    // A round that panics outside its core leaves a row nobody completes, holding a
                    // waiting stage until a restart: release it here.
                    let caught = crate::tools::caught_round("Analyze round", async {
                        crate::tools::resume_analyze_round(&id, &delivery, exec_dir.as_deref())
                            .await;
                    })
                    .await;
                    if let Err(panic) = caught {
                        tracing::warn!(job = %id, panic = %panic, "Analyze round panicked — releasing it");
                        if let Err(e) =
                            crate::jobs::terminalize_job(&crate::session::store().conn, &id).await
                        {
                            tracing::warn!(job = %id, error = %e, "Failed to release a panicked analyze round");
                        }
                    }
                });
                let stop_hint = if stops {
                    " Stop it with `agents` `stop` on this job id to discard it."
                } else {
                    ""
                };
                Ok(format!(
                    "Analysis dispatched (job {job_id}). The consolidated answer is injected into \
                     your running session at your next round boundary, before your next model \
                     call, if your \
                     turn is still running when it arrives — a later result starts a new turn, \
                     while a ticket stage or the maintainer holds its turn open for it — as an \
                     <analyze-tool-result> message.{stop_hint}"
                ))
            }
            AnalyzeDepth::Deep => {
                if args.get("place").is_some_and(|value| !value.is_null()) {
                    anyhow::bail!(
                        "usage: `place` is not an argument of a deep research round — it runs \
                         across the workspace it was dispatched in"
                    );
                }
                super::research::dispatch_deep_analysis(ws, message, self.caller_role).await
            }
        }
    }
}

struct AnalyzeSlot {
    agent_id: String,
    task: String,
}

/// The target a quick round records for delivery and cancel ownership: the calling session, or the
/// address its role derives when there is no session (the command line's `cli` acts as the admin
/// Assistant).
fn round_target(
    caller: Option<&str>,
    command_line: bool,
    custom: Option<&crate::Launch>,
    user_name: &str,
    caller_role: Role,
    workspace_name: &str,
) -> String {
    match caller {
        Some(caller) if !command_line => caller.to_string(),
        _ => crate::jobs::target_agent_id(custom, user_name, caller_role.as_str(), workspace_name),
    }
}

/// Write a quick round's `jobs` row and analyst roster in one transaction, before the
/// acknowledgement; the round then runs as a resume of these rows. `caller` is the dispatching
/// session, recorded as the delivery target when it waits for its rounds.
async fn spawn_round(
    ws: &Workspace,
    place: Option<&Workspace>,
    message: &str,
    caller_role: Role,
    job_id: &str,
    caller: Option<&str>,
) -> anyhow::Result<()> {
    let custom = crate::agent::tool_delegation_launch();
    let caller_role = caller_role.for_launch(custom.as_ref());
    let user_name = crate::agent::tool_user_name();
    let channel = crate::agent::tool_channel();
    // The round's delivery address and its cancel ownership: the session that dispatched it, or
    // the identity its role derives — the command line has no session of its own and acts as the
    // admin Assistant.
    let target = round_target(
        caller,
        crate::agent::tool_command_line(),
        custom.as_ref(),
        &user_name,
        caller_role,
        &ws.name,
    );
    let target = Some(target.as_str());
    let exec = place.unwrap_or(ws);
    let suffix = crate::generate_suffix();
    let angles = load_analyst_angles();
    let mut agents: Vec<crate::jobs::NewAgent> = Vec::with_capacity(PARALLEL_ANALYST_COUNT);
    for i in 0..PARALLEL_ANALYST_COUNT {
        let slot = analyst_slot(exec, &angles, &suffix, i, message);
        agents.push(crate::jobs::NewAgent {
            agent_id: slot.agent_id,
            kind: crate::jobs::AgentKind::Analyst,
            idx: Some(i64::try_from(i).unwrap_or(i64::MAX)),
            task: slot.task,
        });
    }
    crate::jobs::spawn_job(
        &crate::session::store().conn,
        job_id,
        message,
        &ws.name,
        &user_name,
        &channel,
        caller_role,
        &agents,
        &crate::jobs::SpawnChild::Analyze,
        crate::jobs::Dispatch {
            target,
            // Who dispatched the round, so a confined holder sees and can stop its own.
            dispatcher: caller,
            // The round's execution directory, so a restart resumes there.
            exec_dir: place.map(|p| p.path.as_str()),
            // The launch record the round points at, so a resume keeps its branch identity.
            launch_id: custom.as_ref().and_then(|launch| launch.id.as_deref()),
        },
    )
    .await
}

/// Run the analysts, checkpoint per-agent outcomes, consolidate. `pre_done` slots were completed by
/// an earlier resume; only ever entered as one.
pub(crate) async fn run_analyze_with_job(
    ws: &Workspace,
    job_id: &str,
    caller_role: crate::Role,
    caller: Box<crate::jobs::JobCaller>,
) -> anyhow::Result<crate::tools::SyncOutcome> {
    let message = caller.task.as_str();
    let deadline = std::time::Instant::now() + round_timeout();
    if crate::stop::cancelled(job_id) {
        return Ok(crate::tools::SyncOutcome::Gone);
    }

    // Reuse the stored roster — regenerating ids would conflict with the PK.
    let rows = crate::jobs::list_agents_for_job(&crate::session::store().conn, job_id).await?;
    let slots: Vec<AnalyzeSlot> = rows
        .iter()
        .map(|r| AnalyzeSlot {
            agent_id: r.agent_id.clone(),
            task: r.task.clone(),
        })
        .collect();
    let pre_done: Vec<(String, String)> = rows
        .iter()
        .filter(|r| r.status == crate::outcome::Outcome::Done.as_str())
        .filter_map(|r| r.outcome.clone().map(|o| (r.agent_id.clone(), o)))
        .collect();

    let fresh_slots: Vec<&AnalyzeSlot> = slots
        .iter()
        .filter(|s| !pre_done.iter().any(|(id, _)| id == &s.agent_id))
        .collect();
    // Round key = the durable job_id, stable across resume so the round's calls group together.
    let fresh_runs = run_analyze_slots(ws, &fresh_slots, deadline, job_id, message).await;

    // Cancelled as a group while the analysts ran: their runs already carry the stopped outcome, so
    // no checkpoint, extraction or consolidation.
    if crate::stop::cancelled(job_id) {
        return Ok(crate::tools::SyncOutcome::Gone);
    }

    let mut runs: Vec<AnalyzeRun> = Vec::with_capacity(slots.len());
    let mut fresh_iter = fresh_runs.into_iter();
    for slot in &slots {
        if let Some((_, raw)) = pre_done.iter().find(|(id, _)| id == &slot.agent_id) {
            let mut agent = crate::Agent::new(
                slot.agent_id.clone(),
                crate::Role::Analyst,
                ws,
                crate::work_unit::WorkUnit::AnalyzeRound {
                    id: job_id.to_string(),
                    label: message.to_string(),
                },
                String::new(),
                String::new(),
                AccountTools::default(),
                None,
            );
            let _ = agent.session.init(&slot.agent_id).await;
            // The stored conversation keeps its provider: the extraction is a model call of that
            // conversation.
            agent.adopt_session_provider().await;
            runs.push(AnalyzeRun::settle(agent, Some(raw.clone())));
        } else if let Some(run) = fresh_iter.next() {
            runs.push(run);
        } else {
            unreachable!("every fresh slot resolves to exactly one run (1:1 with fresh_slots)");
        }
    }

    let conn = &crate::session::store().conn;
    for (slot, run) in slots.iter().zip(&runs) {
        let (status, outcome) = match run {
            AnalyzeRun::Completed { response, .. } => (crate::outcome::Outcome::Done, response),
            AnalyzeRun::Failed { reason } => (crate::outcome::Outcome::Failed, reason),
        };
        if let Err(e) = crate::jobs::write_agent_outcome(
            conn,
            job_id,
            &slot.agent_id,
            status,
            Some(outcome.as_str()),
        )
        .await
        {
            // Outcomes are recomputable, so a checkpoint fault never fails the round.
            tracing::warn!(job = %job_id, error = %e, "Failed to checkpoint analyze outcome");
        }
    }

    // Drain cut the round mid-flight: skip the consolidate call — the checkpointed outcomes serve
    // the next resume.
    if crate::shutdown::aborting() {
        tracing::info!(
            job = %job_id,
            "Analyze resume drain-cut — outcome checkpointed, job stays for next boot",
        );
        return Ok(crate::tools::SyncOutcome::DrainCut);
    }

    // Consolidation owns the round's last model calls, so a cancel inside it stops the round.
    Ok(
        match consolidate_analyst_runs(ws, message, runs, deadline, job_id).await {
            Ok(Some(text)) => crate::tools::SyncOutcome::Terminal(caller_role, caller, Ok(text)),
            Ok(None) => crate::tools::SyncOutcome::Gone,
            Err(e) => crate::tools::SyncOutcome::Terminal(caller_role, caller, Err(e)),
        },
    )
}

/// Run the slots concurrently, deadline-bounded, as a resume of their stored sessions. `round_key`
/// (the durable `job_id`) groups them in the Running Agents view.
async fn run_analyze_slots(
    ws: &Workspace,
    slots: &[&AnalyzeSlot],
    deadline: std::time::Instant,
    round_key: &str,
    question: &str,
) -> Vec<AnalyzeRun> {
    let members: Vec<_> = slots
        .iter()
        .map(|slot| {
            let ws = ws.clone();
            let agent_id = slot.agent_id.clone();
            let task = slot.task.clone();
            let round_key = round_key.to_string();
            let question = question.to_string();
            move |round| async move {
                // Session non-emptiness discriminator: a resumed slot whose session holds the task
                // continues with an empty message; a missing session dispatches the stored task.
                let has_session = crate::session::store().has_content(&agent_id).await;
                run_agent(
                    agent_id,
                    crate::Role::Analyst,
                    &ws,
                    crate::work_unit::WorkUnit::AnalyzeRound {
                        id: round_key,
                        label: question,
                    },
                    &[if has_session { "" } else { task.as_str() }],
                    String::new(),
                    String::new(),
                    None,
                    true,
                    Some(round),
                    None,
                )
                .await
            }
        })
        .collect();
    run_round(members, deadline)
        .await
        .into_iter()
        .map(|m| match m {
            RoundMember::Done((agent, response)) => AnalyzeRun::settle(agent, response),
            RoundMember::TimedOut => AnalyzeRun::Failed {
                reason: "timeout: analyst still running when the round deadline expired"
                    .to_string(),
            },
            RoundMember::Panicked => AnalyzeRun::Failed {
                reason: "panic: analyst task panicked".to_string(),
            },
            RoundMember::Cancelled => AnalyzeRun::Failed {
                reason: "cancelled: analyst task was cancelled".to_string(),
            },
        })
        .collect()
}

#[expect(clippy::struct_field_names)] // field name matches the JSON schema key
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct Claim {
    pub claim: String,
    pub source: String,
    pub confidence: String,
    pub contradictions: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct AnalystFindings {
    pub claims: Vec<Claim>,
    pub unanswered: Vec<String>,
}

/// One analyst's result: the shared [`Outcome`] vocabulary plus what the analyst produced. A
/// no-response analyst and a parse failure are both [`Outcome::Failed`]; `raw` tells them apart.
struct AnalystResult {
    outcome: Outcome,
    raw: String,
    findings: Option<AnalystFindings>,
    reason: Option<String>,
}

impl AnalystResult {
    /// The analyst responded and its findings were extracted.
    fn findings(raw: String, findings: AnalystFindings) -> Self {
        Self {
            outcome: Outcome::Done,
            raw,
            findings: Some(findings),
            reason: None,
        }
    }

    /// The analyst produced no response at all — crashed, timed out, cancelled, empty output.
    fn no_response(reason: impl Into<String>) -> Self {
        Self {
            outcome: Outcome::Failed,
            raw: String::new(),
            findings: None,
            reason: Some(reason.into()),
        }
    }

    /// The analyst responded, but its response could not be turned into findings.
    fn parse_failed(raw: String, failure: impl Into<String>) -> Self {
        Self {
            outcome: Outcome::Failed,
            raw,
            findings: None,
            reason: Some(failure.into()),
        }
    }

    /// Whether the analyst responded but extraction failed — the distinction the fail-open marker
    /// renders.
    fn parse_failed_here(&self) -> bool {
        self.outcome == Outcome::Failed && !self.raw.is_empty()
    }
}

#[derive(Debug)]
pub(crate) enum RoundMember<T> {
    Done(T),
    /// Member was still running when the round deadline expired — aborted.
    TimedOut,
    /// Member task panicked — surfaced, never silent.
    Panicked,
    /// Cancelled externally (shutdown), not by the round deadline — kept distinct so the surfaced
    /// reason stays accurate.
    Cancelled,
}

/// Await all round tasks under one overall deadline. Pending members are aborted as
/// [`RoundMember::TimedOut`], panicked ones as [`RoundMember::Panicked`]; completed members keep
/// their results, so a stuck analyst never blocks the others' delivery. Members are
/// `tokio::spawn`ed for panic isolation, so dropping this future mid-await leaves them detached —
/// shutdown only.
pub(crate) async fn await_round_members<T: Send + 'static>(
    handles: Vec<tokio::task::JoinHandle<T>>,
    deadline: std::time::Instant,
) -> Vec<RoundMember<T>> {
    use futures_util::StreamExt;
    use futures_util::stream::FuturesUnordered;

    let start = std::time::Instant::now();
    let cancel = tokio_util::sync::CancellationToken::new();
    let mut pending: FuturesUnordered<_> = handles
        .into_iter()
        .enumerate()
        .map(|(i, mut handle)| {
            let cancel = cancel.clone();
            async move {
                tokio::select! {
                    biased;
                    r = &mut handle => (i, match r {
                        Ok(v) => RoundMember::Done(v),
                        Err(e) if e.is_panic() => {
                            let panic = crate::util::panic_message(&*e.into_panic());
                            tracing::warn!(member = i, %panic, "round member task panicked");
                            RoundMember::Panicked
                        }
                        Err(_) => {
                            tracing::warn!(member = i, "round member task cancelled externally");
                            RoundMember::Cancelled
                        }
                    }),
                    () = cancel.cancelled() => {
                        handle.abort();
                        (i, RoundMember::TimedOut)
                    }
                }
            }
        })
        .collect();

    let mut out: Vec<Option<RoundMember<T>>> = (0..pending.len()).map(|_| None).collect();
    let deadline_expired = loop {
        if pending.is_empty() {
            break false;
        }
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break true;
        }
        match tokio::time::timeout(remaining, pending.next()).await {
            Ok(Some((i, member))) => out[i] = Some(member),
            Ok(None) => break false,
            Err(_) => break true,
        }
    };
    if deadline_expired {
        cancel.cancel();
        while let Some((i, member)) = pending.next().await {
            out[i] = Some(member);
        }
        // After the drain every slot is filled; `TimedOut` is exactly a member still running at the
        // deadline.
        let aborted = out
            .iter()
            .filter(|m| matches!(m, Some(RoundMember::TimedOut)))
            .count();
        tracing::warn!(
            members_aborted = aborted,
            elapsed_secs = start.elapsed().as_secs_f64(),
            "round consolidation deadline expired — aborting stuck members"
        );
    }
    // Every exit path fills every slot exactly once — by construction.
    out.into_iter()
        .map(|m| m.expect("every round member resolves exactly once"))
        .collect()
}

/// Default bound on a round's consolidation wait. Hours-scale: normal work finishes in minutes.
const DEFAULT_ROUND_TIMEOUT_SECS: u64 = 3 * 60 * 60;

/// Spawn one round of analyst members and await them under the deadline — the shared round
/// plumbing both research depths run on.
pub(crate) async fn run_round<T, Fut, F>(
    members: Vec<F>,
    deadline: std::time::Instant,
) -> Vec<RoundMember<T>>
where
    T: Send + 'static,
    Fut: std::future::Future<Output = T> + Send + 'static,
    F: FnOnce(crate::agent::RoundOpts) -> Fut + Send + 'static,
{
    let handles = crate::agent::spawn_staggered_round(members, true).await;
    await_round_members(handles, deadline).await
}

/// Round consolidation bound for [`await_round_members`]; env-overridable for tuning.
pub(crate) fn round_timeout() -> Duration {
    crate::util::env_duration_secs("MAHBOT_ROUND_TIMEOUT_SECS", DEFAULT_ROUND_TIMEOUT_SECS)
}

/// One analyst's outcome in a round. `Completed` always carries text; every way of producing none
/// is [`Self::Failed`] with its reason surfaced.
#[expect(clippy::large_enum_variant)] // Agent is inherently large; the enum is transient
enum AnalyzeRun {
    Completed { agent: Agent, response: String },
    Failed { reason: String },
}

impl AnalyzeRun {
    /// A member that finished without text is [`Self::Failed`] carrying the agent's own recorded
    /// reason.
    fn settle(agent: Agent, response: Option<String>) -> Self {
        match response.filter(|text| !text.trim().is_empty()) {
            Some(response) => Self::Completed { agent, response },
            None => Self::Failed {
                reason: agent.failure_reason("no-response: analyst produced no response"),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VerificationVerdict {
    pub verdict: String,
    pub evidence: String,
}

/// One targeted claim's outcome: feeds the research run summary's query ledger or the analyze
/// verification section.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct VerificationResult {
    pub claim: String,
    pub verdict: String,
    pub evidence: String,
    pub tool_calls: usize,
    pub searches: usize,
    pub queries: Vec<String>,
}

impl VerificationResult {
    /// Fail-open: the claim could not be verified (deadline, panic, empty response, extraction
    /// failure, budget). Canonical "unresolved" verdict.
    pub(crate) fn unresolved(
        claim: &str,
        evidence: impl Into<String>,
        tool_calls: usize,
        searches: usize,
        queries: Vec<String>,
    ) -> Self {
        Self {
            claim: claim.to_string(),
            verdict: "unresolved".to_string(),
            evidence: evidence.into(),
            tool_calls,
            searches,
            queries,
        }
    }
}

/// Reject verdicts outside the accepted vocabulary — fail-closed inside the retry loop.
fn validate_verification_verdict(v: &VerificationVerdict) -> Result<(), String> {
    if matches!(
        v.verdict.as_str(),
        "supported" | "contradicted" | "unresolved"
    ) {
        Ok(())
    } else {
        Err(format!(
            "verification verdict '{}' not in [supported, contradicted, unresolved]",
            v.verdict
        ))
    }
}

/// Cap on verification analysts per gate: the research tool caps here, an analyze round needs at
/// most 2 ([`verification_units`]).
pub(crate) const VERIFY_MAX_ANALYSTS: usize = 4;

/// The decorrelation angles asset, dealt out across the analyst cohort.
pub(crate) fn load_analyst_angles() -> Vec<String> {
    load_prompt_sections("analyze/angles.md")
}

/// An analyst's roster slot. KV-cache discipline: vary ONLY the user message — never
/// model/effort/tools.
fn analyst_slot(
    ws: &Workspace,
    angles: &[String],
    suffix: &str,
    i: usize,
    analyze: &str,
) -> AnalyzeSlot {
    let assigned = crate::prompt::deal_sections(angles, PARALLEL_ANALYST_COUNT, i);
    let task = if assigned.is_empty() {
        analyze.to_string()
    } else {
        format!("{analyze}\n\n{assigned}")
    };
    let agent_id = AgentAddress::analyze_slot(&ws.name, suffix, i, Role::Analyst.as_str()).id();
    AnalyzeSlot { agent_id, task }
}

/// 0 valid → error, 1 → raw passthrough, ≥2 → extract findings and run the shared grouping pass. A
/// failed member is the single spelling of "no response". `Ok(None)` is a round cancelled before
/// this phase's first model call.
async fn consolidate_analyst_runs(
    ws: &Workspace,
    analyze: &str,
    runs: Vec<AnalyzeRun>,
    deadline: std::time::Instant,
    round_key: &str,
) -> Result<Option<String>> {
    // Cancelled while the analysts ran: no extraction call, and the partial findings never become a
    // result.
    if crate::stop::cancelled(round_key) {
        return Ok(None);
    }
    // Drain-watch coverage: extraction runs while the analyst Agents are registered; grouping runs
    // with zero live agents and is covered by the guard inside `run_grouping_repair`, which
    // `consolidate_findings` re-checks. No phase guard here: it would register a phantom one on
    // 0/1-valid rounds.
    let valid_count = runs
        .iter()
        .filter(|r| matches!(r, AnalyzeRun::Completed { .. }))
        .count();
    match valid_count {
        0 => {
            // Every run is a failure here (a completed run always carries text).
            let reasons: Vec<&str> = runs
                .iter()
                .filter_map(|r| match r {
                    AnalyzeRun::Failed { reason } => Some(reason.as_str()),
                    AnalyzeRun::Completed { .. } => None,
                })
                .collect();
            Err(super::internal_fault(&format!(
                "all parallel analysts failed to produce a response ({})",
                reasons.join("; ")
            )))
        }
        1 => Ok(Some(
            runs.into_iter()
                .find_map(|r| match r {
                    AnalyzeRun::Completed { response, .. } => Some(response),
                    AnalyzeRun::Failed { .. } => None,
                })
                .expect("exactly one valid response"),
        )),
        _ => {
            let outcomes = extract_findings(runs, deadline, round_key).await;
            consolidate_findings(ws, analyze, outcomes, round_key, deadline).await
        }
    }
}

/// Extract structured findings from each valid response while the agent is alive (see
/// [`Agent::extract_verdict`]). Fail-open: a parse failure keeps the raw response. The wait shares
/// the round-wide `deadline`, and `round_key`'s cancel signal abandons each extraction.
async fn extract_findings(
    runs: Vec<AnalyzeRun>,
    deadline: std::time::Instant,
    round_key: &str,
) -> Vec<AnalystResult> {
    let extraction_prompt = load_prompt("extraction/findings.md");
    let handles: Vec<_> = runs
        .into_iter()
        .map(|run| {
            let extraction_prompt = extraction_prompt.clone();
            let round_key = round_key.to_string();
            tokio::spawn(async move {
                let (mut agent, raw) = match run {
                    AnalyzeRun::Completed { agent, response } => (agent, response),
                    AnalyzeRun::Failed { reason } => {
                        return AnalystResult::no_response(reason);
                    }
                };
                // Nothing new starts for a cancelled round; the extraction loop re-asks on a parse
                // failure, so the chain is abandoned at the signal. `biased` polls the signal
                // first.
                let extracted = tokio::select! {
                    biased;
                    () = crate::stop::await_cancel(&round_key) => {
                        return AnalystResult::no_response(
                            "cancelled: findings extraction task was cancelled",
                        );
                    }
                    result = agent
                        .extract_verdict::<AnalystFindings>(&extraction_prompt, None, None) => result,
                };
                match extracted {
                    Ok(findings) => AnalystResult::findings(raw, findings),
                    Err(e) => AnalystResult::parse_failed(raw, e.to_string()),
                }
            })
        })
        .collect();
    await_round_members(handles, deadline)
        .await
        .into_iter()
        .map(|m| match m {
            RoundMember::Done(outcome) => outcome,
            RoundMember::TimedOut => AnalystResult::no_response(
                "timeout: findings extraction still running when the round deadline expired",
            ),
            RoundMember::Panicked => {
                AnalystResult::no_response("panic: findings extraction task panicked")
            }
            RoundMember::Cancelled => {
                AnalystResult::no_response("cancelled: findings extraction task was cancelled")
            }
        })
        .collect()
}

/// Claim texts keyed by the ORIGINAL outcome index; a failed agent's slot stays empty. Per-agent
/// duplicates are not deduped.
#[must_use]
fn claims_per_agent(outcomes: &[AnalystResult]) -> Vec<Vec<String>> {
    outcomes
        .iter()
        .map(|o| {
            o.findings
                .as_ref()
                .map(|findings| findings.claims.iter().map(|c| c.claim.clone()).collect())
                .unwrap_or_default()
        })
        .collect()
}

/// The fail-open deliverable: the numbered claim list plus raw analyst dumps, headed by a `marker`
/// naming why no groups were produced. `n_valid == 0` is the deliberate exception.
#[must_use]
fn render_unconsolidated_fallback(
    marker: &str,
    items_by_agent: &[Vec<String>],
    outcomes: &[AnalystResult],
) -> String {
    let flat = render_flat_claim_list(items_by_agent);
    let raw_dump = render_raw_analyst_dump(outcomes);
    format!("## Analyst Reports\n\n({marker})\n\n{flat}\n\n{raw_dump}")
}

/// Build per-agent claim lists and run the shared repair-mode grouping pass. ≥2 valid responses
/// group; the contract is summary + groups + optional ungrouped list, brackets from distinct cited
/// agent ids. Partial success (≥1 frozen group) is delivered as-is; exhaustion with zero frozen
/// groups keeps the flat claim list with a marker — never a fabricated consensus. `Ok(None)` is a
/// round cancelled before this phase's first model call or while it ran.
async fn consolidate_findings(
    ws: &Workspace,
    analyze: &str,
    outcomes: Vec<AnalystResult>,
    round_key: &str,
    deadline: std::time::Instant,
) -> Result<Option<String>> {
    // A round cancelled while its analysts ran produces no text — the fail-open claim list would
    // render a partial result for a caller already told it was stopped.
    if crate::stop::cancelled(round_key) {
        return Ok(None);
    }
    let items_by_agent = claims_per_agent(&outcomes);
    let n_valid = items_by_agent.iter().filter(|l| !l.is_empty()).count();
    if n_valid == 0 {
        // No parseable claims: fail open with raw reports and the per-analyst reasons; the marker
        // distinguishes extraction failures from zero-claim reports.
        let has_parse_failures = outcomes.iter().any(AnalystResult::parse_failed_here);
        let raw_dump = render_raw_analyst_dump(&outcomes);
        let failures = render_extraction_failures(&outcomes);
        let marker = if has_parse_failures {
            "unconsolidated — findings extraction failed"
        } else {
            "unconsolidated — no extractable claims from any analyst"
        };
        return Ok(Some(format!(
            "## Analyst Reports\n\n({marker})\n\n{failures}\n\n{raw_dump}"
        )));
    }
    if n_valid == 1 {
        // A single parseable source cannot produce brackets or contradictions: skip the provider
        // call.
        tracing::info!("Single-analyst consolidation — skipping grouping pass");
        return Ok(Some(render_unconsolidated_fallback(
            "only one analyst produced parseable claims — grouping skipped",
            &items_by_agent,
            &outcomes,
        )));
    }
    let material = crate::consensus::numbered_items_material(&items_by_agent);
    let user =
        format!("# Original Question\n\n{analyze}\n\n# Agent Claims (id-numbered)\n\n{material}");

    let derived = crate::agent::role_chat_params(Role::Analyst);
    let slot = crate::config::ModelSlot::of(Role::Analyst);
    // The consolidation call has no conversation behind it, so it chooses from the top of the list.
    let provider = crate::providers::selection::pick(slot, &derived.model);
    let system = format!(
        "{}\n\n{}",
        load_prompt("synthesis/analyst.md"),
        load_prompt("synthesis/grouping_contradictions.md"),
    );
    let request = crate::consensus::grouping_request(
        ws,
        "consolidate",
        &system,
        &user,
        derived.model,
        slot,
        derived.reasoning_effort,
        provider,
        Some(DEFAULT_MAX_TOKENS),
    );

    let table = crate::consensus::ItemTable::new(&items_by_agent);
    let parent = Some(crate::work_unit::WorkUnit::AnalyzeRound {
        id: round_key.to_string(),
        label: user.clone(),
    });
    // Drain fired in the extraction-end → grouping-start gap: deliver the fail-open claim list
    // instead of a doomed LLM call.
    if crate::shutdown::aborting() {
        tracing::warn!(
            "Analyst consolidation skipped — shutdown/drain in progress; delivering raw claim list"
        );
        return Ok(Some(render_unconsolidated_fallback(
            "unconsolidated — shutdown during consolidation",
            &items_by_agent,
            &outcomes,
        )));
    }
    // The same stop at the phase's own model calls: a cancel after the entry gate abandons the
    // pass. `biased` polls the signal without the random branch choice, so a fired signal wins.
    let outcome = tokio::select! {
        biased;
        () = crate::stop::await_cancel(round_key) => return Ok(None),
        outcome = crate::consensus::run_grouping_repair(
            ws,
            "consolidate",
            request,
            &items_by_agent,
            parent,
        ) => outcome,
    };
    match outcome {
        crate::consensus::RepairOutcome::Repaired { output, references } => {
            // Annotation-only verification of disputed groups: fresh analysts re-check the
            // contested findings; the grouped analysis is never re-run.
            let verification = verify_disputed_groups(
                ws, analyze, &output, &table, &outcomes, round_key, deadline,
            )
            .await;
            Ok(Some(render_analyze_groups(
                &output,
                &references,
                &table,
                n_valid,
                &outcomes,
                &verification,
            )))
        }
        crate::consensus::RepairOutcome::Fallback => {
            tracing::warn!("Analyst consolidation failed — delivering raw claim list");
            Ok(Some(render_unconsolidated_fallback(
                "unconsolidated — consolidation failed",
                &items_by_agent,
                &outcomes,
            )))
        }
    }
}

/// The output contract: summary + groups (heading, contradiction flag, members citing item ids) +
/// ungrouped remainder + DISPUTED cross-references. Brackets [n/N] come from distinct cited agent
/// ids; DISPUTED appears only when the contradiction flag is true. A cited claim's self-reported
/// caveats are member metadata, never contradictions.
#[must_use]
fn render_analyze_groups(
    output: &crate::consensus::GroupingOutput,
    references: &[crate::consensus::GroupingReference],
    table: &crate::consensus::ItemTable<'_>,
    n_valid: usize,
    outcomes: &[AnalystResult],
    verification: &str,
) -> String {
    let mut out = String::new();
    let summary = output.summary.trim();
    if summary.is_empty() {
        let _ = writeln!(
            out,
            "LLM summary unavailable — deterministic member render."
        );
    } else {
        let _ = writeln!(out, "{summary}");
    }
    for group in &output.groups {
        let n = crate::consensus::distinct_agents(group, table).len();
        let bracket = crate::consensus::bracket_label(n, n_valid, group.contradiction);
        let _ = write!(out, "\n\n**{}** {bracket}", group.heading);
        for member in &group.members {
            let caveat = member_caveat(member, table, outcomes);
            let _ = write!(
                out,
                "\n- {}",
                crate::consensus::render_member_line(member, table)
            );
            if let Some(c) = caveat {
                let _ = write!(out, " — caveat: {c}");
            }
        }
    }
    out.push_str(&crate::consensus::render_ungrouped_section(
        output,
        references,
        |member, disputed| {
            let mut line = crate::consensus::render_member_line(member, table);
            line.push_str(disputed);
            if let Some(c) = member_caveat(member, table, outcomes) {
                let _ = write!(line, " — caveat: {c}");
            }
            line
        },
    ));
    if !verification.is_empty() {
        let _ = write!(out, "\n\n{verification}");
    }
    out
}

/// A cited member's self-reported caveats (the claim's own `contradictions` field — analyst
/// self-report, NOT a group contradiction).
fn member_caveat(
    member: &crate::consensus::GroupingMember,
    table: &crate::consensus::ItemTable<'_>,
    outcomes: &[AnalystResult],
) -> Option<String> {
    let (agent, item) = table.resolve_index(member.id)?;
    let findings = outcomes.get(agent)?.findings.as_ref()?;
    let claim = findings.claims.get(item)?;
    if claim.contradictions.is_empty() {
        None
    } else {
        Some(claim.contradictions.join("; "))
    }
}

/// The flat numbered claim list — the grouping-pass input of the fail-open deliverable.
#[must_use]
fn render_flat_claim_list(items_by_agent: &[Vec<String>]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "### Claims (grouping input)");
    for (agent_idx, claims) in items_by_agent.iter().enumerate() {
        for (i, c) in claims.iter().enumerate() {
            let _ = writeln!(out, "{}. [Agent {agent_idx}] {c}", i + 1);
        }
    }
    out
}

/// Normalize a claim for deterministic comparisons (QueryLedger, dedup).
pub(crate) fn normalize_claim(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Max of two confidence tiers ("low" < "medium" < "high").
pub(crate) fn max_confidence(a: &str, b: &str) -> String {
    let rank = |c: &str| match c {
        "high" => 2,
        "medium" => 1,
        _ => 0,
    };
    if rank(b) > rank(a) {
        b.to_string()
    } else {
        a.to_string()
    }
}

/// One claim targeted for verification, plus the material fed to the fresh analyst.
pub(crate) struct VerificationTarget {
    pub(crate) claim: String,
    pub(crate) sources: String,
    pub(crate) contradictions: String,
}

impl VerificationTarget {
    pub(crate) fn new(claim: &str, sources: &str, contradictions: &str) -> Self {
        Self {
            claim: claim.to_string(),
            sources: sources.to_string(),
            contradictions: contradictions.to_string(),
        }
    }
}

/// Search/web_search query strings and tool-call counts from session-history messages, for the
/// query ledger and run summary.
pub(crate) fn extract_query_telemetry_from_history(
    history: &[ChatMessage],
) -> (usize, usize, Vec<String>) {
    let mut tool_calls = 0usize;
    let mut searches = 0usize;
    let mut queries = Vec::new();
    for msg in history {
        let Some(calls) = crate::session::decoded_tool_calls(msg) else {
            continue;
        };
        tool_calls += calls.len();
        for call in calls {
            if matches!(call.name.as_str(), "web_search" | "search") {
                searches += 1;
                if let Some(q) = call.arguments.get("query").and_then(|v| v.as_str()) {
                    queries.push(q.to_string());
                }
            }
        }
    }
    (tool_calls, searches, queries)
}

/// Query strings and tool-call counts from an agent's session history.
pub(crate) fn extract_query_telemetry(agent: &Agent) -> (usize, usize, Vec<String>) {
    extract_query_telemetry_from_history(agent.session.history())
}

/// Which round family a verification round belongs to — its slots' address prefix.
#[derive(Clone, Copy)]
pub(crate) enum VerifierFamily {
    Analyze,
    Research,
}

impl VerifierFamily {
    /// The address of one verification slot.
    fn slot(self, workspace: &str, suffix: &str, index: usize) -> crate::address::AgentAddress {
        match self {
            Self::Analyze => {
                crate::address::AgentAddress::analyze_verifier(workspace, suffix, index)
            }
            Self::Research => {
                crate::address::AgentAddress::research_verifier(workspace, suffix, index)
            }
        }
    }

    /// The research run resumes its posted verifiers; the analyze round starts fresh.
    fn resumes(self) -> bool {
        matches!(self, Self::Research)
    }
}

/// Dispatch one fresh Analyst per target, bounded by [`VERIFY_MAX_ANALYSTS`]. `family` names the
/// round family the analysts belong to — the analyze round's or the research run's — and renders
/// each slot's id and whether its slots resume; `task_extra` is appended to every task (e.g. the
/// query ledger) and the wait shares the round-wide `deadline`.
///
/// `work` is the parent invocation the verifiers group under — never hardcode it. Returns the
/// results plus the dispatched agent ids: the deep-research sanitizer needs them at dispatch time.
pub(crate) async fn dispatch_claim_verifiers(
    ws: &Workspace,
    family: VerifierFamily,
    targets: &[VerificationTarget],
    task_extra: &str,
    deadline: std::time::Instant,
    work: crate::work_unit::WorkUnit,
) -> (Vec<VerificationResult>, Vec<String>) {
    let task_template = load_prompt("analyze/verify.md");
    let extraction_prompt = load_prompt("extraction/verify.md");
    let suffix = crate::generate_suffix();
    let mut dispatched: Vec<String> = Vec::new();
    let members: Vec<_> = targets
        .iter()
        .take(VERIFY_MAX_ANALYSTS)
        .enumerate()
        .map(|(i, t)| {
            let ws = ws.clone();
            let agent_id = family.slot(&ws.name, &suffix, i).id();
            dispatched.push(agent_id.clone());
            let mut task = substitute(
                &task_template,
                &[
                    ("{{claim}}", &t.claim),
                    ("{{sources}}", &t.sources),
                    ("{{contradictions}}", &t.contradictions),
                ],
            );
            task.push_str(task_extra);
            let extraction_prompt = extraction_prompt.clone();
            let claim_text = t.claim.clone();
            let work = work.clone();
            move |round| async move {
                run_claim_verifier(
                    &ws,
                    &agent_id,
                    &claim_text,
                    &task,
                    &extraction_prompt,
                    round,
                    work,
                )
                .await
            }
        })
        .collect();
    let handles = crate::agent::spawn_staggered_round(members, family.resumes()).await;
    let results = await_round_members(handles, deadline)
        .await
        .into_iter()
        .enumerate()
        .map(|(i, m)| match m {
            RoundMember::Done(v) => v,
            RoundMember::TimedOut | RoundMember::Panicked | RoundMember::Cancelled => {
                VerificationResult::unresolved(
                    &targets[i].claim,
                    "verifier never completed (round deadline or panic)",
                    0,
                    0,
                    Vec::new(),
                )
            }
        })
        .collect();
    (results, dispatched)
}

/// One verifier: a fresh Analyst researches the claim and returns its verdict; any failure yields
/// "unresolved" — fail-open.
async fn run_claim_verifier(
    ws: &Workspace,
    agent_id: &str,
    target_claim: &str,
    task: &str,
    extraction_prompt: &str,
    round: crate::agent::RoundOpts,
    work: crate::work_unit::WorkUnit,
) -> VerificationResult {
    let (mut agent, response) =
        run_default_agent(agent_id, Role::Analyst, ws, task, false, Some(round), work).await;
    // The telemetry fields ride every VerificationResult: deep research consumes them for its run
    // summary and query ledger; analyze renders claim/verdict/evidence only.
    let (tool_calls, searches, queries) = extract_query_telemetry(&agent);
    let Some(raw) = response else {
        return VerificationResult::unresolved(
            target_claim,
            "verifier failed to produce a response",
            tool_calls,
            searches,
            queries,
        );
    };
    if raw.trim().is_empty() {
        return VerificationResult::unresolved(
            target_claim,
            "verifier produced an empty response",
            tool_calls,
            searches,
            queries,
        );
    }
    match agent
        .extract_verdict::<VerificationVerdict>(
            extraction_prompt,
            Some(&validate_verification_verdict),
            None,
        )
        .await
    {
        Ok(v) => VerificationResult {
            // Keyed by the target claim, not the verifier's rephrasing, so report reconciliation
            // matches exactly.
            claim: target_claim.to_string(),
            verdict: v.verdict,
            evidence: v.evidence,
            tool_calls,
            searches,
            queries,
        },
        Err(e) => VerificationResult::unresolved(
            target_claim,
            format!("verification extraction failed: {e}"),
            tool_calls,
            searches,
            queries,
        ),
    }
}

/// Escape triple-backtick code fences so they cannot corrupt the consolidated markdown.
pub(crate) fn escape_fences(s: &str) -> String {
    s.replace("```", "\\`\\`\\`")
}

/// One disputed group → one verifier; more → two roughly-equal parts by group count, the FIRST
/// taking the extra group. Verification cost is bounded here.
fn verification_units<'a>(
    disputed: &[&'a crate::consensus::GroupingGroup],
) -> Vec<Vec<&'a crate::consensus::GroupingGroup>> {
    if disputed.len() <= 1 {
        return vec![disputed.to_vec()];
    }
    // ceil(n / 2) — the first part takes the extra group on an odd count.
    let first_count = disputed.len().div_ceil(2);
    let (first, second) = disputed.split_at(first_count);
    vec![first.to_vec(), second.to_vec()]
}

/// ONE verifiable proposition for a unit: the group's heading plus its member claims, with sources
/// and contradictions aggregated into [`VerificationTarget`].
fn synthesize_verification_target(
    unit: &[&crate::consensus::GroupingGroup],
    table: &crate::consensus::ItemTable<'_>,
    outcomes: &[AnalystResult],
) -> VerificationTarget {
    let mut claim_parts = Vec::new();
    let mut sources = Vec::new();
    let mut contradictions = Vec::new();
    for group in unit {
        let mut group_claims = Vec::new();
        for member in &group.members {
            if let Some((_, text)) = table.resolve(member.id) {
                group_claims.push(text.to_string());
            }
            if let Some((agent_idx, item_idx)) = table.resolve_index(member.id)
                && let Some(findings) = outcomes
                    .get(agent_idx)
                    .and_then(|outcome| outcome.findings.as_ref())
                && let Some(claim) = findings.claims.get(item_idx)
            {
                if !claim.source.is_empty() {
                    sources.push(claim.source.clone());
                }
                contradictions.extend(claim.contradictions.iter().cloned());
            }
        }
        let claim = if group_claims.is_empty() {
            group.heading.clone()
        } else {
            format!("{}: {}", group.heading, group_claims.join("; "))
        };
        claim_parts.push(claim);
    }
    VerificationTarget::new(
        &claim_parts.join("\n"),
        &sources.join("; "),
        &contradictions.join("; "),
    )
}

/// The `## Verification` section, empty without a verdict. Newlines become semicolons so each
/// bullet stays on one line.
fn render_verification_section(results: &[VerificationResult]) -> String {
    if results.is_empty() {
        return String::new();
    }
    let mut out = String::from("## Verification");
    for v in results {
        let claim_line = escape_fences(&v.claim).replace('\n', "; ");
        let evidence_line = escape_fences(&v.evidence).replace('\n', "; ");
        let _ = write!(
            out,
            "\n- {claim_line} → **{}** — {evidence_line}",
            v.verdict,
        );
    }
    out
}

/// Verification runs only while ≤ half the round window ([`round_timeout`]) has elapsed; past that
/// it is skipped, not forced all-unresolved.
fn verification_window_open(deadline: std::time::Instant) -> bool {
    let Some(anchor) = deadline.checked_sub(round_timeout() / 2) else {
        return false;
    };
    std::time::Instant::now() <= anchor
}

/// Dispatch fresh verifiers over groups flagged `contradiction:true` (rendered `[n/N · DISPUTED]`),
/// 1 for a single disputed group and 2 over split parts for more. Results are appended as
/// `## Verification`; the grouped analysis is never modified and grouping never re-run.
/// Best-effort, never checkpointed.
async fn verify_disputed_groups(
    ws: &Workspace,
    analyze: &str,
    output: &crate::consensus::GroupingOutput,
    table: &crate::consensus::ItemTable<'_>,
    outcomes: &[AnalystResult],
    round_key: &str,
    deadline: std::time::Instant,
) -> String {
    // This gate is the phase's first statement, so a cancelled round raises no complaint about
    // itself and neither skip warning can fire.
    if crate::stop::cancelled(round_key) {
        tracing::info!(
            round = %round_key,
            "Analyze verification skipped — the round was cancelled"
        );
        return String::new();
    }
    let disputed: Vec<&crate::consensus::GroupingGroup> =
        output.groups.iter().filter(|g| g.contradiction).collect();
    if disputed.is_empty() {
        return String::new();
    }
    if !verification_window_open(deadline) {
        tracing::warn!(
            disputed_groups = disputed.len(),
            "Analyze verification skipped — more than half the round window elapsed"
        );
        return String::new();
    }
    if crate::shutdown::aborting() {
        tracing::warn!(
            disputed_groups = disputed.len(),
            "Analyze verification skipped — shutdown/drain in progress"
        );
        return String::new();
    }
    let units = verification_units(&disputed);
    let targets: Vec<VerificationTarget> = units
        .iter()
        .map(|unit| synthesize_verification_target(unit, table, outcomes))
        .collect();
    tracing::info!(
        disputed_groups = disputed.len(),
        verifiers = units.len(),
        "Analyze verification round dispatching fresh analysts"
    );
    let (results, _dispatched) = dispatch_claim_verifiers(
        ws,
        VerifierFamily::Analyze,
        &targets,
        "",
        deadline,
        crate::work_unit::WorkUnit::AnalyzeRound {
            id: round_key.to_string(),
            label: analyze.to_string(),
        },
    )
    .await;
    render_verification_section(&results)
}

/// The raw response of every valid analyst in `### Report from Analyst N` sections.
fn render_raw_analyst_dump(outcomes: &[AnalystResult]) -> String {
    let sections: Vec<String> = outcomes
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let body = if o.raw.is_empty() {
                match &o.reason {
                    Some(reason) => format!("no response: {reason}"),
                    None => "no response".to_string(),
                }
            } else {
                escape_fences(&o.raw)
            };
            format!("### Report from Analyst {}\n{body}", i + 1)
        })
        .collect();
    sections.join("\n\n")
}

#[must_use]
fn render_extraction_failures(outcomes: &[AnalystResult]) -> String {
    let mut out = String::new();
    for (i, o) in outcomes.iter().enumerate() {
        let reason = o.reason.as_deref().unwrap_or("no reason recorded");
        if o.parse_failed_here() {
            let _ = writeln!(
                out,
                "- Analyst {}: findings extraction failed ({reason})",
                i + 1
            );
        } else if o.findings.is_none() {
            let _ = writeln!(out, "- Analyst {}: no response ({reason})", i + 1);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::CancelOutcome;
    use crate::util::UnwrapPoison as _;
    use crate::util::test::{FakeProvider, install_fake_provider};
    use crate::workspace::test_ws;
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn a_command_line_quick_round_targets_the_admin_assistant() {
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        let admin = crate::jobs::target_agent_id(
            None,
            crate::users::ADMIN_USER_NAME,
            Role::Assistant.as_str(),
            &ws.name,
        );
        assert_eq!(
            round_target(
                Some("cli"),
                true,
                None,
                crate::users::ADMIN_USER_NAME,
                Role::Assistant,
                &ws.name,
            ),
            admin,
            "the command line acts as the admin Assistant, not a phantom cli session"
        );
        assert_eq!(
            round_target(
                Some("ticket_t_engineer"),
                false,
                None,
                crate::users::ADMIN_USER_NAME,
                Role::Engineer,
                "ws",
            ),
            "ticket_t_engineer",
            "a real dispatching session owns its round"
        );
    }

    fn test_analyst_run(ws: &Workspace, response: Option<&str>) -> AnalyzeRun {
        let agent = Agent::new(
            format!("analyze_test_{}", crate::generate_suffix()),
            Role::Analyst,
            ws,
            crate::work_unit::WorkUnit::Turn,
            String::new(),
            String::new(),
            AccountTools::default(),
            None,
        );
        AnalyzeRun::settle(agent, response.map(ToString::to_string))
    }

    fn findings(claims: Vec<(&str, &str, &str)>) -> AnalystFindings {
        AnalystFindings {
            claims: claims
                .into_iter()
                .map(|(claim, source, confidence)| Claim {
                    claim: claim.to_string(),
                    source: source.to_string(),
                    confidence: confidence.to_string(),
                    contradictions: Vec::new(),
                })
                .collect(),
            unanswered: Vec::new(),
        }
    }

    fn agreed_outcomes(raw_a: &str, raw_b: &str) -> Vec<AnalystResult> {
        vec![
            AnalystResult::findings(
                raw_a.to_string(),
                findings(vec![("alpha is true", "url1", "high")]),
            ),
            AnalystResult::findings(
                raw_b.to_string(),
                findings(vec![("alpha is true", "url1", "high")]),
            ),
            AnalystResult::no_response("analyst produced no response"),
        ]
    }

    /// Parks every chat call until the gate opens; the Assistant consumer never reclaims the row.
    struct GatedProvider {
        calls: std::sync::Mutex<Vec<String>>,
        open: tokio::sync::watch::Receiver<bool>,
    }

    #[async_trait::async_trait]
    impl crate::Provider for GatedProvider {
        async fn chat_scoped(
            &self,
            request: crate::ChatRequest,
        ) -> Result<crate::ChatResponse, crate::providers::ScopedCallError> {
            self.calls.lock().unwrap_poison().push(
                request
                    .messages
                    .iter()
                    .map(|m| format!("{m:?}"))
                    .collect::<Vec<_>>()
                    .join("\n"),
            );
            if request.meta.as_ref().is_some_and(|m| m.role == "assistant") {
                std::future::pending::<()>().await;
            }
            let mut open = self.open.clone();
            while !*open.borrow_and_update() {
                if open.changed().await.is_err() {
                    break;
                }
            }
            Ok(crate::ChatResponse {
                text: Some("ANALYST FINDING".to_string()),
                ..Default::default()
            })
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn place_round_records_exec_dir_and_delivers_to_the_caller() {
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
        let provider = Arc::new(GatedProvider {
            calls: std::sync::Mutex::new(Vec::new()),
            open: gate_rx,
        });
        let _provider_guard = install_fake_provider(provider.clone());

        let dir = tempfile::tempdir().unwrap();
        let place_path =
            crate::util::strip_verbatim_prefix(&std::fs::canonicalize(dir.path()).unwrap())
                .to_str()
                .unwrap()
                .to_string();
        let caller = test_ws("/tmp/test_ws_analyze_place");

        let ack = crate::agent::CURRENT_TOOL_USER_NAME
            .scope("admin".to_string(), async {
                crate::agent::CURRENT_TOOL_CHANNEL
                    .scope("gui".to_string(), async {
                        AnalyzeTool::admin()
                            .execute(
                                &caller,
                                json!({ "message": "what is here", "place": place_path }),
                                false,
                            )
                            .await
                    })
                    .await
            })
            .await
            .expect("dispatch acked");
        let job_id = ack
            .split("job ")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .expect("the ack names the job id")
            .to_string();

        let conn = &crate::session::store().conn;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let (workspace_name, exec_dir) = loop {
            let rows = conn
                .query(
                    "SELECT workspace_name, exec_dir FROM jobs WHERE id = ?1",
                    crate::db::params![job_id.clone()],
                )
                .await
                .unwrap();
            if let Some(row) = rows.first() {
                break (
                    row.get::<String>(0).unwrap(),
                    row.get::<Option<String>>(1).unwrap(),
                );
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the parked round's job row never appeared"
            );
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        };
        assert_eq!(
            workspace_name, caller.name,
            "the durable delivery key never moves"
        );
        assert_eq!(
            exec_dir.as_deref(),
            Some(place_path.as_str()),
            "jobs.exec_dir records the directory the round really ran in"
        );

        gate_tx.send(true).unwrap();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let envelope = loop {
            let rows = conn
                .query(
                    "SELECT envelope FROM pending_jobs WHERE id = ?1",
                    crate::db::params![job_id.clone()],
                )
                .await
                .unwrap();
            if let Some(row) = rows.first() {
                break serde_json::from_str::<crate::agent::message_router::AgentJob>(
                    &row.get::<String>(0).unwrap(),
                )
                .unwrap();
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the place round never delivered its envelope"
            );
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        };
        assert_eq!(envelope.workspace_name, caller.name);
        assert!(
            envelope.content.contains("ANALYST FINDING"),
            "{}",
            envelope.content
        );
        assert!(
            envelope
                .content
                .contains(&format!("Directory: {place_path}")),
            "{}",
            envelope.content
        );

        let calls = provider.calls.lock().unwrap_poison().join("\n");
        assert!(
            calls.contains(&place_path),
            "the analyst system prompt carries the execution workspace's path"
        );
        let place_name = crate::tools::delegation::workspace_at_dir(&place_path)
            .await
            .unwrap()
            .name;
        assert!(place_name.starts_with("dir-"), "got {place_name}");
        let place_sessions = conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE workspace_name = ?1",
                crate::db::params![place_name],
            )
            .await
            .unwrap();
        assert!(
            !place_sessions.is_empty(),
            "the analysts' sessions are keyed to the place's synthetic workspace"
        );
        let caller_sessions = conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE workspace_name = ?1",
                crate::db::params![caller.name],
            )
            .await
            .unwrap();
        assert!(
            caller_sessions.is_empty(),
            "nothing ran in the caller's own workspace"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_place_is_inert_for_a_guest_assistant() {
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let _provider_guard =
            install_fake_provider(Arc::new(FakeProvider::new().ok("ANALYST FINDING")));
        let caller = test_ws("/tmp/test_ws_guest_inert_place");
        let dir = tempfile::tempdir().unwrap();
        let place_path =
            crate::util::strip_verbatim_prefix(&std::fs::canonicalize(dir.path()).unwrap())
                .to_str()
                .unwrap()
                .to_string();

        let tool = AnalyzeTool::guest();
        for place in ["not_a_managed_workspace", place_path.as_str()] {
            let ack = tool
                .execute(&caller, json!({ "message": "q", "place": place }), false)
                .await
                .expect("an inert place must not surface a new error");
            assert!(ack.contains("dispatched"), "{ack}");
        }

        let conn = &crate::session::store().conn;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let rows = conn
                .query(
                    "SELECT COUNT(*) FROM session_metadata WHERE workspace_name = ?1",
                    crate::db::params![caller.name.clone()],
                )
                .await
                .unwrap();
            if rows[0].get::<i64>(0).unwrap() > 0 {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the guest's round never ran in the caller's own workspace"
            );
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }

        let place_name = crate::tools::delegation::workspace_at_dir(&place_path)
            .await
            .unwrap()
            .name;
        let place_sessions = conn
            .query(
                "SELECT agent_id FROM session_metadata WHERE workspace_name = ?1",
                crate::db::params![place_name],
            )
            .await
            .unwrap();
        assert!(
            place_sessions.is_empty(),
            "the inert place directory never ran anything"
        );
    }

    async fn dispatch_analyze(
        tool: &AnalyzeTool,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        crate::agent::CURRENT_TOOL_USER_NAME
            .scope("admin".to_string(), async {
                crate::agent::CURRENT_TOOL_CHANNEL
                    .scope("gui".to_string(), async {
                        tool.execute(ws, args, false).await
                    })
                    .await
            })
            .await
    }

    async fn round_row(job_id: &str) -> (String, Option<String>) {
        let conn = &crate::session::store().conn;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let rows = conn
                .query(
                    "SELECT kind, exec_dir FROM jobs WHERE id = ?1",
                    crate::db::params![job_id],
                )
                .await
                .unwrap();
            if let Some(row) = rows.first() {
                return (
                    row.get::<String>(0).unwrap(),
                    row.get::<Option<String>>(1).unwrap(),
                );
            }
            assert!(
                std::time::Instant::now() < deadline,
                "no job row for {job_id} — the round was never created"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    #[serial_test::serial(provider, channel_registry, drain)] // serializes the process-global fake provider + channel registry + shutdown drain flag
    async fn a_place_never_touches_a_deep_round() {
        use std::sync::Arc;

        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let _provider_guard =
            install_fake_provider(Arc::new(FakeProvider::new().ok("ANALYST FINDING")));
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);

        let home = tempfile::tempdir().unwrap();
        let caller = crate::workspace::test_ws_named(
            home.path().to_str().unwrap(),
            &crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        );
        let assistant = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let _assistant_rx = crate::agent::message_router::register_agent(&assistant);

        let bogus = "/definitely/not/a/directory/xyz";
        let admin = AnalyzeTool::admin();
        let err = dispatch_analyze(
            &admin,
            &caller,
            json!({ "message": "quick q", "depth": "quick", "place": bogus }),
        )
        .await
        .expect_err("a quick round refuses a place that is not a directory");
        assert!(err.to_string().contains("does not exist"), "{err}");

        let err = dispatch_analyze(
            &admin,
            &caller,
            json!({ "message": "deep q", "depth": "deep", "place": bogus }),
        )
        .await
        .expect_err("a deep round refuses a place outright");
        assert!(err.to_string().starts_with("usage:"), "{err}");
        assert!(
            err.to_string()
                .contains("`place` is not an argument of a deep research round"),
            "{err}"
        );

        let ack = dispatch_analyze(
            &admin,
            &caller,
            json!({ "message": "deep q", "depth": "deep" }),
        )
        .await
        .expect("a deep round without a place is dispatched");
        assert!(ack.contains("Deep analysis dispatched"), "{ack}");
        let job_id = ack
            .split("job ")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .expect("the deep ack names its job")
            .to_string();
        let (kind, exec_dir) = round_row(&job_id).await;
        assert_eq!(kind, "research", "a deep round is a research job");
        assert_eq!(
            exec_dir, None,
            "a deep round runs across the caller's own workspace: no exec_dir is recorded"
        );
        let _ = crate::cancel::cancel_research_run(&job_id).await;

        let deep_grant = crate::tools::agents::AgentsTool::granted(&[
            crate::tools::agents::AgentsKind::ResearchDeep,
        ]);
        assert!(
            crate::Tool::parameters_schema(&deep_grant)["properties"]
                .get("place")
                .is_none(),
            "a deep-only holder never declares a place"
        );
        let deep_only = AnalyzeTool::granted(&[AnalyzeDepth::Deep]);
        let err = dispatch_analyze(
            &deep_only,
            &caller,
            json!({ "message": "deep one", "place": bogus }),
        )
        .await
        .expect_err("a deep-only holder's place is refused too");
        assert!(
            err.to_string()
                .contains("`place` is not an argument of a deep research round"),
            "{err}"
        );
    }

    /// The cancel tests' own identity: the router is process-global, so no other test routes here.
    const CANCEL_TEST_USER: &str = "cancel_test_user";
    const CANCEL_TEST_WS: &str = "cancel_test_ws";

    const CANCEL_SIBLING_USER: &str = "cancel_sibling_user";
    const CANCEL_SIBLING_WS: &str = "cancel_sibling_ws";

    fn cancel_sibling_caller_id() -> String {
        crate::address::AgentAddress::routed(
            CANCEL_SIBLING_USER,
            Role::Assistant.as_str(),
            CANCEL_SIBLING_WS,
        )
        .id()
    }

    fn cancel_test_caller_id() -> String {
        crate::address::AgentAddress::routed(
            CANCEL_TEST_USER,
            Role::Assistant.as_str(),
            CANCEL_TEST_WS,
        )
        .id()
    }

    async fn cancel_row_exists(table: &str, id: &str) -> bool {
        !crate::session::store()
            .conn
            .query(
                &format!("SELECT id FROM {table} WHERE id = ?1"),
                crate::db::params![id.to_string()],
            )
            .await
            .unwrap()
            .is_empty()
    }

    /// Run the tool as the loop does, caller id included: address and ownership derive from it.
    async fn run_as_caller(
        tool: &AnalyzeTool,
        ws: &Workspace,
        user: &str,
        caller_id: &str,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        crate::agent::CURRENT_TOOL_USER_NAME
            .scope(user.to_string(), async {
                crate::agent::CURRENT_TOOL_CHANNEL
                    .scope("gui".to_string(), async {
                        crate::agent::CURRENT_TOOL_AGENT_ID
                            .scope(Some(caller_id.to_string()), async {
                                tool.execute(ws, args, false).await
                            })
                            .await
                    })
                    .await
            })
            .await
    }

    async fn run_as_cancel_test_caller(
        tool: &AnalyzeTool,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        run_as_caller(tool, ws, CANCEL_TEST_USER, &cancel_test_caller_id(), args).await
    }

    /// The cancel the tool used to dispatch, called directly: ending a round is the `agents` tool's
    /// `stop` now, but the cancellation module still answers by the calling session's id.
    async fn cancel_as(
        caller_id: &str,
        job_id: &str,
    ) -> anyhow::Result<Option<crate::cancel::CancelOutcome>> {
        crate::cancel::cancel_round(job_id, caller_id).await
    }

    #[derive(Clone, Default)]
    struct LevelRecorder {
        levels: std::sync::Arc<std::sync::Mutex<Vec<tracing::Level>>>,
    }

    impl LevelRecorder {
        fn levels(&self) -> Vec<tracing::Level> {
            self.levels.lock().unwrap_poison().clone()
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for LevelRecorder {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            self.levels
                .lock()
                .unwrap_poison()
                .push(*event.metadata().level());
        }
    }

    /// A cancel stops a parked quick round: its `jobs` row and queued result go, nothing is
    /// delivered, the analysts' session records survive, and a start does not re-arm it.
    ///
    /// `current_thread` on purpose: the WARN/ERROR capture is thread-scoped.
    #[tokio::test(flavor = "current_thread")]
    #[serial_test::serial(provider, drain, recover_from_restart)]
    async fn cancel_stops_a_running_round_and_delivers_nothing() {
        // The leader is gated, so followers start on the stagger's bound. A tenth of a second keeps
        // that ordering without paying the production eight; the override is process-global, safe
        // only because the stagger-dependent checks share this check's `provider` and `drain` keys.
        let _stagger = crate::util::test::stagger_wait(std::time::Duration::from_millis(100));
        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
        let provider = Arc::new(GatedProvider {
            calls: std::sync::Mutex::new(Vec::new()),
            open: gate_rx,
        });
        let _provider_guard = install_fake_provider(provider.clone());
        let caller_id = cancel_test_caller_id();
        let mut rx = crate::agent::message_router::register_agent(&caller_id);
        let caller = crate::workspace::test_ws_named("/tmp/test_ws_analyze_cancel", CANCEL_TEST_WS);
        let tool = AnalyzeTool::guest();

        let ack = run_as_cancel_test_caller(&tool, &caller, json!({ "message": "what changed" }))
            .await
            .expect("dispatch acked");
        let job_id = ack
            .split("job ")
            .nth(1)
            .and_then(|rest| rest.split(')').next())
            .expect("the ack names the job id")
            .to_string();
        assert!(ack.contains(&job_id), "{ack}");

        let (kind, _exec_dir) = round_row(&job_id).await;
        assert_eq!(kind, "analyze", "a quick round is an analyze job");
        let conn = &crate::session::store().conn;
        let roster: Vec<String> = conn
            .query(
                "SELECT agent_id FROM agents WHERE job_id = ?1",
                crate::db::params![job_id.clone()],
            )
            .await
            .unwrap()
            .iter()
            .map(|r| r.get::<String>(0).unwrap())
            .collect();
        assert!(!roster.is_empty(), "the round has an analyst roster");

        // The round is live only once every analyst has reached the gate: the cancel below must
        // meet a running round, not the unwind of one that failed before its first call.
        let parked_by = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while provider.calls.lock().unwrap_poison().len() < PARALLEL_ANALYST_COUNT {
            assert!(
                std::time::Instant::now() < parked_by,
                "the round never reached its analysts"
            );
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        let _call_card = crate::agent::registry::NON_AGENT_CALLS.register(
            "consolidate",
            CANCEL_TEST_WS,
            Some(crate::work_unit::WorkUnit::analyze_round(
                job_id.clone(),
                "",
            )),
            false,
        );

        let recorder = LevelRecorder::default();
        let outcome = {
            use tracing_subscriber::layer::SubscriberExt as _;
            let _capture = tracing::subscriber::set_default(
                tracing_subscriber::registry().with(recorder.clone()),
            );
            cancel_as(&cancel_test_caller_id(), &job_id)
                .await
                .expect("the cancel is answered")
        };
        assert_eq!(outcome, Some(CancelOutcome::Signalled));
        // The cancel leaves no complaint behind: nothing it emits is a WARN or ERROR. `tracing`
        // orders levels by VERBOSITY, so "above WARN" means quieter. The capture must have seen the
        // path's own INFO record — an empty capture could only make the assertion pass vacuously.
        assert!(
            recorder.levels().contains(&tracing::Level::INFO),
            "the capture must observe the cancel's own record: {:?}",
            recorder.levels()
        );
        assert!(
            recorder
                .levels()
                .iter()
                .all(|level| *level > tracing::Level::WARN),
            "the cancel must leave no complaint behind: {:?}",
            recorder.levels()
        );

        assert!(
            !cancel_row_exists("jobs", &job_id).await,
            "the cancelled round's jobs row must be gone"
        );
        assert!(
            !cancel_row_exists("pending_jobs", &job_id).await,
            "the cancelled round must leave no queued result"
        );
        assert!(
            crate::stop::cancelled(&job_id),
            "the fired signal must be observable while the round unwinds"
        );
        assert!(
            !crate::agent::registry::NON_AGENT_CALLS
                .list()
                .iter()
                .any(|card| card.work
                    == Some(crate::work_unit::WorkUnit::analyze_round(
                        job_id.clone(),
                        "",
                    ))),
            "the cancelled round must stop being shown as running work"
        );

        // A repeat cancel answers by whether the round's invocation is still registered: while it
        // unwinds the id answers as stopped again, once it exits it names nothing.
        let outcome = cancel_as(&cancel_test_caller_id(), &job_id)
            .await
            .expect("the repeat cancel is answered");
        assert!(
            matches!(outcome, Some(CancelOutcome::Signalled) | None),
            "{outcome:?}"
        );

        gate_tx.send(true).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while crate::stop::is_registered(&job_id) {
            assert!(
                std::time::Instant::now() < deadline,
                "the cancelled round never unwound after its gate opened"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            !cancel_row_exists("jobs", &job_id).await,
            "the unwound round must not resurrect its jobs row"
        );
        assert!(
            !cancel_row_exists("pending_jobs", &job_id).await,
            "the unwound round must not deliver a result"
        );
        assert!(
            rx.try_recv().is_err(),
            "a cancelled round must deliver nothing to the caller"
        );

        for agent_id in &roster {
            assert_eq!(
                conn.query(
                    "SELECT agent_id FROM session_metadata WHERE agent_id = ?1",
                    crate::db::params![agent_id.clone()],
                )
                .await
                .unwrap()
                .len(),
                1,
                "the analyst {agent_id}'s session record must survive the cancel"
            );
        }

        let resumable = crate::jobs::recover_from_restart().await.unwrap();
        assert!(
            !resumable.iter().any(|job| matches!(
                job,
                crate::jobs::ResumableJob::Analyze { job_id: id, .. } if id == &job_id
            )),
            "a cancelled round must not be re-armed by a start"
        );
        assert!(
            rx.try_recv().is_err(),
            "the pending replay must deliver nothing for the cancelled round"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain, recover_from_restart)]
    async fn cancel_discards_a_produced_result_and_survives_a_restart() {
        crate::util::test::init_management_test_stores().await;
        let caller_id = cancel_test_caller_id();
        let mut rx = crate::agent::message_router::register_agent(&caller_id);
        let caller =
            crate::workspace::test_ws_named("/tmp/test_ws_analyze_cancel_discard", CANCEL_TEST_WS);
        let job_id = "analyze_cancel_discard_job";

        seed_round_row(
            &caller,
            job_id,
            CANCEL_TEST_USER,
            Role::Assistant,
            None,
            &crate::jobs::SpawnChild::Analyze,
        )
        .await;
        crate::jobs::complete_durable_job(
            job_id,
            format!("<analyze-tool-result>\n\nJob: {job_id}\n\nfindings"),
            crate::agent::message_router::MessageKind::AnalyzeToolResult,
            crate::Role::Assistant,
            CANCEL_TEST_USER,
            "gui",
            &caller.name,
            None,
            Some(caller_id.as_str()),
        )
        .await;
        assert!(
            cancel_row_exists("pending_jobs", job_id).await,
            "the produced result waits in pending_jobs"
        );

        let outcome = cancel_as(&caller_id, job_id)
            .await
            .expect("the cancel is answered");
        assert_eq!(outcome, Some(CancelOutcome::Swept));
        assert!(
            !cancel_row_exists("pending_jobs", job_id).await,
            "the discarded result's queued row is gone"
        );
        assert!(
            rx.try_recv().is_err(),
            "a discarded result must not be delivered"
        );

        crate::jobs::recover_from_restart().await.unwrap();
        assert!(
            !cancel_row_exists("pending_jobs", job_id).await,
            "the discard must survive a restart's pending replay"
        );
        assert!(
            rx.try_recv().is_err(),
            "the pending replay of a discarded result delivers nothing"
        );

        let outcome = cancel_as(&caller_id, job_id)
            .await
            .expect("the second cancel is answered");
        assert_eq!(outcome, None);
    }

    async fn seed_round_row(
        ws: &Workspace,
        job_id: &str,
        user: &str,
        role: Role,
        launch: Option<&crate::Launch>,
        child: &crate::jobs::SpawnChild,
    ) {
        let target = crate::jobs::target_agent_id(launch, user, role.as_str(), &ws.name);
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            job_id,
            "question?",
            &ws.name,
            user,
            "gui",
            role,
            &[],
            child,
            crate::jobs::Dispatch {
                target: Some(&target),
                launch_id: launch.and_then(|launch| launch.id.as_deref()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain, recover_from_restart)]
    async fn the_acknowledgement_records_the_stage_session_as_the_results_address() {
        crate::util::test::init_management_test_stores().await;
        let _provider = crate::util::test::refusing_provider();
        let ws = test_ws("/tmp/test_ws_analyze_ack_target");
        let stage = "ticket_ack_target_engineer";
        // The Engineer holds `agents` with `stop`, so the ack names that door.
        let ack = crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(
                Some(stage.to_string()),
                AnalyzeTool::engineer().execute(&ws, json!({"message": "what breaks?"}), true),
            )
            .await
            .expect("the acknowledgement");
        assert!(ack.starts_with("Analysis dispatched (job "), "{ack}");
        assert!(
            ack.contains("`stop`"),
            "the ack points at `agents` `stop` for ending the round: {ack}"
        );
        let job_id = ack["Analysis dispatched (job ".len()..]
            .split(')')
            .next()
            .expect("the ack carries the round's id");
        let target: Option<String> = crate::session::store()
            .conn
            .query(
                "SELECT target_agent_id FROM jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .expect("read the round's row")
            .first()
            .and_then(|row| row.get::<Option<String>>(0).ok())
            .flatten();
        assert_eq!(
            target.as_deref(),
            Some(stage),
            "the acknowledged round is addressed to the session that dispatched it"
        );
        for _ in 0..200 {
            if !crate::util::test::job_row_exists(job_id).await {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        assert!(
            !crate::util::test::job_row_exists(job_id).await,
            "the round settled on its own"
        );
    }

    /// Ownership is the calling SESSION, via the crate's ONE delivery-address derivation
    /// ([`crate::jobs::target_agent_id`]).
    #[tokio::test]
    #[serial_test::serial(drain, recover_from_restart)]
    async fn the_dispatchers_session_cancels_its_round_whatever_its_address_shape() {
        crate::util::test::init_management_test_stores().await;
        let ws = test_ws("/tmp/test_ws_analyze_cancel_addresses");

        let manager_job = "analyze_cancel_manager_job";
        seed_round_row(
            &ws,
            manager_job,
            "asking-user",
            Role::Manager,
            None,
            &crate::jobs::SpawnChild::Analyze,
        )
        .await;
        let outcome = cancel_as(
            &crate::address::AgentAddress::manager(&ws.name).id(),
            manager_job,
        )
        .await
        .expect("the cancel is answered");
        assert_eq!(outcome, Some(CancelOutcome::Signalled));
        assert!(
            !cancel_row_exists("jobs", manager_job).await,
            "the manager's own round is stopped"
        );

        let branch_job = "analyze_cancel_custom_job";
        let branch = "role_audit:1";
        let launch = crate::Launch {
            id: None,
            role: Role::Custom,
            name: "audit".to_string(),
            identifier: Some("1".to_string()),
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: branch.to_string(),
            reply_to: None,
            chain: None,
            extract: None,
            workspace_name: ws.name.clone(),
            user_name: "branch-user".to_string(),
            channel: "gui".to_string(),
            suppressed: false,
        };
        seed_round_row(
            &ws,
            branch_job,
            "branch-user",
            Role::Custom,
            Some(&launch),
            &crate::jobs::SpawnChild::Analyze,
        )
        .await;
        let row = crate::session::store()
            .conn
            .query(
                "SELECT launch_id FROM jobs WHERE id = ?1",
                crate::db::params![branch_job],
            )
            .await
            .unwrap();
        assert!(
            row[0].get::<Option<String>>(0).unwrap().is_none(),
            "an internal round does not create a launch record"
        );
        assert!(
            crate::launch_record::get(&crate::session::store().conn, branch_job)
                .await
                .unwrap()
                .is_none(),
            "no launch row is persisted for the staffed stage's round"
        );
        let outcome = cancel_as(branch, branch_job)
            .await
            .expect("the cancel is answered");
        assert_eq!(outcome, Some(CancelOutcome::Signalled));
        assert!(
            !cancel_row_exists("jobs", branch_job).await,
            "the branch's own round is stopped"
        );
    }

    #[tokio::test]
    #[serial_test::serial(drain, recover_from_restart)]
    async fn a_cancel_releases_a_placed_rounds_workspace_index() {
        crate::util::test::init_management_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        let place_path =
            crate::util::strip_verbatim_prefix(&std::fs::canonicalize(dir.path()).unwrap())
                .to_str()
                .unwrap()
                .to_string();
        let place = crate::tools::delegation::workspace_at_dir(&place_path)
            .await
            .unwrap();
        crate::workspace_index::get_or_init_engine(&place.name, std::path::Path::new(&place.path))
            .unwrap();
        assert!(
            crate::workspace_index::get_engine_by_name(&place.name).is_some(),
            "the placed round's engine must be registered before the cancel"
        );
        let job_id = "analyze_cancel_place_release_job";
        let caller_id = cancel_test_caller_id();
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            job_id,
            "analyze task",
            CANCEL_TEST_WS,
            CANCEL_TEST_USER,
            "gui",
            Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                target: Some(&caller_id),
                exec_dir: Some(&place_path),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        dir.close().unwrap();
        assert!(
            !std::path::Path::new(&place_path).exists(),
            "the fixture's directory must be gone before the cancel"
        );

        let outcome = cancel_as(&caller_id, job_id)
            .await
            .expect("the cancel is answered");
        assert_eq!(outcome, Some(CancelOutcome::Signalled));
        assert!(
            crate::workspace_index::get_engine_by_name(&place.name).is_none(),
            "a cancelled round must not leave its picker/watcher held for a resume that cannot happen"
        );
        assert!(!cancel_row_exists("jobs", job_id).await);
    }

    /// A cancel landing AFTER a phase's entry gate stops that phase's own model calls instead of
    /// letting the retry loop re-ask.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_cancelled_round_asks_no_further_model_call() {
        async fn wait_for_calls(provider: &GatedProvider, expected: usize) {
            let mut waited = 0;
            while provider.calls.lock().unwrap_poison().len() < expected {
                assert!(waited < 400, "the provider never recorded {expected} calls");
                waited += 1;
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        }

        /// A retry loop ignoring the signal would re-ask at once; a settle window catches it.
        async fn assert_no_further_calls(provider: &GatedProvider, expected: usize) {
            for _ in 0..20 {
                assert_eq!(
                    provider.calls.lock().unwrap_poison().len(),
                    expected,
                    "no further attempt may be asked after the cancel"
                );
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
        }

        crate::util::test::init_management_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let (gate_tx, gate_rx) = tokio::sync::watch::channel(false);
        let provider = Arc::new(GatedProvider {
            calls: std::sync::Mutex::new(Vec::new()),
            open: gate_rx,
        });
        let _provider_guard = install_fake_provider(provider.clone() as Arc<dyn crate::Provider>);
        let ws = test_ws("/tmp/test_ws_analyze_cancel_no_further_call");
        let round = "analyze_cancel_no_further_call";
        let _cancel_guard = crate::stop::register(round);

        let runs = vec![
            test_analyst_run(&ws, Some("report one")),
            test_analyst_run(&ws, Some("report two")),
        ];
        let (result, ()) = tokio::join!(
            consolidate_analyst_runs(
                &ws,
                "test question",
                runs,
                std::time::Instant::now() + Duration::from_mins(1),
                round,
            ),
            async {
                wait_for_calls(&provider, 2).await;
                crate::stop::fire(round);
                gate_tx.send(true).unwrap();
            },
        );
        assert!(
            result
                .expect("a cancelled round is not a failure")
                .is_none(),
            "a cancelled round produces no text"
        );
        assert_no_further_calls(&provider, 2).await;

        // Part 2 — consolidation: the grouping call is in flight when the cancel lands, so no
        // repair round may start.
        let round2 = "analyze_cancel_no_further_call_consolidate";
        let _cancel_guard2 = crate::stop::register(round2);
        gate_tx.send(false).unwrap();
        let (result, ()) = tokio::join!(
            consolidate_findings(
                &ws,
                "test question",
                agreed_outcomes("report one", "report two"),
                round2,
                std::time::Instant::now() + Duration::from_mins(1),
            ),
            async {
                wait_for_calls(&provider, 3).await;
                crate::stop::fire(round2);
                gate_tx.send(true).unwrap();
            },
        );
        assert!(
            result
                .expect("a cancelled round is not a failure")
                .is_none(),
            "a cancelled round starts no grouping call"
        );
        assert_no_further_calls(&provider, 3).await;
    }

    /// The action refuses everything that is not the caller's own live quick round — an unknown id,
    /// a `deep` investigation, a queued report, another session's round — and leaves each alone.
    #[tokio::test]
    #[serial_test::serial(provider, drain, recover_from_restart)]
    async fn a_cancel_refuses_everything_that_is_not_the_callers_live_quick_round() {
        crate::util::test::init_management_test_stores().await;
        let conn = &crate::session::store().conn;
        let caller_id = cancel_sibling_caller_id();
        let _rx = crate::agent::message_router::register_agent(&caller_id);
        let caller = crate::workspace::test_ws_named(
            "/tmp/test_ws_analyze_cancel_refuse",
            CANCEL_SIBLING_WS,
        );

        let outcome = cancel_as(&caller_id, "no_such_cancel_round")
            .await
            .expect("an unknown id is answered");
        assert_eq!(outcome, None);
        assert!(
            !crate::stop::cancelled("no_such_cancel_round"),
            "a refused cancel must not fire a signal"
        );

        crate::jobs::spawn_job(
            conn,
            "deep_cancel_round",
            "deep question",
            &caller.name,
            CANCEL_SIBLING_USER,
            "gui",
            crate::Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Research,
            crate::jobs::Dispatch::default(),
        )
        .await
        .unwrap();
        let outcome = cancel_as(&caller_id, "deep_cancel_round")
            .await
            .expect("a deep round is answered");
        assert_eq!(outcome, None);
        assert!(
            !crate::stop::cancelled("deep_cancel_round"),
            "a refused cancel must not fire a signal"
        );
        assert!(
            cancel_row_exists("jobs", "deep_cancel_round").await,
            "a refused deep round is left in place"
        );

        crate::jobs::spawn_job(
            conn,
            "someone_elses_analyze",
            "their question",
            "mahbot",
            "someone-else",
            "gui",
            crate::Role::Engineer,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch::default(),
        )
        .await
        .unwrap();
        let outcome = cancel_as(&caller_id, "someone_elses_analyze")
            .await
            .expect("another session's round is answered");
        assert_eq!(outcome, None);
        assert!(
            !crate::stop::cancelled("someone_elses_analyze"),
            "a refused cancel must not fire a signal"
        );
        assert!(
            cancel_row_exists("jobs", "someone_elses_analyze").await,
            "another session's round is left in place"
        );

        for (job_id, kind) in [
            (
                "cancel_refuses_deep_report",
                crate::agent::message_router::MessageKind::ResearchResult,
            ),
            (
                "cancel_refuses_worker_report",
                crate::agent::message_router::MessageKind::ImplementResult,
            ),
        ] {
            let child = if kind == crate::agent::message_router::MessageKind::ResearchResult {
                crate::jobs::SpawnChild::Research
            } else {
                crate::jobs::SpawnChild::Analyze
            };
            seed_round_row(
                &caller,
                job_id,
                CANCEL_SIBLING_USER,
                Role::Assistant,
                None,
                &child,
            )
            .await;
            crate::jobs::complete_durable_job(
                job_id,
                format!("<report>\n\nJob: {job_id}\n\nreport"),
                kind,
                crate::Role::Assistant,
                CANCEL_SIBLING_USER,
                "gui",
                &caller.name,
                None,
                Some(caller_id.as_str()),
            )
            .await;
            let outcome = cancel_as(&caller_id, job_id)
                .await
                .expect("other queued work is answered");
            assert_eq!(outcome, None);
            assert!(
                !crate::stop::cancelled(job_id),
                "a refused cancel must not fire a signal"
            );
            assert!(
                cancel_row_exists("pending_jobs", job_id).await,
                "{kind:?} queued for the caller must survive"
            );
        }

        // The caller's own live quick round: a live round holds its cancel-signal entry, so
        // register one as a dispatch would. The first cancel fires the signal and deletes the row.
        crate::jobs::spawn_job(
            conn,
            "mine_cancel_round",
            "my question",
            &caller.name,
            CANCEL_SIBLING_USER,
            "gui",
            crate::Role::Assistant,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                target: Some(&caller_id),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        let mine_round = crate::stop::register("mine_cancel_round");
        let outcome = cancel_as(&caller_id, "mine_cancel_round")
            .await
            .expect("the caller's own round is answered");
        assert_eq!(outcome, Some(CancelOutcome::Signalled));
        assert!(
            !cancel_row_exists("jobs", "mine_cancel_round").await,
            "the caller's own cancelled round is deleted"
        );
        assert!(
            crate::stop::cancelled("mine_cancel_round"),
            "the caller's own live round has its signal fired"
        );
        drop(mine_round);

        let outcome = cancel_as(&caller_id, "mine_cancel_round")
            .await
            .expect("the second cancel is answered");
        assert_eq!(outcome, None);

        for report in ["cancel_refuses_deep_report", "cancel_refuses_worker_report"] {
            crate::jobs::delete_pending_job(conn, report).await.unwrap();
        }
        for launched in ["deep_cancel_round", "someone_elses_analyze"] {
            crate::jobs::terminalize_job(conn, launched).await.unwrap();
        }
    }

    /// Seed a caller-owned job with one roster slot. `outcome` `Some` marks it Done with that
    /// stored outcome (reconstructable); `None` leaves it launched.
    async fn seed_analyze_job(ws: &Workspace, job_id: &str, pin: &str, outcome: Option<&str>) {
        let conn = &crate::session::store().conn;
        let analyst_id = format!("{job_id}_analyst");
        crate::jobs::spawn_job(
            conn,
            job_id,
            "analyze task",
            &ws.name,
            "caller-user",
            "telegram",
            crate::Role::Engineer,
            &[crate::jobs::NewAgent {
                agent_id: analyst_id.clone(),
                kind: crate::jobs::AgentKind::Analyst,
                idx: Some(0),
                task: "analyze task".to_string(),
            }],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch {
                dispatcher: Some(pin),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        if let Some(outcome) = outcome {
            crate::jobs::write_agent_outcome(
                conn,
                job_id,
                &analyst_id,
                crate::outcome::Outcome::Done,
                Some(outcome),
            )
            .await
            .unwrap();
        }
    }

    /// The resume-completion path resumes an all-Done roster: the Done slot is reconstructed (zero
    /// LLM calls), the result settles after the frame, and the job is terminalized. Joins the
    /// `provider` serial group: the seam swaps the process-global provider.
    #[tokio::test]
    #[serial_test::serial(provider, drain)] // serializes the process-global fake provider (providers::PROVIDER) + shutdown drain flag
    async fn resume_hook_completion_resumes_durable_analyze() {
        let fake = std::sync::Arc::new(FakeProvider::new());
        let _seam = crate::util::test::install_retry_seam_dyn(fake.clone());
        crate::util::test::init_management_test_stores().await;
        let ws = test_ws("/tmp/test_ws_analyze_resume_hook");
        let pin = "sync_analyze_resume_pin";
        let conn = &crate::session::store().conn;
        let job_id = "sync_analyze_resume_job";

        crate::util::test::seed_session_row(conn, pin, "user", "analyze task").await;
        let frame = crate::providers::reasoning::assistant_replay_payload(
            Some(""),
            &[crate::ToolCall {
                id: "call_analyze_f".to_string(),
                name: "analyze".to_string(),
                arguments: json!({"message": "analyze task"}),
            }],
            None,
        )
        .to_string();
        crate::util::test::seed_session_row(conn, pin, "assistant", &frame).await;
        seed_analyze_job(&ws, job_id, pin, Some("RESULT_ONE")).await;

        let mut session = crate::session::Session::default();
        session.init(pin).await.unwrap();
        let pending = session
            .pending_tool_frame()
            .expect("dangling analyze call")
            .calls;
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "call_analyze_f");

        let outcome = crate::tools::resume_analyze_sync_core(&ws, job_id)
            .await
            .unwrap();
        let crate::tools::SyncOutcome::Terminal(_, _, result) = outcome else {
            panic!("expected a terminal resume outcome");
        };
        let text = result.expect("resumed analyze result");
        assert_eq!(text, "RESULT_ONE");
        crate::jobs::terminalize_job(conn, job_id).await.unwrap();

        session
            .settle_tool_results(pin, &[("call_analyze_f".to_string(), text.clone())], &[])
            .await
            .unwrap();

        assert!(
            fake.request_fingerprints.lock().unwrap().is_empty(),
            "resume of an all-Done roster must not call the model"
        );

        let jobs = conn
            .query(
                "SELECT id FROM jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert!(jobs.is_empty(), "resumed job must be terminalized");

        let rows = conn
            .query(
                "SELECT id, role, content FROM sessions WHERE agent_id = ?1 ORDER BY id",
                crate::db::params![pin],
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].get::<String>(1).unwrap(), "assistant");
        assert_eq!(rows[2].get::<String>(1).unwrap(), "tool");
        let tool_content = rows[2].get::<String>(2).unwrap();
        let payload: crate::ToolResultPayload = serde_json::from_str(&tool_content).unwrap();
        assert_eq!(payload.tool_call_id, "call_analyze_f");
        assert_eq!(payload.content, "RESULT_ONE");
        let pending_jobs = conn
            .query(
                "SELECT id FROM pending_jobs WHERE id = ?1",
                crate::db::params![job_id],
            )
            .await
            .unwrap();
        assert!(pending_jobs.is_empty(), "no envelope pending after resume");
    }
}
