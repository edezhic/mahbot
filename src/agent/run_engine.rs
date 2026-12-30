//! The run engine: a `run` conversation's code body (a quick analyze round or a deep research run).
//!
//! A run is one top-level row (`work.analysis` = `quick` / `deep`) whose sub-agents are child rows
//! (`parent` = the run row, `step` = the sub-agent index, `sender` = the run conversation) placed
//! into `run-agent` conversations. The engine places the slots, joins their outcomes, retries a
//! failed slot up to three rows, and completes the run row with the consolidated report. A research
//! cleanup row is placed in the same transaction as the run's completion.

use std::fmt::Write as _;
use std::time::Duration;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::VerificationVerdict;
use crate::agent_messages::{
    self, AgentMessage, FailureDetails, MAX_ROW_RETRIES, MAX_SLOT_ROWS, NewMessage, Status,
};
use crate::conversations::{self, Conversation, Kind, NewConversation};
use crate::db::params;
use crate::retry::FailureClass;
use crate::util::json::{parse_fenced_json, try_repair_json};

/// How many analyst slots a quick analyze round places.
const QUICK_SLOTS: usize = 2;
/// The `work` key of the quick analyze checkpoint.
const QUICK_WORK_KEY: &str = "quick";

/// One sub-agent slot of a run stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ResearchSlot {
    pub(crate) step: i64,
    pub(crate) role: String,
    pub(crate) task: String,
    /// The row's `work`: its extraction schema and guidance, when the answer is turned into JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) work: Option<Value>,
    /// A per-slot workspace override (e.g. the run folder for the prototyping worker).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) workspace: Option<String>,
}

/// What one engine tick produced.
pub(crate) enum Outcome {
    Pending,
    Done(String),
    Failed(String),
    Stopped,
}

/// What a slot join produced.
pub(crate) enum SlotOutcome {
    Pending,
    Done {
        answer: String,
        conversation: String,
    },
    Failed,
    Stopped,
}

/// Run the run conversation's code body.
#[expect(clippy::similar_names)]
pub(crate) async fn run(conv: &Conversation) {
    loop {
        let conn = &crate::session::store().conn;
        let Ok(Some(row)) = agent_messages::top_level_row(conn, &conv.id).await else {
            return;
        };
        // Pause: a deep research run waits unless its caller role is manager; an analyze round
        // never stops.
        let pause = agent_messages::pause_blocks(conv).await;
        match agent_messages::code_step(conv, &row, pause).await {
            agent_messages::CodeStep::Proceed => {}
            // The stop path already stopped the run's children and placed its cleanup.
            agent_messages::CodeStep::Stopped | agent_messages::CodeStep::Exit => return,
            // The row was stopped or settled concurrently — re-read it instead of placing slots
            // from a stale row.
            agent_messages::CodeStep::ReRead => continue,
        }
        let analysis = agent_messages::work_analysis(&row.work).unwrap_or("quick");
        let outcome = if analysis == "deep" {
            crate::agent::research::run_deep(conv, &row).await
        } else {
            run_quick(conv, &row).await
        };
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(e) => {
                // A DB error leaves the row `running` for the sweep to retry instead of failing
                // the run permanently.
                tracing::warn!(
                    row = row.id,
                    error = %e,
                    "Run engine: could not read or place the run's slots or save its checkpoint"
                );
                return;
            }
        };
        match outcome {
            Outcome::Pending => {
                if !crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_millis(500)).await {
                    // A forced cut leaves the row `running` for the sweep; a graceful drain
                    // requeues it without spending an attempt.
                    agent_messages::code_handover(&conv.id, row.id, false).await;
                    return;
                }
            }
            Outcome::Done(answer) => {
                finish_run(&row, Status::Done, Some(&answer), None).await;
                return;
            }
            Outcome::Failed(reason) => {
                finish_run(&row, Status::Failed, None, Some(&reason)).await;
                return;
            }
            Outcome::Stopped => {
                finish_run(&row, Status::Stopped, None, Some("the run was stopped")).await;
                return;
            }
        }
    }
}

/// Complete the run row; a failure is logged and leaves the row for the sweep.
async fn finish_run(
    row: &AgentMessage,
    status: Status,
    answer: Option<&str>,
    reason: Option<&str>,
) {
    if let Err(e) = agent_messages::finish_run_row(row, status, answer, reason).await {
        tracing::warn!(
            row = row.id,
            status = status.as_str(),
            error = %e,
            "Run engine: could not settle the run row"
        );
    }
}

/// How many disputed-group verification analysts a quick round may dispatch at once.
const QUICK_VERIFY_MAX_ANALYSTS: usize = 4;

/// One quick-analyze analyst slot plus its settled answer, extraction outcome and failure reason.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct QuickAnalyst {
    slot: ResearchSlot,
    #[serde(default)]
    answer: Option<String>,
    #[serde(default)]
    conversation: Option<String>,
    #[serde(default)]
    failure: Option<String>,
    #[serde(default)]
    extracted: bool,
    #[serde(default)]
    findings: Option<FindingsDoc>,
    /// Extraction retries spent on a transient failure.
    #[serde(default)]
    extract_retries: u32,
}

impl QuickAnalyst {
    fn answered(&self) -> Option<&str> {
        self.answer
            .as_deref()
            .filter(|text| !text.trim().is_empty())
    }
}

/// One annotation-only verifier of a disputed group.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct QuickVerifier {
    slot: ResearchSlot,
    claim: String,
}

/// The quick-analyze run's checkpoint, stored in `work.quick`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct QuickState {
    /// `analysts`, `consolidate` or `verify`.
    stage: String,
    #[serde(default)]
    next_step: i64,
    #[serde(default)]
    analysts: Vec<QuickAnalyst>,
    /// The consolidated answer body, once synthesis ran.
    #[serde(default)]
    consolidated: Option<String>,
    #[serde(default)]
    verifiers: Vec<QuickVerifier>,
}

impl QuickState {
    fn new(question: &str) -> Self {
        let analysts: Vec<QuickAnalyst> = quick_slots(question)
            .into_iter()
            .map(|slot| QuickAnalyst {
                slot,
                answer: None,
                conversation: None,
                failure: None,
                extracted: false,
                findings: None,
                extract_retries: 0,
            })
            .collect();
        let next_step = i64::try_from(analysts.len()).unwrap_or(0);
        Self {
            stage: "analysts".to_string(),
            next_step,
            analysts,
            consolidated: None,
            verifiers: Vec::new(),
        }
    }

    #[expect(clippy::ref_option)]
    fn from_work(work: &Option<Value>) -> Option<Self> {
        let value = work.as_ref()?.get(QUICK_WORK_KEY)?.clone();
        let state: Self = serde_json::from_value(value).ok()?;
        match state.stage.as_str() {
            "analysts" | "consolidate" => Some(state),
            "verify" if state.consolidated.is_some() => Some(state),
            _ => None,
        }
    }
}

/// The quick-analyze slots: the question and one dealt analysis angle, answered directly.
fn quick_slots(text: &str) -> Vec<ResearchSlot> {
    let angles = crate::prompt::load_prompt_sections("analyze/angles.md");
    let count = QUICK_SLOTS.min(angles.len().max(1));
    let template = crate::prompt::load_prompt("analyze/quick.md");
    let count_str = count.to_string();
    let base = crate::prompt::substitute(
        &template,
        &[("{{question}}", text), ("{{count}}", &count_str)],
    );
    (0..count)
        .map(|k| {
            let assigned = crate::prompt::deal_sections(&angles, count, k);
            let task = if assigned.is_empty() {
                base.clone()
            } else {
                format!("{base}\n\n{assigned}")
            };
            ResearchSlot {
                step: i64::try_from(k).unwrap_or(0),
                role: "analyst".to_string(),
                task,
                work: None,
                workspace: None,
            }
        })
        .collect()
}

/// Merge a checkpoint into a row's `work` JSON under `key` (preserving sibling keys).
fn checkpoint_work<T: Serialize>(
    base: Option<&Value>,
    key: &str,
    state: &T,
) -> anyhow::Result<Value> {
    let mut work = base.cloned().unwrap_or_else(|| json!({}));
    let object = work
        .as_object_mut()
        .context("the run work must be a JSON object")?;
    object.insert(
        key.to_string(),
        serde_json::to_value(state).context("serialize the checkpoint")?,
    );
    Ok(work)
}

/// Persist a run checkpoint in the row's `work` JSON in one transaction.
pub(crate) async fn save_checkpoint<T: Serialize>(
    row_id: i64,
    base: Option<&Value>,
    key: &str,
    state: &T,
) -> anyhow::Result<()> {
    let conn = &crate::session::store().conn;
    let work = checkpoint_work(base, key, state)?;
    let serialized = serde_json::to_string(&work).context("serialize the work")?;
    crate::db::write_tx(conn, move |tx| {
        let serialized = serialized.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE messages SET work = ?1, updated_at = ?2 WHERE id = ?3",
                params![serialized.as_str(), crate::db::now().as_str(), row_id],
            )
            .await?;
            crate::agent_messages::touch_addressee_tx(tx, row_id).await?;
            Ok::<(), anyhow::Error>(())
        })
    })
    .await
    .context("save the run checkpoint")?;
    Ok(())
}

/// Run one tick of a quick analyze round.
async fn run_quick(conv: &Conversation, row: &AgentMessage) -> anyhow::Result<Outcome> {
    let mut state = QuickState::from_work(&row.work).unwrap_or_else(|| QuickState::new(&row.text));
    if state.analysts.is_empty() {
        state = QuickState::new(&row.text);
    }
    match state.stage.as_str() {
        "consolidate" => run_quick_consolidate(conv, row, &mut state).await,
        "verify" => run_quick_verify(conv, row, &mut state).await,
        _ => run_quick_analysts(conv, row, &mut state).await,
    }
}

/// Join the analyst slots; a failed slot does not end the run while another analyst answered.
async fn run_quick_analysts(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut QuickState,
) -> anyhow::Result<Outcome> {
    let mut pending = false;
    let mut changed = false;
    for i in 0..state.analysts.len() {
        if state.analysts[i].answer.is_some() || state.analysts[i].failure.is_some() {
            continue;
        }
        let slot = state.analysts[i].slot.clone();
        match join_slot(row, conv, &slot).await? {
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Done {
                answer,
                conversation,
            } => {
                state.analysts[i].answer = Some(answer);
                state.analysts[i].conversation = Some(conversation);
                changed = true;
            }
            SlotOutcome::Failed => {
                state.analysts[i].failure = Some(format!(
                    "analyst slot {} failed after {MAX_SLOT_ROWS} attempts",
                    i + 1
                ));
                changed = true;
            }
        }
    }
    if changed {
        save_checkpoint(row.id, row.work.as_ref(), QUICK_WORK_KEY, state).await?;
    }
    if pending {
        return Ok(Outcome::Pending);
    }
    let answers: Vec<&str> = state
        .analysts
        .iter()
        .filter_map(QuickAnalyst::answered)
        .collect();
    match answers.as_slice() {
        [] => Ok(Outcome::Failed(
            "the analysts returned no answer".to_string(),
        )),
        [answer] => Ok(Outcome::Done((*answer).to_string())),
        _ => {
            state.stage = "consolidate".to_string();
            save_checkpoint(row.id, row.work.as_ref(), QUICK_WORK_KEY, state).await?;
            run_quick_consolidate(conv, row, state).await
        }
    }
}

/// One quick-analysis consolidation outcome: a final answer, or a grouped answer plus the
/// disputed-group verifiers still to dispatch.
enum QuickConsolidation {
    Answer(String),
    Verify {
        base: String,
        targets: Vec<QuickVerificationTarget>,
    },
}

struct QuickVerificationTarget {
    claim: String,
    task: String,
}

/// Extract every answered analyst's claims (retrying a transient extraction failure up to
/// [`MAX_ROW_RETRIES`] times, falling back to the raw answer when it persists or is not
/// transient), then consolidate the findings through the shared grouping core.
async fn run_quick_consolidate(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut QuickState,
) -> anyhow::Result<Outcome> {
    let ws_name = if conv.workspace.is_empty() {
        row.workspace.clone()
    } else {
        conv.workspace.clone()
    };
    let tick = extract_quick_analysts(&ws_name, state).await;
    if tick.changed {
        save_checkpoint(row.id, row.work.as_ref(), QUICK_WORK_KEY, state).await?;
    }
    if tick.retrying {
        return Ok(Outcome::Pending);
    }
    let outcome = match crate::users::resolve_workspace(&ws_name)
        .await
        .ok()
        .flatten()
    {
        Some(ws) => consolidate_quick_findings(&ws, &row.text, state).await,
        None => QuickConsolidation::Answer(render_quick_fallback(
            "unconsolidated — consolidation failed",
            state,
        )),
    };
    match outcome {
        QuickConsolidation::Answer(text) => {
            state.consolidated = Some(text.clone());
            state.stage = "verify".to_string();
            save_checkpoint(row.id, row.work.as_ref(), QUICK_WORK_KEY, state).await?;
            Ok(Outcome::Done(text))
        }
        QuickConsolidation::Verify { base, targets } => {
            state.consolidated = Some(base);
            let mut verifiers = Vec::with_capacity(targets.len());
            for target in targets {
                let step = state.next_step;
                state.next_step += 1;
                verifiers.push(QuickVerifier {
                    slot: ResearchSlot {
                        step,
                        role: "analyst".to_string(),
                        task: target.task,
                        work: Some(extraction_work(
                            &verification_schema(),
                            "extraction/verify.md",
                            true,
                        )),
                        workspace: None,
                    },
                    claim: target.claim,
                });
            }
            state.verifiers = verifiers;
            state.stage = "verify".to_string();
            save_checkpoint(row.id, row.work.as_ref(), QUICK_WORK_KEY, state).await?;
            run_quick_verify(conv, row, state).await
        }
    }
}

/// What one analyst's findings extraction produced.
enum FindingsExtraction {
    Extracted(FindingsDoc),
    Failed { transient: bool, cause: String },
}

/// Extract findings from one analyst's raw answer; a failure reports whether it is transient and
/// its warning wording.
async fn extract_quick_findings(
    ws_name: &str,
    analyst: &QuickAnalyst,
    answer: &str,
) -> FindingsExtraction {
    let schema = match crate::extract::Extract::from_arg(&findings_schema()) {
        Ok(schema) => schema,
        Err(e) => {
            return FindingsExtraction::Failed {
                transient: false,
                cause: format!("parse failure: {e}"),
            };
        }
    };
    let guidance = crate::prompt::load_prompt("extraction/findings.md");
    let step = crate::extract::StepContext {
        role: crate::Role::Analyst,
        usage_role: None,
        usage_user: None,
        workspace: ws_name,
        conversation: analyst.conversation.as_deref(),
    };
    match crate::extract::transform(&schema, &step, Some(&guidance), answer).await {
        Ok(json) => match parse_quick_findings(&json) {
            Some(findings) => FindingsExtraction::Extracted(findings),
            None => FindingsExtraction::Failed {
                transient: false,
                cause: "parse failure: the extracted findings are unreadable".to_string(),
            },
        },
        Err(e) => {
            let details = FailureDetails::from_error(&e, "extraction failure");
            FindingsExtraction::Failed {
                transient: details.class.is_some_and(FailureClass::is_transient),
                cause: details.cause(),
            }
        }
    }
}

/// What one extraction pass changed in the checkpoint.
struct ExtractionTick {
    /// Whether the checkpoint changed and must be saved.
    changed: bool,
    /// Whether a transient extraction failure is still waiting for another attempt.
    retrying: bool,
}

/// Extract the findings of every answered analyst not yet extracted, retrying a transient failure
/// up to [`MAX_ROW_RETRIES`] times before failing open to the raw answer.
async fn extract_quick_analysts(ws_name: &str, state: &mut QuickState) -> ExtractionTick {
    let mut tick = ExtractionTick {
        changed: false,
        retrying: false,
    };
    for analyst in &mut state.analysts {
        if analyst.extracted {
            continue;
        }
        let Some(answer) = analyst.answered() else {
            continue;
        };
        match extract_quick_findings(ws_name, analyst, answer).await {
            FindingsExtraction::Extracted(findings) => {
                analyst.findings = Some(findings);
                analyst.extracted = true;
                tick.changed = true;
            }
            FindingsExtraction::Failed {
                transient: true, ..
            } if analyst.extract_retries < MAX_ROW_RETRIES => {
                analyst.extract_retries += 1;
                tick.changed = true;
                tick.retrying = true;
            }
            FindingsExtraction::Failed { cause, .. } => {
                analyst.findings = None;
                analyst.extracted = true;
                tick.changed = true;
                tracing::warn!(
                    workspace = ws_name,
                    reason = %cause,
                    "Quick analysis findings extraction failed — keeping the raw answer"
                );
            }
        }
    }
    tick
}

/// Parse the extraction JSON and drop empty claim texts so claim indices match the rendered items.
fn parse_quick_findings(json: &str) -> Option<FindingsDoc> {
    let mut doc = parse_fenced_json::<FindingsDoc>(json).ok()?;
    doc.claims.retain(|claim| !claim.claim.trim().is_empty());
    Some(doc)
}

/// Each analyst's extracted claim texts, indexed by analyst.
fn quick_items_by_agent(state: &QuickState) -> Vec<Vec<String>> {
    state
        .analysts
        .iter()
        .map(|analyst| {
            analyst
                .findings
                .as_ref()
                .map(|findings| {
                    findings
                        .claims
                        .iter()
                        .map(|claim| claim.claim.clone())
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect()
}

/// Consolidate the analysts' findings with an LLM grouping pass; a failed or skipped grouping
/// fails open to the analysts' own answers.
async fn consolidate_quick_findings(
    ws: &crate::Workspace,
    question: &str,
    state: &QuickState,
) -> QuickConsolidation {
    let items_by_agent = quick_items_by_agent(state);
    let n_valid = items_by_agent
        .iter()
        .filter(|items| !items.is_empty())
        .count();
    if n_valid == 0 {
        let extraction_failed = state
            .analysts
            .iter()
            .any(|analyst| analyst.findings.is_none() && analyst.answered().is_some());
        let marker = if extraction_failed {
            "unconsolidated — findings extraction failed"
        } else {
            "unconsolidated — no extractable claims from any analyst"
        };
        return QuickConsolidation::Answer(render_quick_fallback(marker, state));
    }
    let material = crate::consensus::numbered_items_material(&items_by_agent);
    let user = crate::prompt::substitute(
        &crate::prompt::load_prompt("synthesis/analyst_input.md"),
        &[("{{question}}", question), ("{{material}}", &material)],
    );
    let system = crate::prompt::load_prompt("synthesis/analyst.md");
    let request = crate::consensus::grouping_request(
        ws,
        crate::Role::Analyst,
        None,
        &system,
        &user,
        "consolidate",
        "consolidate",
    );
    let table = crate::consensus::ItemTable::new(&items_by_agent);
    match crate::consensus::run_grouping_repair(ws, "consolidate", request, &items_by_agent).await {
        crate::consensus::RepairOutcome::Repaired { output, references } => {
            let base = render_quick_groups(&output, &references, &table, n_valid, state);
            let targets = quick_verification_targets(&output, &table, state);
            if targets.is_empty() {
                QuickConsolidation::Answer(base)
            } else {
                QuickConsolidation::Verify { base, targets }
            }
        }
        crate::consensus::RepairOutcome::Fallback => {
            tracing::warn!(
                workspace = %ws.name,
                "Quick analysis consolidation failed — delivering the analysts' answers"
            );
            QuickConsolidation::Answer(render_quick_fallback(
                "unconsolidated — consolidation failed",
                state,
            ))
        }
    }
}

/// The grouped quick-analysis answer: the summary first, then each group with its author bracket
/// `[n/N]` and member caveats, then the ungrouped remainder.
fn render_quick_groups(
    output: &crate::consensus::GroupingOutput,
    references: &[crate::consensus::GroupingReference],
    table: &crate::consensus::ItemTable<'_>,
    n_valid: usize,
    state: &QuickState,
) -> String {
    let mut out = String::new();
    let summary = output.summary.trim();
    if summary.is_empty() {
        out.push_str("LLM summary unavailable — deterministic member render.");
    } else {
        out.push_str(summary);
    }
    for group in &output.groups {
        let n = crate::consensus::distinct_agents(group, table).len();
        let bracket = crate::consensus::bracket_label(n, n_valid, group.contradiction);
        let _ = write!(out, "\n\n**{}** {bracket}", group.heading);
        for member in &group.members {
            let _ = write!(
                out,
                "\n- {}",
                crate::consensus::render_member_line(member, table)
            );
            if let Some(caveat) = member_caveat(member, table, state) {
                let _ = write!(out, " — caveat: {caveat}");
            }
        }
    }
    out.push_str(&crate::consensus::render_ungrouped_section(
        output,
        references,
        |member, disputed| {
            let mut line = crate::consensus::render_member_line(member, table);
            line.push_str(disputed);
            if let Some(caveat) = member_caveat(member, table, state) {
                let _ = write!(line, " — caveat: {caveat}");
            }
            line
        },
    ));
    out.push_str(&render_unstructured_reports(state));
    out
}

/// A cited claim's self-reported caveats (its `contradictions` field), aggregated across the
/// member's representative and collapsed same-fact ids.
fn member_caveat(
    member: &crate::consensus::GroupingMember,
    table: &crate::consensus::ItemTable<'_>,
    state: &QuickState,
) -> Option<String> {
    let mut caveats: Vec<String> = Vec::new();
    for id in member.ids() {
        let Some((agent, item)) = table.resolve_index(id) else {
            continue;
        };
        let Some(claim) = state
            .analysts
            .get(agent)
            .and_then(|analyst| analyst.findings.as_ref())
            .and_then(|findings| findings.claims.get(item))
        else {
            continue;
        };
        for caveat in &claim.contradictions {
            let caveat = caveat.trim();
            if !caveat.is_empty() && !caveats.iter().any(|seen| seen == caveat) {
                caveats.push(caveat.to_string());
            }
        }
    }
    (!caveats.is_empty()).then(|| caveats.join("; "))
}

/// The fail-open deliverable: the flat claim list plus the raw analyst reports, headed by the
/// marker naming why no groups were produced.
fn render_quick_fallback(marker: &str, state: &QuickState) -> String {
    let claims = render_flat_claim_list(&quick_items_by_agent(state));
    let reports = render_raw_analyst_dump(state);
    if claims.is_empty() {
        format!("## Analyst Reports\n\n({marker})\n\n{reports}")
    } else {
        format!("## Analyst Reports\n\n({marker})\n\n{claims}\n\n{reports}")
    }
}

fn render_flat_claim_list(items_by_agent: &[Vec<String>]) -> String {
    let mut body = String::new();
    let mut id = 1usize;
    for (agent_idx, claims) in items_by_agent.iter().enumerate() {
        for claim in claims {
            let _ = writeln!(body, "{id}. [Agent {agent_idx}] {claim}");
            id += 1;
        }
    }
    if body.is_empty() {
        String::new()
    } else {
        format!("### Claims (grouping input)\n{body}")
    }
}

fn analyst_report(index: usize, body: &str) -> String {
    format!(
        "### Report from Analyst {}\n{}",
        index + 1,
        escape_fences(body)
    )
}

fn render_raw_analyst_dump(state: &QuickState) -> String {
    let sections: Vec<String> = state
        .analysts
        .iter()
        .enumerate()
        .map(|(i, analyst)| {
            let body = match analyst.answered() {
                Some(text) => text.to_string(),
                None => match &analyst.failure {
                    Some(reason) => format!("no response: {reason}"),
                    None => "no response".to_string(),
                },
            };
            analyst_report(i, &body)
        })
        .collect();
    sections.join("\n\n")
}

fn escape_fences(s: &str) -> String {
    s.replace("```", "\\`\\`\\`")
}

/// The raw reports of analysts whose answer produced no claim items (extraction failed or yielded
/// zero claims), appended so their answer is not lost from the delivered consolidated answer.
fn render_unstructured_reports(state: &QuickState) -> String {
    let sections: Vec<String> = state
        .analysts
        .iter()
        .enumerate()
        .filter_map(|(i, analyst)| {
            let has_claims = analyst
                .findings
                .as_ref()
                .is_some_and(|findings| !findings.claims.is_empty());
            if has_claims {
                return None;
            }
            let answer = analyst.answered()?;
            Some(analyst_report(i, answer))
        })
        .collect();
    if sections.is_empty() {
        String::new()
    } else {
        format!("\n\n{}", sections.join("\n\n"))
    }
}

/// One verifier per disputed group, capped at [`QUICK_VERIFY_MAX_ANALYSTS`]; any extra groups are
/// folded into the last verifier's target.
fn verification_units<'a>(
    disputed: &[&'a crate::consensus::GroupingGroup],
) -> Vec<Vec<&'a crate::consensus::GroupingGroup>> {
    let mut units: Vec<Vec<&'a crate::consensus::GroupingGroup>> = disputed
        .iter()
        .take(QUICK_VERIFY_MAX_ANALYSTS)
        .map(|group| vec![*group])
        .collect();
    if disputed.len() > QUICK_VERIFY_MAX_ANALYSTS
        && let Some(last) = units.last_mut()
    {
        last.extend(disputed[QUICK_VERIFY_MAX_ANALYSTS..].iter().copied());
    }
    units
}

/// Build the verifier targets for groups flagged `contradiction: true`.
fn quick_verification_targets(
    output: &crate::consensus::GroupingOutput,
    table: &crate::consensus::ItemTable<'_>,
    state: &QuickState,
) -> Vec<QuickVerificationTarget> {
    let disputed: Vec<&crate::consensus::GroupingGroup> = output
        .groups
        .iter()
        .filter(|group| group.contradiction)
        .collect();
    if disputed.is_empty() {
        return Vec::new();
    }
    verification_units(&disputed)
        .into_iter()
        .map(|unit| {
            let (claim, sources, contradictions) =
                synthesize_verification_target(&unit, table, state);
            let task = verify_task_for(&claim, &sources, &contradictions);
            QuickVerificationTarget { claim, task }
        })
        .collect()
}

/// ONE verifiable proposition for a unit: the group's heading plus its member claims, with sources
/// and contradictions aggregated from every cited claim.
fn synthesize_verification_target(
    unit: &[&crate::consensus::GroupingGroup],
    table: &crate::consensus::ItemTable<'_>,
    state: &QuickState,
) -> (String, String, String) {
    let mut claim_parts = Vec::new();
    let mut sources: Vec<String> = Vec::new();
    let mut contradictions: Vec<String> = Vec::new();
    for group in unit {
        let mut group_claims = Vec::new();
        for member in &group.members {
            if let Some((_, text)) = table.resolve(member.id) {
                group_claims.push(text.to_string());
            }
            for id in member.ids() {
                if let Some((agent_idx, item_idx)) = table.resolve_index(id)
                    && let Some(findings) = state
                        .analysts
                        .get(agent_idx)
                        .and_then(|analyst| analyst.findings.as_ref())
                    && let Some(claim) = findings.claims.get(item_idx)
                {
                    if !claim.source.trim().is_empty() {
                        push_unique(&mut sources, claim.source.trim());
                    }
                    for contradiction in &claim.contradictions {
                        if !contradiction.trim().is_empty() {
                            push_unique(&mut contradictions, contradiction.trim());
                        }
                    }
                }
            }
        }
        let claim = if group_claims.is_empty() {
            group.heading.clone()
        } else {
            format!("{}: {}", group.heading, group_claims.join("; "))
        };
        claim_parts.push(claim);
    }
    (
        claim_parts.join("\n"),
        sources.join("; "),
        contradictions.join("; "),
    )
}

fn push_unique(target: &mut Vec<String>, text: &str) {
    if !target.iter().any(|seen| seen == text) {
        target.push(text.to_string());
    }
}

/// Join the annotation-only verifiers of disputed groups and append the verification section.
async fn run_quick_verify(
    conv: &Conversation,
    row: &AgentMessage,
    state: &mut QuickState,
) -> anyhow::Result<Outcome> {
    if state.verifiers.is_empty() {
        return Ok(Outcome::Done(
            state.consolidated.clone().unwrap_or_default(),
        ));
    }
    let mut pending = false;
    let mut results: Vec<(String, String, String)> = Vec::new();
    for verifier in &state.verifiers {
        let slot = verifier.slot.clone();
        match join_slot(row, conv, &slot).await? {
            SlotOutcome::Pending => pending = true,
            SlotOutcome::Stopped => return Ok(Outcome::Stopped),
            SlotOutcome::Done { answer, .. } => {
                let (verdict, evidence) = verification_outcome(&answer);
                results.push((verifier.claim.clone(), verdict, evidence));
            }
            SlotOutcome::Failed => results.push((
                verifier.claim.clone(),
                "unresolved".to_string(),
                "verifier failed to produce a response".to_string(),
            )),
        }
    }
    if pending {
        return Ok(Outcome::Pending);
    }
    let base = state.consolidated.clone().unwrap_or_default();
    let section = render_verification_section(&results);
    let answer = if section.is_empty() {
        base
    } else {
        format!("{base}\n\n{section}")
    };
    Ok(Outcome::Done(answer))
}

fn verification_outcome(answer: &str) -> (String, String) {
    match parse_fenced_json::<VerificationVerdict>(answer) {
        Ok(parsed) => {
            let verdict = parsed.verdict.trim();
            let verdict = if verdict.is_empty() {
                "unresolved".to_string()
            } else {
                verdict.to_string()
            };
            let evidence = parsed.evidence.trim();
            let evidence = if evidence.is_empty() {
                "verifier produced no evidence".to_string()
            } else {
                evidence.to_string()
            };
            (verdict, evidence)
        }
        Err(_) => (
            "unresolved".to_string(),
            if answer.trim().is_empty() {
                "verifier produced no verdict".to_string()
            } else {
                answer.trim().to_string()
            },
        ),
    }
}

/// The `## Verification` section, empty without a verdict. Newlines become semicolons so each
/// bullet stays on one line.
fn render_verification_section(results: &[(String, String, String)]) -> String {
    if results.is_empty() {
        return String::new();
    }
    let mut out = String::from("## Verification");
    for (claim, verdict, evidence) in results {
        let claim_line = escape_fences(claim).replace('\n', "; ");
        let evidence_line = escape_fences(evidence).replace('\n', "; ");
        let _ = write!(out, "\n- {claim_line} → **{verdict}** — {evidence_line}");
    }
    out
}
/// The `work` of a slot row whose answer is turned into JSON after the round: the shape, the
/// instruction of what the answer means, and whether a failed extraction keeps the raw answer.
pub(crate) fn extraction_work(schema: &Value, guidance: &str, fail_open: bool) -> Value {
    let mut work = json!({
        "schema": schema,
        "guidance": crate::prompt::load_prompt(guidance),
    });
    if fail_open {
        work["fail_open"] = Value::Bool(true);
    }
    work
}

/// The findings a quick-analysis answer is turned into: the claims the consolidation groups, and
/// what the analyst could not answer.
fn findings_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": { "type": "string" },
                        "source": { "type": "string" },
                        "contradictions": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["claim", "source", "contradictions"],
                    "additionalProperties": false
                }
            },
            "unanswered": { "type": "array", "items": { "type": "string" } }
        },
        "required": ["claims", "unanswered"],
        "additionalProperties": false
    })
}

fn verification_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["supported", "contradicted", "unresolved"]
            },
            "evidence": { "type": "string" }
        },
        "required": ["verdict", "evidence"]
    })
}

/// Join one slot: place its first row, wait, retry a failed row up to three rows, or settle its
/// answer. A DB error propagates so the sweep retries the run instead of failing it permanently.
/// A paused workspace starts no new slot row or retry.
pub(crate) async fn join_slot(
    row: &AgentMessage,
    run_conv: &Conversation,
    slot: &ResearchSlot,
) -> anyhow::Result<SlotOutcome> {
    let step = slot.step;
    if agent_messages::pause_blocks(run_conv).await {
        return Ok(SlotOutcome::Pending);
    }
    let conn = &crate::session::store().conn;
    let rows = agent_messages::slot_rows(conn, row.id, step)
        .await
        .with_context(|| format!("read slot {step} rows"))?;
    let Some(last) = rows.first() else {
        place_slot(row, run_conv, slot, None).await?;
        return Ok(SlotOutcome::Pending);
    };
    match last.status {
        Status::Done => Ok(SlotOutcome::Done {
            answer: last.answer.clone().unwrap_or_default(),
            conversation: last.addressee.clone(),
        }),
        Status::Stopped => Ok(SlotOutcome::Stopped),
        Status::Queued | Status::Running => Ok(SlotOutcome::Pending),
        Status::Failed => {
            // A provider-class failure (the verdict extraction call could not be served): the same
            // row is retried instead of burning a slot row, counted in its `retry_count`.
            if agent_messages::row_transient(last)
                && agent_messages::requeue_failed_row(last.id)
                    .await
                    .with_context(|| format!("retry failed slot {step}"))?
            {
                agent_messages::wake(&last.addressee);
                return Ok(SlotOutcome::Pending);
            }
            if rows.len() >= MAX_SLOT_ROWS {
                Ok(SlotOutcome::Failed)
            } else {
                place_slot(row, run_conv, slot, Some(last)).await?;
                Ok(SlotOutcome::Pending)
            }
        }
    }
}

/// Place one slot row into a `run-agent` conversation (a retry reuses the same conversation).
async fn place_slot(
    row: &AgentMessage,
    run_conv: &Conversation,
    slot: &ResearchSlot,
    previous: Option<&AgentMessage>,
) -> anyhow::Result<()> {
    let workspace = match slot.workspace.as_deref() {
        Some(workspace) => workspace.to_string(),
        None if run_conv.workspace.is_empty() => row.workspace.clone(),
        None => run_conv.workspace.clone(),
    };
    let conn = &crate::session::store().conn;
    let previous_conv = previous.map(|prev| prev.addressee.clone());
    let step = slot.step;
    let role = slot.role.clone();
    let task = slot.task.clone();
    let work = slot.work.clone();
    let run_conv_id = run_conv.id.clone();
    let account = run_conv.account.clone();
    let channel = row.channel.clone();
    let row_id = row.id;
    // One transaction: the slot conversation and its first row are created together, so a failed
    // insert cannot leave an empty `run-agent` conversation behind.
    let addressee = crate::db::write_tx(conn, move |tx| {
        let workspace = workspace.clone();
        let previous_conv = previous_conv.clone();
        let role = role.clone();
        let task = task.clone();
        let work = work.clone();
        let run_conv_id = run_conv_id.clone();
        let account = account.clone();
        let channel = channel.clone();
        Box::pin(async move {
            let addressee = match &previous_conv {
                Some(id) => id.clone(),
                None => {
                    conversations::create_tx(
                        tx,
                        &NewConversation::new(Kind::RunAgent)
                            .role(role.as_str())
                            .workspace(workspace.as_str())
                            .account(account.as_str()),
                    )
                    .await?
                    .id
                }
            };
            let message = NewMessage::new(addressee.clone(), run_conv_id.clone(), task.clone())
                .parent(Some(row_id))
                .step(Some(step))
                .request(true)
                .workspace(workspace.clone())
                .channel(channel.clone())
                .work(work.clone());
            agent_messages::insert_tx(tx, &message).await?;
            Ok::<String, anyhow::Error>(addressee)
        })
    })
    .await
    .context("place a run-agent row")?;
    agent_messages::wake(&addressee);
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FindingsDoc {
    #[serde(default)]
    pub(crate) claims: Vec<FindingClaim>,
    #[serde(default)]
    pub(crate) unanswered: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct FindingClaim {
    #[serde(default)]
    pub(crate) claim: String,
    #[serde(default)]
    pub(crate) source: String,
    #[serde(default = "default_confidence")]
    pub(crate) confidence: String,
    #[serde(default)]
    pub(crate) contradictions: Vec<String>,
}

fn default_confidence() -> String {
    "medium".to_string()
}

/// Parse a findings answer as the structured findings JSON, tolerating prose around it.
pub(crate) fn parse_findings(answer: &str) -> Option<FindingsDoc> {
    if let Ok(doc) = parse_fenced_json::<FindingsDoc>(answer) {
        return Some(doc);
    }
    let start = answer.find('{')?;
    let end = answer.rfind('}')?;
    let slice = answer.get(start..=end)?;
    serde_json::from_str(slice)
        .ok()
        .or_else(|| try_repair_json(slice))
}

fn verify_task_for(claim: &str, sources: &str, contradictions: &str) -> String {
    let sources = if sources.trim().is_empty() {
        "none".to_string()
    } else {
        sources.trim().to_string()
    };
    let contradictions = if contradictions.trim().is_empty() {
        "none".to_string()
    } else {
        contradictions.trim().to_string()
    };
    let template = crate::prompt::load_prompt("analyze/verify.md");
    crate::prompt::substitute(
        &template,
        &[
            ("{{claim}}", claim.trim()),
            ("{{sources}}", &sources),
            ("{{contradictions}}", &contradictions),
        ],
    )
}

/// The work JSON a run row carries when a producer places it. Only deep research has a run
/// folder; quick analyze never creates one.
#[must_use]
pub(crate) fn run_work(analysis: &str, exec_dir: Option<&str>) -> Value {
    let mut work = json!({ "analysis": analysis });
    if analysis == "deep"
        && let Some(dir) = exec_dir
    {
        work["exec_dir"] = Value::String(dir.to_string());
    }
    work
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_work_sets_analysis_and_only_deep_has_exec_dir() {
        let quick = run_work("quick", Some("/tmp/run"));
        assert_eq!(quick["analysis"], "quick");
        assert!(quick.get("exec_dir").is_none());

        let deep = run_work("deep", Some("/tmp/run"));
        assert_eq!(deep["analysis"], "deep");
        assert_eq!(deep["exec_dir"], "/tmp/run");

        assert!(run_work("deep", None).get("exec_dir").is_none());
    }

    #[test]
    fn parse_findings_reads_claims_and_unanswered_from_fenced_and_prose_answers() {
        let fenced = "Here are the findings:\n```json\n{\
            \"claims\": [{\"claim\": \"X holds\", \"source\": \"doc\", \"contradictions\": [\"Y\"]}],\
            \"unanswered\": [\"Z?\"]\
        }\n```";
        let doc = parse_findings(fenced).unwrap();
        assert_eq!(doc.claims.len(), 1);
        assert_eq!(doc.claims[0].claim, "X holds");
        assert_eq!(doc.claims[0].source, "doc");
        assert_eq!(doc.claims[0].contradictions, vec!["Y"]);
        assert_eq!(doc.unanswered, vec!["Z?"]);

        let prose = "prose before {\"unanswered\": [\"Q?\"]} prose after";
        let doc = parse_findings(prose).unwrap();
        assert!(doc.claims.is_empty());
        assert_eq!(doc.unanswered, vec!["Q?"]);

        assert!(parse_findings("no json at all").is_none());
    }

    #[tokio::test]
    async fn resolve_workspace_resolves_personal_and_absolute_addresses() {
        crate::util::test::init_test_stores().await;
        let personal = crate::users::resolve_workspace("personal:alice")
            .await
            .unwrap()
            .expect("personal workspace");
        assert_eq!(personal.name, "personal:alice");

        let dir = tempfile::tempdir().unwrap();
        let address = dir.path().to_string_lossy().to_string();
        let absolute = crate::users::resolve_workspace(&address)
            .await
            .unwrap()
            .expect("absolute workspace");
        assert_eq!(absolute.path, absolute.name);
        assert!(std::path::Path::new(&absolute.path).is_dir());
    }

    #[test]
    fn quick_slots_deal_the_angles_without_an_extraction_schema() {
        let slots = quick_slots("How many is 2+2?");

        assert_eq!(slots.len(), QUICK_SLOTS);
        for slot in &slots {
            assert_eq!(slot.role, "analyst");
            assert!(slot.task.contains("How many is 2+2?"));
            assert!(slot.task.contains("Answer the question below directly"));
            assert!(
                slot.task
                    .contains(&format!("one of {QUICK_SLOTS} independent analysts"))
            );
            assert!(!slot.task.contains("{{"));
            assert!(!slot.task.contains("readiness"));
            assert!(slot.work.is_none());
        }
        assert_ne!(slots[0].task, slots[1].task);
    }

    fn analyst(answer: &str, claims: &[(&str, &str, &[&str])]) -> QuickAnalyst {
        QuickAnalyst {
            slot: ResearchSlot {
                step: 0,
                role: "analyst".to_string(),
                task: "answer".to_string(),
                work: None,
                workspace: None,
            },
            answer: Some(answer.to_string()),
            conversation: None,
            failure: None,
            extracted: true,
            findings: Some(FindingsDoc {
                claims: claims
                    .iter()
                    .map(|(claim, source, contradictions)| FindingClaim {
                        claim: (*claim).to_string(),
                        source: (*source).to_string(),
                        confidence: "medium".to_string(),
                        contradictions: contradictions
                            .iter()
                            .map(|value| (*value).to_string())
                            .collect(),
                    })
                    .collect(),
                unanswered: Vec::new(),
            }),
            extract_retries: 0,
        }
    }

    fn quick_state(analysts: Vec<QuickAnalyst>) -> QuickState {
        QuickState {
            stage: "consolidate".to_string(),
            next_step: i64::try_from(analysts.len()).unwrap_or(0),
            analysts,
            consolidated: None,
            verifiers: Vec::new(),
        }
    }

    #[test]
    fn render_quick_groups_shows_the_summary_bracket_and_caveats() {
        let state = quick_state(vec![
            analyst(
                "Answer: 4",
                &[
                    ("4", "arithmetic", &["a rounding caveat"]),
                    ("two plus two is four", "math", &[]),
                ],
            ),
            analyst("Четыре", &[("Четыре", "math", &[])]),
        ]);
        let items = vec![
            vec!["4".to_string(), "two plus two is four".to_string()],
            vec!["Четыре".to_string()],
        ];
        let table = crate::consensus::ItemTable::new(&items);
        let output = crate::consensus::GroupingOutput {
            summary: "2 + 2 = 4.".to_string(),
            groups: vec![crate::consensus::GroupingGroup {
                heading: "The answer".to_string(),
                contradiction: false,
                members: vec![crate::consensus::GroupingMember {
                    id: 0,
                    collapsed_ids: vec![1, 2],
                }],
            }],
            ungrouped: Vec::new(),
        };

        let text = render_quick_groups(&output, &[], &table, 2, &state);

        assert!(text.starts_with("2 + 2 = 4."));
        assert!(text.contains("**The answer** [2/2]"), "{text}");
        assert!(
            text.contains("- Agent 0: 4 — caveat: a rounding caveat"),
            "{text}"
        );
        assert!(!text.contains("blocker"));
    }

    #[test]
    fn disputed_groups_mark_disputed_and_build_verification_targets() {
        let state = quick_state(vec![
            analyst("4", &[("4", "math", &[])]),
            analyst("5", &[("5", "math", &["contradicts arithmetic"])]),
        ]);
        let items = vec![vec!["4".to_string()], vec!["5".to_string()]];
        let table = crate::consensus::ItemTable::new(&items);
        let output = crate::consensus::GroupingOutput {
            summary: "The analysts disagree.".to_string(),
            groups: vec![crate::consensus::GroupingGroup {
                heading: "The answer".to_string(),
                contradiction: true,
                members: vec![
                    crate::consensus::GroupingMember {
                        id: 0,
                        collapsed_ids: Vec::new(),
                    },
                    crate::consensus::GroupingMember {
                        id: 1,
                        collapsed_ids: Vec::new(),
                    },
                ],
            }],
            ungrouped: Vec::new(),
        };

        let text = render_quick_groups(&output, &[], &table, 2, &state);
        assert!(text.contains("**The answer** [2/2 · DISPUTED]"), "{text}");

        let targets = quick_verification_targets(&output, &table, &state);
        assert_eq!(targets.len(), 1);
        assert!(
            targets[0].claim.contains("The answer: 4; 5"),
            "{}",
            targets[0].claim
        );
        assert!(targets[0].task.contains("Verify the following claim"));
        assert!(targets[0].task.contains("contradicts arithmetic"));
    }

    #[test]
    fn render_quick_fallback_keeps_the_raw_analyst_reports() {
        let state = quick_state(vec![
            analyst("Четыре. 2 + 2 = 4.", &[]),
            QuickAnalyst {
                slot: ResearchSlot {
                    step: 1,
                    role: "analyst".to_string(),
                    task: "answer".to_string(),
                    work: None,
                    workspace: None,
                },
                answer: None,
                conversation: None,
                failure: Some("analyst slot 2 failed after 3 attempts".to_string()),
                extracted: true,
                findings: None,
                extract_retries: 0,
            },
        ]);

        let text = render_quick_fallback("unconsolidated — consolidation failed", &state);

        assert!(text.contains("(unconsolidated — consolidation failed)"));
        assert!(text.contains("### Report from Analyst 1"));
        assert!(text.contains("Четыре. 2 + 2 = 4."));
        assert!(text.contains("### Report from Analyst 2"));
        assert!(text.contains("no response: analyst slot 2 failed after 3 attempts"));
        assert!(!text.contains("### Claims (grouping input)"));
    }

    #[tokio::test]
    async fn run_quick_analysts_tolerates_one_failed_slot_when_the_other_answered() {
        let conv = Conversation {
            id: "conv".to_string(),
            kind: Kind::Run,
            role: String::new(),
            name: String::new(),
            workspace: String::new(),
            scope: String::new(),
            account: String::new(),
            ticket: String::new(),
            activity_at: String::new(),
        };
        let row = AgentMessage {
            id: 1,
            parent: None,
            addressee: "conv".to_string(),
            sender: String::new(),
            text: "question".to_string(),
            workspace: String::new(),
            account: String::new(),
            channel: String::new(),
            is_request: true,
            work: None,
            status: Status::Done,
            answer: None,
            reason: None,
            retry_count: 0,
            resumed: false,
            created_at: String::new(),
            updated_at: String::new(),
            finished_at: None,
            reply_to: None,
            failure_class: None,
            failure_attempts: None,
            failure_error: None,
        };
        let mut state = quick_state(vec![
            QuickAnalyst {
                slot: ResearchSlot {
                    step: 0,
                    role: "analyst".to_string(),
                    task: "answer".to_string(),
                    work: None,
                    workspace: None,
                },
                answer: Some("Четыре.".to_string()),
                conversation: None,
                failure: None,
                extracted: false,
                findings: None,
                extract_retries: 0,
            },
            QuickAnalyst {
                slot: ResearchSlot {
                    step: 1,
                    role: "analyst".to_string(),
                    task: "answer".to_string(),
                    work: None,
                    workspace: None,
                },
                answer: None,
                conversation: None,
                failure: Some("analyst slot 2 failed after 3 attempts".to_string()),
                extracted: false,
                findings: None,
                extract_retries: 0,
            },
        ]);

        let outcome = run_quick_analysts(&conv, &row, &mut state).await.unwrap();

        match outcome {
            Outcome::Done(text) => assert_eq!(text, "Четыре."),
            _ => panic!("a failed slot must not fail the run while the other analyst answered"),
        }
    }

    #[test]
    fn render_quick_groups_appends_the_unstructured_report_only_for_claimless_analysts() {
        let state = quick_state(vec![
            analyst("Answer: 4", &[("4", "math", &[])]),
            QuickAnalyst {
                slot: ResearchSlot {
                    step: 1,
                    role: "analyst".to_string(),
                    task: "answer".to_string(),
                    work: None,
                    workspace: None,
                },
                answer: Some("raw analyst prose".to_string()),
                conversation: None,
                failure: None,
                extracted: true,
                findings: None,
                extract_retries: 0,
            },
        ]);
        let items = vec![vec!["4".to_string()], Vec::new()];
        let table = crate::consensus::ItemTable::new(&items);
        let output = crate::consensus::GroupingOutput {
            summary: "2 + 2 = 4.".to_string(),
            groups: vec![crate::consensus::GroupingGroup {
                heading: "The answer".to_string(),
                contradiction: false,
                members: vec![crate::consensus::GroupingMember {
                    id: 0,
                    collapsed_ids: Vec::new(),
                }],
            }],
            ungrouped: Vec::new(),
        };

        let text = render_quick_groups(&output, &[], &table, 1, &state);

        assert!(
            text.contains("### Report from Analyst 2\nraw analyst prose"),
            "{text}"
        );

        let all_structured = quick_state(vec![
            analyst("Answer: 4", &[("4", "math", &[])]),
            analyst("Answer: Четыре", &[("Четыре", "math", &[])]),
        ]);
        let items = vec![vec!["4".to_string()], vec!["Четыре".to_string()]];
        let table = crate::consensus::ItemTable::new(&items);
        let text = render_quick_groups(&output, &[], &table, 2, &all_structured);
        assert!(!text.contains("### Report from Analyst"), "{text}");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn consolidate_quick_findings_groups_when_only_one_analyst_produced_claims() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(
            r#"{"summary":"2 + 2 = 4.","groups":[{"heading":"The answer","members":[{"id":0,"collapsed_ids":[]}]}],"ungrouped":[]}"#,
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::workspace::test_ws("/tmp/mahbot-test-quick-one-claim");
        let state = quick_state(vec![
            analyst("Answer: 4", &[("4", "math", &[])]),
            QuickAnalyst {
                slot: ResearchSlot {
                    step: 1,
                    role: "analyst".to_string(),
                    task: "answer".to_string(),
                    work: None,
                    workspace: None,
                },
                answer: Some("raw analyst prose".to_string()),
                conversation: None,
                failure: None,
                extracted: true,
                findings: None,
                extract_retries: 0,
            },
        ]);

        let outcome = consolidate_quick_findings(&ws, "2+2?", &state).await;

        let QuickConsolidation::Answer(text) = outcome else {
            panic!("a single claim with no disputed group needs no verifiers");
        };
        assert!(text.starts_with("2 + 2 = 4."), "{text}");
        assert!(
            text.contains("### Report from Analyst 2\nraw analyst prose"),
            "{text}"
        );
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            1,
            "grouping runs even when only one analyst produced claims"
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn consolidate_quick_findings_groups_semantically_equal_claims_with_a_summary() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(
            r#"{"summary":"2 + 2 = 4.","groups":[{"heading":"The answer","members":[{"id":0,"collapsed_ids":[1]}]}],"ungrouped":[]}"#,
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::workspace::test_ws("/tmp/mahbot-test-quick-consolidate");
        let state = quick_state(vec![
            analyst("Answer: 4", &[("4", "math", &[])]),
            analyst("Answer: Четыре", &[("Четыре", "math", &[])]),
        ]);

        let outcome = consolidate_quick_findings(&ws, "сколько будет 2+2?", &state).await;

        let QuickConsolidation::Answer(text) = outcome else {
            panic!("no disputed group means no verifiers");
        };
        assert!(text.starts_with("2 + 2 = 4."), "{text}");
        assert!(text.contains("**The answer** [2/2]"), "{text}");
        let sent = fake.request_messages.lock().unwrap();
        assert!(sent[0].contains("сколько будет 2+2?"), "{}", sent[0]);
        assert!(
            sent[0].contains("grouping is semantic, not textual"),
            "{}",
            sent[0]
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn consolidate_quick_findings_fails_open_to_the_analysts_answers() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().err(
            crate::retry::FailureClass::InvalidRequest,
            "provider refused",
        ));
        let _provider_guard = crate::util::test::install_fake_provider(fake);
        let ws = crate::workspace::test_ws("/tmp/mahbot-test-quick-fallback");
        let state = quick_state(vec![
            analyst("Четыре.", &[("4", "math", &[])]),
            analyst("Four.", &[("4", "math", &[])]),
        ]);

        let outcome = consolidate_quick_findings(&ws, "2+2?", &state).await;

        let QuickConsolidation::Answer(text) = outcome else {
            panic!("a failed synthesis must fail open");
        };
        assert!(
            text.contains("(unconsolidated — consolidation failed)"),
            "{text}"
        );
        assert!(text.contains("Четыре."), "{text}");
        assert!(text.contains("Four."), "{text}");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn extract_quick_analysts_retries_transient_failures_before_failing_open() {
        const WARNING: &str = "Quick analysis findings extraction failed — keeping the raw answer";
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut scripted = crate::util::test::FakeProvider::new();
        for _ in 0..9 {
            scripted = scripted.err(crate::retry::FailureClass::Transport, "rate limited");
        }
        let fake = std::sync::Arc::new(scripted);
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let capture = crate::util::test::EventCapture::default();
        let _capture_guard = capture.install();
        let mut state = quick_state(vec![QuickAnalyst {
            slot: ResearchSlot {
                step: 0,
                role: "analyst".to_string(),
                task: "answer".to_string(),
                work: None,
                workspace: None,
            },
            answer: Some("the raw answer".to_string()),
            conversation: None,
            failure: None,
            extracted: false,
            findings: None,
            extract_retries: 0,
        }]);

        let tick = extract_quick_analysts("ws", &mut state).await;
        assert!(tick.changed && tick.retrying);
        assert_eq!(state.analysts[0].extract_retries, 1);
        assert!(!state.analysts[0].extracted);
        assert!(state.analysts[0].findings.is_none());
        assert_eq!(fake.request_messages.lock().unwrap().len(), 3);
        assert!(
            capture
                .events()
                .iter()
                .all(|event| event.message != WARNING),
            "no fallback warning before the retries are spent: {:?}",
            capture.events()
        );

        let tick = extract_quick_analysts("ws", &mut state).await;
        assert!(tick.changed && tick.retrying);
        assert_eq!(state.analysts[0].extract_retries, 2);
        assert!(!state.analysts[0].extracted);
        assert!(state.analysts[0].findings.is_none());
        assert_eq!(fake.request_messages.lock().unwrap().len(), 6);
        assert!(
            capture
                .events()
                .iter()
                .all(|event| event.message != WARNING),
            "no fallback warning before the retries are spent: {:?}",
            capture.events()
        );

        let tick = extract_quick_analysts("ws", &mut state).await;
        assert!(tick.changed && !tick.retrying);
        assert_eq!(state.analysts[0].extract_retries, 2);
        assert!(state.analysts[0].extracted);
        assert!(state.analysts[0].findings.is_none());
        assert_eq!(state.analysts[0].answer.as_deref(), Some("the raw answer"));
        assert_eq!(fake.request_messages.lock().unwrap().len(), 9);
        let warnings: Vec<_> = capture
            .events()
            .into_iter()
            .filter(|event| event.level == tracing::Level::WARN && event.message == WARNING)
            .collect();
        assert_eq!(warnings.len(), 1, "one fallback warning: {warnings:?}");
        assert!(
            warnings[0]
                .fields
                .contains("reason=provider unavailable after 3 attempt(s)"),
            "{:?}",
            warnings[0]
        );
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn extract_quick_analysts_fails_open_immediately_on_a_parse_failure() {
        const WARNING: &str = "Quick analysis findings extraction failed — keeping the raw answer";
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut scripted = crate::util::test::FakeProvider::new();
        for _ in 0..3 {
            scripted = scripted.ok("not json");
        }
        let fake = std::sync::Arc::new(scripted);
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let capture = crate::util::test::EventCapture::default();
        let _capture_guard = capture.install();
        let mut state = quick_state(vec![QuickAnalyst {
            slot: ResearchSlot {
                step: 0,
                role: "analyst".to_string(),
                task: "answer".to_string(),
                work: None,
                workspace: None,
            },
            answer: Some("the raw answer".to_string()),
            conversation: None,
            failure: None,
            extracted: false,
            findings: None,
            extract_retries: 0,
        }]);

        let tick = extract_quick_analysts("ws", &mut state).await;
        assert!(tick.changed && !tick.retrying);
        assert_eq!(state.analysts[0].extract_retries, 0);
        assert!(state.analysts[0].extracted);
        assert!(state.analysts[0].findings.is_none());
        assert_eq!(state.analysts[0].answer.as_deref(), Some("the raw answer"));
        assert_eq!(fake.request_messages.lock().unwrap().len(), 3);
        let warnings: Vec<_> = capture
            .events()
            .into_iter()
            .filter(|event| event.level == tracing::Level::WARN && event.message == WARNING)
            .collect();
        assert_eq!(warnings.len(), 1, "one fallback warning: {warnings:?}");
        assert!(
            warnings[0]
                .fields
                .contains("parse failure after 3 attempt(s)"),
            "{:?}",
            warnings[0]
        );
    }

    #[test]
    fn parse_quick_findings_drops_empty_claim_texts() {
        let json = r#"{"claims":[
            {"claim":"4","source":"math","contradictions":[]},
            {"claim":"  ","source":"math","contradictions":[]},
            {"claim":"Четыре","source":"math","contradictions":[]}
        ],"unanswered":[]}"#;
        let doc = parse_quick_findings(json).unwrap();
        assert_eq!(doc.claims.len(), 2);
        assert_eq!(doc.claims[0].claim, "4");
        assert_eq!(doc.claims[1].claim, "Четыре");
    }

    #[test]
    fn verification_outcome_reads_json_prose_and_empty_answers() {
        let (verdict, evidence) =
            verification_outcome(r#"{"verdict":"supported","evidence":"2 + 2 = 4"}"#);
        assert_eq!(verdict, "supported");
        assert_eq!(evidence, "2 + 2 = 4");

        let (verdict, evidence) = verification_outcome("the claim checks out");
        assert_eq!(verdict, "unresolved");
        assert_eq!(evidence, "the claim checks out");

        let (verdict, evidence) = verification_outcome("");
        assert_eq!(verdict, "unresolved");
        assert_eq!(evidence, "verifier produced no verdict");
    }

    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn quick_analysis_runs_analysts_consolidates_verifies_and_completes() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(r#"{"claims":[{"claim":"4","source":"math","contradictions":[]}],"unanswered":[]}"#)
                .ok(r#"{"claims":[{"claim":"Четыре","source":"math","contradictions":[]}],"unanswered":[]}"#)
                .ok(r#"{"summary":"2 + 2 = 4.","groups":[{"heading":"The answer","contradiction":true,"members":[{"id":0},{"id":1}]}],"ungrouped":[]}"#),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::util::test::create_test_workspace(
            "/tmp/mahbot-test-quick-e2e",
            "mahbot-test-quick-e2e",
        )
        .await;
        let admin = crate::users::ADMIN_USER_NAME;
        let conv = crate::conversations::create(
            &NewConversation::new(Kind::Run)
                .role("assistant")
                .workspace(ws.name.clone())
                .account(admin),
        )
        .await
        .unwrap();
        let conn = &crate::session::store().conn;
        let row_id = {
            let tx = conn.begin_tx().await.unwrap();
            let id = agent_messages::insert_tx(
                &tx,
                &NewMessage::new(
                    conv.id.clone(),
                    "user:admin",
                    "сколько будет 2+2? Ответь одним словом.",
                )
                .request(true)
                .workspace(ws.name.clone())
                .account(admin)
                .work(Some(run_work("quick", None))),
            )
            .await
            .unwrap()
            .unwrap();
            tx.commit().await.unwrap();
            id
        };
        let slot_conv = crate::conversations::create(
            &NewConversation::new(Kind::RunAgent)
                .role("analyst")
                .workspace(ws.name.clone())
                .account(admin),
        )
        .await
        .unwrap();
        for (step, answer) in [(0, "Четыре."), (1, "4")] {
            let tx = conn.begin_tx().await.unwrap();
            let id = agent_messages::insert_tx(
                &tx,
                &NewMessage::new(slot_conv.id.clone(), conv.id.clone(), "task")
                    .parent(Some(row_id))
                    .step(Some(step))
                    .request(true)
                    .workspace(ws.name.clone())
                    .account(admin),
            )
            .await
            .unwrap()
            .unwrap();
            tx.execute(
                "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
                params![answer, crate::db::now().as_str(), id],
            )
            .await
            .unwrap();
            tx.commit().await.unwrap();
        }
        let row = agent_messages::get(conn, row_id).await.unwrap().unwrap();

        let outcome = run_quick(&conv, &row).await.unwrap();
        assert!(matches!(outcome, Outcome::Pending));
        assert_eq!(fake.request_messages.lock().unwrap().len(), 3);
        let row = agent_messages::get(conn, row_id).await.unwrap().unwrap();
        let state = QuickState::from_work(&row.work).unwrap();
        assert_eq!(state.stage, "verify");
        assert!(state.consolidated.is_some());
        assert_eq!(state.verifiers.len(), 1);
        let step = state.verifiers[0].slot.step;
        assert_eq!(step, 2);
        let slot_row = agent_messages::slot_rows(conn, row_id, step)
            .await
            .unwrap()
            .into_iter()
            .next()
            .expect("the placed verifier slot row");
        conn.execute(
            "UPDATE messages SET status = 'done', answer = ?1, finished_at = ?2 WHERE id = ?3",
            params![
                r#"{"verdict":"supported","evidence":"2 + 2 = 4"}"#,
                crate::db::now().as_str(),
                slot_row.id
            ],
        )
        .await
        .unwrap();

        let row = agent_messages::get(conn, row_id).await.unwrap().unwrap();
        let outcome = run_quick(&conv, &row).await.unwrap();
        let Outcome::Done(answer) = outcome else {
            panic!("the verified quick analysis must complete");
        };
        assert!(answer.starts_with("2 + 2 = 4."), "{answer}");
        assert!(answer.contains("## Verification"), "{answer}");
        assert!(answer.contains("**supported**"), "{answer}");
        assert!(!answer.contains("Analyst answers:"), "{answer}");
    }
}
