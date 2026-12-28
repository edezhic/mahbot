//! Shared LLM grouping/synthesis core for the pipeline's joint verdict.
//!
//! One LLM pass groups id-referenced items: ids are assigned once per operation, the model refers
//! to them by id only, and [`ItemTable`] resolves id → (agent, text) for rendering. The model never
//! produces attribution counts — the DISPUTED marker and the quick-analysis author brackets `[n/N]`
//! are computed here from distinct cited agent ids.
//!
//! Validation is strictly structural — ids in range, no duplicate placement, set completeness,
//! contradiction only with ≥2 distinct cited agents — so a wrong-but-valid id is accepted by
//! design. The one retry mode is the progress-preserving repair ([`run_grouping_repair`]): accepted
//! groups freeze, repair rounds propose deltas for the remainder only, and termination places every
//! remaining item in the ungrouped section.

use serde::Deserialize;
use std::collections::HashSet;
use std::fmt::Write as _;
use std::time::Instant;

use crate::retry::{FailureClass, RetryFailureRecord, RetryLoop, RetryPolicy};
use crate::{ChatMessage, ChatRequest, ChatRequestMeta, ChatResponse, Role, Workspace};

/// One member of a group: a flat global item id (the `{id}: {text}` input numbering), resolved to
/// (agent, text) by the operation's [`ItemTable`], never by the model. The id raised first is `id`;
/// the duplicate same-fact ids go in `collapsed_ids`, placed but never rendered.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupingMember {
    pub id: usize,
    #[serde(default)]
    pub collapsed_ids: Vec<usize>,
}

impl GroupingMember {
    pub(crate) fn ids(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(self.id).chain(self.collapsed_ids.iter().copied())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupingGroup {
    pub heading: String,
    /// Set by the LLM only for genuine contradictions between agents.
    #[serde(default)]
    pub contradiction: bool,
    pub members: Vec<GroupingMember>,
}

/// The full grouping output: summary prose, groups, and an explicit ungrouped list (silent dropout
/// is rejected).
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupingOutput {
    pub summary: String,
    pub groups: Vec<GroupingGroup>,
    #[serde(default)]
    pub ungrouped: Vec<GroupingMember>,
}

/// One round's proposal: new groups for the remaining items only, an explicit ungrouped list,
/// optional contradiction references and an optional summary (accepted only when none was yet).
/// Round 1's [`GroupingOutput`] is normalized into this shape.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupingDelta {
    pub summary: Option<String>,
    #[serde(default)]
    pub groups: Vec<GroupingGroup>,
    #[serde(default)]
    pub ungrouped: Vec<GroupingMember>,
    #[serde(default)]
    pub references: Vec<GroupingReference>,
}

/// A remainder item contradicting a frozen group: renders with DISPUTED and a code-computed
/// cross-reference to it. The frozen group never changes, and its index is stable.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct GroupingReference {
    pub group: usize,
    pub member: GroupingMember,
}

pub(crate) enum RepairOutcome {
    /// Frozen groups + first-accepted summary + a code-computed ungrouped remainder, plus the
    /// DISPUTED references.
    Repaired {
        output: GroupingOutput,
        references: Vec<GroupingReference>,
    },
    Fallback,
}

/// Global flat id → (agent, item index) for one grouping operation, in (agent, item) order.
///
/// A wrong-but-valid id is accepted by design: validation is structural only. Never re-add
/// text-equality membership checks — they only create a false sense of safety.
pub(crate) struct ItemTable<'a> {
    rows: Vec<(usize, usize)>,
    items_by_agent: &'a [Vec<String>],
}

impl<'a> ItemTable<'a> {
    #[must_use]
    pub(crate) fn new(items_by_agent: &'a [Vec<String>]) -> Self {
        let mut rows = Vec::new();
        for (agent, items) in items_by_agent.iter().enumerate() {
            for i in 0..items.len() {
                rows.push((agent, i));
            }
        }
        Self {
            rows,
            items_by_agent,
        }
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub(crate) fn resolve(&self, id: usize) -> Option<(usize, &str)> {
        let (agent, item) = *self.rows.get(id)?;
        let text = self.items_by_agent.get(agent)?.get(item)?;
        Some((agent, text))
    }

    #[must_use]
    pub(crate) fn resolve_index(&self, id: usize) -> Option<(usize, usize)> {
        self.rows.get(id).copied()
    }

    #[must_use]
    fn agent(&self, id: usize) -> Option<usize> {
        self.rows.get(id).map(|r| r.0)
    }
}

/// Distinct cited agent ids of a group, sorted. Collapsed ids count too.
#[must_use]
pub(crate) fn distinct_agents(group: &GroupingGroup, table: &ItemTable<'_>) -> Vec<usize> {
    let mut agents: Vec<usize> = group
        .members
        .iter()
        .flat_map(|m| m.ids().filter_map(|id| table.agent(id)))
        .collect();
    agents.sort_unstable();
    agents.dedup();
    agents
}

/// `[n/N]`, with ` · DISPUTED` appended only for a genuine contradiction.
#[must_use]
pub(crate) fn bracket_label(n: usize, n_valid: usize, disputed: bool) -> String {
    if disputed {
        format!("[{n}/{n_valid} · DISPUTED]")
    } else {
        format!("[{n}/{n_valid}]")
    }
}

#[must_use]
pub(crate) fn render_member_line(member: &GroupingMember, table: &ItemTable<'_>) -> String {
    match table.resolve(member.id) {
        Some((agent, text)) => format!("Agent {agent}: {text}"),
        None => format!("Agent ?: <unknown item id {}>", member.id),
    }
}

#[must_use]
pub(crate) fn numbered_items_material(items_by_agent: &[Vec<String>]) -> String {
    let mut material = String::new();
    let mut id = 0usize;
    for (agent_idx, items) in items_by_agent.iter().enumerate() {
        if items.is_empty() {
            continue;
        }
        let _ = writeln!(material, "Agent {agent_idx}:");
        for item in items {
            let _ = writeln!(material, "- {id}: {item}");
            id += 1;
        }
    }
    material
}

#[must_use]
pub(crate) fn render_ungrouped_section(
    output: &GroupingOutput,
    references: &[GroupingReference],
    render_member: impl Fn(&GroupingMember, &str) -> String,
) -> String {
    if output.ungrouped.is_empty() {
        return String::new();
    }
    let mut out = String::from("\n\n**Other**");
    for member in &output.ungrouped {
        let mut disputed = String::new();
        for reference in references.iter().filter(|r| r.member.id == member.id) {
            if let Some(group) = output.groups.get(reference.group) {
                let _ = write!(
                    disputed,
                    " [DISPUTED — contradicts group {} \"{}\"]",
                    reference.group, group.heading
                );
            }
        }
        let _ = write!(out, "\n- {}", render_member(member, &disputed));
    }
    out
}

struct RepairState<'a> {
    table: ItemTable<'a>,
    /// Accepted (frozen) groups in order — indices are stable references.
    frozen_groups: Vec<GroupingGroup>,
    placed: HashSet<usize>,
    /// Accepted contradiction references (remainder item id → frozen group idx).
    references: Vec<GroupingReference>,
    /// Ids pinned to the remainder by an accepted reference — never placed in a group, so the
    /// DISPUTED render stays visible.
    pinned: HashSet<usize>,
    summary: Option<String>,
}

impl<'a> RepairState<'a> {
    fn new(items_by_agent: &'a [Vec<String>]) -> Self {
        Self {
            table: ItemTable::new(items_by_agent),
            frozen_groups: Vec::new(),
            placed: HashSet::new(),
            references: Vec::new(),
            pinned: HashSet::new(),
            summary: None,
        }
    }

    #[must_use]
    fn remainder(&self) -> Vec<usize> {
        (0..self.table.len())
            .filter(|id| !self.placed.contains(id))
            .collect()
    }

    #[must_use]
    fn complete(&self) -> bool {
        (0..self.table.len()).all(|id| self.placed.contains(&id) || self.pinned.contains(&id))
    }
}

#[derive(Default)]
struct RoundOutcome {
    pub round_rejection: Option<String>,
    /// Per-group/per-entry rejections fed to the next round, each with its typed cause.
    pub rejections: Vec<(FailureClass, String)>,
    pub froze: usize,
    pub accepted_refs: usize,
    pub accepted_summary: bool,
}

/// Id-range check for one member. Text membership is deliberately NOT checked.
fn member_range_error(member: &GroupingMember, table: &ItemTable<'_>) -> Option<String> {
    (member.id >= table.len()).then(|| format!("unknown item id {}", member.id))
}

fn reject(outcome: &mut RoundOutcome, cause: FailureClass, msg: String) {
    outcome.rejections.push((cause, msg));
}

/// Global completeness on the RAW proposal (silent dropout rejects the round), then the summary
/// (first accepted wins), then per-group acceptance, then ungrouped entries and references.
/// Structural only — see [`ItemTable`].
#[expect(clippy::too_many_lines)]
fn process_round(input: GroupingDelta, state: &mut RepairState<'_>) -> RoundOutcome {
    let GroupingDelta {
        summary,
        groups,
        ungrouped,
        references,
    } = input;
    let mut outcome = RoundOutcome::default();

    // Round-level completeness on the RAW proposal: every unfrozen id must appear in a group or the
    // ungrouped list.
    let mut raw: HashSet<usize> = HashSet::new();
    for g in &groups {
        raw.extend(g.members.iter().flat_map(GroupingMember::ids));
    }
    raw.extend(ungrouped.iter().map(|m| m.id));
    for id in 0..state.table.len() {
        if state.placed.contains(&id) || state.pinned.contains(&id) {
            continue;
        }
        if !raw.contains(&id) {
            outcome.round_rejection = Some(format!(
                "item {id} missing from every proposed group and the ungrouped list"
            ));
            return outcome;
        }
    }

    // Summary: first accepted is final.
    if state.summary.is_none() {
        if let Some(s) = summary.as_deref().filter(|s| !s.trim().is_empty()) {
            state.summary = Some(s.trim().to_string());
            outcome.accepted_summary = true;
        } else {
            reject(
                &mut outcome,
                FailureClass::ValidationOther,
                "summary is empty or missing — supply a non-empty summary".to_string(),
            );
        }
    }

    // Per-group acceptance, first placement winning within the round; the telemetry cause is
    // first-wins.
    for (i, group) in groups.into_iter().enumerate() {
        let mut reasons: Vec<String> = Vec::new();
        let mut cause: Option<FailureClass> = None;
        if group.members.is_empty() {
            reasons.push("group has no members".to_string());
            cause.get_or_insert(FailureClass::Membership);
        }
        if group.heading.trim().is_empty() {
            reasons.push("empty heading".to_string());
            cause.get_or_insert(FailureClass::ValidationOther);
        }
        if group.contradiction && distinct_agents(&group, &state.table).len() < 2 {
            reasons.push("contradiction without ≥2 distinct cited agents".to_string());
            cause.get_or_insert(FailureClass::ContradictionAgents);
        }
        // Intra-group duplicate ids are rejected, and a member's collapsed_ids must be in range,
        // unpinned, unplaced, and unique within the group.
        let mut seen: HashSet<usize> = HashSet::new();
        for member in &group.members {
            if !seen.insert(member.id) {
                reasons.push("duplicate member within the group".to_string());
            } else if state.pinned.contains(&member.id) {
                reasons.push(
                    "member has an accepted contradiction reference and must remain ungrouped"
                        .to_string(),
                );
            } else if let Some(msg) = member_range_error(member, &state.table) {
                reasons.push(msg);
            } else if state.placed.contains(&member.id) {
                reasons.push("member already placed in a frozen group".to_string());
            }
            for &cid in &member.collapsed_ids {
                if cid == member.id {
                    reasons.push("collapsed id equals its own member id".to_string());
                } else if !seen.insert(cid) {
                    reasons.push("duplicate collapsed id within the group".to_string());
                } else if state.pinned.contains(&cid) {
                    reasons.push(
                        "collapsed id has an accepted contradiction reference and must remain ungrouped"
                            .to_string(),
                    );
                } else if cid >= state.table.len() {
                    reasons.push(format!("unknown collapsed item id {cid}"));
                } else if state.placed.contains(&cid) {
                    reasons.push("collapsed id already placed in a frozen group".to_string());
                }
            }
        }
        if reasons.is_empty() {
            for member in &group.members {
                state.placed.extend(member.ids());
            }
            state.frozen_groups.push(group);
            outcome.froze += 1;
        } else {
            reject(
                &mut outcome,
                cause.unwrap_or(FailureClass::Membership),
                format!("group {i}: {}", reasons.join("; ")),
            );
        }
    }

    // Ungrouped entries: per-member id-range validation; an already-placed entry is dropped
    // silently.
    for (i, member) in ungrouped.into_iter().enumerate() {
        if let Some(msg) = member_range_error(&member, &state.table) {
            reject(
                &mut outcome,
                FailureClass::Membership,
                format!("ungrouped entry {i}: {msg}"),
            );
        }
    }

    for (i, reference) in references.into_iter().enumerate() {
        if reference.group >= state.frozen_groups.len() {
            reject(
                &mut outcome,
                FailureClass::ValidationOther,
                format!(
                    "reference {i}: unknown frozen group index {}",
                    reference.group
                ),
            );
            continue;
        }
        if state.frozen_groups[reference.group].contradiction {
            continue; // cosmetic duplicate — never a rejection
        }
        if state
            .references
            .iter()
            .any(|r| r.group == reference.group && r.member.id == reference.member.id)
        {
            continue; // already accepted — cosmetic duplicate
        }
        if let Some(msg) = member_range_error(&reference.member, &state.table) {
            reject(
                &mut outcome,
                FailureClass::Membership,
                format!("reference {i}: {msg}"),
            );
            continue;
        }
        if state.placed.contains(&reference.member.id) {
            reject(
                &mut outcome,
                FailureClass::Membership,
                format!("reference {i}: member already placed in a frozen group"),
            );
            continue;
        }
        let mut agents = distinct_agents(&state.frozen_groups[reference.group], &state.table);
        if let Some(agent) = state.table.agent(reference.member.id)
            && !agents.contains(&agent)
        {
            agents.push(agent);
        }
        if agents.len() < 2 {
            reject(
                &mut outcome,
                FailureClass::ContradictionAgents,
                format!("reference {i}: contradiction without ≥2 distinct cited agents"),
            );
            continue;
        }
        state.pinned.insert(reference.member.id);
        state.references.push(reference);
        outcome.accepted_refs += 1;
    }
    outcome
}

/// How the previous round ended, so the next repair section is honest.
#[derive(Clone, Copy, Debug)]
enum PrevRound {
    Transport,
    Parse,
    Processed {
        /// Whether the round accepted anything — distinguishes "partially accepted" from
        /// "rejected".
        accepted: bool,
    },
}

/// The framing sentence for `prev`, selected by index from `synthesis/repair_framing.md` (section
/// order is a contract — reordering silently misselects). A new variant must extend the match arm
/// and the asset.
fn repair_framing(prev: PrevRound, rejections: &[String]) -> String {
    let idx = match prev {
        PrevRound::Transport => 0,
        PrevRound::Parse => 1,
        PrevRound::Processed { accepted: false } => 2,
        PrevRound::Processed { accepted: true } if rejections.is_empty() => 3,
        PrevRound::Processed { accepted: true } => 4,
    };
    crate::prompt::load_prompt_sections("synthesis/repair_framing.md")
        .get(idx)
        .cloned()
        .unwrap_or_default()
}

/// Append the repair-round instructions (delta schema, frozen skeletons, remainder list, previous
/// round's feedback) to the last user message. Append-only: the prefix stays byte-identical across
/// rounds, preserving the KV cache.
fn append_repair_instructions(
    request: &mut ChatRequest,
    round: u32,
    state: &RepairState<'_>,
    rejections: &[String],
    prev: PrevRound,
) {
    let framing = repair_framing(prev, rejections);
    // Section bodies align with the template's newline structure: the rejections slot keeps its
    // conditional leading separator, and the list slots supply the blank line between blocks.
    let mut rejections_section = String::new();
    if !rejections.is_empty() {
        rejections_section.push_str("\nRejected proposals still outstanding (fix these):\n");
        for r in rejections {
            let _ = writeln!(rejections_section, "- {r}");
        }
    }
    let mut frozen_groups_lines = String::new();
    if state.frozen_groups.is_empty() {
        frozen_groups_lines.push_str("- none\n");
    } else {
        for (i, g) in state.frozen_groups.iter().enumerate() {
            let agents = distinct_agents(g, &state.table)
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let representative = g.members.first().map_or_else(
                || "—".to_string(),
                |m| format!("{} (id {})", render_member_line(m, &state.table), m.id),
            );
            let _ = writeln!(
                frozen_groups_lines,
                "- {i}: {:?} [agents {agents}, contradiction: {}] — e.g. {representative}",
                g.heading, g.contradiction,
            );
        }
    }
    let mut remainder_lines = String::new();
    for id in state.remainder() {
        let line = render_member_line(
            &GroupingMember {
                id,
                ..Default::default()
            },
            &state.table,
        );
        let suffix = if state.pinned.contains(&id) {
            " [pinned — accepted contradiction reference; do NOT place in a group]"
        } else {
            ""
        };
        let _ = writeln!(remainder_lines, "- {id}: {line}{suffix}");
    }
    let section = crate::prompt::substitute(
        &crate::prompt::load_prompt("synthesis/repair_round.md"),
        &[
            ("{{round}}", &round.to_string()),
            ("{{framing}}", &framing),
            ("{{rejections_section}}", &rejections_section),
            ("{{frozen_groups_lines}}", &frozen_groups_lines),
            ("{{remainder_lines}}", &remainder_lines),
        ],
    );
    if let Some(last) = request.messages.last_mut() {
        last.content.push_str(&section);
    }
}

fn record_parse_failure(loop_state: &mut RetryLoop, resp: &ChatResponse, err: &anyhow::Error) {
    let rec = RetryFailureRecord::with_metadata(
        FailureClass::Parse,
        err,
        resp.finish_reason.clone(),
        None,
    );
    loop_state.record(rec);
}

/// Run the repair-mode grouping pass: one full synthesis call plus up to N-1 repair rounds (N = 3).
/// Accepted groups freeze and repair rounds propose deltas for the remainder only; termination —
/// zero-progress or budget exhaustion — places every remaining item in the ungrouped section, and
/// fail-open fires only on transport/parse/non-retryable exhaustion or with zero groups ever
/// frozen.
///
/// Validation and parse rejections consume a round immediately (no backoff), transport failures
/// keep the synthesis schedule indexed by the transport-failure count, and a round-1 parse failure
/// permanently converts the run to the repair-delta schema. A round that accepts anything is a
/// SUCCESS, one that accepts nothing a FAILURE with a typed granular cause.
#[expect(clippy::too_many_lines)]
pub(crate) async fn run_grouping_repair(
    ws: &Workspace,
    purpose: &'static str,
    mut request: ChatRequest,
    items_by_agent: &[Vec<String>],
) -> RepairOutcome {
    let _call = crate::agent::registry::NON_AGENT_CALLS.register();
    crate::prompt::prepend_general_context(&mut request.messages, ws).await;
    let policy = RetryPolicy::synthesis();
    let mut loop_state = RetryLoop::new_scoped(&policy, &request);
    let operation_started = Instant::now();
    let mut state = RepairState::new(items_by_agent);
    let mut rejections: Vec<String> = Vec::new();
    let mut prev_round = PrevRound::Processed { accepted: false };
    let mut transport_failures: u32 = 0;

    for round in 1..=policy.max_attempts {
        let attempt_started = Instant::now();
        loop_state.begin_attempt(attempt_started);
        if round > 1 {
            append_repair_instructions(&mut request, round, &state, &rejections, prev_round);
        }
        let resp = match crate::providers::chat_scoped(request.clone()).await {
            Ok(resp) => resp,
            Err(err) => {
                let non_retryable = !err.class.is_retryable();
                loop_state.record(err.record);
                if non_retryable {
                    break;
                }
                // A dead pin does not get the rest of the ladder (see `providers::selection`).
                loop_state.retarget_after_failure(err.class, &mut request);
                transport_failures += 1;
                if round < policy.max_attempts
                    && let Err(FailureClass::Shutdown) =
                        loop_state.sleep_between(transport_failures).await
                {
                    break;
                }
                prev_round = PrevRound::Transport;
                continue;
            }
        };
        let raw = resp.text_or_empty();
        // A tool-call response parses as empty text — classify it explicitly so the retry trail
        // shows it.
        if !resp.tool_calls.is_empty() {
            let err = anyhow::anyhow!("grouping response returned a tool call instead of JSON");
            record_parse_failure(&mut loop_state, &resp, &err);
            prev_round = PrevRound::Parse;
            continue;
        }
        let parsed: Result<GroupingDelta, _> = if round == 1 {
            crate::util::json::parse_fenced_json::<GroupingOutput>(raw).map(|o| GroupingDelta {
                summary: Some(o.summary),
                groups: o.groups,
                ungrouped: o.ungrouped,
                references: Vec::new(),
            })
        } else {
            crate::util::json::parse_fenced_json::<GroupingDelta>(raw)
        };
        let outcome = match parsed {
            Ok(input) => {
                let outcome = process_round(input, &mut state);
                // Deliver the previous round's rejection feedback, then replace it with this
                // round's. A transport or parse failure never clears it.
                rejections.clear();
                if let Some(msg) = &outcome.round_rejection {
                    rejections.push(msg.clone());
                }
                rejections.extend(outcome.rejections.iter().map(|(_, msg)| msg.clone()));
                outcome
            }
            Err(e) => {
                record_parse_failure(&mut loop_state, &resp, &e);
                prev_round = PrevRound::Parse;
                continue;
            }
        };
        // A round that accepted anything is a success, recorded per-round through the per-call
        // path.
        let accepted = outcome.froze > 0 || outcome.accepted_refs > 0 || outcome.accepted_summary;
        prev_round = PrevRound::Processed { accepted };
        if accepted {
            crate::stats::record_llm_success(&request, attempt_started, round, &resp);
        }
        // Typed granular cause: completeness (round-level) or the first per-group/per-entry cause.
        let cause = if outcome.round_rejection.is_some() {
            FailureClass::Completeness
        } else {
            outcome
                .rejections
                .first()
                .map_or(FailureClass::ValidationOther, |(c, _)| *c)
        };
        tracing::debug!(
            purpose,
            workspace = %ws.name,
            round,
            accepted,
            froze = outcome.froze,
            refs = outcome.accepted_refs,
            summary = outcome.accepted_summary,
            rejections = outcome.rejections.len(),
            cause = cause.label(),
            "Grouping synthesis repair round",
        );
        // A parsed round that accepted NOTHING is a failure with the typed cause, so a later
        // Fallback never mislabels the operation as `transport`/`retry_attempts=0`.
        if !accepted {
            let detail = if rejections.is_empty() {
                "round accepted nothing (zero-progress; no validation rejections)".to_string()
            } else {
                rejections.join("; ")
            };
            let err = anyhow::anyhow!("grouping validation failed: {detail}");
            let rec =
                RetryFailureRecord::with_metadata(cause, &err, resp.finish_reason.clone(), None);
            loop_state.record(rec);
        }
        if state.complete() {
            break; // every item is frozen or pinned — nothing left to place
        }
        if round > 1 && outcome.froze == 0 && outcome.accepted_refs == 0 {
            break; // zero-progress repair round — stop immediately
        }
    }

    if state.frozen_groups.is_empty() {
        tracing::warn!(
            purpose,
            workspace = %ws.name,
            attempts = policy.max_attempts,
            "Grouping synthesis exhausted — writing deterministic fail-open output",
        );
        // A Fallback with an empty failure trail would be classified
        // `transport`/`retry_attempts=0`.
        if !loop_state.has_failures() {
            let detail = if state.summary.is_some() {
                "operation exhausted after accepting only a summary — no groups ever frozen"
            } else {
                "operation exhausted with no accepted output"
            };
            let rec = RetryFailureRecord::new_simple(
                FailureClass::ValidationOther,
                &anyhow::anyhow!("{detail}"),
                None,
            );
            // Trail-only: no HTTP attempt failed here — no llm_failures row.
            loop_state.record_trail_only(rec);
        }
        let final_class = loop_state.final_class();
        let exhausted = crate::retry::RetryExhausted::new(loop_state.into_failures(), final_class);
        crate::stats::record_llm_failure(&request, operation_started, &exhausted);
        return RepairOutcome::Fallback;
    }
    let ungrouped: Vec<GroupingMember> = state
        .remainder()
        .into_iter()
        .map(|id| GroupingMember {
            id,
            ..Default::default()
        })
        .collect();
    tracing::debug!(
        purpose,
        workspace = %ws.name,
        groups = state.frozen_groups.len(),
        ungrouped = ungrouped.len(),
        "Grouping synthesis repaired",
    );
    RepairOutcome::Repaired {
        output: GroupingOutput {
            summary: state.summary.unwrap_or_default(),
            groups: state.frozen_groups,
            ungrouped,
        },
        references: state.references,
    }
}

/// Max output tokens for a grouping pass: 16K, the floor for claim-length rounds (8K truncated
/// 36-issue rounds).
const GROUPING_MAX_TOKENS: u32 = 16_000;

/// Build a grouping/synthesis chat request for a role (its own model and reasoning effort — no
/// separate grouping model). A grouping pass has no conversation of its own, so the call picks its
/// provider from the top of the model's priority list.
pub(crate) fn grouping_request(
    ws: &Workspace,
    role: Role,
    role_name: Option<&str>,
    system: &str,
    user: &str,
    purpose: &'static str,
    agent_prefix: &str,
) -> ChatRequest {
    let derived = crate::agent::role_chat_params(role);
    let slot = crate::config::ModelSlot::of(role);
    let provider = crate::providers::selection::pick(slot, &derived.model);
    ChatRequest {
        messages: vec![ChatMessage::system(system), ChatMessage::user(user)],
        tools: None,
        model: derived.model,
        slot,
        max_tokens: Some(GROUPING_MAX_TOKENS),
        reasoning_effort: derived.reasoning_effort,
        provider,
        meta: Some(ChatRequestMeta {
            purpose,
            agent_id: format!("{agent_prefix}_{}", crate::generate_suffix()),
            role: role.as_str().to_string(),
            usage_role: role_name.map(str::to_string),
            usage_user: String::new(),
            workspace: ws.name.clone(),
            ticket_id: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Collapse semantics: a representative places every collapsed id, and the distinct-agent count
    /// includes the collapsed agents.
    #[test]
    fn collapsed_ids_freeze_place_and_count() {
        let items = vec![
            vec!["a".to_string()],
            vec!["b".to_string()],
            vec!["c".to_string()],
        ];
        let mut state = RepairState::new(&items);

        // Ids 1 and 2 are covered ONLY via collapsed_ids on representative 0.
        let outcome = process_round(
            GroupingDelta {
                summary: Some("s".to_string()),
                groups: vec![GroupingGroup {
                    heading: "G".to_string(),
                    contradiction: false,
                    members: vec![GroupingMember {
                        id: 0,
                        collapsed_ids: vec![1, 2],
                    }],
                }],
                ungrouped: Vec::new(),
                references: Vec::new(),
            },
            &mut state,
        );
        assert!(outcome.round_rejection.is_none());
        assert!(outcome.rejections.is_empty());
        assert_eq!(outcome.froze, 1);
        assert!(state.remainder().is_empty());
        assert_eq!(
            distinct_agents(&state.frozen_groups[0], &state.table),
            vec![0, 1, 2]
        );

        let items2 = vec![vec!["a".to_string()], vec!["b".to_string()]];
        let mut state2 = RepairState::new(&items2);
        let outcome = process_round(
            GroupingDelta {
                summary: Some("s".to_string()),
                groups: vec![GroupingGroup {
                    heading: "G".to_string(),
                    contradiction: false,
                    members: vec![GroupingMember {
                        id: 0,
                        collapsed_ids: vec![1],
                    }],
                }],
                ungrouped: vec![GroupingMember {
                    id: 1,
                    ..Default::default()
                }],
                references: Vec::new(),
            },
            &mut state2,
        );
        assert!(outcome.round_rejection.is_none());
        assert!(outcome.rejections.is_empty());
        assert_eq!(outcome.froze, 1);
        assert!(state2.remainder().is_empty());
    }

    /// A rejected group's telemetry cause is first-wins over the guard order, defaulting to
    /// `Membership` for member/collapsed-id rejections.
    #[test]
    fn group_rejection_cause_is_first_wins() {
        let items = vec![vec!["a".to_string()]];
        let member = |id| GroupingMember {
            id,
            collapsed_ids: Vec::new(),
        };
        let group =
            |heading: &str, contradiction: bool, members: Vec<GroupingMember>| GroupingGroup {
                heading: heading.to_string(),
                contradiction,
                members,
            };
        let cases = [
            // Empty group: the membership guard wins over the empty heading.
            (
                group("", false, Vec::new()),
                vec![member(0)],
                FailureClass::Membership,
            ),
            // Empty heading is checked before the contradiction guard.
            (
                group(" ", true, vec![member(0)]),
                Vec::new(),
                FailureClass::ValidationOther,
            ),
            (
                group("G", true, vec![member(0)]),
                Vec::new(),
                FailureClass::ContradictionAgents,
            ),
            // Member-only rejection has no guard cause, so it defaults to Membership.
            (
                group("G", false, vec![member(0), member(0)]),
                Vec::new(),
                FailureClass::Membership,
            ),
        ];
        for (group, ungrouped, expected) in cases {
            let mut state = RepairState::new(&items);
            let outcome = process_round(
                GroupingDelta {
                    summary: Some("s".to_string()),
                    groups: vec![group],
                    ungrouped,
                    references: Vec::new(),
                },
                &mut state,
            );
            assert!(outcome.round_rejection.is_none());
            assert_eq!(outcome.rejections.len(), 1);
            assert_eq!(outcome.rejections[0].0, expected);
        }
    }

    /// The marker set pairwise-distinguishes the five framings, so no reorder or swap can change
    /// which sentence reaches the model.
    #[test]
    fn repair_framing_mapping_is_pinned() {
        let rejections =
            vec!["item 1 missing from every proposed group and the ungrouped list".to_string()];
        let variants: [(PrevRound, &[String], &str); 5] = [
            (PrevRound::Transport, &[], "transport"),
            (PrevRound::Parse, &[], "parsed"),
            (PrevRound::Processed { accepted: false }, &[], "rejected"),
            (
                PrevRound::Processed { accepted: true },
                &[],
                "still need placement",
            ),
            (
                PrevRound::Processed { accepted: true },
                &rejections,
                "partially",
            ),
        ];
        let mut seen = HashSet::new();
        for (prev, outstanding, keyword) in variants {
            let framing = repair_framing(prev, outstanding);
            assert!(
                framing.contains(keyword),
                "framing for {prev:?} lost its disposition keyword {keyword:?}"
            );
            assert!(
                seen.insert(framing),
                "framings must be pairwise distinct for {prev:?}"
            );
        }
    }

    /// A repair round that accepts only a contradiction reference is progress: the next round
    /// still runs and groups the remaining unpinned item instead of leaving it ungrouped.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_reference_only_repair_round_keeps_going() {
        crate::util::test::init_test_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(r#"{"summary":"s","groups":[{"heading":"G","members":[{"id":0}]}],"ungrouped":[{"id":1},{"id":2}]}"#)
                .ok(r#"{"groups":[],"ungrouped":[{"id":1},{"id":2}],"references":[{"group":0,"member":{"id":1}}]}"#)
                .ok(r#"{"groups":[{"heading":"H","members":[{"id":2}]}]}"#),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let ws = crate::workspace::test_ws("/tmp/mahbot-test-consensus-reference-progress");
        let request = grouping_request(
            &ws,
            crate::Role::Analyst,
            None,
            "system",
            "user",
            "test_grouping",
            "grouping",
        );
        let items = vec![
            vec!["a".to_string()],
            vec!["b".to_string(), "c".to_string()],
        ];
        let outcome = run_grouping_repair(&ws, "test_grouping", request, &items).await;
        let RepairOutcome::Repaired { output, references } = outcome else {
            panic!("a repaired grouping is expected");
        };
        assert_eq!(
            fake.request_messages.lock().unwrap().len(),
            3,
            "round 3 must run after a reference-only round 2"
        );
        let headings: Vec<&str> = output.groups.iter().map(|g| g.heading.as_str()).collect();
        assert_eq!(headings, ["G", "H"]);
        let ungrouped: Vec<usize> = output.ungrouped.iter().map(|m| m.id).collect();
        assert_eq!(ungrouped, [1]);
        assert_eq!(references.len(), 1);
        assert_eq!(references[0].member.id, 1);
    }
}
