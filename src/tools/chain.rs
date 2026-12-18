//! A `dispatch` chain: one call whose answer travels through more addressees before coming back.
//!
//! `for` belongs to the owner's Assistant alone: it names where a step's answer goes next, in the
//! same shape as the call minus `message`, and may nest its own `for` — the call is step one, so
//! ten steps is nine nested.
//!
//! A step's durable record is its pending envelope in `pending_jobs` for a branch launch or a
//! worker-branch step with no round of its own, and its `jobs` row for a worker round; the chain
//! mark is derived from that record.
//!
//! A step that names no `place` works in the folder the nearest earlier step that named one moved
//! the chain to — the outer call included — handed on in the form the next step resolves (a
//! workspace name, a `personal:<user>` key or a canonical path), so no step is refused over an
//! earlier step's spelling.
//!
//! The hand-off is the durability boundary: an unanswered step continues from where it was, one
//! that answered without committing its hand-off is replayed, and [`record_id`] keeps a replay from
//! forking the chain.
//!
//! A failing step ends the chain with one step-numbered failure to the caller; only the final
//! answer comes back. Ending is loud except for an owner stop and a freeze cut ([`stop_quietly`]).

use anyhow::{Context as _, Result, bail};

use crate::Workspace;
use crate::launch::{Chain, MAX_STEPS, Step, record_id};
use crate::outcome::Outcome;
use crate::tools::delegation::Provenance;
use crate::tools::send::{Addressee, Argument, FOR_ARG};
use crate::work_unit::WorkUnit;

/// Marks a suppressed chain apart from a delivering one.
const SUPPRESSED_MARKER: &[u8] = b"suppressed";

/// The chain's id, derived from the call: a re-issue resumes the chain it started.
#[must_use]
pub(crate) fn id_of(
    task: &str,
    workspace: &str,
    outer: &Step,
    next: &[Step],
    suppressed: bool,
) -> String {
    use sha2::{Digest as _, Sha256};
    use std::fmt::Write as _;
    let mut hasher = Sha256::new();
    // The workspace is part of the identity: two identical dispatches in different workspaces
    // are two chains.
    hasher.update((workspace.len() as u64).to_le_bytes());
    hasher.update(workspace.as_bytes());
    hasher.update(task.as_bytes());
    // Length-prefixed, and only when on, so a delivering call's id is unchanged.
    if suppressed {
        hasher.update((SUPPRESSED_MARKER.len() as u64).to_le_bytes());
        hasher.update(SUPPRESSED_MARKER);
    }
    // Canonicalised and only when carried, so a call without a schema keeps its id.
    let schemas = std::iter::once(outer)
        .chain(next)
        .any(|step| step.extract.is_some());
    for step in std::iter::once(outer).chain(next) {
        for part in [
            Some(step.addressee.as_str()),
            step.place.as_deref(),
            step.branch.as_deref(),
            step.name.as_deref(),
        ] {
            match part {
                Some(part) => {
                    hasher.update((part.len() as u64).to_le_bytes());
                    hasher.update(part.as_bytes());
                }
                None => hasher.update(u64::MAX.to_le_bytes()),
            }
        }
        if schemas {
            match step.extract.as_ref() {
                Some(extract) => {
                    let canonical = extract.canonical();
                    hasher.update((canonical.len() as u64).to_le_bytes());
                    hasher.update(canonical.as_bytes());
                }
                None => hasher.update(u64::MAX.to_le_bytes()),
            }
        }
    }
    let mut id = String::with_capacity(16);
    for byte in hasher.finalize().iter().take(8) {
        // Writing into a `String` cannot fail.
        let _ = write!(id, "{byte:02x}");
    }
    id
}

/// Read `for` into the steps after the call.
pub(crate) fn parse(value: &serde_json::Value) -> Result<Vec<Step>> {
    let mut steps = Vec::new();
    let mut level = value.clone();
    loop {
        let object = as_object(&level)?;
        steps.push(step_from(&object)?);
        if steps.len() >= MAX_STEPS {
            bail!(
                "usage: a chain is at most {MAX_STEPS} steps — the call itself is step one, so `for` \
                 may nest at most {} deep",
                MAX_STEPS - 1
            );
        }
        match object.get(FOR_ARG) {
            None | Some(serde_json::Value::Null) => return Ok(steps),
            Some(next) => level = next.clone(),
        }
    }
}

/// The one refusal a malformed `for` value gets.
const SHAPE: &str = "usage: `for` must be a JSON object with an `addressee` and, when that \
                     addressee needs them, `place`, `branch` or `name`";

/// Every key one step may carry, `for` included.
const STEP_KEYS: [&str; 6] = [
    "addressee",
    "place",
    "branch",
    "name",
    FOR_ARG,
    crate::extract::ARG,
];

fn as_object(value: &serde_json::Value) -> Result<serde_json::Map<String, serde_json::Value>> {
    let object = match value {
        serde_json::Value::Object(map) => Some(map.clone()),
        // The command line carries the value as one flag: JSON text is the same value.
        serde_json::Value::String(text) => match serde_json::from_str(text) {
            Ok(serde_json::Value::Object(map)) => Some(map),
            _ => None,
        },
        _ => None,
    };
    object.ok_or_else(|| anyhow::anyhow!(SHAPE))
}

fn step_from(object: &serde_json::Map<String, serde_json::Value>) -> Result<Step> {
    for key in object.keys() {
        if !STEP_KEYS.contains(&key.as_str()) {
            bail!(
                "usage: `for` has no `{key}` — a step names an `addressee` and, when that addressee \
                 needs them, its `place`, `branch` or `name`, plus its own `for` and `extract`"
            );
        }
    }
    let raw = object
        .get("addressee")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "usage: every `for` step needs an `addressee` — `worker`, `worker_branch` or `role`"
            )
        })?;
    let addressee = Addressee::parse(raw).ok_or_else(|| {
        anyhow::anyhow!(
            "usage: `{raw}` is not an address — a chain step is `worker`, `worker_branch` or `role`"
        )
    })?;
    // The three addresses a chain cannot use.
    match addressee {
        Addressee::Worker | Addressee::WorkerBranch | Addressee::Role => {}
        Addressee::Guest => bail!(
            "usage: a `guest` address cannot be a chain step — nothing comes back from it, so the \
             chain could not continue"
        ),
        Addressee::Assistant => bail!(
            "usage: `assistant` cannot be a chain step — it is the conversation the chain answers \
             to, not an agent a step hands its answer to"
        ),
        Addressee::Manager => bail!(
            "usage: `manager` cannot be a chain step — a Manager turn may end with no answer at \
             all, which would stall the chain forever"
        ),
    }
    let text = |key: &str| -> Result<Option<String>> {
        match object.get(key) {
            None | Some(serde_json::Value::Null) => Ok(None),
            // An empty value is an absent one, as an empty command-line flag is.
            Some(serde_json::Value::String(value)) if value.trim().is_empty() => Ok(None),
            Some(serde_json::Value::String(value)) => Ok(Some(value.trim().to_string())),
            Some(_) => bail!("usage: `{key}` of a chain step must be a string"),
        }
    };
    let step = Step {
        addressee,
        place: text("place")?,
        branch: text("branch")?,
        name: text("name")?,
        // Validated whole before anything runs.
        extract: match object.get(crate::extract::ARG) {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => Some(crate::extract::Extract::from_arg(value)?),
        },
    };
    // The command line's per-address argument rules.
    let given = |arg: Argument| match arg {
        Argument::Place => step.place.is_some(),
        Argument::Branch => step.branch.is_some(),
        Argument::Name => step.name.is_some(),
    };
    for arg in Argument::ALL {
        if given(arg) && !addressee.takes(arg) {
            bail!(
                "usage: `{}` is not an argument of the `{}` address",
                arg.as_str(),
                addressee.as_str()
            );
        }
    }
    for required in addressee.requires() {
        // A chain step is a branch, never a bare conversation: one that names no `branch` gets the
        // deterministic name its chain and step number give it ([`step_branch`]), so the name is
        // never required of a step.
        if required == Argument::Branch {
            continue;
        }
        if !given(required) {
            bail!(
                "usage: a `{}` chain step needs `{}`",
                addressee.as_str(),
                required.as_str()
            );
        }
    }
    Ok(step)
}

/// Refuse a chain that cannot run before anything starts; later breakage ends it at that step.
pub(crate) async fn precheck(outer: &Step, next: &[Step]) -> Result<()> {
    let total = next.len() + 1;
    let mut inherited = None;
    for (index, step) in std::iter::once(outer).chain(next).enumerate() {
        check(step, index + 1, total, inherited.as_deref()).await?;
        inherited = inherited_after(step, inherited);
    }
    Ok(())
}

/// The folder a step names, blank counting as none.
fn named_place(step: &Step) -> Option<&str> {
    step.place
        .as_deref()
        .map(str::trim)
        .filter(|place| !place.is_empty())
}

/// The folder the steps after `step` inherit.
fn inherited_after(step: &Step, inherited: Option<String>) -> Option<String> {
    named_place(step).map_or(inherited, |place| Some(address_of(place)))
}

/// A named folder in the form later steps resolve: name or `personal:<user>` as written, else
/// canonical path.
fn address_of(place: &str) -> String {
    let place = place.trim();
    let expanded = crate::util::expand_tilde(place);
    if expanded.is_absolute() {
        crate::stored_workspace_path(&expanded)
            .to_string_lossy()
            .into_owned()
    } else {
        place.to_string()
    }
}

async fn check(step: &Step, index: usize, total: usize, inherited: Option<&str>) -> Result<()> {
    match step.addressee {
        Addressee::Worker => {}
        Addressee::WorkerBranch => {
            // An unnamed step runs on the name its chain gives it, which the grammar cannot refuse.
            if let Some(branch) = step.branch.as_deref() {
                crate::custom_role::validate_branch(branch, "a worker branch")?;
            }
        }
        Addressee::Role => {
            let name = step.name.as_deref().unwrap_or_default();
            anyhow::ensure!(
                crate::custom_role::get(name).await?.is_some(),
                "usage: no custom role named '{name}' — a chain step must name an existing role"
            );
            if let Some(identifier) = step.branch.as_deref() {
                crate::custom_role::validate_branch(identifier, "a custom role branch")?;
            }
        }
        other => bail!("usage: `{}` cannot be a chain step", other.as_str()),
    }
    place_of(
        step,
        inherited,
        Provenance::Inherited {
            at: (index, total),
            runs: runs_as(step),
        },
    )
    .await?;
    Ok(())
}

/// The folder a step works in: named, inherited, or `None` (the chain's own workspace) for a worker
/// with neither. `provenance` voices an inherited refusal.
async fn place_of(
    step: &Step,
    inherited: Option<&str>,
    provenance: Provenance<'_>,
) -> Result<Option<Workspace>> {
    match step.addressee {
        Addressee::Worker | Addressee::WorkerBranch => match (named_place(step), inherited) {
            (Some(raw), _) => {
                crate::tools::delegation::resolve(
                    crate::tools::delegation::DelegationKind::Worker,
                    &serde_json::json!({ "place": raw }),
                    None,
                )
                .await
            }
            (None, Some(address)) => {
                crate::tools::delegation::resolve_inherited(address, provenance)
                    .await
                    .map(Some)
            }
            (None, None) => Ok(None),
        },
        Addressee::Role => crate::launch::launch_workspace(named_place(step).or(inherited))
            .await
            .map(Some),
        other => bail!("usage: `{}` cannot be a chain step", other.as_str()),
    }
}

/// What a step runs as, named in a folder refusal.
fn runs_as(step: &Step) -> &'static str {
    match step.addressee {
        Addressee::Assistant => "your own assistant",
        Addressee::Worker => "a worker",
        Addressee::WorkerBranch => "a worker branch",
        Addressee::Manager => "a manager",
        Addressee::Role => "a role",
        Addressee::Guest => "a guest's assistant",
    }
}

/// The branch a step runs on when it names none: one deterministic name per (chain, step), so a
/// re-issued chain continues the same branches instead of starting new ones, and a branch that was
/// swept simply starts fresh under the same name. The grammar of
/// [`crate::custom_role::validate_branch`] holds: ASCII alphanumerics and hyphens.
#[must_use]
pub(crate) fn step_branch(chain_id: &str, step: usize) -> String {
    let head: String = chain_id.chars().take(8).collect();
    format!("c-{head}-{step}")
}

/// The branch this step runs on: the one it names, or the deterministic one its chain and number
/// give it. A step is a branch, never the role's own memory.
#[must_use]
fn branch_of(chain: &Chain) -> String {
    match chain
        .current
        .branch
        .as_deref()
        .map(str::trim)
        .filter(|branch| !branch.is_empty())
    {
        Some(branch) => branch.to_string(),
        None => step_branch(&chain.id, chain.step),
    }
}

/// Start a chain: dispatch step one and answer with what will happen.
pub(crate) async fn start(chain: Chain, origin: &Workspace) -> Result<String> {
    // A command-line chain names its id in acknowledgements; an agent's own opens none.
    let id = crate::agent::tool_command_line().then_some(chain.id.as_str());
    // A re-issued call finds the chain it already started and says so instead of dispatching again.
    match crate::jobs::chain_has_records(&chain.id, 1..=chain.total()).await {
        Some(false) => {}
        Some(true) => {
            return Ok(crate::jobs::acknowledged(
                format!(
                    "The chain of {} steps this call describes is already in flight{}",
                    chain.total(),
                    crate::jobs::arrival(
                        chain.suppressed,
                        "its final answer",
                        Some("its final answer will arrive as the last step's own message")
                    )
                ),
                id,
            ));
        }
        // The read failed: a second copy is worse than nothing, and claiming a start would be a
        // lie.
        None => bail!(
            "the chain could not be checked for one already in flight, so nothing was sent — try \
             again"
        ),
    }
    // The record row is written before step one leaves; a re-issued identical chain re-arms it and
    // clears its previous launch snapshots, so failing to open it must not let a stale one be
    // reused by the deterministic step ids.
    crate::jobs::open_chain_record(&chain).await?;
    let message = first_message(&chain);
    if let Err(e) = dispatch(&chain, &message, origin).await {
        // A frozen workspace is not a failure: `dispatch` settles the chain as stopped first.
        if crate::launch::is_paused(&e) {
            return Err(e);
        }
        // Nothing will answer this id, so its record must not read as running.
        crate::jobs::settle_record(&chain.id, Outcome::Failed, Some(&e.to_string())).await;
        return Err(e);
    }
    Ok(crate::jobs::acknowledged(
        format!(
            "Chain of {} steps started on branch '{}'{}",
            chain.total(),
            branch_of(&chain),
            crate::jobs::arrival(
                chain.suppressed,
                "its final answer",
                Some("only the final answer will arrive, as the last step's own message")
            )
        ),
        id,
    ))
}

/// The message step one receives: the task, where in the chain it is, and that its answer
/// continues.
fn first_message(chain: &Chain) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt("chain_first.md"),
        &[
            ("{{step}}", &chain.step.to_string()),
            ("{{total}}", &chain.total().to_string()),
            ("{{task}}", &chain.task),
            (
                "{{next}}",
                &chain.next.first().map_or_else(String::new, Step::label),
            ),
        ],
    )
}

/// The message a later step receives: the original task, the previous step's whole answer, and
/// where it is.
fn later_message(chain: &Chain, producer: &str, answer: &str) -> String {
    let asset = if chain.next.is_empty() {
        "chain_last.md"
    } else {
        "chain_next.md"
    };
    crate::prompt::substitute(
        &crate::prompt::load_prompt(asset),
        &[
            ("{{step}}", &chain.step.to_string()),
            ("{{total}}", &chain.total().to_string()),
            ("{{task}}", &chain.task),
            ("{{producer}}", producer),
            ("{{answer}}", answer),
            (
                "{{next}}",
                &chain.next.first().map_or_else(String::new, Step::label),
            ),
        ],
    )
}

/// Dispatch one step's address through the launch authority that addressee already has.
pub(crate) async fn dispatch(chain: &Chain, message: &str, origin: &Workspace) -> Result<()> {
    let step = &chain.current;
    let place = place_of(
        step,
        chain.inherited.as_deref(),
        Provenance::Inherited {
            at: (chain.step, chain.total()),
            runs: runs_as(step),
        },
    )
    .await?;
    let dispatched = match step.addressee {
        // A step starts its own conversation, so every working step is a named branch: an unnamed
        // `worker` step runs on the deterministic name its chain and step number give it, so a
        // re-issued chain continues the same branch.
        Addressee::Worker | Addressee::WorkerBranch => {
            crate::launch::worker_branch(
                origin,
                &branch_of(chain),
                message,
                place.as_ref(),
                None,
                None,
                Some(chain),
                // The chain record owns the step's schema, so the launch carries none: two carriers
                // could disagree.
                None,
                // Only the chain's FINAL answer is suppressed: a step hands on whatever the caller
                // asked.
                false,
            )
            .await
            .map(|_| ())
        }
        Addressee::Role => {
            // `place_of` always resolves a role's folder, so the chain's own is never reached here.
            let workspace = place.as_ref().unwrap_or(origin);
            // A step is a branch, not the role's memory: an unnamed one runs on the name its chain
            // gives it, so the role's own conversation is never drafted into a chain.
            let branch = branch_of(chain);
            crate::launch::custom_role(
                step.name.as_deref().unwrap_or_default(),
                message,
                Some(&branch),
                workspace,
                crate::launch::in_pipeline_stage().then_some(origin),
                None,
                None,
                Some(chain),
                // The chain record owns the step's schema — see the worker-branch arm.
                None,
                // Only the FINAL answer is suppressed: a step hands on whatever the caller asked.
                false,
            )
            .await
            .map(|_| ())
        }
        other => bail!("usage: `{}` cannot be a chain step", other.as_str()),
    };
    // A frozen workspace stops the chain instead of failing a step: nothing failed, and the pause
    // is read live.
    if let Err(e) = &dispatched
        && crate::launch::is_paused(e)
    {
        stop_quietly(chain).await;
    }
    dispatched
}

/// Hand one step's answer on: dispatch the next step or deliver the final answer. `conversation` is
/// the session that produced it. Returns whether the step record was consumed (or its chain
/// ended); `false` keeps the step record for a later replay when its notice could not be queued
/// durably.
async fn hand_on(chain: &Chain, answer: &str, conversation: Option<&str>) -> bool {
    // A chain already terminal never hands on again: reconcile its stored outcome and consume the
    // leftover step record. A read that failed proves nothing, so it stops the hand-off too.
    match reconcile_settled(chain, &record_id(&chain.id, chain.step), conversation).await {
        crate::jobs::LaunchReconcile::Unanswered => {}
        crate::jobs::LaunchReconcile::Settled => return true,
        crate::jobs::LaunchReconcile::Kept => return false,
    }
    // Any other way the records disappear is said out loud; a read failure is not, since delivering
    // is safe.
    if crate::jobs::chain_has_records(&chain.id, 1..=chain.total()).await == Some(false) {
        return fail(
            chain,
            "the chain's records are gone — there is nothing left to hand the answer to",
        )
        .await;
    }
    let Some(next) = chain.next.first() else {
        // The final answer is the chain's outcome and is final here, before the envelope wraps it.
        if let Some(conversation) = conversation
            && let Err(e) = crate::jobs::attach_conversation(&chain.id, conversation).await
        {
            tracing::warn!(
                chain = %chain.id,
                error = %e,
                "Failed to record the chain's answering conversation",
            );
        }
        crate::jobs::settle_record_answered(&chain.id, Outcome::Done, Some(answer)).await;
        if !chain.suppressed && !deliver(chain, answer).await {
            // The answer never reached the caller: keep the step record for the next replay.
            return false;
        }
        consume(chain).await;
        return true;
    };
    // The hand-off is idempotent: a replayed step finds the next step's record and leaves it.
    if crate::jobs::chain_has_records(&chain.id, [chain.step + 1]).await == Some(true) {
        consume(chain).await;
        return true;
    }
    let producer = chain.current.label();
    let mut next_chain = chain.clone();
    next_chain.current = next.clone();
    next_chain.step += 1;
    next_chain.next = chain.next[1..].to_vec();
    // The next step works in the folder this one named, or in the one the chain already had.
    next_chain.inherited = inherited_after(&chain.current, chain.inherited.clone());
    let message = later_message(&next_chain, &producer, answer);
    let origin = match origin(&next_chain).await {
        Ok(origin) => origin,
        Err(e) => return fail(&next_chain, &e.to_string()).await,
    };
    if let Err(e) = dispatch(&next_chain, &message, &origin).await {
        // A pause between steps is a stop, not a failure: nothing was dispatched.
        if crate::launch::is_paused(&e) {
            return false;
        }
        return fail(&next_chain, &e.to_string()).await;
    }
    // The next step's record is durable before this one is consumed, so a replay finds it.
    consume(chain).await;
    true
}

/// What a step's turn came to: its answer, or none plus why. `conversation` is the session that
/// produced it; a turn with no answer is a chain failure, and `reason` says why. Returns whether
/// the step record was consumed or its chain ended (`false` keeps it for a later replay).
pub(crate) async fn settle(
    chain: &Chain,
    conversation: Option<&str>,
    answer: Option<&str>,
    reason: &str,
) -> bool {
    match answer {
        Some(answer) if !answer.trim().is_empty() => {
            // A JSON step hands JSON on; a failed transformation forwards the whole answer, and a
            // stop meanwhile is caught by `hand_on`.
            let answer = crate::extract::answer_as_json(
                chain.current.extract.as_ref(),
                &crate::extract::StepContext {
                    role: chain.current.role(),
                    usage_role: chain.current.custom_role_name(),
                    usage_user: (chain.current.role() == crate::Role::Assistant)
                        .then_some(chain.user.as_str()),
                    workspace: &chain.workspace,
                    conversation,
                    parent: Some(WorkUnit::Chain {
                        id: chain.id.clone(),
                        label: chain.task.clone(),
                    }),
                },
                answer,
            )
            .await;
            hand_on(chain, &answer, conversation).await
        }
        _ => fail(chain, reason).await,
    }
}

/// The step is over: its record goes and its conversation stops being a chain step.
async fn consume(chain: &Chain) {
    if let Err(e) = crate::jobs::delete_chain_step(&record_id(&chain.id, chain.step)).await {
        tracing::warn!(
            chain = %chain.id,
            step = chain.step,
            error = %e,
            "Failed to consume a chain step's record",
        );
    }
}

/// Re-deliver a settled chain's final answer when the stop came between settling the chain record
/// and delivering it: the answer is already stored, so nothing re-runs. `false` when the notice
/// could not be queued durably and the step record must stay for a later replay.
pub(crate) async fn redeliver_final(chain: &Chain, answer: &str) -> bool {
    if chain.suppressed || answer.trim().is_empty() {
        return true;
    }
    deliver(chain, answer).await
}

/// Deliver one message to the caller in the envelope the step's addressee already uses. `false`
/// when the durable queue write failed, so the caller keeps the step record for a later replay.
async fn deliver(chain: &Chain, message: &str) -> bool {
    // An unresolvable chain workspace is named by its durable address instead.
    let origin = origin(chain).await.unwrap_or_else(|_| Workspace {
        name: chain.workspace.clone(),
        path: chain.workspace.clone(),
        ..Workspace::default()
    });
    let (folder, root) = step_place(&chain.current, Some(chain), &origin).await;
    // The envelope names the branch the step actually ran on, which an unnamed step only learns
    // from its chain.
    let mut step = chain.current.clone();
    step.branch = Some(branch_of(chain));
    let record = crate::launch::record_id(&chain.id, chain.step);
    if let Err(e) = crate::agent::message_router::deliver_chain_message(
        &step,
        message,
        &folder,
        &root,
        Some(&record),
    )
    .await
    {
        tracing::warn!(
            chain = %chain.id,
            step = chain.step,
            error = %e,
            "Failed to queue the chain's message — keeping the step for replay",
        );
        return false;
    }
    true
}

/// Reconcile a step whose chain record is already terminal: deliver a final answer or failure
/// notice that never reached its destination, retire a failed chain and consume the step.
/// `Unanswered` while the chain is still running (or has no record), `Kept` when the notice could
/// not be queued durably (the step stays for a later replay), `Settled` when the step is done.
pub(crate) async fn reconcile_settled(
    chain: &Chain,
    step_record: &str,
    conversation: Option<&str>,
) -> crate::jobs::LaunchReconcile {
    let state = match crate::jobs::chain_record_state(&chain.id).await {
        Ok(Some(state)) => state,
        Ok(None) => return crate::jobs::LaunchReconcile::Unanswered,
        Err(_) => return crate::jobs::LaunchReconcile::Kept,
    };
    if state.status == Outcome::Running.as_str() {
        return crate::jobs::LaunchReconcile::Unanswered;
    }
    if state.status == Outcome::Stopped.as_str() {
        end_quietly(&chain.id).await;
        return crate::jobs::LaunchReconcile::Settled;
    }
    let notice_known =
        crate::agent::message_router::chain_notice_known(step_record, &state.created_at).await;
    if state.status == Outcome::Failed.as_str() {
        if let Some(agent_id) = conversation
            && let Err(e) = crate::jobs::retire_chain_session(agent_id).await
        {
            tracing::warn!(
                agent_id,
                error = %e,
                "Failed to retire a failed chain step's conversation",
            );
        }
        if !notice_known
            && !chain.suppressed
            && !fail(
                chain,
                state
                    .reason
                    .as_deref()
                    .unwrap_or("the step ended without an answer"),
            )
            .await
        {
            return crate::jobs::LaunchReconcile::Kept;
        }
        if notice_known || chain.suppressed {
            end_quietly(&chain.id).await;
        }
        return crate::jobs::LaunchReconcile::Settled;
    }
    if state.status == Outcome::Done.as_str()
        && !notice_known
        && let Some(answer) = state.answer.as_deref()
        && !redeliver_final(chain, answer).await
    {
        return crate::jobs::LaunchReconcile::Kept;
    }
    consume(chain).await;
    crate::jobs::LaunchReconcile::Settled
}

/// The folder an envelope names and its workspace: the step's `place`, else the inherited one, else
/// `origin`.
async fn step_place(step: &Step, chain: Option<&Chain>, origin: &Workspace) -> (String, String) {
    let inherited = chain.and_then(|chain| chain.inherited.as_deref());
    // Its refusal is never shown — the durable address below is the answer.
    match place_of(step, inherited, Provenance::Named).await {
        Ok(Some(ws)) => (ws.path, ws.name),
        _ => match inherited_after(step, inherited.map(str::to_string)) {
            Some(address) => (address.clone(), address),
            None => (origin.path.clone(), origin.name.clone()),
        },
    }
}

/// The one failure sentence: where in the chain it stopped, and why.
fn failure_message(position: &str, reason: &str) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt("chain_failure.md"),
        &[("{{position}}", position), ("{{reason}}", reason)],
    )
}

/// End a chain with one step-numbered failure in the addressee's envelope; a stop or a caller that
/// asked for no delivery says nothing. `false` when the notice could not be queued durably: the
/// step record stays so a later replay retries it.
pub(crate) async fn fail(chain: &Chain, reason: &str) -> bool {
    if crate::jobs::chain_stopped(&chain.id).await != Some(false) {
        return true;
    }
    crate::jobs::settle_record(&chain.id, Outcome::Failed, Some(reason)).await;
    if !chain.suppressed {
        let message = failure_message(&format!("Step {} of {}", chain.step, chain.total()), reason);
        if !deliver(chain, &message).await {
            return false;
        }
    }
    end_quietly(&chain.id).await;
    true
}

/// End a chain whose work was stopped rather than failed: the outcome is recorded, the rows go, and
/// the caller is told nothing.
pub(crate) async fn stop_quietly(chain: &Chain) {
    if let Err(e) = crate::jobs::stop_chain_record(&chain.id, crate::agent::PAUSED_REASON).await {
        tracing::warn!(chain = %chain.id, error = %e, "Failed to record a chain's stop");
    }
    end_quietly(&chain.id).await;
}

/// Tear a chain down: its conversations are retired so none resumes as an ordinary delegation, its
/// rows dropped so no step replays. Both halves run; the first failure is returned.
/// A chain that finishes normally is not torn down — its last step is consumed instead.
async fn end(chain_id: &str) -> Result<()> {
    let retired = crate::jobs::retire_chain_sessions(chain_id)
        .await
        .context("retire an ended chain's conversations");
    let dropped = crate::jobs::delete_chain_rows(chain_id)
        .await
        .context("drop an ended chain's rows");
    retired.and(dropped)
}

/// [`end`] from a path with nobody to report to: the failure is logged, and the chain is over
/// either way.
async fn end_quietly(chain_id: &str) {
    if let Err(e) = end(chain_id).await {
        tracing::warn!(chain = %chain_id, error = %e, "Failed to end a chain");
    }
}

async fn origin(chain: &Chain) -> Result<Workspace> {
    crate::users::resolve_workspace(&chain.workspace)
        .await?
        .ok_or_else(|| anyhow::anyhow!("the chain's folder '{}' no longer exists", chain.workspace))
}

/// Stop one chain: record the stop in the chain's durable row, cancel the running step, retire its
/// conversations, drop its rows so no step replays, deliver nothing. The durable write goes first,
/// so a step woken by the cancellation reads the row and sees the chain stopped. Another chain's
/// step here is untouched.
pub(crate) async fn stop(chain_id: &str) -> Result<()> {
    // The owner stopped it: stopped, not failed — nothing went wrong.
    crate::jobs::stop_chain_record(chain_id, "the chain was stopped").await?;
    crate::agent::registry::AGENT_REGISTRY.cancel_by_work(&WorkUnit::chain(chain_id.to_string()));
    end(chain_id).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn branch(branch: &str) -> Step {
        Step {
            addressee: Addressee::WorkerBranch,
            place: None,
            branch: Some(branch.to_string()),
            name: None,
            extract: None,
        }
    }

    fn role(name: &str) -> Step {
        Step {
            addressee: Addressee::Role,
            place: None,
            branch: None,
            name: Some(name.to_string()),
            extract: None,
        }
    }

    fn worker() -> Step {
        Step {
            addressee: Addressee::Worker,
            place: None,
            branch: None,
            name: None,
            extract: None,
        }
    }

    fn named(mut step: Step, place: &str) -> Step {
        step.place = Some(place.to_string());
        step
    }

    /// A step that names no branch runs on ONE deterministic name per (chain, step): re-issuing the
    /// same chain continues the same branches instead of starting new ones, and the name always
    /// fits the branch grammar.
    #[test]
    fn an_unnamed_chain_step_runs_on_one_deterministic_branch() {
        let steps = vec![branch("kept"), worker(), role("briefer")];
        let outer = steps[0].clone();
        let next = steps[1..].to_vec();
        let id = id_of("draft it", "ws", &outer, &next, false);
        assert_eq!(
            id,
            id_of("draft it", "ws", &outer, &next, false),
            "the same call is the same chain"
        );
        assert_eq!(
            step_branch(&id, 1),
            step_branch(&id, 1),
            "one name per (chain, step)"
        );
        assert_ne!(
            step_branch(&id, 1),
            step_branch(&id, 2),
            "two steps are two branches"
        );
        assert_eq!(
            step_branch("abcdef1234567890", 3),
            "c-abcdef12-3",
            "the name is the chain's head plus the step number"
        );
        for step in 1..=MAX_STEPS {
            crate::custom_role::validate_branch(&step_branch(&id, step), "a branch name")
                .expect("a derived branch name fits the grammar");
        }
    }

    /// A step that names no `branch` is accepted: a chain step is a branch, and its name comes from
    /// its chain, so `branch` is never required of it.
    #[test]
    fn a_chain_step_need_not_name_its_branch() {
        let parsed = parse(&json!({
            "addressee": "worker_branch",
            "for": { "addressee": "worker_branch" },
        }))
        .expect("an unnamed worker-branch step parses");
        assert_eq!(parsed.len(), 2);
        assert!(
            parsed.iter().all(|step| step.branch.is_none()),
            "no step named a branch, so none carries one"
        );
        let chain = chain(
            "c0ffee00deadbeef",
            "ws",
            1,
            2,
            parsed[0].clone(),
            vec![parsed[1].clone()],
        );
        assert_eq!(
            branch_of(&chain),
            step_branch(&chain.id, 1),
            "an unnamed step runs on the name its chain and number give it"
        );
        let mut second = chain.clone();
        second.current = parsed[1].clone();
        second.step = 2;
        assert_eq!(branch_of(&second), step_branch(&second.id, 2));
        // A named step keeps its own name.
        let mut named_step = chain.clone();
        named_step.current = branch("kept");
        assert_eq!(branch_of(&named_step), "kept");
    }

    fn chain(
        id: &str,
        workspace: &str,
        step: usize,
        total: usize,
        current: Step,
        next: Vec<Step>,
    ) -> Chain {
        assert_eq!(
            step + next.len(),
            total,
            "a chain's total is the step running now plus the steps after it"
        );
        Chain {
            id: id.to_string(),
            task: "draft it".to_string(),
            user: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            workspace: workspace.to_string(),
            inherited: None,
            current,
            step,
            next,
            suppressed: false,
        }
    }

    /// Seed the durable record a running step owns, so the chain's liveness check sees it.
    async fn seed_step(chain: &Chain, ws: &crate::Workspace) {
        crate::jobs::spawn_job(
            &crate::session::store().conn,
            &record_id(&chain.id, chain.step),
            "the step's task",
            &ws.name,
            &chain.user,
            &chain.channel,
            crate::Role::Worker,
            &[],
            &crate::jobs::SpawnChild::Analyze,
            crate::jobs::Dispatch::default(),
        )
        .await
        .expect("seed the running step's row");
    }

    #[test]
    fn the_chain_id_is_the_call_so_a_replay_resumes_it() {
        let outer = branch("one");
        let next = vec![role("editor")];
        assert_eq!(
            id_of("draft it", "ws", &outer, &next, false),
            id_of("draft it", "ws", &outer, &next, false)
        );
        assert_ne!(
            id_of("draft it", "ws", &outer, &next, false),
            id_of("edit it", "ws", &outer, &next, false)
        );
        assert_ne!(
            id_of("draft it", "ws", &outer, &next, false),
            id_of("draft it", "ws", &branch("two"), &next, false)
        );
    }

    /// An unknown field on an envelope makes it fail to decode whole: a schema step must not come
    /// back as a delegation.
    #[test]
    fn an_unknown_field_makes_a_record_unreadable() {
        let job = crate::agent::message_router::AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
            content: "draft it".to_string(),
            workspace_name: "ws".to_string(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            kind: crate::agent::message_router::MessageKind::UserMessage,
            role: crate::Role::Worker,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: None,
            launch_own: false,
        };
        let mut value = serde_json::to_value(&job).expect("an envelope serializes");
        value["unknown"] = json!(1);
        assert!(
            serde_json::from_value::<crate::agent::message_router::AgentJob>(value).is_err(),
            "an envelope carrying an unknown field is refused whole"
        );
    }

    /// A fillable schema replaces the answer with the JSON document; the prose is gone.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_schema_that_can_be_filled_replaces_the_answer() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_filled")
                .to_string_lossy(),
            "chain_filled_ws",
        )
        .await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let mut current = role("writer");
        current.extract = Some(
            crate::extract::Extract::from_text(
                r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}"#,
            )
            .expect("the schema is accepted"),
        );
        let filled = chain("filled", "chain_filled_ws", 1, 1, current, Vec::new());
        seed_step(&filled, &ws).await;
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        settle(&filled, None, Some("the whole answer"), "no answer").await;

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), admin_rx.recv())
            .await
            .expect("the final answer is delivered")
            .expect("the final envelope");
        assert!(
            job.content.contains(r#"{"a":"one"}"#),
            "the JSON document is the answer: {}",
            job.content
        );
        assert!(
            !job.content.contains("the whole answer"),
            "the prose is gone: {}",
            job.content
        );
        assert_eq!(
            fake.sent.lock().unwrap().len(),
            1,
            "one conforming reply is enough"
        );
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// A step's answer goes on to the next step, never to the caller, and the next record is
    /// written before it runs.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn an_answer_goes_to_the_next_step_not_the_caller() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        std::fs::create_dir_all(&ws.path).unwrap();
        let chain = chain(
            "nextstep",
            &ws.name,
            1,
            2,
            branch("one"),
            vec![branch("two")],
        );
        seed_step(&chain, &ws).await;

        let mut next_rx = crate::agent::message_router::register_agent(
            &crate::address::AgentAddress::worker_branch("two".to_owned()).id(),
        );
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        hand_on(&chain, "the drafted text", None).await;

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), next_rx.recv())
            .await
            .expect("the next step is dispatched")
            .expect("the next step's envelope");
        assert!(
            job.content.contains("draft it"),
            "the task travels unchanged: {}",
            job.content
        );
        assert!(
            job.content.contains("the drafted text"),
            "the previous step's whole answer travels: {}",
            job.content
        );
        let launch_id = job
            .launch_id
            .as_deref()
            .expect("the next step's envelope points at its launch");
        let next_launch = crate::launch_record::get(&crate::session::store().conn, launch_id)
            .await
            .expect("read the next step's launch")
            .expect("the next step's launch stands");
        assert_eq!(
            next_launch.chain.as_ref().map(|c| c.step),
            Some(2),
            "the next step knows where it is"
        );
        assert!(
            admin_rx.try_recv().is_err(),
            "an intermediate answer never reaches the conversation that started the chain"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [2]).await,
            Some(true),
            "the next step's record is durable before it runs"
        );
        crate::agent::message_router::unregister_agent(
            &crate::address::AgentAddress::worker_branch("two".to_owned()).id(),
        );
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// The last step's answer comes back in the envelope that addressee already uses.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn the_last_answer_comes_back_to_the_conversation_that_started_it() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_last")
                .to_string_lossy(),
            "chain_last_ws",
        )
        .await;
        let chain = chain(
            "laststep",
            "chain_last_ws",
            2,
            2,
            role("writer"),
            Vec::new(),
        );
        seed_step(&chain, &ws).await;

        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        hand_on(&chain, "the final text", None).await;

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), admin_rx.recv())
            .await
            .expect("the final answer is delivered")
            .expect("the final envelope");
        assert!(job.content.contains("<custom-role-message"));
        assert!(job.content.contains("the final text"));
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// A next step that cannot be dispatched (a role deleted since) fails the chain.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_step_that_cannot_be_dispatched_fails_the_chain() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_dispatch_fail")
                .to_string_lossy(),
            "chain_dispatch_fail_ws",
        )
        .await;
        let chain = chain(
            "dispatch_fail",
            "chain_dispatch_fail_ws",
            1,
            2,
            branch("one"),
            vec![role("deleted_since")],
        );
        seed_step(&chain, &ws).await;

        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        hand_on(&chain, "the drafted text", None).await;

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), admin_rx.recv())
            .await
            .expect("the chain's failure is delivered")
            .expect("the failure envelope");
        assert!(
            job.content.contains("Step 2 of 2 failed"),
            "{}",
            job.content
        );
        assert!(job.content.contains("deleted_since"), "{}", job.content);
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// Stopping a chain drops only its own durable records: another chain's step waiting in the
    /// same conversation still runs.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn stopping_a_chain_drops_only_its_own_rows() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_stop")
                .to_string_lossy(),
            "chain_stop_ws",
        )
        .await;
        let mine = chain(
            "mine",
            "chain_stop_ws",
            1,
            2,
            branch("shared"),
            vec![branch("next")],
        );
        let theirs = chain(
            "theirs",
            "chain_stop_ws",
            1,
            2,
            branch("shared"),
            vec![branch("next")],
        );
        seed_step(&mine, &ws).await;
        seed_step(&theirs, &ws).await;
        crate::jobs::open_chain_record(&mine)
            .await
            .expect("mine's chain row");
        crate::jobs::open_chain_record(&theirs)
            .await
            .expect("theirs's chain row");
        // A queued step has no `jobs` row yet — only its envelope. Stopping drops that too, and
        // nothing of another chain.
        for chain in [&mine, &theirs] {
            let mut queued = chain.clone();
            queued.current = chain.next[0].clone();
            queued.step = 2;
            queued.next = Vec::new();
            let record = record_id(&chain.id, 2);
            let launch = crate::Launch {
                id: Some(record.clone()),
                role: crate::Role::Worker,
                name: String::new(),
                identifier: Some("shared".to_string()),
                prompt: String::new(),
                tools: Vec::new(),
                agent_id: crate::address::AgentAddress::worker_branch("shared".to_owned()).id(),
                reply_to: None,
                chain: Some(Box::new(queued)),
                extract: None,
                workspace_name: ws.name.clone(),
                user_name: chain.user.clone(),
                channel: "gui".to_string(),
                suppressed: false,
            };
            let conn = &crate::session::store().conn;
            let tx = conn
                .begin_tx()
                .await
                .expect("begin the queued step's handover");
            crate::launch_record::save_tx(&tx, &launch)
                .await
                .expect("save the queued step's launch");
            let job = crate::agent::message_router::AgentJob {
                delivered_bindings: Vec::new(),
                legacy_urgent: false,
                content: "queued".to_string(),
                workspace_name: ws.name.clone(),
                user_name: chain.user.clone(),
                channel: "gui".to_string(),
                kind: crate::agent::message_router::MessageKind::UserMessage,
                role: crate::Role::Worker,
                reply_target: None,
                pending_job_id: None,
                pause_notice_id: None,
                originating_workspace: None,
                launch_id: launch.id.clone(),
                launch_own: true,
            };
            let params = crate::jobs::pending_job_params(
                &record,
                &job,
                "",
                launch.id.as_deref(),
                &crate::db::now(),
            )
            .expect("encode the queued step's handover");
            tx.execute(crate::jobs::PENDING_JOB_INSERT_SQL, params)
                .await
                .expect("queue the step");
            tx.commit()
                .await
                .expect("commit the queued step's handover");
        }

        stop(&mine.id).await.expect("stop the chain");

        assert_eq!(
            crate::jobs::chain_stopped(&mine.id).await,
            Some(true),
            "the stopped chain's durable row says stopped"
        );
        assert_eq!(
            crate::jobs::chain_stopped(&theirs.id).await,
            Some(false),
            "another chain's row still runs"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&mine.id, [1]).await,
            Some(false),
            "the stopped chain's running step is dropped"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&mine.id, [2]).await,
            Some(false),
            "and its step still waiting in a conversation's queue"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&theirs.id, [1]).await,
            Some(true),
            "another chain's step in the same conversation is untouched"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&theirs.id, [2]).await,
            Some(true),
            "nor is its step still waiting in that conversation"
        );
    }

    /// The durable stop is written before the live step is cancelled: a step woken by that
    /// cancellation reads the row and neither hands on nor starts the next step.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_step_woken_by_the_stop_does_not_start_the_next_one() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_woken_stop")
                .to_string_lossy(),
            "chain_woken_stop_ws",
        )
        .await;
        let chain = chain(
            "woken_stop",
            "chain_woken_stop_ws",
            1,
            2,
            branch("one"),
            vec![branch("two")],
        );
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");
        seed_step(&chain, &ws).await;
        let live = std::sync::Arc::new(crate::stop::Stop::default());
        let agent = crate::address::AgentAddress::worker_branch("one".to_owned()).id();
        let (generation, _) = crate::agent::registry::AGENT_REGISTRY.register(
            agent.clone(),
            crate::Role::Worker.to_string(),
            None,
            &ws,
            std::sync::Arc::clone(&live),
            WorkUnit::chain(chain.id.clone()),
            None,
        );
        let woken_chain = chain.clone();
        let woken = tokio::spawn(async move {
            // The run wakes on the cancellation and hands its answer on.
            while !live.is_fired(crate::stop::StopReason::Cancelled) {
                tokio::task::yield_now().await;
            }
            let status = crate::util::test::record_row(&woken_chain.id)
                .await
                .expect("the chain's record stands")
                .0;
            hand_on(&woken_chain, "the drafted text", None).await;
            status
        });

        stop(&chain.id).await.expect("stop the chain");

        let status = woken.await.expect("the woken step's task");
        assert_eq!(
            status,
            Outcome::Stopped.as_str(),
            "the stop is durable before the cancellation reaches the step"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [2]).await,
            Some(false),
            "the woken step does not start the next one"
        );
        crate::agent::registry::AGENT_REGISTRY.deregister(&agent, generation);
    }

    /// A queued envelope is a record too: a chain whose only trace is the waiting envelope is still
    /// in flight.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_queued_envelope_or_a_conversation_keeps_a_chain_in_flight() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_records")
                .to_string_lossy(),
            "chain_records_ws",
        )
        .await;
        let chain = chain(
            "records",
            &ws.name,
            1,
            2,
            branch("one"),
            vec![branch("two")],
        );
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, 1..=chain.total()).await,
            Some(false),
            "a chain nothing was written for is not in flight"
        );
        let job = crate::agent::message_router::AgentJob {
            delivered_bindings: Vec::new(),
            legacy_urgent: false,
            content: "queued".to_string(),
            workspace_name: ws.name.clone(),
            user_name: chain.user.clone(),
            channel: chain.channel.clone(),
            kind: crate::agent::message_router::MessageKind::UserMessage,
            role: crate::Role::Worker,
            reply_target: None,
            pending_job_id: None,
            pause_notice_id: None,
            originating_workspace: None,
            launch_id: None,
            launch_own: false,
        };
        let target =
            crate::jobs::delivery_asker(None, None, &job.user_name, job.role, &job.workspace_name);
        crate::agent::message_router::persist_pending(&job, record_id(&chain.id, 1), &target)
            .await
            .expect("queue step one");
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, 1..=chain.total()).await,
            Some(true),
            "a queued envelope is a step's durable record"
        );
        crate::jobs::delete_chain_step(&record_id(&chain.id, 1))
            .await
            .expect("consume the envelope");
        // Only the conversation of step two exists — its pending handover is its record.
        let conversation = crate::address::AgentAddress::worker_branch("two".to_owned()).id();
        let second = Chain {
            step: 2,
            next: Vec::new(),
            ..chain.clone()
        };
        let record = record_id(&chain.id, 2);
        let launch = crate::Launch {
            id: Some(record.clone()),
            role: crate::Role::Worker,
            name: String::new(),
            identifier: Some("two".to_string()),
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: conversation.clone(),
            reply_to: None,
            chain: Some(Box::new(second)),
            extract: None,
            workspace_name: ws.name.clone(),
            user_name: chain.user.clone(),
            channel: chain.channel.clone(),
            suppressed: false,
        };
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.expect("begin the step's handover");
        crate::launch_record::save_tx(&tx, &launch)
            .await
            .expect("save the step's launch");
        crate::launch_record::set_session_launch_tx(
            &tx,
            &conversation,
            launch.id.as_deref().expect("launch id"),
        )
        .await
        .expect("the step's conversation records its branch");
        let mut job = crate::agent::message_router::AgentJob::new(
            "the step".to_string(),
            ws.name.clone(),
            chain.user.clone(),
            chain.channel.clone(),
            crate::agent::message_router::MessageKind::UserMessage,
            crate::Role::Worker,
        );
        job.launch_id.clone_from(&launch.id);
        job.launch_own = true;
        let params = crate::jobs::pending_job_params(
            &record,
            &job,
            "",
            launch.id.as_deref(),
            &crate::db::now(),
        )
        .expect("encode the step's handover");
        tx.execute(crate::jobs::PENDING_JOB_INSERT_SQL, params)
            .await
            .expect("queue the step's handover");
        tx.commit().await.expect("commit the step's handover");
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, 1..=chain.total()).await,
            Some(true),
            "a step's pending envelope is its record"
        );
        assert_eq!(
            crate::jobs::chain_has_records(&chain.id, [2]).await,
            Some(true),
            "the hand-off's idempotency check sees a step whose conversation holds its envelope"
        );
        crate::jobs::retire_chain_session(&conversation)
            .await
            .expect("retire the test's conversation");
        crate::jobs::delete_chain_step(&record_id(&chain.id, 2))
            .await
            .expect("clean up the step's envelope");
    }

    async fn managed_workspace(dir: &str, name: &str) -> crate::Workspace {
        let path = crate::util::test::test_root().join(dir);
        std::fs::create_dir_all(&path).unwrap();
        let canonical = crate::stored_workspace_path(&path)
            .to_string_lossy()
            .into_owned();
        crate::util::test::create_test_workspace(&canonical, name).await
    }

    async fn worked_in(chain: &Chain) -> Option<Workspace> {
        place_of(
            &chain.current,
            chain.inherited.as_deref(),
            Provenance::Named,
        )
        .await
        .expect("the step's folder resolves")
    }

    /// A chain stays in the folder it was moved to: a step naming none works in the nearest earlier
    /// named one.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn a_step_that_names_no_folder_works_in_the_one_the_nearest_earlier_step_named() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let managed = managed_workspace("chain_folder", "chain_folder_ws").await;
        let scratch = tempfile::tempdir().unwrap();
        let scratch_path = crate::stored_workspace_path(scratch.path())
            .to_string_lossy()
            .into_owned();

        let mut moved = chain(
            "folder_worker",
            "personal:admin",
            2,
            3,
            worker(),
            vec![worker()],
        );
        moved.inherited = Some(scratch_path.clone());
        let ws = worked_in(&moved)
            .await
            .expect("a worker inherits the folder");
        assert!(ws.name.starts_with("dir-"), "got {}", ws.name);
        assert_eq!(ws.path, scratch_path);

        // A role takes the workspace it is, identity and stored context kept.
        let mut moved = chain(
            "folder_role",
            "personal:admin",
            2,
            3,
            role("writer"),
            vec![worker()],
        );
        moved.inherited = Some(managed.name.clone());
        let ws = worked_in(&moved).await.expect("a role inherits the folder");
        assert_eq!(ws.name, managed.name);
        assert_eq!(ws.path, managed.path);
    }

    /// A chain whose step would inherit a folder it cannot work in is refused whole before anything
    /// runs.
    #[tokio::test]
    #[serial_test::serial(drain)]
    async fn an_inherited_folder_a_step_cannot_work_in_refuses_the_chain_whole() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let managed = managed_workspace("chain_refused", "chain_refused_ws").await;
        crate::custom_role::create(
            "folder_writer",
            "you write",
            &[],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .unwrap();

        let outer = named(role("folder_writer"), &managed.name);
        let next = vec![worker()];
        let err = precheck(&outer, &next)
            .await
            .expect_err("a worker cannot inherit a managed workspace")
            .to_string();
        assert!(err.starts_with("usage:"), "{err}");
        assert!(err.contains("step 2 of 2"), "the step is named: {err}");
        assert!(err.contains("a worker"), "what it runs as is named: {err}");
        assert!(
            err.contains(&managed.name),
            "the folder it would inherit is named: {err}"
        );
        assert!(err.contains("hint:"), "{err}");
        assert!(err.contains("do not chain it"), "{err}");
        assert_eq!(
            crate::jobs::chain_has_records(
                &id_of("draft it", &managed.name, &outer, &next, false),
                1..=2
            )
            .await,
            Some(false),
            "nothing ran"
        );
    }

    /// Run [`start`] the way the command line does: [`crate::cli::instance`]'s marker, the owner's
    /// identity, no agent session.
    async fn start_from_the_command_line(chain: &Chain, ws: &crate::Workspace) -> Result<String> {
        crate::agent::CURRENT_TOOL_COMMAND_LINE
            .scope(true, async {
                crate::agent::CURRENT_TOOL_USER_NAME
                    .scope(crate::users::ADMIN_USER_NAME.to_string(), async {
                        crate::agent::CURRENT_TOOL_CHANNEL
                            .scope(crate::cli::CHANNEL.to_string(), async {
                                start(chain.clone(), ws).await
                            })
                            .await
                    })
                    .await
            })
            .await
    }

    /// The record's own creation time — what tells the run a re-issue reports from a new one.
    async fn created_at(chain_id: &str) -> String {
        crate::session::store()
            .conn
            .query_row(
                "SELECT created_at FROM jobs WHERE id = ?1",
                crate::db::params![chain_id.to_string()],
                |row| row.get::<String>(0),
            )
            .await
            .expect("the record's own creation")
    }

    /// A command-line chain opens the record its id answers before step one leaves; a re-issue in
    /// flight reports that run.
    #[tokio::test]
    #[serial_test::serial(drain, handover_records)]
    async fn a_command_line_chain_opens_its_own_record() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        std::fs::create_dir_all(&ws.path).unwrap();
        let chain = chain(
            "recorded",
            &ws.name,
            1,
            2,
            branch("recorded_one"),
            vec![branch("recorded_two")],
        );
        // Step one's envelope is consumed here, so no turn of its own runs.
        let mut first_rx = crate::agent::message_router::register_agent(
            &crate::address::AgentAddress::worker_branch("recorded_one".to_owned()).id(),
        );

        let ack = start_from_the_command_line(&chain, &ws)
            .await
            .expect("the chain starts");
        assert!(
            ack.contains(&format!("(job {})", chain.id)),
            "the acknowledgement names the chain's id: {ack}"
        );
        let (status, _, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, crate::outcome::Outcome::Running.as_str());
        let steps = crate::session::store()
            .conn
            .query_optional(
                "SELECT chain_steps FROM jobs WHERE id = ?1",
                crate::db::params![chain.id.as_str()],
                |row| row.get::<Option<i64>>(0),
            )
            .await
            .expect("read the record")
            .expect("the chain's record stands");
        assert_eq!(
            steps.and_then(|steps| usize::try_from(steps).ok()),
            Some(2),
            "the record names the chain's own length"
        );
        let created = created_at(&chain.id).await;
        tokio::time::timeout(std::time::Duration::from_secs(2), first_rx.recv())
            .await
            .expect("step one is dispatched")
            .expect("step one's envelope");

        let again = start_from_the_command_line(&chain, &ws)
            .await
            .expect("a re-issued call is answered");
        assert!(again.contains("already in flight"), "{again}");
        assert!(
            again.contains(&format!("(job {})", chain.id)),
            "a script re-issuing gets the same id back: {again}"
        );
        let (status, _, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Running.as_str(),
            "the re-issue leaves the record it reports untouched"
        );
        assert_eq!(
            created_at(&chain.id).await,
            created,
            "and it is the run already going, not a second one"
        );
        crate::agent::message_router::unregister_agent(
            &crate::address::AgentAddress::worker_branch("recorded_one".to_owned()).id(),
        );
    }

    /// The final answer is the chain's outcome: `settle` completes the record with it, and the
    /// shape it came back in.
    #[tokio::test]
    #[serial_test::serial(drain, handover_records)]
    async fn the_chains_final_answer_completes_its_record() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        std::fs::create_dir_all(&ws.path).unwrap();
        let chain = chain(
            "recorded_final",
            &ws.name,
            1,
            1,
            branch("recorded_final_one"),
            Vec::new(),
        );
        let mut first_rx = crate::agent::message_router::register_agent(
            &crate::address::AgentAddress::worker_branch("recorded_final_one".to_owned()).id(),
        );
        let admin = crate::address::AgentAddress::assistant(crate::users::ADMIN_USER_NAME).id();
        let mut admin_rx = crate::agent::message_router::register_agent(&admin);

        start_from_the_command_line(&chain, &ws)
            .await
            .expect("the chain starts");
        // The final answer IS the conversation's last assistant message, which the record names and
        // reads it from.
        let conversation =
            crate::address::AgentAddress::worker_branch("recorded_final_one".to_owned()).id();
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &conversation,
            "assistant",
            "the final answer",
        )
        .await;
        settle(
            &chain,
            Some(&conversation),
            Some("the final answer"),
            "no answer",
        )
        .await;

        let job = tokio::time::timeout(std::time::Duration::from_secs(2), admin_rx.recv())
            .await
            .expect("the final answer is delivered")
            .expect("the final envelope");
        assert!(job.content.contains("the final answer"), "{}", job.content);
        let (status, _, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(status, crate::outcome::Outcome::Done.as_str());
        tokio::time::timeout(std::time::Duration::from_secs(2), first_rx.recv())
            .await
            .expect("step one is dispatched")
            .expect("step one's envelope");
        crate::agent::message_router::unregister_agent(
            &crate::address::AgentAddress::worker_branch("recorded_final_one".to_owned()).id(),
        );
        crate::agent::message_router::unregister_agent(&admin);
    }

    /// A step that would start on a frozen workspace ends its chain quietly: the record says
    /// stopped, and the caller learns the step never started.
    #[serial_test::serial]
    #[tokio::test]
    async fn a_step_on_a_frozen_workspace_ends_the_chain_stopped() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::util::test::create_test_workspace(
            &crate::util::test::test_root()
                .join("chain_frozen")
                .to_string_lossy(),
            "chain_frozen_ws",
        )
        .await;
        let chain = chain(
            "frozen_step",
            "chain_frozen_ws",
            1,
            2,
            worker(),
            vec![branch("later")],
        );
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain's record row");
        crate::workspace::store()
            .set_paused(&ws.name, true)
            .await
            .expect("freeze the workspace");

        let refused = dispatch(&chain, "draft it", &ws)
            .await
            .expect_err("a frozen workspace refuses the step");
        assert!(
            crate::launch::is_paused(&refused),
            "the refusal is the typed pause: {refused}"
        );
        let (status, reason, _) = crate::util::test::record_row(&chain.id)
            .await
            .expect("the chain's record stands");
        assert_eq!(
            status,
            crate::outcome::Outcome::Stopped.as_str(),
            "a pause stops the chain, it does not fail it"
        );
        assert_eq!(reason.as_deref(), Some(crate::agent::PAUSED_REASON));

        crate::jobs::delete_chain_rows(&chain.id)
            .await
            .expect("clean up this test's chain");
    }

    /// A re-issued identical chain inside the old record's retention takes a fresh role snapshot,
    /// so an edited prompt and tool set apply to the new run.
    #[tokio::test]
    #[serial_test::serial(drain, handover_records)]
    async fn a_reissued_chain_takes_a_fresh_role_snapshot() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        std::fs::create_dir_all(&ws.path).unwrap();
        let name = format!("reissue_{}", crate::generate_suffix());
        crate::custom_role::create(
            &name,
            "old prompt",
            &["read".to_string()],
            crate::custom_role::CustomRoleBehavior::Continuous,
        )
        .await
        .expect("create the role");
        let chain = chain("reissue_snapshot", &ws.name, 1, 1, role(&name), Vec::new());
        let branch = step_branch(&chain.id, 1);
        let target = crate::address::AgentAddress::custom_role(&name, Some(&branch)).id();
        let record = record_id(&chain.id, 1);
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the previous run's chain record");
        let old = crate::Launch {
            id: Some(record.clone()),
            role: crate::Role::Custom,
            name: name.clone(),
            identifier: Some(branch.clone()),
            prompt: "old prompt".to_string(),
            tools: vec!["read".to_string()],
            agent_id: target.clone(),
            reply_to: None,
            chain: Some(Box::new(chain.clone())),
            extract: None,
            workspace_name: ws.name.clone(),
            user_name: crate::users::ADMIN_USER_NAME.to_string(),
            channel: "gui".to_string(),
            suppressed: false,
        };
        let conn = &crate::session::store().conn;
        let tx = conn.begin_tx().await.expect("begin the previous launch");
        crate::launch_record::save_tx(&tx, &old)
            .await
            .expect("save the previous step's launch");
        crate::launch_record::set_session_launch_tx(&tx, &target, &record)
            .await
            .expect("point the branch session at the previous launch");
        tx.commit().await.expect("commit the previous launch");
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("a re-issue detaches the previous chain launches");
        assert!(
            crate::launch_record::get(&crate::session::store().conn, &record)
                .await
                .unwrap()
                .is_some(),
            "a launch still referenced by a session survives the re-issue"
        );
        crate::custom_role::update(
            &name,
            Some("edited prompt"),
            Some(&["search".to_string()]),
            None,
        )
        .await
        .expect("edit the role");

        let mut rx = crate::agent::message_router::register_agent(&target);
        start_from_the_command_line(&chain, &ws)
            .await
            .expect("the re-issued chain starts");
        tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("step one is dispatched")
            .expect("step one's envelope");
        let fresh = crate::launch_record::get(&crate::session::store().conn, &record)
            .await
            .unwrap()
            .expect("the new run's step launch stands");
        assert_eq!(fresh.prompt, "edited prompt");
        assert_eq!(fresh.tools, vec!["search".to_string()]);
        crate::agent::message_router::unregister_agent(&target);
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM pending_jobs WHERE id = ?1",
                crate::db::params![record.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM session_metadata WHERE agent_id = ?1",
                crate::db::params![target.as_str()],
            )
            .await
            .unwrap();
        crate::jobs::delete_chain_rows(&chain.id)
            .await
            .expect("clean up this test's chain");
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM jobs WHERE id = ?1",
                crate::db::params![chain.id.as_str()],
            )
            .await
            .unwrap();
    }

    #[tokio::test]
    #[serial_test::serial(handover_records)]
    async fn a_reissued_chain_clears_the_previous_runs_step_bindings() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_management_test_stores().await;
        let ws = crate::users::personal_workspace_struct(crate::users::ADMIN_USER_NAME);
        let chain = chain(
            "reissue_bindings",
            &ws.name,
            1,
            1,
            branch("one"),
            Vec::new(),
        );
        let record = record_id(&chain.id, 1);
        let branch_id = crate::address::AgentAddress::worker_branch("one".to_string()).id();
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("the chain record row");
        let conn = &crate::session::store().conn;
        for (role, content) in [("user", "the old task"), ("assistant", "the old answer")] {
            conn.execute(
                "INSERT INTO sessions (agent_id, role, content, created_at, turn_id, pending_job_id) \
                 VALUES (?1, ?2, ?3, ?4, 'turn_old', ?5)",
                crate::db::params![
                    branch_id.as_str(),
                    role,
                    content,
                    crate::db::now().as_str(),
                    (role == "user").then_some(record.as_str()),
                ],
            )
            .await
            .unwrap();
        }
        assert_eq!(
            crate::session::store()
                .completed_answer_for(&branch_id, &record)
                .await
                .unwrap()
                .as_deref(),
            Some("the old answer")
        );
        let old_report = crate::jobs::report_id(&record);
        let old_report_job = crate::agent::message_router::AgentJob::new(
            "the old report",
            ws.name.clone(),
            crate::users::ADMIN_USER_NAME,
            "gui",
            crate::agent::message_router::MessageKind::ImplementResult,
            crate::Role::Worker,
        );
        conn.execute(
            crate::jobs::PENDING_JOB_INSERT_SQL,
            crate::jobs::pending_job_params(
                &old_report,
                &old_report_job,
                &branch_id,
                None,
                &crate::db::now(),
            )
            .expect("encode the old report"),
        )
        .await
        .expect("seed the previous run's report row");
        crate::jobs::open_chain_record(&chain)
            .await
            .expect("a re-issue clears the previous bindings");
        assert_eq!(
            crate::session::store()
                .completed_answer_for(&branch_id, &record)
                .await
                .unwrap(),
            None,
            "the previous run's answer is no longer bound to the deterministic step record"
        );
        assert!(
            !crate::util::test::pending_row_exists(&old_report).await,
            "the previous run's pending report row is cleared"
        );
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM sessions WHERE agent_id = ?1",
                crate::db::params![branch_id.as_str()],
            )
            .await
            .unwrap();
        crate::session::store()
            .conn
            .execute(
                "DELETE FROM jobs WHERE id = ?1",
                crate::db::params![chain.id.as_str()],
            )
            .await
            .unwrap();
    }
}
