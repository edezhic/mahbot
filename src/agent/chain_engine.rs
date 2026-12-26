//! The chain engine: a chain conversation's code body.
//!
//! A chain is one top-level row (`work.chain` holds the plan and cursor) whose steps are child rows
//! (`parent` = the chain row, `step` = the step number, `sender` = the chain conversation) placed
//! into the step's conversation. The engine places each step, joins its outcome by reading the
//! child row's status, advances the cursor, and completes the chain row with the final answer.
//! A failed step ends the chain; a stopped chain stops its unfinished children.

use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::agent_messages::{self, AgentMessage, NewMessage, Status};
use crate::conversations::{self, Conversation, Kind};
use crate::db::Connection;
use crate::targets::{self, Target};

/// One step of a chain plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChainStep {
    /// The addressee kind: `assistant`, `branch`, `manager`, `role`.
    pub addressee: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract: Option<Value>,
    /// The branch name was generated (not spelled by the caller): a collision in the shared branch
    /// namespace redraws it instead of failing the chain.
    #[serde(default)]
    pub generated: bool,
}

impl ChainStep {
    /// The target this step addresses. A chain never addresses the assistant (the first step is
    /// refused it and a nested step cannot name it), so any other spelling is an error.
    pub(crate) fn target(&self, plan: &ChainPlan) -> anyhow::Result<Target> {
        let workspace = self
            .workspace
            .clone()
            .unwrap_or_else(|| plan.workspace.clone());
        let account = plan.user.clone();
        match self.addressee.as_str() {
            "branch" => Ok(Target::Branch {
                branch: self
                    .branch
                    .clone()
                    .or_else(|| self.name.clone())
                    .unwrap_or_default(),
                workspace,
                account,
                generated: self.generated,
            }),
            "manager" => Ok(Target::Manager { workspace }),
            "role" => Ok(Target::Role {
                role: self.name.clone().unwrap_or_default(),
                branch: self.branch.clone(),
                workspace,
                account,
            }),
            other => anyhow::bail!("`{other}` is not a chain address"),
        }
    }
}

/// A chain in flight: the task, the steps, and the cursor of the next step to place.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ChainPlan {
    pub task: String,
    #[serde(default)]
    pub user: String,
    #[serde(default)]
    pub channel: String,
    #[serde(default)]
    pub workspace: String,
    pub steps: Vec<ChainStep>,
    #[serde(default)]
    pub cursor: usize,
}

impl ChainPlan {
    /// Read the plan from a row's `work` JSON.
    #[must_use]
    #[expect(clippy::ref_option)]
    pub(crate) fn from_work(work: &Option<Value>) -> Option<Self> {
        let value = work.as_ref()?.get("chain")?.clone();
        serde_json::from_value(value).ok()
    }

    /// Write the plan back into a row's `work` JSON (preserving sibling keys).
    #[must_use]
    #[expect(clippy::ref_option)]
    pub(crate) fn into_work(self, work: &Option<Value>) -> Value {
        let mut root = work.clone().unwrap_or_else(|| json!({}));
        if let Some(object) = root.as_object_mut() {
            object.insert(
                "chain".to_string(),
                serde_json::to_value(&self).unwrap_or(Value::Null),
            );
        }
        root
    }
}

/// Run the chain conversation's code body until the chain ends or stops.
#[expect(clippy::similar_names)]
#[expect(clippy::too_many_lines)]
pub(crate) async fn run(conv: &Conversation) {
    loop {
        let conn = &crate::session::store().conn;
        let Ok(Some(row)) = agent_messages::top_level_row(conn, &conv.id).await else {
            return;
        };
        // Pause: wait until stopping children are not running, then requeue the chain row.
        let pause = agent_messages::pause_blocks(conv).await;
        match agent_messages::code_step(conv, &row, pause).await {
            agent_messages::CodeStep::Proceed => {}
            // An admin stop of the chain row already stopped its children; the body ends here.
            agent_messages::CodeStep::Stopped | agent_messages::CodeStep::Exit => return,
            // The row was stopped or settled concurrently — re-read it instead of placing the
            // next step from a stale row.
            agent_messages::CodeStep::ReRead => continue,
        }
        let Some(plan) = ChainPlan::from_work(&row.work) else {
            fail_chain(row.id, "the chain plan is unreadable").await;
            return;
        };
        if plan.cursor >= plan.steps.len() {
            let answer = row.answer.clone().unwrap_or_default();
            complete_chain(row.id, &answer).await;
            return;
        }
        let step_index = i64::try_from(plan.cursor).unwrap_or(0);
        let children = agent_messages::slot_rows(conn, row.id, step_index)
            .await
            .unwrap_or_default();
        if let Some(last) = children.first() {
            match last.status {
                Status::Done => {
                    let answer = last.answer.clone().unwrap_or_default();
                    let mut advanced = plan;
                    advanced.cursor += 1;
                    let work = advanced.into_work(&row.work);
                    if let Err(e) = advance_chain(row.id, &work, &answer).await {
                        tracing::warn!(
                            row = row.id,
                            error = %e,
                            "Chain engine: could not advance the cursor"
                        );
                        fail_chain(row.id, &format!("the chain could not advance: {e}")).await;
                        return;
                    }
                    continue;
                }
                Status::Failed => {
                    let reason = last
                        .reason
                        .clone()
                        .unwrap_or_else(|| "the step failed".to_string());
                    fail_chain(row.id, &failure_text(&plan, &reason)).await;
                    return;
                }
                Status::Stopped => {
                    stop_chain_row(row.id).await;
                    return;
                }
                Status::Queued | Status::Running => {
                    match wait_child(conv, row.id, step_index).await {
                        WaitOutcome::Settled => {}
                        WaitOutcome::Paused => {
                            agent_messages::code_handover(&conv.id, row.id, true).await;
                            return;
                        }
                        WaitOutcome::Interrupted => {
                            agent_messages::code_handover(&conv.id, row.id, false).await;
                            return;
                        }
                    }
                    continue;
                }
            }
        }
        // Place the next step row into the step's conversation (target resolution and the insert
        // share one transaction).
        let step = plan.steps[plan.cursor].clone();
        let target = match step.target(&plan) {
            Ok(target) => target,
            Err(e) => {
                let reason = format!("could not be placed: {e}");
                fail_chain(row.id, &failure_text(&plan, &reason)).await;
                return;
            }
        };
        let workspace = step
            .workspace
            .clone()
            .unwrap_or_else(|| plan.workspace.clone());
        let work = step
            .extract
            .clone()
            .map(|schema| json!({ "schema": schema }));
        let text = step_text(&plan, &row, conn).await;
        let message = NewMessage::new(String::new(), conv.id.clone(), text)
            .parent(Some(row.id))
            .step(Some(step_index))
            .request(true)
            .workspace(workspace)
            .channel(plan.channel.clone())
            .work(work);
        let sent = if step.generated {
            // A generated branch name collides in the shared branch namespace: the name is redrawn
            // and the plan saves the one that was actually created.
            targets::send_generated_branch(target, message).await
        } else {
            targets::send(target, message).await
        };
        match sent {
            Ok((conversation, _)) => {
                if step.generated && step.branch.as_deref() != Some(conversation.name.as_str()) {
                    let mut updated = plan;
                    updated.steps[updated.cursor].branch = Some(conversation.name);
                    updated.steps[updated.cursor].generated = true;
                    let work = updated.into_work(&row.work);
                    if let Err(e) = update_work(row.id, &work).await {
                        tracing::warn!(
                            row = row.id,
                            error = %e,
                            "Chain engine: could not save a redrawn branch name"
                        );
                    }
                }
            }
            Err(e) => {
                let reason = format!("could not be placed: {e}");
                fail_chain(row.id, &failure_text(&plan, &reason)).await;
                return;
            }
        }
    }
}

/// Complete the chain row; a failure is logged and leaves the row for the sweep.
async fn complete_chain(row_id: i64, answer: &str) {
    if let Err(e) = agent_messages::complete_code_row(row_id, answer).await {
        tracing::warn!(
            row = row_id,
            error = %e,
            "Chain engine: could not complete the chain row"
        );
    }
}

/// Fail the chain row; a failure is logged and leaves the row for the sweep.
async fn fail_chain(row_id: i64, reason: &str) {
    if let Err(e) = agent_messages::fail_code_row(row_id, reason).await {
        tracing::warn!(
            row = row_id,
            error = %e,
            "Chain engine: could not fail the chain row"
        );
    }
}

/// Save a chain row's `work` (a redrawn generated branch name) without touching its status.
async fn update_work(row_id: i64, work: &Value) -> Result<()> {
    let conn = &crate::session::store().conn;
    let serialized = serde_json::to_string(work)?;
    crate::db::write_tx(conn, move |tx| {
        let serialized = serialized.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE messages SET work = ?1, updated_at = ?2 \
                 WHERE id = ?3 AND status IN ('queued', 'running')",
                crate::db::params![serialized.as_str(), crate::db::now().as_str(), row_id],
            )
            .await?;
            crate::agent_messages::touch_addressee_tx(tx, row_id).await?;
            Ok::<(), anyhow::Error>(())
        })
    })
    .await?;
    Ok(())
}

/// The `chain_failure.md` text for a step that failed at the plan's current cursor.
fn failure_text(plan: &ChainPlan, reason: &str) -> String {
    let position = format!("chain step {} of {}", plan.cursor + 1, plan.steps.len());
    crate::prompt::substitute(
        &crate::prompt::load_prompt("chain_failure.md"),
        &[("{{position}}", &position), ("{{reason}}", reason)],
    )
}

/// Render the prompt for the step at the plan's current cursor.
async fn step_text(plan: &ChainPlan, row: &AgentMessage, conn: &Connection) -> String {
    let total = plan.steps.len();
    let step_number = plan.cursor + 1;
    let step_str = step_number.to_string();
    let total_str = total.to_string();
    let task = plan.task.as_str();
    let next = if plan.cursor + 1 < total {
        describe_step(&plan.steps[plan.cursor + 1], plan)
    } else {
        describe_requester(conn, row, plan).await
    };
    if plan.cursor == 0 {
        let template = crate::prompt::load_prompt("chain_first.md");
        return crate::prompt::substitute(
            &template,
            &[
                ("{{step}}", &step_str),
                ("{{total}}", &total_str),
                ("{{task}}", task),
                ("{{next}}", &next),
            ],
        );
    }
    let producer = describe_step(&plan.steps[plan.cursor - 1], plan);
    let answer = row.answer.clone().unwrap_or_default();
    let template = if plan.cursor + 1 == total {
        crate::prompt::load_prompt("chain_last.md")
    } else {
        crate::prompt::load_prompt("chain_next.md")
    };
    crate::prompt::substitute(
        &template,
        &[
            ("{{step}}", &step_str),
            ("{{total}}", &total_str),
            ("{{task}}", task),
            ("{{producer}}", &producer),
            ("{{answer}}", &answer),
            ("{{next}}", &next),
        ],
    )
}

/// A human description of a chain step's addressee, for `{{next}}` / `{{producer}}`.
fn describe_step(step: &ChainStep, plan: &ChainPlan) -> String {
    let workspace = step.workspace.as_deref().unwrap_or(&plan.workspace);
    match step.addressee.as_str() {
        "branch" => format!(
            "branch `{}`",
            step.branch
                .as_deref()
                .or(step.name.as_deref())
                .unwrap_or_default()
        ),
        "manager" => format!("the Manager of `{workspace}`"),
        "role" => match step.branch.as_deref() {
            Some(branch) => format!(
                "custom role `{}` (branch `{branch}`)",
                step.name.as_deref().unwrap_or_default()
            ),
            None => format!("custom role `{}`", step.name.as_deref().unwrap_or_default()),
        },
        other => format!("`{other}`"),
    }
}

/// A human description of the chain's requester (its sender), for the last step's `{{next}}`.
async fn describe_requester(conn: &Connection, row: &AgentMessage, plan: &ChainPlan) -> String {
    if let Some(user) = agent_messages::sender_user(&row.sender) {
        return format!("the user `{user}`");
    }
    if agent_messages::is_system(&row.sender) {
        return "the system".to_string();
    }
    if let Ok(Some(conv)) = conversations::get(conn, &row.sender).await {
        return describe_conversation(&conv);
    }
    if !plan.user.is_empty() {
        return format!("the user `{}`", plan.user);
    }
    "the requester".to_string()
}

/// A human description of a conversation's address.
fn describe_conversation(conv: &Conversation) -> String {
    match conv.kind {
        Kind::Assistant => format!("the assistant of `{}`", conv.account),
        Kind::Manager => format!("the Manager of `{}`", conv.workspace),
        Kind::Branch => format!("branch `{}`", conv.name),
        Kind::Role | Kind::RoleBranch => format!("custom role `{}`", conv.role),
        _ => format!("the {} conversation", conv.kind.as_str()),
    }
}

/// Stop the chain row (and its work tree) when one of its steps was deliberately stopped.
async fn stop_chain_row(row_id: i64) {
    let conn = &crate::session::store().conn;
    let stopped = match crate::db::write_tx(conn, move |tx| {
        Box::pin(async move {
            agent_messages::stop_row_tx(tx, row_id, Some("a chain step was stopped")).await
        })
    })
    .await
    {
        Ok(stopped) => stopped,
        Err(e) => {
            tracing::warn!(
                row = row_id,
                error = %e,
                "Chain engine: could not stop the chain row"
            );
            return;
        }
    };
    agent_messages::settle_cleanups().await;
    agent_messages::signal_stopped(&stopped);
}

/// Outcome of waiting for a chain step's child row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitOutcome {
    Settled,
    Paused,
    Interrupted,
}

/// Wait for the child row of `(parent, step)` to reach a terminal status, checking pause and
/// shutdown every tick.
async fn wait_child(conv: &Conversation, parent: i64, step: i64) -> WaitOutcome {
    loop {
        if crate::shutdown::aborting() || crate::shutdown::shutdown_token().is_cancelled() {
            return WaitOutcome::Interrupted;
        }
        if agent_messages::pause_blocks(conv).await {
            return WaitOutcome::Paused;
        }
        let connection = &crate::session::store().conn;
        if let Ok(rows) = agent_messages::slot_rows(connection, parent, step).await
            && let Some(last) = rows.first()
            && last.status.is_terminal()
        {
            return WaitOutcome::Settled;
        }
        if !crate::shutdown::sleep_or_shutdown_or_drain(Duration::from_millis(500)).await {
            return WaitOutcome::Interrupted;
        }
    }
}

/// Advance the cursor in `work` and store the finished step's answer in the chain row's `answer`
/// column in one transaction.
async fn advance_chain(row_id: i64, work: &Value, answer: &str) -> Result<()> {
    let conn = &crate::session::store().conn;
    let serialized = serde_json::to_string(work)?;
    let answer = answer.to_string();
    crate::db::write_tx(conn, move |tx| {
        let serialized = serialized.clone();
        let answer = answer.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE messages SET work = ?1, answer = ?2, updated_at = ?3 \
                 WHERE id = ?4 AND status IN ('queued', 'running')",
                crate::db::params![
                    serialized.as_str(),
                    answer.as_str(),
                    crate::db::now().as_str(),
                    row_id
                ],
            )
            .await?;
            crate::agent_messages::touch_addressee_tx(tx, row_id).await?;
            Ok::<(), anyhow::Error>(())
        })
    })
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain_step(addressee: &str) -> ChainStep {
        ChainStep {
            addressee: addressee.to_string(),
            branch: None,
            name: None,
            workspace: None,
            extract: None,
            generated: false,
        }
    }

    fn plan_with(steps: Vec<ChainStep>) -> ChainPlan {
        ChainPlan {
            task: "Write the report".to_string(),
            user: "alice".to_string(),
            channel: "telegram".to_string(),
            workspace: "ws".to_string(),
            steps,
            cursor: 0,
        }
    }

    fn run_row() -> AgentMessage {
        AgentMessage {
            id: 1,
            parent: None,
            addressee: "chain-1".to_string(),
            sender: "user:alice".to_string(),
            text: "Write the report".to_string(),
            workspace: "ws".to_string(),
            account: "alice".to_string(),
            channel: "telegram".to_string(),
            is_request: true,
            work: None,
            status: Status::Running,
            answer: Some("the previous answer".to_string()),
            reason: None,
            retry_count: 0,
            created_at: String::new(),
            updated_at: String::new(),
            finished_at: None,
            reply_to: None,
        }
    }

    #[test]
    fn chain_plan_round_trips_through_work_json_preserving_siblings() {
        let mut step = chain_step("branch");
        step.branch = Some("research".to_string());
        step.extract = Some(json!({ "type": "object" }));
        let mut plan = plan_with(vec![step]);
        plan.cursor = 1;

        let work = plan.into_work(&Some(json!({ "analysis": "deep", "other": 7 })));

        assert_eq!(work["analysis"], "deep");
        assert_eq!(work["other"], 7);
        let restored = ChainPlan::from_work(&Some(work)).unwrap();
        assert_eq!(restored.task, "Write the report");
        assert_eq!(restored.user, "alice");
        assert_eq!(restored.cursor, 1);
        assert_eq!(restored.steps.len(), 1);
        assert_eq!(restored.steps[0].addressee, "branch");
        assert_eq!(restored.steps[0].branch.as_deref(), Some("research"));
        assert_eq!(restored.steps[0].extract, Some(json!({ "type": "object" })));
        assert!(ChainPlan::from_work(&None).is_none());
    }

    #[test]
    fn chain_step_target_covers_every_addressee_kind() {
        let plan = plan_with(Vec::new());

        assert!(
            chain_step("assistant").target(&plan).is_err(),
            "a chain never addresses the assistant"
        );
        assert!(chain_step("elsewhere").target(&plan).is_err());

        let mut branch = chain_step("branch");
        branch.branch = Some("feature".to_string());
        assert_eq!(
            branch.target(&plan).unwrap(),
            Target::Branch {
                branch: "feature".to_string(),
                workspace: "ws".to_string(),
                account: "alice".to_string(),
                generated: false,
            }
        );

        let mut named_branch = chain_step("branch");
        named_branch.name = Some("named".to_string());
        named_branch.workspace = Some("other".to_string());
        assert_eq!(
            named_branch.target(&plan).unwrap(),
            Target::Branch {
                branch: "named".to_string(),
                workspace: "other".to_string(),
                account: "alice".to_string(),
                generated: false,
            }
        );

        assert_eq!(
            chain_step("manager").target(&plan).unwrap(),
            Target::Manager {
                workspace: "ws".to_string()
            }
        );

        let mut role = chain_step("role");
        role.name = Some("reviewer".to_string());
        role.branch = Some("rb".to_string());
        assert_eq!(
            role.target(&plan).unwrap(),
            Target::Role {
                role: "reviewer".to_string(),
                branch: Some("rb".to_string()),
                workspace: "ws".to_string(),
                account: "alice".to_string(),
            }
        );
    }

    #[test]
    fn failure_text_names_the_failed_position_and_reason() {
        let mut plan = plan_with(vec![chain_step("branch"), chain_step("manager")]);
        plan.cursor = 1;

        assert_eq!(
            failure_text(&plan, "the step failed"),
            "chain step 2 of 2 failed: the step failed\n"
        );
    }

    #[test]
    fn describe_step_names_each_addressee() {
        let plan = plan_with(Vec::new());

        let mut branch = chain_step("branch");
        branch.branch = Some("feature".to_string());
        assert_eq!(describe_step(&branch, &plan), "branch `feature`");

        assert_eq!(
            describe_step(&chain_step("manager"), &plan),
            "the Manager of `ws`"
        );

        let mut role = chain_step("role");
        role.name = Some("reviewer".to_string());
        assert_eq!(describe_step(&role, &plan), "custom role `reviewer`");
        role.branch = Some("rb".to_string());
        assert_eq!(
            describe_step(&role, &plan),
            "custom role `reviewer` (branch `rb`)"
        );

        assert_eq!(
            describe_step(&chain_step("assistant"), &plan),
            "`assistant`"
        );
        assert_eq!(describe_step(&chain_step("other"), &plan), "`other`");
    }

    #[test]
    fn describe_conversation_names_each_kind() {
        let conv = |kind: Kind| Conversation {
            id: "c".to_string(),
            kind,
            role: "reviewer".to_string(),
            name: "feature".to_string(),
            workspace: "ws".to_string(),
            scope: String::new(),
            account: "alice".to_string(),
            ticket: String::new(),
            activity_at: String::new(),
        };

        assert_eq!(
            describe_conversation(&conv(Kind::Assistant)),
            "the assistant of `alice`"
        );
        assert_eq!(
            describe_conversation(&conv(Kind::Manager)),
            "the Manager of `ws`"
        );
        assert_eq!(
            describe_conversation(&conv(Kind::Branch)),
            "branch `feature`"
        );
        assert_eq!(
            describe_conversation(&conv(Kind::Role)),
            "custom role `reviewer`"
        );
        assert_eq!(
            describe_conversation(&conv(Kind::RoleBranch)),
            "custom role `reviewer`"
        );
        assert_eq!(
            describe_conversation(&conv(Kind::Chain)),
            "the chain conversation"
        );
    }

    #[tokio::test]
    async fn step_text_renders_first_next_and_last_with_the_stored_answer() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let conn = &crate::session::store().conn;
        let mut plan = plan_with(vec![
            {
                let mut step = chain_step("branch");
                step.branch = Some("research".to_string());
                step
            },
            chain_step("manager"),
            chain_step("assistant"),
        ]);
        let row = run_row();

        let first = step_text(&plan, &row, conn).await;
        assert!(first.contains("You are step 1 of 3 of a chain."));
        assert!(first.contains("Write the report"));
        assert!(first.contains("the Manager of `ws`"));
        assert!(!first.contains("The whole answer from"));

        plan.cursor = 1;
        let second = step_text(&plan, &row, conn).await;
        assert!(second.contains("You are step 2 of 3 of a chain."));
        assert!(second.contains("The whole answer from branch `research`:"));
        assert!(second.contains("the previous answer"));
        assert!(second.contains("`assistant`"));

        plan.cursor = 2;
        let last = step_text(&plan, &row, conn).await;
        assert!(last.contains("the last step"));
        assert!(last.contains("the previous answer"));
        assert!(last.contains("returned to the user `alice`"));
    }
}
