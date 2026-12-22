//! `Session` — the single source of truth for conversation persistence, owning the in-memory
//! history of the current turn.
//!
//! A turn: `Session::default()`; [`init`](Session::init) loads the persisted history and token
//! length; the turn's messages land via [`append_turn_message`](Session::append_turn_message); the
//! agent loop pushes and persists during tool rounds; [`finalize`](Session::finalize) persists the
//! final assistant response. An empty unpersisted tail at finalize is a no-op, surfaced to the
//! caller to log.

use std::fmt::Write;
use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwap;
use futures_util::future::join_all;

use crate::pipeline::board::BOARD;
use crate::prompt::{build_workspace_context, format_ticket_block, load_prompt, substitute};
use crate::tools::custom::AccountTools;
use crate::workspace::WORKSPACES;

use crate::agent::skills;
use crate::automations::{Automation, one_line};
use crate::custom_role::{CUSTOM_ROLES, CustomRole};
use crate::tools::active_models::{ModelKind, ModelSnapshot};
use crate::user_activity::Location;
use crate::{ChatMessage, ChatRole, Role, Workspace};

use super::TranscriptSnapshot;

/// Version of the Manager's cached leading context block: bump when Manager context blocks or its
/// prompt change, so an existing session rebuilds its block on the next turn.
const CONTEXT_VERSION: i64 = 1;

#[derive(Default)]
pub(crate) struct Session {
    history: Vec<ChatMessage>,
    /// Leading `history` entries already persisted: `history[..persisted_len]` mirrors the DB
    /// contiguously, the rest is exactly the unpersisted tail. Every successful persist advances
    /// this prefix over the span it wrote.
    persisted_len: usize,
    /// Real provider-reported session length, loaded at [`init`](Self::init) and updated after
    /// every agent call. `None` for sessions that never recorded one and for those the last
    /// compaction cleared.
    token_length: Option<u64>,
    /// Shared lock-free holder this session publishes live transcript snapshots into; `None` for a
    /// session not attached to a running agent. Set by
    /// [`attach_transcript`](Self::attach_transcript).
    transcript: Option<Arc<ArcSwap<TranscriptSnapshot>>>,
    /// The launch this session runs under: a custom role's definition plus resolved branch address,
    /// or a worker branch's address. `None` for built-in roles.
    pub(crate) launch: Option<crate::Launch>,
    /// Whether this turn's launch is the branch's own launch, so it may advance the branch's
    /// session pointer. A delegation reply/note carrying another launch's delegation view never
    /// advances it backwards.
    pub(crate) launch_own: bool,
    /// Whether this run staffs a pipeline stage: a stage is not a branch, and it is the one
    /// custom-role run that carries a workspace context.
    pub(crate) staffs_stage: bool,
    /// The account this run acts for — its admin flag and grant list, which decide the gated tools
    /// and model surfaces. Set by [`crate::Agent::new`].
    pub(crate) account: AccountTools,
    /// The provider this conversation holds, so every model call of a run goes to the same one,
    /// across a restart, a resume and a re-dispatch.
    provider: Option<crate::providers::selection::StoredProvider>,
    /// The turn this run writes into; every row persisted during the turn carries it.
    turn_id: Option<String>,
}

#[derive(Default)]
struct TurnBlocks {
    content: String,
    snapshot: Option<ModelSnapshot>,
    activity: Option<Location>,
    unreadable_lines: Vec<ChatMessage>,
}

/// Outcome of a [`Session::finalize`] call. The guard is deliberately logging-free: whether an
/// empty tail is expected (a drain cut) or anomalous depends on shutdown state this module does not
/// track, so the caller logs with full attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionFlush {
    Flushed,
    /// Nothing was unpersisted — everything committed is already durable; the caller decides
    /// whether the no-op is expected.
    NoUnpersistedTail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RewriteOutcome {
    Rewritten,
    /// The message is in the unpersisted tail, where a positional UPDATE would hit a different row
    /// — a conservative no-op.
    UnpersistedTailNoop,
}

/// The unresolved tool calls of the session's LAST tool-call frame plus the frame-level context the
/// sleep-delivery guard needs.
pub(crate) struct PendingToolFrame {
    pub calls: Vec<crate::ToolCall>,
    pub has_text: bool,
    pub call_count: usize,
}

/// Render the fixed system block a custom role's session opens with, right after the shared
/// identity sentence: this launch's folder and system, plus the media-delivery rule — a custom role
/// may be granted the media tools and learns nothing from the built-in prompts. The role's own
/// authorial text ([`crate::Launch::prompt`]) follows as the second system part.
fn custom_role_block(ws: &Workspace) -> String {
    substitute(
        &load_prompt("context/custom_role.md"),
        &[
            ("{{workspace}}", &ws.as_path().display().to_string()),
            ("{{operating_system}}", std::env::consts::OS),
            ("{{media_delivery}}", &crate::prompt::media_delivery()),
        ],
    )
}

fn role_opening(text: &str) -> String {
    let preamble = load_prompt("context/agent_preamble.md");
    format!("{}\n\n{text}", preamble.trim())
}

impl Session {
    // Begin a turn: load the persisted history and session length, record the persisted prefix and
    // publish the initial transcript snapshot. The user message comes separately via
    // [`append_turn_message`], after the resume-completion step settled any dangling tool calls.

    pub(crate) async fn init(&mut self, agent_id: &str) -> Result<()> {
        self.history = crate::session::store().load(agent_id).await;

        self.token_length = crate::session::store().get_token_length(agent_id).await;

        // Every model call of this run must go to the provider the conversation already holds, so a
        // restart resumes on it instead of re-selecting (and re-paying for a cold cache).
        self.provider = crate::session::store().get_provider(agent_id).await;

        self.persisted_len = self.history.len();

        self.publish_transcript();

        Ok(())
    }

    /// Begin a fresh turn: all its rows share a new identity.
    pub(crate) fn begin_turn(&mut self) {
        self.turn_id = Some(crate::generate_id());
    }

    /// Continue the last persisted identity-bearing user turn: a recovery retry injects no new
    /// message, and a new launch arriving while that turn is unanswered shares its turn so one
    /// answer settles both. Follow-up rows with no turn id are not turn boundaries.
    pub(crate) fn continue_last_turn(&mut self) {
        self.turn_id = self
            .history
            .iter()
            .rev()
            .filter(|msg| msg.role == ChatRole::User)
            .find_map(|msg| msg.turn_id.clone())
            .or_else(|| Some(crate::generate_id()));
    }

    /// Whether the last identity-bearing user turn already has a final answer: a launch arriving
    /// while that turn is still unanswered continues it instead of opening a turn of its own.
    #[must_use]
    pub(crate) fn last_user_turn_answered(&self) -> bool {
        let Some(at) = self
            .history
            .iter()
            .rposition(|msg| msg.role == ChatRole::User && msg.turn_id.is_some())
        else {
            return true;
        };
        self.history[at + 1..].iter().any(|msg| {
            msg.role == ChatRole::Assistant
                && !super::is_dangling_tool_call_frame(ChatRole::Assistant, &msg.content)
        })
    }

    fn current_turn_id(&mut self) -> String {
        self.turn_id.get_or_insert_with(crate::generate_id).clone()
    }

    /// Append a turn's messages and session context into the loaded session. A turn answers one
    /// message, or several, in arrival order. The per-turn blocks ride the FIRST message only.
    /// `pending_job_ids` and `notes` align with `messages`; a message persisted on behalf of a
    /// pending envelope records that row's id.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn append_turn_messages(
        &mut self,
        agent_id: &str,
        messages: &[&str],
        pending_job_ids: &[Option<&str>],
        round_job_id: Option<&str>,
        notes: &[bool],
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        channel: &str,
        user_name: &str,
        round_ts: Option<&str>,
    ) -> Result<()> {
        let present: Vec<(&str, Option<&str>, bool)> = messages
            .iter()
            .enumerate()
            .filter(|(_, message)| !message.is_empty())
            .map(|(i, message)| {
                (
                    *message,
                    pending_job_ids.get(i).copied().flatten(),
                    notes.get(i).copied().unwrap_or(false),
                )
            })
            .collect();
        for (at, (message, pending_job_id, note)) in present.into_iter().enumerate() {
            self.append_turn_message(
                agent_id,
                message,
                pending_job_id,
                if at == 0 { round_job_id } else { None },
                note,
                ws,
                role,
                work,
                channel,
                user_name,
                round_ts,
                at == 0,
            )
            .await?;
        }
        Ok(())
    }

    /// The launch pointer only a branch conversation keeps: a non-branch session (a built-in
    /// Manager/Assistant turn, a staffed stage) records no current launch.
    fn branch_launch_id<'a>(&'a self, agent_id: &str) -> Option<&'a str> {
        if self.staffs_stage || !self.launch_own || !crate::address::is_launch_branch_id(agent_id) {
            return None;
        }
        self.launch.as_ref().and_then(|launch| launch.id.as_deref())
    }

    /// Append this turn's user message and session context. The append half of [`init`](Self::init)
    /// lives here so the orchestrator can run the resume-completion step in between: the session
    /// loads WITHOUT the new message, the dangling calls are settled, then it lands. An empty `msg`
    /// is a no-op; `turn_first` marks the turn's first message; `round_ts` pins the timestamp so
    /// parallel members write byte-identical first messages. `pending_job_id` binds the message to
    /// the durable envelope that produced it; `note` marks an agent note.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn append_turn_message(
        &mut self,
        agent_id: &str,
        msg: &str,
        pending_job_id: Option<&str>,
        round_job_id: Option<&str>,
        note: bool,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        channel: &str,
        user_name: &str,
        round_ts: Option<&str>,
        turn_first: bool,
    ) -> Result<()> {
        if !msg.is_empty() {
            let is_new = self.history.is_empty();

            let TurnBlocks {
                content,
                snapshot: new_snapshot,
                activity,
                mut unreadable_lines,
            } = Self::turn_blocks(agent_id, msg, ws, role, &self.account, is_new, turn_first).await;
            let turn_id = self.current_turn_id();
            for line in &mut unreadable_lines {
                line.turn_id = Some(turn_id.clone());
            }
            let mut user_msg = crate::session::user_msg_with_ts(&content, round_ts);
            user_msg.turn_id = Some(turn_id);
            user_msg.pending_job_id = pending_job_id.map(str::to_string);
            user_msg.round_job_id = round_job_id.map(str::to_string);
            user_msg.note = note;

            if is_new {
                let (mut msgs, snapshot) = Self::build_context_messages(
                    ws,
                    role,
                    work,
                    &self.account,
                    user_name,
                    self.launch.as_ref(),
                    self.staffs_stage,
                )
                .await;
                msgs.push(user_msg);

                // Batch-write all messages and session context atomically. A launch session's
                // leading context block is `msgs` minus the turn message, and its length is
                // recorded in the SAME transaction so a later folder change rebuilds what was
                // WRITTEN.
                let block_len = self.launch.as_ref().map(|_| msgs.len() - 1);
                let at = msgs.len() - 1;
                msgs.splice(at..at, unreadable_lines);
                let meta =
                    super::BatchMetadata::context(channel, user_name, &ws.name, role.as_str())
                        .launch_id(self.branch_launch_id(agent_id))
                        .block_len(block_len)
                        .context_version(Some(CONTEXT_VERSION));
                crate::session::store()
                    .batch_append_with_context(agent_id, &msgs, meta)
                    .await?;
                self.take_persisted(msgs);

                if matches!(role, Role::Assistant) {
                    Self::persist_active_models_snapshot(agent_id, &snapshot).await;
                }
            } else {
                // A launch's folder is named on EVERY use, so the cached opening block must follow
                // the folder the branch now works in. The recorded folder is read BEFORE the append
                // rewrites it: it tells a change from a repeat use.
                let previous_workspace = if self.launch.is_some() {
                    crate::session::store()
                        .session_workspace_name(agent_id)
                        .await
                } else {
                    None
                };
                let folder_changed = self.launch.is_some()
                    && previous_workspace
                        .as_deref()
                        .is_some_and(|previous| previous != ws.name);
                // A Manager session whose cached context block predates the current Manager
                // context version rebuilds its leading system block without clearing history.
                let stale_context = matches!(role, Role::Manager)
                    && crate::session::store()
                        .context_version(agent_id)
                        .await
                        .is_some_and(|version| version != Some(CONTEXT_VERSION));
                if folder_changed || stale_context {
                    // Refreshed for EVERY folder change, including one whose previous folder no
                    // longer resolves: the block's recorded length is all that is needed.
                    self.refresh_context_block(agent_id, ws, role, work, user_name)
                        .await?;
                    if folder_changed && let Some(previous) = previous_workspace {
                        // The branch landed in a different folder, so the engine it held for the
                        // old one is unreferenced — release it.
                        crate::workspace_index::release_path_named_engine(&previous);
                    }
                }
                // Caching: the system prompt is NOT rebuilt every turn; the session DB caches the
                // first-turn message set. Only the folder change, a stale Manager context version
                // above, and `apply_summary` rebuild.
                let mut batch = unreadable_lines;
                batch.push(user_msg);
                crate::session::store()
                    .batch_append_with_context(
                        agent_id,
                        &batch,
                        super::BatchMetadata::context(channel, user_name, &ws.name, role.as_str())
                            .launch_id(self.branch_launch_id(agent_id)),
                    )
                    .await?;
                // Refresh the change-detection baseline only after the message carrying the
                // change-info is persisted — a failed append must not advance it. A successful
                // append with a failed baseline write merely re-fires the change-info:
                // self-healing.
                if let Some(snapshot) = new_snapshot {
                    Self::persist_active_models_snapshot(agent_id, &snapshot).await;
                }
                self.take_persisted(batch);
            }
            self.record_post_append(agent_id, activity).await;
            self.persisted_len = self.history.len();
            self.publish_transcript();
        }
        Ok(())
    }

    /// Record what only makes sense once the append landed: the activity state. A failed write is
    /// reported, not fatal.
    async fn record_post_append(&self, agent_id: &str, activity: Option<Location>) {
        if let Some(location) = activity
            && let Err(e) = crate::session::store()
                .set_user_activity(agent_id, location.as_str())
                .await
        {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to record the user-activity reference"
            );
        }
    }

    /// Rebuild the session's opening context block for a launch's folder change or a stale Manager
    /// context version: the block is the session's leading system run before any compaction summary,
    /// measured by its recorded length when one was written — never by re-rendering the previous
    /// folder, whose length follows live state and could drift.
    async fn refresh_context_block(
        &mut self,
        agent_id: &str,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        user_name: &str,
    ) -> Result<()> {
        let previous_block_len =
            if let Some(len) = crate::session::store().context_block_len(agent_id).await {
                len
            } else {
                let summary_prefix = load_prompt("context/summary_prefix.md");
                self.history
                    .iter()
                    .take_while(|message| message.role == ChatRole::System)
                    .take_while(|message| !message.content.starts_with(&summary_prefix))
                    .count()
            };
        let previous_block_len = previous_block_len.min(self.history.len());
        let (fresh, _) = Self::build_context_messages(
            ws,
            role,
            work,
            &self.account,
            user_name,
            self.launch.as_ref(),
            self.staffs_stage,
        )
        .await;
        let fresh_len = fresh.len();
        let mut rebuilt = fresh;
        rebuilt.extend_from_slice(&self.history[previous_block_len..]);
        crate::session::store()
            .replace_messages(
                agent_id,
                &rebuilt,
                Some(fresh_len),
                false,
                Some(CONTEXT_VERSION),
            )
            .await?;
        self.history = rebuilt;
        self.persisted_len = self.history.len();
        self.publish_transcript();
        Ok(())
    }

    /// Attach the shared lock-free holder this session publishes live transcript snapshots into.
    /// `Agent::new` calls it with the holder [`crate::agent::registry::AgentRegistry::register`]
    /// returned; it must run before the first mutation.
    pub(crate) fn attach_transcript(&mut self, holder: Arc<ArcSwap<TranscriptSnapshot>>) {
        self.transcript = Some(holder);
    }

    /// Publish a fresh read-only snapshot of the history and token count. No-op without a holder.
    fn publish_transcript(&self) {
        if let Some(holder) = &self.transcript {
            let snapshot = TranscriptSnapshot {
                history: self.history.clone(),
                token_count: self.token_length,
                updated_at: Some(chrono::Utc::now()),
            };
            holder.store(Arc::new(snapshot));
            crate::runtime_events::publish();
        }
    }

    /// The last message that is actually durable — what a reader of the store sees, unlike the
    /// in-memory tail.
    #[must_use]
    pub(crate) fn persisted_tail(&self) -> Option<&ChatMessage> {
        self.history[..self.persisted_len].last()
    }

    #[must_use]
    pub(crate) fn history(&self) -> &[ChatMessage] {
        &self.history
    }

    #[must_use]
    pub(crate) fn token_length(&self) -> Option<u64> {
        self.token_length
    }

    #[must_use]
    pub(crate) fn provider(&self) -> Option<&crate::providers::selection::StoredProvider> {
        self.provider.as_ref()
    }

    /// Record the conversation's provider. The in-memory value advances only when the metadata row
    /// took it, so a write that landed nowhere is retried by the next model call.
    pub(crate) async fn set_provider(
        &mut self,
        agent_id: &str,
        stored: Option<crate::providers::selection::StoredProvider>,
    ) {
        let outcome = crate::session::store()
            .set_provider(agent_id, stored.as_ref())
            .await;
        if let Err(e) = &outcome {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to record the session's provider"
            );
        }
        if let Ok(true) = outcome {
            self.provider = stored;
        }
    }

    /// In-memory only: the durable write is the caller's (`Agent::record_session_usage`).
    pub(crate) fn set_token_length(&mut self, token_length: Option<u64>) {
        self.token_length = token_length;
        self.publish_transcript();
    }

    fn take_persisted(&mut self, messages: impl IntoIterator<Item = ChatMessage>) {
        self.history.extend(messages);
    }

    pub(crate) fn push_assistant(&mut self, content: String) {
        let mut message = ChatMessage::assistant(content);
        message.turn_id.clone_from(&self.turn_id);
        self.history.push(message);
        self.publish_transcript();
    }

    /// Persist any unpersisted tail plus `messages` in one transaction, then deliver `messages` to
    /// memory and advance `persisted_len` over the whole span. On failure nothing is delivered.
    /// Unstamped messages belong to the current turn.
    pub(crate) async fn persist_messages(
        &mut self,
        agent_id: &str,
        messages: &[ChatMessage],
    ) -> Result<()> {
        debug_assert!(self.persisted_len <= self.history.len());
        let mut stored = messages.to_vec();
        for message in &mut stored {
            if message.turn_id.is_none() {
                message.turn_id.clone_from(&self.turn_id);
            }
        }
        let mut batch = Vec::with_capacity(self.history.len() - self.persisted_len + stored.len());
        batch.extend_from_slice(&self.history[self.persisted_len..]);
        for message in &mut batch {
            if message.turn_id.is_none() {
                message.turn_id.clone_from(&self.turn_id);
            }
        }
        batch.extend_from_slice(&stored);
        crate::session::store()
            .batch_append(agent_id, &batch)
            .await?;
        self.persisted_len += batch.len();
        self.take_persisted(stored);
        self.publish_transcript();
        Ok(())
    }

    /// The calls of the session's LAST tool-call frame whose results are missing — the
    /// resume-completion input.
    pub(crate) fn pending_tool_frame(&self) -> Option<PendingToolFrame> {
        let frame_idx = self.history.iter().rposition(super::is_tool_call_frame)?;
        let Some(super::DecodedNativeHistoryMessage::Assistant {
            content,
            tool_calls: Some(calls),
            ..
        }) = super::decode_native_history_message(&self.history[frame_idx])
        else {
            return None;
        };
        let has_text = content.as_deref().is_some_and(|t| !t.trim().is_empty());
        let call_count = calls.len();
        let mut completed: std::collections::HashSet<String> = std::collections::HashSet::default();
        for msg in &self.history[frame_idx + 1..] {
            if msg.role == ChatRole::Tool {
                if let Some(super::DecodedNativeHistoryMessage::ToolResult {
                    tool_call_id, ..
                }) = super::decode_native_history_message(msg)
                {
                    completed.insert(tool_call_id);
                }
            } else {
                break;
            }
        }
        let pending: Vec<crate::ToolCall> = calls
            .into_iter()
            .filter(|c| !completed.contains(&c.id))
            .collect();
        if pending.is_empty() {
            None
        } else {
            Some(PendingToolFrame {
                calls: pending,
                has_text,
                call_count,
            })
        }
    }

    /// Test-only thin wrapper over the store's self-transactional settle, mirrored into memory.
    #[cfg(test)]
    pub(crate) async fn settle_tool_results(
        &mut self,
        agent_id: &str,
        results: &[(String, String)],
        follow_up: &[ChatMessage],
    ) -> Result<()> {
        let settled = crate::session::store()
            .settle_tool_results(agent_id, results, follow_up)
            .await?;
        self.mirror_settled(settled)?;
        Ok(())
    }

    pub(crate) fn mirror_settled(&mut self, settled: Vec<super::SettledRow>) -> Result<()> {
        let Some(frame_idx) = self.history.iter().rposition(super::is_tool_call_frame) else {
            debug_assert!(
                false,
                "settle_tool_results called without a tool-call frame in history"
            );
            return Ok(());
        };
        self.history.truncate(frame_idx + 1);
        for row in settled {
            let role = row.role.parse::<ChatRole>().map_err(|e| {
                anyhow::anyhow!("settled session role {} is invalid: {e}", row.role)
            })?;
            self.take_persisted(std::iter::once(ChatMessage {
                role,
                content: row.content,
                turn_id: row.turn_id,
                pending_job_id: row.pending_job_id,
                round_job_id: row.round_job_id,
                note: row.note,
            }));
        }
        self.persisted_len = self.history.len();
        self.publish_transcript();
        Ok(())
    }

    pub(crate) fn push_messages_unpersisted(&mut self, messages: &[ChatMessage]) {
        self.take_persisted(messages.iter().cloned());
        self.publish_transcript();
    }

    /// Durable rewrite of the history message at `index`: persist to the store FIRST, then swap the
    /// in-memory entry, so a persist failure leaves memory untouched and the caller keeps its error
    /// path.
    ///
    /// `history[..persisted_len]` mirrors the DB rows contiguously in `id` order, so `index`
    /// addresses the same row in both places **only while it is within the persisted prefix**; an
    /// index in the tail returns [`RewriteOutcome::UnpersistedTailNoop`].
    pub(crate) async fn rewrite_message(
        &mut self,
        agent_id: &str,
        index: usize,
        content: String,
    ) -> Result<RewriteOutcome> {
        debug_assert!(self.persisted_len <= self.history.len());
        if index >= self.persisted_len {
            return Ok(RewriteOutcome::UnpersistedTailNoop);
        }
        crate::session::store()
            .rewrite_message_at(agent_id, index, &content)
            .await?;
        self.history[index].content = content;
        self.publish_transcript();
        Ok(RewriteOutcome::Rewritten)
    }

    /// Replace the in-memory and persisted history with a compacted version: a fresh system prompt,
    /// the `summary_text`, and the retention window `retention` names — the latest
    /// [`super::RETENTION_PER_SIDE`] user/assistant messages (tool traffic excluded) plus everything
    /// from the turn's start, or the recent complete tool rounds for a mid-run compaction. The
    /// messages this compaction deletes are dumped via [`super::compaction_dump`] and the path
    /// appended to the summary; a dump failure is fail-open. KV-cache: the Agent calls this with
    /// byte-identical parameters so the provider reuses the cached prefix. Returns `true` when the
    /// compacted history was persisted and applied; on a persist failure the full in-memory history
    /// is kept and `false` returned.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn apply_summary(
        &mut self,
        agent_id: &str,
        summary_text: &str,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        user_name: &str,
        retention: super::SummaryRetention,
    ) -> bool {
        let (mut compacted, snapshot) = Self::build_context_messages(
            ws,
            role,
            work,
            &self.account,
            user_name,
            self.launch.as_ref(),
            self.staffs_stage,
        )
        .await;
        let context_block_len = compacted.len();

        // Append the summary, then the retained turns in chronological order.
        let prefix = load_prompt("context/summary_prefix.md");
        let retained = match retention {
            super::SummaryRetention::TurnStart(turn_start) => {
                crate::session::select_retention_window(&self.history, turn_start)
            }
            super::SummaryRetention::MidRun => {
                crate::session::select_midrun_retention_window(&self.history)
            }
        };
        // Dump what this compaction deletes BEFORE persisting, so the path rides in the persisted
        // summary; a persist failure orphans the dump (accepted).
        let dump_path = super::compaction_dump::dump_deleted_messages(
            agent_id,
            &self.history,
            &retained,
            role,
            user_name,
        )
        .await;
        let mut summary = format!("{prefix}{summary_text}");
        if let Some(path) = &dump_path {
            summary.push_str("\n\n");
            let rendered_path = path.display().to_string();
            summary.push_str(&substitute(
                &load_prompt("context/summary_spill.md"),
                &[("{{path}}", rendered_path.as_str())],
            ));
        }
        compacted.push(ChatMessage::system(summary));
        compacted.extend(retained);

        // Persist the compacted history; only on success does the in-memory history follow.
        if let Err(e) = crate::session::store()
            .replace_messages(
                agent_id,
                &compacted,
                self.launch.as_ref().map(|_| context_block_len),
                true,
                Some(CONTEXT_VERSION),
            )
            .await
        {
            tracing::error!(
                agent_id = %agent_id,
                error = %e,
                "Failed to persist compacted session after summarization"
            );
            return false;
        }
        self.history = compacted;
        self.persisted_len = self.history.len();
        self.token_length = None;
        self.publish_transcript();
        // Refresh the change-detection baseline when the block was (re)rendered: a stale snapshot
        // would fire a spurious change-info after every compaction. Sections that did not re-render
        // keep their old baseline (accepted gap: the block is only re-rendered here).
        let block_rendered = snapshot.image.is_some() || snapshot.video.is_some();
        if matches!(role, Role::Assistant) && block_rendered {
            let merged = Self::merge_active_models_snapshot(agent_id, &snapshot).await;
            Self::persist_active_models_snapshot(agent_id, &merged).await;
        }
        true
    }

    // Flush any unpersisted history tail and advance the persisted prefix. No-op on an empty tail,
    // so a retained answer is never duplicated; the no-op surfaces as
    // [`SessionFlush::NoUnpersistedTail`]. Skipped by the agent-level cancel path.

    pub(crate) async fn finalize(&mut self, agent_id: &str) -> Result<SessionFlush> {
        debug_assert!(self.persisted_len <= self.history.len());
        if self.persisted_len == self.history.len() {
            return Ok(SessionFlush::NoUnpersistedTail);
        }
        self.persist_messages(agent_id, &[]).await?;
        Ok(SessionFlush::Flushed)
    }

    /// Build fresh system prompt + the work unit's ticket block for the current turn. `account`
    /// decides a guest's role prompt and model block; the admin holds every gated tool.
    ///
    /// Message order, which the cached prefix depends on: the role's opening, the universal rules,
    /// onboarding guide, active-models opts, then the workspace tail ([`Self::workspace_tail`]):
    /// workspace boilerplate (`<workspace-context>` carries `MEMORY.md` only for the account's own
    /// Assistant), skills, automations, personal files, workspaces, custom tools, custom
    /// roles, board context (Manager), ticket block.
    ///
    /// Called by [`Session::apply_summary`] and by [`Self::append_turn_message`]. The Assistant
    /// block is re-emitted on compaction, so long sessions never lose the capability info.
    ///
    /// A [`Role::Custom`] session opens with the fixed [`custom_role_block`], the launch's
    /// authorial text and then the universal rules, plus the `<custom-tools>` catalogue when its
    /// record names scripts. Every other built-in block is deliberately absent — the
    /// administrator's words are the whole definition — unless the role staffs a stage
    /// (`staffs_stage`), which gives it the shared workspace tail.
    async fn build_context_messages(
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        account: &AccountTools,
        user_name: &str,
        launch: Option<&crate::Launch>,
        staffs_stage: bool,
    ) -> (Vec<ChatMessage>, ModelSnapshot) {
        let is_admin = account.is_admin();
        // A `Role::Custom` session ALWAYS opens with the custom prompt: a launch without one
        // renders the fixed block with an empty authorial part instead of falling through to the
        // built-in path, which would `load_prompt("role/custom.md")` and panic.
        if role == &Role::Custom {
            let mut msgs = vec![ChatMessage::system(role_opening(&custom_role_block(ws)))];
            msgs.push(ChatMessage::system(
                launch.map_or("", |launch| launch.prompt.as_str()),
            ));
            msgs.extend(rule_blocks(*role, is_admin));
            let scripts = launch.map_or_else(Vec::new, |launch| {
                crate::tools::grants::scripts_of(&launch.tools)
            });
            if !scripts.is_empty() {
                msgs.push(ChatMessage::system(
                    crate::tools::custom::role_context_block(&scripts).await,
                ));
            }
            let connections = launch.map_or_else(Vec::new, |launch| {
                crate::tools::grants::connections_of(&launch.tools)
            });
            if !connections.is_empty() {
                let scope = crate::mcp::McpScope::Granted(connections);
                let block = crate::mcp::catalogue::context_block(&scope).await;
                if !block.is_empty() {
                    msgs.push(ChatMessage::system(block));
                }
            }
            // A custom role staffing a stage keeps the stage's tail, but the context in it is the
            // general summary: a custom role has no discovered context of its own.
            if staffs_stage {
                msgs.extend(Self::workspace_tail(ws, role, user_name, account, work).await);
            }
            return (msgs, ModelSnapshot::default());
        }

        let role_description = role.role_description_for(account);
        let mut msgs = Vec::with_capacity(9);
        msgs.push(ChatMessage::system(role_opening(&role_description)));
        msgs.extend(rule_blocks(*role, is_admin));

        // Onboarding guide (the admin's Assistant, while onboarding is live): it disappears at
        // `Finished`. The greeting kickoff persists `Finished` BEFORE the pipeline builds the
        // greeting's session, so the kickoff also arms a process-local flag consumed once.
        if matches!(role, Role::Assistant) && is_admin {
            let live = crate::config::CONFIG.onboarding_stage()
                != crate::config::OnboardingState::Finished;
            if live || crate::onboarding::take_greeting_guide_pending() {
                msgs.push(ChatMessage::system(crate::prompt::load_prompt(
                    "role/onboarding.md",
                )));
            }
        }

        // Assistant sessions carry the <active-models-opts> block: the active image/video models'
        // parameter envelope. Fail-open — no block when nothing renders.
        let mut snapshot = ModelSnapshot::default();
        if matches!(role, Role::Assistant)
            && let Some((block, rendered)) =
                crate::tools::active_models::render_block(account).await
        {
            msgs.push(ChatMessage::system(block));
            snapshot = rendered;
        }

        msgs.extend(Self::workspace_tail(ws, role, user_name, account, work).await);
        (msgs, snapshot)
    }

    /// The tail every session shares: the workspace boilerplate with the working role's context,
    /// the skills, the Assistant's own snapshots (never for a custom role), the board context and
    /// the `<current-ticket>` block.
    async fn workspace_tail(
        ws: &Workspace,
        role: &Role,
        user_name: &str,
        account: &AccountTools,
        work: &crate::work_unit::WorkUnit,
    ) -> Vec<ChatMessage> {
        let is_admin = account.is_admin();
        let (stored_context, board_context) = tokio::join!(
            lookup_workspace_context(ws, role),
            build_board_context(ws, role),
        );

        // The discovered summary and the project's own files, never one instead of the other: the
        // files come last, so what the project says about itself is not buried under a summary
        // derived from them.
        let files =
            build_workspace_context(ws.as_path(), carries_personal_memory(ws, *role, user_name))
                .await;
        let mut context = stored_context
            .as_deref()
            .filter(|stored| !stored.trim().is_empty())
            .unwrap_or_default()
            .to_string();
        if !files.trim().is_empty() {
            if !context.is_empty() {
                context.push_str("\n\n");
            }
            context.push_str(&files);
        }
        let workspace_context = crate::prompt::wrap_workspace_context(&context);

        let workspace_boilerplate = substitute(
            &load_prompt("context/workspace.md"),
            &[
                ("{{operating_system}}", std::env::consts::OS),
                ("{{workspace}}", &ws.as_path().display().to_string()),
                ("{{workspace_context}}", &workspace_context),
                (
                    "{{system_locale}}",
                    &sys_locale::get_locale().unwrap_or_else(|| "unknown".to_string()),
                ),
            ],
        );

        let skills = skills::load_skills(ws).await;

        let mut msgs = Vec::with_capacity(6);
        msgs.push(ChatMessage::system(&workspace_boilerplate));
        if !skills.is_empty() {
            msgs.push(ChatMessage::system(skills::skills_to_prompt(&skills, ws)));
        }
        if matches!(role, Role::Manager)
            && let Some(plans) = fetch_plans_listing(ws).await
        {
            msgs.push(ChatMessage::system(substitute(
                &load_prompt("context/workspace_plans.md"),
                &[("{{plans}}", &plans)],
            )));
        }
        // Assistant sessions carry the automation snapshot, the personal folder's shape, the
        // notes listing, the managed workspace list (admin only), the custom-tool catalogue and
        // the custom-role listing (admin only) — snapshot at session start.
        if matches!(role, Role::Assistant) {
            let mcp_scope = if is_admin {
                crate::mcp::McpScope::All
            } else {
                crate::mcp::McpScope::Granted(account.mcp_connections())
            };
            let (
                (automations, workspaces, personal_files, personal_notes, custom_roles),
                custom_tools,
                mcp_servers,
            ) = tokio::join!(
                fetch_assistant_context(user_name, is_admin),
                crate::tools::custom::context_block(account),
                crate::mcp::catalogue::context_block(&mcp_scope),
            );
            for block in assistant_context_blocks(
                is_admin,
                &automations,
                &workspaces,
                personal_files.as_deref(),
                personal_notes.as_deref(),
                &custom_roles,
                &custom_tools,
            ) {
                msgs.push(ChatMessage::system(&block));
            }
            if !mcp_servers.is_empty() {
                msgs.push(ChatMessage::system(&mcp_servers));
            }
        }
        if let Some(board_context) = board_context {
            msgs.push(ChatMessage::system(&board_context));
        }
        if let Some(t) = work.ticket() {
            msgs.push(ChatMessage::system(format_ticket_block(t)));
        }
        msgs
    }

    // Persist the `<active-models-opts>` baseline after the system prompt (re)build: only the ids
    // actually rendered (fail-open: a section absent from the block gets no baseline, so switching
    // it never fires a change-info). An empty snapshot clears any baseline. At compaction the
    // caller merges in the preserved baseline and only calls this when something re-rendered.
    async fn persist_active_models_snapshot(agent_id: &str, snapshot: &ModelSnapshot) {
        let json =
            (snapshot.image.is_some() || snapshot.video.is_some()).then(|| snapshot.to_json());
        if let Err(e) = crate::session::store()
            .set_active_models(agent_id, json.as_deref())
            .await
        {
            tracing::warn!(agent_id = %agent_id, error = %e, "Failed to persist active-models snapshot");
        }
    }

    /// Fill unrendered sections from the stored baseline, so a later switch still shows a change.
    async fn merge_active_models_snapshot(
        agent_id: &str,
        rendered: &ModelSnapshot,
    ) -> ModelSnapshot {
        let previous = crate::session::store()
            .get_active_models(agent_id)
            .await
            .and_then(|json| ModelSnapshot::from_json(&json));
        ModelSnapshot {
            image: rendered
                .image
                .clone()
                .or_else(|| previous.as_ref().and_then(|p| p.image.clone())),
            video: rendered
                .video
                .clone()
                .or_else(|| previous.as_ref().and_then(|p| p.video.clone())),
        }
    }

    /// The message one turn writes with the blocks it carries, from the top: the activity note, the
    /// personal-workspace report, an unreadable-message note and, nearest the user's text, a later
    /// Assistant turn's machine change-info. Only a turn's first message carries them.
    async fn turn_blocks(
        agent_id: &str,
        msg: &str,
        ws: &Workspace,
        role: &Role,
        account: &AccountTools,
        is_new: bool,
        turn_first: bool,
    ) -> TurnBlocks {
        if !turn_first {
            return TurnBlocks {
                content: msg.to_string(),
                ..TurnBlocks::default()
            };
        }
        let unreadable = super::unreadable::drain(agent_id);
        let (content, snapshot) = if !is_new && matches!(role, Role::Assistant) {
            Self::prepend_model_change(agent_id, msg, account).await
        } else {
            (msg.to_string(), None)
        };
        let content = if unreadable.note.is_empty() {
            content
        } else {
            format!("{}\n\n{content}", unreadable.note)
        };
        let content = crate::session::personal_changes::prepend_changes(&content, ws, role).await;
        let (content, activity) =
            super::activity::prepend(&content, agent_id, role, account.is_admin()).await;
        TurnBlocks {
            content,
            snapshot,
            activity,
            unreadable_lines: unreadable.lines,
        }
    }

    /// Detect a mid-session image/video model change against the persisted baseline. A guest is
    /// compared only on the sides it holds a tool for. On a change, returns the message with a
    /// change-info block prepended plus the snapshot to persist.
    async fn prepend_model_change(
        agent_id: &str,
        msg: &str,
        account: &AccountTools,
    ) -> (String, Option<ModelSnapshot>) {
        let Some(previous) = crate::session::store()
            .get_active_models(agent_id)
            .await
            .and_then(|json| ModelSnapshot::from_json(&json))
        else {
            return (msg.to_string(), None);
        };
        let current = ModelSnapshot::for_account(account);

        let mut advanced = previous.clone();
        let mut changed = Vec::new();
        if let (Some(old), Some(new)) = (previous.image.as_deref(), current.image.as_deref())
            && old != new
        {
            advanced.image = current.image.clone();
            changed.push((ModelKind::Image, old, new));
        }
        if let (Some(old), Some(new)) = (previous.video.as_deref(), current.video.as_deref())
            && old != new
        {
            advanced.video = current.video.clone();
            changed.push((ModelKind::Video, old, new));
        }
        if changed.is_empty() {
            return (msg.to_string(), None);
        }

        let blocks = join_all(
            changed
                .into_iter()
                .map(|(kind, old, new)| Self::model_change_block(kind, old, new)),
        )
        .await;

        (format!("{}\n\n{msg}", blocks.join("\n")), Some(advanced))
    }

    /// Build a change-info block for one model: "old → new" plus its capabilities from the catalog
    /// (or its static edit nuances); a change-only line otherwise.
    async fn model_change_block(kind: ModelKind, old: &str, new: &str) -> String {
        match crate::tools::active_models::render_section(kind, new).await {
            Some(section) => format!(
                "<model-change>Active {} model changed from {} to {}.\nNew model capabilities:\n{section}</model-change>",
                kind.label(),
                old,
                new
            ),
            None => format!(
                "<model-change>Active {} model changed from {} to {}.</model-change>",
                kind.label(),
                old,
                new
            ),
        }
    }
}

/// A board-state context block for the Manager: active tickets for the workspace, in the
/// `list_tickets` style. `None` for other roles or when nothing is active.
async fn build_board_context(ws: &Workspace, role: &Role) -> Option<String> {
    if !matches!(role, Role::Manager) {
        return None;
    }
    let board = BOARD.get()?;
    let tickets = board.list_all_tickets(Some(&ws.name), None).await.ok()?;
    let active: Vec<_> = tickets
        .into_iter()
        .filter(|t| !t.phase.is_unblocking())
        .collect();
    if active.is_empty() {
        return None;
    }
    let count = active.len();
    let mut output = format!(
        "<workspace-board>\nTickets in {} ({count} active):\n",
        ws.name
    );
    for t in &active {
        let _ = writeln!(output, "{}", t.short_display());
    }
    output.push_str("</workspace-board>");
    Some(output)
}

const MAX_WORKSPACE_SUMMARY_CHARS: usize = 1000;

/// Fetch the data for the Assistant's context blocks. Fail-open per store: a read error yields
/// empty data, so the block is omitted.
async fn fetch_assistant_context(
    user_name: &str,
    is_admin: bool,
) -> (
    Vec<Automation>,
    Vec<(Workspace, Option<String>)>,
    Option<String>,
    Option<String>,
    Vec<CustomRole>,
) {
    let automations = async {
        if crate::automations::AUTOMATIONS.get().is_none() {
            return Vec::new();
        }
        crate::automations::list_user_automations(user_name)
            .await
            .unwrap_or_default()
    };
    let workspaces = async {
        if !is_admin {
            return Vec::new();
        }
        let Some(workspaces) = WORKSPACES.get() else {
            return Vec::new();
        };
        let Ok(all) = workspaces.list().await else {
            return Vec::new();
        };
        let managed: Vec<Workspace> = all
            .into_iter()
            .filter(|w| !w.name.starts_with("personal:"))
            .collect();
        // The plans folders exist before the Assistant can read, list or search them.
        for w in &managed {
            match crate::plans::ensure_for(w).await {
                Ok(Some(_)) => {}
                Ok(None) => tracing::warn!(
                    workspace_name = %w.name,
                    reason = crate::plans::folder_refusal(w).unwrap_or("no plans folder"),
                    "Skipping plans folder for the workspace"
                ),
                Err(e) => tracing::warn!(
                    workspace_name = %w.name,
                    error = %e,
                    "Failed to ensure plans folder for the Assistant context"
                ),
            }
        }
        let summaries = join_all(
            managed
                .iter()
                .map(|w| workspaces.get_general_context(&w.name)),
        )
        .await
        .into_iter()
        .map(|res| res.ok().flatten())
        .collect::<Vec<_>>();
        managed.into_iter().zip(summaries).collect()
    };
    let custom_roles = async {
        if !is_admin {
            return Vec::new();
        }
        if CUSTOM_ROLES.get().is_none() {
            return Vec::new();
        }
        crate::custom_role::list().await.unwrap_or_default()
    };
    tokio::join!(
        automations,
        workspaces,
        fetch_personal_files(user_name),
        fetch_personal_notes(user_name),
        custom_roles
    )
}

/// Whether the file-derived workspace context carries the account's personal memory (`MEMORY.md`):
/// only the Assistant of the account whose personal workspace it is. A `MEMORY.md` in a managed
/// workspace is nobody's continuity record.
fn carries_personal_memory(ws: &Workspace, role: Role, user_name: &str) -> bool {
    matches!(role, Role::Assistant)
        && crate::users::is_valid_personal_user_name(user_name)
        && crate::users::personal_user_name(&ws.name) == Some(user_name)
}

/// The rules every run carries, right after its opening: where it may write, and that the
/// repository's git state is not its to touch. The admin's Assistant gets the frame that says so.
fn rule_blocks(role: Role, is_admin: bool) -> Vec<ChatMessage> {
    if matches!(role, Role::Assistant) && is_admin {
        vec![ChatMessage::system(load_prompt(
            "context/workspace_frame_admin.md",
        ))]
    } else if matches!(role, Role::Manager) {
        vec![
            ChatMessage::system(load_prompt("context/workspace_scope.md")),
            ChatMessage::system(load_prompt("context/workspace_scope_manager.md")),
            ChatMessage::system(load_prompt("context/version_control.md")),
        ]
    } else {
        vec![
            ChatMessage::system(load_prompt("context/workspace_scope.md")),
            ChatMessage::system(load_prompt("context/version_control.md")),
        ]
    }
}

/// Compose the Assistant-only system-prompt blocks from pre-fetched data. Pure and fail-open: a
/// block is omitted when its content is empty. Order: automations → personal files → personal
/// notes → workspaces → custom tools → custom roles.
fn assistant_context_blocks(
    is_admin: bool,
    automations: &[Automation],
    workspaces: &[(Workspace, Option<String>)],
    personal_files: Option<&str>,
    personal_notes: Option<&str>,
    custom_roles: &[CustomRole],
    custom_tools: &str,
) -> Vec<String> {
    let mut blocks = Vec::new();
    if let Some(lines) = render_automation_lines(automations) {
        blocks.push(substitute(
            &load_prompt("context/automations.md"),
            &[("{{automations}}", &lines)],
        ));
    }
    if let Some(lines) = personal_files {
        blocks.push(substitute(
            &load_prompt("context/personal_files.md"),
            &[("{{folders}}", lines)],
        ));
    }
    if let Some(lines) = personal_notes {
        blocks.push(substitute(
            &load_prompt("context/personal_notes.md"),
            &[("{{notes}}", lines)],
        ));
    }
    if is_admin && let Some(lines) = render_workspace_lines(workspaces) {
        blocks.push(substitute(
            &load_prompt("context/workspaces.md"),
            &[("{{workspaces}}", &lines)],
        ));
    }
    if !custom_tools.is_empty() {
        blocks.push(custom_tools.to_string());
    }
    if is_admin && let Some(lines) = render_custom_role_lines(custom_roles) {
        blocks.push(substitute(
            &load_prompt("context/custom_roles.md"),
            &[("{{roles}}", &lines)],
        ));
    }
    blocks
}

fn render_automation_lines(automations: &[Automation]) -> Option<String> {
    if automations.is_empty() {
        return None;
    }
    let mut out = String::new();
    for automation in automations {
        let fire = crate::automations::format_fire_time(&automation.next_fire_at)
            .unwrap_or_else(|_| automation.next_fire_at.clone());
        let schedule = automation.schedule_label();
        let text = one_line(&automation.text);
        let _ = write!(
            out,
            "- {}, {schedule}, {text}, next fire: {fire}",
            automation.id
        );
        if let Some(trigger) = &automation.trigger {
            let _ = write!(out, ", trigger: {}", trigger.render());
        }
        if let Some(target) = automation.role_target() {
            let _ = write!(out, ", {target}");
        }
        out.push('\n');
    }
    Some(out.trim_end().to_string())
}

/// One entry per managed workspace — name, status, path, plus a collapsed discovery summary when
/// one exists. Personal rows are filtered upstream. `None` when nothing remains.
fn render_workspace_lines(workspaces: &[(Workspace, Option<String>)]) -> Option<String> {
    let mut out = String::new();
    for (ws, summary) in workspaces {
        let plans = crate::plans::folder_for(ws)
            .map(|path| format!(" — plans: {}", path.display()))
            .unwrap_or_default();
        let _ = writeln!(out, "- {} ({}): {}{plans}", ws.name, ws.status, ws.path);
        if let Some(summary) = summary.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            let _ = writeln!(
                out,
                "  {}",
                crate::util::truncate(
                    &summary.split_whitespace().collect::<Vec<_>>().join(" "),
                    MAX_WORKSPACE_SUMMARY_CHARS,
                )
            );
        }
    }
    (!out.is_empty()).then(|| out.trim_end().to_string())
}

/// Bound on a role's quoted prompt opening; the full prompt is read at launch time.
const MAX_ROLE_EXCERPT_CHARS: usize = 500;

/// One entry per custom role: name, behaviour token and tool set on the first line, the opening of
/// the authored prompt on the second. `None` when no roles are defined.
fn render_custom_role_lines(roles: &[CustomRole]) -> Option<String> {
    if roles.is_empty() {
        return None;
    }
    let mut out = String::new();
    for role in roles {
        let tools = if role.tools.is_empty() {
            "none".to_string()
        } else {
            crate::tools::grants::describe_all(&role.tools).join(", ")
        };
        let _ = writeln!(
            out,
            "- {} (behaviour: {}, tools: {tools})",
            role.name,
            role.behavior.as_str(),
        );
        let _ = writeln!(out, "  {}", role_prompt_excerpt(&role.prompt));
    }
    Some(out.trim_end().to_string())
}

/// The opening of a role's authored prompt: whitespace collapsed, then cut to
/// [`MAX_ROLE_EXCERPT_CHARS`] on a char boundary (a role's text may be Russian) with an ellipsis.
/// Never a model-written summary.
fn role_prompt_excerpt(prompt: &str) -> String {
    let collapsed = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    crate::util::truncate(&collapsed, MAX_ROLE_EXCERPT_CHARS)
}

/// The session-start `<workspace-structure>` picture for the user's personal folder: its immediate
/// child folders with file counts plus the files directly in it, rendered without a single path.
/// `None` when it shows nothing of the user's or cannot be walked.
async fn fetch_personal_files(user_name: &str) -> Option<String> {
    if !crate::users::is_valid_personal_user_name(user_name) {
        return None;
    }
    let root = crate::users::personal_workspace_path(user_name);
    tokio::task::spawn_blocking(move || {
        crate::session::personal_changes::personal_folder_picture(&root)
    })
    .await
    .ok()
    .flatten()
}

/// The session-start `<personal-notes>` listing of the user's notes (workspace-relative paths with
/// local `YYYY-MM-DD` dates, newest first). `None` when there are no notes or it cannot be walked.
async fn fetch_personal_notes(user_name: &str) -> Option<String> {
    if !crate::users::is_valid_personal_user_name(user_name) {
        return None;
    }
    let root = crate::users::personal_workspace_path(user_name);
    tokio::task::spawn_blocking(move || crate::personal_notes::listing(&root))
        .await
        .ok()
        .flatten()
}

/// The session-start `<workspace-plans>` listing of a workspace's plans folder (paths relative to
/// the folder with local `YYYY-MM-DD` dates, newest first). `None` when there are no plan files or
/// the folder cannot be ensured/walked.
async fn fetch_plans_listing(ws: &Workspace) -> Option<String> {
    let root = crate::plans::ensure_for(ws).await.ok()??;
    tokio::task::spawn_blocking(move || crate::personal_notes::listing_folder(&root))
        .await
        .ok()
        .flatten()
}

/// The discovered workspace summary the working role reads; `None` when none exists.
async fn lookup_workspace_context(ws: &Workspace, role: &Role) -> Option<String> {
    if matches!(role, Role::Custom) {
        return crate::prompt::stored_general_context(ws).await;
    }
    crate::workspace::store()
        .get_context(&ws.name, role.as_str())
        .await
        .ok()?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assistant_context_blocks_renders_personal_notes_independently() {
        let blocks = assistant_context_blocks(
            false,
            &[],
            &[],
            None,
            Some("- notes/topic.md — 2026-03-10"),
            &[],
            "",
        );
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].contains("<personal-notes>"), "{}", blocks[0]);
        assert!(
            blocks[0].contains("- notes/topic.md — 2026-03-10"),
            "{}",
            blocks[0]
        );
        assert!(
            !blocks[0].contains("<workspace-structure>"),
            "{}",
            blocks[0]
        );
    }

    #[test]
    fn only_an_own_launch_advances_the_branch_pointer() {
        let branch = crate::address::AgentAddress::custom_role("writer", Some("draft")).id();
        let mut launch = crate::util::test::launch(Role::Custom, &branch);
        launch.id = Some("branch_launch".to_string());
        let mut session = Session::default();
        session.launch = Some(launch);
        assert_eq!(
            session.branch_launch_id(&branch),
            None,
            "a delegation reply never moves the branch pointer"
        );
        session.launch_own = true;
        assert_eq!(session.branch_launch_id(&branch), Some("branch_launch"));
        assert_eq!(
            session.branch_launch_id(&crate::address::AgentAddress::manager("ws").id()),
            None,
            "a non-branch conversation keeps no launch pointer"
        );
        session.staffs_stage = true;
        assert_eq!(session.branch_launch_id(&branch), None);
    }

    /// Mid-session change detection: switching image AND video models against a persisted baseline
    /// fires one change-info per model and does not re-fire once advanced.
    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn prepend_model_change_detects_switch_and_refreshes_baseline() {
        crate::util::test::init_test_stores().await;
        let _config = crate::util::test::ConfigFixture::snapshot();
        // Empty-catalog seeds: both lookups return a fresh empty catalog with no network fetch, so
        // the change path exercises the change-only fallback hermetically, and the caches stay
        // Fresh.
        crate::tools::media_catalog::image::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::image::ImageCatalog::default(),
        )));
        crate::tools::media_catalog::video::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::video::VideoCatalog::default(),
        )));
        let agent_id = "test_assistant_change";

        let _ = crate::config::CONFIG.set_string_field("image_gen_model", "model-a");
        let _ = crate::config::CONFIG.set_string_field("video_model", "video-a");
        let baseline = ModelSnapshot::for_account(&AccountTools::admin());
        crate::session::store()
            .set_active_models(agent_id, Some(&baseline.to_json()))
            .await
            .expect("baseline persisted");

        let _ = crate::config::CONFIG.set_string_field("image_gen_model", "model-b");
        let _ = crate::config::CONFIG.set_string_field("video_model", "video-b");
        let (out, new_snapshot) =
            Session::prepend_model_change(agent_id, "hello", &AccountTools::admin()).await;
        assert!(
            out.starts_with(
                "<model-change>Active image model changed from model-a to model-b.</model-change>\n\
                 <model-change>Active video model changed from video-a to video-b.</model-change>"
            ),
            "unexpected change-info: {out:?}"
        );
        assert!(out.ends_with("\n\nhello"));
        let new_snapshot = new_snapshot.expect("snapshot returned for persistence");

        // Persist the new baseline as a caller does: the same switches must not re-fire.
        crate::session::store()
            .set_active_models(agent_id, Some(&new_snapshot.to_json()))
            .await
            .expect("baseline advanced");
        let (out, snapshot) =
            Session::prepend_model_change(agent_id, "again", &AccountTools::admin()).await;
        assert_eq!(out, "again");
        assert!(snapshot.is_none());

        let (out, snapshot) = Session::prepend_model_change(
            "test_assistant_no_baseline",
            "hello",
            &AccountTools::admin(),
        )
        .await;
        assert_eq!(out, "hello");
        assert!(snapshot.is_none());
    }

    #[tokio::test]
    async fn rewrite_message_persists_then_swaps_the_addressed_index() {
        crate::util::test::init_test_stores().await;
        let agent_id = "test_rewrite_ok";
        let seed = vec![
            ChatMessage::system("role"),
            ChatMessage::user("[IMAGE:/tmp/a.png] first"),
            ChatMessage::assistant("<|image|> leaked token"),
        ];
        crate::session::store()
            .batch_append(agent_id, &seed)
            .await
            .unwrap();
        let mut session = Session::default();
        session.history = seed;
        session.persisted_len = session.history.len();

        let outcome = session
            .rewrite_message(agent_id, 2, "rewritten".to_string())
            .await
            .unwrap();
        assert_eq!(outcome, RewriteOutcome::Rewritten);

        assert_eq!(session.history[2].content, "rewritten");
        assert_eq!(
            session.history[1].content, "[IMAGE:/tmp/a.png] first",
            "the neighbouring user row is untouched"
        );

        let msgs = crate::session::store().load(agent_id).await;
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1].content, "[IMAGE:/tmp/a.png] first");
        assert_eq!(msgs[2].content, "rewritten");
    }

    #[tokio::test]
    async fn rewrite_message_persist_failure_leaves_history_untouched() {
        crate::util::test::init_test_stores().await;
        let agent_id = "test_rewrite_persist_fail";
        // A different agent's row: the positional UPDATE for `agent_id` finds no row at index 1.
        crate::session::store()
            .batch_append(
                "other_agent",
                &[ChatMessage::user("[IMAGE:/tmp/a.png] other")],
            )
            .await
            .unwrap();

        let mut session = Session {
            history: vec![
                ChatMessage::system("role"),
                ChatMessage::user("[IMAGE:/tmp/a.png] mine"),
            ],
            persisted_len: 2, // idx 1 < persisted_len → the guard passes
            ..Default::default()
        };

        let err = session
            .rewrite_message(agent_id, 1, "rewritten".to_string())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("no message row at index 1"),
            "store error propagates: {err}"
        );
        assert_eq!(
            session.history[1].content, "[IMAGE:/tmp/a.png] mine",
            "in-memory history untouched on persist failure (ordering invariant)"
        );
    }

    /// A message that could not be read is written into the transcript by the conversation's own
    /// next turn, never by the listener that received it.
    #[tokio::test]
    async fn an_unreadable_line_is_written_by_the_next_turn_ahead_of_its_message() {
        crate::util::test::init_test_stores().await;
        let agent_id = "unreadable_turn_probe";
        let ws = crate::workspace::test_ws_named("/data/proj", "personal:admin");
        let mut session = Session::default();
        session.init(agent_id).await.unwrap();

        crate::session::unreadable::record(agent_id, "Ada", "an article-formatted message");
        assert!(
            crate::session::store().load(agent_id).await.is_empty(),
            "the listener writes nothing into the conversation"
        );

        session
            .append_turn_message(
                agent_id,
                "next message",
                None,
                None,
                false,
                &ws,
                &crate::Role::Worker,
                &crate::work_unit::WorkUnit::Turn,
                "telegram",
                "ada",
                None,
                true,
            )
            .await
            .unwrap();

        let rows = crate::session::store().load(agent_id).await;
        let line = rows
            .iter()
            .position(|row| row.content == crate::session::unreadable::NOTICE)
            .expect("the product line is in the transcript");
        assert_eq!(rows[line].role, crate::ChatRole::System);
        assert_eq!(
            line + 2,
            rows.len(),
            "the line sits immediately ahead of the turn's own message: {rows:?}"
        );
        assert_eq!(rows[line + 1].role, crate::ChatRole::User);
        assert!(
            rows[line + 1].content.contains("<unreadable-message>"),
            "the note rides the message the turn stores: {}",
            rows[line + 1].content
        );
        assert!(
            rows[line + 1]
                .content
                .contains("Ada sent an article-formatted message"),
            "{}",
            rows[line + 1].content
        );
    }

    /// The personal memory (`MEMORY.md`) is the owning account's Assistant-only continuity record:
    /// another role, another account's Assistant, a managed workspace and a non-agent model call
    /// all get none of it.
    #[tokio::test]
    #[serial_test::serial(active_models)] // seeds the process-global catalog caches
    async fn personal_memory_reaches_only_the_owning_assistant() {
        const MEMORY: &str = "durable preference: tea over coffee";
        const SHARED: &str = "the user's folder";

        async fn context(ws: &Workspace, role: crate::Role, user_name: &str) -> String {
            Session::build_context_messages(
                ws,
                &role,
                &crate::work_unit::WorkUnit::Turn,
                &AccountTools::default(),
                user_name,
                None,
                false,
            )
            .await
            .0
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
        }

        crate::util::test::init_test_stores().await;
        crate::tools::media_catalog::image::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::image::ImageCatalog::default(),
        )));
        crate::tools::media_catalog::video::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::video::VideoCatalog::default(),
        )));

        let user = "memory_gate_owner";
        let personal = crate::users::personal_workspace_struct(user);
        std::fs::create_dir_all(personal.as_path()).unwrap();
        std::fs::write(personal.as_path().join("MEMORY.md"), MEMORY).unwrap();
        std::fs::write(personal.as_path().join("README.md"), SHARED).unwrap();

        let assistant = context(&personal, crate::Role::Assistant, user).await;
        assert!(assistant.contains("--- MEMORY.md ---"));
        assert!(assistant.contains(MEMORY));

        for role in [
            crate::Role::Manager,
            crate::Role::Engineer,
            crate::Role::Analyst,
            crate::Role::Worker,
            crate::Role::Qa,
            crate::Role::Reviewer,
            crate::Role::Discovery,
            crate::Role::Maintainer,
            crate::Role::Sanitation,
        ] {
            let rendered = context(&personal, role, user).await;
            assert!(
                !rendered.contains(MEMORY),
                "{role:?} in a personal folder received the memory"
            );
            assert!(
                rendered.contains(SHARED),
                "{role:?} lost the rest of the workspace context"
            );
        }

        let stranger = context(&personal, crate::Role::Assistant, "memory_gate_other").await;
        assert!(!stranger.contains(MEMORY));

        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(dir.path().join("MEMORY.md"), MEMORY).unwrap();
        std::fs::write(dir.path().join("README.md"), SHARED).unwrap();
        let project =
            crate::workspace::test_ws_named(&dir.path().to_string_lossy(), "memory_gate_project");
        for role in [crate::Role::Assistant, crate::Role::Analyst] {
            let rendered = context(&project, role, user).await;
            assert!(
                !rendered.contains(MEMORY),
                "{role:?} in a managed workspace received its MEMORY.md"
            );
            assert!(rendered.contains(SHARED));
        }

        let mut messages = Vec::new();
        crate::prompt::prepend_general_context(&mut messages, &personal).await;
        assert!(
            messages.iter().any(|m| m.content.contains(SHARED)),
            "the rest of the workspace context must still render"
        );
        assert!(messages.iter().all(|m| !m.content.contains(MEMORY)));
    }

    /// A real turn stamps every row with its turn id and each message with its own pending-envelope
    /// binding; a launch arriving on an unanswered turn continues that turn.
    #[tokio::test]
    async fn a_real_turn_stamps_pending_and_turn_identity() {
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws_named("/tmp/identity_turn", "identity_turn_ws");
        let agent_id = "identity_turn_agent";
        let mut session = Session::default();
        session.init(agent_id).await.unwrap();
        session.begin_turn();
        session
            .append_turn_messages(
                agent_id,
                &["first task", "second task"],
                &[Some("launch_first"), Some("launch_second")],
                None,
                &[false, false],
                &ws,
                &crate::Role::Worker,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
            )
            .await
            .unwrap();
        session.push_assistant("the answer".to_string());
        session.finalize(agent_id).await.unwrap();
        assert!(session.last_user_turn_answered());

        let rows = crate::session::store().load(agent_id).await;
        let users: Vec<_> = rows
            .iter()
            .filter(|row| row.role == crate::ChatRole::User)
            .collect();
        assert_eq!(users.len(), 2);
        let turn = users[0].turn_id.clone().expect("the turn id");
        assert_eq!(users[1].turn_id.as_deref(), Some(turn.as_str()));
        assert_eq!(users[0].pending_job_id.as_deref(), Some("launch_first"));
        assert_eq!(users[1].pending_job_id.as_deref(), Some("launch_second"));
        let assistant = rows.last().expect("the answer row");
        assert_eq!(assistant.turn_id.as_deref(), Some(turn.as_str()));
        assert_eq!(
            crate::session::store()
                .completed_answer_for(agent_id, "launch_first")
                .await
                .unwrap()
                .as_deref(),
            Some("the answer")
        );

        let cut = "identity_turn_cut";
        let mut session = Session::default();
        session.init(cut).await.unwrap();
        session.begin_turn();
        session
            .append_turn_message(
                cut,
                "cut task",
                Some("launch_cut"),
                None,
                false,
                &ws,
                &crate::Role::Worker,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
                true,
            )
            .await
            .unwrap();
        session.finalize(cut).await.unwrap();
        assert!(!session.last_user_turn_answered());
        session.continue_last_turn();
        session
            .append_turn_message(
                cut,
                "next launch",
                Some("launch_next"),
                None,
                false,
                &ws,
                &crate::Role::Worker,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
                true,
            )
            .await
            .unwrap();
        session.push_assistant("both answered".to_string());
        session.finalize(cut).await.unwrap();

        let ids = crate::session::store()
            .pending_job_ids_in_turn(cut, "launch_cut")
            .await
            .unwrap();
        assert_eq!(ids, vec!["launch_cut", "launch_next"]);
        assert_eq!(
            crate::session::store()
                .completed_answer_for(cut, "launch_cut")
                .await
                .unwrap()
                .as_deref(),
            Some("both answered"),
            "the continued turn's answer belongs to both launches"
        );

        let follow = "identity_turn_followup";
        crate::util::test::seed_session_row_with_identity(
            &crate::session::store().conn,
            follow,
            "user",
            "cut task",
            Some("turn_followup"),
            Some("launch_followup"),
        )
        .await;
        crate::util::test::seed_session_row_with_identity(
            &crate::session::store().conn,
            follow,
            "user",
            "[image]",
            None,
            None,
        )
        .await;
        let mut session = Session::default();
        session.init(follow).await.unwrap();
        assert!(
            !session.last_user_turn_answered(),
            "a follow-up row with no turn id is not a turn boundary"
        );
        session.continue_last_turn();
        session
            .append_turn_message(
                follow,
                "next launch",
                Some("launch_followup_next"),
                None,
                false,
                &ws,
                &crate::Role::Worker,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
                true,
            )
            .await
            .unwrap();
        session.push_assistant("followed answer".to_string());
        session.finalize(follow).await.unwrap();
        let ids = crate::session::store()
            .pending_job_ids_in_turn(follow, "launch_followup")
            .await
            .unwrap();
        assert_eq!(ids, vec!["launch_followup", "launch_followup_next"]);
        assert_eq!(
            crate::session::store()
                .completed_answer_for(follow, "launch_followup")
                .await
                .unwrap()
                .as_deref(),
            Some("followed answer")
        );
    }

    /// A note row is marked at persistence, so recovery tells it from an owning message without
    /// reading the prompt's frame or the pending envelope (which may already be gone).
    #[tokio::test]
    async fn an_appended_note_row_is_marked_as_a_note() {
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws_named("/tmp/note_turn", "note_turn_ws");
        let agent_id = "note_turn_agent";
        let mut session = Session::default();
        session.init(agent_id).await.unwrap();
        session.begin_turn();
        session
            .append_turn_messages(
                agent_id,
                &["the task", "a note"],
                &[Some("launch_task"), Some("launch_note")],
                None,
                &[false, true],
                &ws,
                &crate::Role::Worker,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
            )
            .await
            .unwrap();
        let rows = crate::session::store().load(agent_id).await;
        let users: Vec<_> = rows
            .iter()
            .filter(|row| row.role == crate::ChatRole::User)
            .collect();
        assert!(!users[0].note, "the task message is not a note");
        assert!(users[1].note, "the note row carries its durable marker");
    }
    /// A Manager's context carries the `<workspace-plans>` listing and its plans-folder scope
    /// exception.
    #[tokio::test]
    async fn manager_context_carries_the_plans_listing_and_scope() {
        crate::util::test::init_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let name = format!("manager_ctx_{}", crate::generate_id());
        let ws = crate::workspace::test_ws_named(&dir.path().to_string_lossy(), &name);
        let plans = crate::plans::ensure(&name).await.unwrap();
        std::fs::write(plans.join("feature_plan.md"), "the draft").unwrap();

        let (msgs, _) = Session::build_context_messages(
            &ws,
            &crate::Role::Manager,
            &crate::work_unit::WorkUnit::Turn,
            &AccountTools::default(),
            "tester",
            None,
            false,
        )
        .await;
        let joined = msgs
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("<workspace-plans>"), "{joined}");
        assert!(joined.contains("feature_plan.md"), "{joined}");
        crate::plans::remove(&name).await.unwrap();
    }

    /// An existing Manager session whose recorded context version is stale rebuilds its leading
    /// system block on the next turn without clearing history; a new session records the current
    /// version.
    #[tokio::test]
    async fn stale_manager_context_version_refreshes_the_leading_system_block() {
        crate::util::test::init_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let name = format!("manager_stale_{}", crate::generate_id());
        let ws = crate::workspace::test_ws_named(&dir.path().to_string_lossy(), &name);
        let plans = crate::plans::ensure(&name).await.unwrap();
        std::fs::write(plans.join("plan.md"), "the plan").unwrap();
        let agent_id = crate::address::AgentAddress::manager(&name).id();

        let summary = format!("{}kept summary", load_prompt("context/summary_prefix.md"));
        let old = vec![
            ChatMessage::system("OLD MANAGER CONTEXT"),
            ChatMessage::system(summary.clone()),
            ChatMessage::user("old user"),
        ];
        let meta = crate::session::BatchMetadata::context("gui", "tester", &name, "manager");
        crate::session::store()
            .batch_append_with_context(&agent_id, &old, meta)
            .await
            .unwrap();

        let mut session = Session::default();
        session.init(&agent_id).await.unwrap();
        session.begin_turn();
        session
            .append_turn_message(
                &agent_id,
                "new request",
                None,
                None,
                false,
                &ws,
                &crate::Role::Manager,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
                true,
            )
            .await
            .unwrap();

        let rows = crate::session::store().load(&agent_id).await;
        assert!(
            !rows.iter().any(|row| row.content == "OLD MANAGER CONTEXT"),
            "the stale leading block is replaced: {rows:?}"
        );
        let leading: Vec<&str> = rows
            .iter()
            .take_while(|row| row.role == ChatRole::System)
            .map(|row| row.content.as_str())
            .collect();
        let joined = leading.join("\n");
        assert!(joined.contains("<workspace-plans>"), "{joined}");
        assert!(
            rows.iter().any(|row| row.content == summary),
            "a compaction summary after the stale context block is kept: {rows:?}"
        );
        assert!(
            rows.iter().any(|row| row.content == "old user"),
            "history after the context block is kept: {rows:?}"
        );
        assert_eq!(
            crate::session::store().context_version(&agent_id).await,
            Some(Some(CONTEXT_VERSION)),
            "the refreshed block records the current version"
        );

        let new_agent = crate::address::AgentAddress::manager(&format!("{name}_new")).id();
        let mut fresh = Session::default();
        fresh.init(&new_agent).await.unwrap();
        fresh.begin_turn();
        fresh
            .append_turn_message(
                &new_agent,
                "first request",
                None,
                None,
                false,
                &ws,
                &crate::Role::Manager,
                &crate::work_unit::WorkUnit::Turn,
                "gui",
                "tester",
                None,
                true,
            )
            .await
            .unwrap();
        assert_eq!(
            crate::session::store().context_version(&new_agent).await,
            Some(Some(CONTEXT_VERSION)),
            "a new session writes the current context version"
        );
        crate::plans::remove(&name).await.unwrap();
    }
}
