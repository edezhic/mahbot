//! `Session` — the single source of truth for conversation persistence, owning the in-memory
//! history of the current turn.
//!
//! A turn: `Session::default()`; [`init`](Session::init) loads the persisted history and the token
//! length; the turn's messages land via [`append_turn_message`](Session::append_turn_message) after
//! the universal resume-completion step; the agent loop pushes and persists during tool rounds; and
//! [`finalize`](Session::finalize) persists the final assistant response.
//!
//! An empty unpersisted tail at finalize is a no-op (everything is already durable) and is surfaced
//! to the caller to log.

use std::fmt::Write;
use std::sync::Arc;

use anyhow::Result;
use arc_swap::ArcSwap;
use futures_util::future::join_all;

use crate::pipeline::board::BOARD;
use crate::prompt::{build_workspace_context, format_ticket_block, load_prompt, substitute};
use crate::runtime_events::RuntimeEvent;
use crate::tools::custom::AccountTools;
use crate::workspace::WORKSPACES;

use crate::agent::skills;
use crate::automations::Automation;
use crate::custom_role::{CUSTOM_ROLES, CustomRole};
use crate::tools::active_models::{ModelKind, ModelSnapshot};
use crate::user_activity::Location;
use crate::{ChatMessage, ChatRole, Role, Workspace};

use super::TranscriptSnapshot;

#[derive(Default)]
pub(crate) struct Session {
    /// In-memory history for the current turn: system prompt, conversation and the latest message.
    history: Vec<ChatMessage>,
    /// Leading `history` entries already persisted: `history[..persisted_len]` mirrors the DB
    /// contiguously and the rest is exactly the unpersisted tail (failed appends, tool traffic
    /// awaiting commit, the final answer). Every successful persist advances this prefix over the
    /// span it wrote.
    persisted_len: usize,
    /// Real provider-reported session length (input + output tokens of the most recent successful
    /// agent call), loaded at [`init`](Self::init) and updated after every agent call. `None` for
    /// sessions that never recorded a value (approved no-backfill semantics) and for sessions whose
    /// value the last compaction cleared.
    token_length: Option<u64>,
    /// Pictures the conversation holds — [`crate::session::image_cap`]'s gate, so the common
    /// at-or-below-cap request costs no history walk. Kept in step with `history` at every mutation
    /// and recorded in `session_metadata.image_count`; established from the loaded history on first
    /// use (`None` there = never counted).
    image_count: usize,
    /// Shared lock-free holder this session publishes live transcript snapshots into; `None` when
    /// the session is not attached to a running agent (tests, detached sessions). Set by
    /// [`attach_transcript`](Self::attach_transcript) from `Agent::new`.
    transcript: Option<Arc<ArcSwap<TranscriptSnapshot>>>,
    /// The launch this session runs under: a custom role's authorial definition plus resolved
    /// branch address, or a worker branch's address. `Some` for a branch session, `None` for
    /// built-in roles.
    pub(crate) launch: Option<crate::Launch>,
    /// Whether this run staffs a pipeline stage: a stage is not a branch, so it records no branch
    /// metadata, and it is the one custom-role run that carries a workspace context.
    pub(crate) staffs_stage: bool,
    /// The account this run acts for — its admin flag and grant list, which decide the gated
    /// built-in tools and the model surfaces. Set by [`crate::Agent::new`]; the default (a guest
    /// with nothing granted) for every run that is not an Assistant.
    pub(crate) account: AccountTools,
    /// The provider this conversation holds, so every model call of a run goes to the same one. It
    /// survives a restart, a resumed run and a re-dispatched agent: loaded at
    /// [`init`](Self::init) and kept in step by the caller that resolves it.
    provider: Option<crate::providers::selection::StoredProvider>,
}

/// What one turn's per-turn blocks produced, for [`Session::append_turn_message`].
#[derive(Default)]
struct TurnBlocks {
    /// The message with the blocks composed onto it.
    content: String,
    /// The models snapshot to persist with the message, when a model change was announced.
    snapshot: Option<ModelSnapshot>,
    /// The activity state to record once the message is stored.
    activity: Option<Location>,
    /// The transcript rows an unreadable message left, to be written ahead of the message.
    unreadable_lines: Vec<ChatMessage>,
}

/// Outcome of a [`Session::finalize`] call. The guard is deliberately logging-free: whether an
/// empty unpersisted tail is expected (a drain cut after the last commit) or anomalous depends on
/// shutdown state this module does not track, so the caller logs with full attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionFlush {
    /// The unpersisted tail was flushed and the persisted prefix advanced.
    Flushed,
    /// Nothing was unpersisted — everything committed is already durable; the caller decides
    /// whether the no-op is expected (drain) or a genuine anomaly.
    NoUnpersistedTail,
}

/// Outcome of [`Session::rewrite_message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RewriteOutcome {
    /// The message was durably rewritten and the in-memory entry swapped.
    Rewritten,
    /// The addressed message is in the unpersisted tail, where a positional UPDATE would hit a
    /// different row — a conservative no-op that leaves the caller its original error path.
    UnpersistedTailNoop,
}

/// The unresolved tool calls of the session's LAST tool-call frame plus the frame-level context the
/// sleep-delivery guard needs on resume: whether the frame carried non-empty raw text (never
/// delivered in a tool round) and how many calls the round bundled.
pub(crate) struct PendingToolFrame {
    pub calls: Vec<crate::ToolCall>,
    pub has_text: bool,
    pub call_count: usize,
}

/// Render the fixed system block a custom role's session opens with, right after the shared
/// identity sentence ([`role_opening`]): this launch's folder and the system, plus the delivery
/// rule every agent that can produce files is taught ([`crate::prompt::media_delivery`]) — a custom
/// role may be granted the media tools, and learns nothing from the built-in role prompts. The role
/// itself is the administrator's authorial text ([`crate::Launch::prompt`]), which follows as the
/// second system part. A launch in a different folder re-renders it (see
/// [`Session::append_turn_message`]).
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

/// A role's opening — the first system message of its session: the shared identity sentence
/// ([`context/agent_preamble.md`]) every agent's description starts with, then the role's own text
/// unchanged.
fn role_opening(text: &str) -> String {
    let preamble = load_prompt("context/agent_preamble.md");
    format!("{}\n\n{text}", preamble.trim())
}

impl Session {
    // Begin a turn: load the persisted history and the real session length, record the persisted
    // prefix and publish the initial transcript snapshot. The turn's user message — and the
    // first-turn system prompt caching that goes with it — comes separately via
    // [`append_turn_message`](Self::append_turn_message), after the orchestrator's
    // resume-completion step has settled any dangling tool calls.

    pub(crate) async fn init(&mut self, agent_id: &str) -> Result<()> {
        self.history = crate::session::store().load(agent_id).await;

        // Load the real session length so `maybe_summarize` and the Running Agents card see it from
        // the start of the turn; `None` (never recorded) is treated as below the summarization
        // threshold.
        self.token_length = crate::session::store().get_token_length(agent_id).await;

        // The recorded picture count gates the request cap; a session that predates the column (or
        // whose count a truncate cleared) is counted here once, so the per-round check stays a
        // comparison.
        // The count is established from a strict read: `load` above fails open to an empty history,
        // and recording that as the count would let every later over-cap request through.
        self.image_count = match crate::session::store().get_image_count(agent_id).await {
            Some(count) => count,
            None => match crate::session::store().load_checked(agent_id).await {
                Ok(history) => {
                    let count = crate::session::image_cap::count(&history);
                    // Record only for a session that has rows: the write would otherwise create a
                    // `session_metadata` row for an empty session (and resurrect one `/clear`
                    // removed). The first append records the count with its rows.
                    if !history.is_empty()
                        && let Err(e) = crate::session::store()
                            .set_image_count(agent_id, count)
                            .await
                    {
                        // Fail open: the in-memory count is still right for this turn, and the next
                        // init retries the record.
                        tracing::warn!(
                            agent_id = %agent_id,
                            error = %e,
                            "Failed to record the session's picture count"
                        );
                    }
                    count
                }
                // Unrecorded: the next init establishes it rather than trusting a partial read.
                Err(e) => {
                    tracing::warn!(
                        agent_id = %agent_id,
                        error = %e,
                        "Failed to read the history for the session's picture count"
                    );
                    crate::session::image_cap::count(&self.history)
                }
            },
        };

        // The conversation's provider: every model call of this run must go to the provider the
        // conversation already holds, so a restart or a re-dispatched agent resumes on it instead of
        // re-selecting (and re-paying for a cold prompt cache). `None` = none yet, select fresh.
        self.provider = crate::session::store().get_provider(agent_id).await;

        // All loaded history above is persisted — record the prefix so finalize appends only new
        // output.
        self.persisted_len = self.history.len();

        // Publish the initial snapshot so the Running Agents card shows the loaded state from the
        // start.
        self.publish_transcript();

        Ok(())
    }

    /// Append a turn's messages and session context into the loaded session. A turn answers one
    /// message, or several when an urgent message cut the previous turn: each lands as its own user
    /// message in arrival order. The per-turn blocks — personal-workspace report, the note of a
    /// message that arrived and could not be read, model-change line, activity line — ride the
    /// FIRST message only, so a turn carrying several never repeats them.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn append_turn_messages(
        &mut self,
        agent_id: &str,
        messages: &[&str],
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        channel: &str,
        user_name: &str,
        round_ts: Option<&str>,
    ) -> Result<()> {
        let present: Vec<&str> = messages
            .iter()
            .copied()
            .filter(|message| !message.is_empty())
            .collect();
        for (at, message) in present.iter().enumerate() {
            self.append_turn_message(
                agent_id,
                message,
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

    /// Append this turn's user message and session context. The append half of [`init`](Self::init)
    /// lives here so the orchestrator can run the resume-completion step in between: the session
    /// loads WITHOUT the new message, the dangling tool calls are settled after their frame, and
    /// only then does the message land. An empty `msg` is a no-op. `turn_first` says whether this
    /// message is its turn's first (the per-turn blocks ride only that one); `round_ts` pins its
    /// timestamp, so parallel members write byte-identical first messages, and `None` stamps now.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn append_turn_message(
        &mut self,
        agent_id: &str,
        msg: &str,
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

            // Every per-turn block rides the turn's first message only, so a turn carrying several
            // never repeats them.
            let TurnBlocks {
                content,
                snapshot: new_snapshot,
                activity,
                unreadable_lines,
            } = Self::turn_blocks(
                agent_id,
                msg,
                ws,
                role,
                user_name,
                &self.account,
                is_new,
                turn_first,
            )
            .await;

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
                msgs.push(crate::session::user_msg_with_ts(&content, round_ts));

                // Batch-write all messages and session context atomically. A launch session's
                // leading context block is `msgs` minus the one turn message, and its length is
                // recorded in the SAME transaction so a later folder change rebuilds the block from
                // what was WRITTEN, not from live workspace state. The unreadable-message rows sit
                // after the block and ahead of the turn message.
                let block_len = self.launch.as_ref().map(|_| msgs.len() - 1);
                let at = msgs.len() - 1;
                msgs.splice(at..at, unreadable_lines);
                let meta =
                    super::BatchMetadata::context(channel, user_name, &ws.name, role.as_str())
                        .block_len(block_len);
                crate::session::store()
                    .batch_append_with_context(agent_id, &msgs, meta)
                    .await?;
                self.take_persisted(msgs);

                if matches!(role, Role::Assistant) {
                    Self::persist_active_models_snapshot(agent_id, &snapshot).await;
                }
            } else {
                // A launch's folder is named on EVERY use, so the cached opening context block must
                // follow the folder the branch now works in — a custom role's or a worker branch's
                // (the block is the session's leading system run); the conversation after it is
                // never touched. The recorded folder is read BEFORE the append below rewrites it:
                // it is what tells a change from a repeat use of the same folder.
                if self.launch.is_some()
                    && let Some(previous) = crate::session::store()
                        .session_workspace_name(agent_id)
                        .await
                    && previous != ws.name
                {
                    // Refreshed for EVERY folder change, including one whose previous folder no
                    // longer resolves: the block's length was recorded when it was written, so
                    // nothing about the old folder is needed.
                    self.refresh_context_block(agent_id, ws, role, work, user_name)
                        .await?;
                    // The launch landed in a different folder than the one recorded, so the engine
                    // the branch held for that folder is now unreferenced — release it (the new
                    // folder's engine is created on demand).
                    crate::workspace_index::release_path_named_engine(&previous);
                }
                // Caching: the system prompt is NOT rebuilt on every turn; the session DB caches
                // the full first-turn message set. The rebuild paths are the folder change above
                // and `apply_summary` below.
                let user_msg = crate::session::user_msg_with_ts(&content, round_ts);
                // The unreadable-message rows land in the same transaction, ahead of the message
                // that carries their note.
                let mut batch = unreadable_lines;
                batch.push(user_msg);
                crate::session::store()
                    .batch_append_with_context(
                        agent_id,
                        &batch,
                        super::BatchMetadata::context(channel, user_name, &ws.name, role.as_str()),
                    )
                    .await?;
                // Refresh the change-detection baseline only after the message carrying the
                // change-info is persisted — otherwise a failed append would lose the change-info
                // while advancing the baseline, so a retry could never communicate the switch.
                // Residual window: a successful append with a failed baseline write leaves a stale
                // baseline, so the next message re-fires the same change-info — benign and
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

    /// Record what only makes sense once the append landed: the activity state the message carries,
    /// and a branch session's kind and address. A failed write of either is reported, not fatal.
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
        // A branch session records its kind and address — a custom role's name and the identifier
        // it continues, or a worker branch's `None` role name and its branch name — on EVERY
        // appending turn, so the dead-session poller can resume the branch as the same kind without
        // parsing the agent ID. Outside the first-turn branch, so one failed first-turn write cannot
        // leave the branch permanently unrecorded. A stage staffed by a custom role carries a launch
        // too, but it is a stage: it is not a branch and records nothing here.
        if !self.staffs_stage
            && let Some(launch) = &self.launch
            && let Err(e) = crate::session::store()
                .set_branch(
                    agent_id,
                    (launch.role == Role::Custom).then_some(launch.name.as_str()),
                    launch.identifier.as_deref(),
                    launch.reply_to.as_deref(),
                    launch.chain.as_deref(),
                    launch.extract.as_ref(),
                )
                .await
        {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to record branch session metadata"
            );
        }
    }

    /// Rebuild a launch session's opening context block for the folder the branch now works in: the
    /// block is the session's leading system run and its length is recorded in the same transaction
    /// whenever it is written. It is measured by that recorded length — never by re-rendering the
    /// previous folder, whose length follows live state (skills on disk, workspace context,
    /// automations) and could drift. A session predating the record is measured from the history
    /// itself.
    async fn refresh_context_block(
        &mut self,
        agent_id: &str,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        user_name: &str,
    ) -> Result<()> {
        let previous_block_len = crate::session::store()
            .context_block_len(agent_id)
            .await
            .unwrap_or_else(|| {
                // Recorded before the column existed: the block is the leading run of system
                // messages — which stops at an unreadable-message row, since that one is the
                // product speaking mid-conversation and not part of the block.
                self.history
                    .iter()
                    .take_while(|message| {
                        message.role == ChatRole::System && !super::unreadable::is_notice(message)
                    })
                    .count()
            })
            // Written with the block it describes, so it always fits; clamped so the slice cannot
            // panic.
            .min(self.history.len());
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
        // The rewritten block and its length land in one transaction.
        crate::session::store()
            .replace_messages(agent_id, &rebuilt, Some(fresh_len), false)
            .await?;
        self.history = rebuilt;
        self.persisted_len = self.history.len();
        self.publish_transcript();
        Ok(())
    }

    // Attach the shared lock-free holder this session publishes live transcript snapshots into.
    // Called by `Agent::new` after registering the holder in the global accessor; must run before
    // the first mutation.

    pub(crate) fn attach_transcript(&mut self, holder: Arc<ArcSwap<TranscriptSnapshot>>) {
        self.transcript = Some(holder);
    }

    /// Publish a fresh read-only snapshot of the current history and token count. Copy-on-write:
    /// one history clone per publish. No-op when no holder is attached (detached sessions, tests).
    fn publish_transcript(&self) {
        if let Some(holder) = &self.transcript {
            let snapshot = TranscriptSnapshot {
                history: self.history.clone(),
                token_count: self.token_length,
            };
            holder.store(Arc::new(snapshot));
            // Live transcript content changed → the Running Agents cards and footer need a
            // re-render.
            crate::runtime_events::publish(RuntimeEvent::Registries);
        }
    }

    /// The last message that is actually durable — what a reader of the store sees. A signature
    /// taken from the in-memory tail would not match it when the turn ended with an unpersisted
    /// message.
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
    pub(crate) fn image_count(&self) -> usize {
        self.image_count
    }

    /// The provider this conversation holds, as last loaded or recorded.
    #[must_use]
    pub(crate) fn provider(&self) -> Option<&crate::providers::selection::StoredProvider> {
        self.provider.as_ref()
    }

    /// Record the conversation's provider. The in-memory value advances only when the session's
    /// metadata row took it, so a write that landed nowhere (a conversation whose first append has
    /// not created the row yet) or failed is retried by the next model call — it is never an error
    /// the run must stop for, and never a provider the next run wrongly believes it has.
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
        // Only a write that matched the row advances the in-memory pair; one that landed nowhere is
        // retried by the next model call, exactly like a failed one.
        if let Ok(true) = outcome {
            self.provider = stored;
        }
    }

    /// Update the in-memory length after a successful agent call. The durable write is the caller's
    /// ([`crate::Agent::record_session_usage`]).
    pub(crate) fn set_token_length(&mut self, token_length: Option<u64>) {
        self.token_length = token_length;
        self.publish_transcript();
    }

    fn take_persisted(&mut self, messages: impl IntoIterator<Item = ChatMessage>) {
        let from = self.history.len();
        self.history.extend(messages);
        self.image_count += crate::session::image_cap::count(&self.history[from..]);
    }

    /// Append an assistant message (final response or intermediate tool-call) to in-memory history
    /// only.
    pub(crate) fn push_assistant(&mut self, content: String) {
        self.history.push(ChatMessage::assistant(content));
        self.publish_transcript();
    }

    /// Persist any unpersisted tail plus `messages` in one transaction, then deliver `messages` to
    /// memory and advance `persisted_len` over the whole persisted span. On failure nothing is
    /// delivered (the caller aborts or delivers unpersisted). `messages` must not already be in the
    /// unpersisted tail.
    pub(crate) async fn persist_messages(
        &mut self,
        agent_id: &str,
        messages: &[ChatMessage],
    ) -> Result<()> {
        debug_assert!(self.persisted_len <= self.history.len());
        let mut batch =
            Vec::with_capacity(self.history.len() - self.persisted_len + messages.len());
        batch.extend_from_slice(&self.history[self.persisted_len..]);
        batch.extend_from_slice(messages);
        crate::session::store()
            .batch_append(agent_id, &batch)
            .await?;
        self.persisted_len += batch.len();
        // The store's increment counted the flushed tail plus `messages`; the tail was counted here
        // when it was pushed, so only `messages` is new.
        self.take_persisted(messages.iter().cloned());
        self.publish_transcript();
        Ok(())
    }

    /// The calls of the session's LAST tool-call frame whose results are missing — the universal
    /// resume-completion input. Walks back to the last assistant tool-call frame, then forward over
    /// the Tool-role entries it resolved. `None` when nothing is missing or no (decodable) frame
    /// exists.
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

    /// Test-only thin wrapper: the store's self-transactional settle, mirrored into memory.
    /// Production calls
    /// [`SessionStore::settle_tool_results_tx`](super::SessionStore::settle_tool_results_tx) inside
    /// the agent's atomic settle+terminalize transaction and mirrors only after the commit.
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

    /// Mirror a store settle's returned sequence into memory: truncate after the tool-call frame
    /// and replay the final sequence verbatim.
    pub(crate) fn mirror_settled(&mut self, settled: Vec<super::SettledRow>) -> Result<()> {
        let Some(frame_idx) = self.history.iter().rposition(super::is_tool_call_frame) else {
            debug_assert!(
                false,
                "settle_tool_results called without a tool-call frame in history"
            );
            return Ok(());
        };
        // The rows after the frame are dropped and replaced by the replayed sequence: take their
        // pictures out before the truncate, then count each replayed row as it lands.
        let dropped = crate::session::image_cap::count(&self.history[frame_idx + 1..]);
        self.history.truncate(frame_idx + 1);
        self.image_count = self.image_count.saturating_sub(dropped);
        for row in settled {
            let role = row.role.parse::<ChatRole>().map_err(|e| {
                anyhow::anyhow!("settled session role {} is invalid: {e}", row.role)
            })?;
            self.take_persisted(std::iter::once(ChatMessage {
                role,
                content: row.content,
            }));
        }
        self.persisted_len = self.history.len();
        self.publish_transcript();
        Ok(())
    }

    /// Deliver `messages` to memory without persisting them (store append failed); the next
    /// successful persist flushes them in order.
    pub(crate) fn push_messages_unpersisted(&mut self, messages: &[ChatMessage]) {
        self.take_persisted(messages.iter().cloned());
        self.publish_transcript();
    }

    /// Durable rewrite of the history message at `index`: persist the new content to the store
    /// FIRST, then swap the in-memory history entry.
    ///
    /// Ordering invariant: the store write happens before the in-memory swap, so a persist failure
    /// leaves the in-memory history untouched and the caller can fall back to the original error
    /// path without a half-repaired continuation or a swallowed error.
    ///
    /// `history[..persisted_len]` mirrors the DB rows contiguously in `id` order, so `index`
    /// addresses the same row in both places **only while it is within the persisted prefix**
    /// (`index < persisted_len`). An index in the unpersisted tail returns
    /// [`RewriteOutcome::UnpersistedTailNoop`] instead of corrupting a different row.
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
        // The swap changes only this message's pictures (the image strip removes them), so the live
        // count moves by that delta; the durable value follows, and a failed write only costs the
        // next init a recount — the repair itself already landed.
        let previous = crate::session::image_cap::count(std::slice::from_ref(&self.history[index]));
        self.history[index].content = content;
        let replacement =
            crate::session::image_cap::count(std::slice::from_ref(&self.history[index]));
        self.image_count = self.image_count.saturating_sub(previous) + replacement;
        if let Err(e) = crate::session::store()
            .set_image_count(agent_id, self.image_count)
            .await
        {
            tracing::warn!(
                agent_id = %agent_id,
                error = %e,
                "Failed to record the rewritten message's picture count"
            );
        }
        self.publish_transcript();
        Ok(RewriteOutcome::Rewritten)
    }

    /// Replace the in-memory and persisted history with a compacted version: a fresh system prompt
    /// (via `build_context_messages`), the `summary_text`, the latest [`super::RETENTION_PER_SIDE`]
    /// user messages and assistant answers from the pre-compaction history (tool traffic excluded),
    /// plus every message from `turn_start` on. Before persisting, the messages this compaction
    /// deletes are dumped via [`super::compaction_dump`] and the path is appended to the summary
    /// message so the agent can re-read the dropped content; a dump failure is fail-open. Producing
    /// the summary text is [`crate::Agent::summarize`]'s job. KV-cache preservation: the Agent calls
    /// this with byte-identical parameters (model, reasoning effort, tools, pinned provider) so the
    /// provider reuses the cached prefix. On a persist failure the full in-memory history is kept
    /// and the next turn reloads from the DB.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn apply_summary(
        &mut self,
        agent_id: &str,
        summary_text: &str,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        user_name: &str,
        turn_start: usize,
    ) {
        // Build the fresh system prompt (it may have changed since session start).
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
        // The leading context block is exactly `compacted` here; a launch session records its
        // length.
        let context_block_len = compacted.len();

        // Append the summary, then the retained latest turns in chronological order. The newest
        // user message is already among them — no separate re-append here.
        let prefix = load_prompt("context/summary_prefix.md");
        let retained = crate::session::select_retention_window(&self.history, turn_start);
        // Dump what this compaction deletes BEFORE persisting, so the path rides in the persisted
        // summary; a persist failure orphans the dump (accepted: its lifecycle is in
        // `compaction_dump`).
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

        // Persist the compacted history; only on success does the in-memory history follow. On
        // failure the full in-memory history stays — the next turn reloads from the DB and retries.
        if let Err(e) = crate::session::store()
            .replace_messages(
                agent_id,
                &compacted,
                self.launch.as_ref().map(|_| context_block_len),
                // A compaction: the recorded length clears in the same transaction.
                true,
            )
            .await
        {
            tracing::error!(
                agent_id = %agent_id,
                error = %e,
                "Failed to persist compacted session after summarization"
            );
            return;
        }
        self.history = compacted;
        self.persisted_len = self.history.len();
        // The store SET the same absolute count from the rows it wrote.
        self.image_count = crate::session::image_cap::count(&self.history);
        // The store cleared the length in the same transaction; the product shows no count until
        // the reply.
        self.token_length = None;
        self.publish_transcript();
        // Refresh the change-detection baseline when the block was (re)rendered: it is the newest
        // authoritative state, and a stale snapshot would fire a spurious change-info on the first
        // turn after every compaction. Sections that did not re-render (catalog down) keep their
        // old baseline so a mid-session switch of that model still surfaces as a change line. When
        // no block rendered at all the baseline is left untouched for the same reason (accepted
        // fail-open gap: the block is only re-rendered here).
        let block_rendered = snapshot.image.is_some() || snapshot.video.is_some();
        if matches!(role, Role::Assistant) && block_rendered {
            let merged = Self::merge_active_models_snapshot(agent_id, &snapshot).await;
            Self::persist_active_models_snapshot(agent_id, &merged).await;
        }
    }

    // Flush any unpersisted history tail to the store and advance the persisted prefix — the final
    // assistant answer, or just delivered comments on aborted turns. No-op on an empty tail (a
    // drain cut after the last tool-group commit, or a turn with no output), so a retained answer
    // is never duplicated; the no-op is surfaced as [`SessionFlush::NoUnpersistedTail`] for the
    // caller to log with attribution. Skipped by the agent-level cancel path.

    pub(crate) async fn finalize(&mut self, agent_id: &str) -> Result<SessionFlush> {
        debug_assert!(self.persisted_len <= self.history.len());
        if self.persisted_len == self.history.len() {
            return Ok(SessionFlush::NoUnpersistedTail);
        }
        self.persist_messages(agent_id, &[]).await?;
        Ok(SessionFlush::Flushed)
    }

    /// Build fresh system prompt + the work unit's ticket block for the current turn: the
    /// system-level messages plus the model snapshot rendered in the `<active-models-opts>` block
    /// (`Default` when none was injected). `account` decides a guest's role prompt and model block;
    /// the admin holds every gated tool.
    ///
    /// Message order, which the cached prefix depends on: the role's opening ([`role_opening`] —
    /// the shared identity sentence plus the role description), the universal rules
    /// ([`rule_blocks`]), onboarding guide (the admin's Assistant while onboarding), active-models
    /// opts (Assistant, holding only the models the account has a tool for), then the workspace tail
    /// ([`Self::workspace_tail`]): workspace boilerplate
    /// (`<workspace-context>` carries `MEMORY.md` only for the account's own Assistant), skills,
    /// automations, personal files, workspaces, custom tools, custom roles, board context (Manager),
    /// ticket block.
    ///
    /// Caching contract: called directly by [`Session::apply_summary`] when rebuilding context after
    /// compaction, and by [`Self::append_turn_message`], which adds the per-turn user message after
    /// it. The Assistant block is re-emitted on compaction, so long sessions never lose the
    /// capability info.
    ///
    /// Custom roles: a [`Role::Custom`] session opens with the fixed [`custom_role_block`] (under
    /// the same identity sentence), the launch's authorial text and then the universal rules, and a
    /// role whose record names custom-tool scripts then reads the same `<custom-tools>` catalogue
    /// block the admin's Assistant gets, filtered to its own scripts. Every other built-in-role
    /// block is deliberately absent, because the administrator's own words are the whole
    /// definition — unless the role staffs a pipeline stage (`staffs_stage`), which gives it the
    /// shared workspace tail: a stage is still a stage, whoever runs it. The catalogue block is
    /// built with the prompt, so an edited tool list shows from the next session — the accepted
    /// staleness of the whole block.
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
        // A `Role::Custom` session ALWAYS opens with the custom prompt. A launch without one (a
        // mis-routed envelope, an old row, a bug) renders the fixed block with an empty authorial
        // part instead of falling through to the built-in path, which would
        // `load_prompt("role/custom.md")` and panic (there is no such asset). The message router
        // already refuses a launch-less custom-role job.
        if role == &Role::Custom {
            let mut msgs = vec![ChatMessage::system(role_opening(&custom_role_block(ws)))];
            msgs.push(ChatMessage::system(
                launch.map_or("", |launch| launch.prompt.as_str()),
            ));
            // The rules follow the role's own text, as they follow a built-in role's: they are
            // additional to it, never a replacement for it.
            msgs.extend(rule_blocks(*role, is_admin));
            // The dispatcher a role holds points at this block, so a role that names scripts always
            // gets it — the usable ones it holds, or the unavailable form when none is usable. No
            // scripts means no dispatcher and no block.
            let scripts = launch.map_or_else(Vec::new, |launch| {
                crate::tools::grants::scripts_of(&launch.tools)
            });
            if !scripts.is_empty() {
                msgs.push(ChatMessage::system(
                    crate::tools::custom::role_context_block(&scripts).await,
                ));
            }
            // The same rule for the MCP catalogue: a role that names a connection holds the
            // dispatcher and gets the block, and only the connections it holds appear.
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
            // A custom role staffing a stage keeps the stage's tail — its workspace context, skills
            // and ticket — but the context in it is the general summary: a custom role has no
            // discovered context of its own.
            if staffs_stage {
                msgs.extend(Self::workspace_tail(ws, role, user_name, account, work).await);
            }
            return (msgs, ModelSnapshot::default());
        }

        let role_description = role.role_description_for(account);
        let mut msgs = Vec::with_capacity(9);
        msgs.push(ChatMessage::system(role_opening(&role_description)));
        msgs.extend(rule_blocks(*role, is_admin));

        // Onboarding guide (the admin's Assistant only, while onboarding is live): it disappears
        // once the state is `Finished`. The greeting kickoff persists `Finished` BEFORE the
        // pipeline builds the greeting's session (many async hops against one config_kv upsert), so
        // the state check alone would miss the guide — the kickoff also arms a process-local flag
        // that this build consumes once. After that the state can only move `Init` → `Finished`.
        // Guests receive no onboarding.
        if matches!(role, Role::Assistant) && is_admin {
            let live = crate::config::CONFIG.onboarding_stage()
                != crate::config::OnboardingState::Finished;
            if live || crate::onboarding::take_greeting_guide_pending() {
                msgs.push(ChatMessage::system(crate::prompt::load_prompt(
                    "role/onboarding.md",
                )));
            }
        }

        // Assistant sessions carry the <active-models-opts> block: the active
        // image/video models' parameter envelope, rendered from the live
        // catalogs plus static per-model editing nuances. Fail-open — no
        // block when nothing renders (catalogs unavailable, no nuances).
        let mut snapshot = ModelSnapshot::default();
        if matches!(role, Role::Assistant)
            && let Some((block, rendered)) =
                crate::tools::active_models::render_block(user_name, account).await
        {
            msgs.push(ChatMessage::system(block));
            snapshot = rendered;
        }

        msgs.extend(Self::workspace_tail(ws, role, user_name, account, work).await);
        (msgs, snapshot)
    }

    /// The tail every session shares, whoever runs it: the workspace boilerplate carrying the
    /// working role's workspace context, the skills, the Assistant's own snapshots (never for a
    /// custom role), the board context (the Manager's) and the work unit's `<current-ticket>` block.
    /// `role` decides every block that belongs to one role — including which workspace summary the
    /// boilerplate carries beside the project's own files.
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
        // Assistant sessions carry the user's automation snapshot, the personal
        // folder's shape (its immediate child folders with their file counts —
        // never a path), the managed workspace list (the admin's Assistant
        // only), the custom-tool catalogue and the custom-role listing (the
        // admin's Assistant only) — the same snapshot-at-session-start contract
        // as the board block below.
        if matches!(role, Role::Assistant) {
            // A guest sees only the connections granted to it; the owner sees every one.
            let mcp_scope = if is_admin {
                crate::mcp::McpScope::All
            } else {
                crate::mcp::McpScope::Granted(account.mcp_connections())
            };
            let (
                (automations, workspaces, personal_files, custom_roles),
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

    // Persist the `<active-models-opts>` baseline after the system prompt (re)build. Only the model
    // ids actually rendered are recorded (fail-open: a section absent from the block gets no
    // baseline, so a later switch of it never fires a change-info). An empty snapshot clears any
    // baseline — at first turn nothing rendered, so there is nothing to compare against. At
    // compaction the caller merges in the preserved baseline for sections that did not re-render
    // and only calls this when it did.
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

    /// Extend a freshly rendered snapshot with the preserved baseline for sections that did not
    /// render, so a mid-session switch of that model can still surface as a change line.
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
    /// personal-workspace report, an unreadable-message note, and — nearest the user's own text —
    /// a later Assistant turn's machine change-info (a first turn's system prompt holds the models
    /// instead). Only a turn's first message carries them. The session-start
    /// `<workspace-structure>` block cannot stand in for the report: it is a shape — folder names
    /// with counts, never a path — so it cannot say what the user just touched.
    #[expect(clippy::too_many_arguments)]
    async fn turn_blocks(
        agent_id: &str,
        msg: &str,
        ws: &Workspace,
        role: &Role,
        user_name: &str,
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
            Self::prepend_model_change(agent_id, msg, user_name, account).await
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

    /// Detect a mid-session image/video model change against the persisted baseline, driven by the
    /// user's per-user model picks. A guest is compared only on the sides it holds a tool for, so a
    /// model it cannot use never fires a change line. On a change, returns the message with a
    /// change-info block prepended plus the snapshot to persist (the caller persists it only after
    /// the message is stored); otherwise the message unchanged and no snapshot.
    async fn prepend_model_change(
        agent_id: &str,
        msg: &str,
        user_name: &str,
        account: &AccountTools,
    ) -> (String, Option<ModelSnapshot>) {
        let Some(previous) = crate::session::store()
            .get_active_models(agent_id)
            .await
            .and_then(|json| ModelSnapshot::from_json(&json))
        else {
            return (msg.to_string(), None);
        };
        let current = ModelSnapshot::from_user(user_name, account).await;

        // Advance only the changed model(s): a model whose section never rendered must not enter
        // the baseline through an unrelated change, or a later switch of it would fire for an id
        // never shown.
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

        // Both catalog fetches run concurrently (each internally timeout-bounded), so a dual switch
        // costs one bounded wall-clock duration, not two sequential ones.
        let blocks = join_all(
            changed
                .into_iter()
                .map(|(kind, old, new)| Self::model_change_block(kind, old, new)),
        )
        .await;

        // The change-info is the newest authoritative state for the changed model(s): the caller
        // refreshes the baseline once the message is persisted, so the next message does not
        // re-fire it.
        (format!("{}\n\n{msg}", blocks.join("\n")), Some(advanced))
    }

    /// Build a change-info block for one model: "old → new" plus the new model's capabilities from
    /// the catalog (or its static edit nuances when the catalog is unavailable); a change-only line
    /// otherwise.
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

/// Build a board-state context block for the Manager role: active tickets for the workspace, in the
/// same style as the `list_tickets` tool. `None` for other roles or when there are no active
/// tickets.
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

/// Upper char bound for a workspace's collapsed discovery-summary line.
const MAX_WORKSPACE_SUMMARY_CHARS: usize = 1000;

/// Fetch the data for the Assistant's context blocks. Fail-open per store: an uninitialized store
/// or a read error yields empty data, so the block is omitted — the same contract as
/// `build_board_context`. The automation fetch, the workspace fetch, the personal-folder walk and
/// the custom-role listing run concurrently, and the per-workspace context reads are batched via
/// `join_all`.
async fn fetch_assistant_context(
    user_name: &str,
    is_admin: bool,
) -> (
    Vec<Automation>,
    Vec<(Workspace, Option<String>)>,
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
        // Defensive: personal workspaces are never managed rows, but never
        // let one leak into the block (or pay a context read for it).
        let managed: Vec<Workspace> = all
            .into_iter()
            .filter(|w| !w.name.starts_with("personal:"))
            .collect();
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
        // The store may not be up yet mid-boot: a missing store omits the
        // block instead of panicking (fail-open, like the sibling blocks).
        if CUSTOM_ROLES.get().is_none() {
            return Vec::new();
        }
        crate::custom_role::list().await.unwrap_or_default()
    };
    tokio::join!(
        automations,
        workspaces,
        fetch_personal_files(user_name),
        custom_roles
    )
}

/// Whether the file-derived workspace context carries the account's personal memory (`MEMORY.md`):
/// only the Assistant of the account whose personal workspace it is. No other role receives it, and
/// a `MEMORY.md` in a managed workspace is nobody's continuity record.
fn carries_personal_memory(ws: &Workspace, role: Role, user_name: &str) -> bool {
    matches!(role, Role::Assistant)
        && crate::users::is_valid_personal_user_name(user_name)
        && crate::users::personal_user_name(&ws.name) == Some(user_name)
}

/// The rules every run carries, right after its opening: where it may write, and that the
/// repository's git state is not its to touch. The admin's Assistant works outside the workspace on
/// purpose, so it gets the frame that says so (and names what stays closed) instead.
fn rule_blocks(role: Role, is_admin: bool) -> Vec<ChatMessage> {
    if matches!(role, Role::Assistant) && is_admin {
        vec![ChatMessage::system(load_prompt(
            "context/workspace_frame_admin.md",
        ))]
    } else {
        vec![
            ChatMessage::system(load_prompt("context/workspace_scope.md")),
            ChatMessage::system(load_prompt("context/version_control.md")),
        ]
    }
}

/// Compose the Assistant-only system-prompt blocks from pre-fetched data. Pure and fail-open: a
/// block is omitted when its content is empty, and the workspace list and custom-role listing are
/// the admin's Assistant's only. Order: automations → personal files → workspaces → custom tools →
/// custom roles. The custom-tool block always renders (the catalogue has a brief "nothing
/// available" form); the custom-role block is omitted when no roles exist. The caller gates on
/// `role == Assistant` before fetching.
fn assistant_context_blocks(
    is_admin: bool,
    automations: &[Automation],
    workspaces: &[(Workspace, Option<String>)],
    personal_files: Option<&str>,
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

/// Render one line per automation — the `list_automations` shape plus the interval for periodic
/// ones. `None` when there are no automations.
fn render_automation_lines(automations: &[Automation]) -> Option<String> {
    if automations.is_empty() {
        return None;
    }
    let mut out = String::new();
    for automation in automations {
        let fire = crate::automations::format_fire_time(&automation.next_fire_at)
            .unwrap_or_else(|_| automation.next_fire_at.clone());
        let _ = write!(out, "- {}, {}", automation.id, automation.kind);
        if let Some(interval) = automation.interval_seconds {
            let _ = write!(out, " (every {interval} seconds)");
        }
        let _ = write!(out, ", {}, next fire: {}", automation.text, fire);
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

/// Render one entry per managed workspace — name, status, path, plus a one-line collapsed discovery
/// summary when one exists. A workspace without a summary is still listed. Personal rows are
/// filtered upstream in [`fetch_assistant_context`]. `None` when nothing remains.
fn render_workspace_lines(workspaces: &[(Workspace, Option<String>)]) -> Option<String> {
    let mut out = String::new();
    for (ws, summary) in workspaces {
        let _ = writeln!(out, "- {} ({}): {}", ws.name, ws.status, ws.path);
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

/// Upper char bound for a role's collapsed prompt opening: only the opening is quoted, the full
/// prompt being read at launch time.
const MAX_ROLE_EXCERPT_CHARS: usize = 500;

/// Render one entry per custom role: name, behaviour token and the administrator's chosen tool set
/// on the first line, the opening of the authored prompt on the second. `None` when no roles are
/// defined — unlike the custom-tool catalogue, this block is omitted rather than rendered empty.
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

/// The opening of a role's authored prompt: whitespace collapsed to single spaces, then cut to
/// [`MAX_ROLE_EXCERPT_CHARS`] on a char boundary (a role's text may be Russian) with an ellipsis.
/// Never a model-written summary, never the rendered launch prompt.
fn role_prompt_excerpt(prompt: &str) -> String {
    let collapsed = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    crate::util::truncate(&collapsed, MAX_ROLE_EXCERPT_CHARS)
}

/// The session-start `<workspace-structure>` picture for the user's personal folder: its immediate
/// child folders with the number of files beneath each plus the files sitting directly in it — the
/// material the change report watches (see [`crate::session::personal_changes`]), rendered without
/// a single path. `None` when the name cannot address a folder, the folder does not exist, it shows
/// nothing of the user's, or it cannot be walked (fail-open). The walk runs on the blocking pool.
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

/// The discovered workspace summary the working role reads: its own, or — a custom role has no
/// discovered context of its own — the general summary a single non-agent model call receives.
/// `None` when no summary exists; the project's own files reach the prompt either way.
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

    /// Mid-session change detection: switching image AND video models against a persisted baseline
    /// fires one change-info per model (change-only lines — both catalog caches are seeded
    /// fail-open, so no network I/O), returns the new snapshot for the caller to persist after the
    /// message append, and does not re-fire once the baseline is advanced. A missing baseline is a
    /// no-op.
    #[tokio::test]
    #[serial_test::serial(active_models)]
    async fn prepend_model_change_detects_switch_and_refreshes_baseline() {
        let user = "test_assistant_change_user";
        crate::util::test::init_test_stores().await;
        // Empty-catalog seeds: both lookups return a fresh empty catalog with no network fetch, so
        // the change path exercises the change-only fallback hermetically. Unlike a `None` seed
        // (negative-cache residue), the caches stay Fresh — no cross-test coupling.
        crate::tools::media_catalog::image::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::image::ImageCatalog::default(),
        )));
        crate::tools::media_catalog::video::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::video::VideoCatalog::default(),
        )));
        let agent_id = "test_assistant_change";

        crate::users::store()
            .set_image_gen_model(user, "model-a")
            .await
            .expect("set image model");
        crate::users::store()
            .set_video_model(user, "video-a")
            .await
            .expect("set video model");
        let baseline = ModelSnapshot::from_user(user, &AccountTools::admin()).await;
        crate::session::store()
            .set_active_models(agent_id, Some(&baseline.to_json()))
            .await
            .expect("baseline persisted");

        crate::users::store()
            .set_image_gen_model(user, "model-b")
            .await
            .expect("set image model");
        crate::users::store()
            .set_video_model(user, "video-b")
            .await
            .expect("set video model");
        let (out, new_snapshot) =
            Session::prepend_model_change(agent_id, "hello", user, &AccountTools::admin()).await;
        assert!(
            out.starts_with(
                "<model-change>Active image model changed from model-a to model-b.</model-change>\n\
                 <model-change>Active video model changed from video-a to video-b.</model-change>"
            ),
            "unexpected change-info: {out:?}"
        );
        assert!(out.ends_with("\n\nhello"));
        let new_snapshot = new_snapshot.expect("snapshot returned for persistence");

        // Baseline refreshed (as the caller does after a successful append) → the same switches do
        // not re-fire.
        crate::session::store()
            .set_active_models(agent_id, Some(&new_snapshot.to_json()))
            .await
            .expect("baseline advanced");
        let (out, snapshot) =
            Session::prepend_model_change(agent_id, "again", user, &AccountTools::admin()).await;
        assert_eq!(out, "again");
        assert!(snapshot.is_none());

        let (out, snapshot) = Session::prepend_model_change(
            "test_assistant_no_baseline",
            "hello",
            "no_such_user",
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
        // The in-memory history must mirror the store (persisted prefix).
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

        // The addressed row is the ASSISTANT one: a leaked token lands in a model reply, so the
        // rewrite must follow the index, not "the last user message".
        let outcome = session
            .rewrite_message(agent_id, 2, "rewritten".to_string())
            .await
            .unwrap();
        assert_eq!(outcome, RewriteOutcome::Rewritten);

        // In-memory swap happened AFTER the durable write.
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
        // Seed a DIFFERENT agent's row so the table is non-empty: the positional UPDATE for
        // `agent_id` finds no row at that index — the store reports 0 rows and errors.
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
    /// next turn — one product line immediately ahead of that turn's message, in the same append —
    /// and never by the listener that received it, so a running turn's bookkeeping stays its own.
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
    /// another role in that folder gets none of it, another account's Assistant gets none of it, a
    /// `MEMORY.md` in a managed workspace reaches nobody, and a non-agent model call carries none
    /// either.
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
        // Empty catalog seeds keep the Assistant block hermetic (no network).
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

        // The owner's Assistant keeps the section, unchanged.
        let assistant = context(&personal, crate::Role::Assistant, user).await;
        assert!(assistant.contains("--- MEMORY.md ---"));
        assert!(assistant.contains(MEMORY));

        // Every other role in the same folder renders without it; the rest of the material still
        // renders.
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

        // Another account's Assistant in that folder does not inherit it.
        let stranger = context(&personal, crate::Role::Assistant, "memory_gate_other").await;
        assert!(!stranger.contains(MEMORY));

        // A managed workspace's `MEMORY.md` is nobody's continuity record, while its other context
        // files still reach the prompt.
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

        // A non-agent model call carrying the workspace context carries none.
        let mut messages = Vec::new();
        crate::prompt::prepend_general_context(&mut messages, &personal).await;
        assert!(
            messages.iter().any(|m| m.content.contains(SHARED)),
            "the rest of the workspace context must still render"
        );
        assert!(messages.iter().all(|m| !m.content.contains(MEMORY)));
    }
}
