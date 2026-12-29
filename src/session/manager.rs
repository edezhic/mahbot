//! `Session` — the single source of truth for conversation persistence, owning the in-memory
//! history of the current turn.
//!
//! A turn: `Session::default()`; [`init`](Session::init) loads the persisted history and token
//! length; the turn's drained rows land via [`append_user_frames`](Session::append_user_frames);
//! the agent loop pushes and persists during tool rounds; [`finalize`](Session::finalize) persists
//! the final assistant response. An empty unpersisted tail at finalize is a no-op, surfaced to the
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
use crate::automations::Automation;
use crate::custom_role::{CUSTOM_ROLES, CustomRole};
use crate::tools::active_models::{ModelKind, ModelSnapshot};
use crate::user_activity::Location;
use crate::util::one_line;
use crate::{ChatMessage, ChatRole, Role, Workspace};

use super::TranscriptSnapshot;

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
    /// The account this run acts for — its admin flag and grant list, which decide the gated tools
    /// and model surfaces. Set by [`crate::Agent::new`].
    pub(crate) account: AccountTools,
    /// The provider this conversation holds, so every model call of a run goes to the same one,
    /// across a restart, a resume and a re-dispatch.
    provider: Option<crate::providers::selection::StoredProvider>,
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

/// Load a prompt asset and fill its single placeholder with `value`.
fn filled_prompt(asset: &str, key: &str, value: &str) -> String {
    substitute(&load_prompt(asset), &[(key, value)])
}

/// Render the fixed system block a custom role's session opens with, right after the shared
/// identity sentence: this folder and system, plus the media-delivery rule — a custom role may be
/// granted the media tools and learns nothing from the built-in prompts. The role's own authorial
/// text follows as the second system part.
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
    /// Begin a turn: load the persisted history, token length and provider (dropping a pin whose
    /// session has been idle long enough), record the persisted prefix and publish the initial
    /// transcript snapshot.
    pub(crate) async fn init(&mut self, agent_id: &str) {
        self.history = crate::session::store().load(agent_id).await;
        self.token_length = crate::session::store().get_token_length(agent_id).await;
        self.provider = crate::session::store().provider_for_resume(agent_id).await;
        self.persisted_len = self.history.len();
        self.publish_transcript();
    }

    /// Append the drained rows' user frames. The first turn also writes the opening context block
    /// (role prompt + workspace tail); the per-turn blocks ride the first frame only.
    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn append_user_frames(
        &mut self,
        agent_id: &str,
        messages: &[ChatMessage],
        ws: &Workspace,
        role: &Role,
        conv: &crate::conversations::Conversation,
        custom_role: Option<&crate::custom_role::CustomRole>,
        work: &crate::work_unit::WorkUnit,
    ) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let is_new = self.history.is_empty();
        let mut frames = messages.to_vec();
        if let Some(first) = frames.first_mut() {
            let blocks = Self::turn_blocks(
                agent_id,
                &first.content,
                ws,
                role,
                &self.account,
                is_new,
                &conv.id,
            )
            .await;
            first.content = blocks.content;
            if !blocks.unreadable_lines.is_empty() {
                frames.splice(0..0, blocks.unreadable_lines);
            }
            self.record_post_append(agent_id, blocks.activity).await;
            if let Some(snapshot) = blocks.snapshot {
                Self::persist_active_models_snapshot(agent_id, &snapshot).await;
            }
        }
        if is_new {
            let (mut msgs, snapshot) = self
                .context_messages(conv, custom_role, ws, role, work, &conv.account)
                .await;
            let block_len = msgs.len();
            msgs.extend(frames);
            let meta = super::BatchMetadata::default().block_len(Some(block_len));
            crate::session::store()
                .batch_append_with_context(agent_id, &msgs, meta)
                .await?;
            self.history.extend(msgs);
            if matches!(role, Role::Assistant) {
                Self::persist_active_models_snapshot(agent_id, &snapshot).await;
            }
        } else {
            crate::session::store()
                .batch_append(agent_id, &frames)
                .await?;
            self.history.extend(frames);
        }
        self.persisted_len = self.history.len();
        self.publish_transcript();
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

    pub(crate) fn attach_transcript(&mut self, holder: Arc<ArcSwap<TranscriptSnapshot>>) {
        self.transcript = Some(holder);
    }

    /// Publish a fresh read-only snapshot of the history and token count. No-op without a holder.
    fn publish_transcript(&self) {
        if let Some(holder) = &self.transcript {
            let snapshot = TranscriptSnapshot {
                history: self.history.clone(),
                token_count: self.token_length,
            };
            holder.store(Arc::new(snapshot));
            crate::runtime_events::publish();
        }
    }

    /// The turn's final assistant answer when the session's last frame already is one (no tool
    /// call): a crash-resumed turn whose frames are all in the session completes from here without
    /// another model call.
    #[must_use]
    pub(crate) fn last_final_answer(&self) -> Option<String> {
        let last = self.history.last()?;
        if last.role != ChatRole::Assistant {
            return None;
        }
        match super::decode_native_history_message(last) {
            Some(super::DecodedNativeHistoryMessage::Assistant {
                content,
                tool_calls: None,
                ..
            }) => content,
            Some(super::DecodedNativeHistoryMessage::Assistant { .. }) => None,
            _ => Some(last.content.clone()),
        }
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

    pub(crate) fn push_assistant(&mut self, content: String) {
        self.history.push(ChatMessage::assistant(content));
        self.publish_transcript();
    }

    /// Persist any unpersisted tail plus `messages` in one transaction, then deliver `messages` to
    /// memory and advance `persisted_len` over the whole span. On failure nothing is delivered.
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
        self.history.extend_from_slice(messages);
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
            self.history.push(ChatMessage {
                role,
                content: row.content,
                message_id: row.message_id,
            });
        }
        self.persisted_len = self.history.len();
        self.publish_transcript();
        Ok(())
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
        conv: &crate::conversations::Conversation,
        custom_role: Option<&crate::custom_role::CustomRole>,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        retention: super::SummaryRetention,
        running_ids: &[i64],
    ) -> bool {
        let (mut compacted, snapshot) = self
            .context_messages(conv, custom_role, ws, role, work, &conv.account)
            .await;
        let context_block_len = compacted.len();

        // Append the summary, then the retained turns in chronological order.
        let prefix = load_prompt("context/summary_prefix.md");
        let retained = match retention {
            super::SummaryRetention::TurnStart(turn_start) => {
                crate::session::select_retention_window(&self.history, turn_start)
            }
            super::SummaryRetention::MidRun => {
                crate::session::select_midrun_retention_window(&self.history, running_ids)
            }
        };
        // Dump what this compaction deletes BEFORE persisting, so the path rides in the persisted
        // summary; a persist failure orphans the dump (accepted).
        let dump_path = super::compaction_dump::dump_deleted_messages(
            agent_id,
            &self.history,
            &retained,
            role,
            &conv.account,
        )
        .await;
        let mut summary = format!("{prefix}{summary_text}");
        if let Some(path) = &dump_path {
            summary.push_str("\n\n");
            let rendered_path = path.display().to_string();
            summary.push_str(&filled_prompt(
                "context/summary_spill.md",
                "{{path}}",
                &rendered_path,
            ));
        }
        compacted.push(ChatMessage::system(summary));
        compacted.extend(retained);

        // Persist the compacted history; only on success does the in-memory history follow.
        if let Err(e) = crate::session::store()
            .replace_messages(
                agent_id,
                &compacted,
                super::BatchMetadata::default()
                    .block_len(Some(context_block_len))
                    .clear_token_length(true),
                true,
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

    /// Flush any unpersisted history tail and advance the persisted prefix. No-op on an empty tail,
    /// so a retained answer is never duplicated; the no-op surfaces as
    /// [`SessionFlush::NoUnpersistedTail`]. Skipped by the agent-level cancel path.
    pub(crate) async fn finalize(&mut self, agent_id: &str) -> Result<SessionFlush> {
        debug_assert!(self.persisted_len <= self.history.len());
        if self.persisted_len == self.history.len() {
            return Ok(SessionFlush::NoUnpersistedTail);
        }
        self.persist_messages(agent_id, &[]).await?;
        Ok(SessionFlush::Flushed)
    }

    /// Build fresh system prompt + the work unit's ticket block for the current turn. The session's
    /// own account decides a guest's role prompt and model block; the admin holds every gated tool.
    ///
    /// Message order, which the cached prefix depends on: the role's opening, the universal rules,
    /// onboarding guide, active-models opts, then the workspace tail ([`Self::workspace_tail`]):
    /// workspace boilerplate (`<workspace-context>` carries `MEMORY.md` only for the account's own
    /// Assistant), skills, the Manager's plans listing, automations, personal files, personal
    /// notes, workspaces (admin only), custom tools, custom roles (admin only), MCP servers, board
    /// context (Manager), ticket block.
    ///
    /// Called by [`Session::apply_summary`] and [`Session::append_user_frames`]. The Assistant
    /// block is re-emitted on compaction, so long sessions never lose the capability info.
    ///
    /// A [`Role::Custom`] session opens with the fixed [`custom_role_block`], the role's live
    /// authorial text and then the universal rules, plus the `<custom-tools>` catalogue when its
    /// record names scripts. Every other built-in block is deliberately absent — the
    /// administrator's words are the whole definition — unless the role staffs a stage
    /// (`stage-slot`), which gives it the shared workspace tail.
    async fn context_messages(
        &self,
        conv: &crate::conversations::Conversation,
        custom_role: Option<&crate::custom_role::CustomRole>,
        ws: &Workspace,
        role: &Role,
        work: &crate::work_unit::WorkUnit,
        user_name: &str,
    ) -> (Vec<ChatMessage>, ModelSnapshot) {
        let is_admin = self.account.is_admin();
        // A `Role::Custom` session ALWAYS opens with the custom prompt: a role without one renders
        // the fixed block with an empty authorial part instead of falling through to the built-in
        // path, which would `load_prompt("role/custom.md")` and panic.
        if role == &Role::Custom {
            let tools = custom_role.map_or(&[][..], |role| role.tools.as_slice());
            let mut msgs = vec![ChatMessage::system(role_opening(&custom_role_block(ws)))];
            msgs.push(ChatMessage::system(
                custom_role.map_or("", |role| role.prompt.as_str()),
            ));
            msgs.extend(rule_blocks(*role, is_admin));
            let scripts =
                crate::tools::grants::scripts_of(crate::tools::grants::Holder::Role, tools);
            if !scripts.is_empty() {
                msgs.push(ChatMessage::system(
                    crate::tools::custom::role_context_block(&scripts).await,
                ));
            }
            let connections =
                crate::tools::grants::connections_of(crate::tools::grants::Holder::Role, tools);
            if !connections.is_empty() {
                let scope = crate::mcp::McpScope::Granted(connections);
                let block = crate::mcp::catalogue::context_block(&scope).await;
                if !block.is_empty() {
                    msgs.push(ChatMessage::system(block));
                }
            }
            // A custom role staffing a stage keeps the stage's tail, but the context in it is the
            // general summary: a custom role has no discovered context of its own.
            if conv.kind == crate::conversations::Kind::StageSlot {
                msgs.extend(Self::workspace_tail(ws, role, user_name, &self.account, work).await);
            }
            return (msgs, ModelSnapshot::default());
        }

        let role_description = role.role_description_for(&self.account);
        let mut msgs = Vec::with_capacity(9);
        msgs.push(ChatMessage::system(role_opening(&role_description)));
        msgs.extend(rule_blocks(*role, is_admin));

        // Onboarding guide (the admin's Assistant, while onboarding is live): it disappears at
        // `Finished`. The greeting kickoff persists `Finished` BEFORE the pipeline builds the
        // greeting's session, so the kickoff also arms a process-local flag consumed once.
        if matches!(role, Role::Assistant) && is_admin {
            let live = crate::config::CONFIG.onboarding_stage()
                != crate::config::OnboardingState::Finished;
            if live || crate::onboarding::take_greeting_guide_pending().await {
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
                crate::tools::active_models::render_block(&self.account).await
        {
            msgs.push(ChatMessage::system(block));
            snapshot = rendered;
        }

        msgs.extend(Self::workspace_tail(ws, role, user_name, &self.account, work).await);
        (msgs, snapshot)
    }

    /// The tail every session shares: the workspace boilerplate with the working role's context,
    /// the skills, the Manager's plans listing, the Assistant's own snapshots (never for a custom
    /// role: automations, personal files and notes, workspaces, custom tools and roles, MCP
    /// servers), the board context and the `<current-ticket>` block.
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
        let has_stored_context = stored_context
            .as_deref()
            .is_some_and(|stored| !stored.trim().is_empty());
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
        let workspace_context =
            crate::prompt::wrap_workspace_context(&context, has_stored_context.then_some(ws));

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
            msgs.push(ChatMessage::system(filled_prompt(
                "context/workspace_plans.md",
                "{{plans}}",
                &plans,
            )));
        }
        // Assistant sessions carry the automation snapshot, the personal folder's shape, the
        // notes listing, the managed workspace list (admin only), the custom-tool catalogue, the
        // custom-role listing (admin only) and the MCP servers catalogue — snapshot at session
        // start.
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
        conversation_id: &str,
    ) -> TurnBlocks {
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
        let content =
            crate::session::personal_changes::prepend_changes(&content, ws, role, conversation_id)
                .await;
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
            .filter(|w| !crate::users::is_personal_workspace(&w.name))
            .collect();
        // The plans folders exist before the Assistant can read, list or search them.
        crate::plans::ensure_each(&managed).await;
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
        blocks.push(filled_prompt(
            "context/automations.md",
            "{{automations}}",
            &lines,
        ));
    }
    if let Some(lines) = personal_files {
        blocks.push(filled_prompt(
            "context/personal_files.md",
            "{{folders}}",
            lines,
        ));
    }
    if let Some(lines) = personal_notes {
        blocks.push(filled_prompt(
            "context/personal_notes.md",
            "{{notes}}",
            lines,
        ));
    }
    if is_admin && let Some(lines) = render_workspace_lines(workspaces) {
        blocks.push(filled_prompt(
            "context/workspaces.md",
            "{{workspaces}}",
            &lines,
        ));
    }
    if !custom_tools.is_empty() {
        blocks.push(custom_tools.to_string());
    }
    if is_admin && let Some(lines) = render_custom_role_lines(custom_roles) {
        blocks.push(filled_prompt(
            "context/custom_roles.md",
            "{{roles}}",
            &lines,
        ));
    }
    blocks
}

fn render_automation_lines(automations: &[Automation]) -> Option<String> {
    if automations.is_empty() {
        return None;
    }
    Some(
        automations
            .iter()
            .map(Automation::list_line)
            .collect::<Vec<_>>()
            .join("\n"),
    )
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
                crate::util::truncate(&one_line(summary), MAX_WORKSPACE_SUMMARY_CHARS)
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
            crate::tools::grants::describe_all(crate::tools::grants::Holder::Role, &role.tools)
                .join(", ")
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
    crate::util::truncate(&one_line(prompt), MAX_ROLE_EXCERPT_CHARS)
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
    .unwrap_or_default()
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
        .unwrap_or_default()
}

/// The session-start `<workspace-plans>` listing of a workspace's plans folder (paths relative to
/// the folder with local `YYYY-MM-DD` dates, newest first). `None` when there are no plan files or
/// the folder cannot be ensured/walked.
async fn fetch_plans_listing(ws: &Workspace) -> Option<String> {
    let root = crate::plans::ensure_for(ws).await.ok()??;
    tokio::task::spawn_blocking(move || crate::personal_notes::listing_folder(&root))
        .await
        .unwrap_or_default()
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

    fn tool_frame(id: &str) -> ChatMessage {
        ChatMessage::assistant(
            serde_json::json!({
                "content": null,
                "tool_calls": [{
                    "id": id,
                    "name": "shell",
                    "arguments": {},
                }],
            })
            .to_string(),
        )
    }

    /// Create a fresh conversation row for a test session write.
    async fn seed_conversation() -> String {
        let account = format!("manager_test_{}", crate::generate_id());
        crate::conversations::ensure_named(
            &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
                .account(&account),
        )
        .await
        .expect("conversation")
        .id
    }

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
    fn render_custom_role_lines_formats_the_record_and_bounds_the_excerpt() {
        let role = CustomRole {
            name: "writer".to_string(),
            prompt: "  line one\nline two  ".to_string(),
            tools: vec!["read".to_string(), "sleep".to_string()],
            behavior: crate::custom_role::CustomRoleBehavior::OneOff,
        };
        let lines = render_custom_role_lines(&[role]).expect("rendered");
        assert!(
            lines.contains("- writer (behaviour: one_off, tools: "),
            "{lines}"
        );
        assert!(lines.contains("line one line two"), "{lines}");
        assert!(render_custom_role_lines(&[]).is_none());

        let excerpt = role_prompt_excerpt(&"x".repeat(MAX_ROLE_EXCERPT_CHARS + 50));
        assert!(excerpt.ends_with('…'), "{excerpt}");
        assert!(excerpt.chars().count() <= MAX_ROLE_EXCERPT_CHARS);
    }

    #[test]
    fn pending_tool_frame_reports_only_unresolved_calls() {
        let mut session = Session {
            history: vec![
                ChatMessage::system("role"),
                tool_frame("call_1"),
                ChatMessage::tool_result("call_1", "result"),
                tool_frame("call_2"),
            ],
            ..Session::default()
        };
        let pending = session.pending_tool_frame().expect("a pending frame");
        assert_eq!(pending.call_count, 1);
        assert_eq!(
            pending
                .calls
                .iter()
                .map(|call| call.id.as_str())
                .collect::<Vec<_>>(),
            ["call_2"]
        );
        assert!(!pending.has_text);

        session
            .history
            .push(ChatMessage::tool_result("call_2", "result"));
        assert!(session.pending_tool_frame().is_none(), "all calls resolved");
    }

    #[test]
    fn mirror_settled_replays_rows_after_the_last_tool_call_frame() {
        let mut session = Session {
            history: vec![
                ChatMessage::system("role"),
                tool_frame("call_1"),
                ChatMessage::assistant("stale tail"),
            ],
            persisted_len: 2,
            ..Session::default()
        };
        let settled = vec![
            crate::session::SettledRow {
                role: "tool".to_string(),
                content: ChatMessage::tool_result("call_1", "ok").content,
                message_id: None,
            },
            crate::session::SettledRow {
                role: "assistant".to_string(),
                content: "done".to_string(),
                message_id: Some(9),
            },
        ];
        session
            .mirror_settled(settled)
            .expect("mirror settled rows");
        assert_eq!(session.history.len(), 4);
        assert_eq!(session.history[2].role, ChatRole::Tool);
        assert_eq!(session.history[3].content, "done");
        assert_eq!(session.history[3].message_id, Some(9));
        assert_eq!(session.persisted_len, 4);

        let mut invalid = Session {
            history: vec![tool_frame("call_1")],
            ..Session::default()
        };
        let err = invalid
            .mirror_settled(vec![crate::session::SettledRow {
                role: "bogus".to_string(),
                content: "x".to_string(),
                message_id: None,
            }])
            .expect_err("an invalid settled role is an error");
        assert!(err.to_string().contains("invalid"), "{err}");
    }

    #[tokio::test]
    async fn rewrite_message_persists_then_swaps_the_addressed_index() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let seed = vec![
            ChatMessage::system("role"),
            ChatMessage::user("[IMAGE:/tmp/a.png] first"),
            ChatMessage::assistant("[model-control-token] leaked token"),
        ];
        crate::session::store()
            .batch_append(&agent_id, &seed)
            .await
            .expect("seed session");
        let persisted_len = seed.len();
        let mut session = Session {
            history: seed,
            persisted_len,
            ..Session::default()
        };

        let outcome = session
            .rewrite_message(&agent_id, 2, "rewritten".to_string())
            .await
            .expect("rewrite");
        assert_eq!(outcome, RewriteOutcome::Rewritten);
        assert_eq!(session.history[2].content, "rewritten");
        assert_eq!(
            session.history[1].content, "[IMAGE:/tmp/a.png] first",
            "the neighbouring user row is untouched"
        );
        let msgs = crate::session::store().load(&agent_id).await;
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1].content, "[IMAGE:/tmp/a.png] first");
        assert_eq!(msgs[2].content, "rewritten");
        crate::session::store()
            .delete(&agent_id)
            .await
            .expect("cleanup");
    }

    #[tokio::test]
    async fn rewrite_message_in_the_unpersisted_tail_is_a_noop() {
        let mut session = Session {
            history: vec![ChatMessage::system("role"), ChatMessage::user("tail")],
            persisted_len: 1,
            ..Session::default()
        };
        let outcome = session
            .rewrite_message("unused_agent", 1, "changed".to_string())
            .await
            .expect("tail rewrite is a no-op");
        assert_eq!(outcome, RewriteOutcome::UnpersistedTailNoop);
        assert_eq!(session.history[1].content, "tail");
    }

    #[tokio::test]
    async fn finalize_appends_only_new_assistant_answer() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let agent_id = seed_conversation().await;
        let store = crate::session::store();
        store
            .batch_append(
                &agent_id,
                &[ChatMessage::system("role"), ChatMessage::user("question")],
            )
            .await
            .expect("seed session");
        let mut session = Session {
            history: vec![ChatMessage::system("role"), ChatMessage::user("question")],
            persisted_len: 2,
            ..Session::default()
        };
        session.push_assistant("answer".to_string());

        assert_eq!(
            session.finalize(&agent_id).await.expect("finalize"),
            SessionFlush::Flushed
        );
        let loaded = store.load(&agent_id).await;
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded[2].content, "answer");
        assert_eq!(
            session.finalize(&agent_id).await.expect("second finalize"),
            SessionFlush::NoUnpersistedTail
        );
        assert_eq!(
            store.load(&agent_id).await.len(),
            3,
            "no duplicate on a second finalize"
        );
        store.delete(&agent_id).await.expect("cleanup");
    }

    #[test]
    fn rule_blocks_gives_each_role_its_own_frames() {
        assert_eq!(rule_blocks(Role::Assistant, true).len(), 1);
        let manager = rule_blocks(Role::Manager, false);
        let worker = rule_blocks(Role::Worker, false);
        assert_eq!(manager.len(), 3, "the Manager gets its own scope frame");
        assert_eq!(worker.len(), 2);
        assert_ne!(manager[1].content, worker[1].content);
    }

    #[test]
    fn carries_personal_memory_only_for_the_accounts_own_assistant() {
        let personal = Workspace {
            name: crate::users::personal_workspace_name("alice"),
            ..Workspace::default()
        };
        assert!(carries_personal_memory(&personal, Role::Assistant, "alice"));
        assert!(!carries_personal_memory(&personal, Role::Assistant, "bob"));
        assert!(!carries_personal_memory(&personal, Role::Worker, "alice"));
        let managed = Workspace {
            name: "repo".to_string(),
            ..Workspace::default()
        };
        assert!(!carries_personal_memory(&managed, Role::Assistant, "alice"));
    }

    #[test]
    fn render_automation_lines_is_none_when_empty_and_lists_each_automation() {
        assert!(render_automation_lines(&[]).is_none());
        let automation = Automation {
            id: "auto_1".to_string(),
            session_id: "conv".to_string(),
            user_name: "alice".to_string(),
            kind: "periodic".to_string(),
            text: "ping the owner".to_string(),
            trigger: None,
            role: None,
            identifier: None,
            workspace: None,
            interval_seconds: Some(60),
            daily_time: None,
            next_fire_at: "2026-03-10T10:00:00Z".to_string(),
            unfinished_attempts: 0,
        };
        let lines = render_automation_lines(&[automation]).expect("one line");
        assert!(
            lines.starts_with("- auto_1, periodic (every 60 seconds), ping the owner, next fire: "),
            "{lines}"
        );
    }

    #[test]
    fn render_workspace_lines_lists_name_status_path_and_summary() {
        let ws = Workspace {
            name: "repo".to_string(),
            path: "/tmp/repo".to_string(),
            status: crate::WorkspaceStatus::Ready,
            ..Workspace::default()
        };
        let lines =
            render_workspace_lines(&[(ws, Some("a summary".to_string()))]).expect("rendered");
        assert!(lines.contains("- repo (ready): /tmp/repo"), "{lines}");
        assert!(lines.contains("a summary"), "{lines}");
        assert!(render_workspace_lines(&[]).is_none());
    }

    #[test]
    fn assistant_context_blocks_omits_empty_blocks_and_orders_the_rest() {
        let blocks = assistant_context_blocks(false, &[], &[], None, None, &[], "");
        assert!(blocks.is_empty());
        let blocks = assistant_context_blocks(
            false,
            &[],
            &[],
            Some("- notes/topic.md — 2026-03-10"),
            Some("- notes/topic.md — 2026-03-10"),
            &[],
            "<custom-tools/>",
        );
        assert_eq!(blocks.len(), 3);
        assert!(blocks[0].contains("notes/topic.md"), "{}", blocks[0]);
        assert!(blocks[1].contains("<personal-notes>"), "{}", blocks[1]);
        assert_eq!(blocks[2], "<custom-tools/>");
    }

    #[test]
    fn last_final_answer_reads_the_tail_assistant_text() {
        let mut session = Session {
            history: vec![
                ChatMessage::system("role"),
                ChatMessage::user("question"),
                ChatMessage::assistant("answer"),
            ],
            ..Session::default()
        };
        assert_eq!(session.last_final_answer().as_deref(), Some("answer"));
        session.push_assistant("second answer".to_string());
        assert_eq!(
            session.last_final_answer().as_deref(),
            Some("second answer")
        );
        assert_eq!(session.history().len(), 4);
        session.set_token_length(Some(42));
        assert_eq!(session.token_length(), Some(42));
    }

    #[tokio::test]
    async fn model_change_block_names_the_changed_model() {
        let block = Session::model_change_block(ModelKind::Image, "old/model", "new/model").await;
        assert!(
            block.starts_with(
                "<model-change>Active image model changed from old/model to new/model."
            ),
            "{block}"
        );
        assert!(block.ends_with("</model-change>"), "{block}");
    }
}
