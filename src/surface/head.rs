//! The head dispatcher: one implementation of every surface query and command over the existing
//! stores and registries, and the subscription bridge from the existing change sources.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Weak};

use anyhow::Result;

use super::event::{
    ActiveAgentsSnapshot, BoardSnapshot, ChatSnapshot, SubscriptionRequest, SubscriptionTopic,
    SurfaceEvent, SurfaceEventStream, SurfaceSnapshot, SurfaceSubscription,
};
use super::media;
use super::parts;
use super::request::{Identity, SurfaceOp, SurfaceRequest, SurfaceResponse};
use super::types::{
    ActiveRow, BoardFilter, BoardListingEntry, ChatHistoryQuery, ChatMessage, ChatSendOutcome,
    ChatSendRequest, ChatSendScope, ChatState, CommitDiff, CommitDiffFile, CommitStats, DiffStat,
    FileStat, MediaRef, MessagePart, TicketPhase, UpdateOrigin, VoiceAvailability,
};
use crate::pipeline::board::{
    add_ticket_comment, managed_board_ticket, managed_board_tickets, managed_workspace,
    store as board_store,
};

/// Locks serializing sends that share an idempotency key, so a repeated request waits for the first
/// to consume its uploads and accept its row.
static SEND_LOCKS: LazyLock<std::sync::Mutex<HashMap<String, Weak<tokio::sync::Mutex<()>>>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

async fn lock_idempotency_key(key: Option<&str>) -> Option<tokio::sync::OwnedMutexGuard<()>> {
    let key = key?;
    let lock = {
        let mut locks = SEND_LOCKS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        locks.retain(|_, weak| weak.strong_count() > 0);
        if let Some(lock) = locks.get(key).and_then(Weak::upgrade) {
            lock
        } else {
            let fresh = Arc::new(tokio::sync::Mutex::new(()));
            locks.insert(key.to_string(), Arc::downgrade(&fresh));
            fresh
        }
    };
    Some(lock.lock_owned().await)
}

/// What the head can say about voice: the speech model's presence and load, and whether any
/// transcription is running.
#[must_use]
fn voice_availability() -> VoiceAvailability {
    VoiceAvailability {
        model_present: crate::speech::recognition_models_present(),
        model_loaded: crate::speech::is_transcriber_loaded(),
        transcribing: crate::channels::is_transcribing() || crate::audio::voice::is_transcribing(),
    }
}

/// Execute one surface request.
pub(crate) async fn handle(request: SurfaceRequest) -> Result<SurfaceResponse, String> {
    let SurfaceRequest { identity, op } = request;
    dispatch(identity, op)
        .await
        .map_err(|error| format!("{error:#}"))
}

async fn dispatch(identity: Identity, op: SurfaceOp) -> Result<SurfaceResponse> {
    let op = op.normalized();
    match op {
        SurfaceOp::ChatHistory { query } => chat_history(&identity, query).await,
        SurfaceOp::ChatState => chat_state(&identity).await,
        SurfaceOp::ChatSend(request) => chat_send(&identity, request).await,
        SurfaceOp::ChatClear => {
            crate::session::clear_session(&identity.account).await?;
            Ok(SurfaceResponse::ChatClear)
        }
        SurfaceOp::OnboardingKickoff => {
            spawn_onboarding_kickoff(&identity.account);
            Ok(SurfaceResponse::OnboardingKickoff)
        }
        SurfaceOp::VoiceStatus => Ok(SurfaceResponse::VoiceStatus(voice_availability())),
        SurfaceOp::BoardList { filter } => board_list(filter).await,
        SurfaceOp::BoardGet {
            ticket_id,
            managed_only,
        } => board_get(&ticket_id, managed_only).await,
        SurfaceOp::BoardSearch { query, limit } => {
            let tickets = board_store().search_by_fts(&query, limit).await?;
            Ok(SurfaceResponse::BoardSearch { tickets })
        }
        SurfaceOp::TicketTransition { ticket_id, phase } => {
            transition_ticket(&ticket_id, phase).await?;
            Ok(SurfaceResponse::TicketTransition)
        }
        SurfaceOp::TicketCancel { ticket_id } => {
            transition_ticket(&ticket_id, TicketPhase::Cancelled).await?;
            Ok(SurfaceResponse::TicketCancel)
        }
        SurfaceOp::TicketArchive { ticket_id } => {
            board_store().set_archived(&ticket_id).await?;
            Ok(SurfaceResponse::TicketArchive)
        }
        SurfaceOp::TicketArchiveAllCompleted { workspace } => {
            archive_all_completed(&identity, workspace).await
        }
        SurfaceOp::ActiveAgents => active_agents(&identity).await,
        SurfaceOp::BoardListing => board_listing(&identity).await,
        SurfaceOp::LogErrors { limit } => log_errors(&identity, limit).await,
        SurfaceOp::UpdateRequest { origin } => update_request(&identity, origin).await,
        SurfaceOp::TicketComment {
            ticket_id,
            content,
            managed_only,
        } => {
            let ticket_id = comment_ticket(&identity, &ticket_id, &content, managed_only).await?;
            Ok(SurfaceResponse::TicketComment { ticket_id })
        }
        SurfaceOp::CommitStats { ticket_id } => {
            let stats = commit_stats(&ticket_id).await?;
            Ok(SurfaceResponse::CommitStats(stats))
        }
        SurfaceOp::CommitDiff {
            workspace,
            commit_hash,
        } => {
            let diff = commit_diff(&workspace, &commit_hash).await?;
            Ok(SurfaceResponse::CommitDiff(diff))
        }
        SurfaceOp::MediaUpload(upload) => {
            let reference = media::upload(upload).await?;
            Ok(SurfaceResponse::MediaUpload(reference))
        }
        SurfaceOp::MediaFetch { media_id } => {
            let fetched = media::fetch(&media_id).await?;
            Ok(SurfaceResponse::MediaFetch(fetched))
        }
        SurfaceOp::MediaDiscard { media_ids } => {
            for media_id in media_ids {
                media::discard_upload(&media_id).await;
            }
            Ok(SurfaceResponse::MediaDiscard)
        }
    }
}

async fn chat_history(identity: &Identity, query: ChatHistoryQuery) -> Result<SurfaceResponse> {
    let user = identity.account.clone();
    let roots = chat_media_roots(&user).await?;
    let messages = load_history_messages(
        crate::chat::HistoryQuery {
            user: user.clone(),
            limit: query.limit,
            before: query.before,
            after: query.after,
            thread: query.thread,
        },
        chat_media_rule(&user, &roots),
    )
    .await?;
    spawn_onboarding_kickoff(&user);
    Ok(SurfaceResponse::ChatHistory { messages })
}

/// The roots a chat's local media markers resolve inside: the admin side also reaches every
/// managed workspace (relayed artifacts), while a guest is confined to its own composition. The
/// personal workspace anchors ambiguous relative targets ahead of the relayed workspaces.
async fn chat_media_roots(user: &str) -> Result<Vec<PathBuf>> {
    let mut context = Vec::new();
    if crate::users::marker_admin(user) {
        crate::users::push_unique_root(&mut context, &crate::users::marker_personal_root(user));
        for workspace in crate::users::managed_workspaces().await? {
            if !workspace.path.is_empty() {
                crate::users::push_unique_root(&mut context, Path::new(&workspace.path));
            }
        }
    }
    Ok(crate::users::marker_roots_for(user, &context).await)
}

/// The marker rule for a chat's display: the admin side is unrestricted, a guest stays inside its
/// own roots.
fn chat_media_rule<'a>(
    user: &str,
    roots: &'a [PathBuf],
) -> crate::channels::marker_rule::MarkerRule<'a> {
    crate::channels::marker_rule::MarkerRule::new(crate::users::marker_admin(user), roots)
}

/// Load one account's visible history as surface messages.
async fn load_history_messages(
    query: crate::chat::HistoryQuery,
    rule: crate::channels::marker_rule::MarkerRule<'_>,
) -> Result<Vec<ChatMessage>> {
    let entries = crate::chat::history(&query).await?;
    let mut messages = Vec::with_capacity(entries.len());
    for entry in entries {
        messages.push(message_from_chat(entry, rule).await);
    }
    Ok(messages)
}

/// The onboarding kickoff is a head-side side effect of a history load.
fn spawn_onboarding_kickoff(user: &str) {
    let user = user.to_string();
    tokio::spawn(async move {
        if let Err(error) = crate::onboarding::kickoff_onboarding(&user).await {
            tracing::debug!(user = %user, %error, "onboarding kickoff skipped");
        }
    });
}

async fn chat_state(identity: &Identity) -> Result<SurfaceResponse> {
    let state = crate::chat::state(&identity.account).await?;
    let active_rows = state
        .active_rows
        .iter()
        .map(|row| ActiveRow {
            id: row.id,
            status: row.status.as_str().to_string(),
        })
        .collect();
    Ok(SurfaceResponse::ChatState(ChatState {
        user: state.user.clone(),
        conversation: state.conversation,
        activity_at: state.activity_at,
        turn_running: state.turn_running,
        live: state.live,
        active_rows,
        message_count: state.message_count,
        token_length: state.token_length,
        context_block_len: state.context_block_len,
        typing: crate::chat::is_typing(&identity.account),
    }))
}

#[expect(clippy::too_many_lines)]
async fn chat_send(identity: &Identity, request: ChatSendRequest) -> Result<SurfaceResponse> {
    let user = identity.account.clone();
    let correlation = request.correlation.clone();
    let channel = request.channel.clone().unwrap_or_else(|| "gui".to_string());
    if !crate::users::account_exists(&user).await {
        return Ok(SurfaceResponse::ChatSend(ChatSendOutcome::UnknownAccount));
    }
    let mut fallback_text = request
        .parts
        .iter()
        .map(|part| part.text.as_str())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join(crate::channels::GROUP_PART_SEPARATOR);
    let mut fallback_media: Vec<MediaRef> = request
        .parts
        .iter()
        .flat_map(|part| part.media.clone())
        .collect();
    let fallback_reply_to = request.reply_to;
    let inbound_id =
        request
            .idempotency_key
            .as_deref()
            .map(|key| match &request.idempotency_scope {
                ChatSendScope::Surface => crate::chat::surface_inbound_id(&user, key),
                ChatSendScope::Channel { account } => {
                    crate::chat::channel_inbound_id(&channel, account.as_deref(), key)
                }
            });
    // Serialize repeated requests under one idempotency key: the second waits for the first to
    // consume its uploads and accept its row instead of consuming the same staged files.
    let _send_lock = lock_idempotency_key(inbound_id.as_deref()).await;
    // A repeated idempotency key returns the accepted message without touching its media again
    // (those were consumed by the first attempt).
    if let Some(inbound_id) = inbound_id.as_deref()
        && let Some(row_id) = crate::chat::accepted_row_for_inbound(inbound_id).await?
    {
        // A repeat consumes no media: discard the uploads it arrived with.
        for media_ref in request.parts.iter().flat_map(|part| &part.media) {
            media::discard_upload(&media_ref.id).await;
        }
        let (message, resync) = accepted_message(
            row_id,
            &user,
            &fallback_text,
            &fallback_media,
            &channel,
            fallback_reply_to,
        )
        .await;
        return Ok(SurfaceResponse::ChatSend(ChatSendOutcome::Accepted {
            message,
            correlation,
            duplicate: true,
            resync,
            notices: Vec::new(),
        }));
    }
    let local_roots = if request.resolve_local_markers {
        chat_media_roots(&user).await?
    } else {
        Vec::new()
    };
    let local_rule = request.resolve_local_markers.then(|| {
        crate::channels::marker_rule::MarkerRule::strict(
            crate::users::marker_admin(&user),
            &local_roots,
        )
    });
    let mut prepared = match prepare_chat_send(&request.parts, local_rule.as_ref()).await {
        Ok(prepared) => prepared,
        Err(error) => return Err(error),
    };
    fallback_text = prepared
        .parts
        .iter()
        .map(|part| part.text.as_str())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join(crate::channels::GROUP_PART_SEPARATOR);
    fallback_media = std::mem::take(&mut prepared.media);
    // A failed surface send keeps the client's uploads staged and its enrichment copies so the
    // client can retry with the same references; locally resolved marker uploads are discarded
    // because the client never learned their ids, and a channel re-stages from its ledger payload.
    let result = match crate::chat::send_chat(&crate::chat::SendRequest {
        user: user.clone(),
        channel: channel.clone(),
        parts: std::mem::take(&mut prepared.parts),
        reply_to: request.reply_to,
        inbound_id,
        correlation: correlation.clone(),
        attachment_limit: request.attachment_limit,
        retain_media_on_failure: matches!(
            request.idempotency_scope,
            crate::surface::ChatSendScope::Surface
        ),
    })
    .await
    {
        Ok(result) => result,
        Err(error) => {
            prepared.discard_local().await;
            return Err(error);
        }
    };
    let (row_id, duplicate) = match result.outcome {
        crate::chat::SendOutcome::Accepted { row_id } => (row_id, false),
        crate::chat::SendOutcome::Duplicate { row_id } => (row_id, true),
    };
    // Acceptance consumed the uploads; clean them before the read-back so a failure cannot leak.
    prepared.discard_all().await;
    let (message, resync) = accepted_message(
        row_id,
        &user,
        &fallback_text,
        &fallback_media,
        &channel,
        fallback_reply_to,
    )
    .await;
    Ok(SurfaceResponse::ChatSend(ChatSendOutcome::Accepted {
        message,
        correlation,
        duplicate,
        resync,
        notices: result.notices,
    }))
}

/// One upload a send resolved: its media id, staged path once resolved, and whether it came from
/// a marker this send created (so a failed send may discard it but not the client's uploads).
struct PreparedUpload {
    id: String,
    path: Option<PathBuf>,
    local: bool,
}

/// A send prepared to be handed to the chat: its parts, media echo and uploads to clean up.
struct PreparedSend {
    parts: Vec<crate::chat::SendPart>,
    media: Vec<MediaRef>,
    uploads: Vec<PreparedUpload>,
}

impl PreparedSend {
    async fn discard_local(&mut self) {
        for upload in self.uploads.iter_mut().filter(|upload| upload.local) {
            if let Some(path) = upload.path.take() {
                crate::staging::remove_upload(&path).await;
                media::remove_row(&upload.id).await;
            } else {
                media::discard_upload(&upload.id).await;
            }
        }
    }

    async fn discard_all(&mut self) {
        for upload in &mut self.uploads {
            if let Some(path) = upload.path.take() {
                crate::staging::remove_upload(&path).await;
            }
            media::remove_row(&upload.id).await;
        }
    }
}

struct ResolvedAttachment {
    path: PathBuf,
    staging_dir: String,
    kind: crate::surface::MediaKind,
}

async fn resolve_attachment(media_ref: &MediaRef) -> Result<ResolvedAttachment> {
    anyhow::ensure!(
        media_ref.is_head(),
        "only uploaded media can be sent ('{}' is not a head media object)",
        media_ref.name
    );
    let (stored, path) = media::resolve(&media_ref.id).await?;
    let staging_dir = staged_dir(&path, &stored.name).await?;
    Ok(ResolvedAttachment {
        kind: stored.kind,
        path,
        staging_dir,
    })
}

/// Resolve one send's local markers and uploaded media references into chat parts, discarding its
/// own marker uploads when any step fails.
async fn prepare_chat_send(
    parts: &[super::types::ChatSendPart],
    local_rule: Option<&crate::channels::marker_rule::MarkerRule<'_>>,
) -> Result<PreparedSend> {
    let mut prepared = PreparedSend {
        parts: Vec::with_capacity(parts.len()),
        media: Vec::new(),
        uploads: Vec::new(),
    };
    for part in parts {
        let (part_text, local_media) = match local_rule {
            Some(rule) => match resolve_local_marker_uploads(&part.text, rule).await {
                Ok(resolved) => resolved,
                Err(error) => {
                    prepared.discard_local().await;
                    return Err(error);
                }
            },
            None => (part.text.clone(), Vec::new()),
        };
        let mut attachments = Vec::with_capacity(part.media.len() + local_media.len());
        for (media_ref, local) in part
            .media
            .iter()
            .map(|media_ref| (media_ref, false))
            .chain(local_media.iter().map(|media_ref| (media_ref, true)))
        {
            if let Err(error) =
                attach_media(media_ref, local, &mut prepared, &mut attachments).await
            {
                prepared.discard_local().await;
                return Err(error);
            }
        }
        prepared.parts.push(crate::chat::SendPart {
            text: part_text,
            attachments,
            reply_reference: part.reply_reference.clone(),
        });
    }
    Ok(prepared)
}

/// Resolve one attachment into `attachments`, recording its upload for cleanup on failure.
async fn attach_media(
    media_ref: &MediaRef,
    local: bool,
    prepared: &mut PreparedSend,
    attachments: &mut Vec<crate::chat::SendAttachment>,
) -> Result<()> {
    prepared.uploads.push(PreparedUpload {
        id: media_ref.id.clone(),
        path: None,
        local,
    });
    let resolved = resolve_attachment(media_ref).await?;
    let upload = prepared
        .uploads
        .last_mut()
        .expect("the upload was recorded just above");
    upload.path = Some(resolved.path.clone());
    prepared.media.push(media_ref.clone());
    attachments.push(crate::chat::SendAttachment {
        kind: resolved.kind,
        path: resolved.path,
        staging_dir: resolved.staging_dir,
    });
    Ok(())
}

/// Resolve the local-file attachment markers in `text` into staged head media uploads under
/// `rule`: each local marker naming a readable file becomes an upload and leaves the text; prose,
/// remote addresses, inline payloads and code stay as written; a refused marker fails the send
/// with the shared refusal text.
async fn resolve_local_marker_uploads(
    text: &str,
    rule: &crate::channels::marker_rule::MarkerRule<'_>,
) -> Result<(String, Vec<MediaRef>)> {
    use crate::channels::marker_rule::{self, ResolvedMarker};
    use crate::channels::marker_scan::Resolved;
    let mut resolved = Vec::new();
    for marker in marker_rule::markers_in_text(text) {
        let target = marker.target.trim();
        match marker_rule::resolve_marker(marker.kind, target, rule) {
            ResolvedMarker::Local { path, .. } => {
                resolved.push((marker.range, marker.kind, path, target.to_string()));
            }
            ResolvedMarker::Refused { reason, .. } => {
                anyhow::bail!(marker_rule::refusal_text(marker.kind, target, reason));
            }
            ResolvedMarker::Literal
            | ResolvedMarker::Remote { .. }
            | ResolvedMarker::Inline { .. } => {}
        }
    }
    if resolved.is_empty() {
        return Ok((text.to_string(), Vec::new()));
    }
    let mut uploads: Vec<MediaRef> = Vec::with_capacity(resolved.len());
    let mut edits = Vec::with_capacity(resolved.len());
    for (range, kind, path, target) in resolved {
        let upload = match read_upload_file(&path, kind, &target).await {
            Ok(bytes) => {
                media::upload(crate::surface::MediaUpload {
                    kind: crate::surface::MediaKind::from_marker(kind),
                    name: crate::util::file_name_or_path(&path.to_string_lossy()).to_string(),
                    mime: None,
                    bytes,
                })
                .await
            }
            Err(error) => Err(error),
        };
        let upload = match upload {
            Ok(upload) => upload,
            Err(error) => {
                let ids: Vec<String> = uploads.iter().map(|upload| upload.id.clone()).collect();
                discard_media_ids(&ids).await;
                return Err(error);
            }
        };
        uploads.push(upload);
        edits.push((range, Resolved::Text(String::new())));
    }
    let (stripped, _) = crate::channels::marker_scan::apply_edits::<()>(text, edits);
    Ok((stripped.trim().to_string(), uploads))
}

/// Read one local marker file for upload, refusing a file over the upload cap from metadata
/// before any read.
async fn read_upload_file(
    path: &std::path::Path,
    kind: crate::channels::MediaMarkerKind,
    target: &str,
) -> Result<Vec<u8>> {
    use crate::channels::marker_rule;
    use tokio::io::AsyncReadExt as _;
    let unreadable = || anyhow::anyhow!(marker_rule::unreadable_refusal_text(kind, target));
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|_| unreadable())?;
    let metadata = file.metadata().await.map_err(|_| unreadable())?;
    anyhow::ensure!(
        metadata.len() <= crate::util::FILE_MAX_BYTES,
        "the file is too large to upload"
    );
    let mut bytes = Vec::new();
    (&mut file)
        .take(crate::util::FILE_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .await
        .map_err(|_| unreadable())?;
    anyhow::ensure!(
        u64::try_from(bytes.len()).unwrap_or(u64::MAX) <= crate::util::FILE_MAX_BYTES,
        "the file is too large to upload"
    );
    Ok(bytes)
}

/// Read an accepted message back; if the read-back fails the send still succeeded, so echo the
/// request's own text and any media that still resolves instead of reporting a failed send (which
/// would invite a retry with already-consumed media ids). The flag is set when the row's metadata
/// could not be read, so the echo's thread may disagree with the stored one and the client should
/// resync.
async fn accepted_message(
    row_id: i64,
    user: &str,
    text: &str,
    media: &[MediaRef],
    channel: &str,
    reply_to: Option<i64>,
) -> (ChatMessage, bool) {
    match surface_message_for_row(row_id, user).await {
        Ok(Some(message)) => (message, false),
        Ok(None) => {
            tracing::warn!(row_id, "an accepted chat message vanished before read-back");
            accepted_fallback(row_id, text, media, channel, reply_to).await
        }
        Err(error) => {
            tracing::warn!(row_id, %error, "an accepted chat message could not be read back");
            accepted_fallback(row_id, text, media, channel, reply_to).await
        }
    }
}

/// Echo an accepted message from the request when its row could not be read back: the text and
/// those media references that still resolve (acceptance removes the uploads it consumed). When
/// the row's metadata cannot be read either, the thread is unknown and the client is told to
/// resync rather than given a guessed one.
async fn accepted_fallback(
    row_id: i64,
    text: &str,
    media: &[MediaRef],
    channel: &str,
    reply_to: Option<i64>,
) -> (ChatMessage, bool) {
    let mut media_kept = Vec::new();
    for media_ref in media {
        if media::resolve(&media_ref.id).await.is_ok() {
            media_kept.push(media_ref.clone());
        }
    }
    let (thread, finished_at, resync) = match crate::chat::row_metadata(row_id).await {
        Ok((thread, finished_at)) => (thread, finished_at, false),
        Err(error) => {
            tracing::warn!(%error, row_id, "surface: could not read accepted message metadata");
            (row_id, None, true)
        }
    };
    let parts = if text.is_empty() && media_kept.is_empty() {
        Vec::new()
    } else {
        vec![MessagePart {
            text: text.to_string(),
            media: media_kept,
        }]
    };
    (
        ChatMessage {
            id: row_id,
            direction: crate::ChatDirection::User,
            role: None,
            created_at: crate::db::now(),
            finished_at,
            channel: channel.to_string(),
            status: crate::agent_messages::Status::Queued.as_str().to_string(),
            reply_to,
            thread,
            parts,
        },
        resync,
    )
}

async fn surface_message_for_row(row_id: i64, user: &str) -> Result<Option<ChatMessage>> {
    let roots = chat_media_roots(user).await?;
    let row = crate::chat::decorate(&crate::session::store().conn, &[row_id]).await?;
    let Some(entry) = row.into_iter().next() else {
        return Ok(None);
    };
    Ok(Some(
        message_from_chat(entry, chat_media_rule(user, &roots)).await,
    ))
}

async fn discard_media_ids(media_ids: &[String]) {
    for media_id in media_ids {
        media::discard_upload(media_id).await;
    }
}

/// The staging directory `path` sits in, refusing a media object that is not a staged upload.
async fn staged_dir(path: &Path, name: &str) -> Result<String> {
    let dir = crate::staging::dir_name_of(path)
        .ok_or_else(|| anyhow::anyhow!("media '{name}' is not a staged upload"))?;
    if !path.is_file() || !crate::staging::is_staged(path, std::slice::from_ref(&dir)).await {
        anyhow::bail!("media '{name}' is no longer available");
    }
    Ok(dir)
}

async fn archive_all_completed(
    identity: &Identity,
    workspace: Option<String>,
) -> Result<SurfaceResponse> {
    if !crate::users::is_admin(&identity.account).await {
        return Ok(SurfaceResponse::NotAdmin);
    }
    let workspace = match workspace {
        Some(name) => Some(managed_workspace(&name).await?.name),
        None => None,
    };
    let count = board_store()
        .archive_done_and_cancelled(workspace.as_deref())
        .await?;
    Ok(SurfaceResponse::TicketArchiveAllCompleted { count })
}

async fn active_agents(identity: &Identity) -> Result<SurfaceResponse> {
    let viewer = crate::targets::resolve(&crate::targets::Target::Assistant {
        account: identity.account.clone(),
    })
    .await?;
    let agents = crate::active_agents::list(&viewer).await?;
    Ok(SurfaceResponse::ActiveAgents { agents })
}

async fn board_listing(identity: &Identity) -> Result<SurfaceResponse> {
    if !crate::users::is_admin(&identity.account).await {
        return Ok(SurfaceResponse::NotAdmin);
    }
    let tickets = board_store().list_all_tickets(None, None).await?;
    let ordered = crate::pipeline::board::BoardStore::board_display_order(&tickets);
    let wip_stats = crate::pipeline::board::wip_workspace_stats(&ordered).await;
    let entries = ordered
        .into_iter()
        .map(|ticket| {
            let diff_stat = if ticket.phase == TicketPhase::Done {
                match (
                    ticket.commit_hash.as_ref(),
                    ticket.lines_added,
                    ticket.lines_removed,
                ) {
                    (Some(_), Some(added), Some(removed)) => Some(DiffStat { added, removed }),
                    _ => None,
                }
            } else if ticket.phase.is_pipeline_occupied() {
                wip_stats
                    .get(&ticket.workspace_name)
                    .map(|&(added, removed)| DiffStat { added, removed })
            } else {
                None
            };
            BoardListingEntry {
                ticket: ticket.clone(),
                diff_stat,
            }
        })
        .collect();
    Ok(SurfaceResponse::BoardListing { entries })
}

async fn log_errors(identity: &Identity, limit: usize) -> Result<SurfaceResponse> {
    if !crate::users::is_admin(&identity.account).await {
        return Ok(SurfaceResponse::NotAdmin);
    }
    let Some(store) = crate::telemetry::log_store() else {
        anyhow::bail!("the logs store is not open");
    };
    let query = crate::logs::LogQuery {
        level: Some(crate::logs::ISSUES_LEVEL_FILTER.to_string()),
        limit: Some(limit),
        ..crate::logs::LogQuery::default()
    };
    let (entries, _) = store.query(&query).await?;
    Ok(SurfaceResponse::LogErrors { entries })
}

async fn update_request(
    identity: &Identity,
    origin: Option<UpdateOrigin>,
) -> Result<SurfaceResponse> {
    if !crate::users::is_admin(&identity.account).await {
        return Ok(SurfaceResponse::NotAdmin);
    }
    let origin = origin
        .as_ref()
        .map(|origin| (origin.channel.as_str(), origin.reply_target.as_str()));
    let outcome = crate::self_update::request_update(origin).await;
    Ok(SurfaceResponse::UpdateRequest(outcome))
}

async fn board_list(filter: BoardFilter) -> Result<SurfaceResponse> {
    if filter.managed_only {
        let tickets = managed_board_tickets(filter.workspace.as_deref(), filter.phase).await?;
        return Ok(SurfaceResponse::BoardList { tickets });
    }
    let workspace = filter.workspace.as_deref().map(str::trim);
    let tickets = board_store()
        .list_all_tickets(workspace, filter.phase)
        .await?;
    Ok(SurfaceResponse::BoardList { tickets })
}

async fn board_get(ticket_id: &str, managed_only: bool) -> Result<SurfaceResponse> {
    let ticket = if managed_only {
        managed_board_ticket(ticket_id).await?.1
    } else {
        board_store().get_ticket(ticket_id).await?
    };
    Ok(SurfaceResponse::BoardGet { ticket })
}

/// Move a ticket, performing the cancel side effects the GUI used to do itself: pause the
/// workspace when a pipeline-occupied ticket is cancelled, and stop any in-flight ticket agents.
async fn transition_ticket(ticket_id: &str, phase: TicketPhase) -> Result<()> {
    let board = board_store();
    let ticket = board
        .get_ticket(ticket_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Ticket {ticket_id} not found"))?;
    if phase == TicketPhase::Cancelled {
        if ticket.phase.is_pipeline_occupied() {
            crate::pipeline::pause_workspace_on_failure(
                &ticket,
                "user cancelled a ticket in the development pipeline",
            )
            .await;
        }
        crate::agent::registry::AGENT_REGISTRY.cancel_by_ticket_id(ticket_id);
    }
    board.transition_to(ticket_id, phase, "user").await?;
    Ok(())
}

async fn comment_ticket(
    identity: &Identity,
    ticket_id: &str,
    content: &str,
    managed_only: bool,
) -> Result<String> {
    let role = crate::agent_messages::user_sender(&identity.account);
    add_ticket_comment(ticket_id, content, &role, managed_only).await
}

async fn commit_stats(ticket_id: &str) -> Result<CommitStats> {
    let ticket = board_store()
        .get_ticket(ticket_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Ticket {ticket_id} not found"))?;
    let hash = ticket
        .commit_hash
        .ok_or_else(|| anyhow::anyhow!("Ticket {ticket_id} has no commit."))?;
    validate_commit_hash(&hash)?;
    let workspace = crate::workspace::get_by_name(&ticket.workspace_name)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Workspace '{}' not found", ticket.workspace_name))?;
    let files = numstat_files(&workspace.path, &hash).await?;
    Ok(CommitStats { files })
}

/// A commit hash must not be read as a git option.
fn validate_commit_hash(commit_hash: &str) -> Result<()> {
    anyhow::ensure!(
        !commit_hash.is_empty()
            && !commit_hash.starts_with('-')
            && !commit_hash.chars().any(char::is_whitespace),
        "invalid commit hash"
    );
    Ok(())
}

async fn numstat_files(ws_path: &str, commit_hash: &str) -> Result<Vec<FileStat>> {
    use crate::git::commands::{parse_numstat_lines, run_git_output};
    let is_merge = match run_git_output(
        Path::new(ws_path),
        &["rev-list", "--parents", "-n", "1", commit_hash],
    )
    .await
    {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            stdout.split_whitespace().count() > 2
        }
        Err(_) => false,
    };
    let mut args: Vec<&str> = vec!["show", "--numstat", "--format="];
    if is_merge {
        args.push("-m");
    }
    args.push(commit_hash);
    let output = run_git_output(Path::new(ws_path), &args)
        .await
        .map_err(|e| anyhow::anyhow!("git show failed: {e}"))?;
    if !output.status.success() {
        anyhow::bail!(
            "git show failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut files = Vec::new();
    for entry in parse_numstat_lines(&stdout) {
        let (Some(additions), Some(deletions)) = (entry.additions, entry.deletions) else {
            continue;
        };
        if additions == 0 && deletions == 0 {
            continue;
        }
        files.push(FileStat {
            path: entry.path,
            additions,
            deletions,
        });
    }
    Ok(files)
}

async fn commit_diff(workspace: &str, commit_hash: &str) -> Result<CommitDiff> {
    use crate::git::commands::{
        git_is_installed, resolve_git_top_level, run_git_commit_message, run_git_show,
        run_git_show_diff,
    };
    use crate::git::diff_parse::{DiffFileStatus, parse_git_diff};

    validate_commit_hash(commit_hash)?;
    let ws = crate::workspace::get_by_name(workspace)
        .await?
        .filter(|ws| !ws.path.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Project '{workspace}' is unavailable."))?;
    if !git_is_installed().await {
        anyhow::bail!("Git is not installed.");
    }
    let root = resolve_git_top_level(Path::new(&ws.path))
        .ok_or_else(|| anyhow::anyhow!("This workspace is not a git repository."))?;
    let diff_output = run_git_show_diff(&root, commit_hash)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to run git diff: {e}"))?;
    let parsed = parse_git_diff(&diff_output);
    let mut files = Vec::with_capacity(parsed.len());
    for dfile in parsed {
        let old_path = dfile.old_path.as_deref().unwrap_or(&dfile.path);
        let parseable = dfile.has_parseable_content();
        // Each side is read only when its own path names a highlightable language, so a rename
        // across extensions does not read a side the client cannot highlight.
        let old_future = async {
            if !parseable
                || dfile.status == DiffFileStatus::Added
                || !crate::util::highlightable::is_highlightable_path(old_path)
            {
                None
            } else {
                run_git_show(&root, old_path, &format!("{commit_hash}~1")).await
            }
        };
        let new_future = async {
            if !parseable
                || dfile.status == DiffFileStatus::Deleted
                || !crate::util::highlightable::is_highlightable_path(&dfile.path)
            {
                None
            } else {
                run_git_show(&root, &dfile.path, commit_hash).await
            }
        };
        let (old_content, new_content) = tokio::join!(old_future, new_future);
        files.push(CommitDiffFile {
            diff: dfile,
            old_content,
            new_content,
        });
    }
    let message = run_git_commit_message(&root, commit_hash).await.ok();
    Ok(CommitDiff {
        workspace: workspace.to_string(),
        commit_hash: commit_hash.to_string(),
        message,
        files,
    })
}

/// Convert one visible chat row into the surface's message: structured parts with media
/// references, no paths.
async fn message_from_chat(
    entry: crate::chat::ChatMessage,
    rule: crate::channels::marker_rule::MarkerRule<'_>,
) -> ChatMessage {
    let direction = match entry.direction {
        crate::chat::DIRECTION_USER => crate::ChatDirection::User,
        crate::chat::DIRECTION_SYSTEM => crate::ChatDirection::System,
        _ => crate::ChatDirection::Agent,
    };
    let parts = parts::parts_of(&entry.display, rule).await;
    ChatMessage {
        id: entry.id,
        direction,
        role: entry.role,
        created_at: entry.created_at,
        finished_at: entry.finished_at,
        channel: entry.channel,
        status: entry.status,
        reply_to: entry.reply_to,
        thread: entry.thread,
        parts,
    }
}

/// Subscribe to a topic: tap the change source first, then take the snapshot, so no change between
/// the two is missed; any broadcast lag becomes a resync event.
pub(crate) async fn subscribe(request: SubscriptionRequest) -> Result<SurfaceSubscription, String> {
    match request.topic {
        SubscriptionTopic::Chat => subscribe_chat(request.identity).await,
        SubscriptionTopic::Board => subscribe_board().await,
        SubscriptionTopic::ActiveAgents => subscribe_active_agents(request.identity).await,
    }
}

async fn subscribe_chat(identity: Identity) -> Result<SurfaceSubscription, String> {
    let user = identity.account.clone();
    let chat_sender = crate::CHAT_BROADCAST
        .get()
        .cloned()
        .ok_or_else(|| "the chat event source is not running".to_string())?;
    let mut chat_rx = chat_sender.subscribe();
    crate::runtime_events::init_runtime_event_tx();
    let mut voice_rx = crate::runtime_events::VOICE_EVENTS
        .get()
        .expect("voice events are initialised above")
        .subscribe();

    let roots = chat_media_roots(&user)
        .await
        .map_err(|e| format!("{e:#}"))?;
    let messages = load_history_messages(
        crate::chat::HistoryQuery {
            user: user.clone(),
            limit: Some(crate::chat::DEFAULT_LIMIT),
            before: None,
            after: None,
            thread: None,
        },
        chat_media_rule(&user, &roots),
    )
    .await
    .map_err(|e| format!("{e:#}"))?;
    spawn_onboarding_kickoff(&user);
    let snapshot_voice = voice_availability();
    let snapshot = SurfaceSnapshot::Chat(ChatSnapshot {
        messages,
        typing: crate::chat::is_typing(&user),
        voice: snapshot_voice,
    });

    let (tx, rx) = tokio::sync::mpsc::channel::<SurfaceEvent>(256);
    let personal_workspace = crate::users::personal_workspace_name(&user);
    let task_user = user.clone();
    tokio::spawn(async move {
        let mut last_voice = snapshot_voice;
        loop {
            tokio::select! {
                () = tx.closed() => break,
                event = chat_rx.recv() => match event {
                    Ok(event) => {
                        if let Some(event) =
                            surface_chat_event(event, &task_user, &personal_workspace).await
                            && tx.send(event).await.is_err()
                        {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        if tx.send(SurfaceEvent::ChatResync).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
                event = voice_rx.recv() => match event {
                    Ok(()) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                        let current = voice_availability();
                        if current != last_voice {
                            last_voice = current;
                            if tx
                                .send(SurfaceEvent::VoiceStatus { availability: current })
                                .await
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
            }
        }
    });
    Ok(SurfaceSubscription {
        snapshot,
        events: receiver_stream(rx),
    })
}

/// One chat event as the subscriber sees it, or `None` when it belongs to another account or
/// workspace. A message whose body cannot be classified becomes a resync signal.
async fn surface_chat_event(
    event: crate::ChatEvent,
    user: &str,
    workspace: &str,
) -> Option<SurfaceEvent> {
    match event {
        crate::ChatEvent::Message {
            message_id,
            user_name,
            content,
            direction,
            timestamp,
            channel,
            status,
            role,
            workspace: event_workspace,
            correlation,
            reply_to,
        } => {
            if user_name != user || event_workspace != workspace {
                return None;
            }
            // Resolve the roots per event: a managed workspace added after subscribe must still
            // resolve its relayed files.
            let roots = match chat_media_roots(user).await {
                Ok(roots) => roots,
                Err(error) => {
                    tracing::warn!(%error, "surface: could not resolve media roots");
                    return Some(SurfaceEvent::ChatResync);
                }
            };
            let parts = parts::parts_of(&content, chat_media_rule(user, &roots)).await;
            let (thread, finished_at) = match crate::chat::row_metadata(message_id).await {
                Ok((thread, finished_at)) => (thread, finished_at),
                Err(error) => {
                    tracing::warn!(%error, message_id, "surface: could not read chat event metadata");
                    return Some(SurfaceEvent::ChatResync);
                }
            };
            Some(SurfaceEvent::ChatMessage {
                message: ChatMessage {
                    id: message_id,
                    direction,
                    role,
                    created_at: timestamp,
                    finished_at,
                    channel,
                    status,
                    reply_to,
                    thread,
                    parts,
                },
                correlation,
            })
        }
        crate::ChatEvent::MessageStatus {
            message_id,
            user_name,
            status,
            workspace: event_workspace,
        } => (user_name == user && event_workspace == workspace)
            .then_some(SurfaceEvent::ChatMessageStatus { message_id, status }),
        crate::ChatEvent::Typing {
            user_name,
            is_typing,
            workspace: event_workspace,
        } => (user_name == user && event_workspace == workspace)
            .then_some(SurfaceEvent::ChatTyping { typing: is_typing }),
    }
}

/// How long an active-agent burst is coalesced before the listing is recomputed; a wider window
/// keeps heavy tool activity from re-reading the listing many times a second.
const ACTIVE_AGENTS_COALESCE_WINDOW: std::time::Duration = std::time::Duration::from_millis(500);

/// First wait before retrying a failed active-agent listing; it doubles up to
/// [`ACTIVE_AGENTS_RETRY_CAP`] so a persistent store failure cannot hammer the store or flood the
/// log, and the header still recovers once the store comes back.
const ACTIVE_AGENTS_RETRY_FIRST: std::time::Duration = std::time::Duration::from_millis(500);
const ACTIVE_AGENTS_RETRY_CAP: std::time::Duration = std::time::Duration::from_secs(60);

async fn subscribe_active_agents(identity: Identity) -> Result<SurfaceSubscription, String> {
    crate::runtime_events::init_runtime_event_tx();
    let mut agents_rx = crate::runtime_events::ACTIVE_AGENTS_EVENTS
        .get()
        .expect("runtime events are initialised above")
        .subscribe();
    let viewer = crate::targets::resolve(&crate::targets::Target::Assistant {
        account: identity.account.clone(),
    })
    .await
    .map_err(|e| format!("{e:#}"))?;
    let agents = crate::active_agents::list(&viewer)
        .await
        .map_err(|e| format!("{e:#}"))?;
    let snapshot = SurfaceSnapshot::ActiveAgents(ActiveAgentsSnapshot {
        agents: agents.clone(),
    });
    let (tx, rx) = tokio::sync::mpsc::channel::<SurfaceEvent>(64);
    tokio::spawn(async move {
        let mut last = agents;
        loop {
            tokio::select! {
                () = tx.closed() => break,
                event = agents_rx.recv() => match event {
                    Ok(()) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                },
            }
            // Coalesce a burst into one recomputation: a fixed window from the first event, so a
            // sustained stream cannot starve the subscriber.
            let deadline = tokio::time::Instant::now() + ACTIVE_AGENTS_COALESCE_WINDOW;
            let mut closed = false;
            loop {
                tokio::select! {
                    biased;
                    () = tx.closed() => {
                        closed = true;
                        break;
                    }
                    () = tokio::time::sleep_until(deadline) => break,
                    event = agents_rx.recv() => match event {
                        Ok(()) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            closed = true;
                            break;
                        }
                    },
                }
            }
            if closed {
                break;
            }
            let mut retry = ACTIVE_AGENTS_RETRY_FIRST;
            let mut warned = false;
            let current = loop {
                match crate::active_agents::list(&viewer).await {
                    Ok(current) => break Some(current),
                    Err(error) => {
                        if !warned {
                            tracing::warn!(%error, "surface: could not list active agents");
                            warned = true;
                        }
                        tokio::select! {
                            biased;
                            () = tx.closed() => break None,
                            () = tokio::time::sleep(retry) => {}
                        }
                        retry = (retry * 2).min(ACTIVE_AGENTS_RETRY_CAP);
                    }
                }
            };
            let Some(current) = current else {
                break;
            };
            if current != last {
                last = current.clone();
                if tx
                    .send(SurfaceEvent::ActiveAgents { agents: current })
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }
    });
    Ok(SurfaceSubscription {
        snapshot,
        events: receiver_stream(rx),
    })
}

async fn subscribe_board() -> Result<SurfaceSubscription, String> {
    let sender = crate::db::cdc::ticket_sender();
    let mut rx = sender.subscribe();
    let tickets = board_store()
        .list_all_tickets(None, None)
        .await
        .map_err(|e| format!("{e:#}"))?;
    let snapshot = SurfaceSnapshot::Board(BoardSnapshot { tickets });

    let (tx, out) = tokio::sync::mpsc::channel::<SurfaceEvent>(256);
    tokio::spawn(async move {
        loop {
            let event = tokio::select! {
                () = tx.closed() => break,
                event = rx.recv() => event,
            };
            match event {
                Ok(event) => {
                    let Some(ticket_id) = event.ticket_id().map(str::to_string) else {
                        continue;
                    };
                    let removed = match event.change_type {
                        crate::db::cdc::ChangeType::Delete => true,
                        _ => {
                            event
                                .after
                                .as_ref()
                                .and_then(|row| row.get("is_archived"))
                                .and_then(crate::db::cdc::CdcValue::as_integer)
                                == Some(1)
                        }
                    };
                    let next = if removed {
                        SurfaceEvent::TicketDeleted { ticket_id }
                    } else {
                        match board_store()
                            .get_tickets_by_ids(std::slice::from_ref(&ticket_id))
                            .await
                        {
                            Ok(mut rows) => match rows.pop() {
                                Some(ticket) if ticket.is_archived => {
                                    SurfaceEvent::TicketDeleted { ticket_id }
                                }
                                Some(ticket) => SurfaceEvent::TicketUpserted { ticket },
                                None => SurfaceEvent::TicketDeleted { ticket_id },
                            },
                            Err(_) => SurfaceEvent::BoardResync,
                        }
                    };
                    if tx.send(next).await.is_err() {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    if tx.send(SurfaceEvent::BoardResync).await.is_err() {
                        break;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });
    Ok(SurfaceSubscription {
        snapshot,
        events: receiver_stream(out),
    })
}

fn receiver_stream(rx: tokio::sync::mpsc::Receiver<SurfaceEvent>) -> SurfaceEventStream {
    Box::pin(futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|event| (event, rx))
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surface::request::{Identity, SurfaceOp, SurfaceRequest};
    use crate::surface::types::ChatSendPart;
    use crate::surface::types::MediaKind;
    use crate::surface::types::MediaUpload;

    async fn call(op: SurfaceOp) -> Result<SurfaceResponse, String> {
        handle(SurfaceRequest {
            identity: Identity::admin(),
            op,
        })
        .await
    }

    async fn call_as(account: &str, op: SurfaceOp) -> Result<SurfaceResponse, String> {
        handle(SurfaceRequest {
            identity: Identity {
                account: account.to_string(),
            },
            op,
        })
        .await
    }

    /// One text-and-media part with no reply context.
    fn text_send(text: &str, media: Vec<MediaRef>) -> ChatSendRequest {
        ChatSendRequest {
            parts: vec![ChatSendPart {
                text: text.to_string(),
                media,
                ..ChatSendPart::default()
            }],
            ..ChatSendRequest::default()
        }
    }

    #[tokio::test]
    async fn media_upload_and_fetch_round_trip() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let upload = MediaUpload {
            kind: MediaKind::File,
            name: "note.txt".to_string(),
            mime: Some("text/plain".to_string()),
            bytes: b"hello".to_vec(),
        };
        let SurfaceResponse::MediaUpload(reference) =
            call(SurfaceOp::MediaUpload(upload)).await.expect("upload")
        else {
            panic!("upload response");
        };
        assert!(!reference.id.is_empty());
        assert_eq!(reference.name, "note.txt");
        assert_eq!(reference.size, 5);
        let SurfaceResponse::MediaFetch(fetched) = call(SurfaceOp::MediaFetch {
            media_id: reference.id.clone(),
        })
        .await
        .expect("fetch") else {
            panic!("fetch response");
        };
        assert_eq!(fetched.bytes, b"hello");
        assert_eq!(fetched.media.id, reference.id);
        assert!(
            call(SurfaceOp::MediaFetch {
                media_id: "m-missing".to_string(),
            })
            .await
            .is_err()
        );
    }

    async fn upload_ref(kind: MediaKind, name: &str, bytes: &[u8]) -> MediaRef {
        let SurfaceResponse::MediaUpload(reference) = call(SurfaceOp::MediaUpload(MediaUpload {
            kind,
            name: name.to_string(),
            mime: None,
            bytes: bytes.to_vec(),
        }))
        .await
        .expect("upload") else {
            panic!("upload response");
        };
        reference
    }

    #[tokio::test]
    async fn voice_failure_still_delivers_the_recording_and_notifies() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let voice = upload_ref(MediaKind::Voice, "voice.wav", b"not audio").await;
        let attachment = upload_ref(MediaKind::File, "note.txt", b"hello").await;
        let outcome = call(SurfaceOp::ChatSend(text_send(
            "look",
            vec![voice.clone(), attachment.clone()],
        )))
        .await
        .expect("send");
        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted {
            message, notices, ..
        }) = outcome
        else {
            panic!("the message still arrives with the recording");
        };
        assert!(!notices.is_empty(), "the failure notice is delivered");
        let voice_ref = message
            .parts
            .iter()
            .flat_map(|part| part.media.iter())
            .find(|media| media.kind == MediaKind::Voice)
            .unwrap_or_else(|| {
                panic!(
                    "the voice reference stays in the message: {}",
                    message.plain_text()
                )
            });
        let (_, saved_path) = media::resolve(&voice_ref.id)
            .await
            .expect("the saved recording");
        assert!(
            saved_path
                .components()
                .any(|component| component.as_os_str() == crate::users::VOICE_MESSAGES_DIR),
            "the recording is saved in voice-messages: {}",
            saved_path.display()
        );
        assert!(
            media::resolve(&attachment.id).await.is_err(),
            "the attachment upload is consumed on acceptance"
        );
        assert!(
            media::resolve(&voice.id).await.is_err(),
            "the recording upload is consumed after saving"
        );
    }

    #[tokio::test]
    async fn message_parts_carry_media_references_not_paths() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let dir = crate::util::test::test_root().join(format!("parts_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("report.txt");
        std::fs::write(&file, b"report body").unwrap();
        let text = format!("see [FILE:{}] please", file.display());
        let parts = parts::parts_of(
            &text,
            chat_media_rule(crate::users::ADMIN_USER_NAME, std::slice::from_ref(&dir)),
        )
        .await;
        assert_eq!(parts.len(), 1);
        assert!(parts[0].text.contains("see") && parts[0].text.contains("please"));
        assert!(
            !parts[0].text.contains(&file.to_string_lossy().to_string()),
            "no path in text: {}",
            parts[0].text
        );
        assert_eq!(parts[0].media.len(), 1);
        assert_eq!(parts[0].media[0].kind, MediaKind::File);
        assert_eq!(parts[0].media[0].name, "report.txt");
        assert!(parts[0].media[0].is_head());
        let fetched = media::fetch(&parts[0].media[0].id).await.expect("fetch");
        assert_eq!(fetched.bytes, b"report body");
    }

    #[tokio::test]
    async fn message_parts_follow_the_marker_rule_for_guests_and_the_admin() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = crate::util::test::test_root().join(format!("root_{}", crate::generate_id()));
        let outside =
            crate::util::test::test_root().join(format!("secret_{}", crate::generate_id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&outside, b"secret").unwrap();
        let traversal = root.join("../").join(
            outside
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .unwrap(),
        );
        let text = format!(
            "[FILE:{}] [FILE:{}]",
            outside.display(),
            traversal.display()
        );
        let guest = "surface_guest_probe";
        let parts =
            parts::parts_of(&text, chat_media_rule(guest, std::slice::from_ref(&root))).await;
        assert_eq!(parts.len(), 1);
        assert!(parts[0].media.is_empty(), "no outside path is registered");
        assert!(
            !parts[0]
                .text
                .contains(&outside.to_string_lossy().to_string()),
            "no path in text: {}",
            parts[0].text
        );
        assert!(
            parts[0].text.contains("Could not send")
                && parts[0].text.contains("it is outside your workspace."),
            "the refusal is displayed: {}",
            parts[0].text
        );

        let admin = parts::parts_of(
            &text,
            chat_media_rule(crate::users::ADMIN_USER_NAME, std::slice::from_ref(&root)),
        )
        .await;
        assert!(
            !admin[0].media.is_empty(),
            "the admin takes either readable file"
        );
        assert!(
            !admin[0].text.contains("Could not send"),
            "{}",
            admin[0].text
        );
    }

    #[tokio::test]
    async fn local_marker_uploads_follow_the_shared_rule() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let dir =
            crate::util::test::test_root().join(format!("cli_uploads_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.txt");
        std::fs::write(&file, b"hi").unwrap();
        let roots = vec![dir.clone()];
        let rule = crate::channels::marker_rule::MarkerRule::strict(true, &roots);
        let text = format!(
            "look [FILE:{}] [VIDEO:https://example.com/c.mp4] [FILE:prose] `[FILE:{}]`",
            file.display(),
            file.display()
        );
        let (stripped, uploads) = resolve_local_marker_uploads(&text, &rule)
            .await
            .expect("resolve");
        assert_eq!(uploads.len(), 1);
        assert_eq!(uploads[0].name, "a.txt");
        assert_eq!(uploads[0].kind, MediaKind::File);
        assert_eq!(
            stripped
                .matches(&file.to_string_lossy().to_string())
                .count(),
            1,
            "only the copy inside inline code stays: {stripped}"
        );
        assert!(
            stripped.contains("[VIDEO:https://example.com/c.mp4]"),
            "{stripped}"
        );
        assert!(stripped.contains("[FILE:prose]"), "{stripped}");
        assert!(stripped.contains("`[FILE:"), "{stripped}");
        let fetched = media::fetch(&uploads[0].id).await.expect("fetch");
        assert_eq!(fetched.bytes, b"hi");

        let missing = resolve_local_marker_uploads("[IMAGE:/no/such/file.png]", &rule)
            .await
            .expect_err("missing file");
        assert!(
            format!("{missing:#}").contains("file not found"),
            "{missing:#}"
        );
        let address = resolve_local_marker_uploads("[FILE:https://example.com/a.txt]", &rule)
            .await
            .expect_err("an address is not a local file");
        assert!(
            format!("{address:#}").contains("an address is not a local file"),
            "{address:#}"
        );
        let inline = resolve_local_marker_uploads("[AUDIO:data:audio/mpeg;base64,AAAA]", &rule)
            .await
            .expect_err("an inline payload is refused for a non-image kind");
        assert!(
            format!("{inline:#}").contains("inline payload"),
            "{inline:#}"
        );

        // An explicit path must name the file it means: a misspelled directory is not repaired.
        let uploads_dir = dir.join("uploads");
        std::fs::create_dir(&uploads_dir).unwrap();
        std::fs::write(uploads_dir.join("note.txt"), b"hi").unwrap();
        let misspelled = dir.join("upload").join("note.txt");
        let error =
            resolve_local_marker_uploads(&format!("[FILE:{}]", misspelled.display()), &rule)
                .await
                .expect_err("a misspelled path is not repaired");
        assert!(format!("{error:#}").contains("file not found"), "{error:#}");

        // An over-cap file is refused from metadata before any read, and the already-staged
        // uploads of the same message are discarded.
        let count_media = || async {
            crate::session::store()
                .conn
                .query_map_strict("SELECT COUNT(*) FROM media_objects", (), |row| {
                    row.get::<i64>(0)
                })
                .await
                .expect("count media objects")
                .into_iter()
                .next()
                .unwrap_or_default()
        };
        let before = count_media().await;
        let big = dir.join("big.bin");
        std::fs::File::create(&big)
            .unwrap()
            .set_len(crate::util::FILE_MAX_BYTES + 1)
            .unwrap();
        let error = resolve_local_marker_uploads(
            &format!("[FILE:{}] [FILE:{}]", file.display(), big.display()),
            &rule,
        )
        .await
        .expect_err("an over-cap file is refused");
        assert!(format!("{error:#}").contains("too large"), "{error:#}");
        assert_eq!(
            count_media().await,
            before,
            "the earlier upload is discarded"
        );
    }

    #[tokio::test]
    async fn a_failed_local_marker_send_discards_its_staged_uploads() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let dir = crate::util::test::test_root()
            .join(format!("cli_send_rollback_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.txt");
        std::fs::write(&file, b"hi").unwrap();
        let count_media = || async {
            crate::session::store()
                .conn
                .query_map_strict("SELECT COUNT(*) FROM media_objects", (), |row| {
                    row.get::<i64>(0)
                })
                .await
                .expect("count media objects")
                .into_iter()
                .next()
                .unwrap_or_default()
        };
        let before = count_media().await;
        let request = ChatSendRequest {
            parts: vec![
                ChatSendPart {
                    text: format!("[FILE:{}]", file.display()),
                    ..ChatSendPart::default()
                },
                ChatSendPart {
                    text: "[FILE:https://example.com/a.txt]".to_string(),
                    ..ChatSendPart::default()
                },
            ],
            resolve_local_markers: true,
            ..ChatSendRequest::default()
        };
        let error = call(SurfaceOp::ChatSend(request))
            .await
            .expect_err("the later refused marker fails the send");
        assert!(error.contains("an address is not a local file"), "{error}");
        assert_eq!(
            count_media().await,
            before,
            "the earlier part's staged upload is discarded"
        );
    }

    #[tokio::test]
    async fn a_guest_cli_send_resolves_files_in_its_own_task_workspace_only() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let guest = format!("cli_guest_{}", crate::generate_id());
        crate::users::store()
            .add_user(&guest)
            .await
            .expect("add guest");
        let ws_path =
            crate::util::test::test_root().join(format!("cli_task_{}", crate::generate_id()));
        let ws_name = format!("cli_task_ws_{}", crate::generate_id());
        std::fs::create_dir_all(&ws_path).unwrap();
        let _ws =
            crate::util::test::create_test_workspace(ws_path.to_string_lossy().as_ref(), &ws_name)
                .await;
        let file = ws_path.join("report.txt");
        std::fs::write(&file, b"report").unwrap();
        let assistant = crate::db::write_tx(&crate::session::store().conn, |tx| {
            let guest = guest.clone();
            Box::pin(
                async move { crate::agent_messages::assistant_conversation_tx(tx, &guest).await },
            )
        })
        .await
        .expect("assistant conversation");
        crate::agent_messages::send(
            crate::agent_messages::NewMessage::new(
                assistant.id.clone(),
                crate::agent_messages::user_sender(&guest),
                "task",
            )
            .request(true)
            .terminal()
            .workspace(&ws_name)
            .account(&guest)
            .channel("chat_api"),
        )
        .await
        .expect("task row");

        let send = |text: String| ChatSendRequest {
            parts: vec![ChatSendPart {
                text,
                ..ChatSendPart::default()
            }],
            resolve_local_markers: true,
            ..ChatSendRequest::default()
        };
        let outcome = call_as(
            &guest,
            SurfaceOp::ChatSend(send(format!("[FILE:{}]", file.display()))),
        )
        .await
        .expect("guest send");
        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { message, .. }) = outcome else {
            panic!("the guest send is accepted");
        };
        assert!(
            message
                .parts
                .iter()
                .flat_map(|part| part.media.iter())
                .any(|media| media.name == "report.txt"),
            "the file in the guest's own task workspace is attached: {}",
            message.plain_text()
        );

        let outside =
            crate::util::test::test_root().join(format!("cli_outside_{}", crate::generate_id()));
        std::fs::write(&outside, b"secret").unwrap();
        let error = call_as(
            &guest,
            SurfaceOp::ChatSend(send(format!("[FILE:{}]", outside.display()))),
        )
        .await
        .expect_err("outside the guest's workspaces");
        assert!(error.contains("outside your workspace"), "{error}");
    }

    #[tokio::test]
    async fn message_parts_resolve_relayed_managed_workspace_files() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let path = crate::util::test::test_root().join(format!("relayed_{}", crate::generate_id()));
        std::fs::create_dir_all(&path).unwrap();
        let file = path.join("report.txt");
        std::fs::write(&file, b"report").unwrap();
        let name = format!("relayed_ws_{}", crate::generate_id());
        crate::util::test::create_test_workspace(path.to_string_lossy().as_ref(), &name).await;
        let roots = chat_media_roots(crate::users::ADMIN_USER_NAME)
            .await
            .expect("roots");
        for text in [
            format!("[FILE:{}]", file.display()),
            "[FILE:report.txt]".to_string(),
        ] {
            let parts = parts::parts_of(
                &text,
                chat_media_rule(crate::users::ADMIN_USER_NAME, &roots),
            )
            .await;
            assert_eq!(parts[0].media.len(), 1, "{text}");
            assert_eq!(parts[0].media[0].name, "report.txt");
            assert!(parts[0].media[0].is_head());
        }
    }

    #[tokio::test]
    async fn chat_send_with_uploaded_media_is_one_command_and_idempotent() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let upload = MediaUpload {
            kind: MediaKind::File,
            name: "note.txt".to_string(),
            mime: None,
            bytes: b"hello".to_vec(),
        };
        let SurfaceResponse::MediaUpload(media) =
            call(SurfaceOp::MediaUpload(upload)).await.unwrap()
        else {
            panic!("upload");
        };
        let send = || {
            SurfaceOp::ChatSend(ChatSendRequest {
                parts: vec![ChatSendPart {
                    text: "here you go".to_string(),
                    media: vec![media.clone()],
                    ..ChatSendPart::default()
                }],
                reply_to: None,
                idempotency_key: Some("key-1".to_string()),
                channel: Some("gui".to_string()),
                correlation: Some("corr-1".to_string()),
                ..ChatSendRequest::default()
            })
        };
        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted {
            message,
            correlation,
            duplicate,
            resync,
            notices: _,
        }) = call(send()).await.expect("send")
        else {
            panic!("accepted");
        };
        assert!(!duplicate);
        assert!(!resync);
        assert_eq!(correlation.as_deref(), Some("corr-1"));
        assert_eq!(message.direction, crate::ChatDirection::User);
        assert!(
            message
                .parts
                .iter()
                .any(|part| part.text.contains("here you go"))
        );
        let refs: Vec<&MediaRef> = message.parts.iter().flat_map(|p| p.media.iter()).collect();
        assert_eq!(refs.len(), 1, "the attachment is a media reference");
        assert_eq!(refs[0].name, "note.txt");
        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted {
            message: again,
            duplicate,
            ..
        }) = call(send()).await.expect("repeat")
        else {
            panic!("accepted repeat");
        };
        assert!(duplicate);
        assert_eq!(again.id, message.id);
        let SurfaceResponse::MediaUpload(fresh) = call(SurfaceOp::MediaUpload(MediaUpload {
            kind: MediaKind::File,
            name: "fresh.txt".to_string(),
            mime: None,
            bytes: b"fresh".to_vec(),
        }))
        .await
        .expect("fresh upload") else {
            panic!("upload");
        };
        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { duplicate, .. }) =
            call(SurfaceOp::ChatSend(ChatSendRequest {
                parts: vec![ChatSendPart {
                    text: "here you go".to_string(),
                    media: vec![fresh.clone()],
                    ..ChatSendPart::default()
                }],
                idempotency_key: Some("key-1".to_string()),
                channel: Some("gui".to_string()),
                ..ChatSendRequest::default()
            }))
            .await
            .expect("duplicate with fresh media")
        else {
            panic!("accepted duplicate");
        };
        assert!(duplicate);
        assert!(
            media::resolve(&fresh.id).await.is_err(),
            "a duplicate send discards the fresh upload it arrived with"
        );
        let SurfaceResponse::ChatHistory { messages } = call(SurfaceOp::ChatHistory {
            query: ChatHistoryQuery::default(),
        })
        .await
        .expect("history") else {
            panic!("history");
        };
        assert!(messages.iter().any(|m| m.id == message.id));
        assert!(
            !message.plain_text().contains('/'),
            "plain text carries labels, not paths: {}",
            message.plain_text()
        );
    }

    #[tokio::test]
    async fn failed_surface_send_keeps_upload_and_copy_for_retry() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = format!("retry-{}.txt", crate::generate_id());
        let SurfaceResponse::MediaUpload(media) = call(SurfaceOp::MediaUpload(MediaUpload {
            kind: MediaKind::File,
            name: name.clone(),
            mime: None,
            bytes: b"hello".to_vec(),
        }))
        .await
        .expect("upload") else {
            panic!("upload");
        };
        let key = format!("retry-{}", crate::generate_id());
        let send = || {
            SurfaceOp::ChatSend(ChatSendRequest {
                parts: vec![ChatSendPart {
                    text: "retry me".to_string(),
                    media: vec![media.clone()],
                    ..ChatSendPart::default()
                }],
                idempotency_key: Some(key.clone()),
                channel: Some("gui".to_string()),
                ..ChatSendRequest::default()
            })
        };
        crate::util::test::fail_next_store_ops("chat_send", 1);
        assert!(call(send()).await.is_err(), "the first send fails");
        let (_, path) = media::resolve(&media.id)
            .await
            .expect("the upload stays usable");
        assert!(path.exists(), "the staged upload survives a failed send");
        let uploads = crate::users::resolve_workspace_for_user_name(crate::users::ADMIN_USER_NAME)
            .as_path()
            .join(crate::users::UPLOADS_DIR);
        let copy_prefix = name.trim_end_matches(".txt");
        let copy_kept = std::fs::read_dir(&uploads).is_ok_and(|entries| {
            entries
                .filter_map(Result::ok)
                .any(|entry| entry.file_name().to_string_lossy().starts_with(copy_prefix))
        });
        assert!(copy_kept, "the enrichment copy survives a failed send");

        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { duplicate, .. }) =
            call(send()).await.expect("the retry is accepted")
        else {
            panic!("accepted");
        };
        assert!(!duplicate);
        assert!(
            media::resolve(&media.id).await.is_err(),
            "acceptance consumes the upload"
        );
    }

    #[tokio::test]
    async fn ticket_comment_is_admin_authored_and_cancel_moves_the_ticket() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let path =
            crate::util::test::test_root().join(format!("surface_ws_{}", crate::generate_id()));
        let name = format!("surface_ws_{}", crate::generate_id());
        let ws =
            crate::util::test::create_test_workspace(path.to_string_lossy().as_ref(), &name).await;
        let board = board_store();
        let id =
            crate::util::test::make_ticket(board, &ws, "Surface ticket", TicketPhase::Queued).await;
        call(SurfaceOp::TicketComment {
            ticket_id: id.clone(),
            content: "note".to_string(),
            managed_only: false,
        })
        .await
        .expect("comment");
        let ticket = board.get_ticket(&id).await.unwrap().unwrap();
        assert_eq!(ticket.comments.last().unwrap().role, "user:admin");
        let SurfaceResponse::BoardList { tickets } = call(SurfaceOp::BoardList {
            filter: BoardFilter::default(),
        })
        .await
        .unwrap() else {
            panic!("list");
        };
        assert!(tickets.iter().any(|ticket| ticket.id == id));
        call(SurfaceOp::TicketCancel {
            ticket_id: id.clone(),
        })
        .await
        .expect("cancel");
        let ticket = board.get_ticket(&id).await.unwrap().unwrap();
        assert_eq!(ticket.phase, TicketPhase::Cancelled);
        assert_eq!(ticket.last_transition_actor, "user");
        let SurfaceResponse::BoardGet { ticket: fetched } = call(SurfaceOp::BoardGet {
            ticket_id: id.clone(),
            managed_only: false,
        })
        .await
        .unwrap() else {
            panic!("get");
        };
        assert!(fetched.is_some());
    }

    async fn next_event(stream: &mut SurfaceEventStream) -> SurfaceEvent {
        use futures_util::StreamExt as _;
        tokio::time::timeout(std::time::Duration::from_secs(5), stream.next())
            .await
            .expect("a surface event arrives")
            .expect("the surface stream is open")
    }

    #[tokio::test]
    async fn chat_subscription_delivers_snapshot_then_events_and_resyncs_on_lag() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _ = crate::CHAT_BROADCAST.get_or_init(|| tokio::sync::broadcast::channel(256).0);
        crate::runtime_events::init_runtime_event_tx();
        let SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { message: sent, .. }) =
            call(SurfaceOp::ChatSend(ChatSendRequest {
                parts: vec![ChatSendPart {
                    text: "snapshot hello".to_string(),
                    ..ChatSendPart::default()
                }],
                reply_to: None,
                idempotency_key: None,
                channel: Some("gui".to_string()),
                correlation: None,
                ..ChatSendRequest::default()
            }))
            .await
            .expect("send")
        else {
            panic!("accepted");
        };
        let mut subscription = subscribe(SubscriptionRequest {
            identity: Identity::admin(),
            topic: SubscriptionTopic::Chat,
        })
        .await
        .expect("chat subscription");
        let snapshot = subscription.snapshot;
        let SurfaceSnapshot::Chat(snapshot) = snapshot else {
            panic!("chat snapshot");
        };
        assert!(snapshot.messages.iter().any(|m| m.id == sent.id));

        let user = Identity::admin().account;
        let workspace = crate::users::personal_workspace_name(&user);
        crate::CHAT_BROADCAST
            .get()
            .unwrap()
            .send(crate::ChatEvent::Message {
                message_id: 424_242,
                user_name: user.clone(),
                content: "live hello".to_string(),
                direction: crate::ChatDirection::User,
                timestamp: "2026-01-01T00:00:00+00:00".to_string(),
                channel: "gui".to_string(),
                status: "queued".to_string(),
                role: None,
                workspace: workspace.clone(),
                correlation: Some("corr-live".to_string()),
                reply_to: None,
            })
            .unwrap();
        match next_event(&mut subscription.events).await {
            SurfaceEvent::ChatMessage {
                message,
                correlation,
            } => {
                assert_eq!(message.id, 424_242);
                assert_eq!(correlation.as_deref(), Some("corr-live"));
                assert_eq!(message.status, "queued");
                assert!(message.plain_text().contains("live hello"));
            }
            other => panic!("expected a chat message event, got {other:?}"),
        }

        crate::CHAT_BROADCAST
            .get()
            .unwrap()
            .send(crate::ChatEvent::MessageStatus {
                message_id: 424_242,
                user_name: user.clone(),
                status: "failed".to_string(),
                workspace: workspace.clone(),
            })
            .unwrap();
        match next_event(&mut subscription.events).await {
            SurfaceEvent::ChatMessageStatus { message_id, status } => {
                assert_eq!(message_id, 424_242);
                assert_eq!(status, "failed");
            }
            other => panic!("expected a chat status event, got {other:?}"),
        }

        crate::CHAT_BROADCAST
            .get()
            .unwrap()
            .send(crate::ChatEvent::Typing {
                user_name: user.clone(),
                is_typing: true,
                workspace: workspace.clone(),
            })
            .unwrap();
        assert!(matches!(
            next_event(&mut subscription.events).await,
            SurfaceEvent::ChatTyping { typing: true }
        ));

        let guard = crate::channels::TranscribingGuard::begin();
        match next_event(&mut subscription.events).await {
            SurfaceEvent::VoiceStatus { availability } => assert!(availability.transcribing),
            other => panic!("expected a voice status event, got {other:?}"),
        }
        drop(guard);
        match next_event(&mut subscription.events).await {
            SurfaceEvent::VoiceStatus { availability } => assert!(!availability.transcribing),
            other => panic!("expected a voice status event, got {other:?}"),
        }

        for _ in 0..600 {
            let _ = crate::CHAT_BROADCAST
                .get()
                .unwrap()
                .send(crate::ChatEvent::Typing {
                    user_name: user.clone(),
                    is_typing: false,
                    workspace: workspace.clone(),
                });
        }
        let mut resynced = false;
        for _ in 0..1000 {
            if matches!(
                next_event(&mut subscription.events).await,
                SurfaceEvent::ChatResync
            ) {
                resynced = true;
                break;
            }
        }
        assert!(resynced, "a lagging chat stream emits a resync signal");
        drop(subscription.events);
        let _ = crate::CHAT_BROADCAST
            .get()
            .unwrap()
            .send(crate::ChatEvent::Typing {
                user_name: user,
                is_typing: false,
                workspace,
            });
    }

    #[tokio::test]
    async fn chat_events_carry_snapshot_thread_and_finished_metadata() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _ = crate::CHAT_BROADCAST.get_or_init(|| tokio::sync::broadcast::channel(256).0);
        crate::runtime_events::init_runtime_event_tx();
        let mut subscription = subscribe(SubscriptionRequest {
            identity: Identity::admin(),
            topic: SubscriptionTopic::Chat,
        })
        .await
        .expect("chat subscription");
        let root = match call(SurfaceOp::ChatSend(text_send("root", Vec::new())))
            .await
            .expect("send root")
        {
            SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { message, .. }) => message,
            other => panic!("expected an accepted send, got {other:?}"),
        };
        let message = next_chat_message(&mut subscription.events).await;
        assert_eq!(message.id, root.id);
        assert_eq!(message.thread, root.id);
        assert_eq!(message.finished_at, root.finished_at);

        let reply = match call(SurfaceOp::ChatSend(ChatSendRequest {
            reply_to: Some(root.id),
            ..text_send("reply", Vec::new())
        }))
        .await
        .expect("send reply")
        {
            SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { message, .. }) => message,
            other => panic!("expected an accepted send, got {other:?}"),
        };
        let message = next_chat_message(&mut subscription.events).await;
        assert_eq!(message.id, reply.id);
        assert_eq!(message.reply_to, Some(root.id));
        assert_eq!(
            message.thread, root.id,
            "the thread is the root, not the reply target"
        );

        let user = Identity::admin().account;
        crate::channels::post_notice(&user, "gui", "notice", Some(root.id)).await;
        let message = next_chat_message(&mut subscription.events).await;
        assert!(
            message.finished_at.is_some(),
            "a terminal row carries finished_at"
        );
        assert_eq!(message.thread, root.id);
    }

    async fn next_chat_message(stream: &mut SurfaceEventStream) -> ChatMessage {
        loop {
            match next_event(stream).await {
                SurfaceEvent::ChatMessage { message, .. } => return message,
                SurfaceEvent::ChatTyping { .. } => {}
                other => panic!("expected a chat message event, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn accepted_fallback_drops_consumed_media_and_uses_thread_root() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let _ = crate::CHAT_BROADCAST.get_or_init(|| tokio::sync::broadcast::channel(256).0);
        let root = match call(SurfaceOp::ChatSend(text_send("root", Vec::new())))
            .await
            .expect("send root")
        {
            SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { message, .. }) => message,
            other => panic!("expected an accepted send, got {other:?}"),
        };
        let child = match call(SurfaceOp::ChatSend(ChatSendRequest {
            reply_to: Some(root.id),
            ..text_send("child", Vec::new())
        }))
        .await
        .expect("send child")
        {
            SurfaceResponse::ChatSend(ChatSendOutcome::Accepted { message, .. }) => message,
            other => panic!("expected an accepted send, got {other:?}"),
        };
        let media = upload_ref(MediaKind::File, "gone.txt", b"gone").await;
        media::remove_row(&media.id).await;
        let (fallback, resync) = accepted_fallback(
            child.id,
            "child",
            std::slice::from_ref(&media),
            "gui",
            Some(root.id),
        )
        .await;
        assert!(!resync);
        assert_eq!(
            fallback.thread, root.id,
            "the thread is the root, not the reply target"
        );
        assert!(
            fallback.parts.iter().all(|part| part.media.is_empty()),
            "a consumed upload is not echoed as a media reference"
        );
    }

    #[tokio::test]
    async fn board_subscription_delivers_snapshot_upserts_deletes_and_resyncs_on_lag() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let path =
            crate::util::test::test_root().join(format!("surface_board_{}", crate::generate_id()));
        let name = format!("surface_board_{}", crate::generate_id());
        let ws =
            crate::util::test::create_test_workspace(path.to_string_lossy().as_ref(), &name).await;
        let board = board_store();
        let pre =
            crate::util::test::make_ticket(board, &ws, "pre-existing", TicketPhase::Queued).await;
        loop {
            let taken = crate::db::cdc::drain_once(&board.conn)
                .await
                .expect("drain backlog");
            if taken == 0 {
                break;
            }
        }
        let mut subscription = subscribe(SubscriptionRequest {
            identity: Identity::admin(),
            topic: SubscriptionTopic::Board,
        })
        .await
        .expect("board subscription");
        let snapshot = subscription.snapshot;
        let SurfaceSnapshot::Board(snapshot) = snapshot else {
            panic!("board snapshot");
        };
        assert!(snapshot.tickets.iter().any(|ticket| ticket.id == pre));

        let live =
            crate::util::test::make_ticket(board, &ws, "live ticket", TicketPhase::Queued).await;
        crate::db::cdc::drain_once(&board.conn)
            .await
            .expect("drain ticket insert");
        match next_event(&mut subscription.events).await {
            SurfaceEvent::TicketUpserted { ticket } => assert_eq!(ticket.id, live),
            other => panic!("expected a ticket upsert, got {other:?}"),
        }

        board.set_archived(&live).await.expect("archive");
        crate::db::cdc::drain_once(&board.conn)
            .await
            .expect("drain ticket archive");
        match next_event(&mut subscription.events).await {
            SurfaceEvent::TicketDeleted { ticket_id } => assert_eq!(ticket_id, live),
            other => panic!("expected a ticket delete, got {other:?}"),
        }

        let sender = crate::db::cdc::ticket_sender();
        for i in 0..3000 {
            let _ = sender.send(crate::db::cdc::ChangeEvent {
                table: "tickets".to_string(),
                change_id: i,
                change_time: 0,
                change_type: crate::db::cdc::ChangeType::Delete,
                pk: crate::db::cdc::Pk::Text(format!("lagging-{i}")),
                before: None,
                after: None,
            });
        }
        let mut resynced = false;
        for _ in 0..4000 {
            if matches!(
                next_event(&mut subscription.events).await,
                SurfaceEvent::BoardResync
            ) {
                resynced = true;
                break;
            }
        }
        assert!(resynced, "a lagging board stream emits a resync signal");
        drop(subscription.events);
        let _ = sender.send(crate::db::cdc::ChangeEvent {
            table: "tickets".to_string(),
            change_id: 0,
            change_time: 0,
            change_type: crate::db::cdc::ChangeType::Delete,
            pk: crate::db::cdc::Pk::Text("wake".to_string()),
            before: None,
            after: None,
        });
    }

    #[tokio::test]
    async fn active_agents_subscription_delivers_snapshot_and_live_changes() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        crate::runtime_events::init_runtime_event_tx();
        let (_dir, ws) = crate::util::test::temp_workspace(&[]);
        let subscription = subscribe(SubscriptionRequest {
            identity: Identity::admin(),
            topic: SubscriptionTopic::ActiveAgents,
        })
        .await
        .expect("active-agents subscription");
        let snapshot = subscription
            .snapshot
            .into_active_agents()
            .expect("active-agents snapshot");
        let branch = crate::targets::resolve(&crate::targets::Target::Branch {
            branch: "live-refresh".to_string(),
            workspace: ws.name.clone(),
            account: crate::users::ADMIN_USER_NAME.to_string(),
            generated: false,
        })
        .await
        .expect("branch conversation");
        assert!(
            snapshot
                .agents
                .iter()
                .all(|agent| agent.agent_id != branch.id),
            "the agent is not in the snapshot before it starts"
        );
        let mut events = subscription.events;
        let _run = crate::util::test::RunningAgent::register(
            &branch.id,
            crate::Role::Worker,
            &ws,
            crate::work_unit::WorkUnit::Branch {
                id: branch.id.clone(),
                label: branch.name.clone(),
            },
        );
        let event = next_event(&mut events).await;
        let SurfaceEvent::ActiveAgents { agents } = event else {
            panic!("expected an active-agents event, got {event:?}");
        };
        let agent = agents
            .iter()
            .find(|agent| agent.agent_id == branch.id)
            .unwrap_or_else(|| panic!("the started agent is listed: {agents:?}"));
        assert_eq!(agent.role_token, "worker");
        assert_eq!(agent.branch.as_deref(), Some("live-refresh"));
    }

    #[tokio::test]
    async fn ticket_transition_archive_and_commit_surfaces_succeed() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, repo) = crate::util::test::init_temp_repo();
        let ws_name = format!("surface_commit_{}", crate::generate_id());
        let ws =
            crate::util::test::create_test_workspace(repo.to_string_lossy().as_ref(), &ws_name)
                .await;
        std::fs::write(repo.join("main.rs"), b"fn main() {}\n").unwrap();
        crate::git::commands::run_git_command(&repo, &["add", "-A"])
            .await
            .expect("add");
        crate::git::commands::run_git_command(
            &repo,
            &[
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@test.com",
                "commit",
                "-q",
                "--amend",
                "--no-edit",
            ],
        )
        .await
        .expect("amend");
        let board = board_store();
        let id =
            crate::util::test::make_ticket(board, &ws, "commit ticket", TicketPhase::Queued).await;
        let hash = crate::git::commands::run_git_command(&repo, &["rev-parse", "HEAD"])
            .await
            .expect("rev-parse")
            .trim()
            .to_string();
        board
            .set_commit_info(&id, &hash, 3, 0)
            .await
            .expect("commit info");

        call(SurfaceOp::TicketTransition {
            ticket_id: id.clone(),
            phase: TicketPhase::Planning,
        })
        .await
        .expect("transition");
        let ticket = board.get_ticket(&id).await.unwrap().unwrap();
        assert_eq!(ticket.phase, TicketPhase::Planning);
        assert_eq!(ticket.last_transition_actor, "user");

        let SurfaceResponse::CommitStats(stats) = call(SurfaceOp::CommitStats {
            ticket_id: id.clone(),
        })
        .await
        .expect("stats") else {
            panic!("stats");
        };
        assert!(stats.files.iter().any(|file| file.path == "test.txt"));

        let SurfaceResponse::CommitDiff(diff) = call(SurfaceOp::CommitDiff {
            workspace: ws_name.clone(),
            commit_hash: hash,
        })
        .await
        .expect("diff") else {
            panic!("diff");
        };
        assert_eq!(diff.message.as_deref(), Some("Initial commit"));
        let rust_file = diff
            .files
            .iter()
            .find(|file| file.diff.path == "main.rs")
            .expect("rust file");
        assert!(
            rust_file
                .new_content
                .as_deref()
                .is_some_and(|content| content.contains("fn main"))
        );
        assert!(rust_file.old_content.is_none());
        let plain_file = diff
            .files
            .iter()
            .find(|file| file.diff.path == "test.txt")
            .expect("plain file");
        assert!(
            plain_file.new_content.is_none(),
            "a file the client cannot highlight is not read"
        );

        call(SurfaceOp::TicketCancel {
            ticket_id: id.clone(),
        })
        .await
        .expect("cancel");
        call(SurfaceOp::TicketArchive {
            ticket_id: id.clone(),
        })
        .await
        .expect("archive");
        assert!(board.get_ticket(&id).await.unwrap().unwrap().is_archived);

        let done =
            crate::util::test::make_ticket(board, &ws, "done ticket", TicketPhase::Done).await;
        let cancelled =
            crate::util::test::make_ticket(board, &ws, "cancelled ticket", TicketPhase::Cancelled)
                .await;
        let SurfaceResponse::TicketArchiveAllCompleted { count } =
            call(SurfaceOp::TicketArchiveAllCompleted { workspace: None })
                .await
                .expect("archive all")
        else {
            panic!("archive all");
        };
        assert!(count >= 2);
        assert!(board.get_ticket(&done).await.unwrap().unwrap().is_archived);
        assert!(
            board
                .get_ticket(&cancelled)
                .await
                .unwrap()
                .unwrap()
                .is_archived
        );
    }

    #[tokio::test]
    async fn commit_diff_does_not_read_binary_file_contents() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let (_dir, repo) = crate::util::test::init_temp_repo();
        std::fs::write(repo.join("blob.rs"), [0u8, 1, 2, 3, 0, 255]).unwrap();
        crate::git::commands::run_git_command(&repo, &["add", "-A"])
            .await
            .expect("add");
        crate::git::commands::run_git_command(
            &repo,
            &[
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@test.com",
                "commit",
                "-q",
                "-m",
                "binary",
            ],
        )
        .await
        .expect("commit");
        let hash = crate::git::commands::run_git_command(&repo, &["rev-parse", "HEAD"])
            .await
            .expect("rev-parse")
            .trim()
            .to_string();
        let ws_name = format!("surface_binary_{}", crate::generate_id());
        crate::util::test::create_test_workspace(repo.to_string_lossy().as_ref(), &ws_name).await;
        let SurfaceResponse::CommitDiff(diff) = call(SurfaceOp::CommitDiff {
            workspace: ws_name,
            commit_hash: hash,
        })
        .await
        .expect("diff") else {
            panic!("diff");
        };
        let binary = diff
            .files
            .iter()
            .find(|file| file.diff.path == "blob.rs")
            .expect("binary file");
        assert!(binary.old_content.is_none());
        assert!(binary.new_content.is_none());
    }

    #[tokio::test]
    async fn media_fetch_refuses_an_oversized_file() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let dir =
            crate::util::test::test_root().join(format!("surface_big_{}", crate::generate_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("huge.bin");
        let handle = std::fs::File::create(&file).unwrap();
        handle
            .set_len(crate::util::FILE_MAX_BYTES + 1)
            .expect("sparse file");
        drop(handle);
        let reference = media::register_file(&file, MediaKind::File, None, None)
            .await
            .expect("register");
        assert!(
            call(SurfaceOp::MediaFetch {
                media_id: reference.id,
            })
            .await
            .is_err()
        );
    }

    #[tokio::test]
    async fn a_refused_send_keeps_the_uploads_it_resolved() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let attachment = upload_ref(MediaKind::File, "note.txt", b"hello").await;
        let missing = MediaRef {
            id: "m-missing".to_string(),
            kind: MediaKind::File,
            name: "gone.txt".to_string(),
            mime: None,
            size: 0,
            modified: 0,
            source: crate::surface::MediaSource::Head,
        };
        let error = call(SurfaceOp::ChatSend(text_send(
            "look",
            vec![attachment.clone(), missing],
        )))
        .await
        .expect_err("the send is refused");
        assert!(error.contains("no media with id"), "{error}");
        assert!(
            media::resolve(&attachment.id).await.is_ok(),
            "a partial prepare failure keeps the fine attachment for a retry"
        );
    }

    #[tokio::test]
    async fn media_discard_removes_an_unsent_upload() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let upload = upload_ref(MediaKind::File, "note.txt", b"hello").await;
        call(SurfaceOp::MediaDiscard {
            media_ids: vec![upload.id.clone()],
        })
        .await
        .expect("discard");
        assert!(media::resolve(&upload.id).await.is_err());
    }

    #[tokio::test]
    async fn commit_diff_refuses_an_option_shaped_hash() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let error = call(SurfaceOp::CommitDiff {
            workspace: "any".to_string(),
            commit_hash: "-n".to_string(),
        })
        .await
        .expect_err("an option-shaped hash is refused");
        assert!(error.contains("invalid commit hash"), "{error}");
    }

    #[tokio::test]
    async fn command_operations_enforce_admin_workspace_filter_and_log_store() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let guest = "surface_cmd_guest";
        crate::users::store()
            .add_user(guest)
            .await
            .expect("guest account");

        for op in [
            SurfaceOp::BoardListing,
            SurfaceOp::TicketArchiveAllCompleted { workspace: None },
            SurfaceOp::LogErrors { limit: 3 },
            SurfaceOp::UpdateRequest { origin: None },
        ] {
            let response = call_as(guest, op).await.expect("typed refusal");
            assert!(
                matches!(response, SurfaceResponse::NotAdmin),
                "a non-admin gets the typed refusal: {response:?}"
            );
        }

        let path =
            crate::util::test::test_root().join(format!("surface_cmd_ws_{}", crate::generate_id()));
        let name = format!("surface_cmd_ws_{}", crate::generate_id());
        let ws =
            crate::util::test::create_test_workspace(path.to_string_lossy().as_ref(), &name).await;
        let board = board_store();
        let done = crate::util::test::make_ticket(board, &ws, "done", TicketPhase::Done).await;
        let cancelled =
            crate::util::test::make_ticket(board, &ws, "cancelled", TicketPhase::Cancelled).await;
        let other_path = crate::util::test::test_root()
            .join(format!("surface_cmd_other_{}", crate::generate_id()));
        let other_name = format!("surface_cmd_other_{}", crate::generate_id());
        let other_ws = crate::util::test::create_test_workspace(
            other_path.to_string_lossy().as_ref(),
            &other_name,
        )
        .await;
        let other_done =
            crate::util::test::make_ticket(board, &other_ws, "other done", TicketPhase::Done).await;

        let SurfaceResponse::TicketArchiveAllCompleted { count } =
            call(SurfaceOp::TicketArchiveAllCompleted {
                workspace: Some(ws.name.clone()),
            })
            .await
            .expect("archive workspace")
        else {
            panic!("archive workspace");
        };
        assert!(count >= 2);
        assert!(board.get_ticket(&done).await.unwrap().unwrap().is_archived);
        assert!(
            board
                .get_ticket(&cancelled)
                .await
                .unwrap()
                .unwrap()
                .is_archived
        );
        assert!(
            !board
                .get_ticket(&other_done)
                .await
                .unwrap()
                .unwrap()
                .is_archived,
            "another workspace's ticket stays"
        );
        call(SurfaceOp::TicketArchiveAllCompleted {
            workspace: Some("no_such_workspace".to_string()),
        })
        .await
        .expect_err("an unknown workspace is refused");

        let SurfaceResponse::BoardListing { entries } =
            call(SurfaceOp::BoardListing).await.expect("board listing")
        else {
            panic!("board listing");
        };
        assert!(entries.iter().any(|entry| entry.ticket.id == other_done));

        let error = call(SurfaceOp::LogErrors { limit: 3 })
            .await
            .expect_err("no log store open");
        assert_eq!(error, "the logs store is not open");

        let SurfaceResponse::ActiveAgents { agents } =
            call(SurfaceOp::ActiveAgents).await.expect("active agents")
        else {
            panic!("active agents");
        };
        assert!(agents.is_empty());
    }
}
