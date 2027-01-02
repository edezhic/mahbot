//! The `peers` tool and `mahbot peers` CLI share these operations: one implementation behind both
//! faces, against an instance's database and peer engine.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use mahbot_peers::identity::Fingerprint;
use mahbot_peers::peer::{MAX_BODY_BYTES, Machine, Recovery, Route};

use crate::channels::contract::{MediaMarkerKind, RefusedMarker};
use crate::channels::marker_rule::MarkerRule;
use crate::channels::markers::{self, UploadTooLarge};
use crate::db::Connection;
use crate::util::with_block_in_place;

use super::MESSAGING_RIGHT;
use super::attachments;
use super::engine::{self, ForgetGate, PeersEngine};
use super::forget::{self, ForgetOutcome};
use super::pairing;
use super::rights::{self, MessagingRightState};
use super::store::{self, PeerRow};

/// The error every operation gives when no peer listener exists in this process.
const LISTENER_NOT_RUNNING: &str = "peers unavailable: the peer listener is not running";

/// One instance's peer operations: its own store and its running listener, when there is one.
/// The tool, the CLI and tests share these operations.
pub(crate) struct Api {
    conn: Connection,
    engine: Option<Arc<PeersEngine>>,
}

impl Api {
    /// The running instance's operations.
    pub(crate) fn live() -> Self {
        Self {
            conn: store::store().conn.clone(),
            engine: engine::global(),
        }
    }

    #[cfg(test)]
    pub(crate) fn for_engine(engine: &Arc<PeersEngine>) -> Self {
        Self {
            conn: engine.conn.clone(),
            engine: Some(engine.clone()),
        }
    }

    fn require_engine(&self) -> Result<Arc<PeersEngine>> {
        self.engine
            .clone()
            .ok_or_else(|| anyhow!("{LISTENER_NOT_RUNNING}"))
    }

    /// Create (or show the active) pairing invitation; `fresh` replaces a used one.
    pub(crate) async fn invite(&self, fresh: bool) -> Result<String> {
        let engine = self.require_engine()?;
        pairing::invite(&engine, fresh).await
    }

    /// Accept another owner's invitation token.
    pub(crate) fn accept(&self, invitation: &str) -> Result<String> {
        let engine = self.require_engine()?;
        pairing::accept(&engine, invitation)
    }

    /// Confirm the pending pairing comparison — only after the owner's explicit "yes".
    pub(crate) fn confirm(&self, peer: Option<&str>) -> Result<String> {
        let engine = self.require_engine()?;
        pairing::confirm(&engine, peer)
    }

    /// Decline the pending pairing comparison.
    pub(crate) fn decline(&self, peer: Option<&str>) -> Result<String> {
        let engine = self.require_engine()?;
        pairing::decline(&engine, peer)
    }

    /// Clear a pairing attempt/failure lock.
    pub(crate) async fn unlock(&self, peer: Option<&str>) -> Result<String> {
        let engine = self.require_engine()?;
        pairing::unlock(&engine, peer).await
    }

    /// List paired peers: name, fingerprint, description, messaging and connection state, and a
    /// live connection's route.
    pub(crate) async fn list(&self) -> Result<String> {
        let peers = store::list_peers(&self.conn).await?;
        if peers.is_empty() {
            return Ok(
                "No paired peers yet. Create an invitation with `invite` and pass its token to \
                 the other owner, or `accept` a token they sent you."
                    .to_string(),
            );
        }
        let live = self.live_states().await;
        let mut lines = Vec::with_capacity(peers.len());
        for peer in &peers {
            let (state, messaging, route) = peer_list_state(peer, &live);
            let mut block = format!(
                "{} — {}\n  description: {}\n  rights: {MESSAGING_RIGHT}: {}\n  state: {state}",
                peer.display(),
                peer.fingerprint,
                peer.description_text(),
                if messaging { "on" } else { "off" }
            );
            if let Some(route) = route {
                let _ = write!(block, "\n  route: {route}");
            }
            lines.push(block);
        }
        Ok(lines.join("\n"))
    }

    /// Every paired peer's live state, or why the listener cannot report it.
    async fn live_states(&self) -> Result<HashMap<String, LivePeer>, String> {
        let Some(engine) = &self.engine else {
            return Err(LISTENER_NOT_RUNNING.to_string());
        };
        let machine = engine.ready_machine().map_err(|error| error.to_string())?;
        collect_live_states(machine)
            .await
            .map_err(|error| format!("live peer state unavailable: {error}"))
    }

    /// Set or change a peer's local name and free-text description.
    pub(crate) async fn describe(
        &self,
        peer: &str,
        name: Option<&str>,
        description: Option<&str>,
    ) -> Result<String> {
        if name.is_none() && description.is_none() {
            bail!("give a name or a description to set for the peer");
        }
        let row = store::resolve_peer(&self.conn, peer).await?;
        let (row, _gate) = match &self.engine {
            Some(engine) => {
                let (row, guard) = self.lock_peer(peer, row, engine).await?;
                (row, Some(guard))
            }
            None => (row, None),
        };
        let updated = store::update_peer(&self.conn, &row.fingerprint, name, description).await?;
        Ok(format!(
            "Peer {} is now: name {}; description: {}",
            updated.fingerprint,
            updated.display(),
            updated.description_text()
        ))
    }

    /// Grant the messaging right to a paired peer.
    pub(crate) async fn grant(&self, peer: &str, right: Option<&str>) -> Result<String> {
        rights::validate_right_selector(right)?;
        let row = store::resolve_peer(&self.conn, peer).await?;
        let engine = self.require_engine()?;
        let (row, _gate) = self.lock_peer(peer, row, &engine).await?;
        let fingerprint = parse_fingerprint(&row)?;
        engine
            .with_machine(move |machine| {
                let pair_rights = machine.rights();
                let pair = rights::ensure_bound_pair(pair_rights, &fingerprint)?;
                rights::grant_messaging_right(pair_rights, &pair)
            })
            .await?;
        self.update_messaging_mirror(&row, true, "granted").await;
        Ok(format!(
            "Granted the messaging right to {} — the peer may send messages and attachments to this machine.",
            row.display()
        ))
    }

    /// Revoke the messaging right from a paired peer.
    pub(crate) async fn revoke(&self, peer: &str, right: Option<&str>) -> Result<String> {
        rights::validate_right_selector(right)?;
        let row = store::resolve_peer(&self.conn, peer).await?;
        let engine = self.require_engine()?;
        let (row, _gate) = self.lock_peer(peer, row, &engine).await?;
        let fingerprint = parse_fingerprint(&row)?;
        let was_live = engine
            .with_machine(move |machine| {
                let pair_rights = machine.rights();
                let pair = rights::ensure_bound_pair(pair_rights, &fingerprint)?;
                match rights::messaging_right_state(pair_rights, &pair)? {
                    MessagingRightState::Live => {
                        rights::withdraw_messaging_right(pair_rights, &pair)?;
                        Ok(true)
                    }
                    MessagingRightState::Absent | MessagingRightState::Off => Ok(false),
                }
            })
            .await?;
        self.update_messaging_mirror(&row, false, "revoked").await;
        if was_live {
            Ok(format!(
                "Revoked the messaging right from {} — the peer can no longer send messages or \
                 attachments to this machine. Granting it again re-allows them.",
                row.display()
            ))
        } else {
            Ok(format!(
                "The messaging right was already off for {}.",
                row.display()
            ))
        }
    }

    /// Forget a paired peer: remove the pair and its stored records on this machine. The other
    /// side is not notified, and pairing again later starts fresh.
    pub(crate) async fn forget(&self, peer: &str) -> Result<String> {
        let row = store::resolve_peer(&self.conn, peer).await?;
        let engine = self.require_engine()?;
        let (row, gate) = self.lock_peer(peer, row, &engine).await?;
        let fingerprint = parse_fingerprint(&row)?;
        let display = row.display();
        match forget::forget_peer(&engine, &fingerprint, gate).await {
            ForgetOutcome::Forgotten => Ok(format!(
                "Forgot {display} — the pair and its stored records on this machine are gone. The \
                 other side is not notified; pairing again later starts fresh."
            )),
            ForgetOutcome::StorageFailure => Err(anyhow!(
                "could not forget {display} — storage failure; try `forget` again."
            )),
        }
    }

    /// Update the product-side mirror of the messaging right after the library already changed
    /// it: a failed mirror write is logged, not reported as failure of the already-applied change.
    async fn update_messaging_mirror(&self, row: &PeerRow, messaging: bool, change: &str) {
        if let Err(error) = store::set_peer_messaging(&self.conn, &row.fingerprint, messaging).await
        {
            tracing::warn!(
                peer = %row.fingerprint,
                error = %error,
                change,
                "the messaging right was changed in the peer library but its local mirror \
                 was not updated"
            );
        }
    }

    /// Lock one peer's forget gate, then re-read its row under the gate so a forget or re-pair
    /// that completed while waiting is observed instead of acting on a stale row. Re-resolving
    /// the selector only happens if the row disappeared while waiting.
    async fn lock_peer(
        &self,
        selector: &str,
        mut row: PeerRow,
        engine: &Arc<PeersEngine>,
    ) -> Result<(PeerRow, ForgetGate)> {
        loop {
            let gate = engine.fence().lock_forget_gate(&row.fingerprint).await;
            if let Some(current) = store::peer_by_fingerprint(&self.conn, &row.fingerprint).await? {
                return Ok((current, gate));
            }
            drop(gate);
            row = store::resolve_peer(&self.conn, selector).await?;
        }
    }

    /// Send a text message and any media-marker attachments to a paired peer; success means
    /// queued for delivery.
    pub(crate) async fn send(
        &self,
        peer: &str,
        text: &str,
        rule: &MarkerRule<'_>,
    ) -> Result<String> {
        if text.trim().is_empty() {
            bail!("the message text is empty");
        }
        let row = store::resolve_peer(&self.conn, peer).await?;
        let engine = self.require_engine()?;
        let (row, _gate) = self.lock_peer(peer, row, &engine).await?;
        let peer_display = row.display();
        let fingerprint = parse_fingerprint(&row)?;
        let machine = engine.ready_machine()?;
        let incoming_attachments_error = engine.incoming_attachments_unavailable();
        let reference = format!("{:032x}", rand::random::<u128>());
        let root = engine.storage_root().to_path_buf();
        let parsed = parse_outgoing(text, rule, mahbot_peers::peer::MAX_FILE_BYTES);
        let ParsedOutgoing {
            text: cleaned_text,
            attachments: resolved,
            refusals,
        } = parsed;
        if cleaned_text.len() > MAX_BODY_BYTES {
            return Err(refused_error(
                body_limit_error(cleaned_text.len()),
                &refusals,
            ));
        }
        let (copies, refusals) = copy_outgoing(
            &root,
            &reference,
            resolved,
            refusals,
            mahbot_peers::peer::MAX_FILE_BYTES,
        )
        .await;
        if cleaned_text.is_empty() && copies.is_empty() {
            let mut answer = nothing_sent_answer(&peer_display, &refusals);
            append_incoming_attachments_warning(&mut answer, incoming_attachments_error.as_deref());
            return Err(anyhow!(answer));
        }
        let body = outgoing_body_len(&cleaned_text, &copies);
        if body > MAX_BODY_BYTES {
            attachments::remove_outgoing_dir(&root, &reference);
            return Err(refused_error(body_limit_error(body), &refusals));
        }
        let stored: Vec<(String, MediaMarkerKind)> = copies
            .iter()
            .map(|(path, kind)| (path.to_string_lossy().into_owned(), *kind))
            .collect();
        if let Err(error) = store::insert_outgoing(
            &self.conn,
            &row.fingerprint,
            &reference,
            &cleaned_text,
            &stored,
        )
        .await
        {
            attachments::remove_outgoing_dir(&root, &reference);
            return Err(refused_error(format!("{error:#}"), &refusals));
        }
        let sent = {
            let reference_task = reference.clone();
            PeersEngine::run_on_machine(machine, move |machine| {
                machine
                    .send(&fingerprint, reference_task)
                    .map_err(|error| anyhow!("{error}"))
            })
            .await
        };
        match sent {
            Ok(envelope) => {
                if let Err(error) =
                    store::mark_outgoing_queued(&self.conn, &reference, &envelope.wire_id()).await
                {
                    tracing::warn!(
                        peer = %row.fingerprint,
                        reference = %reference,
                        envelope = %envelope.wire_id(),
                        error = %error,
                        "the outgoing peer message was queued but its wire id was not recorded"
                    );
                }
                Ok(queued_answer(
                    &peer_display,
                    &envelope.wire_id(),
                    copies.len(),
                    &refusals,
                    incoming_attachments_error.as_deref(),
                ))
            }
            Err(error) => {
                let _ = store::mark_outgoing_failed(&self.conn, &reference).await;
                attachments::remove_outgoing_dir(&root, &reference);
                Err(refused_error(
                    format!("sending to {peer_display} failed: {error}"),
                    &refusals,
                ))
            }
        }
    }

    /// Show or change the beacon document address.
    pub(crate) async fn beacon(&self, address: Option<&str>) -> Result<String> {
        if let Some(address) = address.map(str::trim).filter(|value| !value.is_empty()) {
            let saved = if address.eq_ignore_ascii_case("default") {
                crate::config::persist_settled_string_field(
                    crate::config::CONFIG_KEY_PEER_BEACON,
                    "",
                )
                .await?;
                format!(
                    "Beacon address reset to the default {}",
                    crate::config::DEFAULT_PEER_BEACON_URL
                )
            } else {
                validate_beacon_url(address)?;
                crate::config::persist_settled_string_field(
                    crate::config::CONFIG_KEY_PEER_BEACON,
                    address,
                )
                .await?;
                format!("Beacon address saved: {address}")
            };
            let applies = if self.engine.is_some() {
                "The peer listener applies the change without a restart — on its next check, or \
                 as soon as an in-flight pairing attempt ends. Established direct pairs keep \
                 working."
            } else {
                "The peer listener is not running; it uses this address when it starts."
            };
            return Ok(format!("{saved}. {applies}"));
        }
        let configured = crate::config::CONFIG.peer_beacon();
        let is_default = configured == crate::config::DEFAULT_PEER_BEACON_URL;
        let mut out = format!(
            "Beacon address: {configured}{}",
            if is_default { " (default)" } else { "" }
        );
        match &self.engine {
            Some(engine) => {
                out.push('\n');
                out.push_str(&engine.beacon_status());
            }
            None => out.push_str("\npeer listener: not running"),
        }
        Ok(out)
    }
}

/// The body the library carries for a send: the cleaned text plus the kinds metadata for the
/// accepted attachments (refused markers add none).
fn outgoing_body_len(text: &str, copies: &[(PathBuf, MediaMarkerKind)]) -> usize {
    let kinds: Vec<MediaMarkerKind> = copies.iter().map(|(_, kind)| *kind).collect();
    text.len()
        + attachments::kinds_metadata(&kinds)
            .as_deref()
            .map_or(0, str::len)
}

fn body_limit_error(len: usize) -> anyhow::Error {
    anyhow!("the message is {len} bytes; the peer library's body limit is {MAX_BODY_BYTES} bytes")
}

/// Attach the refused-marker list to an error answer, so a send that fails still names every
/// marker it stripped.
fn refused_error(answer: impl std::fmt::Display, refusals: &[RefusedMarker]) -> anyhow::Error {
    let mut answer = answer.to_string();
    append_refusals(
        &mut answer,
        Some("Refused markers (stripped from the text, not attached):"),
        refusals,
    );
    anyhow!(answer)
}

/// The refusal reason for a file that could not be attached: a size limit keeps its own wording,
/// anything else is generic by source.
fn attachment_failure_reason(error: &anyhow::Error, remote: bool) -> String {
    if let Some(too_large) = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<UploadTooLarge>())
    {
        return too_large.to_string();
    }
    if remote {
        "it could not be fetched.".to_string()
    } else {
        "it could not be attached.".to_string()
    }
}

/// Why a file of `size` exceeds `max` on its own or together with `total`, if it does.
fn attachment_limit_reason(size: u64, total: u64, max: u64) -> Option<String> {
    if size > max {
        return Some(UploadTooLarge { size, max }.to_string());
    }
    let combined = total.saturating_add(size);
    (combined > max).then(|| {
        format!(
            "the message's attachments together are {} MB, larger than the {} MB limit.",
            combined.div_ceil(1024 * 1024),
            markers::mb(max)
        )
    })
}

/// Copy or fetch one resolved attachment into `dir`, refusing it when its source fails or the
/// message's aggregate attachment budget would be exceeded. `total` is updated on success.
async fn attach_outgoing(
    dir: &Path,
    attachment: &markers::MarkerAttachment,
    total: &mut u64,
    max_bytes: u64,
) -> std::result::Result<PathBuf, String> {
    let target = attachment.target.as_str();
    let remote = crate::channels::contract::is_http_url(target);
    if !remote
        && let Ok(metadata) = std::fs::metadata(target)
        && metadata.is_file()
        && let Some(reason) = attachment_limit_reason(metadata.len(), *total, max_bytes)
    {
        return Err(reason);
    }
    let attached = if remote {
        let name = attachments::remote_file_name(target);
        attachments::fetch_into(target, dir, &name).await
    } else {
        let name = Path::new(target)
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .map_or_else(|| "file".to_string(), attachments::safe_attachment_name);
        attachments::copy_into(Path::new(target), dir, &name).await
    };
    let path = attached.map_err(|error| attachment_failure_reason(&error, remote))?;
    let size = tokio::fs::metadata(&path).await.map_or(0, |m| m.len());
    if let Some(reason) = attachment_limit_reason(size, *total, max_bytes) {
        let _ = tokio::fs::remove_file(&path).await;
        return Err(reason);
    }
    *total = total.saturating_add(size);
    Ok(path)
}

/// Why peer attachments could not be taken at all on this machine.
const ATTACHMENTS_UNAVAILABLE: &str = "peer attachments are unavailable on this machine.";

/// Refuse every resolved marker with the same reason, quoting each marker as it was written.
fn unavailable_refusals(
    resolved: impl IntoIterator<Item = markers::MarkerAttachment>,
) -> Vec<RefusedMarker> {
    resolved
        .into_iter()
        .map(|attachment| RefusedMarker::new(attachment.marker, ATTACHMENTS_UNAVAILABLE))
        .collect()
}

/// What parsing one outgoing send's markers produced, before any file is copied or fetched.
struct ParsedOutgoing {
    text: String,
    attachments: Vec<markers::MarkerAttachment>,
    refusals: Vec<RefusedMarker>,
}

/// Resolve `text`'s media markers into the attachment targets and refusals without copying or
/// fetching any file; file markers still resolve and inspect their source paths, so the caller can
/// check the body limit before paying for a copy or fetch.
fn parse_outgoing(text: &str, rule: &MarkerRule<'_>, max_bytes: u64) -> ParsedOutgoing {
    let parsed = with_block_in_place(|| {
        markers::parse_attachment_markers(
            crate::channels::product::operations(),
            text,
            rule,
            max_bytes,
        )
    });
    // A text-only send keeps its text exactly as written; the trim applies only when a marker
    // was actually resolved or refused.
    ParsedOutgoing {
        text: if parsed.changed {
            parsed.text
        } else {
            text.to_string()
        },
        attachments: parsed.attachments,
        refusals: parsed.refusals,
    }
}

/// Copy or fetch the resolved attachment targets into the durable outgoing directory; a failed
/// copy or an unavailable directory becomes a refusal and the rest continue. No HTTP transport
/// limit applies: every file and the aggregate are bounded by the peer library's own limit.
async fn copy_outgoing(
    root: &Path,
    reference: &str,
    resolved: Vec<markers::MarkerAttachment>,
    mut refusals: Vec<RefusedMarker>,
    max_bytes: u64,
) -> (Vec<(PathBuf, MediaMarkerKind)>, Vec<RefusedMarker>) {
    let mut copies: Vec<(PathBuf, MediaMarkerKind)> = Vec::new();
    if resolved.is_empty() {
        return (copies, refusals);
    }
    match attachments::create_outgoing_dir(root, reference) {
        Ok(dir) => {
            let mut total = 0_u64;
            for attachment in resolved {
                match attach_outgoing(&dir, &attachment, &mut total, max_bytes).await {
                    Ok(path) => copies.push((path, attachment.kind)),
                    Err(reason) => {
                        refusals.push(RefusedMarker::new(attachment.marker, reason));
                    }
                }
            }
            if copies.is_empty() {
                attachments::remove_outgoing_dir(root, reference);
            }
        }
        Err(error) => {
            tracing::debug!(
                reference,
                error = %error,
                "creating the outgoing peer attachment directory failed"
            );
            refusals.extend(unavailable_refusals(resolved));
        }
    }
    (copies, refusals)
}

/// Append one `- marker: reason` line per refused marker, under `header` when given.
fn append_refusals(answer: &mut String, header: Option<&str>, refusals: &[RefusedMarker]) {
    if refusals.is_empty() {
        return;
    }
    if let Some(header) = header {
        let _ = write!(answer, "\n{header}");
    }
    for refusal in refusals {
        let _ = write!(answer, "\n- {}: {}", refusal.marker, refusal.reason);
    }
}

/// The answer for a queued peer send: the message id, the attached count and every refused marker.
fn queued_answer(
    peer: &str,
    wire_id: &str,
    attached: usize,
    refusals: &[RefusedMarker],
    incoming_attachments_error: Option<&str>,
) -> String {
    let mut answer = format!(
        "Message to {peer} queued for delivery (peer message id {wire_id}). Success means queued; \
         a terminal failure will arrive as a notice."
    );
    if attached > 0 {
        let _ = write!(answer, " Attached files: {attached}.");
    }
    append_refusals(
        &mut answer,
        Some("Refused markers (stripped from the text, not attached):"),
        refusals,
    );
    append_incoming_attachments_warning(&mut answer, incoming_attachments_error);
    answer
}

/// The answer when every marker was refused and the message leaves no text or attachment to send.
fn nothing_sent_answer(peer: &str, refusals: &[RefusedMarker]) -> String {
    let mut answer = format!(
        "Nothing was sent to {peer}: every attachment marker was refused and no text is left."
    );
    append_refusals(&mut answer, None, refusals);
    answer
}

/// Tell the assistant when this machine cannot receive peer attachments, while outgoing sends
/// keep working.
fn append_incoming_attachments_warning(answer: &mut String, error: Option<&str>) {
    if let Some(error) = error {
        let _ = write!(
            answer,
            "\nWarning: incoming peer attachments are unavailable on this machine ({error}); \
             peers' files will be refused. Text messages still work."
        );
    }
}

/// One paired peer's library-reported state and live route.
struct LivePeer {
    state: String,
    messaging: bool,
    route: Option<&'static str>,
}

/// One peer's `(state, messaging, route)` for the list: its live state when the listener reports
/// it, the stored mirror and no route otherwise.
fn peer_list_state(
    peer: &PeerRow,
    live: &Result<HashMap<String, LivePeer>, String>,
) -> (String, bool, Option<&'static str>) {
    match live {
        Ok(states) => states.get(&peer.fingerprint).map_or_else(
            || {
                (
                    "not in the peer listener's paired set — stored state only".to_string(),
                    peer.messaging,
                    None,
                )
            },
            |found| (found.state.clone(), found.messaging, found.route),
        ),
        Err(reason) => (
            format!("{reason} — stored state only"),
            peer.messaging,
            None,
        ),
    }
}

async fn collect_live_states(machine: Arc<Machine>) -> Result<HashMap<String, LivePeer>> {
    tokio::task::spawn_blocking(move || {
        let mut live = HashMap::new();
        let state = machine.state();
        for paired in state.peers {
            let fingerprint = paired.peer.to_string();
            let (state_text, route) = match machine.peer(&paired.peer) {
                Ok(peer) => match peer.state() {
                    Some(peer_state) => {
                        let mut text = recovery_label(&peer_state.recovery);
                        if let Some(trouble) = &paired.trouble {
                            let _ = write!(text, "; trouble: {trouble}");
                        }
                        (text, route_label(peer_state.route))
                    }
                    None => ("stopped".to_string(), None),
                },
                Err(refusal) => (format!("unavailable: {refusal}"), None),
            };
            let messaging = rights::peer_messaging_live(&machine, &paired.peer)?;
            live.insert(
                fingerprint,
                LivePeer {
                    state: state_text,
                    messaging,
                    route,
                },
            );
        }
        Ok::<_, anyhow::Error>(live)
    })
    .await
    .map_err(|error| anyhow!("the peer state task failed: {error}"))?
}

/// The visible label of a live connection's route; `None` when there is no live route.
fn route_label(route: Option<Route>) -> Option<&'static str> {
    match route? {
        Route::Direct => Some("direct"),
        Route::Beacon => Some("via the beacon"),
        _ => None,
    }
}

fn recovery_label(recovery: &Recovery) -> String {
    match recovery {
        Recovery::Idle => "idle".to_string(),
        Recovery::Connected => "connected".to_string(),
        Recovery::Dialling { dial } => format!("connecting (dial {dial})"),
        Recovery::Waiting { after, dial, last } => {
            let mut text = format!(
                "waiting to reconnect in {}s (dial {dial})",
                after.as_secs().max(1)
            );
            if let Some(last) = last {
                let _ = write!(text, " — {last}");
            }
            text
        }
        Recovery::Exhausted { after, dials, last } => {
            let mut text = format!(
                "retrying in {}s after {dials} dials",
                after.as_secs().max(1)
            );
            if let Some(last) = last {
                let _ = write!(text, " — {last}");
            }
            text
        }
        Recovery::Stopped { cause } => format!("stopped: {cause}"),
        _ => "unknown".to_string(),
    }
}

fn parse_fingerprint(row: &PeerRow) -> Result<Fingerprint> {
    Fingerprint::from_hex(&row.fingerprint).ok_or_else(|| {
        anyhow!(
            "the stored peer fingerprint is not valid: {}",
            row.fingerprint
        )
    })
}

fn validate_beacon_url(address: &str) -> Result<()> {
    if address.len() > 2048 {
        bail!(
            "the beacon address is too long ({} bytes; at most 2048 bytes)",
            address.len()
        );
    }
    crate::util::http::validate_url(address)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_beacon_url_uses_the_shared_http_screen() {
        assert!(validate_beacon_url(crate::config::DEFAULT_PEER_BEACON_URL).is_ok());
        assert!(validate_beacon_url("ftp://mahbot.com/beacon.json").is_err());
        assert!(validate_beacon_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_beacon_url(&format!("https://mahbot.com/{}", "a".repeat(2100))).is_err());
    }

    #[test]
    fn route_labels_show_the_live_route_only() {
        assert_eq!(route_label(Some(Route::Direct)), Some("direct"));
        assert_eq!(route_label(Some(Route::Beacon)), Some("via the beacon"));
        assert_eq!(route_label(None), None);
    }

    #[test]
    fn the_incoming_attachments_warning_names_the_outage() {
        let mut answer = "queued".to_string();
        append_incoming_attachments_warning(&mut answer, None);
        assert_eq!(answer, "queued");
        append_incoming_attachments_warning(&mut answer, Some("the directory was blocked"));
        assert!(
            answer.contains("incoming peer attachments are unavailable"),
            "{answer}"
        );
        assert!(answer.contains("the directory was blocked"), "{answer}");
    }

    #[tokio::test]
    async fn describe_and_list_read_product_rows_without_the_listener() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let api = Api::live();
        let fp = "a1".repeat(32);
        store::ensure_peer_row(&api.conn, &fp)
            .await
            .expect("insert peer row");
        let answer = api
            .describe(&fp, Some("Alice"), Some("other owner's laptop"))
            .await
            .expect("describe");
        assert!(answer.contains("Alice"), "{answer}");
        let listed = api.list().await.expect("list");
        assert!(listed.contains("Alice"), "{listed}");
        assert!(listed.contains("rights: messaging: "), "{listed}");
        assert!(listed.contains("peers unavailable"), "{listed}");
        assert!(!listed.contains("route:"), "{listed}");
        assert!(api.describe("nobody", Some("x"), None).await.is_err());
        api.conn
            .execute(
                "DELETE FROM peers WHERE fingerprint = ?1",
                crate::db::params![fp],
            )
            .await
            .expect("remove peer row");
    }

    #[tokio::test]
    async fn listener_operations_report_peers_unavailable_without_duplication() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let error = Api::live()
            .invite(false)
            .await
            .expect_err("no listener")
            .to_string();
        assert!(error.starts_with("peers unavailable:"), "{error}");
        assert_eq!(error.matches("peers unavailable").count(), 1, "{error}");
    }

    #[test]
    fn an_error_answer_still_names_every_refused_marker() {
        let refusals = vec![RefusedMarker::new("[FILE:missing.txt]", "file not found.")];
        let error = refused_error("the message is 5 bytes", &refusals).to_string();
        assert!(
            error.contains("- [FILE:missing.txt]: file not found."),
            "{error}"
        );
    }

    #[test]
    fn accepted_attachment_kinds_count_toward_the_body_limit_but_refused_markers_do_not() {
        let metadata = attachments::kinds_metadata(&[MediaMarkerKind::File]).expect("metadata");
        let text = "x".repeat(MAX_BODY_BYTES - metadata.len() + 1);
        assert!(outgoing_body_len(&text, &[]) <= MAX_BODY_BYTES);
        assert!(
            outgoing_body_len(&text, &[(PathBuf::from("f"), MediaMarkerKind::File)])
                > MAX_BODY_BYTES
        );
    }

    fn workspace_fixture(files: &[(&str, &[u8])]) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::TempDir::new().expect("workspace dir");
        for (file, bytes) in files {
            std::fs::write(dir.path().join(file), bytes).expect("write workspace file");
        }
        let path = dir.path().to_path_buf();
        (dir, path)
    }

    async fn resolve_with(
        root: &Path,
        reference: &str,
        text: &str,
        roots: &[PathBuf],
        max_bytes: u64,
    ) -> (String, Vec<(PathBuf, MediaMarkerKind)>, Vec<RefusedMarker>) {
        let rule = MarkerRule::new(true, roots);
        let parsed = parse_outgoing(text, &rule, max_bytes);
        let (attachments, refusals) = copy_outgoing(
            root,
            reference,
            parsed.attachments,
            parsed.refusals,
            max_bytes,
        )
        .await;
        (parsed.text, attachments, refusals)
    }

    async fn resolve_for(
        root: &Path,
        reference: &str,
        text: &str,
        ws: PathBuf,
    ) -> (String, Vec<(PathBuf, MediaMarkerKind)>, Vec<RefusedMarker>) {
        resolve_with(
            root,
            reference,
            text,
            std::slice::from_ref(&ws),
            mahbot_peers::peer::MAX_FILE_BYTES,
        )
        .await
    }

    #[tokio::test]
    async fn resolve_outgoing_copies_every_kind_under_sanitized_names_with_kinds_metadata() {
        let root = tempfile::TempDir::new().expect("peer root");
        let png = crate::util::test::solid_png(2, 2);
        let (_ws, ws) = workspace_fixture(&[
            ("photo.png", png.as_slice()),
            ("sound.mp3", b"audio bytes"),
            ("clip.mp4", b"video bytes"),
            ("note.ogg", b"voice bytes"),
            ("report.txt", b"file bytes"),
        ]);
        let text = "[IMAGE:photo.png][AUDIO:sound.mp3][VIDEO:clip.mp4][VOICE:note.ogg]\
                    [FILE:report.txt] caption";
        let reference = "ref-multi";
        let (cleaned, files, refusals) =
            resolve_for(root.path(), reference, text, ws.clone()).await;
        let kinds = [
            MediaMarkerKind::Image,
            MediaMarkerKind::Audio,
            MediaMarkerKind::Video,
            MediaMarkerKind::Voice,
            MediaMarkerKind::File,
        ];
        assert_eq!(cleaned, "caption");
        assert!(refusals.is_empty(), "{refusals:?}");
        assert_eq!(
            files.iter().map(|(_, kind)| *kind).collect::<Vec<_>>(),
            kinds.to_vec()
        );
        let dir = attachments::outgoing_dir(root.path(), reference);
        for (path, _) in &files {
            assert!(
                path.starts_with(&dir),
                "{} not under {}",
                path.display(),
                dir.display()
            );
            assert!(path.exists(), "{} missing", path.display());
        }
        let names: Vec<String> = files
            .iter()
            .map(|(path, _)| {
                path.file_name()
                    .and_then(std::ffi::OsStr::to_str)
                    .expect("name")
                    .to_string()
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "photo.png".to_string(),
                "sound.mp3".to_string(),
                "clip.mp4".to_string(),
                "note.ogg".to_string(),
                "report.txt".to_string()
            ]
        );
        let metadata = attachments::kinds_metadata(&kinds);
        assert_eq!(
            attachments::parse_kinds(metadata.as_deref(), 5),
            kinds.to_vec()
        );
    }

    #[tokio::test]
    async fn resolve_outgoing_refuses_missing_markers_and_takes_any_readable_file() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let outside = workspace_fixture(&[("secret.txt", b"secret")]);
        let (_ws, ws) = workspace_fixture(&[("ok.txt", b"ok")]);
        let reference = "ref-missing";
        let (cleaned, files, refusals) = resolve_for(
            root.path(),
            reference,
            "before [FILE:missing.txt] after",
            ws.clone(),
        )
        .await;
        assert!(cleaned.contains("before"), "{cleaned}");
        assert!(cleaned.contains("after"), "{cleaned}");
        assert!(!cleaned.contains("missing.txt"), "{cleaned}");
        assert!(files.is_empty());
        assert_eq!(refusals.len(), 1, "{refusals:?}");
        assert!(refusals[0].marker.contains("missing.txt"));
        assert_eq!(refusals[0].reason, "file not found.");
        assert!(!attachments::outgoing_dir(root.path(), reference).exists());

        // The admin side takes any readable file, even outside its workspace roots.
        let reference = "ref-outside";
        let text = format!("[FILE:{}] inside", outside.1.join("secret.txt").display());
        let (cleaned, files, refusals) =
            resolve_for(root.path(), reference, &text, ws.clone()).await;
        assert_eq!(cleaned, "inside");
        assert_eq!(files.len(), 1);
        assert!(refusals.is_empty(), "{refusals:?}");

        // A guest context stays confined to its own roots.
        let guest_rule = MarkerRule::new(false, std::slice::from_ref(&ws));
        let parsed = parse_outgoing(&text, &guest_rule, mahbot_peers::peer::MAX_FILE_BYTES);
        assert_eq!(parsed.refusals.len(), 1, "{:?}", parsed.refusals);
        assert_eq!(parsed.refusals[0].reason, "it is outside your workspace.");
    }

    #[tokio::test]
    async fn markers_only_message_where_nothing_resolved_leaves_nothing_to_queue() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let (_ws, ws) = workspace_fixture(&[("ok.txt", b"ok")]);
        let reference = "ref-nothing";
        let (cleaned, files, refusals) =
            resolve_for(root.path(), reference, "[FILE:missing.txt]", ws.clone()).await;
        assert!(cleaned.is_empty());
        assert!(files.is_empty());
        assert_eq!(refusals.len(), 1);
        assert!(!attachments::outgoing_dir(root.path(), reference).exists());
        let answer = nothing_sent_answer("Peer", &refusals);
        assert!(
            answer.starts_with(
                "Nothing was sent to Peer: every attachment marker was refused and no text is left."
            ),
            "{answer}"
        );
        assert!(
            answer.contains("- [FILE:missing.txt]: file not found."),
            "{answer}"
        );
    }

    #[tokio::test]
    async fn attachments_only_text_is_allowed() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let (_ws, ws) = workspace_fixture(&[("ok.txt", b"ok")]);
        let reference = "ref-attachment-only";
        let (cleaned, files, refusals) =
            resolve_for(root.path(), reference, "[FILE:ok.txt]", ws.clone()).await;
        assert!(cleaned.is_empty());
        assert_eq!(files.len(), 1);
        assert!(refusals.is_empty());
        assert!(attachments::outgoing_dir(root.path(), reference).exists());
    }

    #[tokio::test]
    async fn resolve_outgoing_collapses_duplicate_markers() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let (_ws, ws) = workspace_fixture(&[("ok.txt", b"ok")]);
        let reference = "ref-duplicate";
        let (cleaned, files, refusals) = resolve_for(
            root.path(),
            reference,
            "[FILE:ok.txt][FILE:ok.txt][FILE:./ok.txt] caption",
            ws.clone(),
        )
        .await;
        assert_eq!(cleaned, "caption");
        assert_eq!(files.len(), 1);
        assert!(refusals.is_empty());
        let kinds: Vec<_> = files.iter().map(|(_, kind)| *kind).collect();
        assert_eq!(
            attachments::kinds_metadata(&kinds).as_deref(),
            Some(r#"{"kinds":["file"]}"#)
        );
    }

    #[tokio::test]
    async fn downstream_refusals_quote_markers_as_written_not_resolved_paths() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let png = crate::util::test::solid_png(2, 2);
        let (_ws, ws) = workspace_fixture(&[("photo.png", png.as_slice()), ("ok.txt", b"ok")]);
        std::fs::create_dir_all(root.path().join("peers")).expect("create peers dir");
        std::fs::write(root.path().join("peers").join("outgoing"), b"blocked")
            .expect("block the outgoing directory");
        for text in ["[FILE:ok.txt] kept", "[IMAGE:./photo.png] kept"] {
            let expected = text.split_once(" kept").expect("marker text").0;
            let reference = format!("ref-written-{}", crate::generate_id());
            let (_, files, refusals) = resolve_with(
                root.path(),
                &reference,
                text,
                std::slice::from_ref(&ws),
                mahbot_peers::peer::MAX_FILE_BYTES,
            )
            .await;
            assert!(files.is_empty());
            assert_eq!(refusals.len(), 1, "{refusals:?}");
            assert_eq!(
                refusals[0].marker, expected,
                "a downstream refusal keeps the marker as written"
            );
        }
        let fresh = tempfile::TempDir::new().expect("fresh peer root");
        let reference = "ref-written-limit";
        let (_, files, refusals) = resolve_with(
            fresh.path(),
            reference,
            "[FILE:ok.txt] kept",
            std::slice::from_ref(&ws),
            1,
        )
        .await;
        assert!(files.is_empty());
        assert_eq!(refusals.len(), 1, "{refusals:?}");
        assert_eq!(refusals[0].marker, "[FILE:ok.txt]");
        assert!(
            refusals[0].reason.starts_with("it is "),
            "{}",
            refusals[0].reason
        );
    }

    #[tokio::test]
    async fn a_marker_with_brackets_and_spaces_stores_a_marker_safe_name() {
        let root = tempfile::TempDir::new().expect("peer root");
        let (_ws, ws) = workspace_fixture(&[("my file[1.txt", b"payload")]);
        let reference = "ref-weird";
        let (cleaned, files, refusals) = resolve_for(
            root.path(),
            reference,
            "[FILE:my file[1.txt] done",
            ws.clone(),
        )
        .await;
        assert_eq!(cleaned, "done");
        assert_eq!(files.len(), 1);
        assert!(refusals.is_empty());
        let name = files[0]
            .0
            .file_name()
            .and_then(std::ffi::OsStr::to_str)
            .expect("name");
        assert_eq!(name, "my file_1.txt");
        assert!(!name.contains(['[', ']', '\n', '/', '\\', ':']));
        assert!(mahbot_peers::peer::FolderPath::new(name).is_ok(), "{name}");
    }

    #[tokio::test]
    async fn text_only_sends_keep_their_whitespace_and_literal_markers_exactly() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let (_ws, ws) = workspace_fixture(&[("ok.txt", b"ok")]);
        for text in ["  spaced text  ", "  see [IMAGE:path] prose  "] {
            let reference = format!("ref-{}", crate::generate_id());
            let (cleaned, files, refusals) = resolve_with(
                root.path(),
                &reference,
                text,
                &[ws.clone()],
                mahbot_peers::peer::MAX_FILE_BYTES,
            )
            .await;
            assert_eq!(cleaned, text);
            assert!(files.is_empty());
            assert!(refusals.is_empty());
            assert!(!attachments::outgoing_dir(root.path(), &reference).exists());
        }
    }

    #[tokio::test]
    async fn resolve_outgoing_refuses_aggregate_and_single_files_beyond_the_attachment_limit() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let png = crate::util::test::solid_png(2, 2);
        let (_ws, ws) = workspace_fixture(&[
            ("a.bin", b"123456"),
            ("b.bin", b"abcdef"),
            ("photo1.png", png.as_slice()),
            ("photo2.png", png.as_slice()),
        ]);
        let reference = "ref-aggregate";
        let (cleaned, files, refusals) = resolve_with(
            root.path(),
            reference,
            "[FILE:a.bin][FILE:b.bin] caption",
            &[ws.clone()],
            10,
        )
        .await;
        assert_eq!(cleaned, "caption");
        assert_eq!(files.len(), 1);
        assert_eq!(refusals.len(), 1, "{refusals:?}");
        assert!(
            refusals[0].reason.contains("attachments together are"),
            "{}",
            refusals[0].reason
        );

        let limit = png.len() as u64 - 1;
        let reference = "ref-all-rejected";
        let (cleaned, files, refusals) = resolve_with(
            root.path(),
            reference,
            "[IMAGE:photo1.png][IMAGE:photo2.png]",
            &[ws],
            limit,
        )
        .await;
        assert!(cleaned.is_empty());
        assert!(files.is_empty());
        assert_eq!(refusals.len(), 2, "{refusals:?}");
        for refusal in &refusals {
            assert!(refusal.reason.starts_with("it is "), "{}", refusal.reason);
        }
        assert!(!attachments::outgoing_dir(root.path(), reference).exists());
    }

    #[tokio::test]
    async fn resolve_outgoing_turns_an_unavailable_or_failed_copy_into_refusals_and_keeps_text() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let root = tempfile::TempDir::new().expect("peer root");
        let (_ws, ws) = workspace_fixture(&[("ok.txt", b"ok")]);
        std::fs::create_dir_all(root.path().join("peers")).expect("create peers dir");
        std::fs::write(root.path().join("peers").join("outgoing"), b"blocked")
            .expect("block the outgoing directory");
        let reference = "ref-blocked";
        let (cleaned, files, refusals) = resolve_for(
            root.path(),
            reference,
            "[FILE:ok.txt] still sent",
            ws.clone(),
        )
        .await;
        assert_eq!(cleaned, "still sent");
        assert!(files.is_empty());
        assert_eq!(refusals.len(), 1);
        assert_eq!(
            refusals[0].reason,
            "peer attachments are unavailable on this machine."
        );
        assert!(!attachments::outgoing_dir(root.path(), reference).exists());

        let fresh = tempfile::TempDir::new().expect("fresh peer root");
        let reference = "ref-remote-failed";
        let (cleaned, files, refusals) = resolve_with(
            fresh.path(),
            reference,
            "keep [IMAGE:http://127.0.0.1:1/none.png]",
            &[],
            mahbot_peers::peer::MAX_FILE_BYTES,
        )
        .await;
        assert_eq!(cleaned, "keep");
        assert!(files.is_empty());
        assert_eq!(refusals.len(), 1);
        assert_eq!(refusals[0].reason, "it could not be fetched.");
        assert!(
            !attachments::outgoing_dir(fresh.path(), reference).exists(),
            "a failed copy leaves no outgoing directory"
        );
    }
}
