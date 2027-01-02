//! Pairing: creating and accepting invitations, the owner's confirmation of the six-symbol code,
//! and clearing a locked pairing attempt.
//!
//! A ceremony runs as a background task so no tool call blocks for the minutes an owner may take:
//! when the library asks its policy for a decision, a notice reaches the admin Assistant with the
//! six symbols, and `peers confirm` / `peers decline` resolve it. The confirmation is only as hard
//! as the prompt guidance — the notice and the tool description insist it is given only after the
//! owner's explicit "yes".

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll};

use anyhow::{Result, anyhow, bail};
use mahbot_peers::identity::Fingerprint;
use mahbot_peers::peer::{
    Confirmation, INVITATION_LIFETIME, Invitation, Machine, Opening, PairError, Person, Refusal,
    RightsError,
};

use crate::util::UnwrapPoison;

use super::engine::{self, PeersEngine, PendingConfirmation};
use super::rights;
use super::store;

/// How a pairing task reports its outcome.
struct OwnerPerson {
    engine: Arc<PeersEngine>,
    attempted: Arc<AtomicBool>,
    token: String,
    /// The engine's forget sequence when this ceremony started.
    started: u64,
    /// This ceremony's pairing session id.
    session: u64,
}

impl Person for OwnerPerson {
    /// The owner question and its database writes run on the service runtime: the library
    /// runtime is single-threaded and must never drive a product database future while its own
    /// synchronous callbacks wait on the storage bridge.
    fn ask(&mut self, confirmation: Confirmation) -> impl Future<Output = bool> + Send {
        self.attempted.store(true, Ordering::SeqCst);
        self.engine.mark_invitation_consumed(&self.token);
        let engine = self.engine.clone();
        let token = self.token.clone();
        let started = self.started;
        let session = self.session;
        let handle = self
            .engine
            .service
            .spawn(async move { ask_owner(engine, token, confirmation, started, session).await });
        ServiceAsk { handle }
    }
}

/// A spawned owner question whose drop aborts it: when the library stops waiting (an expired or
/// cancelled attempt), the pending confirmation must not outlive the ask.
struct ServiceAsk {
    handle: tokio::task::JoinHandle<bool>,
}

impl Drop for ServiceAsk {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

impl Future for ServiceAsk {
    type Output = bool;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<bool> {
        Pin::new(&mut self.handle)
            .poll(cx)
            .map(|joined| joined.unwrap_or(false))
    }
}

/// The pending entry is removed on drop when the library stops waiting (an expired or cancelled
/// attempt), so a later `peers confirm` reports "nothing pending" instead of answering a dead ask.
struct PendingGuard {
    engine: Arc<PeersEngine>,
    fingerprint: String,
    id: u64,
}

impl Drop for PendingGuard {
    fn drop(&mut self) {
        let mut pending = self.engine.pending.lock().unwrap_poison();
        if pending
            .get(&self.fingerprint)
            .is_some_and(|entry| entry.id == self.id)
        {
            pending.remove(&self.fingerprint);
        }
    }
}

/// Counts an in-flight pairing ceremony so a beacon rebuild can wait it out; an aborted task's
/// guard still decrements.
struct ActiveGuard {
    engine: Arc<PeersEngine>,
}

impl ActiveGuard {
    fn new(engine: &Arc<PeersEngine>) -> Self {
        engine.pairing_active.fetch_add(1, Ordering::SeqCst);
        Self {
            engine: engine.clone(),
        }
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.engine.pairing_active.fetch_sub(1, Ordering::SeqCst);
    }
}

struct ResponderGuard {
    engine: Arc<PeersEngine>,
    token: String,
}

impl Drop for ResponderGuard {
    fn drop(&mut self) {
        self.engine.clear_responder(&self.token);
    }
}

async fn ask_owner(
    engine: Arc<PeersEngine>,
    token: String,
    confirmation: Confirmation,
    started: u64,
    session: u64,
) -> bool {
    let fingerprint = confirmation.other().to_string();
    let gate = engine.fence().gate(&fingerprint);
    let fence = gate.lock().await;
    // A ceremony that began before or while the peer was forgotten is declined: nothing may
    // recreate the pair while a forget is cleaning it up.
    if engine.fence().forgotten_since(&fingerprint, started) {
        return false;
    }
    let symbols = confirmation.comparison().to_string();
    let id = engine.next_confirmation_id.fetch_add(1, Ordering::SeqCst);
    let (sender, receiver) = tokio::sync::oneshot::channel();
    {
        let mut pending = engine.pending.lock().unwrap_poison();
        pending.insert(
            fingerprint.clone(),
            PendingConfirmation {
                id,
                symbols: symbols.clone(),
                token,
                sender,
                pairing_session: session,
            },
        );
    }
    let _guard = PendingGuard {
        engine: engine.clone(),
        fingerprint: fingerprint.clone(),
        id,
    };
    if let Err(error) = store::record_peer_attempt(&engine.conn, &fingerprint).await {
        tracing::warn!(peer = %fingerprint, error = %error, "failed to record a pairing attempt");
    }
    let content = crate::prompt::substitute(
        &crate::prompt::load_prompt("peers_pair_confirm.md"),
        &[("{{symbols}}", &symbols), ("{{peer}}", &fingerprint)],
    );
    if let Err(error) = engine.notice(content, None).await {
        tracing::warn!(peer = %fingerprint, error = %error, "failed to insert a pairing confirmation notice");
    }
    drop(fence);
    receiver.await.unwrap_or(false)
}

/// How a ceremony reports a failure to the owner.
#[derive(Clone, Copy)]
enum ReportRule {
    /// Every error reaches the owner (an accepted invitation that never completes).
    Always,
    /// Quiet while an idle responder waits; an error after any owner question, or an expired
    /// invitation, reaches the owner.
    Responder,
}

/// Start one pairing ceremony on the library runtime. The owner question and the completion
/// (`pairing_finished`) run on the service runtime, so the library runtime never holds a product
/// database future while its callbacks block on the storage bridge.
fn spawn_ceremony(
    engine: &Arc<PeersEngine>,
    machine: Arc<Machine>,
    opening: Opening,
    report_rule: ReportRule,
    token: String,
    responder: Option<ResponderGuard>,
    initiating: Option<engine::InitiatingGuard>,
) -> tokio::task::JoinHandle<()> {
    let attempted = Arc::new(AtomicBool::new(false));
    let ticket = engine.fence().begin_work();
    let started = ticket.started();
    let pairing = engine.fence().pairing_session(started);
    let person = OwnerPerson {
        engine: engine.clone(),
        attempted: attempted.clone(),
        token: token.clone(),
        started,
        session: pairing.id(),
    };
    let active = ActiveGuard::new(engine);
    let task_engine = engine.clone();
    engine.library_handle().spawn(async move {
        let _work = ticket;
        let _active = active;
        let _responder = responder;
        let _initiating = initiating;
        let result = Box::pin(machine.pair(opening, person)).await;
        if matches!(result, Err(PairError::InvitationSpent)) {
            task_engine.mark_invitation_consumed(&token);
        }
        let report = match report_rule {
            ReportRule::Always => true,
            ReportRule::Responder => {
                responder_error_reported(&result, attempted.load(Ordering::SeqCst))
            }
        };
        let service = task_engine.service.clone();
        let _ = service
            .spawn(async move {
                let _pairing = pairing;
                task_engine
                    .pairing_finished(&machine, result, report, started)
                    .await;
            })
            .await;
    })
}

fn pairing_error(engine: &PeersEngine, error: &PairError) -> anyhow::Error {
    match error {
        PairError::NoBeacon => {
            let detail = error.to_string();
            engine.note_beacon_failure(&detail);
            let reason = engine
                .beacon_unavailable_reason()
                .unwrap_or_else(|| "the beacon is unreachable".to_string());
            anyhow!("pairing is unavailable: {reason}")
        }
        PairError::Beacon(_) => {
            let detail = error.to_string();
            engine.note_beacon_failure(&detail);
            anyhow!("pairing is unavailable: {detail}")
        }
        _ => anyhow!("{error}"),
    }
}

fn require_beacon(engine: &PeersEngine) -> Result<()> {
    if let Some(reason) = engine.beacon_unavailable_reason() {
        bail!("pairing is unavailable: {reason}");
    }
    Ok(())
}

/// Create (or show the active) one-time invitation and start waiting for the other machine.
/// `fresh` mints a new invitation before replacing the current responder, so a failed mint leaves
/// the active invitation intact.
pub(crate) async fn invite(engine: &Arc<PeersEngine>, fresh: bool) -> Result<String> {
    if !fresh {
        if let Some(token) = engine.active_invitation() {
            return Ok(invitation_message(&token));
        }
        if engine.invitation_claimed() {
            let message = if engine.invitation_confirmation_pending() {
                "The current invitation is already being paired — the pairing ceremony is in \
                 progress and both owners will be asked to compare the six-symbol code. Answer \
                 with `peers confirm` or `peers decline`; use `fresh` to replace the invitation \
                 with a new token."
            } else {
                "The current invitation is already being paired — the pairing ceremony is in \
                 progress. Use `fresh` to replace the invitation with a new token."
            };
            return Ok(message.to_string());
        }
    }
    let machine = engine.ready_machine()?;
    require_beacon(engine)?;
    let invitation = engine
        .run_library({
            let machine = machine.clone();
            async move { machine.invitation().await }
        })
        .await?
        .map_err(|error| pairing_error(engine, &error))?;
    let token = invitation.to_string();
    if fresh {
        engine.abort_responder();
    }
    let build = {
        let engine_spawn = engine.clone();
        let machine_for_task = machine.clone();
        let token_for_guard = token.clone();
        let token_for_ceremony = token.clone();
        move || {
            let responder = ResponderGuard {
                engine: engine_spawn.clone(),
                token: token_for_guard,
            };
            spawn_ceremony(
                &engine_spawn,
                machine_for_task,
                Opening::Respond(invitation),
                ReportRule::Responder,
                token_for_ceremony,
                Some(responder),
                None,
            )
        }
    };
    engine.ensure_responder(&token, build);
    Ok(invitation_message(&token))
}

fn invitation_message(token: &str) -> String {
    let minutes = INVITATION_LIFETIME.as_secs() / 60;
    format!(
        "Invitation token (valid for {minutes} minutes):\n{token}\nPass it to the other owner, \
         who accepts it through their assistant. Both assistants then show a six-symbol code \
         and ask their owners to confirm."
    )
}

/// Whether a responder-side ceremony error reaches the owner: an expired invitation ends the
/// attempt with a report even when no one started pairing, while an idle opening wait stays quiet.
fn responder_error_reported(
    result: &Result<mahbot_peers::peer::Outcome, PairError>,
    attempted: bool,
) -> bool {
    if attempted {
        return true;
    }
    !matches!(
        result,
        Err(PairError::OpeningTimeout { .. } | PairError::InvitationSpent)
    ) && result.is_err()
}

/// Enter another machine's invitation and start the pairing ceremony.
pub(crate) fn accept(engine: &Arc<PeersEngine>, token: &str) -> Result<String> {
    let token = token.trim();
    let invitation = Invitation::parse(token).ok_or_else(|| {
        anyhow!(
            "that is not a valid invitation token — copy the whole `mahbot-invite:…` token from \
             the other owner's assistant"
        )
    })?;
    let Some(initiating) = engine.reserve_initiating(token) else {
        return Ok(
            "This invitation is already being paired — the ceremony is in progress; both owners \
             will be asked to compare the six-symbol code."
                .to_string(),
        );
    };
    if engine.invitation_consumed(token) {
        bail!(
            "this invitation was already used — ask the other owner for a fresh \
             `mahbot-invite:…` token"
        );
    }
    let machine = engine.ready_machine()?;
    require_beacon(engine)?;
    let handle = spawn_ceremony(
        engine,
        machine,
        Opening::Initiate(invitation),
        ReportRule::Always,
        token.to_string(),
        None,
        Some(initiating),
    );
    engine.prune_pairing_handles();
    engine.pairing_handles.lock().unwrap_poison().push(handle);
    Ok(
        "Invitation received — the pairing ceremony starts in the background. If the token is \
         valid, both owners will be asked to compare a six-symbol code and confirm; an invalid, \
         used, or expired token ends with a failure notice. Use `peers confirm` only after the \
         owner's explicit \"yes\", or `peers decline`."
            .to_string(),
    )
}

/// What a pending-confirmation selector resolved to.
enum PendingChoice {
    One(String),
    None,
    /// A selector was given, pending confirmations exist, but none matches it.
    NoMatch,
}

/// Pick one pending confirmation by fingerprint (full or an unambiguous prefix), or the single
/// pending one when `selector` is absent.
fn choose_pending(engine: &PeersEngine, selector: Option<&str>) -> Result<PendingChoice> {
    let pending = engine.pending.lock().unwrap_poison();
    if let Some(selector) = selector
        .map(str::trim)
        .filter(|selector| !selector.is_empty())
    {
        return match store::match_fingerprint(pending.keys().map(String::as_str), selector) {
            store::SelectorMatch::One(key) => Ok(PendingChoice::One(key.to_string())),
            store::SelectorMatch::None if pending.is_empty() => Ok(PendingChoice::None),
            store::SelectorMatch::None => Ok(PendingChoice::NoMatch),
            store::SelectorMatch::Many(many) => bail!(
                "more than one pending confirmation matches '{selector}': {} — give the full \
                 fingerprint",
                many.join(", ")
            ),
        };
    }
    let mut keys = pending.keys();
    match (keys.next(), keys.next()) {
        (None, _) => Ok(PendingChoice::None),
        (Some(one), None) => Ok(PendingChoice::One(one.clone())),
        _ => bail!(
            "more than one pairing confirmation is pending — name the peer's fingerprint: {}",
            pending
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

const NOTHING_PENDING: &str =
    "Nothing pending — the pairing attempt expired or was already answered. Nothing is paired.";

/// Answer the pending owner confirmation; `confirmed` true completes once both sides confirm,
/// false ends the attempt with nothing paired.
fn answer_pending(engine: &PeersEngine, selector: Option<&str>, confirmed: bool) -> Result<String> {
    let fingerprint = match choose_pending(engine, selector)? {
        PendingChoice::One(fingerprint) => fingerprint,
        PendingChoice::None => return Ok(NOTHING_PENDING.to_string()),
        PendingChoice::NoMatch => {
            let selector = selector.unwrap_or_default().trim();
            return Ok(format!(
                "No pairing confirmation is pending for '{selector}' — nothing matches that peer. \
                 Use `peers confirm` without a peer to answer a pending confirmation."
            ));
        }
    };
    let entry = engine.pending.lock().unwrap_poison().remove(&fingerprint);
    let Some(entry) = entry else {
        return Ok(NOTHING_PENDING.to_string());
    };
    let symbols = entry.symbols.clone();
    if confirmed {
        // Track the peer before the library resumes its ceremony: the library records the pair
        // right after this signal returns and may deliver its first message before the product
        // row is reconciled.
        engine
            .fence()
            .track_pairing_peer(entry.pairing_session, &fingerprint);
    }
    let _ = entry.sender.send(confirmed);
    if confirmed {
        Ok(format!(
            "Confirmed pairing with {fingerprint} (code {symbols}). Pairing completes once the \
             other owner also confirms; the outcome will arrive as a notice."
        ))
    } else {
        Ok(format!(
            "Declined pairing with {fingerprint} — nothing is paired. The outcome will arrive as \
             a notice."
        ))
    }
}

/// Answer the pending owner confirmation positively; pairing completes once both sides confirm.
pub(crate) fn confirm(engine: &PeersEngine, selector: Option<&str>) -> Result<String> {
    answer_pending(engine, selector, true)
}

/// Decline the pending owner confirmation; the attempt ends with nothing paired.
pub(crate) fn decline(engine: &PeersEngine, selector: Option<&str>) -> Result<String> {
    answer_pending(engine, selector, false)
}

/// Clear the library's attempt/failure lock for a peer whose repeated failures locked pairing.
/// Names the peer by selector, or the most recently attempted peer when omitted.
pub(crate) async fn unlock(engine: &Arc<PeersEngine>, selector: Option<&str>) -> Result<String> {
    let fingerprint = match selector
        .map(str::trim)
        .filter(|selector| !selector.is_empty())
    {
        Some(selector) => {
            if let Some(row) = store::find_peer(&engine.conn, selector).await? {
                row.fingerprint
            } else if let Some(fingerprint) =
                store::find_attempt_peer(&engine.conn, selector).await?
            {
                fingerprint
            } else if let Some(fingerprint) = Fingerprint::from_hex(&selector.to_ascii_lowercase())
            {
                fingerprint.to_string()
            } else {
                bail!(
                    "no paired peer or pairing attempt '{selector}' — give a paired peer's name \
                     or a fingerprint"
                )
            }
        }
        None => store::latest_attempt_peer(&engine.conn)
            .await?
            .ok_or_else(|| {
                anyhow!(
                    "no pairing attempt is recorded — give the peer's name or fingerprint to \
                     clear its pairing lock"
                )
            })?,
    };
    let parsed = Fingerprint::from_hex(&fingerprint)
        .ok_or_else(|| anyhow!("the recorded peer pointer is not a fingerprint: {fingerprint}"))?;
    let result = engine
        .with_machine(move |machine| {
            let by = rights::owner_person_name()?;
            match machine.rights().clear_attempt_lock(&parsed, by) {
                Ok(()) => Ok(true),
                Err(RightsError::Refused(Refusal::NotPaired)) => Ok(false),
                Err(error) => bail!("clearing the pairing lock failed: {error}"),
            }
        })
        .await?;
    if result {
        Ok(format!(
            "Pairing with {fingerprint} is not locked — a new pairing attempt with that peer can \
             start."
        ))
    } else {
        Ok(format!(
            "No pairing record exists for {fingerprint}, so no pairing lock is set — pairing \
             starts with an invitation."
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peers::engine::test_engine;
    use crate::util::UnwrapPoison;
    use std::time::Duration;

    fn pending(
        engine: &PeersEngine,
        fingerprint: &str,
        symbols: &str,
    ) -> tokio::sync::oneshot::Receiver<bool> {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        engine.pending.lock().unwrap_poison().insert(
            fingerprint.to_string(),
            PendingConfirmation {
                id: engine.next_confirmation_id.fetch_add(1, Ordering::SeqCst),
                symbols: symbols.to_string(),
                token: "test-token".to_string(),
                sender,
                pairing_session: 0,
            },
        );
        receiver
    }

    #[tokio::test]
    async fn confirm_and_decline_resolve_a_pending_pairing_once() {
        let (engine, tmp) = test_engine().await;
        assert!(
            confirm(&engine, None)
                .expect("nothing pending")
                .contains("Nothing pending")
        );
        let mut confirmed = pending(&engine, &"aa".repeat(32), "ABCDEF");
        let answer = confirm(&engine, None).expect("confirm");
        assert!(answer.contains("ABCDEF"), "{answer}");
        assert!(matches!(confirmed.try_recv(), Ok(true)));
        assert!(
            confirm(&engine, None)
                .expect("already answered")
                .contains("Nothing pending")
        );

        let mut declined = pending(&engine, &"bb".repeat(32), "GHIJKL");
        let answer = decline(&engine, Some("bbbb")).expect("decline by prefix");
        assert!(answer.contains("Declined"), "{answer}");
        assert!(matches!(declined.try_recv(), Ok(false)));
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn choose_pending_refuses_an_ambiguous_selector_and_tells_peers_apart() {
        let (engine, tmp) = test_engine().await;
        let _first = pending(&engine, &"aa".repeat(32), "AAAAAA");
        let _second = pending(&engine, &"ab".repeat(32), "BBBBBB");
        let error = confirm(&engine, None).expect_err("ambiguous").to_string();
        assert!(error.contains("more than one"), "{error}");
        let answer = confirm(&engine, Some("aa")).expect("unambiguous prefix");
        assert!(answer.contains("AAAAAA"), "{answer}");
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn a_selector_matching_no_pending_confirmation_says_so() {
        let (engine, tmp) = test_engine().await;
        let mut pending_answer = pending(&engine, &"aa".repeat(32), "AAAAAA");
        let answer = confirm(&engine, Some("zzzz")).expect("no matching confirmation");
        assert!(
            answer.contains("No pairing confirmation is pending"),
            "{answer}"
        );
        assert!(answer.contains("zzzz"), "{answer}");
        assert!(!answer.contains("Nothing pending"), "{answer}");
        let answer = decline(&engine, Some("zzzz")).expect("no matching confirmation");
        assert!(
            answer.contains("No pairing confirmation is pending"),
            "{answer}"
        );
        assert!(
            matches!(
                pending_answer.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            ),
            "a wrong selector leaves the pending confirmation untouched"
        );
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn invite_during_a_pending_confirmation_leaves_it_alone() {
        let (engine, tmp) = test_engine().await;
        let stub = || tokio::spawn(std::future::pending::<()>());
        assert!(engine.ensure_responder("test-token", stub));
        engine.mark_invitation_consumed("test-token");
        let mut answer = pending(&engine, &"cc".repeat(32), "ABCDEF");
        let reply = invite(&engine, false).await.expect("pairing in progress");
        assert!(reply.contains("already being paired"), "{reply}");
        assert!(
            matches!(
                answer.try_recv(),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty)
            ),
            "invite without fresh leaves the pending confirmation untouched"
        );
        engine.abort_responder();
        assert!(
            matches!(answer.try_recv(), Ok(false)),
            "replacing a pending pairing reports it as declined"
        );
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn an_active_invitation_is_shown_even_without_a_listener_or_beacon() {
        let (engine, tmp) = test_engine().await;
        let stub = || tokio::spawn(std::future::pending::<()>());
        assert!(engine.ensure_responder("mahbot-invite:abc", stub));
        let answer = invite(&engine, false)
            .await
            .expect("show the active invitation without a beacon or machine");
        assert!(answer.contains("mahbot-invite:abc"), "{answer}");
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[tokio::test]
    async fn unlock_propagates_an_ambiguous_attempt_selector() {
        let (engine, tmp) = test_engine().await;
        let machine = engine
            .open_machine(None)
            .await
            .expect("open the machine without a beacon");
        engine.set_machine(machine, 1, "https://example.invalid/beacon.json", false);
        store::record_peer_attempt(&engine.conn, &format!("aa{}", "11".repeat(31)))
            .await
            .expect("record first attempt");
        store::record_peer_attempt(&engine.conn, &format!("aa{}", "22".repeat(31)))
            .await
            .expect("record second attempt");
        let error = unlock(&engine, Some("aa"))
            .await
            .expect_err("ambiguous selector")
            .to_string();
        assert!(error.contains("ambiguous"), "{error}");
        engine.shutdown_now();
        drop(engine);
        drop(tmp);
    }

    #[test]
    fn an_expired_invitation_reports_to_the_owner() {
        let expired: Result<mahbot_peers::peer::Outcome, PairError> =
            Err(PairError::InvitationExpired);
        assert!(responder_error_reported(&expired, false));
        let timeout: Result<mahbot_peers::peer::Outcome, PairError> =
            Err(PairError::OpeningTimeout {
                after: Duration::from_secs(1),
            });
        assert!(!responder_error_reported(&timeout, false));
        assert!(responder_error_reported(&timeout, true));
    }
}
