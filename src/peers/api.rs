//! The `peers` tool and `mahbot peers` CLI share these operations: one implementation behind both
//! faces, against an instance's database and peer engine.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use mahbot_peers::identity::Fingerprint;
use mahbot_peers::peer::{MAX_BODY_BYTES, Machine, Recovery};

use crate::db::Connection;

use super::RIGHT_LABEL;
use super::engine::{self, PeersEngine};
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

    /// List paired peers: name, fingerprint, description, «переписка» and connection state.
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
            let (state, messaging) = peer_list_state(peer, &live);
            lines.push(format!(
                "{} — {}\n  description: {}\n  rights: {RIGHT_LABEL}: {}\n  state: {state}",
                peer.display(),
                peer.fingerprint,
                peer.description_text(),
                if messaging { "on" } else { "off" }
            ));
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
        let updated = store::update_peer(&self.conn, &row.fingerprint, name, description).await?;
        Ok(format!(
            "Peer {} is now: name {}; description: {}",
            updated.fingerprint,
            updated.display(),
            updated.description_text()
        ))
    }

    /// Grant «переписка» to a paired peer.
    pub(crate) async fn grant(&self, peer: &str, right: Option<&str>) -> Result<String> {
        rights::validate_right_selector(right)?;
        let row = store::resolve_peer(&self.conn, peer).await?;
        let fingerprint = parse_fingerprint(&row)?;
        let engine = self.require_engine()?;
        engine
            .with_machine(move |machine| {
                let pair_rights = machine.rights();
                let pair = rights::ensure_bound_pair(pair_rights, &fingerprint)?;
                rights::grant_messaging_right(pair_rights, &pair)
            })
            .await?;
        self.update_messaging_mirror(&row, true, "granted").await;
        Ok(format!(
            "Granted «{RIGHT_LABEL}» to {} — the peer may send text messages to this machine.",
            row.display()
        ))
    }

    /// Revoke «переписка» from a paired peer.
    pub(crate) async fn revoke(&self, peer: &str, right: Option<&str>) -> Result<String> {
        rights::validate_right_selector(right)?;
        let row = store::resolve_peer(&self.conn, peer).await?;
        let fingerprint = parse_fingerprint(&row)?;
        let engine = self.require_engine()?;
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
                "Revoked «{RIGHT_LABEL}» from {} — the peer can no longer send text messages to \
                 this machine. Granting it again re-allows them.",
                row.display()
            ))
        } else {
            Ok(format!(
                "«{RIGHT_LABEL}» was already off for {}.",
                row.display()
            ))
        }
    }

    /// Update the product-side mirror of the «переписка» right after the library already changed
    /// it: a failed mirror write is logged, not reported as failure of the already-applied change.
    async fn update_messaging_mirror(&self, row: &PeerRow, messaging: bool, change: &str) {
        if let Err(error) = store::set_peer_messaging(&self.conn, &row.fingerprint, messaging).await
        {
            tracing::warn!(
                peer = %row.fingerprint,
                error = %error,
                change,
                "the «{RIGHT_LABEL}» right was changed in the peer library but its local mirror \
                 was not updated"
            );
        }
    }

    /// Send a text message to a paired peer; success means queued for delivery.
    pub(crate) async fn send(&self, peer: &str, text: &str) -> Result<String> {
        if text.trim().is_empty() {
            bail!("the message text is empty");
        }
        if text.len() > MAX_BODY_BYTES {
            bail!(
                "the message is {} bytes; the peer library's text limit is {MAX_BODY_BYTES} bytes",
                text.len()
            );
        }
        let row = store::resolve_peer(&self.conn, peer).await?;
        let fingerprint = parse_fingerprint(&row)?;
        let engine = self.require_engine()?;
        let machine = engine.ready_machine()?;
        let reference = format!("{:032x}", rand::random::<u128>());
        store::insert_outgoing(&self.conn, &reference, text).await?;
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
                Ok(format!(
                    "Message to {} queued for delivery (peer message id {}). Success means queued; \
                     a terminal failure will arrive as a notice.",
                    row.display(),
                    envelope.wire_id()
                ))
            }
            Err(error) => {
                let _ = store::mark_outgoing_failed(&self.conn, &reference).await;
                Err(anyhow!("sending to {} failed: {error}", row.display()))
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

/// One paired peer's library-reported state.
struct LivePeer {
    state: String,
    messaging: bool,
}

/// One peer's `(state, messaging)` for the list: its live state when the listener reports it,
/// the stored mirror and a reason otherwise.
fn peer_list_state(
    peer: &PeerRow,
    live: &Result<HashMap<String, LivePeer>, String>,
) -> (String, bool) {
    match live {
        Ok(states) => states.get(&peer.fingerprint).map_or_else(
            || {
                (
                    "not in the peer listener's paired set — stored state only".to_string(),
                    peer.messaging,
                )
            },
            |found| (found.state.clone(), found.messaging),
        ),
        Err(reason) => (format!("{reason} — stored state only"), peer.messaging),
    }
}

async fn collect_live_states(machine: Arc<Machine>) -> Result<HashMap<String, LivePeer>> {
    tokio::task::spawn_blocking(move || {
        let mut live = HashMap::new();
        let state = machine.state();
        for paired in state.peers {
            let fingerprint = paired.peer.to_string();
            let state_text = match machine.peer(&paired.peer) {
                Ok(peer) => match peer.state() {
                    Some(peer_state) => {
                        let mut text = recovery_label(&peer_state.recovery);
                        if let Some(trouble) = &paired.trouble {
                            let _ = write!(text, "; trouble: {trouble}");
                        }
                        text
                    }
                    None => "stopped".to_string(),
                },
                Err(refusal) => format!("unavailable: {refusal}"),
            };
            let messaging = rights::peer_messaging_live(&machine, &paired.peer)?;
            live.insert(
                fingerprint,
                LivePeer {
                    state: state_text,
                    messaging,
                },
            );
        }
        Ok::<_, anyhow::Error>(live)
    })
    .await
    .map_err(|error| anyhow!("the peer state task failed: {error}"))?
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
        assert!(listed.contains(RIGHT_LABEL), "{listed}");
        assert!(listed.contains("peers unavailable"), "{listed}");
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
}
