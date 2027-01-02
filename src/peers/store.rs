//! The peer layer's product-side data: the rows of `peers`, `peer_outgoing`, `peer_outcomes`,
//! `peer_attempts`, `peer_forget_cleanup`, and the `peer_storage` table behind the library's
//! synchronous `Storage` interface (sealed at rest by `bridge`). Every function works on the shared
//! domain connection or a transaction guard; none holds a transaction across a library call.

use anyhow::{Context, Result, anyhow, bail};
use std::collections::HashSet;

use super::attachments::WireFile;
use crate::channels::contract::MediaMarkerKind;
use crate::db::{self, Connection, Row, TxGuard};

crate::define_store! {
    pub(crate) static PEERS: PeersStore,
    expect = "PEERS not initialized — call init_all_stores() first",
}

/// One paired peer's product-side contact record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PeerRow {
    pub fingerprint: String,
    pub name: Option<String>,
    pub description: String,
    /// The product-side mirror of the messaging right; the library's record is authoritative.
    pub messaging: bool,
}

/// Shown wherever a peer has no description yet.
pub(crate) const NO_DESCRIPTION: &str = "(no description)";

impl PeerRow {
    /// How the owner and the assistant see this peer: its name, or a short fingerprint when not
    /// named yet.
    #[must_use]
    pub(crate) fn display(&self) -> String {
        match self
            .name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        {
            Some(name) => name.to_string(),
            None => unnamed_peer_display(&self.fingerprint),
        }
    }

    /// The peer's description, or [`NO_DESCRIPTION`] when it has none.
    #[must_use]
    pub(crate) fn description_text(&self) -> String {
        let description = self.description.trim();
        if description.is_empty() {
            NO_DESCRIPTION.to_string()
        } else {
            description.to_string()
        }
    }

    /// What notices carry: the local name (if any) beside the full fingerprint, so the assistant
    /// can address the peer by fingerprint before it is named.
    #[must_use]
    pub(crate) fn name_or_fingerprint(&self) -> String {
        match self
            .name
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        {
            Some(name) => format!("{name} ({})", self.fingerprint),
            None => format!("unnamed peer ({})", self.fingerprint),
        }
    }
}

/// How a peer with no stored name is shown: a short fingerprint the owner can recognize.
#[must_use]
pub(crate) fn unnamed_peer_display(fingerprint: &str) -> String {
    let take = fingerprint.len().min(12);
    format!("unnamed peer {}…", &fingerprint[..take])
}

/// What a fingerprint selector resolved to against one candidate set.
pub(crate) enum SelectorMatch<'a> {
    One(&'a str),
    None,
    Many(Vec<&'a str>),
}

/// Match a fingerprint selector: an exact case-insensitive match first, then an unambiguous
/// case-insensitive prefix. Peer, attempt and pending-confirmation lookups share this one rule.
pub(crate) fn match_fingerprint<'a>(
    candidates: impl IntoIterator<Item = &'a str>,
    selector: &str,
) -> SelectorMatch<'a> {
    let selector = selector.trim().to_ascii_lowercase();
    if selector.is_empty() {
        return SelectorMatch::None;
    }
    let candidates: Vec<&'a str> = candidates.into_iter().collect();
    if let Some(exact) = candidates
        .iter()
        .copied()
        .find(|key| key.eq_ignore_ascii_case(&selector))
    {
        return SelectorMatch::One(exact);
    }
    let matches: Vec<&'a str> = candidates
        .into_iter()
        .filter(|key| key.to_ascii_lowercase().starts_with(&selector))
        .collect();
    match matches.len() {
        0 => SelectorMatch::None,
        1 => SelectorMatch::One(matches[0]),
        _ => SelectorMatch::Many(matches),
    }
}

const PEER_COLUMNS: &str = "fingerprint, name, description, messaging";

fn peer_from_row(row: &Row) -> Result<PeerRow> {
    Ok(PeerRow {
        fingerprint: row.get::<String>(0)?,
        name: row.get::<Option<String>>(1)?,
        description: row.get::<Option<String>>(2)?.unwrap_or_default(),
        messaging: row.get::<i64>(3)? != 0,
    })
}

/// One paired peer's product record by fingerprint.
pub(crate) async fn peer_by_fingerprint(
    conn: &Connection,
    fingerprint: &str,
) -> Result<Option<PeerRow>> {
    let sql = format!("SELECT {PEER_COLUMNS} FROM peers WHERE fingerprint = ?1");
    let rows = conn.query(&sql, db::params![fingerprint]).await?;
    rows.first().map(peer_from_row).transpose()
}

/// Every paired peer's product record, oldest first.
pub(crate) async fn list_peers(conn: &Connection) -> Result<Vec<PeerRow>> {
    let sql = format!("SELECT {PEER_COLUMNS} FROM peers ORDER BY created_at, fingerprint");
    let rows = conn.query(&sql, ()).await?;
    rows.iter().map(peer_from_row).collect()
}

/// Find a `--peer`/`peer` argument: a case-insensitive local name first, then a full fingerprint,
/// then an unambiguous fingerprint prefix; `None` when nothing matches, an error when a prefix is
/// ambiguous.
pub(crate) async fn find_peer(conn: &Connection, selector: &str) -> Result<Option<PeerRow>> {
    let selector = selector.trim();
    if selector.is_empty() {
        bail!("name a paired peer — its name or fingerprint; `peers list` shows them");
    }
    let peers = list_peers(conn).await?;
    let key = crate::util::caseless_name_key(selector);
    if let Some(peer) = peers.iter().find(|peer| {
        peer.name
            .as_deref()
            .is_some_and(|name| crate::util::caseless_name_key(name) == key)
    }) {
        return Ok(Some(peer.clone()));
    }
    match match_fingerprint(peers.iter().map(|peer| peer.fingerprint.as_str()), selector) {
        SelectorMatch::One(fingerprint) => Ok(peers
            .iter()
            .find(|peer| peer.fingerprint == fingerprint)
            .cloned()),
        SelectorMatch::None => Ok(None),
        SelectorMatch::Many(matches) => {
            let listed = peers
                .iter()
                .filter(|peer| matches.contains(&peer.fingerprint.as_str()))
                .map(PeerRow::name_or_fingerprint)
                .collect::<Vec<_>>()
                .join(", ");
            bail!("peer '{selector}' is ambiguous — it matches: {listed}")
        }
    }
}

/// The error every peer selector gives when it matches no paired peer.
pub(crate) fn no_paired_peer(selector: &str) -> anyhow::Error {
    anyhow!(
        "no paired peer '{selector}' — `peers list` shows the paired peers by name and \
         fingerprint"
    )
}

/// Resolve a paired peer argument, failing when nothing matches.
pub(crate) async fn resolve_peer(conn: &Connection, selector: &str) -> Result<PeerRow> {
    find_peer(conn, selector)
        .await?
        .ok_or_else(|| no_paired_peer(selector))
}

/// Ensure a paired peer has a product row; returns whether the row was created now.
pub(crate) async fn ensure_peer_row(conn: &Connection, fingerprint: &str) -> Result<bool> {
    let fingerprint = fingerprint.to_string();
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        let now = now.clone();
        Box::pin(async move {
            let changed = tx
                .execute(
                    "INSERT INTO peers (fingerprint, name, description, messaging, created_at, \
                     updated_at) VALUES (?1, NULL, '', 0, ?2, ?2) ON CONFLICT(fingerprint) DO NOTHING",
                    db::params![fingerprint, now],
                )
                .await?;
            Ok(changed > 0)
        })
    })
    .await
}

/// Mirror of the messaging right after a grant or revoke.
pub(crate) async fn set_peer_messaging(
    conn: &Connection,
    fingerprint: &str,
    on: bool,
) -> Result<()> {
    let fingerprint = fingerprint.to_string();
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        let now = now.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE peers SET messaging = ?2, updated_at = ?3 WHERE fingerprint = ?1",
                db::params![fingerprint, i64::from(on), now],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// The longest local peer name, in characters.
const MAX_PEER_NAME_CHARS: usize = 64;

/// Set or clear a peer's local name and description. `name` is trimmed and must stay short,
/// control-free and unique on this machine; an absent field is left untouched.
pub(crate) async fn update_peer(
    conn: &Connection,
    fingerprint: &str,
    name: Option<&str>,
    description: Option<&str>,
) -> Result<PeerRow> {
    let new_name = name.map(validate_peer_name).transpose()?;
    let description = description.map(str::to_string);
    let now = db::now();
    let fp = fingerprint.to_string();
    crate::db::write_tx(conn, move |tx| {
        let fp = fp.clone();
        let new_name = new_name.clone();
        let description = description.clone();
        let now = now.clone();
        Box::pin(async move {
            if let Some(name) = &new_name {
                let key = crate::util::caseless_name_key(name);
                let rows = tx
                    .query(
                        "SELECT name FROM peers WHERE name IS NOT NULL AND fingerprint <> ?1",
                        db::params![fp.clone()],
                    )
                    .await?;
                for row in &rows {
                    let existing: String = row.get(0)?;
                    if crate::util::caseless_name_key(&existing) == key {
                        bail!("another peer is already named '{name}' — peer names are unique on this machine");
                    }
                }
                tx.execute(
                    "UPDATE peers SET name = ?2, updated_at = ?3 WHERE fingerprint = ?1",
                    db::params![fp.clone(), name.clone(), now.clone()],
                )
                .await?;
            }
            if let Some(description) = &description {
                tx.execute(
                    "UPDATE peers SET description = ?2, updated_at = ?3 WHERE fingerprint = ?1",
                    db::params![fp.clone(), description.clone(), now],
                )
                .await?;
            }
            Ok(())
        })
    })
    .await?;
    peer_by_fingerprint(conn, fingerprint)
        .await?
        .ok_or_else(|| anyhow!("no paired peer with fingerprint {fingerprint}"))
}

fn validate_peer_name(raw: &str) -> Result<String> {
    let name = raw.trim();
    if name.is_empty() {
        bail!("a peer name cannot be empty");
    }
    let count = name.chars().count();
    if count > MAX_PEER_NAME_CHARS {
        bail!("a peer name is at most {MAX_PEER_NAME_CHARS} characters long");
    }
    if name.chars().any(char::is_control) {
        bail!("a peer name cannot contain control characters or line breaks");
    }
    Ok(name.to_string())
}

/// Record that a pairing attempt touched `fingerprint`; the latest row is the peer whose failure
/// lock `peers unlock` clears by default.
pub(crate) async fn record_peer_attempt(conn: &Connection, fingerprint: &str) -> Result<()> {
    let fingerprint = fingerprint.to_string();
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        let now = now.clone();
        Box::pin(async move {
            tx.upsert_row(
                "UPDATE peer_attempts SET last_at = ?2 WHERE peer = ?1",
                || db::params![fingerprint.clone(), now.clone()],
                "INSERT INTO peer_attempts (peer, last_at) VALUES (?1, ?2) \
                 ON CONFLICT(peer) DO NOTHING",
                db::params![fingerprint.clone(), now.clone()],
            )
            .await
            .map_err(|e| anyhow!("peer attempt write failed: {e:#}"))?;
            Ok(())
        })
    })
    .await
}

/// The most recently attempted peer, if any.
pub(crate) async fn latest_attempt_peer(conn: &Connection) -> Result<Option<String>> {
    let rows = conn
        .query(
            "SELECT peer FROM peer_attempts ORDER BY last_at DESC LIMIT 1",
            (),
        )
        .await?;
    rows.first()
        .map(|row| row.get::<String>(0).context("reading the peer attempt"))
        .transpose()
}

/// Find a pairing-attempt selector against the recorded attempts: a full fingerprint or an
/// unambiguous prefix; `None` when nothing matches, an error when a prefix is ambiguous.
pub(crate) async fn find_attempt_peer(conn: &Connection, selector: &str) -> Result<Option<String>> {
    let selector = selector.trim();
    if selector.is_empty() {
        bail!("name the peer by fingerprint or a unique prefix");
    }
    let rows = conn
        .query("SELECT peer FROM peer_attempts ORDER BY last_at DESC", ())
        .await?;
    let attempts: Vec<String> = rows
        .iter()
        .map(|row| row.get::<String>(0))
        .collect::<std::result::Result<_, _>>()?;
    match match_fingerprint(attempts.iter().map(String::as_str), selector) {
        SelectorMatch::One(peer) => Ok(Some(peer.to_string())),
        SelectorMatch::None => Ok(None),
        SelectorMatch::Many(many) => bail!(
            "the pairing-attempt selector '{selector}' is ambiguous — it matches: {}",
            many.join(", ")
        ),
    }
}

/// A row of `peer_outgoing`.
#[derive(Debug, Clone)]
pub(crate) struct OutgoingRow {
    pub id: String,
    pub envelope_id: Option<String>,
    pub state: String,
    pub created_at: String,
    pub settled_at: Option<String>,
}

impl OutgoingRow {
    /// Whether the library still carries this queued row's message: its wire id is in every known
    /// peer's queue.
    fn queued_in_library(&self, pending: &HashSet<String>) -> bool {
        self.state == "queued"
            && self
                .envelope_id
                .as_deref()
                .is_some_and(|wire| pending.contains(wire))
    }

    /// Whether this row still owns its durable attachment directory: a queued row the library
    /// carries, or one whose wire id was never recorded until its row retention expires.
    pub(crate) fn keeps_attachments(&self, pending: &HashSet<String>, cutoff: &str) -> bool {
        self.queued_in_library(pending)
            || (self.state == "queued"
                && self.envelope_id.is_none()
                && self.created_at.as_str() >= cutoff)
    }
}

/// Insert one queued outgoing message's text and durable attachment paths before the library
/// queues it; `attachments` is stored as one JSON array, or NULL when there are none.
pub(crate) async fn insert_outgoing(
    conn: &Connection,
    peer: &str,
    id: &str,
    text: &str,
    attachments: &[(String, MediaMarkerKind)],
) -> Result<()> {
    let peer = peer.to_string();
    let id = id.to_string();
    let text = text.to_string();
    let attachments = if attachments.is_empty() {
        None
    } else {
        let entries: Vec<WireFile> = attachments
            .iter()
            .map(|(path, kind)| WireFile::path(path.clone(), *kind))
            .collect();
        Some(serde_json::to_string(&entries)?)
    };
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let peer = peer.clone();
        let id = id.clone();
        let text = text.clone();
        let attachments = attachments.clone();
        let now = now.clone();
        Box::pin(async move {
            tx.execute(
                "INSERT INTO peer_outgoing (id, peer, text, attachments, state, created_at) \
                 VALUES (?1, ?2, ?3, ?4, 'queued', ?5)",
                db::params![id, peer, text, attachments, now],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// What product-side forget cleanup a peer still owes, kept durably across restarts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ForgetCleanup {
    /// The library pair is gone; its product records and files still need removal.
    Product,
    /// A stale ceremony recorded a library pair after the forget: erase the pair and its product
    /// records, and never reconcile it.
    ErasePair,
}

impl ForgetCleanup {
    fn as_str(self) -> &'static str {
        match self {
            Self::Product => "product",
            Self::ErasePair => "erase_pair",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        match raw {
            "product" => Ok(Self::Product),
            "erase_pair" => Ok(Self::ErasePair),
            other => Err(anyhow!("unknown peer forget cleanup kind '{other}'")),
        }
    }
}

/// Record the cleanup a forgotten peer still owes.
pub(crate) async fn mark_forget_cleanup(
    conn: &Connection,
    fingerprint: &str,
    cleanup: ForgetCleanup,
) -> Result<()> {
    let fingerprint = fingerprint.to_string();
    let kind = cleanup.as_str();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        Box::pin(async move {
            tx.upsert_row(
                "UPDATE peer_forget_cleanup SET cleanup = ?2 WHERE fingerprint = ?1",
                || db::params![fingerprint.clone(), kind],
                "INSERT INTO peer_forget_cleanup (fingerprint, cleanup) VALUES (?1, ?2) \
                 ON CONFLICT(fingerprint) DO NOTHING",
                db::params![fingerprint.clone(), kind],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// Drop a forgotten peer's cleanup marker once the cleanup finished.
#[cfg(test)]
pub(crate) async fn clear_forget_cleanup(conn: &Connection, fingerprint: &str) -> Result<()> {
    let fingerprint = fingerprint.to_string();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        Box::pin(async move {
            tx.execute(
                "DELETE FROM peer_forget_cleanup WHERE fingerprint = ?1",
                db::params![fingerprint],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// The cleanup a forgotten peer still owes, if any.
pub(crate) async fn forget_cleanup(
    conn: &Connection,
    fingerprint: &str,
) -> Result<Option<ForgetCleanup>> {
    let rows = conn
        .query(
            "SELECT cleanup FROM peer_forget_cleanup WHERE fingerprint = ?1",
            db::params![fingerprint],
        )
        .await?;
    let Some(raw) = rows.first().map(|row| row.get::<String>(0)).transpose()? else {
        return Ok(None);
    };
    Ok(Some(ForgetCleanup::parse(&raw)?))
}

/// Every peer that still has a durable forget cleanup marker, paired in the library or not.
pub(crate) async fn forget_cleanup_fingerprints(conn: &Connection) -> Result<Vec<String>> {
    let rows = conn
        .query("SELECT fingerprint FROM peer_forget_cleanup", ())
        .await?;
    let mut fingerprints = Vec::with_capacity(rows.len());
    for row in rows {
        fingerprints.push(row.get::<String>(0)?);
    }
    Ok(fingerprints)
}

/// What [`peer_forget_plan`] found for one peer: the ids whose files and outgoing rows belong to
/// it, for the caller's file cleanup and the purge transaction.
pub(crate) struct ForgetPlan {
    /// Outgoing row ids, including those referenced only by the peer's outcome rows.
    pub outgoing_ids: Vec<String>,
    /// The peer's incoming message `inbound_id`s, whose workspace uploads folders belong to it.
    pub inbound_ids: Vec<String>,
    /// Staging directories named by the peer's unfinished incoming preparations.
    pub staging_dirs: Vec<String>,
}

/// Attribute pre-130 queued rows that have no peer recorded to `fingerprint` when their wire id
/// is still in its library queue, so the forget plan finds their rows and attachment folders.
pub(crate) async fn adopt_legacy_outgoing(
    conn: &Connection,
    fingerprint: &str,
    wire_ids: &HashSet<String>,
) -> Result<()> {
    if wire_ids.is_empty() {
        return Ok(());
    }
    let rows = conn
        .query(
            "SELECT id, envelope_id FROM peer_outgoing \
             WHERE peer IS NULL AND envelope_id IS NOT NULL",
            (),
        )
        .await?;
    let mut adopt = Vec::new();
    for row in rows {
        let id: String = row.get(0)?;
        let envelope_id: Option<String> = row.get(1)?;
        if envelope_id.is_some_and(|wire| wire_ids.contains(&wire)) {
            adopt.push(id);
        }
    }
    if adopt.is_empty() {
        return Ok(());
    }
    let fingerprint = fingerprint.to_string();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        let adopt = adopt.clone();
        Box::pin(async move {
            for id in adopt {
                tx.execute(
                    "UPDATE peer_outgoing SET peer = ?2 WHERE id = ?1 AND peer IS NULL",
                    db::params![id, fingerprint.clone()],
                )
                .await?;
            }
            Ok(())
        })
    })
    .await
}

/// Collect the ids and directories whose files belong to one peer, without deleting anything.
/// The caller removes the files before erasing the rows, so a file failure leaves them for a retry.
pub(crate) async fn peer_forget_plan(conn: &Connection, fingerprint: &str) -> Result<ForgetPlan> {
    let mut outgoing_ids = Vec::new();
    let mut seen_outgoing = HashSet::new();
    let rows = conn
        .query(
            "SELECT id FROM peer_outgoing WHERE peer = ?1",
            db::params![fingerprint],
        )
        .await?;
    for row in rows {
        let id: String = row.get(0)?;
        if seen_outgoing.insert(id.clone()) {
            outgoing_ids.push(id);
        }
    }
    let rows = conn
        .query(
            "SELECT reference FROM peer_outcomes WHERE peer = ?1",
            db::params![fingerprint],
        )
        .await?;
    for row in rows {
        let reference: String = row.get(0)?;
        if seen_outgoing.insert(reference.clone()) {
            outgoing_ids.push(reference);
        }
    }
    let sender = crate::agent_messages::peer_sender(fingerprint);
    let rows = conn
        .query(
            "SELECT inbound_id, work FROM messages WHERE sender = ?1 AND inbound_id IS NOT NULL",
            db::params![sender],
        )
        .await?;
    let mut inbound_ids = Vec::new();
    let mut staging_dirs = Vec::new();
    for row in rows {
        let inbound_id: String = row.get(0)?;
        inbound_ids.push(inbound_id);
        if let Some(staging_dir) =
            super::inbound::staging_dir_from_work(row.get::<Option<String>>(1)?.as_deref())
        {
            staging_dirs.push(staging_dir);
        }
    }
    Ok(ForgetPlan {
        outgoing_ids,
        inbound_ids,
        staging_dirs,
    })
}

/// Whether any product-side record of `fingerprint` remains that a forget still owes a cleanup
/// pass for: its contact row, queued outgoing messages and delivery outcomes, or the earlier
/// pairing notice's dedupe id. Pairing attempts are not counted: every ceremony records one before
/// its owner confirms, so a brand-new pair always has an attempt row of its own.
pub(crate) async fn peer_has_records(conn: &Connection, fingerprint: &str) -> Result<bool> {
    let rows = conn
        .query(
            "SELECT (SELECT COUNT(*) FROM peers WHERE fingerprint = ?1) \
                  + (SELECT COUNT(*) FROM peer_outgoing WHERE peer = ?1) \
                  + (SELECT COUNT(*) FROM peer_outcomes WHERE peer = ?1) \
                  + (SELECT COUNT(*) FROM messages WHERE inbound_id = ?2)",
            db::params![fingerprint, format!("peer-paired:{fingerprint}")],
        )
        .await?;
    let count = rows
        .first()
        .ok_or_else(|| anyhow!("the peer record check returned no row"))?
        .get::<i64>(0)?;
    Ok(count > 0)
}

/// Clear the earlier pairing notice's dedupe id so a later pairing of `fingerprint` announces
/// again, while keeping the earlier notice in history.
pub(crate) async fn clear_pairing_notice_dedupe(
    conn: &Connection,
    fingerprint: &str,
) -> Result<()> {
    let fingerprint = fingerprint.to_string();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE messages SET inbound_id = NULL WHERE inbound_id = ?1",
                db::params![format!("peer-paired:{fingerprint}")],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// Erase every product-side record of one peer and its forget cleanup marker in one transaction:
/// its contact row, the outgoing rows and outcome references `plan` collected, delivery outcomes
/// and attempt row; the peer's conversation history and earlier pairing notice stay (its dedupe
/// id is cleared separately). Erasing the rows and clearing the marker together means a retry can
/// never observe the rows gone while the marker still claims cleanup is owed.
pub(crate) async fn purge_peer(
    conn: &Connection,
    fingerprint: &str,
    plan: &ForgetPlan,
) -> Result<()> {
    let fingerprint = fingerprint.to_string();
    let outgoing_ids = plan.outgoing_ids.clone();
    crate::db::write_tx(conn, move |tx| {
        let fingerprint = fingerprint.clone();
        let outgoing_ids = outgoing_ids.clone();
        Box::pin(async move { purge_peer_tx(tx, &fingerprint, &outgoing_ids).await })
    })
    .await
}

async fn purge_peer_tx(tx: &TxGuard<'_>, fingerprint: &str, outgoing_ids: &[String]) -> Result<()> {
    for id in outgoing_ids {
        tx.execute(
            "DELETE FROM peer_outgoing WHERE id = ?1",
            db::params![id.clone()],
        )
        .await?;
    }
    tx.execute(
        "DELETE FROM peer_outcomes WHERE peer = ?1",
        db::params![fingerprint],
    )
    .await?;
    tx.execute(
        "DELETE FROM peer_attempts WHERE peer = ?1",
        db::params![fingerprint],
    )
    .await?;
    tx.execute(
        "DELETE FROM peers WHERE fingerprint = ?1",
        db::params![fingerprint],
    )
    .await?;
    tx.execute(
        "DELETE FROM peer_forget_cleanup WHERE fingerprint = ?1",
        db::params![fingerprint],
    )
    .await?;
    Ok(())
}

/// Record the wire id the library minted for a queued message.
pub(crate) async fn mark_outgoing_queued(
    conn: &Connection,
    id: &str,
    envelope_id: &str,
) -> Result<()> {
    let id = id.to_string();
    let envelope_id = envelope_id.to_string();
    crate::db::write_tx(conn, move |tx| {
        let id = id.clone();
        let envelope_id = envelope_id.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE peer_outgoing SET envelope_id = ?2 WHERE id = ?1",
                db::params![id, envelope_id],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// Mark an outgoing message terminally failed.
pub(crate) async fn mark_outgoing_failed(conn: &Connection, id: &str) -> Result<()> {
    let id = id.to_string();
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let id = id.clone();
        let now = now.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE peer_outgoing SET state = 'failed', settled_at = ?2 WHERE id = ?1",
                db::params![id, now],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// The text and durable attachments behind a queued message's reference, for the library's
/// provider callback. A NULL or invalid attachments value reads as no attachments (legacy
/// text-only rows).
pub(crate) async fn outgoing_fields(
    conn: &Connection,
    id: &str,
) -> Result<Option<(String, Vec<(String, MediaMarkerKind)>)>> {
    let rows = conn
        .query(
            "SELECT text, attachments FROM peer_outgoing WHERE id = ?1",
            db::params![id],
        )
        .await?;
    let Some(row) = rows.first() else {
        return Ok(None);
    };
    let text = row.get::<String>(0)?;
    let raw = row.get::<Option<String>>(1)?;
    Ok(Some((text, parse_outgoing_attachments(raw.as_deref()))))
}

fn parse_outgoing_attachments(raw: Option<&str>) -> Vec<(String, MediaMarkerKind)> {
    raw.and_then(|raw| serde_json::from_str::<Vec<WireFile>>(raw).ok())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|file| Some((file.path?, file.kind.0)))
        .collect()
}

/// Every outgoing row, for the attachment-directory sweep.
pub(crate) async fn outgoing_rows(conn: &Connection) -> Result<Vec<OutgoingRow>> {
    let rows = conn
        .query(
            "SELECT id, envelope_id, state, created_at, settled_at FROM peer_outgoing",
            (),
        )
        .await?;
    rows.iter().map(outgoing_row).collect()
}

fn outgoing_row(row: &Row) -> Result<OutgoingRow> {
    Ok(OutgoingRow {
        id: row.get::<String>(0)?,
        envelope_id: row.get::<Option<String>>(1)?,
        state: row.get::<String>(2)?,
        created_at: row.get::<String>(3)?,
        settled_at: row.get::<Option<String>>(4)?,
    })
}

/// How long outbound message rows stay after they settle (or stop being queued).
pub(crate) const OUTGOING_RETENTION_SECS: i64 = 30 * 24 * 60 * 60;

/// Delete stale outbound rows: failed rows past retention, and queued rows past retention that
/// the library no longer carries (`pending` holds the wire ids still in every known peer's queue;
/// the caller skips this sweep when any queue could not be read).
pub(crate) async fn sweep_outgoing(
    conn: &Connection,
    cutoff: &str,
    pending: &HashSet<String>,
) -> Result<usize> {
    let rows = outgoing_rows(conn).await?;
    let mut doomed = Vec::new();
    for outgoing in rows {
        let settled = outgoing
            .settled_at
            .as_deref()
            .unwrap_or(&outgoing.created_at);
        let expired = settled < cutoff;
        if expired && !outgoing.queued_in_library(pending) {
            doomed.push(outgoing.id);
        }
    }
    if doomed.is_empty() {
        return Ok(0);
    }
    let count = doomed.len();
    crate::db::write_tx(conn, move |tx| {
        let doomed = doomed.clone();
        Box::pin(async move {
            for id in doomed {
                tx.execute("DELETE FROM peer_outgoing WHERE id = ?1", db::params![id])
                    .await?;
            }
            Ok(())
        })
    })
    .await?;
    Ok(count)
}

/// The admin Assistant's conversation as an insert needs it: its id and its personal-workspace
/// folder.
#[derive(Clone)]
pub(crate) struct AdminTarget {
    pub(crate) conversation: String,
    pub(crate) workspace: String,
}

impl AdminTarget {
    async fn resolve_tx(tx: &TxGuard<'_>) -> Result<Self> {
        let target =
            crate::agent_messages::assistant_conversation_tx(tx, crate::users::ADMIN_USER_NAME)
                .await?;
        let workspace = target.folder();
        Ok(Self {
            conversation: target.id,
            workspace,
        })
    }
}

/// The row and admin conversation one accepted incoming peer message was written to.
pub(crate) struct InsertedInbound {
    pub(crate) row_id: i64,
    pub(crate) conversation: String,
}

/// Insert one incoming peer message as an agent-addressed request row to the admin Assistant,
/// held `running` until the preparation step queues it. `inbound_id` makes the insert idempotent;
/// the admin conversation is resolved in the same transaction.
pub(crate) async fn insert_peer_inbound(
    conn: &Connection,
    sender: String,
    content: String,
    work: Option<serde_json::Value>,
    inbound_id: String,
) -> Result<Option<InsertedInbound>> {
    crate::db::write_tx(conn, move |tx| {
        let sender = sender.clone();
        let content = content.clone();
        let work = work.clone();
        let inbound_id = inbound_id.clone();
        Box::pin(async move {
            let target = AdminTarget::resolve_tx(tx).await?;
            let conversation = target.conversation.clone();
            let row_id = insert_admin_message_tx(
                tx,
                target,
                AdminMessage {
                    sender,
                    content,
                    channel: Some(super::PEER_CHANNEL.to_string()),
                    work,
                    inbound_id: Some(inbound_id),
                    status: crate::agent_messages::Status::Running,
                },
            )
            .await?;
            Ok(row_id.map(|row_id| InsertedInbound {
                row_id,
                conversation,
            }))
        })
    })
    .await
}

/// The row id already recorded for `inbound_id`, when one exists.
pub(crate) async fn row_by_inbound(conn: &Connection, inbound_id: &str) -> Result<Option<i64>> {
    let rows = conn
        .query(
            "SELECT id FROM messages WHERE inbound_id = ?1 LIMIT 1",
            db::params![inbound_id],
        )
        .await?;
    match rows.first() {
        Some(row) => Ok(Some(row.get::<i64>(0)?)),
        None => Ok(None),
    }
}

/// One row written into the admin Assistant's conversation.
struct AdminMessage {
    sender: String,
    content: String,
    channel: Option<String>,
    work: Option<serde_json::Value>,
    inbound_id: Option<String>,
    status: crate::agent_messages::Status,
}

async fn insert_admin_message_tx(
    tx: &TxGuard<'_>,
    target: AdminTarget,
    message: AdminMessage,
) -> Result<Option<i64>> {
    let admin = crate::users::ADMIN_USER_NAME;
    let mut msg = crate::agent_messages::NewMessage::new(
        target.conversation,
        message.sender,
        message.content,
    )
    .request(true)
    .workspace(target.workspace)
    .account(admin)
    .work(message.work)
    .inbound_id(message.inbound_id)
    .status(message.status);
    if let Some(channel) = message.channel {
        msg = msg.channel(channel);
    }
    crate::agent_messages::insert_tx(tx, &msg).await
}

/// Write a peer notice in `tx` the way an automation notification is written: `sender =
/// user:<admin>`, `is_request = true`, empty channel — absent from the owner's Home chat and
/// Telegram as a root, while the assistant's answer reaches the owner normally.
async fn insert_peer_notice_tx(
    tx: &TxGuard<'_>,
    content: String,
    inbound_id: Option<String>,
) -> Result<Option<String>> {
    let admin = crate::users::ADMIN_USER_NAME;
    let target = AdminTarget::resolve_tx(tx).await?;
    let conversation = target.conversation.clone();
    insert_admin_message_tx(
        tx,
        target,
        AdminMessage {
            sender: crate::agent_messages::user_sender(admin),
            content,
            channel: None,
            work: None,
            inbound_id,
            status: crate::agent_messages::Status::Queued,
        },
    )
    .await
    .map(|inserted| inserted.map(|_| conversation))
}

/// Write an idempotent peer notice into the admin Assistant's conversation (`inbound_id`).
pub(crate) async fn insert_peer_notice(
    conn: &Connection,
    content: String,
    inbound_id: Option<String>,
) -> Result<Option<String>> {
    crate::db::write_tx(conn, move |tx| {
        let content = content.clone();
        let inbound_id = inbound_id.clone();
        Box::pin(async move { insert_peer_notice_tx(tx, content, inbound_id).await })
    })
    .await
}

/// One terminal delivery outcome still owing the owner a notice.
#[derive(Debug, Clone)]
pub(crate) struct PendingOutcome {
    pub peer: String,
    pub wire_id: String,
    pub reference: String,
    pub reason: String,
}

/// Record a terminal outcome durably before its notice is written: a later failure only retries
/// this row instead of losing the outcome.
pub(crate) async fn enqueue_outcome(
    conn: &Connection,
    peer: &str,
    wire_id: &str,
    reference: &str,
    reason: &str,
) -> Result<()> {
    let peer = peer.to_string();
    let wire_id = wire_id.to_string();
    let reference = reference.to_string();
    let reason = reason.to_string();
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let (peer, wire_id, reference, reason, now) = (
            peer.clone(),
            wire_id.clone(),
            reference.clone(),
            reason.clone(),
            now.clone(),
        );
        Box::pin(async move {
            tx.execute(
                "INSERT INTO peer_outcomes (peer, wire_id, reference, reason, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(peer, wire_id) DO NOTHING",
                db::params![peer, wire_id, reference, reason, now],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// Delete one outcome row that will never produce a notice.
pub(crate) async fn delete_outcome(conn: &Connection, peer: &str, wire_id: &str) -> Result<()> {
    let peer = peer.to_string();
    let wire_id = wire_id.to_string();
    crate::db::write_tx(conn, move |tx| {
        let peer = peer.clone();
        let wire_id = wire_id.clone();
        Box::pin(async move {
            tx.execute(
                "DELETE FROM peer_outcomes WHERE peer = ?1 AND wire_id = ?2",
                db::params![peer, wire_id],
            )
            .await?;
            Ok(())
        })
    })
    .await
}

/// Every outcome still awaiting its notice, oldest first.
pub(crate) async fn pending_outcomes(conn: &Connection) -> Result<Vec<PendingOutcome>> {
    let rows = conn
        .query(
            "SELECT peer, wire_id, reference, reason FROM peer_outcomes \
             ORDER BY created_at, peer, wire_id",
            (),
        )
        .await?;
    rows.iter()
        .map(|row| {
            Ok(PendingOutcome {
                peer: row.get::<String>(0)?,
                wire_id: row.get::<String>(1)?,
                reference: row.get::<String>(2)?,
                reason: row.get::<String>(3)?,
            })
        })
        .collect()
}

/// Settle one outcome in a single transaction: mark its outgoing row failed, insert the
/// deduplicated owner notice, and drop the queued outcome. Returns the conversation to wake when
/// the notice row was inserted.
pub(crate) async fn settle_outcome(
    conn: &Connection,
    outcome: &PendingOutcome,
    notice_content: String,
    inbound_id: String,
) -> Result<Option<String>> {
    let outcome = outcome.clone();
    let now = db::now();
    crate::db::write_tx(conn, move |tx| {
        let outcome = outcome.clone();
        let notice_content = notice_content.clone();
        let inbound_id = inbound_id.clone();
        let now = now.clone();
        Box::pin(async move {
            tx.execute(
                "UPDATE peer_outgoing SET state = 'failed', settled_at = ?2 WHERE id = ?1",
                db::params![outcome.reference.clone(), now],
            )
            .await?;
            let wake = insert_peer_notice_tx(tx, notice_content, Some(inbound_id)).await?;
            tx.execute(
                "DELETE FROM peer_outcomes WHERE peer = ?1 AND wire_id = ?2",
                db::params![outcome.peer.clone(), outcome.wire_id.clone()],
            )
            .await?;
            Ok(wake)
        })
    })
    .await
}

/// The raw `peer_storage` value for `key` (still sealed; `bridge` opens it).
pub(crate) async fn storage_get(conn: &Connection, key: &str) -> Result<Option<Vec<u8>>> {
    let rows = conn
        .query(
            "SELECT value FROM peer_storage WHERE key = ?1",
            db::params![key],
        )
        .await?;
    rows.first().map(blob_column).transpose()
}

fn blob_column(row: &Row) -> Result<Vec<u8>> {
    row.get::<Vec<u8>>(0)
        .context("peer_storage.value is not a blob")
}

/// Replace one raw `peer_storage` value (sealed by `bridge`).
pub(crate) async fn storage_put(conn: &Connection, key: &str, value: Vec<u8>) -> Result<()> {
    let key = key.to_string();
    crate::db::write_tx(conn, move |tx| {
        let key = key.clone();
        let value = value.clone();
        Box::pin(async move {
            tx.upsert_row(
                "UPDATE peer_storage SET value = ?2 WHERE key = ?1",
                || db::params![key.clone(), value.clone()],
                "INSERT INTO peer_storage (key, value) VALUES (?1, ?2) \
                 ON CONFLICT(key) DO NOTHING",
                db::params![key.clone(), value.clone()],
            )
            .await
            .map_err(|e| anyhow!("peer storage write failed: {e:#}"))?;
            Ok(())
        })
    })
    .await
}

/// Delete one raw `peer_storage` value; deleting an absent key succeeds.
pub(crate) async fn storage_delete(conn: &Connection, key: &str) -> Result<()> {
    let key = key.to_string();
    crate::db::write_tx(conn, move |tx| {
        let key = key.clone();
        Box::pin(async move {
            tx.execute("DELETE FROM peer_storage WHERE key = ?1", db::params![key])
                .await?;
            Ok(())
        })
    })
    .await
}

/// Every raw `peer_storage` key starting with `prefix`, in no guaranteed order.
pub(crate) async fn storage_list(conn: &Connection, prefix: &str) -> Result<Vec<String>> {
    let rows = conn
        .query(
            "SELECT key FROM peer_storage WHERE substr(key, 1, length(?1)) = ?1",
            db::params![prefix],
        )
        .await?;
    let mut keys = Vec::with_capacity(rows.len());
    for row in &rows {
        keys.push(row.get::<String>(0)?);
    }
    Ok(keys)
}

#[cfg(test)]
impl PeersStore {
    async fn insert_outgoing_raw(
        conn: &Connection,
        id: &str,
        text: &str,
        state: &str,
        wire: Option<&str>,
        created_at: &str,
    ) -> Result<()> {
        conn.execute(
            "INSERT INTO peer_outgoing (id, text, envelope_id, state, created_at, settled_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?5)",
            db::params![id, text, wire, state, created_at],
        )
        .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn peer_rows_carry_local_names_descriptions_and_rights_mirror() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let fp = "cc".repeat(32);
        assert!(ensure_peer_row(&store.conn, &fp).await.unwrap());
        assert!(!ensure_peer_row(&store.conn, &fp).await.unwrap());
        let unnamed = resolve_peer(&store.conn, &fp[..8]).await.unwrap();
        assert_eq!(unnamed.fingerprint, fp);
        assert!(unnamed.name.is_none());
        assert!(unnamed.display().starts_with("unnamed peer"));
        assert_eq!(unnamed.description_text(), NO_DESCRIPTION);

        let updated = update_peer(
            &store.conn,
            &fp,
            Some("Alice"),
            Some("other owner's machine; work questions only"),
        )
        .await
        .unwrap();
        assert_eq!(updated.name.as_deref(), Some("Alice"));
        assert_eq!(
            updated.description,
            "other owner's machine; work questions only"
        );
        assert_eq!(
            resolve_peer(&store.conn, "alice")
                .await
                .unwrap()
                .fingerprint,
            fp
        );

        let other = "dd".repeat(32);
        ensure_peer_row(&store.conn, &other).await.unwrap();
        let clash = update_peer(&store.conn, &other, Some("alice"), None).await;
        assert!(clash.is_err(), "names are unique case-insensitively");
        update_peer(&store.conn, &fp, Some("Алиса"), None)
            .await
            .expect("a Cyrillic name");
        assert!(
            update_peer(&store.conn, &other, Some("алиса"), None)
                .await
                .is_err(),
            "Cyrillic case variants clash too"
        );
        update_peer(&store.conn, &other, Some("Пётр"), None)
            .await
            .expect("another Cyrillic name");
        assert_eq!(
            resolve_peer(&store.conn, "пётр")
                .await
                .expect("caseless Cyrillic lookup")
                .fingerprint,
            other
        );
        assert!(
            update_peer(&store.conn, &other, Some("   "), None)
                .await
                .is_err()
        );
        assert!(resolve_peer(&store.conn, "nobody").await.is_err());

        set_peer_messaging(&store.conn, &fp, true).await.unwrap();
        let row = peer_by_fingerprint(&store.conn, &fp)
            .await
            .unwrap()
            .unwrap();
        assert!(row.messaging);

        record_peer_attempt(&store.conn, &fp).await.unwrap();
        assert_eq!(
            latest_attempt_peer(&store.conn).await.unwrap(),
            Some(fp.clone())
        );
        assert_eq!(
            find_attempt_peer(&store.conn, &fp[..8]).await.unwrap(),
            Some(fp.clone())
        );
    }

    #[test]
    fn fingerprint_selector_matches_exact_or_unique_prefix_case_insensitively() {
        let keys = ["aa11", "aa22", "bb"];
        assert!(matches!(
            match_fingerprint(keys, "BB"),
            SelectorMatch::One("bb")
        ));
        assert!(matches!(
            match_fingerprint(keys, "aa1"),
            SelectorMatch::One("aa11")
        ));
        assert!(matches!(
            match_fingerprint(keys, "aa"),
            SelectorMatch::Many(_)
        ));
        assert!(matches!(match_fingerprint(keys, "zz"), SelectorMatch::None));
        assert!(matches!(match_fingerprint(keys, " "), SelectorMatch::None));
    }
    #[tokio::test]
    async fn outgoing_sweep_keeps_queued_rows_the_library_still_holds() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let now = chrono::Utc::now();
        let old = (now - chrono::Duration::seconds(OUTGOING_RETENTION_SECS + 10)).to_rfc3339();
        let cutoff = (now - chrono::Duration::seconds(OUTGOING_RETENTION_SECS)).to_rfc3339();
        for (id, state, wire) in [
            ("delivered-old", "queued", Some("wire-old")),
            ("queued-pending", "queued", Some("wire-pending")),
            ("failed-old", "failed", Some("wire-failed")),
        ] {
            PeersStore::insert_outgoing_raw(&store.conn, id, "text", state, wire, &old)
                .await
                .unwrap();
        }
        let pending: HashSet<String> = ["wire-pending".to_string()].into_iter().collect();
        let removed = sweep_outgoing(&store.conn, &cutoff, &pending)
            .await
            .unwrap();
        assert_eq!(removed, 2);
        let ids: Vec<String> = store
            .conn
            .query("SELECT id FROM peer_outgoing ORDER BY id", ())
            .await
            .unwrap()
            .iter()
            .map(|row| row.get::<String>(0).unwrap())
            .collect();
        assert_eq!(ids, vec!["queued-pending".to_string()]);
    }

    #[tokio::test]
    async fn outgoing_fields_round_trip_attachments_and_read_legacy_rows() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = PeersStore::open(tmp.path())
            .await
            .expect("open peers store");
        let attached = vec![
            (
                "/root/peers/outgoing/ref-1/a.png".to_string(),
                MediaMarkerKind::Image,
            ),
            (
                "/root/peers/outgoing/ref-1/b.txt".to_string(),
                MediaMarkerKind::File,
            ),
        ];
        insert_outgoing(&store.conn, &"aa".repeat(32), "ref-1", "hi", &attached)
            .await
            .unwrap();
        let fields = outgoing_fields(&store.conn, "ref-1")
            .await
            .unwrap()
            .expect("row");
        assert_eq!(fields, ("hi".to_string(), attached));
        PeersStore::insert_outgoing_raw(
            &store.conn,
            "ref-legacy",
            "old",
            "queued",
            None,
            "2026-01-01T00:00:00Z",
        )
        .await
        .unwrap();
        let legacy = outgoing_fields(&store.conn, "ref-legacy")
            .await
            .unwrap()
            .expect("legacy row");
        assert_eq!(legacy, ("old".to_string(), Vec::new()));
    }
}
