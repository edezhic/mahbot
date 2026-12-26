//! Durable acceptance of inbound messages for channels without an intake ledger.
//!
//! A message a channel accepts is written here before it is handed to the pipeline and removed
//! only once the pipeline has durably accepted it, so a stop between the two replays it at boot
//! instead of losing it. Deduplication is by envelope identity, never by content.

use tracing::warn;

use crate::channels::contract::ChannelMessage;
use crate::db;

/// Record `msg` as durably accepted, stamping its `inbound_id`; `Ok(None)` when the domain store
/// is not initialized (no ledger to write into).
pub(crate) async fn accept(msg: &mut ChannelMessage) -> anyhow::Result<Option<String>> {
    let Some(store) = crate::session::SESSIONS.get() else {
        return Ok(None);
    };
    let id = crate::generate_id();
    let payload = serde_json::to_string(msg)?;
    store
        .conn
        .execute(
            "INSERT INTO inbound_messages (id, channel, payload, created_at) \
             VALUES (?1, ?2, ?3, ?4)",
            db::params![
                id.as_str(),
                msg.channel.as_str(),
                payload.as_str(),
                db::now()
            ],
        )
        .await?;
    msg.inbound_id = Some(id.clone());
    Ok(Some(id))
}

/// Every message accepted for `channel` still awaiting durable acceptance by the pipeline, oldest
/// first. A payload that cannot be decoded can never be replayed, so its row is dropped.
pub(crate) async fn take_all(channel: &str) -> Vec<(String, ChannelMessage)> {
    let Some(store) = crate::session::SESSIONS.get() else {
        return Vec::new();
    };
    let rows = match store
        .conn
        .query(
            "SELECT id, payload FROM inbound_messages WHERE channel = ?1 \
             ORDER BY created_at ASC, id ASC",
            db::params![channel],
        )
        .await
    {
        Ok(rows) => rows,
        Err(err) => {
            warn!(%err, "Inbound: could not read accepted messages");
            return Vec::new();
        }
    };
    let mut messages = Vec::with_capacity(rows.len());
    for row in rows {
        let id = match row.get::<String>(0) {
            Ok(id) => id,
            Err(err) => {
                warn!(%err, "Inbound: an accepted message has no readable id — skipped");
                continue;
            }
        };
        let payload = match row.get::<String>(1) {
            Ok(payload) => payload,
            Err(err) => {
                warn!(id = %id, %err, "Inbound: an accepted message has no readable payload — dropped");
                if let Err(e) = remove(&id).await {
                    warn!(id = %id, error = %e, "Inbound: could not drop an unreadable row");
                }
                continue;
            }
        };
        match serde_json::from_str::<ChannelMessage>(&payload) {
            Ok(msg) => messages.push((id, msg)),
            Err(err) => {
                warn!(id = %id, %err, "Inbound: an accepted message could not be decoded — dropped");
                if let Err(e) = remove(&id).await {
                    warn!(id = %id, error = %e, "Inbound: could not drop an undecodable row");
                }
            }
        }
    }
    messages
}

/// Drop the acceptance record once the pipeline has durably accepted it.
pub(crate) async fn remove(id: &str) -> anyhow::Result<()> {
    let Some(store) = crate::session::SESSIONS.get() else {
        return Ok(());
    };
    store
        .conn
        .execute(
            "DELETE FROM inbound_messages WHERE id = ?1",
            db::params![id],
        )
        .await?;
    Ok(())
}

/// Drop the acceptance record inside the caller's transaction.
pub(crate) async fn remove_tx(tx: &crate::db::TxGuard<'_>, id: &str) -> anyhow::Result<()> {
    tx.execute(
        "DELETE FROM inbound_messages WHERE id = ?1",
        db::params![id],
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::contract::ReplyReference;

    #[tokio::test]
    async fn an_accepted_message_round_trips_until_removed() {
        crate::util::test::init_test_stores().await;
        let mut msg = ChannelMessage::new("admin", "gui", "hello");
        msg.reply_target = "admin".to_string();
        msg.reply_reference = Some(ReplyReference::new("author", "snippet"));
        msg.parts = vec![ChannelMessage::new("admin", "gui", "part")];
        let id = accept(&mut msg)
            .await
            .expect("accept the message")
            .expect("the store records it");
        assert_eq!(msg.inbound_id.as_deref(), Some(id.as_str()));

        let (found, decoded) = take_all("gui")
            .await
            .into_iter()
            .find(|(row_id, _)| row_id == &id)
            .expect("the accepted message is listed");
        assert_eq!(found, id);
        assert_eq!(decoded.content, "hello");
        assert_eq!(decoded.reply_target, "admin");
        assert_eq!(decoded.parts.len(), 1);
        assert_eq!(
            decoded.reply_reference.as_ref().map(|r| r.author.as_str()),
            Some("author")
        );

        remove(&id).await.expect("remove the acceptance record");
        assert!(
            take_all("gui")
                .await
                .iter()
                .all(|(row_id, _)| row_id != &id),
            "a removed record is no longer replayed"
        );
    }
}
