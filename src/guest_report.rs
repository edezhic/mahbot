//! Guest capability reports: a guest's Assistant tells the owner that its user needed something the
//! guest toolset does not offer. A report is one-way — written down before it is routed, so a
//! restart cannot lose it — and nothing comes back to the guest; nothing is granted or promised.
//!
//! The ledger (`guest_reports` in `core.db`) is not an inbox: one row per report holding the
//! account, the local day and a digest of the text — never the text — and every write prunes the
//! days before, so it holds one day at most.
//!
//! Two limits ride on it: a day's cap per guest, and a refusal of a report identical to one the
//! same guest already filed that day (which does not spend the day). The tool's description
//! states neither — a refusal names the limit it hit.

use anyhow::Result;
use sha2::{Digest as _, Sha256};
use tracing::warn;

use crate::db;

/// The shortest report that says anything.
pub(crate) const MIN_REPORT_CHARS: usize = 15;

/// The longest that stays a report.
pub(crate) const MAX_REPORT_CHARS: usize = 1200;

/// Reports one guest may file per local day; a refusal names the limit it hit.
pub(crate) const DAILY_REPORT_CAP: i64 = 5;

/// The outcome the guest is told; only a durable hand-over earns "passed on".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Filed {
    Passed,
    Duplicate,
    OverCap,
    NotDelivered,
}

/// File one report from `sender` (the turn's own account, never a tool argument); any failure to
/// write it down is [`Filed::NotDelivered`].
pub(crate) async fn file(sender: &str, text: &str) -> Filed {
    file_with(
        sender,
        text,
        crate::agent::message_router::deliver_guest_report,
    )
    .await
}

/// [`file`] with the hand-over as a parameter, so a test can watch a failed delivery give the slot
/// back.
async fn file_with<F, Fut>(sender: &str, text: &str, deliver: F) -> Filed
where
    F: FnOnce(String) -> Fut,
    Fut: std::future::Future<Output = Result<()>>,
{
    let day = chrono::Local::now().format("%Y-%m-%d").to_string();
    let digest = digest(text);
    match record(sender, &day, &digest).await {
        Ok(Recorded::Slot) => {}
        Ok(Recorded::Duplicate) => return Filed::Duplicate,
        Ok(Recorded::OverCap) => return Filed::OverCap,
        Err(e) => {
            warn!(user = %sender, error = %e, "Guest report: could not record the report");
            return Filed::NotDelivered;
        }
    }
    if let Err(e) = deliver(render(sender, text)).await {
        warn!(
            user = %sender,
            error = %e,
            "Guest report: could not be made durable — not delivered",
        );
        // Nothing reached the Assistant, so the report must not spend the day.
        if let Err(e) = release(sender, &day, &digest).await {
            warn!(user = %sender, error = %e, "Guest report: could not release the day's slot");
        }
        return Filed::NotDelivered;
    }
    Filed::Passed
}

/// The ledger's verdict on one report.
enum Recorded {
    Slot,
    Duplicate,
    OverCap,
}

// One transaction: no other writer can slip a report between check and insert.
async fn record(sender: &str, day: &str, digest: &str) -> Result<Recorded> {
    let tx = crate::users::store().conn.begin_tx().await?;
    tx.execute(
        "DELETE FROM guest_reports WHERE day <> ?1",
        db::params![day],
    )
    .await?;
    let (filed, duplicate) = tx
        .execute_one(
            "SELECT COUNT(*), COALESCE(SUM(CASE WHEN digest = ?3 THEN 1 ELSE 0 END), 0) \
             FROM guest_reports WHERE user_name = ?1 AND day = ?2",
            db::params![sender, day, digest],
            |row| Ok::<_, turso::Error>((row.get::<i64>(0)?, row.get::<i64>(1)?)),
        )
        .await?;
    let recorded = if duplicate > 0 {
        Recorded::Duplicate
    } else if filed >= DAILY_REPORT_CAP {
        Recorded::OverCap
    } else {
        tx.execute(
            "INSERT INTO guest_reports (user_name, day, digest) VALUES (?1, ?2, ?3)",
            db::params![sender, day, digest],
        )
        .await?;
        Recorded::Slot
    };
    tx.commit().await?;
    Ok(recorded)
}

// Give the day's slot back when the report never reached the Assistant.
async fn release(sender: &str, day: &str, digest: &str) -> Result<()> {
    crate::users::store()
        .conn
        .execute(
            "DELETE FROM guest_reports WHERE user_name = ?1 AND day = ?2 AND digest = ?3",
            db::params![sender, day, digest],
        )
        .await?;
    Ok(())
}

// The duplicate check's identity: whitespace collapsed, so a re-sent copy is caught.
fn digest(text: &str) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    crate::util::hex_string(&Sha256::digest(normalized.as_bytes()))
}

// The notice the owner's Assistant receives; the report is escaped into the envelope, so it cannot
// imitate the framing.
fn render(sender: &str, text: &str) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt("guest_report.md"),
        &[
            ("{{sender}}", &crate::tools::envelope_attr(sender)),
            ("{{report}}", &escape_markup(text)),
        ],
    )
}

/// `text` with `&`, `<`, `>` and `[` neutralized, so a report cannot forge the envelope nor smuggle
/// a media marker into the owner's turn.
fn escape_markup(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('[', "&#91;")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An undelivered report is not "passed on" and spends no day: the slot goes back for a retry.
    #[tokio::test]
    async fn an_undelivered_report_spends_no_day() {
        crate::util::test::init_test_stores().await;
        let sender = "guest_report_undelivered";
        let text = "I need a calendar tool to schedule meetings with my team.";
        let fail = |_: String| async { anyhow::bail!("the router is unavailable") };

        assert_eq!(file_with(sender, text, fail).await, Filed::NotDelivered);
        // Nothing was left behind: the same report is neither a duplicate nor capped.
        assert_eq!(file_with(sender, text, fail).await, Filed::NotDelivered);

        let filed = crate::users::store()
            .conn
            .execute_one(
                "SELECT COUNT(*) FROM guest_reports WHERE user_name = ?1",
                db::params![sender],
                |row| row.get::<i64>(0),
            )
            .await
            .expect("read the ledger");
        assert_eq!(filed, 0, "the day's slot was given back");
    }
}
