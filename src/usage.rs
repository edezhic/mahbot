//! Daily usage accounting: permanent per-day aggregates of LLM tokens and paid media output.
//!
//! Unlike the diagnostic telemetry queue ([`crate::telemetry`]), a delta is written to the logs
//! store before the successful call returns — nothing is queued, dropped under load or lost on a
//! restart. A write failure is logged and never fails the call that earned it. The aggregates are
//! read only through `mahbot debug --db logs` SQL and are never pruned by log retention.

use crate::ChatRequestMeta;
use crate::ProviderUsage;
use crate::db;
use anyhow::Context;

const UPDATE_USAGE_SQL: &str = "UPDATE usage_daily SET \
    input_tokens = input_tokens + ?5, \
    output_tokens = output_tokens + ?6, \
    cached_input_tokens = cached_input_tokens + ?7, \
    image_count = image_count + ?8, \
    video_seconds = video_seconds + ?9 \
    WHERE day = ?1 AND model = ?2 AND role = ?3 AND user_name = ?4";

const INSERT_USAGE_SQL: &str = "INSERT INTO usage_daily \
    (day, model, role, user_name, input_tokens, output_tokens, cached_input_tokens, \
     image_count, video_seconds) \
    VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9) \
    ON CONFLICT(day, model, role, user_name) DO NOTHING";

/// One increment to one aggregate row.
#[derive(Debug, Clone)]
pub(crate) struct UsageDelta {
    pub day: String,
    pub model: String,
    pub role: String,
    pub user: String,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_input_tokens: u64,
    pub image_count: u64,
    pub video_seconds: f64,
}

/// The host-local calendar day a response completed on.
pub(crate) fn local_day() -> String {
    chrono::Local::now().format("%Y-%m-%d").to_string()
}

/// The user account is recorded only for the Assistant role; every other role leaves it empty.
fn user_for(role: &str, user: String) -> String {
    if role == crate::Role::Assistant.as_str() {
        user
    } else {
        String::new()
    }
}

/// Attribution of the running tool call: its role label (a custom role's own name, `cli` on the
/// command line) and the acting account (recorded by [`record_images`] / [`record_video`] only for
/// the Assistant role).
pub(crate) fn media_attribution() -> (String, String) {
    (
        crate::agent::tool_usage_role(),
        crate::agent::tool_user_name(),
    )
}

/// Account one successful provider response's token counts. `None` usage is not counted; a partial
/// usage object counts its present fields and treats the rest as zero.
pub(crate) async fn record_llm(model: &str, meta: &ChatRequestMeta, usage: Option<&ProviderUsage>) {
    let Some(usage) = usage else {
        return;
    };
    let role = meta
        .usage_role
        .as_deref()
        .unwrap_or(meta.role.as_str())
        .to_string();
    let delta = UsageDelta {
        day: local_day(),
        model: model.to_string(),
        user: user_for(&role, meta.usage_user.clone()),
        role,
        input_tokens: usage.input_tokens.unwrap_or(0),
        output_tokens: usage.output_tokens.unwrap_or(0),
        cached_input_tokens: usage.cached_input_tokens.unwrap_or(0),
        image_count: 0,
        video_seconds: 0.0,
    };
    write(delta).await;
}

/// Account images a successful provider generation actually produced.
pub(crate) async fn record_images(
    day: String,
    model: &str,
    (role, user): (String, String),
    image_count: u64,
) {
    if image_count == 0 {
        return;
    }
    write(UsageDelta {
        day,
        model: model.to_string(),
        user: user_for(&role, user),
        role,
        input_tokens: 0,
        output_tokens: 0,
        cached_input_tokens: 0,
        image_count,
        video_seconds: 0.0,
    })
    .await;
}

/// Account the produced seconds of a successful provider video generation. A completed
/// generation whose length could not be measured or requested is still recorded with zero seconds.
pub(crate) async fn record_video(
    day: String,
    model: &str,
    (role, user): (String, String),
    video_seconds: f64,
) {
    let video_seconds = if video_seconds.is_finite() && video_seconds > 0.0 {
        video_seconds
    } else {
        0.0
    };
    write(UsageDelta {
        day,
        model: model.to_string(),
        user: user_for(&role, user),
        role,
        input_tokens: 0,
        output_tokens: 0,
        cached_input_tokens: 0,
        image_count: 0,
        video_seconds,
    })
    .await;
}

/// Persist one delta before returning to the successful call. The write runs in a task of its own
/// so cancelling the caller after the provider answered cannot roll it back, while the caller still
/// waits for it in normal operation.
async fn write(delta: UsageDelta) {
    if delta.role.is_empty() {
        return;
    }
    let Some(store) = crate::telemetry::log_store() else {
        return;
    };
    let day = delta.day.clone();
    let model = delta.model.clone();
    let role = delta.role.clone();
    let task = tokio::spawn(async move {
        if let Err(error) = store.add_usage(&delta).await {
            tracing::warn!(
                error = %error,
                %day,
                %model,
                %role,
                "Failed to persist daily usage accounting"
            );
        }
    });
    if let Err(error) = task.await {
        tracing::warn!(error = %error, "Daily usage accounting task failed");
    }
}

impl crate::logs::LogStore {
    /// Add one delta to its aggregate row. The update-then-insert pair runs inside the writing
    /// connection's transaction: the engine's own `ON CONFLICT ... DO UPDATE` is unusable under
    /// change capture.
    pub(crate) async fn add_usage(&self, delta: &UsageDelta) -> anyhow::Result<()> {
        let input = i64::try_from(delta.input_tokens).context("input_tokens out of range")?;
        let output = i64::try_from(delta.output_tokens).context("output_tokens out of range")?;
        let cached =
            i64::try_from(delta.cached_input_tokens).context("cached_input_tokens out of range")?;
        let images = i64::try_from(delta.image_count).context("image_count out of range")?;
        let seconds = if delta.video_seconds.is_finite() && delta.video_seconds > 0.0 {
            delta.video_seconds
        } else {
            0.0
        };
        let tx = self
            .conn
            .begin_tx()
            .await
            .context("Failed to begin usage accounting transaction")?;
        tx.upsert_row(
            UPDATE_USAGE_SQL,
            || {
                db::params![
                    delta.day.clone(),
                    delta.model.clone(),
                    delta.role.clone(),
                    delta.user.clone(),
                    input,
                    output,
                    cached,
                    images,
                    seconds,
                ]
            },
            INSERT_USAGE_SQL,
            db::params![
                delta.day.clone(),
                delta.model.clone(),
                delta.role.clone(),
                delta.user.clone(),
                input,
                output,
                cached,
                images,
                seconds,
            ],
        )
        .await
        .context("Failed to upsert daily usage aggregate")?;
        tx.commit()
            .await
            .context("Failed to commit daily usage aggregate")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKER: &str = "usage-test";

    fn meta(role: &str, usage_role: Option<&str>, user: &str) -> ChatRequestMeta {
        ChatRequestMeta {
            purpose: "agent",
            agent_id: format!("{MARKER}-agent"),
            role: role.to_string(),
            usage_role: usage_role.map(str::to_string),
            usage_user: user.to_string(),
            workspace: format!("{MARKER}-ws"),
            ticket_id: None,
        }
    }

    fn usage(input: Option<u64>, output: Option<u64>, cached: Option<u64>) -> ProviderUsage {
        ProviderUsage {
            input_tokens: input,
            output_tokens: output,
            cached_input_tokens: cached,
            ..ProviderUsage::default()
        }
    }

    async fn row(
        store: &crate::logs::LogStore,
        day: &str,
        model: &str,
        role: &str,
    ) -> (String, i64, i64, i64, i64, f64) {
        let rows = store
            .conn
            .query(
                "SELECT user_name, input_tokens, output_tokens, cached_input_tokens, image_count, \
                 video_seconds FROM usage_daily WHERE day = ?1 AND model = ?2 AND role = ?3",
                db::params![day, model, role],
            )
            .await
            .expect("read usage row");
        assert_eq!(rows.len(), 1, "exactly one aggregate row");
        let row = &rows[0];
        (
            row.get::<String>(0).unwrap(),
            row.get::<i64>(1).unwrap(),
            row.get::<i64>(2).unwrap(),
            row.get::<i64>(3).unwrap(),
            row.get::<i64>(4).unwrap(),
            row.get::<f64>(5).unwrap(),
        )
    }

    #[tokio::test]
    #[serial_test::serial(log_surface)]
    async fn llm_tokens_accumulate_by_day_model_role_and_assistant_user() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        let day = crate::usage::local_day();

        record_llm(
            &format!("{MARKER}-model"),
            &meta("assistant", None, "guest"),
            Some(&usage(Some(10), Some(4), Some(3))),
        )
        .await;
        record_llm(
            &format!("{MARKER}-model"),
            &meta("assistant", None, "guest"),
            Some(&usage(Some(5), None, None)),
        )
        .await;
        // A non-assistant role never records the user, even when one is supplied.
        record_llm(
            &format!("{MARKER}-model"),
            &meta("manager", None, "guest"),
            Some(&usage(Some(7), Some(2), None)),
        )
        .await;
        // A custom role is attributed by its own name, not the generic token.
        record_llm(
            &format!("{MARKER}-model"),
            &meta("custom", Some("copywriter"), "guest"),
            Some(&usage(Some(1), Some(1), None)),
        )
        .await;
        // No usage object: nothing is counted.
        record_llm(
            &format!("{MARKER}-model"),
            &meta("assistant", None, "guest"),
            None,
        )
        .await;

        let (user, input, output, cached, images, seconds) =
            row(&store, &day, &format!("{MARKER}-model"), "assistant").await;
        assert_eq!(user, "guest");
        assert_eq!((input, output, cached, images, seconds), (15, 4, 3, 0, 0.0));

        let (user, input, output, cached, _, _) =
            row(&store, &day, &format!("{MARKER}-model"), "manager").await;
        assert_eq!(user, "");
        assert_eq!((input, output, cached), (7, 2, 0));

        let (user, input, output, _, _, _) =
            row(&store, &day, &format!("{MARKER}-model"), "copywriter").await;
        assert_eq!(user, "");
        assert_eq!((input, output), (1, 1));
    }

    /// A committed delta is durable: reopening the store finds it.
    #[tokio::test]
    #[serial_test::serial(log_surface)]
    async fn usage_survives_a_store_reopen() {
        let (store, tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let model = format!("{MARKER}-reopen");
        {
            let _seam = crate::util::test::install_test_log_store(store.clone());
            record_llm(
                &model,
                &meta("assistant", None, "owner"),
                Some(&usage(Some(3), Some(2), None)),
            )
            .await;
        }
        drop(store);

        let reopened = crate::logs::LogStore::open(tmp.path())
            .await
            .expect("reopen the log store");
        let rows = reopened
            .conn
            .query(
                "SELECT input_tokens, output_tokens FROM usage_daily WHERE model = ?1",
                db::params![model],
            )
            .await
            .expect("read the persisted usage row");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].get::<i64>(0).unwrap(), 3);
        assert_eq!(rows[0].get::<i64>(1).unwrap(), 2);
    }

    /// A failed accounting write is logged and dropped, never returned to the call.
    #[tokio::test]
    #[serial_test::serial(log_surface)]
    async fn a_write_failure_never_propagates() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        store
            .conn
            .execute_batch("DROP TABLE usage_daily;")
            .await
            .expect("break the accounting table");
        record_llm(
            &format!("{MARKER}-broken"),
            &meta("assistant", None, "owner"),
            Some(&usage(Some(1), Some(1), None)),
        )
        .await;
    }

    #[tokio::test]
    #[serial_test::serial(log_surface)]
    async fn media_units_accumulate_on_the_attributed_row() {
        let (store, _tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
        let _seam = crate::util::test::install_test_log_store(store.clone());
        let day = crate::usage::local_day();
        let model = format!("{MARKER}-media");

        record_images(
            day.clone(),
            &model,
            ("assistant".to_string(), "owner".to_string()),
            2,
        )
        .await;
        record_images(
            day.clone(),
            &model,
            ("cli".to_string(), "admin".to_string()),
            1,
        )
        .await;
        record_video(
            day.clone(),
            &model,
            ("assistant".to_string(), "owner".to_string()),
            8.5,
        )
        .await;
        // Zero-image is a no-op; a completed video with unknown length still records zero seconds.
        record_images(day.clone(), &model, ("cli".to_string(), String::new()), 0).await;
        let unknown_length = format!("{MARKER}-unknown-video");
        record_video(
            day.clone(),
            &unknown_length,
            ("assistant".to_string(), "owner".to_string()),
            0.0,
        )
        .await;

        let (user, _, _, _, images, seconds) = row(&store, &day, &model, "assistant").await;
        assert_eq!(user, "owner");
        assert_eq!((images, seconds), (2, 8.5));

        let (user, _, _, _, images, _) = row(&store, &day, &model, "cli").await;
        assert_eq!(user, "");
        assert_eq!(images, 1);

        let (_, _, _, _, _, seconds) = row(&store, &day, &unknown_length, "assistant").await;
        assert_eq!(seconds, 0.0);
    }
}
