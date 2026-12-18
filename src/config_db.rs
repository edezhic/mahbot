//! Config key-value pairs and per-model routing rules in `core.db`: `config_kv` and
//! `config_model_routing`.

use crate::config::ModelRouting;
use crate::db::{self};
use anyhow::Result;

crate::define_store! {
    pub static CONFIG_STORE: ConfigStore,
    expect = "CONFIG_STORE not initialized — call init_all_stores() first",
}

crate::columns! {
    KV_COLUMNS [KV] {
        KEY   => "key",
        VALUE => "value",
    }
}

crate::columns! {
    MODEL_ROUTING_COLUMNS [MR] {
        MODEL          => "model",
        PROVIDER_ORDER => "provider_order",
        MANAGER_ORDER  => "manager_provider_order",
        WORKER_ORDER   => "worker_provider_order",
    }
}

fn model_routing_from_row(row: &db::Row) -> Result<ModelRouting, ::turso::Error> {
    let model = row.get::<String>(COL_MR_MODEL)?;
    let provider_order = row.get::<Option<String>>(COL_MR_PROVIDER_ORDER)?;
    let manager_provider_order = row.get::<Option<String>>(COL_MR_MANAGER_ORDER)?;
    let worker_provider_order = row.get::<Option<String>>(COL_MR_WORKER_ORDER)?;
    Ok(ModelRouting {
        model,
        provider_order,
        manager_provider_order,
        worker_provider_order,
    })
}

fn kv_from_row(row: &db::Row) -> Result<(String, String), ::turso::Error> {
    let key = row.get::<String>(COL_KV_KEY)?;
    let value = row.get::<String>(COL_KV_VALUE)?;
    Ok((key, value))
}

const UPDATE_KV_SQL: &str = "UPDATE config_kv SET value = ?1 WHERE key = ?2";

const INSERT_KV_SQL: &str = "INSERT INTO config_kv (key, value) VALUES (?1, ?2) \
     ON CONFLICT(key) DO NOTHING";

const DELETE_KV_SQL: &str = "DELETE FROM config_kv WHERE key = ?1";

const MIGRATE_KV_IF_EQUALS_SQL: &str = "UPDATE config_kv SET value = ?3 \
     WHERE key = ?1 AND value = ?2";

const UPDATE_MODEL_ROUTING_SQL: &str =
    "UPDATE config_model_routing SET provider_order = ?1 WHERE model = ?2";

const INSERT_MODEL_ROUTING_SQL: &str = "INSERT INTO config_model_routing (model, provider_order) \
     VALUES (?1, ?2) \
     ON CONFLICT(model) DO NOTHING";

const UPDATE_MANAGER_ROUTING_SQL: &str =
    "UPDATE config_model_routing SET manager_provider_order = ?1 WHERE model = ?2";

const INSERT_MANAGER_ROUTING_SQL: &str = "INSERT INTO config_model_routing \
     (model, manager_provider_order) VALUES (?1, ?2) \
     ON CONFLICT(model) DO NOTHING";

const UPDATE_WORKER_ROUTING_SQL: &str =
    "UPDATE config_model_routing SET worker_provider_order = ?1 WHERE model = ?2";

const INSERT_WORKER_ROUTING_SQL: &str = "INSERT INTO config_model_routing \
     (model, worker_provider_order) VALUES (?1, ?2) \
     ON CONFLICT(model) DO NOTHING";

const DELETE_EMPTY_MODEL_ROUTING_SQL: &str = "DELETE FROM config_model_routing WHERE model = ?1 \
     AND provider_order IS NULL AND manager_provider_order IS NULL \
     AND worker_provider_order IS NULL";

/// Write one `config_kv` row inside an existing transaction, so a condition marker commits
/// atomically with the pending notice it stands for.
pub(crate) async fn set_kv_in_tx(tx: &db::TxGuard<'_>, key: &str, value: &str) -> Result<()> {
    tx.upsert_row(
        UPDATE_KV_SQL,
        || db::params![value, key],
        INSERT_KV_SQL,
        db::params![key, value],
    )
    .await?;
    Ok(())
}

/// Delete one `config_kv` row inside an existing transaction.
pub(crate) async fn delete_kv_in_tx(tx: &db::TxGuard<'_>, key: &str) -> Result<()> {
    tx.execute(DELETE_KV_SQL, db::params![key]).await?;
    Ok(())
}

impl ConfigStore {
    pub async fn set_kv(&self, key: &str, value: &str) -> Result<()> {
        self.conn
            .upsert_row(
                UPDATE_KV_SQL,
                || db::params![value, key],
                INSERT_KV_SQL,
                db::params![key, value],
            )
            .await?;
        Ok(())
    }

    pub async fn delete_kv(&self, key: &str) -> Result<()> {
        self.conn.execute(DELETE_KV_SQL, db::params![key]).await?;
        Ok(())
    }

    /// Write several `config_kv` rows as one transaction, an empty value deleting its row: a
    /// provider choice settles models, credentials and endpoint together, so a failure leaves
    /// nothing half-written.
    pub async fn set_kv_rows(&self, rows: &[(&str, &str)]) -> Result<()> {
        let tx = self.conn.begin_tx().await?;
        for (key, value) in rows {
            if value.is_empty() {
                tx.execute(DELETE_KV_SQL, db::params![key]).await?;
            } else {
                tx.upsert_row(
                    UPDATE_KV_SQL,
                    || db::params![value, key],
                    INSERT_KV_SQL,
                    db::params![key, value],
                )
                .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    /// Set `value` to `new_value` only when the row holds exactly `old_value`; returns the rows
    /// changed.
    pub async fn migrate_kv_if_equals(
        &self,
        key: &str,
        old_value: &str,
        new_value: &str,
    ) -> Result<u64> {
        let changed = self
            .conn
            .execute(
                MIGRATE_KV_IF_EQUALS_SQL,
                db::params![key, old_value, new_value],
            )
            .await?;
        Ok(changed)
    }

    pub async fn get_kv(&self, key: &str) -> Result<Option<String>> {
        self.conn
            .query_optional(
                "SELECT value FROM config_kv WHERE key = ?1",
                db::params![key],
                |row| row.get::<String>(0),
            )
            .await
    }

    pub async fn get_all_kv(&self) -> Result<Vec<(String, String)>> {
        self.get_all_rows(KV_COLUMNS, "config_kv", "key", kv_from_row)
            .await
    }

    pub async fn get_all_model_routings(&self) -> Result<Vec<ModelRouting>> {
        self.get_all_rows(
            MODEL_ROUTING_COLUMNS,
            "config_model_routing",
            "model",
            model_routing_from_row,
        )
        .await
    }

    // Per-field autosave persists each list on its own (UPSERT, or NULL once cleared: an all-NULL
    // row is deleted).

    /// UPSERT a media model's stored override, or clear it when `provider_order` is `None`.
    pub async fn save_model_routing(
        &self,
        model: &str,
        provider_order: Option<&str>,
    ) -> Result<()> {
        self.save_routing_field(
            model,
            UPDATE_MODEL_ROUTING_SQL,
            INSERT_MODEL_ROUTING_SQL,
            provider_order,
        )
        .await
    }

    /// UPSERT one slot's list for `model`, or clear it when `order` is `None`.
    pub async fn save_slot_routing(
        &self,
        slot: crate::config::ModelSlot,
        model: &str,
        order: Option<&str>,
    ) -> Result<()> {
        let (update, insert) = match slot {
            crate::config::ModelSlot::Manager => {
                (UPDATE_MANAGER_ROUTING_SQL, INSERT_MANAGER_ROUTING_SQL)
            }
            crate::config::ModelSlot::Worker => {
                (UPDATE_WORKER_ROUTING_SQL, INSERT_WORKER_ROUTING_SQL)
            }
        };
        self.save_routing_field(model, update, insert, order).await
    }

    async fn save_routing_field(
        &self,
        model: &str,
        update_sql: &str,
        insert_sql: &str,
        order: Option<&str>,
    ) -> Result<()> {
        if let Some(order) = order {
            self.conn
                .upsert_row(
                    update_sql,
                    || db::params![order, model],
                    insert_sql,
                    db::params![model, order],
                )
                .await?;
        } else {
            self.conn
                .execute(update_sql, db::params![None::<String>, model])
                .await?;
            self.conn
                .execute(DELETE_EMPTY_MODEL_ROUTING_SQL, db::params![model])
                .await?;
        }
        Ok(())
    }

    /// Read-only query with a row mapper for every `get_all_*`. The name literals are compile-time,
    /// never user input: the `format!` is benign.
    async fn get_all_rows<T, E>(
        &self,
        columns: &str,
        table: &str,
        order_by: &str,
        parser: impl FnMut(&db::Row) -> std::result::Result<T, E> + Send + 'static,
    ) -> Result<Vec<T>>
    where
        T: Send + 'static,
        E: std::fmt::Display + Send + Sync + 'static,
    {
        let sql = format!("SELECT {columns} FROM {table} ORDER BY {order_by}");
        self.conn
            .query_map_strict(&sql, db::params![], parser)
            .await
    }
}

#[cfg(test)]
mod tests {
    // `persist_settled_*` writes through the global stores, so these tests share
    // `init_test_stores()` and are serialized, cleaning their rows up.

    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn test_persist_settled_rejects_invalid_values_before_writing() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        let _ = store.delete_kv("provider_endpoint").await;
        let _ = store.delete_kv("provider_key").await;

        let err = crate::config::persist_settled_string_field("provider_endpoint", "not-a-url")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("valid URL"),
            "endpoint without scheme rejected: {err}"
        );
        assert!(
            store.get_kv("provider_endpoint").await.unwrap().is_none(),
            "rejected endpoint must not be written"
        );

        let err = crate::config::persist_settled_string_field("provider_key", "sk-or-v1-...")
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("placeholder"),
            "placeholder key rejected: {err}"
        );
        assert!(
            store.get_kv("provider_key").await.unwrap().is_none(),
            "rejected key must not be written"
        );
    }

    /// A text-only model is refused on the single-value image-model save path and nothing is
    /// written; the video model stays free-form.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn test_image_model_save_rejects_a_text_only_catalog_model() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        let _ = store
            .delete_kv(crate::config::CONFIG_KEY_IMAGE_GEN_MODEL)
            .await;
        crate::tools::media_catalog::image::seed_cache(Some(std::sync::Arc::new(
            crate::tools::media_catalog::image::parse_catalog(&serde_json::json!({
                "data": [ { "id": "text/model",
                            "architecture": { "output_modalities": ["text"] } } ]
            }))
            .expect("text-only fixture"),
        )));

        let err = crate::config::persist_settled_string_field(
            crate::config::CONFIG_KEY_IMAGE_GEN_MODEL,
            "text/model",
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("does not list image output"),
            "a text-only model is refused: {err}"
        );
        assert!(
            store
                .get_kv(crate::config::CONFIG_KEY_IMAGE_GEN_MODEL)
                .await
                .unwrap()
                .is_none(),
            "a rejected image model must not be written"
        );

        crate::tools::media_catalog::image::seed_cache(None);
    }

    /// A refused provider choice changes nothing: the endpoint is validated before the first row.
    #[tokio::test]
    #[serial_test::serial(config_persist)]
    async fn test_a_refused_provider_choice_writes_nothing() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        let before = [
            store.get_kv("manager_model").await.unwrap(),
            store.get_kv("worker_model").await.unwrap(),
            store.get_kv("provider_endpoint").await.unwrap(),
        ];

        let err = crate::config::persist_provider_choice(crate::config::ProviderConfig {
            endpoint: Some(("not-a-url", "k")),
            provider_key: None,
            manager_model: "other-model",
            worker_model: "other-model",
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("valid URL"), "got: {err}");

        for (endpoint, expected) in [
            (crate::config::DEFAULT_PROVIDER_ENDPOINT, "OpenRouter"),
            ("", "needs a URL"),
        ] {
            let err = crate::config::persist_provider_choice(crate::config::ProviderConfig {
                endpoint: Some((endpoint, "k")),
                provider_key: None,
                manager_model: "other-model",
                worker_model: "other-model",
            })
            .await
            .unwrap_err();
            assert!(err.to_string().contains(expected), "got: {err}");
        }

        assert_eq!(
            [
                store.get_kv("manager_model").await.unwrap(),
                store.get_kv("worker_model").await.unwrap(),
                store.get_kv("provider_endpoint").await.unwrap(),
            ],
            before,
            "a refused choice must not half-write any row"
        );
    }

    /// An unreachable custom chat endpoint is saved anyway — the persist warns instead of
    /// rejecting, so it can be configured before its server is up. Port 1 refuses at once.
    #[tokio::test]
    #[serial_test::serial(config_persist, provider)] // the persist rebuilds the process-global PROVIDER
    async fn test_persist_settled_unreachable_custom_endpoint_saves_with_warning() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        let _ = store.delete_kv("provider_endpoint").await;
        let _ = store.delete_kv("provider_endpoint_key").await;
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _provider = crate::util::test::ProviderSnapshot::take();

        let outcome = crate::config::persist_settled_string_field(
            "provider_endpoint",
            "http://127.0.0.1:1/v1",
        )
        .await
        .expect("unreachable endpoint must still save");
        assert_eq!(
            outcome.value, "http://127.0.0.1:1/v1",
            "the unreachable value is the canonical persisted value"
        );
        let warning = outcome
            .warning
            .expect("unreachable endpoint must carry a warning");
        assert!(
            warning.contains("unreachable"),
            "warning should mention unreachability, got: {warning}"
        );
        assert_eq!(
            store.get_kv("provider_endpoint").await.unwrap().as_deref(),
            Some("http://127.0.0.1:1/v1"),
            "saved despite being unreachable"
        );

        let _ = store.delete_kv("provider_endpoint").await;
        let _ = store.delete_kv("provider_endpoint_key").await;
    }
}
