//! Config key-value pairs and per-model routing rules stored in the consolidated domain
//! database (`core.db`): `config_kv` for generic string pairs, `config_model_routing` for
//! per-model provider order.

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
    }
}

fn model_routing_from_row(row: &db::Row) -> Result<ModelRouting, ::turso::Error> {
    let model = row.get::<String>(COL_MR_MODEL)?;
    let provider_order = row.get::<Option<String>>(COL_MR_PROVIDER_ORDER)?;
    Ok(ModelRouting {
        model,
        provider_order,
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

const DELETE_MODEL_ROUTING_SQL: &str = "DELETE FROM config_model_routing WHERE model = ?1";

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

    /// Write several `config_kv` rows as one transaction, an empty value deleting its row. A
    /// provider choice settles its model slots, credentials and endpoint together, so a failure
    /// leaves the store exactly as it was instead of half a configuration.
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

    /// Set `value` to `new_value` only when the existing row holds exactly `old_value`,
    /// returning the number of rows changed (`0` when absent, already at `new_value`, or
    /// holding a different value). Idempotent by construction, and the count lets the caller
    /// log when it actually changes something.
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

    // Used by the settings page's per-field autosave: each editable row is persisted
    // individually (UPSERT, or DELETE once the order column is `None` — an all-None row is
    // indistinguishable from no override, and `ConfigReload::model_routing` resolves a missing
    // order to the model's default provider either way).

    /// UPSERT a single `config_model_routing` row, or DELETE it when `provider_order` is `None`.
    pub async fn save_model_routing(
        &self,
        model: &str,
        provider_order: Option<&str>,
    ) -> Result<()> {
        if provider_order.is_none() {
            self.conn
                .execute(DELETE_MODEL_ROUTING_SQL, db::params![model])
                .await?;
        } else {
            self.conn
                .upsert_row(
                    UPDATE_MODEL_ROUTING_SQL,
                    || db::params![provider_order, model],
                    INSERT_MODEL_ROUTING_SQL,
                    db::params![model, provider_order],
                )
                .await?;
        }
        Ok(())
    }

    /// Read-only query with a row mapper, collecting all results — shared by every
    /// `get_all_*`. `columns`, `table` and `order_by` are compile-time literals supplied by
    /// the caller, never user-provided, so the `format!` injection is benign.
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
    // `persist_settled_*` writes through the global `CONFIG_STORE` and `CONFIG` singleton,
    // so these tests share `init_test_stores()` and are serialized (cleaning their rows up) to
    // avoid cross-test interference.

    /// Invalid settled values are rejected before anything is written: the endpoint must be a
    /// valid URL and the provider key must not be the placeholder.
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

    /// A refused provider choice changes nothing: the endpoint is validated before the first row,
    /// so neither the model slots nor the endpoint are half-written. The row sets a successful
    /// choice settles are covered by `onboarding::tests::each_choice_stores_the_rows_it_names`.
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

        // OpenRouter's own URL is refused as a custom endpoint, and an empty one is refused as a
        // missing URL — two distinct refusals, so each says what is wrong.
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

    /// An unreachable custom chat endpoint is saved anyway: the
    /// persist path warns (non-fatal) instead of rejecting, so a self-hosted
    /// endpoint can be configured before its server is reachable. Port 1 →
    /// immediate connection refused — fast, no external network.
    #[tokio::test]
    #[serial_test::serial(config_persist, provider)] // the persist rebuilds the process-global PROVIDER
    async fn test_persist_settled_unreachable_custom_endpoint_saves_with_warning() {
        crate::util::test::init_test_stores().await;
        let store = crate::config_db::store();
        let _ = store.delete_kv("provider_endpoint").await;
        let _ = store.delete_kv("provider_endpoint_key").await;
        // The persist below mutates the global CONFIG; the provider guard leaves the singleton it
        // also rebuilds as it found it.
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

        // Clean up the shared store.
        let _ = store.delete_kv("provider_endpoint").await;
        let _ = store.delete_kv("provider_endpoint_key").await;
    }
}
