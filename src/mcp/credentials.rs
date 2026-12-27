//! Per-connection credentials, in the product's configuration table.
//!
//! Keys live under `mcp:<server>:…` — a namespace `config list` never shows and never accepts as
//! a setting. Nothing here is printed: [`Credentials::describe`] gives set-or-not and, for values
//! longer than eight characters, the last four.

use anyhow::Result;

use crate::config_db;
use crate::util::UnwrapPoison as _;

const PREFIX: &str = "mcp:";

/// A counter per connection, bumped whenever its credentials change. A start or refresh captures it
/// and refuses to write once it moved — that would undo a sign-out or carry the old host's token to
/// a new target. Entries are never dropped: a claim taken before a name's first bump carries the
/// absent-entry generation, so pruning would let it match a re-added record.
static EPOCHS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, u64>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

#[must_use]
pub(crate) fn epoch(server: &str) -> u64 {
    *EPOCHS.lock().unwrap_poison().get(server).unwrap_or(&0)
}

pub(crate) fn bump_epoch(server: &str) {
    *EPOCHS
        .lock()
        .unwrap_poison()
        .entry(server.to_string())
        .or_insert(0) += 1;
}

fn key(server: &str, field: &str) -> String {
    format!("{PREFIX}{server}:{field}")
}

fn env_key(server: &str, variable: &str) -> String {
    format!("{PREFIX}{server}:env:{variable}")
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Credentials {
    /// A static bearer token from `add`/`update`.
    pub token: Option<String>,
    pub client_id: Option<String>,
    pub client_secret: Option<String>,
    pub access_token: Option<String>,
    pub refresh_token: Option<String>,
    /// Unix seconds.
    pub expires_at: Option<i64>,
    pub token_endpoint: Option<String>,
    pub scope: Option<String>,
}

impl Credentials {
    /// Whether a request can carry a credential from here: not a client registration, which is what
    /// a sign-in exchanges and outlives a sign-out.
    #[must_use]
    pub(crate) fn holds_a_credential(&self) -> bool {
        self.token.is_some() || self.access_token.is_some() || self.refresh_token.is_some()
    }

    /// Whether a sign-in can be renewed with no browser. A static token cannot — only its owner can
    /// replace it.
    #[must_use]
    pub(crate) fn renewable(&self) -> bool {
        self.token.is_none()
            && self.refresh_token.is_some()
            && self.token_endpoint.is_some()
            && self.client_id.is_some()
    }

    #[must_use]
    pub(crate) fn describe(&self) -> String {
        let mut parts = Vec::new();
        if self.token.is_some() {
            parts.push(format!(
                "static token {}",
                crate::settings::mask(self.token.as_deref())
            ));
        }
        if self.access_token.is_some() {
            parts.push(format!(
                "OAuth token {}",
                crate::settings::mask(self.access_token.as_deref())
            ));
        }
        if self.refresh_token.is_some() {
            parts.push("refresh token set".to_string());
        }
        if self.client_secret.is_some() {
            parts.push(format!(
                "client secret {}",
                crate::settings::mask(self.client_secret.as_deref())
            ));
        }
        if let Some(scope) = &self.scope {
            parts.push(format!("scope {scope}"));
        }
        if parts.is_empty() {
            "no credentials".to_string()
        } else {
            parts.join(", ")
        }
    }
}

async fn read(server: &str, field: &str) -> Result<Option<String>> {
    Ok(config_db::store()
        .get_kv(&key(server, field))
        .await?
        .filter(|value| !value.trim().is_empty()))
}

pub(crate) async fn load(server: &str) -> Result<Credentials> {
    Ok(Credentials {
        token: read(server, "token").await?,
        client_id: read(server, "client_id").await?,
        client_secret: read(server, "client_secret").await?,
        access_token: read(server, "access_token").await?,
        refresh_token: read(server, "refresh_token").await?,
        expires_at: read(server, "expires_at")
            .await?
            .and_then(|value| value.parse::<i64>().ok()),
        token_endpoint: read(server, "token_endpoint").await?,
        scope: read(server, "scope").await?,
    })
}

/// Store the static fields `add`/`update` supplied, if `owner` still holds the connection — a
/// registration obtained during a sign-in must not land on one the owner removed or repointed.
/// `None` leaves a field alone.
pub(crate) async fn save_static(
    owner: &super::store::WriteClaim,
    token: Option<&str>,
    client_id: Option<&str>,
    client_secret: Option<&str>,
) -> Result<()> {
    if !super::store::claim_holds(owner).await {
        return Ok(());
    }
    let server = owner.name();
    let mut rows: Vec<(String, String)> = Vec::new();
    if let Some(token) = token {
        rows.push((key(server, "token"), token.to_string()));
    }
    if let Some(client_id) = client_id {
        rows.push((key(server, "client_id"), client_id.to_string()));
    }
    if let Some(client_secret) = client_secret {
        rows.push((key(server, "client_secret"), client_secret.to_string()));
    }
    for (key, value) in rows {
        config_db::store().set_kv(&key, &value).await?;
    }
    Ok(())
}

pub(crate) async fn set_env(
    owner: &super::store::WriteClaim,
    variable: &str,
    value: &str,
) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    config_db::store()
        .set_kv(&env_key(owner.name(), variable), value)
        .await?;
    Ok(true)
}

pub(crate) async fn clear_env(owner: &super::store::WriteClaim, variable: &str) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    config_db::store()
        .delete_kv(&env_key(owner.name(), variable))
        .await?;
    Ok(true)
}

/// A local command's environment: an empty value is passed, a missing row skipped.
pub(crate) async fn environment(server: &str, keys: &[String]) -> Result<Vec<(String, String)>> {
    let mut environment = Vec::new();
    for variable in keys {
        if let Some(value) = config_db::store()
            .get_kv(&env_key(server, variable))
            .await?
        {
            environment.push((variable.clone(), value));
        }
    }
    Ok(environment)
}

/// Write the tokens a sign-in or a refresh produced, if `owner` still holds the connection: a
/// sign-out or target change that landed meanwhile owns the credentials. Whether the write landed.
pub(crate) async fn write_tokens(
    owner: &super::store::WriteClaim,
    access_token: &str,
    refresh_token: Option<&str>,
    expires_at: Option<i64>,
    token_endpoint: &str,
    scope: Option<&str>,
) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    let server = owner.name();
    let store = config_db::store();
    store
        .set_kv(&key(server, "access_token"), access_token)
        .await?;
    if let Some(refresh_token) = refresh_token {
        store
            .set_kv(&key(server, "refresh_token"), refresh_token)
            .await?;
    }
    if let Some(expires_at) = expires_at {
        store
            .set_kv(&key(server, "expires_at"), &expires_at.to_string())
            .await?;
    } else {
        // No lifetime named means usable until the server refuses it; a stale stored expiry would
        // make every later call refresh again.
        store.delete_kv(&key(server, "expires_at")).await?;
    }
    store
        .set_kv(&key(server, "token_endpoint"), token_endpoint)
        .await?;
    if let Some(scope) = scope {
        store.set_kv(&key(server, "scope"), scope).await?;
    }
    Ok(true)
}

/// Delete one field, if `owner` still holds the connection: a sign-in clears the static token it
/// replaced.
pub(crate) async fn clear_field(owner: &super::store::WriteClaim, field: &str) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    config_db::store()
        .delete_kv(&key(owner.name(), field))
        .await?;
    Ok(true)
}

/// The OAuth fields a sign-out drops, in the order [`clear_all`] deletes them.
const OAUTH_FIELDS: [&str; 5] = [
    "access_token",
    "refresh_token",
    "expires_at",
    "token_endpoint",
    "scope",
];

pub(crate) async fn clear_all(
    owner: &super::store::WriteClaim,
    env_keys: &[String],
) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    let server = owner.name();
    let store = config_db::store();
    for field in ["token", "client_id", "client_secret"]
        .into_iter()
        .chain(OAUTH_FIELDS)
    {
        store.delete_kv(&key(server, field)).await?;
    }
    for variable in env_keys {
        store.delete_kv(&env_key(server, variable)).await?;
    }
    Ok(true)
}

/// Drop the OAuth tokens and their metadata, leaving a static token and the client registration
/// alone. A background caller passes its claim, so a sign-out that landed meanwhile stands.
pub(crate) async fn clear_tokens(owner: &super::store::WriteClaim) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    let store = config_db::store();
    for field in OAUTH_FIELDS {
        store.delete_kv(&key(owner.name(), field)).await?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::Credentials;

    /// A client registration is not a credential a request carries — it outlives a sign-out, so
    /// counting it would make a second sign-out claim to drop something.
    #[test]
    fn a_client_registration_is_not_a_credential() {
        let registration = Credentials {
            client_id: Some("client".to_string()),
            client_secret: Some("secret".to_string()),
            token_endpoint: Some("https://example.test/token".to_string()),
            ..Credentials::default()
        };
        assert!(!registration.holds_a_credential());

        for held in [
            Credentials {
                token: Some("static".to_string()),
                ..Credentials::default()
            },
            Credentials {
                access_token: Some("access".to_string()),
                ..Credentials::default()
            },
            Credentials {
                refresh_token: Some("refresh".to_string()),
                ..Credentials::default()
            },
        ] {
            assert!(held.holds_a_credential());
        }
    }
}
