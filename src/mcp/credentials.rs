//! Per-connection credentials, in the product's configuration table.
//!
//! Every key is namespaced `mcp:<server>:…`, which the configuration table already treats as an
//! integration namespace: never listed by `config list` (which iterates the settings enum), never
//! purged as an orphan, and never accepted as a setting. That is the same home every other
//! credential has, so a listing can print a connection whole and never a secret.
//!
//! Nothing here is ever printed. [`Credentials::describe`] answers the shape a status line may
//! show — set or not, and at most the last four characters — and the catalogue never reads a
//! credential at all.

use anyhow::Result;

use crate::config_db;
use crate::util::UnwrapPoison as _;

/// The prefix every per-connection key carries.
const PREFIX: &str = "mcp:";

/// A counter per connection, bumped whenever its credentials change — a sign-out, a replacement
/// token, a completed sign-in, a reconfiguration, a removal. A start or a token refresh captures it
/// and refuses to write its result once it has moved: the credential it began with no longer
/// applies, so writing back would undo the sign-out or carry the old host's token to a new target.
/// A refresh's own write is not a new credential and does not bump it.
///
/// An entry is never dropped, though a connection's removal ends its use: a claim captured before a
/// name's first bump carries the absent-entry generation, so a pruned map would let a start that
/// began then match a re-added record describing the identical server. One `u64` per connection
/// name the owner has ever used is the price of the guard.
static EPOCHS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<String, u64>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// The credential generation a start or a refresh began with.
#[must_use]
pub(crate) fn epoch(server: &str) -> u64 {
    *EPOCHS.lock().unwrap_poison().get(server).unwrap_or(&0)
}

/// Record that a connection's credentials changed. See [`epoch`].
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

/// The key holding one environment variable's value.
fn env_key(server: &str, variable: &str) -> String {
    format!("{PREFIX}{server}:env:{variable}")
}

/// Everything a connection may hold, read together.
#[derive(Debug, Clone, Default)]
pub(crate) struct Credentials {
    /// A static bearer token supplied with `add`/`update`.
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
    /// Whether a request can carry a credential from here: a static token, or an OAuth access or
    /// refresh token. A client registration is not one — it is what a sign-in exchanges, and it
    /// outlives a sign-out — so a connection holding only that has nothing to sign out of.
    #[must_use]
    pub(crate) fn holds_a_credential(&self) -> bool {
        self.token.is_some() || self.access_token.is_some() || self.refresh_token.is_some()
    }

    /// Whether a sign-in can be renewed with no browser: a refresh token, the endpoint that issued
    /// it and the client it was issued to. A static token is not one — the server refused a
    /// credential only its owner can replace.
    #[must_use]
    pub(crate) fn renewable(&self) -> bool {
        self.token.is_none()
            && self.refresh_token.is_some()
            && self.token_endpoint.is_some()
            && self.client_id.is_some()
    }

    /// The shape a status line may show: which credentials are set, never their values.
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

/// Read every credential a connection may hold.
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

/// Store the static credential fields an `add`/`update` supplied, if `owner` still holds the
/// connection: the dynamic-registration step runs during a sign-in, and a registration it obtained
/// must not land on a connection the owner removed or pointed elsewhere meanwhile. A field that is
/// `None` is left as it is; the caller clears one explicitly with [`clear_field`].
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

/// Store one environment value, if `owner` still holds the connection.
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

/// Delete one environment variable's stored value, when an update no longer names it.
pub(crate) async fn clear_env(owner: &super::store::WriteClaim, variable: &str) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    config_db::store()
        .delete_kv(&env_key(owner.name(), variable))
        .await?;
    Ok(true)
}

/// The environment a local command is given: every key the record names, with its stored value.
/// An empty value is a value and is passed; a key with no stored row is skipped.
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

/// Write the tokens a sign-in or a refresh produced, and the endpoint that issued them — if `owner`
/// still holds the connection. A sign-out, a replacement token, a removal or a target change that
/// landed while the request was in flight owns the credentials; these must not recreate them.
/// Returns whether the write landed.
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
        // An answer that names no lifetime leaves the token usable until the server refuses it; a
        // stored expiry from the previous token would make every later call refresh again.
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

/// Delete one field, if `owner` still holds the connection: a sign-in's exchange clears the static
/// token the sign-in replaced, and an owner action that landed meanwhile owns the credential.
pub(crate) async fn clear_field(owner: &super::store::WriteClaim, field: &str) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    config_db::store()
        .delete_kv(&key(owner.name(), field))
        .await?;
    Ok(true)
}

/// Delete every credential and environment value a connection holds.
pub(crate) async fn clear_all(
    owner: &super::store::WriteClaim,
    env_keys: &[String],
) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    let server = owner.name();
    let store = config_db::store();
    for field in [
        "token",
        "client_id",
        "client_secret",
        "access_token",
        "refresh_token",
        "expires_at",
        "token_endpoint",
        "scope",
    ] {
        store.delete_kv(&key(server, field)).await?;
    }
    for variable in env_keys {
        store.delete_kv(&env_key(server, variable)).await?;
    }
    Ok(true)
}

/// Drop the OAuth tokens and their metadata, leaving a static token and the client registration
/// alone. A background caller (a refresh whose grant was refused) passes its claim, so a sign-out or
/// a replacement credential that landed meanwhile stands.
pub(crate) async fn clear_tokens(owner: &super::store::WriteClaim) -> Result<bool> {
    if !super::store::claim_holds(owner).await {
        return Ok(false);
    }
    let store = config_db::store();
    for field in [
        "access_token",
        "refresh_token",
        "expires_at",
        "token_endpoint",
        "scope",
    ] {
        store.delete_kv(&key(owner.name(), field)).await?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::Credentials;

    /// A client registration is what a sign-in exchanges, not a credential a request carries: it
    /// outlives a sign-out, so counting it would make a second sign-out claim to drop something.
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
