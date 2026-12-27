//! OAuth for a remote connection: PKCE over a fixed loopback listener, the server's own discovery
//! documents, and the protocol's registration order.
//!
//! The resource document supplies both the authorization server and the rights, so the two never
//! come from different places; the server's metadata supplies scopes only when it names none.
//! Deviations are deliberate: a `WWW-Authenticate` address is not followed, since some servers only
//! yield it by calling a real tool on the owner's data; `resource` is not validated; and the whole
//! advertised scope set is requested, the consent screen being where the owner narrows it.
//!
//! Registration order: pre-registered client, client metadata document, dynamic registration.
//!
//! The flow lives in the running product: `login` binds the listener, starts the flow and returns
//! the address at once, a later `status` reporting it while it runs. Signing in never damages a
//! connection: before it succeeds it writes no token or connection state — only the dynamic client
//! registration, stored so a later login reuses it — and drops no live connection, so a server that
//! works without authorization keeps working through a sign-in that fails or ends without tokens.

use std::time::Duration;

use anyhow::{Context as _, Result};
use base64::Engine as _;
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::store::{self, ServerKind, ServerRow, ServerState};
use super::{credentials, transport};

const FLOW_TIMEOUT: Duration = Duration::from_mins(10);

const HTTP_TIMEOUT: Duration = Duration::from_secs(30);

struct Prepared {
    authorization_endpoint: String,
    token_endpoint: String,
    client_id: String,
    client_secret: Option<String>,
    scopes: Option<String>,
    verifier: String,
    challenge: String,
    state: String,
}

async fn remote_connection(name: &str) -> Result<ServerRow> {
    let row = store::store().require(name).await?;
    anyhow::ensure!(
        row.kind == ServerKind::Remote,
        "'{name}' is a local server and needs no sign-in"
    );
    anyhow::ensure!(
        row.state != ServerState::Disabled,
        "{}",
        super::disabled_refusal(name)
    );
    Ok(row)
}

/// Start a sign-in and return the address at once; the flow runs in the product.
pub(crate) async fn login(name: &str) -> Result<String> {
    let row = remote_connection(name).await?;
    // One sign-in at a time; the guard frees the slot on return and when the flow ends.
    let Some((id, cancel)) = super::begin_sign_in(name) else {
        anyhow::bail!("a sign-in is already in progress — finish it or wait for it to expire");
    };
    let slot = SignInSlot(name.to_string(), id);
    // An owner action during the flow owns the state; the write below carries this claim.
    let owner = store::WriteClaim::background(&row);
    // Bind the fixed port first, so a taken port reaches the caller.
    let listener = tokio::net::TcpListener::bind((super::CALLBACK_HOST, super::CALLBACK_PORT))
        .await
        .with_context(|| {
            format!(
                "cannot bind the sign-in callback on {}:{} — the port is taken (the address is \
                 registered with providers that match it exactly, so another port is not used)",
                super::CALLBACK_HOST,
                super::CALLBACK_PORT
            )
        })?;
    // No authorization metadata means no sign-in: the connection stays untouched.
    let prepared = prepare(name, &row, &owner).await?;
    let url = authorization_url(&row.target, &prepared)?;
    // An owner action during preparation owns the connection.
    anyhow::ensure!(
        store::claim_holds(&owner).await,
        "'{name}' changed while the sign-in was starting — try again"
    );
    let server = name.to_string();
    let shutdown = crate::shutdown::shutdown_token().child_token();
    tokio::spawn(async move {
        let _slot = slot;
        let outcome = tokio::select! {
            result = flow(&owner, listener, &prepared, &cancel) => result,
            () = cancel.cancelled() => Err(anyhow::anyhow!("the sign-in was cancelled")),
            () = shutdown.cancelled() => Err(anyhow::anyhow!(
                "the sign-in was interrupted by a shutdown — run {} to start it again",
                super::sign_in_command(&server)
            )),
        };
        match outcome {
            // A cancelled flow is not this task's to report: the canceller (`logout`, `remove`,
            // `disable`, or `update` when it replaces the server or supplies a static token) has
            // already left the record as it wants it.
            Ok(()) if !cancel.is_cancelled() => {
                // The live connection carries the replaced credential: dropping it makes the next
                // call restart the server.
                if !store::claim_holds(&owner).await {
                    return;
                }
                // Pacing goes too: it belongs to the replaced credential.
                super::client::forget_all(&server).await;
                let _ = store::store()
                    .set_state(&owner, ServerState::NotStarted, None)
                    .await;
                // A start with the old credential must not write its verdict.
                credentials::bump_epoch(&server);
            }
            // Nothing was written: the connection is as the flow found it.
            Err(error) if !cancel.is_cancelled() => {
                tracing::warn!(server = %server, error = %error, "the MCP sign-in did not complete");
            }
            _ => {}
        }
    });
    Ok(url)
}

struct SignInSlot(String, u64);

impl Drop for SignInSlot {
    fn drop(&mut self) {
        super::end_sign_in(&self.0, self.1);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SignedOut {
    /// Credentials dropped: the next call reconnects.
    Credentials,
    Nothing,
    SignInStopped,
}

/// Drop every credential the connection holds — OAuth tokens and any static token — and stop a
/// running sign-in. A connection holding nothing is left as it is; after a real sign-out it is
/// `not started`, so the next call reconnects and discovers for itself whether authorization is
/// demanded.
pub(crate) async fn logout(name: &str) -> Result<SignedOut> {
    remote_connection(name).await?;
    // A running flow must not complete the sign-in, nor an in-flight refresh write the dropped
    // credential back.
    let signing_in = super::cancel_sign_in(name);
    if !credentials::load(name).await?.holds_a_credential() {
        return Ok(if signing_in {
            SignedOut::SignInStopped
        } else {
            SignedOut::Nothing
        });
    }
    credentials::bump_epoch(name);
    let owner = store::WriteClaim::action(name);
    credentials::clear_tokens(&owner).await?;
    credentials::clear_field(&owner, "token").await?;
    // The live connection still carries the dropped credential.
    super::client::forget_all(name).await;
    store::store()
        .set_state(&owner, ServerState::NotStarted, None)
        .await?;
    Ok(SignedOut::Credentials)
}

/// The access token a request carries, refreshing an expired one and writing it back; `None` when
/// the connection needs no credential. The bare token — the transport adds `Bearer`. A static token
/// and an OAuth token are alternatives, never a pair.
pub(crate) async fn access_token(
    owner: &store::WriteClaim,
    credentials: &credentials::Credentials,
) -> Result<Option<String>> {
    if let Some(token) = &credentials.token {
        return Ok(Some(token.clone()));
    }
    let Some(access) = &credentials.access_token else {
        return Ok(None);
    };
    if !expired(credentials) {
        return Ok(Some(access.clone()));
    }
    if credentials.renewable() {
        refresh(owner, credentials).await?;
        return Ok(credentials::load(owner.name()).await?.access_token);
    }
    anyhow::bail!("{}", super::sign_in_required(owner.name()))
}

/// Whether the stored access token has run out, or is close enough that a request would reach the
/// server after it has.
pub(crate) fn expired(credentials: &credentials::Credentials) -> bool {
    expired_at(credentials.access_token.as_deref(), credentials.expires_at)
}

pub(crate) fn expired_at(access_token: Option<&str>, expires_at: Option<i64>) -> bool {
    access_token.is_some() && expires_at.is_some_and(|expires_at| unix_now() + 60 >= expires_at)
}

/// Renew the access token whatever the record's expiry says: a server that refuses a token before
/// it is due has revoked it. `false` when there is nothing to renew with.
pub(crate) async fn renew(
    owner: &store::WriteClaim,
    credentials: &credentials::Credentials,
) -> Result<bool> {
    if !credentials.renewable() {
        return Ok(false);
    }
    refresh(owner, credentials).await?;
    Ok(true)
}

/// Exchange a refresh token for a new access token, writing both back only for the connection this
/// refresh began with.
async fn refresh(owner: &store::WriteClaim, credentials: &credentials::Credentials) -> Result<()> {
    let name = owner.name();
    let (Some(refresh_token), Some(token_endpoint)) =
        (&credentials.refresh_token, &credentials.token_endpoint)
    else {
        anyhow::bail!("there is no refresh token");
    };
    let Some(client_id) = &credentials.client_id else {
        anyhow::bail!("the sign-in has no client id to refresh with");
    };
    transport::validate_server_url(token_endpoint)?;
    let client = crate::util::http::build_no_redirect_http_client(HTTP_TIMEOUT);
    let mut form: Vec<(&str, String)> = vec![
        ("grant_type", "refresh_token".to_string()),
        ("refresh_token", refresh_token.clone()),
        ("client_id", client_id.clone()),
    ];
    if let Some(secret) = &credentials.client_secret {
        form.push(("client_secret", secret.clone()));
    }
    let response = client
        .post(token_endpoint)
        .form(&form)
        .send()
        .await
        .context("the token refresh could not be sent")?;
    if !response.status().is_success() {
        let status = response.status();
        // Only a refused grant ends the sign-in; a transient error or rate limit leaves the
        // credential.
        if !refusal_ends_the_sign_in(status.as_u16()) {
            anyhow::bail!("the token refresh was refused by the server ({status}) — try again");
        }
        // An owner action during the request owns the state; this failure must not write an expiry
        // of its own.
        if !store::claim_holds(owner).await {
            anyhow::bail!("the connection's credentials changed before the refresh finished");
        }
        credentials::clear_tokens(owner).await?;
        // Only a login fixes this now; the reason opens on the sentence scripts match.
        let reason = format!("{} again", super::sign_in_required(name));
        store::store()
            .set_state(owner, ServerState::AwaitingSignIn, Some(&reason))
            .await?;
        anyhow::bail!(reason);
    }
    let body: Value = response
        .json()
        .await
        .context("the token refresh answered no JSON")?;
    // A connection signed out, disabled, reconfigured or removed during the refresh must not write
    // its tokens back: they would recreate the dropped credential or reach a new target.
    if !store::claim_holds(owner).await {
        anyhow::bail!("the connection's credentials changed before the tokens were written");
    }
    write_token_response(owner, &body, token_endpoint).await
}

/// Whether a token endpoint's answer ends the sign-in: a refused grant does, a transient error or a
/// rate limit does not.
fn refusal_ends_the_sign_in(status: u16) -> bool {
    matches!(status, 400 | 401 | 403)
}

async fn write_token_response(
    owner: &store::WriteClaim,
    body: &Value,
    token_endpoint: &str,
) -> Result<()> {
    let access = body["access_token"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("the token answer carried no access_token"))?;
    let refresh = body["refresh_token"].as_str();
    let expires_at = body["expires_in"]
        .as_u64()
        .map(|seconds| unix_now() + i64::try_from(seconds).unwrap_or(i64::MAX));
    anyhow::ensure!(
        credentials::write_tokens(
            owner,
            access,
            refresh,
            expires_at,
            token_endpoint,
            body["scope"].as_str(),
        )
        .await?,
        "the connection's credentials changed before the tokens were written"
    );
    Ok(())
}

async fn prepare(name: &str, row: &ServerRow, owner: &store::WriteClaim) -> Result<Prepared> {
    let existing = credentials::load(name).await?;
    let client = crate::util::http::build_no_redirect_http_client(HTTP_TIMEOUT);
    let Discovered {
        metadata,
        authorization_endpoint,
        token_endpoint,
        scopes,
    } = discover(&client, &row.target).await?;
    transport::validate_server_url(&authorization_endpoint)?;
    transport::validate_server_url(&token_endpoint)?;

    let (client_id, client_secret) = choose_client(&client, &metadata, &existing, owner).await?;
    let verifier = random_b64url(32);
    let challenge = b64url(&Sha256::digest(verifier.as_bytes()));
    let state = random_b64url(16);
    Ok(Prepared {
        authorization_endpoint,
        token_endpoint,
        client_id,
        client_secret,
        scopes,
        verifier,
        challenge,
        state,
    })
}

struct Discovered {
    metadata: Value,
    authorization_endpoint: String,
    token_endpoint: String,
    scopes: Option<String>,
}

/// Find the authorization server and the rights: the resource document first, the named server's
/// metadata second.
async fn discover(client: &reqwest::Client, server_url: &str) -> Result<Discovered> {
    let resource_urls = resource_document_urls(server_url);
    let found = resource_document(client, &resource_urls).await;
    // A document naming no authorization server is not one: a server publishing nothing usable
    // keeps its origin.
    let issuer = found
        .as_ref()
        .and_then(|(_, document)| issuer_of(document))
        .map_or_else(|| origin_of(server_url), str::to_string);
    let server_urls = authorization_metadata_urls(&issuer);
    let Some((metadata, authorization_endpoint, token_endpoint)) =
        authorization_metadata(client, &server_urls).await
    else {
        return Err(discovery_refusal(
            server_url,
            found.as_ref().map(|(url, _)| url.as_str()),
            &issuer,
            &resource_urls,
            &server_urls,
        ));
    };
    let scopes = scopes_of_documents(found.as_ref().map(|(_, document)| document), &metadata);
    Ok(Discovered {
        metadata,
        authorization_endpoint,
        token_endpoint,
        scopes,
    })
}

/// Where a resource's document may be: the well-known location for its path (RFC 9728 §3.1), then
/// the origin root, which is all a root-mounted server publishes.
fn resource_document_urls(server_url: &str) -> Vec<String> {
    let root = format!(
        "{}/.well-known/oauth-protected-resource",
        origin_of(server_url)
    );
    let path = url::Url::parse(server_url).map_or_else(
        |_| String::new(),
        |parsed| parsed.path().trim_end_matches('/').to_string(),
    );
    if path.is_empty() {
        vec![root]
    } else {
        vec![format!("{root}{path}"), root]
    }
}

/// The resource's document, at the first location answering with one naming an authorization
/// server; one that answers without is not this server's and its scopes are not read.
async fn resource_document(client: &reqwest::Client, urls: &[String]) -> Option<(String, Value)> {
    for url in urls {
        if let Some(document) = get_json(client, url).await
            && issuer_of(&document).is_some()
        {
            return Some((url.clone(), document));
        }
    }
    None
}

fn issuer_of(document: &Value) -> Option<&str> {
    document["authorization_servers"]
        .as_array()?
        .first()?
        .as_str()
}

fn authorization_metadata_urls(issuer: &str) -> Vec<String> {
    let issuer = issuer.trim_end_matches('/');
    [
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
    ]
    .map(|path| format!("{issuer}{path}"))
    .to_vec()
}

/// The authorization server's metadata: the first location answering with the two endpoints a
/// sign-in needs.
async fn authorization_metadata(
    client: &reqwest::Client,
    urls: &[String],
) -> Option<(Value, String, String)> {
    for url in urls {
        let Some(metadata) = get_json(client, url).await else {
            continue;
        };
        if let Some((authorization_endpoint, token_endpoint)) = endpoints_of(&metadata) {
            return Some((metadata, authorization_endpoint, token_endpoint));
        }
    }
    None
}

fn endpoints_of(metadata: &Value) -> Option<(String, String)> {
    Some((
        metadata["authorization_endpoint"].as_str()?.to_string(),
        metadata["token_endpoint"].as_str()?.to_string(),
    ))
}

/// The refusal for a discovery that found nothing, naming every address tried — the resource's and
/// the server's — so a silent authorization server is not reported as the server's fault.
fn discovery_refusal(
    server_url: &str,
    resource_document: Option<&str>,
    issuer: &str,
    resource_urls: &[String],
    server_urls: &[String],
) -> anyhow::Error {
    let servers = format!(
        "the authorization metadata at {}",
        server_urls.join(" and ")
    );
    match resource_document {
        Some(url) => anyhow::anyhow!(
            "the authorization server at {issuer} publishes no authorization metadata — \
             {server_url} names it in its resource document at {url}. Tried {servers}"
        ),
        None => anyhow::anyhow!(
            "the server at {server_url} publishes no authorization metadata — it may not support \
             OAuth. Tried the resource document at {} and {servers}",
            resource_urls.join(" and ")
        ),
    }
}

/// The registration order: a pre-registered client, then the client metadata document, then dynamic
/// registration, then asking.
async fn choose_client(
    client: &reqwest::Client,
    metadata: &Value,
    existing: &credentials::Credentials,
    owner: &store::WriteClaim,
) -> Result<(String, Option<String>)> {
    if let Some(client_id) = &existing.client_id {
        return Ok((client_id.clone(), existing.client_secret.clone()));
    }
    if metadata["client_id_metadata_document_supported"].as_bool() == Some(true) {
        return Ok((super::CLIENT_METADATA_URL.to_string(), None));
    }
    if let Some(endpoint) = metadata["registration_endpoint"].as_str() {
        transport::validate_server_url(endpoint)?;
        let body = super::client_metadata();
        let response = client
            .post(endpoint)
            .json(&body)
            .send()
            .await
            .context("dynamic client registration could not be sent")?;
        if response.status().is_success() {
            let answer: Value = response
                .json()
                .await
                .context("dynamic client registration answered no JSON")?;
            if let Some(client_id) = answer["client_id"].as_str() {
                let secret = answer["client_secret"].as_str().map(str::to_string);
                // Store the registration so a later login reuses it; the write carries this
                // sign-in's claim.
                credentials::save_static(owner, None, Some(client_id), secret.as_deref()).await?;
                return Ok((client_id.to_string(), secret));
            }
        }
    }
    anyhow::bail!(
        "the server accepts no client this product can register — it requires a pre-registered \
         client; register one with the provider and pass --client-id (and --client-secret when it \
         has one)"
    )
}

fn scopes_of_documents(resource: Option<&Value>, server: &Value) -> Option<String> {
    resource.and_then(scopes_of).or_else(|| scopes_of(server))
}

fn scopes_of(metadata: &Value) -> Option<String> {
    let scopes = metadata["scopes_supported"].as_array()?;
    let joined = scopes
        .iter()
        .filter_map(Value::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    (!joined.is_empty()).then_some(joined)
}

fn authorization_url(server_url: &str, prepared: &Prepared) -> Result<String> {
    let mut url = url::Url::parse(&prepared.authorization_endpoint)
        .context("the authorization endpoint is not a URL")?;
    {
        let mut query = url.query_pairs_mut();
        query.append_pair("response_type", "code");
        query.append_pair("client_id", &prepared.client_id);
        query.append_pair("redirect_uri", super::CALLBACK_URL.as_str());
        query.append_pair("code_challenge", &prepared.challenge);
        query.append_pair("code_challenge_method", "S256");
        query.append_pair("state", &prepared.state);
        // `access_type=offline` is how Google issues a refresh token at all; unknown parameters are
        // ignored (RFC 6749 §3.1), so neither is gated on the provider.
        query.append_pair("access_type", "offline");
        query.append_pair("prompt", "consent");
        query.append_pair("resource", server_url);
        if let Some(scopes) = &prepared.scopes {
            query.append_pair("scope", scopes);
        }
    }
    Ok(url.to_string())
}

/// Wait for the callback, verify the state, exchange the code and write the tokens. A request that
/// is not the callback — a preconnect, a reload, a favicon — is answered and the flow keeps
/// waiting.
async fn flow(
    owner: &store::WriteClaim,
    listener: tokio::net::TcpListener,
    prepared: &Prepared,
    cancel: &tokio_util::sync::CancellationToken,
) -> Result<()> {
    use tokio::io::AsyncReadExt as _;

    let deadline = tokio::time::Instant::now() + FLOW_TIMEOUT;
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let (mut stream, _) = tokio::time::timeout(remaining, listener.accept())
            .await
            .map_err(|_| anyhow::anyhow!("the sign-in expired"))?
            .context("the sign-in callback could not be accepted")?;
        let mut buffer = vec![0u8; 8192];
        let read = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut buffer)).await;
        let Ok(Ok(read)) = read else {
            continue;
        };
        let request = String::from_utf8_lossy(&buffer[..read]);
        let Some(target) = request
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
        else {
            let _ = respond(&mut stream, "400 Bad Request", "Malformed request.").await;
            continue;
        };
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let mut code = None;
        let mut state = None;
        let mut error = None;
        for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
            match key.as_ref() {
                "code" => code = Some(value.into_owned()),
                "state" => state = Some(value.into_owned()),
                "error" => error = Some(value.into_owned()),
                _ => {}
            }
        }
        if path != "/callback" || (code.is_none() && state.is_none() && error.is_none()) {
            let _ = respond(&mut stream, "404 Not Found", "Not the sign-in callback.").await;
            continue;
        }
        // The page tells the browser the truth: the sign-in counts only if the state is the one
        // this flow issued and the flow was not cancelled.
        let ours = state.as_deref() == Some(prepared.state.as_str()) && !cancel.is_cancelled();
        let body = if ours && error.is_none() {
            "MahBot is signed in. You can close this window."
        } else {
            "The sign-in was not completed. You can close this window."
        };
        let _ = respond(&mut stream, "200 OK", body).await;

        if !ours {
            // A stray request on the loopback port is not this flow's answer; the page said so.
            continue;
        }
        if let Some(error) = error {
            anyhow::bail!("the provider refused the sign-in: {error}");
        }
        let code = code.ok_or_else(|| anyhow::anyhow!("the sign-in callback carried no code"))?;
        return exchange(owner, prepared, &code, cancel).await;
    }
}

async fn respond(
    stream: &mut tokio::net::TcpStream,
    status: &str,
    body: &str,
) -> std::io::Result<()> {
    use tokio::io::AsyncWriteExt as _;
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await
}

async fn exchange(
    owner: &store::WriteClaim,
    prepared: &Prepared,
    code: &str,
    cancel: &tokio_util::sync::CancellationToken,
) -> Result<()> {
    let client = crate::util::http::build_no_redirect_http_client(HTTP_TIMEOUT);
    let mut form: Vec<(&str, String)> = vec![
        ("grant_type", "authorization_code".to_string()),
        ("code", code.to_string()),
        ("redirect_uri", super::CALLBACK_URL.as_str().to_string()),
        ("client_id", prepared.client_id.clone()),
        ("code_verifier", prepared.verifier.clone()),
    ];
    if let Some(secret) = &prepared.client_secret {
        form.push(("client_secret", secret.clone()));
    }
    let response = client
        .post(&prepared.token_endpoint)
        .form(&form)
        .send()
        .await
        .context("the token request could not be sent")?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        anyhow::bail!(
            "the token request failed ({status}): {}",
            crate::util::truncate(&body, 300)
        );
    }
    let body: Value = response
        .json()
        .await
        .context("the token answer was no JSON")?;
    // A sign-in signed out, disabled, removed or reconfigured during the token request must not
    // write its tokens back; the token write carries the same claim, so this check is the reason
    // the caller gets.
    if cancel.is_cancelled() || !store::claim_holds(owner).await {
        anyhow::bail!("the sign-in was cancelled before its tokens were written");
    }
    // A static token and an OAuth token are alternatives: the sign-in replaces the static one.
    write_token_response(owner, &body, &prepared.token_endpoint).await?;
    credentials::clear_field(owner, "token").await.map(|_| ())
}

async fn get_json(client: &reqwest::Client, url: &str) -> Option<Value> {
    if transport::validate_server_url(url).is_err() {
        return None;
    }
    let response = client.get(url).send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.json().await.ok()
}

fn origin_of(url: &str) -> String {
    url::Url::parse(url).map_or_else(
        |_| url.trim_end_matches('/').to_string(),
        |parsed| {
            let mut origin = parsed.clone();
            origin.set_path("");
            origin.set_query(None);
            origin.set_fragment(None);
            origin.to_string().trim_end_matches('/').to_string()
        },
    )
}

fn random_b64url(bytes: usize) -> String {
    let mut buffer = vec![0u8; bytes];
    for chunk in buffer.chunks_mut(8) {
        let random = rand::random::<u64>().to_le_bytes();
        chunk.copy_from_slice(&random[..chunk.len()]);
    }
    b64url(&buffer)
}

fn b64url(bytes: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

/// Seconds since the Unix epoch, `0` if the clock is set before it.
fn unix_now() -> i64 {
    i64::try_from(crate::util::unix_millis() / 1000).unwrap_or(i64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A refused grant ends the sign-in; a transient error or rate limit leaves the credential.
    #[test]
    fn only_a_refused_grant_ends_the_sign_in() {
        for status in [400, 401, 403] {
            assert!(refusal_ends_the_sign_in(status), "{status} is a refusal");
        }
        for status in [408, 429, 500, 502, 503] {
            assert!(
                !refusal_ends_the_sign_in(status),
                "{status} is transient and must not clear the credential"
            );
        }
    }

    /// A token is renewed a minute before it runs out; a sign-in only while the store holds a
    /// refresh token, its endpoint and its client.
    #[test]
    fn only_a_token_about_to_run_out_is_renewed() {
        let mut credentials = credentials::Credentials {
            access_token: Some("access".to_string()),
            refresh_token: Some("refresh".to_string()),
            client_id: Some("client".to_string()),
            token_endpoint: Some("https://example.test/token".to_string()),
            ..credentials::Credentials::default()
        };
        assert!(credentials.renewable());
        credentials.expires_at = Some(unix_now() + 600);
        assert!(!expired(&credentials));
        credentials.expires_at = Some(unix_now() + 30);
        assert!(expired(&credentials), "a minute of margin");
        credentials.expires_at = None;
        assert!(!expired(&credentials));
        credentials.token = Some("static".to_string());
        assert!(!credentials.renewable());
        assert!(!expired_at(None, Some(0)));
    }

    /// A sign-out drops every credential and bumps the generation, so an in-flight write cannot
    /// restore it, and a running flow is cancelled.
    #[tokio::test]
    async fn a_sign_out_drops_the_credentials_and_invalidates_what_was_in_flight() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = "mcp-oauth-logout";
        let store = store::store();
        let _ = store.remove(name).await;
        store
            .upsert(
                name,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert");
        let owner = store::WriteClaim::action(name);
        credentials::save_static(&owner, Some("a-static-token"), Some("client"), None)
            .await
            .expect("static");
        credentials::write_tokens(
            &owner,
            "access",
            Some("refresh"),
            None,
            "https://example.test/token",
            Some("read write"),
        )
        .await
        .expect("tokens");
        let epoch = credentials::epoch(name);
        let (_, cancel) = super::super::begin_sign_in(name).expect("the sign-in slot");

        assert_eq!(
            super::logout(name).await.expect("logout"),
            super::SignedOut::Credentials
        );

        assert!(cancel.is_cancelled(), "a running flow is cancelled");
        let held = credentials::load(name).await.expect("read");
        assert!(held.token.is_none(), "the static token is dropped");
        assert!(held.access_token.is_none(), "the OAuth token is dropped");
        assert!(
            held.scope.is_none(),
            "the previous server's scope goes with the tokens"
        );
        assert_eq!(
            held.client_id.as_deref(),
            Some("client"),
            "the client registration outlives the sign-out"
        );
        assert!(
            credentials::epoch(name) > epoch,
            "the credential generation moved, so an in-flight start or refresh is stale"
        );
        let row = store.require(name).await.expect("read");
        assert_eq!(row.state, ServerState::NotStarted);
        assert!(row.last_error.is_none());
        let _ = store.remove(name).await;
    }

    /// Both refusals: a local server has no sign-in, and a disabled connection is unreachable.
    #[tokio::test]
    async fn a_credential_command_refuses_a_local_or_disabled_connection() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let store = store::store();
        let local = "mcp-oauth-logout-local";
        let disabled = "mcp-oauth-logout-disabled";
        let _ = store.remove(local).await;
        let _ = store.remove(disabled).await;
        store
            .upsert(local, ServerKind::Local, "uvx", &[], &[])
            .await
            .expect("insert local");
        store
            .upsert(
                disabled,
                ServerKind::Remote,
                "https://example.test/mcp",
                &[],
                &[],
            )
            .await
            .expect("insert remote");
        store
            .set_state(
                &store::WriteClaim::action(disabled),
                ServerState::Disabled,
                None,
            )
            .await
            .expect("disable");

        let error = super::logout(local).await.expect_err("a local server");
        assert!(error.to_string().contains("needs no sign-in"), "{error}");
        let error = super::logout(disabled)
            .await
            .expect_err("a disabled server");
        assert!(error.to_string().contains("is disabled"), "{error}");
        let error = super::login(local).await.expect_err("a local server");
        assert!(error.to_string().contains("needs no sign-in"), "{error}");
        let error = super::login(disabled).await.expect_err("a disabled server");
        assert!(error.to_string().contains("is disabled"), "{error}");
        for name in [local, disabled] {
            let _ = store.remove(name).await;
        }
    }

    /// Long-lived access and consent on every sign-in, so a returning connection gets a refresh
    /// token too.
    #[test]
    fn the_authorization_request_asks_for_a_refresh_token_and_consent() {
        let prepared = Prepared {
            authorization_endpoint: "https://accounts.google.com/o/oauth2/v2/auth".to_string(),
            token_endpoint: "https://oauth2.googleapis.com/token".to_string(),
            client_id: "client".to_string(),
            client_secret: None,
            scopes: Some(
                "https://mail.google.com/ https://www.googleapis.com/auth/gmail.send".to_string(),
            ),
            verifier: "verifier".to_string(),
            challenge: "challenge".to_string(),
            state: "state".to_string(),
        };
        let url =
            authorization_url("https://gmailmcp.googleapis.com/mcp/v1", &prepared).expect("a URL");
        let query: std::collections::HashMap<_, _> = url::Url::parse(&url)
            .expect("a URL")
            .query_pairs()
            .into_owned()
            .collect();
        assert_eq!(
            query.get("access_type").map(String::as_str),
            Some("offline")
        );
        assert_eq!(query.get("prompt").map(String::as_str), Some("consent"));
        assert_eq!(
            query.get("scope").map(String::as_str),
            Some("https://mail.google.com/ https://www.googleapis.com/auth/gmail.send")
        );
        assert_eq!(
            query.get("resource").map(String::as_str),
            Some("https://gmailmcp.googleapis.com/mcp/v1")
        );
    }
}
