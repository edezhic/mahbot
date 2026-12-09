//! OAuth for a remote connection: PKCE over a fixed loopback listener, the server's authorization
//! metadata, and the registration order the protocol prescribes.
//!
//! The order is: a pre-registered client if one was supplied, then the client metadata document,
//! then dynamic registration. When none of the three is accepted the command reports what the
//! server requires and stops — the assistant then creates what it needs or tells the owner what
//! only he can do.
//!
//! The flow lives in the running product, not in the assistant's turn: `login` binds the listener,
//! starts the flow and returns the address at once, and a later `status` reports it while it runs.
//! Signing in never damages a connection: no connection state is written and no live connection is
//! dropped before the flow succeeds, so a server that works without authorization keeps working
//! through a sign-in and through a flow that cannot start or ends without tokens.

use std::time::Duration;

use anyhow::{Context as _, Result};
use base64::Engine as _;
use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::store::{self, ServerKind, ServerRow, ServerState};
use super::{credentials, transport};

/// How long the listener waits for the browser to come back.
const FLOW_TIMEOUT: Duration = Duration::from_mins(10);

/// The token request's bound.
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);

/// A prepared authorization request.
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

/// The record a credential command — `login`, `logout` — may work on: a remote connection that is
/// not switched off.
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

/// Start a sign-in. Returns the address to open at once; the flow continues in the running product.
///
/// No connection state is written and no live connection is dropped before the flow succeeds: a
/// connection that works — anonymously, with a static token, or already signed in — keeps working
/// while the sign-in runs, and a flow that cannot start or ends without tokens leaves it as usable
/// as it was.
pub(crate) async fn login(name: &str) -> Result<String> {
    let row = remote_connection(name).await?;
    // One sign-in at a time. The guard releases the slot on every early return, and once it is
    // moved into the spawned flow, when the flow ends.
    let Some((id, cancel)) = super::begin_sign_in(name) else {
        anyhow::bail!("a sign-in is already in progress — finish it or wait for it to expire");
    };
    let slot = SignInSlot(name.to_string(), id);
    // The record and the credential this sign-in belongs to: an owner action that changes either
    // while the flow runs — a sign-out, a disable, a removal, a reconfiguration, a replacement
    // token — owns the state, and the write below carries this claim.
    let owner = store::WriteClaim::background(&row);
    // Bind the fixed port BEFORE returning, so a taken port is reported to the caller rather than
    // discovered by a background flow.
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
    // A server that publishes no authorization metadata cannot be signed in to at all: the command
    // says so and the connection is untouched, still usable if it was.
    let prepared = prepare(name, &row, &owner).await?;
    let url = authorization_url(&row.target, &prepared)?;
    // An owner action that landed while the request was being prepared owns the connection: this
    // flow could only fail at its token write, so it is not started at all.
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
            // A flow the owner cancelled is not this task's to report: the canceller (`logout`,
            // `remove`, `disable`) has already left the record as it wants it.
            Ok(()) if !cancel.is_cancelled() => {
                // The tokens are written, and the live connection still carries the credential they
                // replace: the next call starts the server again with the new one. A connection the
                // owner changed while the flow ran is left alone — the write carries the claim.
                if !store::claim_holds(&owner).await {
                    return;
                }
                // The whole cached connection goes, pacing included: what it carried and what its
                // failures paced belong to the credential this sign-in replaced.
                super::client::forget_all(&server).await;
                let _ = store::store()
                    .set_state(&owner, ServerState::NotStarted, None)
                    .await;
                // The credential this connection now holds is a new one: a start that began with
                // the old one — and has not answered yet — must not write its verdict afterwards.
                credentials::bump_epoch(&server);
            }
            // Nothing was written, so the record, the credentials and the live connection are the
            // ones the flow found: a server that works without authorization keeps working.
            Err(error) if !cancel.is_cancelled() => {
                tracing::warn!(server = %server, error = %error, "the MCP sign-in did not complete");
            }
            _ => {}
        }
    });
    Ok(url)
}

/// Holds the single sign-in slot until the flow it was created for ends.
struct SignInSlot(String, u64);

impl Drop for SignInSlot {
    fn drop(&mut self) {
        super::end_sign_in(&self.0, self.1);
    }
}

/// What a sign-out did, for the answer the command prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SignedOut {
    /// The connection held credentials and they are dropped: it is not started, so the next call
    /// reconnects.
    Credentials,
    /// The connection held nothing, so nothing about it changed.
    Nothing,
    /// The connection held nothing; the sign-in that was running was stopped.
    SignInStopped,
}

/// Drop every credential a remote connection holds — its OAuth tokens and any static token — and
/// stop a sign-in still running for it.
///
/// A connection holding nothing is left exactly as it is: a server that needs no sign-in keeps
/// working, and the answer says there was nothing to drop. After a real sign-out the connection is
/// `not started`, so the next call reconnects with what is left: whether the server then demands
/// authorization is that call's discovery, never this command's assertion.
pub(crate) async fn logout(name: &str) -> Result<SignedOut> {
    remote_connection(name).await?;
    // A flow still running must not complete a sign-in the owner just signed out of, and a start
    // or refresh already in flight must not write the credential this sign-out drops back.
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
    // A live connection carries the credential this sign-out drops: it must not keep serving calls
    // behind a record that says the connection holds nothing.
    super::client::forget_all(name).await;
    store::store()
        .set_state(&owner, ServerState::NotStarted, None)
        .await?;
    Ok(SignedOut::Credentials)
}

/// The access token a request carries, refreshing an expired one and writing the fresh one back.
/// `None` means the connection needs no credential. The token alone: the transport adds the
/// `Bearer` scheme itself, so a prefixed value would reach the server as `Bearer Bearer …`.
///
/// A static token and an OAuth token are alternatives, never a pair: writing one clears the other
/// (`update --token` drops the OAuth tokens, a completed sign-in drops the static one), so the
/// precedence below never decides between two live credentials.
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
    let now = unix_now();
    let expired = credentials
        .expires_at
        .is_some_and(|expires_at| now + 60 >= expires_at);
    if !expired {
        return Ok(Some(access.clone()));
    }
    if credentials.refresh_token.is_some() && credentials.token_endpoint.is_some() {
        refresh(owner, credentials).await?;
        return Ok(credentials::load(owner.name()).await?.access_token);
    }
    anyhow::bail!(
        "the sign-in expired — run {}",
        super::sign_in_command(owner.name())
    )
}

/// Exchange a refresh token for a new access token, writing both back — if the connection is still
/// the one this refresh began with. A sign-out, a replacement token, a removal or a target change
/// that landed while the request was in flight owns the credentials.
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
        // Only a refused grant means the sign-in is over. A transient server error or a rate limit
        // leaves the credential in place: dropping it would force a full sign-in for a hiccup.
        if !refusal_ends_the_sign_in(status.as_u16()) {
            anyhow::bail!("the token refresh was refused by the server ({status}) — try again");
        }
        // A sign-out, a replacement token or a target change that landed while the request was in
        // flight owns the state; this failure must not replace it with an expiry of its own.
        if !store::claim_holds(owner).await {
            anyhow::bail!("the connection's credentials changed before the refresh finished");
        }
        credentials::clear_tokens(owner).await?;
        // An expired sign-in is a failure whose reason says so, never a permanent "awaiting".
        let reason = format!(
            "the sign-in expired — run {} again",
            super::sign_in_command(name)
        );
        store::store()
            .set_state(owner, ServerState::Failed, Some(&reason))
            .await?;
        anyhow::bail!(reason);
    }
    let body: Value = response
        .json()
        .await
        .context("the token refresh answered no JSON")?;
    // A connection signed out, disabled, reconfigured or removed while the refresh was in flight
    // must not write its tokens back: they would recreate the credential the owner just dropped,
    // or carry the old host's token to a new target. The write itself carries the same claim, so a
    // check that misses this one cannot let the tokens through either.
    if !store::claim_holds(owner).await {
        anyhow::bail!("the connection's credentials changed before the tokens were written");
    }
    write_token_response(owner, &body, token_endpoint).await
}

/// Whether a token endpoint's answer ends the sign-in. A refused grant does; a transient server
/// error or a rate limit does not — the credential stays and the next call tries again.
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

/// Discover the server's metadata, choose a client, and build the PKCE request.
async fn prepare(name: &str, row: &ServerRow, owner: &store::WriteClaim) -> Result<Prepared> {
    let existing = credentials::load(name).await?;
    let client = crate::util::http::build_no_redirect_http_client(HTTP_TIMEOUT);
    let issuer = protected_resource_issuer(&client, &row.target).await;
    let metadata = authorization_server_metadata(&client, &issuer).await?;
    let authorization_endpoint = metadata["authorization_endpoint"]
        .as_str()
        .ok_or_else(|| {
            anyhow::anyhow!("the server's authorization metadata names no authorization endpoint")
        })?
        .to_string();
    let token_endpoint = metadata["token_endpoint"]
        .as_str()
        .ok_or_else(|| {
            anyhow::anyhow!("the server's authorization metadata names no token endpoint")
        })?
        .to_string();
    transport::validate_server_url(&authorization_endpoint)?;
    transport::validate_server_url(&token_endpoint)?;

    let (client_id, client_secret) = choose_client(&client, &metadata, &existing, owner).await?;
    let scopes = scopes_of(&metadata);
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

/// The authorization server's issuer: the protected resource's metadata when it answers, else the
/// server's own origin.
async fn protected_resource_issuer(client: &reqwest::Client, server_url: &str) -> String {
    let origin = origin_of(server_url);
    let metadata_url = format!("{origin}/.well-known/oauth-protected-resource");
    if let Some(metadata) = get_json(client, &metadata_url).await
        && let Some(issuer) = metadata["authorization_servers"]
            .as_array()
            .and_then(|servers| servers.first())
            .and_then(Value::as_str)
    {
        return issuer.to_string();
    }
    origin
}

async fn authorization_server_metadata(client: &reqwest::Client, issuer: &str) -> Result<Value> {
    let issuer = issuer.trim_end_matches('/');
    for path in [
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
    ] {
        let url = format!("{issuer}{path}");
        if let Some(metadata) = get_json(client, &url).await
            && metadata["authorization_endpoint"].is_string()
            && metadata["token_endpoint"].is_string()
        {
            return Ok(metadata);
        }
    }
    anyhow::bail!(
        "the server at {issuer} publishes no authorization metadata — it may not support OAuth"
    )
}

/// The registration order: a pre-registered client, then the client metadata document, then
/// dynamic registration, then asking.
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
                // Store the registration so a later login reuses it. A registration the owner
                // removed or reconfigured the connection out from under meanwhile is not written:
                // the write carries this sign-in's claim.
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
        query.append_pair("redirect_uri", super::CALLBACK_URL);
        query.append_pair("code_challenge", &prepared.challenge);
        query.append_pair("code_challenge_method", "S256");
        query.append_pair("state", &prepared.state);
        query.append_pair("resource", server_url);
        if let Some(scopes) = &prepared.scopes {
            query.append_pair("scope", scopes);
        }
    }
    Ok(url.to_string())
}

/// Wait for the browser's callback, verify the state, exchange the code and write the tokens. A
/// request that is not the callback — a preconnect, a reload, a favicon — is answered and the flow
/// keeps waiting, within the same window.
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
        // The page tells the browser the truth: the sign-in counts only once its state is the one
        // this flow issued and the flow was not cancelled while the browser was away.
        let ours = state.as_deref() == Some(prepared.state.as_str()) && !cancel.is_cancelled();
        let body = if ours && error.is_none() {
            "MahBot is signed in. You can close this window."
        } else {
            "The sign-in was not completed. You can close this window."
        };
        let _ = respond(&mut stream, "200 OK", body).await;

        if !ours {
            // A stray request — a stale tab, a reload of an older flow's address, anything else on
            // the loopback port — is not this flow's answer: the page above already told the
            // browser the sign-in was not completed, and this flow keeps waiting for its own.
            continue;
        }
        if let Some(error) = error {
            anyhow::bail!("the provider refused the sign-in: {error}");
        }
        let code = code.ok_or_else(|| anyhow::anyhow!("the sign-in callback carried no code"))?;
        return exchange(owner, prepared, &code, cancel).await;
    }
}

/// Answer one callback request and close it.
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
        ("redirect_uri", super::CALLBACK_URL.to_string()),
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
    // A sign-in signed out, disabled, removed or reconfigured while the token request was in
    // flight must not write its tokens back: they would belong to a connection that no longer
    // wants them. The token write carries the same claim, so this check is the reason the caller
    // gets, not the only thing standing between the answer and the record.
    if cancel.is_cancelled() || !store::claim_holds(owner).await {
        anyhow::bail!("the sign-in was cancelled before its tokens were written");
    }
    // A static token and an OAuth token are alternatives: the sign-in replaces the static
    // credential the connection was using.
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

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| {
            i64::try_from(duration.as_secs()).unwrap_or(i64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dynamic-registration body and the published document are one description of the client:
    /// the document adds only the `client_id`. A field added to one and missed in the other fails
    /// here instead of at a provider's registration endpoint.
    #[test]
    fn the_registration_body_is_the_published_document() {
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/mcp-client.json"))
            .expect("the client metadata document is at the repository root");
        let doc: Value = serde_json::from_str(&raw).expect("mcp-client.json is JSON");
        let mut published = doc.as_object().expect("an object").clone();
        published.remove("client_id");
        assert_eq!(
            Value::Object(published),
            super::super::client_metadata(),
            "the registration body and mcp-client.json must describe the same client"
        );
    }

    /// The client metadata document is the `client_id` the metadata-document registration step
    /// sends, so its bytes are part of the protocol: the exact address, the product's name, the one
    /// loopback callback, and LF endings (a CRLF checkout would publish different bytes).
    #[test]
    fn the_client_metadata_document_matches_the_callback() {
        let raw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/mcp-client.json"))
            .expect("the client metadata document is at the repository root");
        assert!(!raw.contains('\r'), "mcp-client.json is pinned to LF");
        let doc: Value = serde_json::from_str(&raw).expect("mcp-client.json is JSON");
        assert_eq!(doc["client_id"], super::super::CLIENT_METADATA_URL);
        assert_eq!(doc["client_name"], super::super::CLIENT_NAME);
        assert_eq!(doc["redirect_uris"][0], super::super::CALLBACK_URL);
        assert_eq!(
            doc["redirect_uris"][0],
            format!(
                "http://{}:{}/callback",
                super::super::CALLBACK_HOST,
                super::super::CALLBACK_PORT
            )
        );
    }

    /// A refused grant ends the sign-in; a transient server error or a rate limit leaves the
    /// credential in place, so a hiccup does not cost the owner a full sign-in.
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

    /// A sign-out drops every credential and moves the connection's credential generation, so a
    /// start or a token refresh already in flight cannot write the credential it began with back —
    /// and a flow still running for the connection is cancelled. The state is one the next call
    /// reconnects from: never `awaiting sign-in` with an instruction the server may not need.
    #[tokio::test]
    async fn a_sign_out_drops_the_credentials_and_invalidates_what_was_in_flight() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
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

    /// Signing out of a connection that holds nothing is not a change: a server that needs no
    /// authorization keeps working, and nothing is written, dropped or invalidated.
    #[tokio::test]
    async fn a_sign_out_with_nothing_to_drop_changes_nothing() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        let name = "mcp-oauth-logout-nothing";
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
        // A client registration is what a sign-in exchanges, not a credential to sign out of.
        credentials::save_static(
            &store::WriteClaim::action(name),
            None,
            Some("client"),
            Some("secret"),
        )
        .await
        .expect("registration");
        let epoch = credentials::epoch(name);

        assert_eq!(
            super::logout(name).await.expect("logout"),
            super::SignedOut::Nothing
        );

        assert_eq!(
            credentials::epoch(name),
            epoch,
            "nothing moved, so nothing in flight is stale"
        );
        let row = store.require(name).await.expect("read");
        assert_eq!(row.state, ServerState::NotStarted);
        assert!(row.last_error.is_none());
        let held = credentials::load(name).await.expect("read");
        assert_eq!(held.client_secret.as_deref(), Some("secret"));

        // A sign-in still running is logout's documented business even with nothing to drop, and
        // the answer says that is what happened.
        let (_, cancel) = super::super::begin_sign_in(name).expect("the sign-in slot");
        assert_eq!(
            super::logout(name).await.expect("logout"),
            super::SignedOut::SignInStopped
        );
        assert!(cancel.is_cancelled(), "a running flow is cancelled");
        assert_eq!(
            store.require(name).await.expect("read").state,
            ServerState::NotStarted
        );
        let _ = store.remove(name).await;
    }

    /// The refusals both credential commands keep: a local server has no sign-in, and a disabled
    /// connection is not reachable at all.
    #[tokio::test]
    async fn a_credential_command_refuses_a_local_or_disabled_connection() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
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
        // A sign-in is refused by the same two rules, before it binds a port or writes anything.
        let error = super::login(local).await.expect_err("a local server");
        assert!(error.to_string().contains("needs no sign-in"), "{error}");
        let error = super::login(disabled).await.expect_err("a disabled server");
        assert!(error.to_string().contains("is disabled"), "{error}");
        for name in [local, disabled] {
            let _ = store.remove(name).await;
        }
    }
}
