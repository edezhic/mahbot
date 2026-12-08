//! The `mcp` tool: the model's one always-present dispatcher, and the command line's management
//! surface.
//!
//! The model-visible schema carries four actions — `describe`, `call`, `read_resource`,
//! `get_prompt`. The management actions (`list`, `add`, `remove`, `enable`, `disable`, `tools`,
//! `status`, `login`, `logout`, `search`, `grant`, `revoke`, `update`) are command line only: they
//! are accepted here because the command line's one transport is a tool call, but they are never
//! advertised, so the native tool array never changes shape when a connection does. (`reference` is
//! the command line's own static text and never reaches this tool.) A management action is refused
//! when the call did not come from the command line.

use std::fmt::Write as _;

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{Value, json};

use crate::mcp::{self, McpScope, ServerKind, ServerState, credentials, store, transport};

/// The four actions the model sees.
pub(crate) const MODEL_ACTIONS: [&str; 4] = ["describe", "call", "read_resource", "get_prompt"];

/// The management actions `manage` runs. A deliberate departure from the family-equals-tool rule:
/// a schema of these would be read every turn for work the model does through the command line.
/// (`reference` is not here: the command line answers it from its own text, never through a call.)
pub(crate) const CLI_ACTIONS: [&str; 13] = [
    "list", "add", "remove", "enable", "disable", "tools", "status", "login", "logout", "search",
    "grant", "revoke", "update",
];

/// Every argument name a command-line operation may fill. The model schema declares only the
/// dispatcher's, so the flag-tie test reads this list instead.
#[cfg(test)]
pub(crate) const CLI_ARGUMENTS: [&str; 13] = [
    "server",
    "target",
    "arg",
    "env",
    "token",
    "client_id",
    "client_secret",
    "tool",
    "on",
    "off",
    "query",
    "user",
    "role",
];

/// `KEY=VALUE` entries, split at the first `=`. The value may be empty and is a credential.
type Environment = Vec<(String, String)>;

/// A target resolved to how it runs: its kind, a local command's arguments, the environment entries
/// the command line supplied, and — for a local target — the invocation that was resolved, so the
/// PATH lookups behind it happen once per `add`/`update`.
struct Target {
    kind: ServerKind,
    args: Vec<String>,
    env: Environment,
    invocation: Option<transport::LocalInvocation>,
}

impl Target {
    /// The environment variable NAMES the record holds; the values are credentials.
    fn env_keys(&self) -> Vec<String> {
        self.env.iter().map(|(key, _)| key.clone()).collect()
    }
}

/// The one dispatcher.
pub(crate) struct McpTool {
    scope: McpScope,
}

impl McpTool {
    /// The tool's name, the one every surface names it by.
    pub(crate) const NAME: &'static str = "mcp";

    /// The owner's Assistant: every connection.
    #[must_use]
    pub(crate) const fn admin() -> Self {
        Self {
            scope: McpScope::All,
        }
    }

    /// A guest or custom role: exactly the connections granted to it.
    #[must_use]
    pub(crate) fn granted(servers: Vec<String>) -> Self {
        Self {
            scope: McpScope::Granted(servers),
        }
    }

    /// Run one call: a dispatcher action, or a management action the command line alone may reach.
    async fn dispatch(&self, args: &Value, output_dir: &std::path::Path) -> Result<String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("`action` is required — see the reference"))?;
        if CLI_ACTIONS.contains(&action) {
            anyhow::ensure!(
                crate::agent::tool_command_line(),
                "'{action}' is a command-line action — run `mahbot mcp {action}`; the `mcp` tool \
                 itself offers describe, call, read_resource and get_prompt"
            );
            anyhow::ensure!(
                self.scope == McpScope::All,
                "a granted connection cannot be reconfigured"
            );
            return self.manage(action, args).await;
        }
        match action {
            "describe" => {
                let server = self.server(args)?;
                if let Some(tool) = optional(args, "tool").filter(|tool| !tool.is_empty()) {
                    mcp::client::describe_tool(server, &tool).await
                } else {
                    // The whole catalogue can be large: it is spilled like any other answer over
                    // the budget, so nothing the model receives is unbounded.
                    let text = mcp::client::describe_server(server).await?;
                    Ok(mcp::render::spill(output_dir, server, "describe", &text).await)
                }
            }
            "call" => {
                let server = self.server(args)?;
                let tool = required(args, "tool")?;
                let arguments = arguments_of(args)?;
                mcp::client::call_tool(server, tool, arguments, output_dir).await
            }
            "read_resource" => {
                let server = self.server(args)?;
                let uri = required(args, "uri")?;
                mcp::client::read_resource(server, uri, output_dir).await
            }
            "get_prompt" => {
                let server = self.server(args)?;
                let prompt = required(args, "prompt")?;
                let arguments = arguments_of(args)?;
                mcp::client::get_prompt(server, prompt, arguments, output_dir).await
            }
            other => anyhow::bail!(
                "unknown action '{other}' — the `mcp` tool offers describe, call, read_resource \
                 and get_prompt"
            ),
        }
    }

    /// The connection a dispatcher action names, refused when it is outside this caller's scope.
    fn server<'a>(&self, args: &'a Value) -> Result<&'a str> {
        let server = required(args, "server")?;
        anyhow::ensure!(
            self.scope.reaches(server),
            "no MCP server named '{server}' is available to you"
        );
        Ok(server)
    }

    async fn manage(&self, action: &str, args: &Value) -> Result<String> {
        match action {
            "list" => self.list().await,
            "add" => self.add(args).await,
            "update" => self.update(args).await,
            "remove" => self.remove(args).await,
            "enable" => self.set_enabled(args, true).await,
            "disable" => self.set_enabled(args, false).await,
            "tools" => self.tools(args).await,
            "status" => self.status(args).await,
            "login" => {
                let server = required(args, "server")?;
                let start = mcp::oauth::login(server).await?;
                Ok(format!(
                    "Open this address to sign in to '{server}':\n{}\n\nThe state is awaiting \
                     sign-in. The flow runs in the product, so it survives this turn; check \
                     `mahbot mcp status --server {server}` when the browser is done.",
                    start.url
                ))
            }
            "logout" => {
                let server = required(args, "server")?;
                mcp::oauth::logout(server).await?;
                Ok(format!(
                    "'{server}' is awaiting sign-in again; its credentials are gone."
                ))
            }
            "search" => self.search(args).await,
            "grant" => self.grant(args, true).await,
            "revoke" => self.grant(args, false).await,
            other => anyhow::bail!("unknown action '{other}'"),
        }
    }

    async fn list(&self) -> Result<String> {
        let rows = store::store().list().await?;
        if rows.is_empty() {
            return Ok("No MCP servers are configured.".to_string());
        }
        let mut out = String::new();
        for row in rows {
            let _ = write!(
                out,
                "{} — {}, {} tools",
                row.name,
                row.state.label(),
                row.enabled_tool_count()
            );
            if let Some(error) = row.last_error.as_deref() {
                // One connection is one line: a local server's quoted stderr may hold several.
                let _ = write!(out, ": {}", error.replace(['\n', '\r'], " "));
            }
            out.push('\n');
        }
        Ok(out.trim_end().to_string())
    }

    async fn add(&self, args: &Value) -> Result<String> {
        let name = required(args, "server")?;
        validate_name(name)?;
        anyhow::ensure!(
            !store::store().exists(name).await?,
            "an MCP server named '{name}' already exists — use `update` to change it"
        );
        let target = required(args, "target")?;
        let resolved = self
            .resolve(target, string_list(args, "arg"), string_list(args, "env"))
            .await?;
        refuse_remote_only_credentials(resolved.kind, args)?;
        // A name that was removed earlier leaves no failure counter behind.
        mcp::client::forget_all(name).await;
        // The record is written first: an `add` that fails here must not leave credential rows no
        // record names.
        store::store()
            .upsert(
                name,
                resolved.kind,
                target,
                &resolved.args,
                &resolved.env_keys(),
            )
            .await?;
        for (key, value) in &resolved.env {
            credentials::set_env(&store::WriteClaim::action(name), key, value).await?;
        }
        credentials::save_static(
            &store::WriteClaim::action(name),
            optional(args, "token").as_deref(),
            optional(args, "client_id").as_deref(),
            optional(args, "client_secret").as_deref(),
        )
        .await?;
        self.settle_initial_state(name, target, &resolved).await?;
        let row = store::store().require(name).await?;
        Ok(format!(
            "Added '{}' ({}): {}",
            row.name,
            row.kind.as_str(),
            row.state.label()
        ))
    }

    async fn update(&self, args: &Value) -> Result<String> {
        let name = required(args, "server")?;
        let existing = store::store().require(name).await?;
        let target = optional(args, "target").unwrap_or_else(|| existing.target.clone());
        let target_moved = target != existing.target;
        let args_changed = args.get("arg").is_some();
        let env_changed = args.get("env").is_some();
        // A new target is a different server: its arguments and environment are the ones this
        // update names. On the same target an absent `--arg` or `--env` keeps what the record has.
        // Resolving is what screens the URL, probes for the retired transport and does the PATH
        // lookups; a credential-only update does none of it.
        let resolved = if target_moved || args_changed || env_changed {
            Some(
                self.resolve(
                    &target,
                    if args_changed || target_moved {
                        string_list(args, "arg")
                    } else {
                        existing.args.clone()
                    },
                    if env_changed || target_moved {
                        string_list(args, "env")
                    } else {
                        Vec::new()
                    },
                )
                .await?,
            )
        } else {
            None
        };
        let kind = resolved
            .as_ref()
            .map_or(existing.kind, |resolved| resolved.kind);
        refuse_remote_only_credentials(kind, args)?;
        // A different server: the target string moved, or the same string now resolves to the other
        // kind. Both replace what the old one described.
        let server_replaced = target_moved || kind != existing.kind;
        let new_args = resolved
            .as_ref()
            .map_or_else(|| existing.args.clone(), |resolved| resolved.args.clone());
        // A remote target holds no environment; a local one keeps the keys the record has unless
        // this update names a new set, and a new target starts with the set this update gives it.
        let env_keys = if kind == ServerKind::Remote {
            Vec::new()
        } else if env_changed || server_replaced {
            resolved.as_ref().map(Target::env_keys).unwrap_or_default()
        } else {
            existing.env_keys.clone()
        };
        // A credential-only change must not touch the record: the catalogue the last start
        // reported still describes the same target, and `describe` keeps working until the next
        // start.
        let record_changed =
            server_replaced || new_args != existing.args || env_keys != existing.env_keys;
        let credential_supplied = ["token", "client_id", "client_secret"]
            .iter()
            .any(|flag| args.get(*flag).is_some())
            || env_changed;
        // Before anything is written: a start or a refresh already in flight belongs to the
        // credential this update replaces and must not write it back mid-change.
        if record_changed || credential_supplied {
            credentials::bump_epoch(name);
        }
        // The old server's whole credential goes before the record names the new one: a failure
        // between the two must never leave the new target holding the previous server's credential,
        // and nothing it issued — its OAuth tokens, its static token, the client registered with its
        // authorization server, the environment it was given — applies to a different one. What this
        // update supplies is written afterwards.
        if server_replaced {
            mcp::cancel_sign_in(name);
            credentials::clear_all(&store::WriteClaim::action(name), &existing.env_keys).await?;
        }
        if optional(args, "token").is_some_and(|token| !token.is_empty()) {
            // A static token replaces whatever a flow in flight would produce.
            mcp::cancel_sign_in(name);
        }
        if record_changed {
            store::store()
                .upsert(name, kind, &target, &new_args, &env_keys)
                .await?;
            if let Some(resolved) = &resolved {
                // A missing `uvx` or Node is visible now, not only at first use.
                self.settle_initial_state(name, &target, resolved).await?;
            }
        }
        if env_keys != existing.env_keys {
            // A key the new environment no longer names loses its stored value rather than
            // lingering as an unreachable credential.
            for removed in existing
                .env_keys
                .iter()
                .filter(|key| !env_keys.contains(key))
            {
                credentials::clear_env(&store::WriteClaim::action(name), removed).await?;
            }
        }
        self.write_credentials(name, kind, args, resolved.as_ref())
            .await?;
        // A credential written for a connection that could not use it — awaiting a sign-in, or
        // failed with the credential this update replaces — is only useful once a start tries
        // again. The record is untouched, so this is the credential-only case; a disabled
        // connection stays disabled, and an update that supplies no credential changes nothing.
        if !record_changed
            && credential_supplied
            && matches!(
                existing.state,
                ServerState::AwaitingSignIn | ServerState::Failed
            )
        {
            store::store()
                .set_state(
                    &store::WriteClaim::action(name),
                    ServerState::NotStarted,
                    None,
                )
                .await?;
        }
        if record_changed || credential_supplied {
            // An update that changed nothing leaves the live connection alone.
            mcp::client::forget_all(name).await;
        }
        Ok(format!("Updated '{name}'."))
    }

    /// Write the credentials an `add` or `update` names. A local connection holds none of the
    /// remote ones — one left from an earlier target would linger as a secret nothing uses.
    async fn write_credentials(
        &self,
        name: &str,
        kind: ServerKind,
        args: &Value,
        resolved: Option<&Target>,
    ) -> Result<()> {
        let claim = store::WriteClaim::action(name);
        if let Some(resolved) = resolved {
            for (key, value) in &resolved.env {
                credentials::set_env(&claim, key, value).await?;
            }
        }
        if kind == ServerKind::Local {
            for field in ["token", "client_id", "client_secret"] {
                credentials::clear_field(&claim, field).await?;
            }
        }
        if let Some(token) = optional(args, "token") {
            if token.is_empty() {
                credentials::clear_field(&claim, "token").await?;
            } else {
                credentials::save_static(&claim, Some(&token), None, None).await?;
                // A static token replaces the OAuth credential: the connection uses this one now.
                credentials::clear_tokens(&claim).await?;
            }
        }
        if let Some(client_id) = optional(args, "client_id") {
            credentials::save_static(&claim, None, Some(&client_id), None).await?;
        }
        if let Some(secret) = optional(args, "client_secret") {
            if secret.is_empty() {
                credentials::clear_field(&claim, "client_secret").await?;
            } else {
                credentials::save_static(&claim, None, None, Some(&secret)).await?;
            }
        }
        Ok(())
    }

    /// Resolve the target to its kind, arguments and environment, refusing a retired transport or
    /// an interpreter a server may not use.
    async fn resolve(
        &self,
        target: &str,
        args_list: Vec<String>,
        env_entries: Vec<String>,
    ) -> Result<Target> {
        let env = parse_env(&env_entries)?;
        let is_url =
            url::Url::parse(target).is_ok_and(|parsed| matches!(parsed.scheme(), "http" | "https"));
        anyhow::ensure!(
            is_url || !target.contains("://"),
            "'{target}' is not a server URL — a remote server is http or https, and a local \
             server is a command run on this machine"
        );
        if is_url {
            transport::validate_server_url(target)?;
            anyhow::ensure!(
                args_list.is_empty(),
                "a remote server takes no --arg; its arguments are part of the URL"
            );
            anyhow::ensure!(
                env.is_empty(),
                "a remote server takes no --env; its credential is --token"
            );
            if transport::is_retired_transport(target).await {
                anyhow::bail!(
                    "the server at {target} speaks only the retired 2024-11-05 HTTP+SSE \
                     transport, which this client does not speak — it must offer the current \
                     Streamable HTTP transport"
                );
            }
            return Ok(Target {
                kind: ServerKind::Remote,
                args: Vec::new(),
                env: Vec::new(),
                invocation: None,
            });
        }
        let invocation = transport::local_invocation(target, &args_list)?;
        Ok(Target {
            kind: ServerKind::Local,
            args: args_list,
            env,
            invocation: Some(invocation),
        })
    }

    /// Set the state an `add` or `update` should report at once: a missing `uvx` or Node is visible
    /// now, not only at first use. A disabled connection stays disabled.
    async fn settle_initial_state(
        &self,
        name: &str,
        target: &str,
        resolved: &Target,
    ) -> Result<()> {
        let Some(invocation) = &resolved.invocation else {
            return Ok(());
        };
        if store::store().require(name).await?.state == ServerState::Disabled {
            return Ok(());
        }
        if let Some(hint) = transport::missing_prerequisite(invocation, target).await {
            store::store()
                .set_state(
                    &store::WriteClaim::action(name),
                    ServerState::Failed,
                    Some(hint),
                )
                .await?;
        }
        Ok(())
    }

    async fn remove(&self, args: &Value) -> Result<String> {
        let name = required(args, "server")?;
        mcp::remove(name).await?;
        Ok(format!("Removed '{name}'."))
    }

    async fn set_enabled(&self, args: &Value, enabled: bool) -> Result<String> {
        let name = required(args, "server")?;
        mcp::set_enabled(name, enabled).await?;
        Ok(format!(
            "'{name}' is {}.",
            if enabled { "enabled" } else { "disabled" }
        ))
    }

    async fn tools(&self, args: &Value) -> Result<String> {
        let name = required(args, "server")?;
        let row = store::store().require(name).await?;
        anyhow::ensure!(
            row.state != ServerState::Disabled,
            "'{name}' is disabled — enable it first"
        );
        let tool = optional(args, "tool");
        anyhow::ensure!(
            tool.is_some() || (args.get("on").is_none() && args.get("off").is_none()),
            "--on and --off switch one tool: give --tool as well"
        );
        let Some(tool) = tool else {
            // Listing a connection's tools is the first call that needs a server that has never
            // started: it starts here, not at boot and not on add. A failed one is started again
            // from scratch, so a catalogue it could not read is re-read.
            let row = if matches!(row.state, ServerState::NotStarted | ServerState::Failed) {
                mcp::client::forget(name).await;
                mcp::client::connect(name).await?;
                store::store().require(name).await?
            } else {
                row
            };
            if row.tools.is_empty() {
                return Ok(format!(
                    "'{name}' is {} and has reported no tools.",
                    row.state.label()
                ));
            }
            let mut out = String::new();
            for entry in &row.tools {
                let state = if row.disabled_tools.contains(&entry.name) {
                    "off"
                } else {
                    "on"
                };
                let description = entry.description.as_deref().unwrap_or("");
                let _ = writeln!(out, "{} [{}] {}", entry.name, state, description);
            }
            return Ok(out.trim_end().to_string());
        };
        let on = args.get("on").and_then(Value::as_bool) == Some(true);
        let off = args.get("off").and_then(Value::as_bool) == Some(true);
        anyhow::ensure!(
            on != off,
            "give exactly one of --on or --off to switch '{tool}'"
        );
        anyhow::ensure!(
            row.tools.iter().any(|entry| entry.name == tool),
            "'{name}' reports no tool named '{tool}'"
        );
        store::store().set_tool_enabled(name, &tool, on).await?;
        Ok(format!(
            "Tool '{tool}' of '{name}' is {}.",
            if on { "on" } else { "off" }
        ))
    }

    async fn status(&self, args: &Value) -> Result<String> {
        let name = required(args, "server")?;
        let row = store::store().require(name).await?;
        let credentials = credentials::load(name).await?;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{name}\n  kind: {}\n  state: {}",
            row.kind.as_str(),
            row.state.label()
        );
        if row.kind == ServerKind::Remote {
            let _ = writeln!(out, "  address: {}", row.target);
        } else {
            let invocation = transport::local_invocation(&row.target, &row.args).map_or_else(
                |error| error.to_string(),
                |invocation| invocation.describe(),
            );
            let _ = writeln!(out, "  command: {invocation}");
            if !row.env_keys.is_empty() {
                let _ = writeln!(out, "  environment: {}", row.env_keys.join(", "));
            }
        }
        if let Some(era) = &row.era {
            let _ = writeln!(out, "  protocol: {era}");
        }
        let enabled: Vec<&str> = row
            .tools
            .iter()
            .filter(|tool| !row.disabled_tools.contains(&tool.name))
            .map(|tool| tool.name.as_str())
            .collect();
        let switched_off: Vec<&str> = row
            .tools
            .iter()
            .filter(|tool| row.disabled_tools.contains(&tool.name))
            .map(|tool| tool.name.as_str())
            .collect();
        let _ = writeln!(out, "  tools: {} of {} on", enabled.len(), row.tools.len());
        if !enabled.is_empty() {
            let _ = writeln!(out, "  tool names: {}", enabled.join(", "));
        }
        if !switched_off.is_empty() {
            let _ = writeln!(out, "  switched off: {}", switched_off.join(", "));
        }
        let _ = writeln!(out, "  credentials: {}", credentials.describe());
        if mcp::sign_in_server().as_deref() == Some(name) {
            out.push_str("  sign-in: in progress\n");
        }
        if let Some(started) = &row.last_started_at {
            let _ = writeln!(out, "  last started: {started}");
        }
        if let Some(error) = &row.last_error {
            // One line, like `list`: a local server's quoted stderr may hold several. While a
            // connection awaits a sign-in the record carries an instruction, not a failure, so it
            // is labelled as a note.
            let label = if row.state == ServerState::AwaitingSignIn {
                "note"
            } else {
                "last error"
            };
            let _ = writeln!(out, "  {label}: {}", error.replace(['\n', '\r'], " "));
        }
        Ok(out.trim_end().to_string())
    }

    async fn search(&self, args: &Value) -> Result<String> {
        mcp::registry::search(required(args, "query")?).await
    }

    async fn grant(&self, args: &Value, grant: bool) -> Result<String> {
        let server = required(args, "server")?;
        store::store().require(server).await?;
        let user = optional(args, "user");
        let role = optional(args, "role");
        anyhow::ensure!(
            user.is_some() != role.is_some(),
            "give exactly one of --user or --role"
        );
        let grant_entry = crate::tools::grants::connection_entry(server);
        if let Some(user) = user {
            let change = if grant {
                crate::users::store().add_grant(&user, &grant_entry).await?
            } else {
                crate::users::store()
                    .remove_grant(&user, &grant_entry)
                    .await?
            };
            anyhow::ensure!(
                change != crate::users::GrantChange::NoUser,
                "no account named '{user}'"
            );
            // The same notice every other grant path sends, so the recipient's live session is
            // told instead of waiting for its next build.
            crate::tools::custom::notify_grant_change(&user, &grant_entry, grant).await;
            return Ok(format!(
                "'{server}' is {} {user}.",
                if grant { "granted to" } else { "revoked from" }
            ));
        }
        let Some(role) = role else {
            anyhow::bail!("give exactly one of --user or --role");
        };
        crate::tools::grants::set_role_grant(&role, &grant_entry, grant).await?;
        Ok(format!(
            "'{server}' is {} custom role '{role}'.",
            if grant { "granted to" } else { "revoked from" }
        ))
    }
}

#[async_trait]
impl crate::Tool for McpTool {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": MODEL_ACTIONS,
                    "description": "describe a tool's arguments (or a whole connection's catalogue), call a tool, read a resource, or get a prompt template"
                },
                "server": {
                    "type": "string",
                    "description": "The connection's name, from the <mcp-servers> catalogue"
                },
                "tool": {
                    "type": "string",
                    "description": "(describe, call) The server tool's name. Omit it for describe to start the connection and list everything it offers — the way in when the <mcp-servers> block showed nothing."
                },
                "arguments": {
                    "type": "object",
                    "description": "(call, get_prompt) The tool's arguments or the prompt's arguments, as the server declares them"
                },
                "uri": {
                    "type": "string",
                    "description": "(read_resource) The resource URI"
                },
                "prompt": {
                    "type": "string",
                    "description": "(get_prompt) The prompt template's name"
                }
            },
            "required": ["action", "server"]
        })
    }

    async fn execute(&self, ws: &crate::Workspace, args: Value) -> Result<String> {
        // Media and spilled results land in the caller's own `generated/mcp`: a guest's `read`
        // reaches nothing outside its workspace, and the ordinary media sweep already cleans this
        // tree by the session's own mentions.
        let output_dir = ws.as_path().join(crate::tools::GENERATED_DIR).join("mcp");
        self.dispatch(&args, &output_dir).await
    }

    /// An answer may carry a picture beside its text, and a text over the budget is spilled to a
    /// file the answer points at: both must reach the model. The text is content here — the default
    /// would replace it, pointer and all, with the annotation block — and the pictures are decoded
    /// from the markers the renderer wrote.
    async fn execute_with_payloads(
        &self,
        ws: &crate::Workspace,
        args: Value,
    ) -> Result<crate::tools::ToolOutput> {
        let text = self.execute(ws, args).await?;
        Ok(crate::tools::content_with_markers(text).await)
    }

    /// A `describe` answer is the server tool's whole argument schema: truncating it would leave
    /// the model unable to call the tool. Every other answer is bounded by the dispatcher itself —
    /// a result or a whole catalogue over the budget is spilled to a file and pointed at.
    fn preserve_full_output(&self) -> bool {
        true
    }

    fn recorded_arguments(&self, args: &Value) -> Option<Value> {
        let action = args.get("action").and_then(Value::as_str)?;
        if !matches!(action, "add" | "update") {
            return None;
        }
        let mut reduced = args.clone();
        if let Some(object) = reduced.as_object_mut() {
            for field in ["token", "client_secret"] {
                if object.contains_key(field) {
                    object.insert(field.to_string(), Value::String("[redacted]".to_string()));
                }
            }
            if object.contains_key("env") {
                object.insert("env".to_string(), Value::String("[redacted]".to_string()));
            }
        }
        Some(reduced)
    }
}

fn required<'a>(args: &'a Value, field: &str) -> Result<&'a str> {
    args.get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("`{field}` is required"))
}

fn optional(args: &Value, field: &str) -> Option<String> {
    args.get(field).and_then(Value::as_str).map(str::to_string)
}

fn string_list(args: &Value, field: &str) -> Vec<String> {
    args.get(field)
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// The `arguments` object a `call` or `get_prompt` passes to the server. Absent or `null` is no
/// arguments; anything that is not an object is refused rather than silently dropped.
fn arguments_of(args: &Value) -> Result<Option<rmcp::model::JsonObject>> {
    match args.get("arguments") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(object)) => Ok(Some(object.clone())),
        Some(_) => anyhow::bail!("`arguments` must be an object"),
    }
}

/// The `--env KEY=VALUE` entries of one command, split at the first `=`. A refusal names the flag
/// and never the entry: the value is a credential, and a mistyped separator would echo it into the
/// recorded error.
fn parse_env(entries: &[String]) -> Result<Environment> {
    let mut env: Environment = Vec::new();
    for entry in entries {
        let Some((key, value)) = entry.split_once('=') else {
            anyhow::bail!("an --env entry must be KEY=VALUE");
        };
        anyhow::ensure!(
            !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
            "an --env variable name may hold only ASCII letters, digits and '_'"
        );
        anyhow::ensure!(
            !env.iter().any(|(existing, _)| existing == key),
            "--env names '{key}' twice"
        );
        env.push((key.to_string(), value.to_string()));
    }
    Ok(env)
}

/// A local connection has no bearer token and no OAuth client: its credential is its environment.
fn refuse_remote_only_credentials(kind: ServerKind, args: &Value) -> Result<()> {
    if kind == ServerKind::Local {
        for field in ["token", "client_id", "client_secret"] {
            anyhow::ensure!(
                args.get(field).is_none(),
                "a local server takes no --{field}; its credential is --env"
            );
        }
    }
    Ok(())
}

/// A connection name: what a grant and a catalogue line can spell unambiguously.
pub(crate) fn validate_name(name: &str) -> Result<()> {
    anyhow::ensure!(
        !name.is_empty() && name.len() <= 64,
        "a connection's name is 1–64 characters"
    );
    anyhow::ensure!(
        name.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')),
        "a connection's name may hold only ASCII letters, digits, '-', '_' and '.'"
    );
    anyhow::ensure!(
        !name.starts_with('.'),
        "a connection's name may not start with '.'"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tool as _;

    /// The native tool array never changes shape: the model sees one tool whose schema names only
    /// the four dispatcher actions, and every management action stays off it.
    #[test]
    fn the_model_schema_carries_only_the_dispatcher() {
        let schema = McpTool::admin().parameters_schema();
        let actions: Vec<&str> = schema["properties"]["action"]["enum"]
            .as_array()
            .expect("the action enum")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert_eq!(actions, MODEL_ACTIONS);
        for management in CLI_ACTIONS {
            assert!(
                !actions.contains(&management),
                "management action '{management}' must not be advertised to the model"
            );
        }
    }

    /// The management actions are the command line's alone; an agent turn gets a refusal that
    /// names the command, never a second surface.
    #[tokio::test]
    async fn a_management_action_is_refused_outside_the_command_line() {
        let tool = McpTool::admin();
        let error = tool
            .dispatch(&json!({ "action": "list" }), std::path::Path::new("."))
            .await
            .expect_err("a management action outside the command line");
        assert!(
            error.to_string().contains("command-line"),
            "the refusal names the command: {error}"
        );
    }

    /// A credential written for a connection that could not use it makes it usable again: after a
    /// refused sign-in or a failure, `update --token` returns the connection to `not started`, so
    /// the next call tries with the new credential instead of refusing until enable+disable.
    #[tokio::test]
    async fn a_credential_only_update_revives_a_connection_that_could_not_use_it() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        let name = "mcp-update-revive";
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
        for state in [ServerState::AwaitingSignIn, ServerState::Failed] {
            store
                .set_state(
                    &store::WriteClaim::action(name),
                    state,
                    Some("the last attempt failed"),
                )
                .await
                .expect("set the state");
            McpTool::admin()
                .manage("update", &json!({ "server": name, "token": "a-token" }))
                .await
                .expect("a credential-only update");
            let row = store.require(name).await.expect("read");
            assert_eq!(
                row.state,
                ServerState::NotStarted,
                "a credential-only update returns a {state:?} connection to not started"
            );
            assert!(row.last_error.is_none(), "the stale reason is cleared");
        }
        let _ = store.remove(name).await;
    }

    /// A static token supplied while a sign-in flow is running replaces it: the flow must not
    /// complete later and write its OAuth tokens over the owner's choice.
    #[tokio::test]
    async fn a_static_token_update_cancels_a_running_sign_in() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        let name = "mcp-update-cancels-login";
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
        let (_, cancel) = mcp::begin_sign_in(name).expect("the sign-in slot");
        McpTool::admin()
            .manage("update", &json!({ "server": name, "token": "a-token" }))
            .await
            .expect("a token update");
        assert!(cancel.is_cancelled(), "the running flow is cancelled");
        let _ = store.remove(name).await;
    }

    /// A changed target is a different server: the arguments and environment are the ones this
    /// update names, and nothing the old server's credential said follows it there.
    #[tokio::test]
    async fn a_changed_target_keeps_nothing_of_the_previous_one() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        let name = "mcp-update-target";
        let store = store::store();
        let _ = store.remove(name).await;

        // A local command's arguments and environment belong to the command.
        store
            .upsert(
                name,
                ServerKind::Local,
                "/bin/sh",
                &["-c".to_string(), "true".to_string()],
                &["API_KEY".to_string()],
            )
            .await
            .expect("insert");
        credentials::set_env(&store::WriteClaim::action(name), "API_KEY", "a-secret")
            .await
            .expect("the environment");
        McpTool::admin()
            .manage("update", &json!({ "server": name, "target": "/bin/echo" }))
            .await
            .expect("a target change");
        let row = store.require(name).await.expect("read");
        assert_eq!(row.target, "/bin/echo");
        assert!(
            row.args.is_empty(),
            "the old command's arguments do not follow"
        );
        assert!(
            row.env_keys.is_empty(),
            "nor the environment the old command was given"
        );
        assert!(
            credentials::environment(name, &["API_KEY".to_string()])
                .await
                .expect("the environment")
                .is_empty(),
            "the old environment's value is dropped with its key"
        );

        // A remote target's static token and client registration belong to its host.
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
            .expect("insert remote");
        credentials::save_static(
            &store::WriteClaim::action(name),
            Some("old-token"),
            Some("old-client"),
            Some("old-secret"),
        )
        .await
        .expect("the old credential");
        // A loopback port nothing listens on: the retired-transport probe is refused at once.
        McpTool::admin()
            .manage(
                "update",
                &json!({ "server": name, "target": "http://127.0.0.1:9/mcp" }),
            )
            .await
            .expect("a remote target change");
        assert_eq!(
            store.require(name).await.expect("read").target,
            "http://127.0.0.1:9/mcp"
        );
        let credentials = credentials::load(name).await.expect("credentials");
        assert!(
            credentials.token.is_none(),
            "the old server's static token does not follow the target"
        );
        assert!(
            credentials.client_id.is_none(),
            "nor its client registration"
        );
        assert!(credentials.client_secret.is_none());
        let _ = store.remove(name).await;
    }

    /// An update that names nothing is a no-op: it does not revive a failed connection, and
    /// turning on a connection that is already on leaves it and its state alone.
    #[tokio::test]
    async fn an_empty_update_and_a_repeated_enable_change_nothing() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        let name = "mcp-update-idempotent";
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
        store
            .set_state(
                &store::WriteClaim::action(name),
                ServerState::Failed,
                Some("the last attempt failed"),
            )
            .await
            .expect("failed");
        McpTool::admin()
            .manage("update", &json!({ "server": name }))
            .await
            .expect("an update that names nothing");
        assert_eq!(
            store.require(name).await.expect("read").state,
            ServerState::Failed,
            "an update that supplies no credential revives nothing"
        );

        store
            .set_catalogue(
                &store::WriteClaim::action(name),
                "2026-07-28",
                &[],
                &[],
                &[],
                None,
            )
            .await
            .expect("connected");
        mcp::set_enabled(name, true).await.expect("enable");
        assert_eq!(
            store.require(name).await.expect("read").state,
            ServerState::Connected,
            "enabling a connection that is already on is a no-op"
        );
        let _ = store.remove(name).await;
    }

    /// `--on`/`--off` switch one tool, so naming no tool with them is refused rather than silently
    /// listing the tools.
    #[tokio::test]
    async fn switching_a_tool_without_naming_one_is_refused() {
        crate::util::test::init_test_stores().await;
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        let name = "mcp-tools-needs-a-name";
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
        let error = McpTool::admin()
            .manage("tools", &json!({ "server": name, "on": true }))
            .await
            .expect_err("--on without --tool");
        assert!(error.to_string().contains("--tool"), "{error}");
        let _ = store.remove(name).await;
    }

    /// `describe` with no tool name is the way into a connection whose session-start catalogue was
    /// empty; the schema says so, and the action is not a management action.
    #[test]
    fn describe_may_name_no_tool() {
        let schema = McpTool::admin().parameters_schema();
        assert!(
            !schema["required"]
                .as_array()
                .expect("the required list")
                .contains(&Value::String("tool".to_string())),
            "a tool name is required only for a call, never for describe"
        );
    }

    /// A call carrying a credential is recorded without it.
    #[test]
    fn a_token_and_an_environment_are_not_recorded() {
        let recorded = McpTool::admin()
            .recorded_arguments(&json!({
                "action": "add",
                "server": "x",
                "target": "https://example.test/mcp",
                "token": "secret-token",
                "env": ["KEY=secret-value"],
            }))
            .expect("an add is recorded in reduced form");
        assert_eq!(recorded["token"], "[redacted]");
        assert_eq!(recorded["env"], "[redacted]");
        assert!(recorded.to_string().find("secret-token").is_none());
        assert!(
            McpTool::admin()
                .recorded_arguments(&json!({"action": "call", "server": "x", "tool": "t"}))
                .is_none(),
            "an ordinary call is recorded as made"
        );
    }

    #[test]
    fn a_connection_name_is_a_plain_file_name() {
        assert!(validate_name("filesystem").is_ok());
        assert!(validate_name("my-server_1.2").is_ok());
        assert!(validate_name("").is_err());
        assert!(validate_name("../escape").is_err());
        assert!(validate_name("has space").is_err());
        assert!(validate_name(".hidden").is_err());
    }

    /// A result that carries both text and a picture reaches the model as both: the text is spilled
    /// to a file the answer points at, and the picture the server sent is attached beside it. This
    /// goes through the path the answer takes — the server's `CallToolResult`, the dispatcher's
    /// rendering, the tool output the loop receives — rather than a hand-written answer string.
    #[tokio::test]
    async fn a_spilled_answer_with_a_picture_delivers_the_text_and_the_picture() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use rmcp::model::{CallToolResult, ContentBlock, ImageContent, TextContent};
        let dir = tempfile::TempDir::new().expect("a temp dir");
        let png = STANDARD.encode(
            STANDARD
                .decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAC0lEQVR4nGNgAAMAAAcAAbKGrPQAAAAASUVORK5CYII=",
                )
                .expect("a png"),
        );
        let result = CallToolResult::success(vec![
            ContentBlock::Text(TextContent::new(
                "y".repeat(crate::util::TOOL_OUTPUT_BUDGET_BYTES + 1),
            )),
            ContentBlock::Image(ImageContent::new(png, "image/png")),
        ]);
        let answer = mcp::render::call_result(dir.path(), "server", "tool", result)
            .await
            .expect("a rendered result");
        let output = crate::tools::content_with_markers(answer).await;
        assert!(
            output.text.contains("over the tool output budget"),
            "the text is spilled and pointed at: {}",
            output.text
        );
        assert!(
            output.text.contains("[IMAGE:"),
            "the marker stays in the answer: {}",
            output.text
        );
        assert_eq!(
            output.image_payloads.len(),
            1,
            "the picture reaches the model beside the text"
        );
        assert!(
            output.text_is_content,
            "the pointer is content, not a claim"
        );
    }

    /// A picture a server sends as a *resource* is attached as a picture, not written off as a file:
    /// the marker kind comes from the mime type, so a resource answer and a prompt answer deliver
    /// their media the way a tool result does.
    #[tokio::test]
    async fn a_picture_resource_becomes_a_picture_marker() {
        use base64::{Engine as _, engine::general_purpose::STANDARD};
        use rmcp::model::{ContentBlock, ResourceContents};
        let dir = tempfile::TempDir::new().expect("a temp dir");
        let png = STANDARD.encode(
            STANDARD
                .decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAAC0lEQVR4nGNgAAMAAAcAAbKGrPQAAAAASUVORK5CYII=",
                )
                .expect("a png"),
        );
        let block = mcp::render::content_block(
            dir.path(),
            "server",
            ContentBlock::Resource(rmcp::model::EmbeddedResource::new(
                ResourceContents::BlobResourceContents {
                    uri: "mem://shot".to_string(),
                    mime_type: Some("image/png".to_string()),
                    blob: png,
                    meta: None,
                },
            )),
            &mut mcp::render::MediaBudget::new(),
        )
        .await
        .expect("a picture resource");
        assert!(
            block.starts_with("[IMAGE:"),
            "a picture resource is attached as a picture: {block}"
        );
        assert_eq!(
            crate::tools::content_with_markers(block)
                .await
                .image_payloads
                .len(),
            1
        );
    }
}
