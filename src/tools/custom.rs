//! `custom` — one native tool forwarding calls to admin-authored scripts in the `shared/` folder of
//! the admin's personal workspace.
//!
//! A tool is one file there, flat (subfolders are never walked), its name without extension. The
//! file's leading comment block is the only place a tool is defined — `@description …` plus one
//! `@param <name> <type> <required|optional> …` per argument. There is no registry: a malformed
//! header is never repaired, the file is simply not described and any call to it fails.
//!
//! Scripts are single-file `bun` scripts, run like the Assistant's own — never through a shell —
//! with the managed binary, and they learn who called them ([`Identity`]) out of band.
//!
//! Availability is per caller: an Assistant's is its account — the admin may call anything, a guest
//! only what is granted to them (`users.granted_tools`) — while a custom role holds exactly the
//! scripts its own record names (`custom:<script>`). [`GRANTED_BUILTINS`] is the gated built-in
//! vocabulary this module owns.

use super::string_property;
use crate::Workspace;
use crate::prompt::{load_prompt, substitute};
use crate::tools::Tool;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::{Map, Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Folder holding the catalogue, inside the admin's personal workspace.
const SHARED_DIR: &str = crate::users::SHARED_DIR;

/// Extensions the managed `bun` runtime executes; any other file is not a tool.
const RUNNABLE_EXTENSIONS: &[&str] = &["ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs"];

/// How much of a tool file is read to parse its header.
const MAX_HEADER_BYTES: u64 = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ParamType {
    Str,
    Integer,
    Boolean,
    List,
}

impl ParamType {
    fn parse(token: &str) -> Option<Self> {
        match token {
            "string" => Some(Self::Str),
            "integer" => Some(Self::Integer),
            "boolean" => Some(Self::Boolean),
            "list" => Some(Self::List),
            _ => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Str => "string",
            Self::Integer => "integer",
            Self::Boolean => "boolean",
            Self::List => "list",
        }
    }

    /// Wording for a type mismatch, for the `usage:` error.
    const fn expected(self) -> &'static str {
        match self {
            Self::Str => "a string",
            Self::Integer => "an integer",
            Self::Boolean => "a boolean",
            Self::List => "an array of strings",
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Param {
    pub(crate) name: String,
    pub(crate) ty: ParamType,
    pub(crate) required: bool,
    /// Author-supplied prose, rendered in the catalogue block.
    pub(crate) description: String,
}

/// A usable custom tool: its parsed header plus the file that defines it.
#[derive(Debug, Clone)]
pub(crate) struct CustomToolEntry {
    name: String,
    pub(crate) description: String,
    pub(crate) params: Vec<Param>,
    path: PathBuf,
}

/// One tool as a listing shows it: the parsed header, or the fact that none parses.
#[derive(Debug, Clone)]
pub(crate) enum ToolListing {
    /// At least one file parses; the first in path order defines the tool.
    Usable(CustomToolEntry),
    /// Every file under the name is unusable: no description, no arguments.
    Broken(String),
}

impl ToolListing {
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Usable(entry) => &entry.name,
            Self::Broken(name) => name,
        }
    }
}

/// Split `line` into its first `n` words plus the rest.
fn split_words(line: &str, n: usize) -> (Vec<&str>, &str) {
    let mut words = Vec::with_capacity(n);
    let mut rest = line;
    for _ in 0..n {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            rest = "";
            break;
        }
        let end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
        words.push(&trimmed[..end]);
        rest = &trimmed[end..];
    }
    (words, rest.trim())
}

/// The comment openers a runnable script uses: `//`, `/*`, a block `*`, `#!`. Nothing else starts a
/// comment, so any other line ends the header block instead of being folded into it.
const COMMENT_OPENERS: &[&str] = &["//", "/*", "*", "#!"];

/// The text of a comment-only line, decoration stripped; `None` for code, which ends the header
/// block. A block comment decorates both ends, so its trailing `*/` goes too — otherwise it would
/// land in the catalogue prose.
fn comment_body(line: &str) -> Option<&str> {
    let (opener, rest) = COMMENT_OPENERS
        .iter()
        .find_map(|opener| line.strip_prefix(opener).map(|rest| (*opener, rest)))?;
    let rest = if opener == "//" {
        rest
    } else {
        rest.strip_suffix("*/").unwrap_or(rest)
    };
    Some(rest.trim_start_matches('*').trim())
}

/// Parse a script's leading comment block into `(description, params)`, or `None` when it is
/// missing or malformed; an unknown `@`-directive is malformed, never ignored.
fn parse_header(source: &str) -> Option<(String, Vec<Param>)> {
    let mut description: Option<String> = None;
    let mut params: Vec<Param> = Vec::new();

    for line in source.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(body) = comment_body(line) else {
            // The first line carrying code ends the header block.
            break;
        };
        let Some(directive) = body.strip_prefix('@') else {
            continue;
        };
        let (words, text) = split_words(directive, 1);
        let [keyword] = words[..] else {
            return None;
        };
        match keyword {
            "description" => {
                // A header declares the description once, like each parameter of it.
                if text.is_empty() || description.is_some() {
                    return None;
                }
                description = Some(text.to_string());
            }
            "param" => {
                let (words, text) = split_words(text, 3);
                let [name, ty, required] = words[..] else {
                    return None;
                };
                let ty = ParamType::parse(ty)?;
                let required = match required {
                    "required" => true,
                    "optional" => false,
                    _ => return None,
                };
                if params.iter().any(|p| p.name == name) {
                    return None;
                }
                params.push(Param {
                    name: name.to_string(),
                    ty,
                    required,
                    description: text.to_string(),
                });
            }
            _ => return None,
        }
    }

    Some((description?, params))
}

/// The gated built-in tools, by the name a grant list uses.
/// The `agents` built-in takes account kinds (`list`, `research:quick`, `send:admin`, `send:own`,
/// `send:role:<name>`); `image_gen` and `video_gen` are whole-tool grants.
pub(crate) const GATED_AGENTS: &str = "agents";
pub(crate) const GATED_IMAGE_GEN: &str = "image_gen";
pub(crate) const GATED_VIDEO_GEN: &str = "video_gen";

/// The built-in tools a grant list acts on: the admin holds all, a guest only what is named.
pub(crate) const GRANTED_BUILTINS: [&str; 3] = [GATED_AGENTS, GATED_IMAGE_GEN, GATED_VIDEO_GEN];

/// Whether `name` is one of [`GRANTED_BUILTINS`], never a script of the same name.
#[must_use]
pub(crate) fn is_granted_builtin(name: &str) -> bool {
    GRANTED_BUILTINS.contains(&name)
}

/// What an account's tool set is built from: its admin flag and its grant list, decoded once with
/// the shared grammar as one value.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AccountTools {
    is_admin: bool,
    grants: Vec<crate::tools::grants::Grant>,
}

impl AccountTools {
    /// The owner's own: every tool, and therefore no grant list.
    #[must_use]
    pub(crate) const fn admin() -> Self {
        Self {
            is_admin: true,
            grants: Vec::new(),
        }
    }

    /// The account's own: its admin flag and, for a guest, its grant list, failing closed. The
    /// admin flag is the account's name, so a store that cannot answer never demotes the owner.
    pub(crate) async fn of(user_name: &str) -> Self {
        Self::of_checked(user_name).await.unwrap_or_else(|e| {
            tracing::warn!(error = %e, user_name, "Failed to read the account's granted tools");
            // Only a guest's read can fail: the owner is settled by name.
            Self::default()
        })
    }

    /// [`Self::of`] with a failed read reported, not to be read as "no grants".
    pub(crate) async fn of_checked(user_name: &str) -> anyhow::Result<Self> {
        if crate::users::is_admin_name(user_name) {
            return Ok(Self::admin());
        }
        let granted = crate::users::granted_tools_checked(user_name).await?;
        Ok(Self::new(false, &granted))
    }

    /// Facts already read together: an admin flag and its grant list.
    #[must_use]
    pub(crate) fn new(is_admin: bool, granted: &[String]) -> Self {
        Self {
            is_admin,
            grants: crate::tools::grants::parse_lossy(
                crate::tools::grants::Holder::Account,
                granted,
            ),
        }
    }

    #[must_use]
    pub(crate) fn is_admin(&self) -> bool {
        self.is_admin
    }

    /// Whether the account holds the built-in `name`.
    #[must_use]
    pub(crate) fn holds(&self, name: &str) -> bool {
        self.is_admin || self.grants.iter().any(|grant| grant.tool() == Some(name))
    }

    /// The account's `agents` kinds, in interface order; a bare `agents` grant is `list` alone.
    /// The admin Assistant's `agents` tool is a role-surface tool built elsewhere, not from here.
    #[must_use]
    pub(crate) fn agents_kinds(&self) -> Vec<crate::tools::agents::AgentsKind> {
        let mut kinds = account_agent_kinds(&self.grants);
        crate::tools::agents::sort_account_kinds(&mut kinds);
        kinds
    }

    /// The MCP connections granted to the account; the owner holds none here.
    #[must_use]
    pub(crate) fn mcp_connections(&self) -> Vec<String> {
        self.grants
            .iter()
            .filter_map(|grant| grant.connection().map(str::to_string))
            .collect()
    }

    /// Whether the account holds the MCP dispatcher.
    #[must_use]
    pub(crate) fn holds_mcp(&self) -> bool {
        self.is_admin || !self.mcp_connections().is_empty()
    }

    /// Whether the account reaches that script: the admin every one, a guest the ones it names
    /// through `custom:<script>`.
    #[must_use]
    pub(crate) fn reaches_script(&self, name: &str) -> bool {
        self.is_admin || self.grants.iter().any(|grant| grant.script() == Some(name))
    }

    /// Whether any grant names a script (the admin's catalogue is always read).
    fn has_script(&self) -> bool {
        self.is_admin || self.grants.iter().any(|grant| grant.script().is_some())
    }
}

/// The unique `agents` kinds an account's parsed grants hold, in stored order.
fn account_agent_kinds(
    grants: &[crate::tools::grants::Grant],
) -> Vec<crate::tools::agents::AgentsKind> {
    let mut kinds = Vec::new();
    for grant in grants
        .iter()
        .filter(|grant| grant.tool() == Some(GATED_AGENTS))
    {
        for spelling in
            crate::tools::grants::held_kinds(crate::tools::grants::Holder::Account, grant)
        {
            if let Some(kind) = crate::tools::agents::AgentsKind::parse_account(&spelling)
                && !kinds.contains(&kind)
            {
                kinds.push(kind);
            }
        }
    }
    kinds
}

/// The custom roles assigned to an account by its parsed grants (`agents:send:role:<name>`), in
/// interface order.
#[must_use]
pub(crate) fn assigned_roles_of(grants: &[crate::tools::grants::Grant]) -> Vec<String> {
    let mut roles: Vec<String> = account_agent_kinds(grants)
        .into_iter()
        .filter_map(|kind| match kind {
            crate::tools::agents::AgentsKind::SendRoleNamed(name) => Some(name),
            _ => None,
        })
        .collect();
    roles.sort();
    roles
}

/// Whether a stored grant can never act: an entry the account grammar refuses, or a tool entry
/// the account cannot hold (only the gated built-ins are grantable as tools).
#[must_use]
pub(crate) fn grants_nothing(grant: &str) -> bool {
    let Ok(parsed) =
        crate::tools::grants::parse(crate::tools::grants::Holder::Account, &[grant.to_string()])
    else {
        return true;
    };
    // `parse` answers one grant per entry, so an accepted single entry is always `parsed[0]`.
    match &parsed[0] {
        crate::tools::grants::Grant::Tool { tool, .. } => !is_granted_builtin(tool),
        crate::tools::grants::Grant::Script { .. }
        | crate::tools::grants::Grant::Connection { .. } => false,
    }
}

/// Why `name` cannot be recorded as an account grant: an entry outside the shared grant grammar,
/// or a built-in the list does not act on.
pub(crate) fn grant_refusal(name: &str) -> Option<String> {
    if let Some(server) = crate::tools::grants::connection_of(name) {
        return crate::tools::mcp::validate_name(server)
            .err()
            .map(|error| format!("'{name}' does not name an MCP connection — {error}"));
    }
    if name == crate::tools::McpTool::NAME {
        return Some(
            "'mcp' is the dispatcher itself — hint: grant a connection as 'mcp:<server>'"
                .to_string(),
        );
    }
    if let Some(script) = crate::tools::grants::script_of(name) {
        return (!is_tool_name(script)).then(|| {
            format!(
                "'{name}' cannot be a script name — hint: a script's name is its file name without \
                 the extension"
            )
        });
    }
    if name == CustomTool::NAME {
        return Some(
            "'custom' is the dispatcher itself — hint: grant a script as 'custom:<script>'"
                .to_string(),
        );
    }
    match crate::tools::grants::parse(crate::tools::grants::Holder::Account, &[name.to_string()]) {
        Ok(grants) => {
            let tool = grants
                .first()
                .and_then(crate::tools::grants::Grant::tool)
                .unwrap_or_default();
            if is_granted_builtin(tool) {
                return None;
            }
            let builtin = crate::agent::role::builtin_tool_names();
            Some(if builtin.contains(&tool) {
                format!(
                    "'{name}' is a built-in tool this list cannot grant — hint: grant one of {}, \
                     a script as 'custom:<script>', or an MCP connection as 'mcp:<server>'",
                    GRANTED_BUILTINS.join(", ")
                )
            } else {
                format!(
                    "'{name}' does not name a grantable tool — hint: grant a script as \
                     'custom:<script>' or an MCP connection as 'mcp:<server>'"
                )
            })
        }
        Err(error) => Some(error.to_string()),
    }
}

/// Whether `name` is a usable tool name: a plain file name, never a path or a dot-file.
pub(crate) fn is_tool_name(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\'])
}

/// The catalogue folder: `<admin's personal workspace>/shared`.
pub(crate) fn shared_dir() -> PathBuf {
    crate::users::personal_workspace_path(crate::users::ADMIN_USER_NAME).join(SHARED_DIR)
}

/// Whether `bun` can execute `path` as a single-file script.
fn is_runnable(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            RUNNABLE_EXTENSIONS
                .iter()
                .any(|k| ext.eq_ignore_ascii_case(k))
        })
}

/// Read just enough of a tool file to parse its header.
fn read_header_source(path: &Path) -> std::io::Result<String> {
    use std::io::Read as _;
    let mut buf = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_HEADER_BYTES)
        .read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy_owned(buf))
}

/// Candidate tool files: regular files in the folder with an executable extension, by path.
fn candidate_files(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        // `DirEntry::file_type` does not follow symlinks: only regular files in the folder count.
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| is_runnable(p))
        .collect();
    // Sort by path so a same-stem collision resolves the same way on every read: the first *usable*
    // file wins, so a malformed `.js` leaves the tool to a later `.ts`.
    files.sort();
    Ok(files)
}

/// The tool name a candidate file defines, if it is a usable name.
fn tool_name_of(path: &Path) -> Option<String> {
    let name = path.file_stem().and_then(|s| s.to_str())?;
    if !is_tool_name(name) {
        return None;
    }
    Some(name.to_string())
}

/// The listing for `name` from `path`: `None` when the file or its header is unusable.
fn usable_listing(path: PathBuf, name: String) -> Option<ToolListing> {
    let source = read_header_source(&path).ok()?;
    let (description, params) = parse_header(&source)?;
    Some(ToolListing::Usable(CustomToolEntry {
        name,
        description,
        params,
        path,
    }))
}

/// Every tool name in the folder, byte-wise, broken ones included.
fn load_listings(dir: &Path) -> std::io::Result<Vec<ToolListing>> {
    let mut listings: Vec<ToolListing> = Vec::new();
    for path in candidate_files(dir)? {
        let Some(name) = tool_name_of(&path) else {
            continue;
        };
        // A name already given a header keeps it: a broken sibling never downgrades a good file.
        let listed = listings.iter().position(|l| l.name() == name);
        if listed.is_some_and(|index| matches!(listings[index], ToolListing::Usable(_))) {
            continue;
        }
        let Some(listing) = usable_listing(path, name.clone()) else {
            // Nothing under this name parses: listed as broken unless a file already said so.
            if listed.is_none() {
                listings.push(ToolListing::Broken(name));
            }
            continue;
        };
        match listed {
            Some(index) => listings[index] = listing,
            None => listings.push(listing),
        }
    }
    listings.sort_by(|a, b| a.name().cmp(b.name()));
    Ok(listings)
}

/// The catalogue block's source: the usable subset of [`load_listings`].
fn load_catalogue(dir: &Path) -> Vec<CustomToolEntry> {
    load_listings(dir)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|listing| match listing {
            ToolListing::Usable(entry) => Some(entry),
            ToolListing::Broken(_) => None,
        })
        .collect()
}

/// A listing read: every tool in the folder, broken ones included, off the async runtime. A folder
/// that cannot be read is an error here, unlike the catalogue read, so a caller keeps the list it
/// last loaded rather than showing the folder as empty.
pub(crate) async fn list_tool_listings() -> Result<Vec<ToolListing>, String> {
    tokio::task::spawn_blocking(|| load_listings(&shared_dir()))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

/// Load the catalogue off the async runtime (it reads the folder).
async fn catalogue() -> Vec<CustomToolEntry> {
    tokio::task::spawn_blocking(|| load_catalogue(&shared_dir()))
        .await
        .unwrap_or_default()
}

/// One tool's entry: its description, then its parameters in prose.
fn render_line(tool: &CustomToolEntry) -> String {
    let mut out = String::new();
    let _ = write!(out, "- {}: {}", tool.name, tool.description);
    if !tool.params.is_empty() {
        out.push_str(" Parameters: ");
        for (i, param) in tool.params.iter().enumerate() {
            if i > 0 {
                out.push_str("; ");
            }
            let _ = write!(
                out,
                "{} ({}, {})",
                param.name,
                param.ty.as_str(),
                if param.required {
                    "required"
                } else {
                    "optional"
                }
            );
            if !param.description.is_empty() {
                let _ = write!(out, " — {}", param.description);
            }
        }
        out.push('.');
    }
    out
}

fn render_lines(tools: &[&CustomToolEntry]) -> String {
    let mut out = String::new();
    for tool in tools {
        out.push_str(&render_line(tool));
        out.push('\n');
    }
    out.trim_end().to_string()
}

/// The `<custom-tools>` block for an Assistant session, emitted even with nothing to list.
pub(crate) async fn context_block(account: &AccountTools) -> String {
    // A caller whose grants can name no script gets the no-grants form; the folder is not read.
    let catalogue = if account.has_script() {
        catalogue().await
    } else {
        Vec::new()
    };
    block_for(&catalogue, account)
}

/// The `<custom-tools>` block for a custom role: the catalogue block, filtered to its scripts.
pub(crate) async fn role_context_block(scripts: &[String]) -> String {
    let catalogue = catalogue().await;
    let tools: Vec<&CustomToolEntry> = catalogue
        .iter()
        .filter(|tool| scripts.iter().any(|script| script == &tool.name))
        .collect();
    if tools.is_empty() {
        return load_prompt("context/custom_tools_unavailable.md");
    }
    render_block(&tools)
}

/// The names of the scripts usable right now; a folder that cannot be read is an error.
pub(crate) async fn script_names() -> Result<Vec<String>> {
    list_tool_listings()
        .await
        .map_err(|e| anyhow::anyhow!("the shared folder could not be read: {e}"))
        .map(|listings| {
            listings
                .into_iter()
                .filter_map(|listing| match listing {
                    ToolListing::Usable(entry) => Some(entry.name),
                    ToolListing::Broken(_) => None,
                })
                .collect()
        })
}

/// Render the block for a loaded catalogue: every script for the admin, the granted ones for a
/// guest.
fn block_for(catalogue: &[CustomToolEntry], account: &AccountTools) -> String {
    let tools: Vec<&CustomToolEntry> = catalogue
        .iter()
        .filter(|t| account.reaches_script(&t.name))
        .collect();
    if tools.is_empty() {
        return load_prompt(if account.is_admin() {
            "context/custom_tools_none.md"
        } else {
            "context/custom_tools_no_grants.md"
        });
    }
    render_block(&tools)
}

fn render_block(tools: &[&CustomToolEntry]) -> String {
    substitute(
        &load_prompt("context/custom_tools.md"),
        &[("{{tools}}", &render_lines(tools))],
    )
}

/// Wake `user_name`'s Assistant with a notice of a change in the tools the account holds, since the
/// block and the tool set are fixed when the session is built; it carries the script's own entry.
/// Nothing is announced to the admin's own Assistant (it holds every tool) nor to an account with
/// no session yet — its first session is built with the current list.
pub(crate) async fn notify_grant_change(user_name: &str, tool: &str, granted: bool) {
    if crate::users::is_admin_name(user_name) {
        return;
    }
    let conv = match crate::conversations::ensure_named(
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
            .account(user_name),
    )
    .await
    {
        Ok(conv) => conv,
        Err(e) => {
            tracing::warn!(user = %user_name, error = %e, "Failed to resolve the assistant conversation");
            return;
        }
    };
    // An emptied session behaves like a first one: its next turn rebuilds the whole system prompt.
    if !crate::session::store().has_content(&conv.id).await {
        return;
    }
    let content = if granted {
        // The catalogue's tool of that exact name, never the account's stale grants.
        let entry = match crate::tools::grants::script_of(tool) {
            Some(script) => catalogue()
                .await
                .iter()
                .find(|t| t.name == script)
                .map(|t| format!("\n{}", render_line(t)))
                .unwrap_or_default(),
            None => String::new(),
        };
        substitute(
            &load_prompt("tools_granted.md"),
            &[("{{tools}}", tool), ("{{entry}}", &entry)],
        )
    } else {
        substitute(&load_prompt("tools_revoked.md"), &[("{{tools}}", tool)])
    };
    let message = crate::agent_messages::NewMessage::new(
        conv.id.clone(),
        crate::agent_messages::SYSTEM,
        content,
    )
    .request(false)
    .workspace(conv.folder())
    .account(user_name);
    if let Err(e) = crate::agent_messages::send(message).await {
        tracing::warn!(
            user = %user_name,
            error = %e,
            "Failed to persist the grant notice — nothing was routed"
        );
    }
}

/// The variables a script reads its caller's identity from, never inside its parameters.
pub(crate) const CALLER_ACCOUNT: &str = "MAHBOT_CALLER_ACCOUNT";
pub(crate) const CALLER_ROLE: &str = "MAHBOT_CALLER_ROLE";
pub(crate) const CALLER_AGENT_ID: &str = "MAHBOT_CALLER_AGENT_ID";

/// What the account field reports for a command-line turn: the shell is the origin.
pub(crate) const COMMAND_LINE: &str = "the command line";

/// Who called one script: each field an independent fact, empty when the turn lacks it.
#[derive(Debug, Default)]
pub(crate) struct Identity {
    /// The account acting: an owner, a guest, or [`COMMAND_LINE`].
    account: String,
    /// The role the turn runs as; empty for an automation, which is not an agent turn.
    role: String,
    /// The agent executing the turn. Empty for an automation.
    agent_id: String,
}

impl Identity {
    /// The identity of the turn this call runs in, read synchronously from the task-locals.
    pub(crate) fn of_turn() -> Self {
        Self {
            account: if crate::agent::tool_command_line() {
                COMMAND_LINE.to_string()
            } else {
                crate::agent::tool_user_name()
            },
            role: crate::agent::tool_role_name(),
            agent_id: crate::agent::tool_agent_id().unwrap_or_default(),
        }
    }

    /// An automation's identity: the account that owns it, and nothing else.
    pub(crate) fn of_account(account: &str) -> Self {
        Self {
            account: account.to_string(),
            ..Self::default()
        }
    }

    /// The variables the script reads this identity from, applied over its environment.
    fn env_pairs(&self) -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
        [
            (CALLER_ACCOUNT, &self.account),
            (CALLER_ROLE, &self.role),
            (CALLER_AGENT_ID, &self.agent_id),
        ]
        .into_iter()
        .map(|(name, value)| {
            (
                std::ffi::OsString::from(name),
                std::ffi::OsString::from(value),
            )
        })
        .collect()
    }
}

pub(crate) struct ResolvedCall {
    pub path: PathBuf,
    pub args: Map<String, Value>,
    /// The supplied argument names the tool does not declare. The call path reports them back with
    /// the run's output; a strict caller refuses them instead.
    pub ignored: Vec<String>,
}

impl ResolvedCall {
    /// The JSON object the script receives as its single argv entry.
    pub(crate) fn payload(&self) -> String {
        serde_json::to_string(&self.args).expect("a custom tool's arguments are serializable")
    }
}

/// Why a custom-tool call could not be resolved; the call path renders these as its refusals, and
/// an automation's paths turn them into their own wording, which is why the reason is a value.
pub(crate) enum CallRefusal {
    /// The name is not a callable tool name at all (a path, a dot-file, empty).
    Name { name: String },
    /// The caller may not call this name: see [`Caller`] for the rule that refused it.
    Unavailable { name: String, caller: Caller },
    /// A guest named a gated built-in ([`GRANTED_BUILTINS`]) through this dispatcher.
    Builtin { name: String },
    /// No usable tool of that name: no such file, or a header the catalogue refuses.
    NotUsable { name: String },
    /// The arguments do not fit the tool's declared interface.
    Arguments(anyhow::Error),
}

/// The rule that settles what a caller may reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Caller {
    /// An Assistant: the admin may call anything, a guest only its account's grants.
    Account,
    /// A custom role: only the scripts its own record names.
    Role,
}

impl CallRefusal {
    /// The refusal as a normal call reports it to the model.
    pub(crate) fn into_error(self) -> anyhow::Error {
        match self {
            Self::Name { name } => anyhow::anyhow!(
                "forbidden: \"{name}\" is not a tool name — hint: a tool's name is the file \
                 name without its extension"
            ),
            Self::Unavailable {
                name,
                caller: Caller::Account,
            } => anyhow::anyhow!(
                "forbidden: custom tool \"{name}\" is not granted to you — hint: only tools \
                 granted to your account can be called"
            ),
            Self::Unavailable {
                name,
                caller: Caller::Role,
            } => anyhow::anyhow!(
                "forbidden: custom tool \"{name}\" is not one this role holds — hint: a role \
                 calls only the custom tools its own tool list names"
            ),
            Self::Builtin { name } => anyhow::anyhow!(
                "forbidden: \"{name}\" is a built-in tool — hint: call it directly; the `custom` \
                 tool reaches only the scripts in the admin's `shared` folder"
            ),
            Self::NotUsable { name } => anyhow::anyhow!(
                "not-found: custom tool \"{name}\" is not usable — hint: a custom tool is a \
                 `{name}.ts` (or .js/.tsx/…) script in the admin's `shared` folder whose \
                 leading comment block declares a `@description` and one `@param` per \
                 argument; a built-in tool is called directly, never through this one"
            ),
            Self::Arguments(e) => e,
        }
    }
}

/// Refuse a name that is not a callable tool name at all (see [`is_tool_name`]).
fn check_name(name: &str) -> Result<(), CallRefusal> {
    if is_tool_name(name) {
        Ok(())
    } else {
        Err(CallRefusal::Name {
            name: name.to_string(),
        })
    }
}

/// Resolve `name` for `caller`'s account and validate `supplied`. A failed account read answers
/// "not granted"; `strict` refuses undeclared arguments.
pub(crate) async fn resolve_tool_call(
    caller: &str,
    name: &str,
    supplied: &Map<String, Value>,
    strict: bool,
) -> Result<ResolvedCall, CallRefusal> {
    ScriptGrant::Account(AccountTools::of(caller).await)
        .resolve(name, supplied, strict)
        .await
}

/// Resolve a settled name against listings already read, validating its arguments.
fn resolve_available(
    listings: &[ToolListing],
    name: &str,
    supplied: &Map<String, Value>,
    strict: bool,
) -> Result<ResolvedCall, CallRefusal> {
    let Some(tool) = listings.iter().find_map(|listing| match listing {
        ToolListing::Usable(tool) if tool.name == name => Some(tool),
        ToolListing::Usable(_) | ToolListing::Broken(_) => None,
    }) else {
        return Err(CallRefusal::NotUsable {
            name: name.to_string(),
        });
    };

    let ignored = ignored_arguments(tool, supplied);
    if strict && !ignored.is_empty() {
        // The note rides the refusal as it rides a refused run.
        return Err(CallRefusal::Arguments(report_ignored_failure(
            anyhow::anyhow!(
                "usage: custom tool \"{name}\" was given arguments it does not declare — \
                 hint: a trigger passes only the arguments the tool declares"
            ),
            &ignored,
        )));
    }
    let args = match check_arguments(tool, supplied) {
        Ok(args) => args,
        Err(e) => return Err(CallRefusal::Arguments(report_ignored_failure(e, &ignored))),
    };
    Ok(ResolvedCall {
        path: tool.path.clone(),
        args,
        ignored,
    })
}

/// A JSON number that denotes an integer — `3` and `3.0` alike; beyond `i64` it is a type mismatch.
#[expect(clippy::cast_possible_truncation)] // the guard keeps the cast exact
fn integer(value: &Value) -> Option<i64> {
    if let Some(n) = value.as_i64() {
        return Some(n);
    }
    let float = value.as_f64()?;
    // `2^53` is where an f64 stops representing integers exactly, so the cast below is exact.
    let integral = float.fract() == 0.0 && float.abs() <= 9_007_199_254_740_992.0;
    integral.then_some(float as i64)
}

/// Coerce one supplied value to its parameter's declared basic type.
fn checked(param: &Param, value: &Value) -> anyhow::Result<Value> {
    let mismatch = || super::wrong_type(&param.name, param.ty.expected(), value);
    match param.ty {
        ParamType::Str => value
            .as_str()
            .map(str::to_string)
            .map(Value::from)
            .ok_or_else(mismatch),
        ParamType::Integer => integer(value).map(Value::from).ok_or_else(mismatch),
        ParamType::Boolean => value.as_bool().map(Value::from).ok_or_else(mismatch),
        ParamType::List => {
            let items = value.as_array().ok_or_else(mismatch)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item.as_str() {
                    Some(item) => out.push(Value::from(item.to_string())),
                    None => anyhow::bail!(
                        "usage: argument \"{}\" must be an array of strings, got a non-string \
                         element — hint: pass a JSON array of strings, e.g. {}: [\"a\", \"b\"]",
                        param.name,
                        param.name
                    ),
                }
            }
            Ok(Value::Array(out))
        }
    }
}

/// The whole of the argument contract: parameters are checked shallowly, `null` counts as omitted.
fn check_arguments(
    tool: &CustomToolEntry,
    supplied: &Map<String, Value>,
) -> anyhow::Result<Map<String, Value>> {
    let mut payload = Map::new();
    for param in &tool.params {
        match supplied.get(&param.name) {
            None | Some(Value::Null) => {
                if param.required {
                    anyhow::bail!(
                        "usage: argument \"{}\" is required by \"{}\" — hint: pass it in the \
                         `args` object of the call",
                        param.name,
                        tool.name
                    );
                }
            }
            Some(value) => {
                payload.insert(param.name.clone(), checked(param, value)?);
            }
        }
    }
    Ok(payload)
}

/// The supplied argument names the tool does not declare: ignored and reported back.
fn ignored_arguments(tool: &CustomToolEntry, supplied: &Map<String, Value>) -> Vec<String> {
    let mut ignored: Vec<String> = supplied
        .keys()
        .filter(|key| !tool.params.iter().any(|p| &p.name == *key))
        .cloned()
        .collect();
    ignored.sort();
    ignored
}

/// What a caller may reach in the admin's shared folder, settled once per trigger.
#[derive(Debug, Clone)]
pub(crate) enum ScriptGrant {
    /// An account's rule with the facts already read: the admin any script, a guest the granted
    /// ones.
    Account(AccountTools),
    /// A custom role's own record: exactly the scripts it names.
    Role(Vec<String>),
}

impl ScriptGrant {
    /// Whether this grant reaches a script of that name, asked before the folder is read.
    #[must_use]
    pub(crate) fn reaches(&self, name: &str) -> bool {
        match self {
            Self::Account(account) => account.reaches_script(name),
            Self::Role(held) => held.iter().any(|held| held == name),
        }
    }

    /// Resolve `name` under this grant against listings already read, validating `supplied`.
    pub(crate) fn resolve_in(
        &self,
        listings: &[ToolListing],
        name: &str,
        supplied: &Map<String, Value>,
        strict: bool,
    ) -> Result<ResolvedCall, CallRefusal> {
        check_name(name)?;
        // A guest's bare gated built-in grant means the built-in, never a same-named script; an
        // explicit `custom:<script>` grant still reaches that script.
        if is_granted_builtin(name)
            && let Self::Account(account) = self
            && account.holds(name)
            && !account.reaches_script(name)
        {
            return Err(CallRefusal::Builtin {
                name: name.to_string(),
            });
        }
        if !self.reaches(name) {
            return Err(CallRefusal::Unavailable {
                name: name.to_string(),
                caller: match self {
                    Self::Account(_) => Caller::Account,
                    Self::Role(_) => Caller::Role,
                },
            });
        }
        resolve_available(listings, name, supplied, strict)
    }

    /// Resolve `name` under this grant, reading the folder now; an unreadable folder answers "not
    /// usable".
    pub(crate) async fn resolve(
        &self,
        name: &str,
        supplied: &Map<String, Value>,
        strict: bool,
    ) -> Result<ResolvedCall, CallRefusal> {
        let listings = list_tool_listings().await.unwrap_or_default();
        self.resolve_in(&listings, name, supplied, strict)
    }
}

/// The native tool forwarding a call to one admin-authored script.
pub(crate) struct CustomTool {
    /// The scripts this dispatcher may reach; `None` is the account's own grant rule.
    scripts: Option<Vec<String>>,
}

impl CustomTool {
    /// The tool's name; a role's record names scripts instead.
    pub(crate) const NAME: &'static str = "custom";

    /// The dispatcher of an Assistant session.
    pub(crate) const fn for_account() -> Self {
        Self { scripts: None }
    }

    /// The dispatcher of a custom role, holding exactly `scripts`.
    pub(crate) const fn held(scripts: Vec<String>) -> Self {
        Self {
            scripts: Some(scripts),
        }
    }

    /// Resolve one call: the acting user, the script, the scope rule and the arguments.
    async fn resolve(&self, caller: &str, args: &Value) -> Result<(String, ResolvedCall)> {
        let name = super::get_str(args, "tool")?;
        // The call's identity is settled before its arguments: a bad name outranks a malformed
        // `args`.
        check_name(name).map_err(CallRefusal::into_error)?;
        let supplied = super::get_object(args, "args")?;
        // A role's record is the whole grant, so its call needs no acting user.
        let call = if let Some(held) = self.scripts.as_deref() {
            ScriptGrant::Role(held.to_vec())
                .resolve(name, &supplied, false)
                .await
        } else {
            if caller.trim().is_empty() {
                anyhow::bail!(
                    "forbidden: this call has no acting user — hint: custom tools are only \
                     callable from a session with an acting user"
                );
            }
            resolve_tool_call(caller, name, &supplied, false).await
        }
        .map_err(CallRefusal::into_error)?;
        Ok((name.to_string(), call))
    }
}

#[async_trait]
impl Tool for CustomTool {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn parameters_schema(&self) -> Value {
        super::tool_params_schema(
            &json!({
                "tool": string_property(
                    "Name of the custom tool to call — one of the names listed in the \
                     <custom-tools> block."
                ),
                "args": {
                    "type": "object",
                    "description": "The tool's arguments, keyed by parameter name as declared in the <custom-tools> block. Values are validated against the declared types; unknown keys are ignored and reported back."
                }
            }),
            &["tool"],
        )
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> Result<String> {
        // A normal call is not strict: an undeclared argument is reported back.
        let identity = Identity::of_turn();
        let caller = crate::agent::tool_user_name();
        let (name, call) = self.resolve(&caller, &args).await?;

        let Some(bun) = crate::tools::bun::bun_binary_path() else {
            return Err(report_ignored_failure(
                super::internal_fault("the managed bun runtime is unavailable"),
                &call.ignored,
            ));
        };
        let spill_in = ws.as_path().join("generated");
        let run = crate::tools::shell::run_program_with_timeout(
            ws.as_path(),
            &bun,
            &[call.path.display().to_string(), call.payload()],
            &identity.env_pairs(),
            &format!("custom tool \"{name}\""),
            &spill_in,
        )
        .await;
        match run {
            Ok(output) => Ok(report_ignored(&output, &call.ignored)),
            Err(e) => Err(report_ignored_failure(e, &call.ignored)),
        }
    }
}

/// Run one already-resolved script as a service: no job object, no spill, the outcome returned.
pub(crate) async fn run_resolved(
    ws: &Workspace,
    call: &ResolvedCall,
    identity: &Identity,
) -> anyhow::Result<crate::tools::shell::ProgramOutcome> {
    let Some(bun) = crate::tools::bun::bun_binary_path() else {
        anyhow::bail!("the managed bun runtime is unavailable");
    };
    Ok(crate::tools::shell::run_program_outcome(
        ws.as_path(),
        &bun,
        &[call.path.display().to_string(), call.payload()],
        &identity.env_pairs(),
    )
    .await)
}

/// Append the unrecognised-argument note to a run's output or a failure's reason.
fn report_ignored(text: &str, ignored: &[String]) -> String {
    if ignored.is_empty() {
        return text.to_string();
    }
    crate::tools::with_note(
        text,
        &format!("[ignored arguments: {}]", ignored.join(", ")),
    )
}

/// A failure the caller sees, carrying the note when something unrecognised must be reported. The
/// note is appended to the message: every producer here is message-only, and anyhow's `.context`
/// would render it before the reason it annotates.
fn report_ignored_failure(e: anyhow::Error, ignored: &[String]) -> anyhow::Error {
    if ignored.is_empty() {
        return e;
    }
    anyhow::Error::msg(report_ignored(&e.to_string(), ignored))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::ProbeFile;

    /// The folder the discovery tests share: a tool that parses, a same-stem pair that both parse,
    /// a name whose first file is broken and whose second parses, a name every file of which is
    /// broken, and files that must never count as tools.
    fn discovery_fixture() -> tempfile::TempDir {
        let tmp = tempfile::tempdir().expect("tempdir");
        let write = |name: &str, body: &str| {
            std::fs::write(tmp.path().join(name), body).expect("write");
        };
        write("helper.js", "// @description Helper.\n");
        // Same stem, both usable: the first file by path wins.
        write("weather.js", "// @description Other weather.\n");
        write("weather.ts", "// @description Weather.\n");
        // Same stem, the first file broken: the later one gives the name a header.
        write("mended.js", "// @param city string required\n");
        write("mended.ts", "// @description Mended.\n");
        write("wrecked.ts", "// @param city string required\n");
        write("notes.txt", "// @description Notes.\n");
        write("script.py", "// @description Python.\n");
        // A dot-file is not a tool: discovery and the call path share one name predicate.
        write(".hidden.ts", "// @description Hidden.\n");
        std::fs::create_dir(tmp.path().join("nested")).expect("mkdir");
        std::fs::write(
            tmp.path().join("nested/hidden.ts"),
            "// @description Nested.\n",
        )
        .expect("write");
        tmp
    }

    #[test]
    fn catalogue_skips_unusable_files() {
        let tmp = discovery_fixture();
        let tools = load_catalogue(tmp.path());
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["helper", "mended", "weather"]);
        let weather = tools.iter().find(|t| t.name == "weather").expect("weather");
        assert_eq!(weather.description, "Other weather.");
        assert!(weather.path.ends_with("weather.js"));
    }

    /// The block's listing split keeps a guest from being told about tools it cannot call.
    #[test]
    fn block_lists_the_whole_catalogue_or_the_granted_subset() {
        let entry = |name: &str| CustomToolEntry {
            name: name.to_string(),
            description: format!("The {name} tool."),
            params: Vec::new(),
            path: PathBuf::from(format!("{name}.ts")),
        };
        let catalogue = [entry("alpha"), entry("beta")];

        let admin = block_for(&catalogue, &AccountTools::admin());
        assert!(
            admin.contains("alpha") && admin.contains("beta"),
            "got: {admin}"
        );

        let granted = block_for(
            &catalogue,
            &AccountTools::new(false, &["custom:beta".to_string()]),
        );
        assert!(
            granted.contains("beta") && !granted.contains("alpha"),
            "got: {granted}"
        );

        // A grant whose file is gone contributes nothing.
        let ungranted = block_for(
            &catalogue,
            &AccountTools::new(false, &["custom:gone".to_string()]),
        );
        assert!(
            !ungranted.contains("alpha") && !ungranted.contains("beta"),
            "got: {ungranted}"
        );
    }

    /// A stored grant acts only when it names a gateway tool or a script/connection; a malformed
    /// name or a non-gateway tool is reported as inert by the owner-facing grant list.
    #[test]
    fn only_actable_grants_are_not_inert() {
        for good in [
            "agents",
            "agents:send:admin",
            "custom:weather",
            "mcp:filesystem",
        ] {
            assert!(!grants_nothing(good), "{good} must act");
        }
        for bad in ["a/b", "../x", "read", "agents:send:branch", "custom:a/b"] {
            assert!(grants_nothing(bad), "{bad} must be flagged as inert");
        }
    }

    /// A script granted through the unified `custom:<script>` grammar is listed by the assistant's
    /// context block, not reported as no grants.
    #[tokio::test]
    async fn context_block_lists_a_script_granted_with_the_canonical_prefix() {
        crate::util::test::init_test_stores().await;
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("canonical_context_probe.ts"));
        std::fs::write(&probe.0, "// @description Canonical probe.\n").expect("write the probe");
        let account = AccountTools::new(false, &["custom:canonical_context_probe".to_string()]);
        let block = context_block(&account).await;
        assert!(
            block.contains("canonical_context_probe: Canonical probe."),
            "the granted script must be discoverable: {block}"
        );
    }

    /// A shared-folder script named like a gated built-in is never reachable through a bare
    /// built-in grant, but an explicit `custom:<script>` grant still reaches it.
    #[test]
    fn a_reserved_builtin_name_never_reaches_a_same_named_script() {
        let script = CustomToolEntry {
            name: "image_gen".to_string(),
            description: "A script shadowing the built-in.".to_string(),
            params: Vec::new(),
            path: PathBuf::from("image_gen.ts"),
        };
        let listings = [ToolListing::Usable(script.clone())];
        let empty = Map::new();
        let granted = ["image_gen".to_string()];

        let guest = ScriptGrant::Account(AccountTools::new(false, &granted));
        assert!(!guest.reaches("image_gen"), "the name means the built-in");
        let message = guest
            .resolve_in(&listings, "image_gen", &empty, true)
            .err()
            .expect("a guest must not reach the script")
            .into_error()
            .to_string();
        assert!(
            message.contains("is a built-in tool") && message.contains("call it directly"),
            "got: {message}"
        );
        assert!(
            !block_for(
                std::slice::from_ref(&script),
                &AccountTools::new(false, &granted)
            )
            .contains("image_gen"),
            "the block must not list the script either"
        );

        let explicit =
            ScriptGrant::Account(AccountTools::new(false, &["custom:image_gen".to_string()]));
        assert!(explicit.reaches("image_gen"));
        assert!(
            explicit
                .resolve_in(&listings, "image_gen", &empty, true)
                .is_ok(),
            "an explicit custom:<script> grant reaches a built-in-named script"
        );
        assert!(
            block_for(
                std::slice::from_ref(&script),
                &AccountTools::new(false, &["custom:image_gen".to_string()])
            )
            .contains("image_gen"),
            "the block must list the explicitly granted script"
        );

        // A guest that does not hold the built-in is not told to call it directly — it cannot.
        let message = ScriptGrant::Account(AccountTools::default())
            .resolve_in(&listings, "image_gen", &empty, true)
            .err()
            .expect("a guest without the grant reaches nothing")
            .into_error()
            .to_string();
        assert!(
            message.contains("is not granted to you"),
            "an ungranted guest must be told it lacks the tool, got: {message}"
        );

        let admin = ScriptGrant::Account(AccountTools::admin());
        assert!(admin.reaches("image_gen"));
        assert!(
            admin
                .resolve_in(&listings, "image_gen", &empty, true)
                .is_ok()
        );
        // The admin's own block still lists the script he can call.
        assert!(
            block_for(std::slice::from_ref(&script), &AccountTools::admin()).contains("image_gen"),
            "the admin's block must list a script he still reaches"
        );
    }

    #[tokio::test]
    async fn role_block_lists_only_its_own_scripts_and_says_so_when_none_is_usable() {
        crate::util::test::init_test_stores().await;
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let mine = ProbeFile(dir.join("role_block_probe.ts"));
        std::fs::write(&mine.0, "// @description Mine.\n").expect("write the probe tool");
        let other = ProbeFile(dir.join("role_block_other.ts"));
        std::fs::write(&other.0, "// @description Other.\n").expect("write the other tool");

        let block = role_context_block(&["role_block_probe".to_string()]).await;
        assert!(block.contains("role_block_probe: Mine."), "got: {block}");
        assert!(
            !block.contains("role_block_other"),
            "only the role's own scripts may be listed: {block}"
        );

        let none = role_context_block(&["gone_script".to_string()]).await;
        assert!(none.starts_with("<custom-tools>"), "got: {none}");
        assert!(none.contains("no usable definition"), "got: {none}");
    }

    /// The access gate and the argument contract, end to end: an unresolvable identity is refused,
    /// grants are checked before the catalogue is read, and only plain file names are accepted.
    #[tokio::test]
    async fn call_gate_and_argument_contract() {
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/custom_tool_gate");
        let tool = CustomTool::for_account();
        let call = |args: Value| tool.execute(&ws, args);
        let as_user = |user: &str, args: Value| {
            crate::agent::CURRENT_TOOL_USER_NAME.scope(user.to_string(), call(args))
        };

        // No acting user: refused, not resolved to the admin.
        let err = call(json!({ "tool": "ghost" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("forbidden:"), "got: {err}");

        // An ungranted caller is refused before existence is consulted: no oracle.
        let err = as_user("custom_gate_guest", json!({ "tool": "ghost" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("is not granted to you"), "got: {err}");

        // The admin bypasses the grant check and reaches existence.
        let err = as_user("admin", json!({ "tool": "ghost" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("not-found:"), "got: {err}");

        // Only a plain file name is a tool name, so no call can address a file outside the folder.
        for bad in ["../probe", ".hidden", "a/b", "a\\b", ""] {
            let err = as_user("admin", json!({ "tool": bad }))
                .await
                .unwrap_err()
                .to_string();
            assert!(err.starts_with("forbidden:"), "{bad:?} got: {err}");
        }

        // Author a usable tool, then refuse a call to it: the declared interface decides what
        // counts as unrecognised.
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("probe.ts"));
        std::fs::write(
            &probe.0,
            "// @description Probe.\n// @param city string required the city\n",
        )
        .expect("write the probe tool");
        let err = as_user("admin", json!({ "tool": "probe", "args": { "extra": 1 } }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("usage: "), "got: {err}");
        assert!(err.contains("[ignored arguments: extra]"), "got: {err}");
    }

    /// A custom role's dispatcher holds exactly its own scripts; the rest is refused.
    #[tokio::test]
    async fn a_held_dispatcher_refuses_anything_its_list_does_not_name() {
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/custom_tool_held");
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("held_probe.ts"));
        std::fs::write(
            &probe.0,
            "// @description Held probe.\n// @param city string optional the city\n",
        )
        .expect("write the probe tool");
        let tool = CustomTool::held(vec!["held_probe".to_string()]);
        let call = |args: Value| {
            crate::agent::CURRENT_TOOL_USER_NAME.scope("admin".to_string(), tool.execute(&ws, args))
        };

        // Named: the call reaches the argument contract.
        let err = call(json!({ "tool": "held_probe", "args": { "city": 5 } }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("usage: "), "got: {err}");

        // Not named, though the admin could call it: the role's own list is the whole grant.
        let err = call(json!({ "tool": "other_probe" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("is not one this role holds"), "got: {err}");

        // A stage staffed by a custom role has no acting user; its own list is still the whole
        // grant.
        let err = crate::agent::CURRENT_TOOL_USER_NAME
            .scope(
                String::new(),
                tool.execute(&ws, json!({ "tool": "held_probe", "args": { "city": 5 } })),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("usage: "), "got: {err}");

        // Named but no usable definition: the role holds the name, the folder does not serve it.
        let held_gone = CustomTool::held(vec!["gone_script".to_string()]);
        let err = crate::agent::CURRENT_TOOL_USER_NAME
            .scope(
                "admin".to_string(),
                held_gone.execute(&ws, json!({ "tool": "gone_script" })),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("not-found:"), "got: {err}");
    }

    #[test]
    fn arguments_are_checked_shallowly() {
        let tool = CustomToolEntry {
            name: "weather".to_string(),
            description: String::new(),
            params: vec![
                Param {
                    name: "city".to_string(),
                    ty: ParamType::Str,
                    required: true,
                    description: String::new(),
                },
                Param {
                    name: "days".to_string(),
                    ty: ParamType::Integer,
                    required: false,
                    description: String::new(),
                },
                Param {
                    name: "tags".to_string(),
                    ty: ParamType::List,
                    required: false,
                    description: String::new(),
                },
            ],
            path: PathBuf::from("weather.ts"),
        };

        // Only declared parameters reach the script, under the names supplied.
        let supplied = json!({"city": "Minsk", "days": 3.0, "tags": ["a", "b"], "extra": true});
        let supplied = supplied.as_object().unwrap();
        let payload = check_arguments(&tool, supplied).expect("valid arguments");
        assert_eq!(payload["city"], json!("Minsk"));
        assert_eq!(payload["days"], json!(3));
        assert_eq!(payload["tags"], json!(["a", "b"]));
        assert_eq!(ignored_arguments(&tool, supplied), ["extra"]);

        // A missing required parameter, a wrong type and a bad list element are `usage:` refusals.
        for supplied in [
            json!({}),
            json!({"city": 5}),
            json!({"city": "x", "tags": [1]}),
        ] {
            let err =
                check_arguments(&tool, supplied.as_object().unwrap()).expect_err("must refuse");
            assert!(err.to_string().starts_with("usage: "), "{err}");
        }
    }

    /// A connection is granted as `mcp:<server>`; the bare dispatcher is no grant.
    #[test]
    fn a_grant_accepts_a_connection_and_refuses_the_bare_dispatcher() {
        assert_eq!(grant_refusal("mcp:filesystem"), None);
        let bare = grant_refusal("mcp").expect("the dispatcher itself is not a grant");
        assert!(bare.contains("mcp:<server>"), "got: {bare}");
        let empty = grant_refusal("mcp:").expect("an empty server is refused");
        assert!(empty.contains("MCP connection"), "got: {empty}");
    }

    /// The admin-only settings, accounts and peers surfaces are built-ins a guest can never be
    /// granted.
    #[test]
    fn the_admin_only_tools_are_never_grantable() {
        for name in ["config", "users", "peers"] {
            let refusal = grant_refusal(name).expect("an admin-only tool is not a grant");
            assert!(refusal.contains("built-in"), "{name}: {refusal}");
            assert!(refusal.contains("mcp:<server>"), "{name}: {refusal}");
        }
        let refusal = grant_refusal("not_a_tool").expect("an unknown tool is not a grant");
        assert!(refusal.contains("mcp:<server>"), "{refusal}");
    }
}
