//! `custom` — one native tool forwarding calls to admin-authored scripts in the
//! `shared/` folder of the admin's personal workspace.
//!
//! A tool is a file in that folder: one file per tool, flat (subfolders are never
//! walked), the file's name without extension being the tool's name. The file's leading
//! comment block is the only place a tool is defined — `@description …` plus one
//! `@param <name> <type> <required|optional> …` per argument. There is no registry: a
//! malformed header is never repaired, the file is simply not described and any call to
//! it fails.
//!
//! Scripts are single-file `bun` scripts, run like the Assistant's own — never through a
//! shell, so nothing in the call can be reinterpreted as shell syntax — and always with
//! the managed binary. A script receives the caller's arguments as one argv entry: a JSON
//! object of the declared parameters under the names it used, nested so the product's own
//! argument normalization cannot rewrite it. Beside them, out of band in its environment, it
//! learns who called it ([`Identity`]) — the turn's account, its role and its agent id, each
//! empty when the turn does not have it. The identity is the product's, read from the turn that
//! is running: the model neither supplies nor overrides it, and it never enters the recorded
//! arguments. A script runs from the calling session's workspace root: `userspaces/<user>` for
//! an Assistant, the managed project root for a custom role staffing a pipeline stage.
//!
//! Output that outgrows the inline budget is kept whole in the caller's own `generated/`
//! folder (inside the workspace, so even a confined guest's `read` may open it) and
//! deleted when the run ends.
//!
//! Availability is per caller: an Assistant's is its account — the admin may call anything, a guest
//! only what is granted to them (`users.granted_tools`) — while a custom role holds exactly the
//! scripts its own record names (`custom:<script>`), which is also what makes it hold this tool at
//! all. The same list carries the gated built-in tools a guest holds ([`GRANTED_BUILTINS`]); this
//! module owns that vocabulary and [`crate::agent::role`] applies it to the tool set.
//! [`AccountTools`] is the pair — the admin flag and the grant list — carried as one value through
//! the tool set, the prompt and the model surfaces. The `<custom-tools>` context block follows the
//! same split and is fixed when a session is built, so a grant change on an existing Assistant
//! session is announced into it ([`notify_grant_change`]); a custom role's block is rebuilt with its
//! prompt.

use crate::Workspace;
use crate::prompt::{load_prompt, substitute};
use crate::tools::Tool;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::{Map, Value, json};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Folder holding the catalogue, inside the admin's personal workspace.
const SHARED_DIR: &str = "shared";

/// Extensions the managed `bun` runtime executes as a single-file script. Any other
/// extension is not a tool, so a stray file never becomes one.
const RUNNABLE_EXTENSIONS: &[&str] = &["ts", "tsx", "js", "jsx", "mts", "cts", "mjs", "cjs"];

/// How much of a tool file is read to parse its header: orders of magnitude more than any
/// real one, and it bounds the read of an arbitrarily large script.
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

/// A usable custom tool: its parsed header plus the file that defines it (the name is
/// reached through [`ToolListing::name`], so it stays module-private).
#[derive(Debug, Clone)]
pub(crate) struct CustomToolEntry {
    name: String,
    pub(crate) description: String,
    pub(crate) params: Vec<Param>,
    path: PathBuf,
}

/// One tool as a listing shows it: the header parsed from the file that defines it, or the fact that
/// no file under its name has a usable one.
#[derive(Debug, Clone)]
pub(crate) enum ToolListing {
    /// At least one file under the name parses; the first one in path order defines the tool.
    Usable(CustomToolEntry),
    /// Every file under the name is unusable. Shown as a name with no description or arguments.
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

/// Split `line` into its first `n` whitespace-separated words plus the rest of the line
/// (`""` when nothing follows them).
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

/// The comment openers a runnable single-file script really uses: `//`, `/*`,
/// a block-comment `*` (which also covers `*/` and `**`), and a `#!` shebang.
/// Nothing else starts a comment, so any other line ends the header block
/// instead of being folded into it.
const COMMENT_OPENERS: &[&str] = &["//", "/*", "*", "#!"];

/// The text of a comment-only line with its comment decoration stripped, or
/// `None` for a line that carries code (which ends the header block). A block
/// comment decorates both ends (`/** @description … */`), so its trailing `*/`
/// goes too — otherwise it would land in the catalogue prose. A `//` line has
/// no closer, so everything after the marker is text.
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

/// Parse a script's leading comment block into `(description, params)`, or `None` when the
/// header is missing or malformed.
///
/// An unknown `@`-directive is malformed rather than ignored: the header *is* the tool's
/// interface, so a misspelled `@param` skipped silently would drop a declared argument and
/// the caller's value for it would come back as an ignored one — a quietly wrong tool.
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
                // A header declares the tool's description once, like each
                // parameter of it.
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

/// The gated built-in tools, by the name a grant list uses — one spelling, shared by the grant
/// surface, the Assistant's tool set and its prompt.
pub(crate) const GATED_ANALYZE: &str = "analyze";
pub(crate) const GATED_IMAGE_GEN: &str = "image_gen";
pub(crate) const GATED_VIDEO_GEN: &str = "video_gen";

/// The built-in tools an account's grant list acts on. The admin's Assistant holds all three
/// unconditionally; a guest holds one only when its account's grant list names it, so a fresh
/// guest starts without them. Every other built-in name is refused by the grant surface: the
/// list cannot grant it, so storing it would show the owner a permission that grants nothing.
pub(crate) const GRANTED_BUILTINS: [&str; 3] = [GATED_ANALYZE, GATED_IMAGE_GEN, GATED_VIDEO_GEN];

/// Whether `name` is one of [`GRANTED_BUILTINS`] — a name the grant list means as the built-in,
/// never as a shared-folder script of the same name.
#[must_use]
fn is_granted_builtin(name: &str) -> bool {
    GRANTED_BUILTINS.contains(&name)
}

/// Whether a grant list holds the built-in `name`.
#[must_use]
fn holds(grants: &[String], name: &str) -> bool {
    grants.iter().any(|grant| grant == name)
}

/// What an account's tool set is built from: its admin flag and its grant list, read and passed as
/// one value so no call site can pair one account's flag with another's grants. The admin holds
/// every tool, so its list is empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AccountTools {
    is_admin: bool,
    granted: Vec<String>,
}

impl AccountTools {
    /// The owner's own: every tool, and therefore no grant list.
    #[must_use]
    pub(crate) const fn admin() -> Self {
        Self {
            is_admin: true,
            granted: Vec::new(),
        }
    }

    /// The account's own: its admin flag and, for a guest, its grant list. A failed grant read
    /// answers "nothing granted", the fail-closed direction for a live turn; the admin flag is the
    /// account's name, so a store that cannot answer never demotes the owner to a guest.
    pub(crate) async fn of(user_name: &str) -> Self {
        Self::of_checked(user_name).await.unwrap_or_else(|e| {
            tracing::warn!(error = %e, user_name, "Failed to read the account's granted tools");
            // Only a guest's read can fail: the owner is settled by name, before any store call.
            Self::default()
        })
    }

    /// [`Self::of`] with a failed read reported, for the callers that must not mistake one for "no
    /// grants" — a check whose read fails is unfinished, never broken.
    pub(crate) async fn of_checked(user_name: &str) -> anyhow::Result<Self> {
        if crate::users::is_admin_name(user_name) {
            return Ok(Self::admin());
        }
        let granted = crate::users::granted_tools_checked(user_name).await?;
        Ok(Self::new(false, granted))
    }

    /// Facts already read together — an admin flag and the grant list that belongs with it.
    #[must_use]
    pub(crate) fn new(is_admin: bool, granted: Vec<String>) -> Self {
        Self { is_admin, granted }
    }

    #[must_use]
    pub(crate) fn is_admin(&self) -> bool {
        self.is_admin
    }

    fn granted(&self) -> &[String] {
        &self.granted
    }

    /// Whether the account holds the built-in `name`. The tool catalogue, the prompt assembly, the
    /// model surfaces and the channel's pickers all ask this one question.
    #[must_use]
    pub(crate) fn holds(&self, name: &str) -> bool {
        self.is_admin || holds(&self.granted, name)
    }

    /// The MCP connections granted to the account, in stored order. The owner's Assistant reaches
    /// every connection and holds no grant list, so its answer is empty and [`Self::holds_mcp`] is
    /// the question to ask.
    #[must_use]
    pub(crate) fn mcp_connections(&self) -> Vec<String> {
        crate::tools::grants::connections_of(&self.granted)
    }

    /// Whether the account holds the MCP dispatcher: the owner always does, a guest or custom role
    /// only when at least one connection is granted.
    #[must_use]
    pub(crate) fn holds_mcp(&self) -> bool {
        self.is_admin || !self.mcp_connections().is_empty()
    }

    /// Whether the account reaches a script of that name in the admin's `shared` folder. The admin
    /// reaches every script; a guest reaches one its grant list names — except that a name of a
    /// [`GRANTED_BUILTINS`] tool, or a kind of one, means the built-in and never a script.
    #[must_use]
    pub(crate) fn reaches_script(&self, name: &str) -> bool {
        self.is_admin
            || (!is_granted_builtin(crate::tools::grants::tool_name(name))
                && holds(&self.granted, name))
    }
}

/// Whether a stored grant can never act: a name no script can have ([`is_tool_name`]), or a kind of
/// one of [`GRANTED_BUILTINS`], which the dispatcher reserves for the built-in. Every other name the
/// surface refuses — any other built-in, a script's name — may still back a shared-folder script of
/// that name, so only these are certainly no-ops.
#[must_use]
pub(crate) fn grants_nothing(grant: &str) -> bool {
    let base = crate::tools::grants::tool_name(grant);
    !is_tool_name(grant) || (base != grant && is_granted_builtin(base))
}

/// Why `name` cannot be recorded as an account grant, or `None` when it can. A grant names one of
/// [`GRANTED_BUILTINS`] or a script in the admin's `shared` folder. A kind is refused — a guest's
/// `analyze` is always the narrow quick-only one — and so is any other built-in tool name, because
/// the list does not act on it.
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
    if !is_tool_name(name) {
        return Some(format!(
            "'{name}' cannot be a tool name — hint: a tool's name is a file name without the \
             extension, with no path separators or leading dot"
        ));
    }
    let base = crate::tools::grants::tool_name(name);
    if is_granted_builtin(base) {
        return (base != name).then(|| {
            format!(
                "'{name}' names a kind — hint: grant '{base}' itself; a guest's variant is fixed"
            )
        });
    }
    let builtin = crate::agent::role::builtin_tool_names();
    if base != name {
        // A kind names a tool of another sort. `custom:foo` is the custom-role grammar's way of
        // naming one script, and no script has kinds, so the same sentence fits both.
        return Some(if base == CustomTool::NAME || !builtin.contains(&base) {
            format!("'{name}' names a kind — hint: grant the script by its own name")
        } else {
            format!(
                "'{name}' names a kind of '{base}', a built-in this list cannot grant — hint: \
                 grant one of {} or a script in your 'shared' folder",
                GRANTED_BUILTINS.join(", ")
            )
        });
    }
    builtin.contains(&name).then(|| {
        format!(
            "'{name}' is a built-in tool this list cannot grant — hint: grant one of {} or a \
             script in your 'shared' folder",
            GRANTED_BUILTINS.join(", ")
        )
    })
}

/// Whether `name` is a usable tool name: a plain file name, so no call can name a path
/// or a dot-file. Discovery, the call path and the grant action share this one predicate.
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

/// Candidate tool files: regular files directly in the folder whose extension the managed
/// runtime executes, ordered by path. A missing folder holds no tools; any other read
/// failure is a real failure.
fn candidate_files(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        // `DirEntry::file_type` does not follow symlinks: only regular files in
        // the folder itself are candidates.
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| is_runnable(p))
        .collect();
    // Sort by path so a same-stem collision resolves the same way on every read: the first
    // *usable* file wins, so a malformed `.js` leaves the tool to a later `.ts`.
    files.sort();
    Ok(files)
}

/// The tool name a candidate file defines, when it is a usable name: a name the call path would
/// refuse is not a tool at all — not even a broken one.
fn tool_name_of(path: &Path) -> Option<String> {
    let name = path.file_stem().and_then(|s| s.to_str())?;
    if !is_tool_name(name) {
        return None;
    }
    Some(name.to_string())
}

/// The listing for `name` parsed from the file at `path`: `None` when the file cannot be
/// read or its header cannot be parsed.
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

/// Every tool name in the folder, in byte-wise name order, broken ones included.
fn load_listings(dir: &Path) -> std::io::Result<Vec<ToolListing>> {
    let mut listings: Vec<ToolListing> = Vec::new();
    for path in candidate_files(dir)? {
        let Some(name) = tool_name_of(&path) else {
            continue;
        };
        // A name already given a header keeps it: only a still-broken name can be upgraded, so a
        // later broken sibling never downgrades a good file.
        let listed = listings.iter().position(|l| l.name() == name);
        if listed.is_some_and(|index| matches!(listings[index], ToolListing::Usable(_))) {
            continue;
        }
        let Some(listing) = usable_listing(path, name.clone()) else {
            // Nothing under this name parses: the name is listed as broken
            // unless a file under it already said so.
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

/// The catalogue block's source: the usable subset of [`load_listings`], which owns the
/// discovery rules. A folder that cannot be read describes no tools.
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

/// A listing read: every tool in the folder, broken ones included. Run off the async
/// runtime — it reads the folder.
///
/// A folder that cannot be read is an error here (unlike [`load_catalogue`]): a caller then
/// keeps the list it last loaded rather than showing the folder as empty.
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

/// One tool's entry: its description, then its parameters in prose (name, basic type,
/// required-ness).
///
/// The `<custom-tools>` block and a grant notice both render a tool through this, so the
/// entry an Assistant reads in the notice is the one its list shows.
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

/// The `<custom-tools>` block for an Assistant session.
///
/// Unlike the other assistant blocks this one is emitted even when there is
/// nothing to list — a guest with no grants (and the admin's Assistant with no
/// tools yet) still learns the feature exists.
pub(crate) async fn context_block(account: &AccountTools) -> String {
    // A caller whose grants can name no script can only receive the no-grants form, so the folder
    // is not read for them at all.
    let catalogue = if account.is_admin()
        || account
            .granted()
            .iter()
            .any(|grant| account.reaches_script(grant))
    {
        catalogue().await
    } else {
        Vec::new()
    };
    block_for(&catalogue, account)
}

/// The `<custom-tools>` block for a custom role: the same catalogue block an Assistant gets,
/// filtered to the scripts the role's record names, so it reads the entries it may actually call.
///
/// A role that names scripts whose files have no usable definition gets the unavailable form rather
/// than no block at all: the dispatcher it holds points at this block, so the pointer must never be
/// dead.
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

/// The names of the scripts usable right now — what a custom role's list may newly name, and what
/// the settings picker offers. A folder that cannot be read is an error, never an empty catalogue.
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

/// Render the block for a loaded catalogue: every script for the admin, only the granted
/// ones for a guest. A grant matching no usable file contributes nothing.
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

/// Wake `user_name`'s Assistant with a notice of a change in the tools the account holds — scripts
/// and gated built-ins alike. The admin-side grant/revoke action is otherwise invisible to
/// the account it applies to — the `<custom-tools>` block and the tool set are fixed when the
/// session is built.
///
/// A grant notice carries a script's own catalogue entry, rendered by the same [`render_line`]: the
/// account's list cannot name a tool granted after the session was built, so the notice is where it
/// becomes usable. A built-in has no entry because its description travels in the tool set from the
/// next turn. A removal says only that the tool is gone.
///
/// Nothing is announced to the admin's own Assistant (it holds every tool) nor to an
/// account with no session yet — its first session is built with the current list.
pub(crate) async fn notify_grant_change(user_name: &str, tool: &str, granted: bool) {
    if crate::users::is_admin_name(user_name) {
        return;
    }
    let agent_id = crate::address::AgentAddress::routed(
        user_name,
        crate::Role::Assistant.as_str(),
        &crate::users::personal_workspace_name(user_name),
    )
    .id();
    // An emptied session behaves like a first one — its next turn rebuilds the whole system
    // prompt — so it has nothing to correct either.
    if !crate::session::store().has_content(&agent_id).await {
        return;
    }
    let content = if granted {
        // The catalogue's tool of that exact name, never the account's grants: by now the grant is
        // recorded and the account's list is stale. A name with no readable definition behind it
        // contributes nothing. A built-in has no shared-folder entry at all. The entry is frozen
        // into the durable envelope, so a replay shows the same text.
        let entry = if is_granted_builtin(tool) {
            String::new()
        } else {
            catalogue()
                .await
                .iter()
                .find(|t| t.name == tool)
                .map(|t| format!("\n{}", render_line(t)))
                .unwrap_or_default()
        };
        substitute(
            &load_prompt("tools_granted.md"),
            &[("{{tools}}", tool), ("{{entry}}", &entry)],
        )
    } else {
        substitute(&load_prompt("tools_revoked.md"), &[("{{tools}}", tool)])
    };
    if let Err(e) =
        crate::agent::message_router::deliver_assistant_notice(&agent_id, user_name, content).await
    {
        tracing::warn!(
            user = %user_name,
            error = %e,
            "Failed to persist the grant notice — routing best-effort"
        );
    }
}

/// The environment variables a script reads its caller's identity from — beside its declared
/// parameters, never inside them, so the model can neither supply nor override the identity. The
/// names are a script author's public API: stable, and never reused for anything else.
pub(crate) const CALLER_ACCOUNT: &str = "MAHBOT_CALLER_ACCOUNT";
pub(crate) const CALLER_ROLE: &str = "MAHBOT_CALLER_ROLE";
pub(crate) const CALLER_AGENT_ID: &str = "MAHBOT_CALLER_AGENT_ID";

/// What the account field reports for a turn that started from the command line: the shell is the
/// origin, not the account whose authority the turn carries, and the two are different facts.
pub(crate) const COMMAND_LINE: &str = "the command line";

/// Who called one script, as the script hears it. Each field is an independent fact about the turn
/// and is empty when the turn does not have it; nothing is invented and nothing is filled in from a
/// fallback. It describes the caller — it grants nothing, and no decision may read it.
#[derive(Debug, Default)]
pub(crate) struct Identity {
    /// The account acting: an Assistant's owner or guest, or [`COMMAND_LINE`] for a turn that
    /// started from a shell. Empty for a stage staffed by a custom role, which has no account.
    account: String,
    /// The role the turn runs as: a custom role's own name, else the built-in role's token. Empty
    /// for an automation, which is not an agent turn.
    role: String,
    /// The agent executing the turn. Empty for an automation.
    agent_id: String,
}

impl Identity {
    /// The identity of the turn this call runs in, read from the run's task-locals — synchronously,
    /// so it must be read before the run is awaited.
    pub(crate) fn of_turn() -> Self {
        Self {
            account: if crate::agent::tool_channel() == crate::cli::CHANNEL {
                COMMAND_LINE.to_string()
            } else {
                crate::agent::tool_user_name()
            },
            role: crate::agent::tool_role_name(),
            agent_id: crate::agent::tool_agent_id().unwrap_or_default(),
        }
    }

    /// An automation's identity: the account that owns it, and nothing else — a trigger firing is
    /// not an agent turn, so there is no role and no agent id to report.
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
    /// The supplied argument names the tool does not declare. The call path reports them back
    /// with the run's output; a strict caller refuses them instead.
    pub ignored: Vec<String>,
}

impl ResolvedCall {
    /// The JSON object the script receives as its single argv entry.
    pub(crate) fn payload(&self) -> String {
        serde_json::to_string(&self.args).expect("a custom tool's arguments are serializable")
    }
}

/// Why a custom-tool call could not be resolved.
///
/// The call path renders these as its `forbidden:` / `not-found:` / `usage:` refusals; an
/// automation's paths turn them into their own wording, which is why the reason is a value.
pub(crate) enum CallRefusal {
    /// The name is not a callable tool name at all (a path, a dot-file, empty).
    Name { name: String },
    /// The caller may not call this name: see [`Caller`] for which rule refused it.
    Unavailable { name: String, caller: Caller },
    /// A guest named one of the gated built-ins ([`GRANTED_BUILTINS`]) through this dispatcher: the
    /// built-in is called directly, and the name never reaches a same-named script.
    Builtin { name: String },
    /// No usable tool of that name: no such file, or a header the catalogue refuses.
    NotUsable { name: String },
    /// The arguments do not fit the tool's declared interface.
    Arguments(anyhow::Error),
}

/// The rule that settles what a caller may reach — and the sentence a refusal has to be true for.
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
///
/// The normal call path, which reads the argument object next, calls this itself, as
/// [`resolve_tool_call`] does first for every path.
fn check_name(name: &str) -> Result<(), CallRefusal> {
    if is_tool_name(name) {
        Ok(())
    } else {
        Err(CallRefusal::Name {
            name: name.to_string(),
        })
    }
}

/// Resolve `name` for `caller`'s account and validate `supplied` against the tool's declared
/// interface, returning the script to run and the arguments it gets.
///
/// The account's rule read now: the admin may call anything, a guest only what is granted. A failed
/// read answers "not granted", which is the fail-closed direction for a live call. `strict`
/// additionally refuses arguments the tool does not declare; the default ignores them and reports
/// them back.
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

/// Resolve a name whose availability is already settled — a custom role's own list has been
/// checked — against listings already read, and validate its arguments against the tool's declared
/// interface. Taking the read as an argument is what lets a caller that has just read the folder
/// resolve from that same read: one firing scans the folder once, and a scan that failed cannot be
/// mistaken for a folder holding nothing.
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
        // The note rides the refusal, exactly as it rides a refused run: the
        // assistant is shown which arguments were ignored.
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

/// A JSON number that denotes an integer — `3` and `3.0` alike. The declared
/// type is a 64-bit integer, so a magnitude beyond `i64` does not denote one
/// and is reported as a type mismatch like any other wrong value.
#[expect(clippy::cast_possible_truncation)] // the guard keeps the cast exact
fn integer(value: &Value) -> Option<i64> {
    if let Some(n) = value.as_i64() {
        return Some(n);
    }
    let float = value.as_f64()?;
    // `2^53` is where an f64 stops representing integers exactly, so the cast
    // below is exact for every value that reaches it.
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

/// The whole of the argument contract: the declared parameters are checked shallowly —
/// string, integer, boolean and list-of-strings values, required ones present — and
/// anything deeper is the script's own job.
///
/// Returns the payload the script receives: only the declared parameters the caller
/// supplied, under the names it used. An explicit `null` counts as omitted, so it is
/// neither forwarded nor a type mismatch.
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

/// What a caller may reach in the admin's shared folder, settled once.
///
/// The trigger path reads this once and resolves against it, so availability is never re-read on
/// the way to a run — a store that failed to answer is reported as such rather than mistaken for a
/// grant that was withdrawn.
#[derive(Debug, Clone)]
pub(crate) enum ScriptGrant {
    /// An account's rule, with the facts that settle it already read: the admin may call any
    /// script, a guest only the ones granted to it — except that a [`GRANTED_BUILTINS`] name is the
    /// built-in and never a script, so it reaches nothing here.
    Account(AccountTools),
    /// A custom role's own record: exactly the scripts it names.
    Role(Vec<String>),
}

impl ScriptGrant {
    /// Whether this grant reaches a script of that name — the armer's question, asked before the
    /// shared folder is read so a refusal cannot reveal what the folder holds.
    #[must_use]
    pub(crate) fn reaches(&self, name: &str) -> bool {
        match self {
            Self::Account(account) => account.reaches_script(name),
            Self::Role(held) => held.iter().any(|held| held == name),
        }
    }

    /// Resolve `name` under this grant against listings already read, validating `supplied` against
    /// the script's declared interface.
    ///
    /// Availability is settled before the listing is consulted, so no path that resolves a tool can
    /// be used to learn what exists.
    pub(crate) fn resolve_in(
        &self,
        listings: &[ToolListing],
        name: &str,
        supplied: &Map<String, Value>,
        strict: bool,
    ) -> Result<ResolvedCall, CallRefusal> {
        check_name(name)?;
        // A guest's name for a gated built-in means the built-in, never a same-named script: the
        // grant list records it as the built-in, so this dispatcher cannot reach one. Held, it is
        // called directly; not held, it falls through to the same "not granted" as any other tool.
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

    /// Resolve `name` under this grant, reading the folder now. A folder that cannot be read
    /// answers "not usable", the fail-closed direction for a live call; a caller that has to tell
    /// that apart from a script that is gone reads the listings itself and calls
    /// [`Self::resolve_in`].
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

/// The single native tool that forwards a call to one admin-authored script. An Assistant holds it
/// always (the account's grants decide each call); a custom role holds it exactly when its record
/// names at least one script, and then only those.
pub(crate) struct CustomTool {
    /// The scripts this dispatcher may reach; `None` is the account's own grant rule.
    scripts: Option<Vec<String>>,
}

impl CustomTool {
    /// The tool's name. A role's record never names it as a tool: it names scripts instead, and
    /// the dispatcher follows them.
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

    /// Resolve one call of this dispatcher — the acting user, the named script, the scope rule and
    /// the arguments — and return the name with the call.
    ///
    /// An agent's call is never strict: an argument the script does not declare is ignored and
    /// reported back with the run.
    async fn resolve(&self, caller: &str, args: &Value) -> Result<(String, ResolvedCall)> {
        let name = super::get_str(args, "tool")?;
        // The call's identity is settled before its arguments: a bad name outranks a malformed
        // `args`.
        check_name(name).map_err(CallRefusal::into_error)?;
        let supplied = super::get_object(args, "args")?;
        // A role's record is the whole grant, so its call needs no acting user — a stage staffed by
        // a custom role has no account to name. The account's own rule is read now, and fails
        // closed: an unresolvable identity is refused outright, never treated as the admin.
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
                "tool": {
                    "type": "string",
                    "description": "Name of the custom tool to call — one of the names listed in the <custom-tools> block."
                },
                "args": {
                    "type": "object",
                    "description": "The tool's arguments, keyed by parameter name as declared in the <custom-tools> block. Values are validated against the declared types; unknown keys are ignored and reported back."
                }
            }),
            &["tool"],
        )
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> Result<String> {
        // A normal call is not strict: an argument the tool does not declare is ignored and
        // reported back with the run rather than refused. The identity is the turn's, read here
        // before the run — never taken from the model's arguments.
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

/// Run one already-resolved script as a service: a trigger-armed check is not an agent turn, so it
/// gets no Windows job object and no spill, exactly as the automation layer always ran it. The
/// run's own outcome is returned, so the trigger's verdict is the program's and not a rendering of
/// it. `identity` is the caller the script hears — the automation's owning account for a trigger.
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

/// Append the unrecognised-argument note to a run's output or a failure's
/// reason — the note rides whatever the caller is about to see.
fn report_ignored(text: &str, ignored: &[String]) -> String {
    if ignored.is_empty() {
        return text.to_string();
    }
    crate::tools::with_note(
        text,
        &format!("[ignored arguments: {}]", ignored.join(", ")),
    )
}

/// A failure the caller sees, carrying the note when there is something unrecognised to
/// report. An empty note leaves the error exactly as it was.
///
/// The note is appended to the message because every producer on this path is message-only,
/// while anyhow's `.context` would render it before the reason it annotates.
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

    /// The folder the discovery tests share: a tool that parses, a same-stem pair that both
    /// parse, a name whose first file is broken and whose second parses, a name every file of
    /// which is broken, and files that must never count as tools.
    fn discovery_fixture() -> tempfile::TempDir {
        let tmp = tempfile::tempdir().expect("tempdir");
        let write = |name: &str, body: &str| {
            std::fs::write(tmp.path().join(name), body).expect("write");
        };
        write("helper.js", "// @description Helper.\n");
        // Same stem, both usable: the first file by path wins, so the collision
        // is not order-dependent.
        write("weather.js", "// @description Other weather.\n");
        write("weather.ts", "// @description Weather.\n");
        // Same stem, the first file broken: the later one gives the name a
        // header rather than the malformed sibling erasing it.
        write("mended.js", "// @param city string required\n");
        write("mended.ts", "// @description Mended.\n");
        // Malformed header, no sibling to rescue the name.
        write("wrecked.ts", "// @param city string required\n");
        // Not runnable by the runtime.
        write("notes.txt", "// @description Notes.\n");
        write("script.py", "// @description Python.\n");
        // A dot-file is not a tool: discovery and the call path share one name
        // predicate, so no surface advertises a name a call would refuse.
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

    /// The block's listing split keeps a guest from being told about tools it cannot call: the
    /// whole catalogue for the admin, the granted subset otherwise.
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
            &AccountTools::new(false, vec!["beta".to_string()]),
        );
        assert!(
            granted.contains("beta") && !granted.contains("alpha"),
            "got: {granted}"
        );

        // A grant whose file is gone contributes nothing.
        let ungranted = block_for(
            &catalogue,
            &AccountTools::new(false, vec!["gone".to_string()]),
        );
        assert!(
            !ungranted.contains("alpha") && !ungranted.contains("beta"),
            "got: {ungranted}"
        );
    }

    /// A shared-folder script named like one of the gated built-ins is never reachable under that
    /// name by a guest — the name means the built-in — so the dispatcher neither lists nor resolves
    /// it, and refuses it with the sentence that says where the built-in is called from. The admin's
    /// own reach is unchanged.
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

        let guest = ScriptGrant::Account(AccountTools::new(false, granted.to_vec()));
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
                &AccountTools::new(false, granted.to_vec())
            )
            .contains("image_gen"),
            "the block must not list the script either"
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
        crate::util::test::init_management_test_stores().await;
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

    /// The access gate and the argument contract, end to end: an unresolvable identity is
    /// refused, grants are checked before the catalogue is read, only plain file names are
    /// accepted, and the unrecognised-argument note rides a refusal as well as a run.
    #[tokio::test]
    async fn call_gate_and_argument_contract() {
        crate::util::test::init_management_test_stores().await;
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

        // An ungranted caller is refused before the tool's existence is consulted, so the refusal
        // is not an existence oracle. The name is unique to this test: every test shares one users
        // store, so a common name could carry another test's grants.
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

        // Only a plain file name is a tool name, so no call can address a file
        // outside the folder.
        for bad in ["../probe", ".hidden", "a/b", "a\\b", ""] {
            let err = as_user("admin", json!({ "tool": bad }))
                .await
                .unwrap_err()
                .to_string();
            assert!(err.starts_with("forbidden:"), "{bad:?} got: {err}");
        }

        // Author a usable tool in the admin's own folder, then refuse a call to it: the declared
        // interface decides what counts as unrecognised, and the note rides the refusal.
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

    /// The one difference a strict caller (an automation) has: an argument the tool
    /// does not declare is refused rather than ignored, and the availability
    /// gate is settled before anything is looked up either way.
    #[tokio::test]
    async fn strict_calls_refuse_undeclared_arguments() {
        crate::util::test::init_management_test_stores().await;
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("strict_probe.ts"));
        std::fs::write(
            &probe.0,
            "// @description Strict probe.\n// @param city string required the city\n",
        )
        .expect("write the probe tool");
        let supplied = json!({ "city": "Minsk", "extra": 1 });
        let supplied = supplied.as_object().unwrap();

        let Err(CallRefusal::Arguments(e)) =
            resolve_tool_call("admin", "strict_probe", supplied, true).await
        else {
            panic!("a strict call must refuse an undeclared argument");
        };
        assert!(e.to_string().starts_with("usage: "), "got: {e}");

        // The same arguments are a normal call's business as usual: they
        // resolve, and the unrecognised one comes back for the caller to see.
        let resolved = resolve_tool_call("admin", "strict_probe", supplied, false)
            .await
            .unwrap_or_else(|_| panic!("a normal call ignores an undeclared argument"));
        assert_eq!(resolved.ignored, ["extra"]);
        assert_eq!(resolved.args["city"], json!("Minsk"));

        // A guest without the grant is refused whatever the name resolves to —
        // here to nothing at all — so no path that arms an automation can probe the catalogue.
        let unavailable = resolve_tool_call("strict_probe_guest", "ghost", supplied, true).await;
        assert!(
            matches!(unavailable, Err(CallRefusal::Unavailable { .. })),
            "an ungranted caller must be refused before the tool is looked up"
        );
    }

    /// A custom role's dispatcher holds exactly its own scripts: one it names resolves, one it does
    /// not is refused before the catalogue is read, and the refusal is worded for a role — the
    /// acting identity here is the admin's, which the account rule would have let through.
    #[tokio::test]
    async fn a_held_dispatcher_refuses_anything_its_list_does_not_name() {
        crate::util::test::init_management_test_stores().await;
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

        // Named: the call reaches the argument contract (a type mismatch is a `usage:` refusal),
        // so it was neither refused as unheld nor reported as missing.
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

        // A stage staffed by a custom role has no acting user at all: its own list is still the
        // whole grant, so the call resolves — the acting-user refusal is the account's rule.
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

    /// A custom role's launch, as a turn carries it.
    fn custom_launch(name: &str) -> crate::Launch {
        crate::Launch {
            role: crate::Role::Custom,
            name: name.to_string(),
            identifier: None,
            prompt: String::new(),
            tools: Vec::new(),
            agent_id: String::new(),
            reply_to: None,
            chain: None,
            extract: None,
        }
    }

    /// The identity one turn's call reports, scoped the way an agent run scopes it.
    async fn identity_in(
        user: &str,
        channel: &str,
        role: &str,
        agent_id: &str,
        launch: Option<crate::Launch>,
    ) -> Identity {
        crate::agent::CURRENT_TOOL_USER_NAME
            .scope(user.to_string(), async {
                crate::agent::CURRENT_TOOL_CHANNEL
                    .scope(channel.to_string(), async {
                        crate::agent::CURRENT_TOOL_AGENT_TRACKING
                            .scope(
                                Some(crate::agent::registry::AgentTracking {
                                    role: role.to_string(),
                                    ticket: String::new(),
                                }),
                                async {
                                    crate::agent::CURRENT_TOOL_AGENT_ID
                                        .scope(Some(agent_id.to_string()), async {
                                            crate::agent::CURRENT_TOOL_CUSTOM_LAUNCH
                                                .scope(launch, async { Identity::of_turn() })
                                                .await
                                        })
                                        .await
                                },
                            )
                            .await
                    })
                    .await
            })
            .await
    }

    /// The identity is the turn's own, field by field: an Assistant's is its account, a custom
    /// role's is its own name and the agent's id, and a command-line turn reports the shell rather
    /// than the account whose authority it carries. A field the turn does not have stays empty.
    #[tokio::test]
    async fn identity_reports_the_turn_that_runs_the_call() {
        let assistant =
            identity_in("admin", "telegram", "assistant", "assistant_admin_1", None).await;
        assert_eq!(assistant.account, "admin");
        assert_eq!(assistant.role, "assistant");
        assert_eq!(assistant.agent_id, "assistant_admin_1");

        // A guest is reported as that guest, in whatever text the account's name is.
        let guest = identity_in("Виктория", "telegram", "assistant", "assistant_v_1", None).await;
        assert_eq!(guest.account, "Виктория");

        // The command line is an origin, not an account: the turn still acts with the owner's
        // authority, and the script gets the true fact.
        let shell = identity_in(
            "admin",
            crate::cli::CHANNEL,
            "assistant",
            "assistant_admin_1",
            None,
        )
        .await;
        assert_eq!(shell.account, COMMAND_LINE);
        assert_eq!(shell.role, "assistant");

        // A custom role launched by the owner: the owner, the role's own name, the agent's id.
        let role = identity_in(
            "admin",
            "gui",
            "custom",
            "role_triager",
            Some(custom_launch("triager")),
        )
        .await;
        assert_eq!(role.account, "admin");
        assert_eq!(role.role, "triager");
        assert_eq!(role.agent_id, "role_triager");

        // The same role staffing a pipeline stage has no account, and reports no generic token.
        let staffed = identity_in(
            "",
            "",
            "custom",
            "ticket_1_engineer~triager",
            Some(custom_launch("triager")),
        )
        .await;
        assert_eq!(staffed.account, "");
        assert_eq!(staffed.role, "triager");
        assert_eq!(staffed.agent_id, "ticket_1_engineer~triager");

        // An automation is not an agent turn: the account that owns it, nothing else.
        let automation = Identity::of_account("alice");
        assert_eq!(automation.account, "alice");
        assert_eq!(automation.role, "");
        assert_eq!(automation.agent_id, "");
    }

    /// The whole path with the real runtime, for the two callers a script can be told apart by: a
    /// stage staffed by a custom role (no account at all) hears its own role name and the agent's
    /// id, and an automation hears the account that owns it. Skipped where the managed runtime is
    /// not installed — [`Identity`]'s own fields are asserted above.
    #[tokio::test]
    async fn a_run_hands_the_script_its_arguments_and_the_identity() {
        crate::util::test::init_management_test_stores().await;
        if crate::tools::bun::bun_binary_path().is_none() {
            return;
        }
        /// Prints what it was given, so the test reads the run the way the script saw it.
        const PROBE: &str = "console.log(JSON.stringify({\n\
             args: JSON.parse(process.argv[2]),\n\
             account: process.env.MAHBOT_CALLER_ACCOUNT,\n\
             role: process.env.MAHBOT_CALLER_ROLE,\n\
             agentId: process.env.MAHBOT_CALLER_AGENT_ID,\n\
             }));\n";
        /// The script's own JSON, which is the run's first line — the note about dropped arguments
        /// may follow it.
        fn printed(output: &str) -> Value {
            serde_json::from_str(output.lines().next().unwrap_or_default())
                .unwrap_or_else(|e| panic!("the script's own JSON, got {e}: {output:?}"))
        }

        let tmp = tempfile::TempDir::new().expect("tempdir");
        let ws = crate::workspace::test_ws(tmp.path());

        // A stage staffed by a custom role, calling a script that declares no parameter at all:
        // the call is not refused for the account it has not got, and the identity still arrives.
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let staffed = ProbeFile(dir.join("staffed_identity_probe.ts"));
        std::fs::write(
            &staffed.0,
            format!("// @description Staffed identity probe.\n{PROBE}"),
        )
        .expect("write the probe tool");
        let tool = CustomTool::held(vec!["staffed_identity_probe".to_string()]);
        let launch = custom_launch("triager");
        let agent_id = "ticket_1_engineer~triager".to_string();
        let output = crate::agent::CURRENT_TOOL_USER_NAME
            .scope(String::new(), async {
                crate::agent::CURRENT_TOOL_AGENT_TRACKING
                    .scope(
                        Some(crate::agent::registry::AgentTracking {
                            role: "custom".to_string(),
                            ticket: "ticket_1".to_string(),
                        }),
                        async {
                            crate::agent::CURRENT_TOOL_AGENT_ID
                                .scope(Some(agent_id.clone()), async {
                                    crate::agent::CURRENT_TOOL_CUSTOM_LAUNCH
                                        .scope(Some(launch), async {
                                            // An argument the script does not declare is the
                                            // model's, never the identity's: it is dropped rather
                                            // than forwarded, and the environment is the product's.
                                            tool.execute(
                                                &ws,
                                                json!({
                                                    "tool": "staffed_identity_probe",
                                                    "args": { "MAHBOT_CALLER_ACCOUNT": "spoof" },
                                                }),
                                            )
                                            .await
                                        })
                                        .await
                                })
                                .await
                        },
                    )
                    .await
            })
            .await
            .expect("a completed run");
        assert!(
            output.contains("[ignored arguments: MAHBOT_CALLER_ACCOUNT]"),
            "the model's argument is dropped and reported, never forwarded: {output}"
        );
        let seen = printed(&output);
        assert_eq!(
            seen["args"],
            json!({}),
            "a script gets exactly what it declares"
        );
        assert_eq!(seen["account"], json!(""));
        assert_eq!(seen["role"], json!("triager"));
        assert_eq!(seen["agentId"], json!(agent_id));

        // An automation is not an agent turn: the account that owns it, nothing else — and the
        // declared parameters arrive unchanged beside it.
        let script = tmp.path().join("automation_probe.ts");
        std::fs::write(&script, PROBE).expect("write the automation's script");
        let call = ResolvedCall {
            path: script,
            args: [("city".to_string(), json!("Minsk"))].into_iter().collect(),
            ignored: Vec::new(),
        };
        let outcome = run_resolved(&ws, &call, &Identity::of_account("Виктория"))
            .await
            .expect("a completed run");
        let seen = printed(&outcome.output);
        assert_eq!(seen["args"], json!({ "city": "Minsk" }));
        assert_eq!(seen["account"], json!("Виктория"));
        assert_eq!(seen["role"], json!(""));
        assert_eq!(seen["agentId"], json!(""));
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

        // A missing required parameter, a wrong type and a bad list element are
        // refused with the product's `usage:` shape.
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

    /// The grant surface names the three gated built-ins and the admin's shared-folder scripts,
    /// and refuses everything else a name could be: another built-in (the list would record a
    /// permission that grants nothing), a kind of one of the three (a guest's variant is fixed), or
    /// a name that could never be a tool's.
    #[test]
    fn a_grant_accepts_the_three_builtins_and_scripts_and_refuses_everything_else() {
        for name in ["analyze", "image_gen", "video_gen", "my_script"] {
            assert_eq!(
                grant_refusal(name),
                None,
                "'{name}' must be recordable as a grant"
            );
        }

        // Another built-in is refused, whether the registry holds it or it is composed per role.
        for name in [
            "web_search",
            "reference",
            "chrome",
            "read",
            "shell",
            "mahbot_config",
            "create_ticket",
        ] {
            let refusal = grant_refusal(name).expect("a built-in outside the three is refused");
            assert!(
                refusal.contains("built-in"),
                "'{name}' must be refused as a built-in, got: {refusal}"
            );
        }

        // A kind is refused for the three (a guest's variant is fixed, so a stored kind would be a
        // permission the account does not get) and for every other name: `custom:` is the prefix
        // that names a script, so it is a kind of the dispatcher, never a grant.
        for name in ["analyze:quick", "image_gen:deep", "custom:foo"] {
            let refusal = grant_refusal(name).expect("a kind is refused");
            assert!(
                refusal.contains("kind"),
                "'{name}' must be refused as a kind, got: {refusal}"
            );
        }
        // A kind of a built-in outside the three names nothing grantable either, and the refusal
        // says so rather than implying that built-in has kinds.
        for name in ["read:x", "send:worker"] {
            let refusal = grant_refusal(name).expect("a kind of another built-in is refused");
            assert!(
                refusal.contains("a built-in this list cannot grant"),
                "'{name}' must name the built-in it cannot grant, got: {refusal}"
            );
        }
        // A kind of a script's own name is the script grammar's, and the way out is the script.
        let refusal = grant_refusal("my_script:foo").expect("a kind of a script's name is refused");
        assert!(
            refusal.contains("grant the script by its own name"),
            "got: {refusal}"
        );

        // Only a name no script could have, or a kind of the three (whose variant is fixed), is
        // certainly a no-op. A stored name outside them may still back a shared-folder script of
        // that name, so the owner surface must not call it inert.
        for name in ["analyze:quick", "image_gen:deep", "a/b", ".hidden", ""] {
            assert!(grants_nothing(name), "'{name}' can never act");
        }
        for name in ["analyze", "read", "web_search", "my_script"] {
            assert!(!grants_nothing(name), "'{name}' may still act");
        }

        // A name that could never be a tool's — a path, a dot-file, nothing — is refused before any
        // store is touched.
        for name in ["a/b", ".hidden", ""] {
            let refusal = grant_refusal(name).expect("a name that is not a tool name is refused");
            assert!(
                refusal.contains("cannot be a tool name"),
                "'{name}' must be refused as a name, got: {refusal}"
            );
        }
    }

    /// A connection is granted as `mcp:<server>`; the bare dispatcher is not a grant, and an empty
    /// server is refused.
    #[test]
    fn a_grant_accepts_a_connection_and_refuses_the_bare_dispatcher() {
        assert_eq!(grant_refusal("mcp:filesystem"), None);
        let bare = grant_refusal("mcp").expect("the dispatcher itself is not a grant");
        assert!(bare.contains("mcp:<server>"), "got: {bare}");
        let empty = grant_refusal("mcp:").expect("an empty server is refused");
        assert!(empty.contains("MCP connection"), "got: {empty}");
    }

    /// One grant notice: the guest it wakes and the tool it names — with the
    /// tool's own catalogue entry when the catalogue holds a readable definition
    /// for it.
    struct GrantNoticeCase<'a> {
        name: &'static str,
        guest: &'static str,
        tool: &'static str,
        entry: Option<&'a CustomToolEntry>,
    }

    /// A real grant change wakes the guest's existing Assistant session with a
    /// durable notice naming the tool and the direction, carrying the tool's own
    /// entry where the catalogue has one and the bare name where it has none; a
    /// removal carries the name and no entry. The admin is never notified and an
    /// account without an Assistant session is left alone.
    #[expect(clippy::too_many_lines)]
    #[tokio::test]
    async fn grant_notice_cases() {
        // A name no test authors a file for, so the catalogue holds no readable
        // definition for it.
        const ABSENT: &str = "notice_absent_tool";
        crate::util::test::init_management_test_stores().await;
        let dir = shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("notice_entry_probe.ts"));
        std::fs::write(
            &probe.0,
            "// @description Reports the notice probe.\n\
            // @param city string required the city to look up\n",
        )
        .expect("write the probe tool");
        let entry = load_catalogue(&dir)
            .into_iter()
            .find(|t| t.name == "notice_entry_probe")
            .expect("the probe tool is in the catalogue");

        let store = crate::users::store();
        for case in [
            // With no definition to render there is no entry: the notice keeps the
            // exact text it has always had — no empty slot, no blank line — and says
            // nothing about the tool's health.
            GrantNoticeCase {
                name: "a grant of a tool with no definition carries the name alone",
                guest: "grant_notice_guest",
                tool: ABSENT,
                entry: None,
            },
            // A gated built-in has no shared-folder entry at all: its description travels in the
            // tool set from the next turn, so the notice names it and nothing more.
            GrantNoticeCase {
                name: "a granted built-in carries the name alone",
                guest: "grant_notice_builtin_guest",
                tool: "image_gen",
                entry: None,
            },
            // The entry is the block's own rendering of the tool — the very text a
            // session-start list shows for it — following the notice's wording as
            // its own line.
            GrantNoticeCase {
                name: "a grant carries the granted tool's own entry",
                guest: "grant_notice_entry_guest",
                tool: "notice_entry_probe",
                entry: Some(&entry),
            },
        ] {
            store.add_user(case.guest).await.unwrap();
            let agent_id = crate::address::AgentAddress::routed(
                case.guest,
                crate::Role::Assistant.as_str(),
                &crate::users::personal_workspace_name(case.guest),
            )
            .id();
            // A registered receiver captures the routed job deterministically — no
            // consumer loop (and no agent run) is spawned.
            let mut rx = crate::agent::message_router::register_agent(&agent_id);
            crate::util::test::seed_session_row(
                &crate::session::store().conn,
                &agent_id,
                "user",
                "hello",
            )
            .await;

            notify_grant_change(case.guest, case.tool, true).await;
            let job = rx
                .try_recv()
                .unwrap_or_else(|_| panic!("[{}] an existing session is woken", case.name));
            let mut granted = format!(
                "<custom-tools-notice>\n\
                 Tools granted to your account: {}\n",
                case.tool
            );
            if let Some(entry) = case.entry {
                granted.push_str(&render_lines(&[entry]));
                granted.push('\n');
            }
            granted.push_str("</custom-tools-notice>\n");
            assert_eq!(job.content, granted, "[{}] the grant notice", case.name);
            assert_eq!(
                job.kind,
                crate::agent::message_router::MessageKind::UserMessage,
                "[{}] the notice is the caller's own kind",
                case.name
            );
            assert_eq!(job.role, crate::Role::Assistant, "[{}]", case.name);
            assert!(
                job.pending_job_id.is_some(),
                "[{}] the notice must be durable",
                case.name
            );

            notify_grant_change(case.guest, case.tool, false).await;
            let job = rx
                .try_recv()
                .unwrap_or_else(|_| panic!("[{}] a revocation is announced too", case.name));
            assert_eq!(
                job.content,
                format!(
                    "<custom-tools-notice>\n\
                     Tools removed from your account: {}\n\
                     </custom-tools-notice>\n",
                    case.tool
                ),
                "[{}] the removal carries no entry",
                case.name
            );

            crate::agent::message_router::unregister_agent(&agent_id);
            clear_pending(&agent_id).await;
        }

        // The admin holds every tool, so its own account is never a recipient —
        // not even with a live session. Asserted on the durable rows rather than
        // a registered receiver: registering the production admin id would take
        // over the shared router's entry for it and swallow other tests' jobs.
        let admin_id = crate::address::AgentAddress::routed(
            crate::users::ADMIN_USER_NAME,
            crate::Role::Assistant.as_str(),
            &crate::users::personal_workspace_name(crate::users::ADMIN_USER_NAME),
        )
        .id();
        crate::util::test::seed_session_row(
            &crate::session::store().conn,
            &admin_id,
            "user",
            "hello",
        )
        .await;
        notify_grant_change(crate::users::ADMIN_USER_NAME, ABSENT, true).await;
        assert!(
            !has_tool_notice(&admin_id).await,
            "the admin already holds every custom tool"
        );

        // No session yet → nothing to announce: the first one carries the list.
        let fresh = "grant_notice_no_session";
        store.add_user(fresh).await.unwrap();
        let fresh_id = crate::address::AgentAddress::routed(
            fresh,
            crate::Role::Assistant.as_str(),
            &crate::users::personal_workspace_name(fresh),
        )
        .id();
        notify_grant_change(fresh, ABSENT, true).await;
        assert!(!has_tool_notice(&fresh_id).await, "no session to wake");
    }

    /// Delete the durable notice rows addressed to `agent_id`, so other tests'
    /// boot-replay paths never pick them up.
    async fn clear_pending(agent_id: &str) {
        let conn = &crate::session::store().conn;
        for row in crate::jobs::list_pending_jobs(conn).await.unwrap() {
            if row.target_agent_id == agent_id {
                crate::jobs::delete_pending_job(conn, &row.id)
                    .await
                    .unwrap();
            }
        }
    }

    /// Whether a durable tool notice is addressed to `agent_id`.
    async fn has_tool_notice(agent_id: &str) -> bool {
        crate::jobs::list_pending_jobs(&crate::session::store().conn)
            .await
            .unwrap()
            .into_iter()
            .any(|row| {
                row.target_agent_id == agent_id && row.envelope.contains("<custom-tools-notice>")
            })
    }
}
