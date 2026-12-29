//! Tool grants: the shared grammar of `custom_roles.tools` and `users.granted_tools`, and the
//! dispatch tools' kind vocabulary.
//!
//! One entry is `"tool"` (with its narrowest kind), `"tool:kind1,kind2"`, `"custom:<script>"` — one
//! script from the admin's `shared` folder, the only way an account or custom role holds the
//! `custom` dispatcher — or `"mcp:<server>"`, one MCP connection, the only way an account or custom
//! role holds `mcp`. [`Holder`] says whose grant list an entry belongs to. [`kinds_of`] is the
//! single source of each dispatch tool's offered kind vocabulary, so a kind can never be
//! advertised by a tool without it; its private accepted vocabulary adds the legacy spellings a
//! stored grant may still name. The catalog a role may be given is decided elsewhere
//! ([`crate::Role::custom_role_tool_catalog`]); this module owns the grammar and the vocabulary
//! only.

use anyhow::Result;

use crate::tools::agents::AgentsKind;
use crate::tools::custom::is_tool_name;

/// Names one custom script rather than a tool.
const SCRIPT_PREFIX: &str = "custom:";

/// Names one MCP connection rather than a tool.
const CONNECTION_PREFIX: &str = "mcp:";

/// One stored entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Grant {
    /// `"tool"` or `"tool:kind1,kind2"`.
    Tool { tool: String, kinds: Vec<String> },
    /// `"custom:<script>"`.
    Script { name: String },
    /// `"mcp:<server>"`.
    Connection { server: String },
}

impl Grant {
    /// The tool named; `None` for a script or a connection.
    #[must_use]
    pub(crate) fn tool(&self) -> Option<&str> {
        match self {
            Self::Tool { tool, .. } => Some(tool),
            Self::Script { .. } | Self::Connection { .. } => None,
        }
    }

    /// The script named; `None` for a tool or a connection.
    #[must_use]
    pub(crate) fn script(&self) -> Option<&str> {
        match self {
            Self::Script { name } => Some(name),
            Self::Tool { .. } | Self::Connection { .. } => None,
        }
    }

    /// The connection named; `None` for a tool or a script.
    #[must_use]
    pub(crate) fn connection(&self) -> Option<&str> {
        match self {
            Self::Connection { server } => Some(server),
            Self::Tool { .. } | Self::Script { .. } => None,
        }
    }

    /// Whether the two entries name the same thing: a tool by name, a script by name, a connection
    /// by server.
    #[must_use]
    pub(crate) fn names_the_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tool { tool: a, .. }, Self::Tool { tool: b, .. })
            | (Self::Script { name: a }, Self::Script { name: b })
            | (Self::Connection { server: a }, Self::Connection { server: b }) => a == b,
            _ => false,
        }
    }
}

/// Whether a raw entry names a script rather than a tool.
#[must_use]
pub(crate) fn is_script_entry(entry: &str) -> bool {
    entry.starts_with(SCRIPT_PREFIX)
}

/// The script a raw entry names, or `None` when it names a tool.
#[must_use]
pub(crate) fn script_of(entry: &str) -> Option<&str> {
    entry.strip_prefix(SCRIPT_PREFIX)
}

/// The entry that names one script.
#[must_use]
pub(crate) fn script_entry(name: &str) -> String {
    format!("{SCRIPT_PREFIX}{name}")
}

/// The connection a raw entry names, or `None` when it names something else.
#[must_use]
pub(crate) fn connection_of(entry: &str) -> Option<&str> {
    entry.strip_prefix(CONNECTION_PREFIX)
}

/// The entry that names one connection.
#[must_use]
pub(crate) fn connection_entry(server: &str) -> String {
    format!("{CONNECTION_PREFIX}{server}")
}

/// The connections a stored list names, in stored order, dropping entries the grammar refuses.
#[must_use]
pub(crate) fn connections_of(holder: Holder, entries: &[String]) -> Vec<String> {
    parse_lossy(holder, entries)
        .iter()
        .filter_map(|grant| grant.connection().map(str::to_string))
        .collect()
}

/// The scripts a stored list names, in stored order, dropping refused entries.
#[must_use]
pub(crate) fn scripts_of(holder: Holder, entries: &[String]) -> Vec<String> {
    parse_lossy(holder, entries)
        .iter()
        .filter_map(|grant| grant.script().map(str::to_string))
        .collect()
}

/// Whose grant list an entry belongs to: a custom role's record or an account's grant list. The
/// grammar and the entries are shared; only the built-in tools and the `agents` kind vocabulary
/// differ between holders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Holder {
    /// A custom role's record (`custom_roles.tools`).
    Role,
    /// An account's grant list (`users.granted_tools`).
    Account,
}

/// The spellings `holder`'s stored grant for `tool` may name, legacy ones included, in interface
/// order — `None` when the tool takes no kinds for that holder.
fn accepted_kinds_of(holder: Holder, tool: &str) -> Option<Vec<String>> {
    match (holder, tool) {
        (Holder::Role, "agents") => Some(
            AgentsKind::accepted_spellings()
                .into_iter()
                .map(str::to_string)
                .collect(),
        ),
        (Holder::Role, "automations") => Some(
            crate::tools::automations::ACTIONS
                .into_iter()
                .map(str::to_string)
                .collect(),
        ),
        (Holder::Account, "agents") => Some(AgentsKind::account_accepted_spellings()),
        _ => None,
    }
}

/// The kinds `holder` may newly grant for `tool`, in interface order — the vocabulary the editor
/// offers; an account's parameterized `send:role:<name>` pattern is filtered out, leaving its
/// static kinds.
#[must_use]
pub(crate) fn kinds_of(holder: Holder, tool: &str) -> Option<Vec<String>> {
    let accepted = accepted_kinds_of(holder, tool)?;
    let legacy = legacy_kinds_of(holder, tool);
    Some(
        accepted
            .into_iter()
            .filter(|kind| !legacy.contains(&kind.as_str()))
            .filter(|kind| !AgentsKind::is_account_role_pattern(kind))
            .collect(),
    )
}

/// Whether `kind` is accepted for `tool` by `holder`'s grammar.
fn accepted_kind(holder: Holder, tool: &str, kind: &str) -> bool {
    match holder {
        // `tool_takes_kinds` admits only `agents` for an account, whose static kinds and
        // parameterized `send:role:<name>` are the whole vocabulary.
        Holder::Account => AgentsKind::parse_account(kind).is_some(),
        Holder::Role => {
            accepted_kinds_of(holder, tool).is_some_and(|vocab| vocab.iter().any(|v| v == kind))
        }
    }
}

/// Whether `tool` takes kinds at all for `holder`.
fn tool_takes_kinds(holder: Holder, tool: &str) -> bool {
    accepted_kinds_of(holder, tool).is_some()
}

/// The spellings a stored grant may still name that the tool no longer offers.
fn legacy_kinds_of(holder: Holder, tool: &str) -> Vec<&'static str> {
    match (holder, tool) {
        (Holder::Role, "agents") => AgentsKind::legacy_spellings(),
        _ => Vec::new(),
    }
}

/// The tool name of a raw entry — everything before the first `:`. A script entry
/// ([`is_script_entry`]) names a script instead, whose name is [`script_of`]. A raw
/// `custom:<script>` is harmless when a caller does not check first: `custom` is the dispatcher's
/// own name, so refusal rejects the entry as a kind.
#[must_use]
pub(crate) fn tool_name(entry: &str) -> &str {
    entry.split(':').next().unwrap_or(entry)
}

fn canonical_kinds(holder: Holder, tool: &str, kinds: &mut [String]) {
    match holder {
        Holder::Role => {
            if let Some(vocab) = accepted_kinds_of(holder, tool) {
                kinds
                    .sort_by_key(|kind| vocab.iter().position(|v| v == kind).unwrap_or(usize::MAX));
            }
        }
        Holder::Account => {
            kinds.sort_by_cached_key(|kind| crate::tools::agents::account_kind_order(kind));
        }
    }
}

/// One entry per tool, in stored order, kinds in interface order; a name twice is refused.
pub(crate) fn parse(holder: Holder, entries: &[String]) -> Result<Vec<Grant>> {
    let mut out: Vec<Grant> = Vec::with_capacity(entries.len());
    for entry in entries {
        let grant = parse_entry(holder, entry)?;
        anyhow::ensure!(
            !out.iter().any(|held| held.names_the_same(&grant)),
            "'{entry}' is named twice"
        );
        out.push(grant);
    }
    Ok(out)
}

/// Parse, dropping the entries the grammar refuses and any repeat.
pub(crate) fn parse_lossy(holder: Holder, entries: &[String]) -> Vec<Grant> {
    let mut out: Vec<Grant> = Vec::with_capacity(entries.len());
    for entry in entries {
        let Ok(grant) = parse_entry(holder, entry) else {
            continue;
        };
        if !out.iter().any(|held| held.names_the_same(&grant)) {
            out.push(grant);
        }
    }
    out
}

/// A script entry, a connection entry, or a tool entry with kinds split on `,`.
fn parse_entry(holder: Holder, entry: &str) -> Result<Grant> {
    if let Some(name) = script_of(entry) {
        anyhow::ensure!(
            is_tool_name(name),
            "'{entry}' does not name a script — hint: a script's name is its file name without the \
             extension"
        );
        return Ok(Grant::Script {
            name: name.to_string(),
        });
    }
    if let Some(server) = connection_of(entry) {
        // The name grammar `mahbot mcp add` enforces.
        crate::tools::mcp::validate_name(server).map_err(|error| {
            anyhow::anyhow!("'{entry}' does not name an MCP connection: {error}")
        })?;
        return Ok(Grant::Connection {
            server: server.to_string(),
        });
    }
    let tool = tool_name(entry);
    let mut kinds: Vec<String> = match entry.split_once(':') {
        None => Vec::new(),
        Some((_, raw)) => {
            anyhow::ensure!(
                tool_takes_kinds(holder, tool),
                "tool '{tool}' takes no kinds, but '{entry}' names some"
            );
            let mut kinds: Vec<String> = Vec::new();
            for kind in raw.split(',') {
                let kind = kind.trim();
                if !accepted_kind(holder, tool, kind) {
                    let accepted = accepted_kinds_of(holder, tool).unwrap_or_default();
                    anyhow::bail!(
                        "unknown kind '{kind}' for tool '{tool}' — accepted kinds: {}",
                        accepted.join(", ")
                    );
                }
                anyhow::ensure!(
                    !kinds.iter().any(|k| k == kind),
                    "kind '{kind}' is named twice for tool '{tool}'"
                );
                kinds.push(kind.to_string());
            }
            kinds
        }
    };
    canonical_kinds(holder, tool, &mut kinds);
    Ok(Grant::Tool {
        tool: tool.to_string(),
        kinds,
    })
}

#[must_use]
pub(crate) fn held_kinds(holder: Holder, grant: &Grant) -> Vec<String> {
    let Grant::Tool { tool, kinds } = grant else {
        return Vec::new();
    };
    if !kinds.is_empty() {
        return kinds.clone();
    }
    match holder {
        // A bare account `agents` grant keeps its old meaning: the read-only listing alone.
        Holder::Account if tool == crate::tools::agents::NAME => {
            vec![crate::tools::agents::ACCOUNT_BARE_KIND.to_string()]
        }
        Holder::Account => Vec::new(),
        Holder::Role => kinds_of(holder, tool)
            .and_then(|vocab| vocab.first().cloned())
            .into_iter()
            .collect(),
    }
}

/// The kinds a bare entry for `tool` stands for on `holder`.
fn default_held_kinds(holder: Holder, tool: &str) -> Vec<String> {
    held_kinds(
        holder,
        &Grant::Tool {
            tool: tool.to_string(),
            kinds: Vec::new(),
        },
    )
}

/// One entry's effect on a grant list: adding a kind unions it into an existing same-tool grant, and
/// revoking a kind takes just that kind out; a bare tool entry grants or revokes the whole tool.
pub(crate) fn apply_entry(
    holder: Holder,
    entries: &[String],
    entry: &str,
    granted: bool,
) -> Result<Vec<String>> {
    let parsed = match parse_entry(holder, entry) {
        Ok(parsed) => parsed,
        // A stored entry the current grammar refuses is still removable by its exact spelling,
        // so an inert entry the owner-facing list flags can be cleaned up.
        Err(_) if !granted => {
            let mut out = entries.to_vec();
            out.retain(|held| held != entry);
            return Ok(out);
        }
        Err(error) => return Err(error),
    };
    let Grant::Tool { tool, kinds } = parsed else {
        let mut out = entries.to_vec();
        if granted {
            if !out.iter().any(|held| held == entry) {
                out.push(entry.to_string());
            }
        } else {
            out.retain(|held| held != entry);
        }
        return Ok(out);
    };
    if kinds.is_empty() {
        if !granted {
            return Ok(rewrite_tool_entries(
                holder,
                entries,
                &tool,
                None,
                |_, _| None,
            ));
        }
        let defaults = default_held_kinds(holder, &tool);
        let fresh = tool.clone();
        return Ok(merge_tool_entry(
            holder,
            entries,
            &tool,
            &defaults,
            &[],
            Some(fresh),
        ));
    }
    let (add, remove): (&[String], &[String]) = if granted {
        (&kinds, &[])
    } else {
        (&[], &kinds)
    };
    let fresh = granted.then(|| tool_entry(&tool, &kinds));
    Ok(merge_tool_entry(holder, entries, &tool, add, remove, fresh))
}

/// Rewrite every stored entry naming `tool` through `rewrite`, which answers the entry's
/// replacement or `None` to drop it; an entry for another tool, and one the grammar refuses, is
/// carried through untouched. `fresh` is appended when no entry names `tool`.
fn rewrite_tool_entries(
    holder: Holder,
    entries: &[String],
    tool: &str,
    fresh: Option<String>,
    rewrite: impl Fn(&Grant, &str) -> Option<String>,
) -> Vec<String> {
    let mut out = Vec::with_capacity(entries.len() + 1);
    let mut found = false;
    for held in entries {
        let Ok(grant) = parse_entry(holder, held) else {
            out.push(held.clone());
            continue;
        };
        if grant.tool() != Some(tool) {
            out.push(held.clone());
            continue;
        }
        found = true;
        if let Some(replacement) = rewrite(&grant, held) {
            out.push(replacement);
        }
    }
    if !found && let Some(fresh) = fresh {
        out.push(fresh);
    }
    out
}

/// Merge `add` and `remove` into every stored entry naming `tool`, canonicalising an entry whose
/// kinds changed and dropping one left with none; `fresh` is appended when no entry names `tool`.
fn merge_tool_entry(
    holder: Holder,
    entries: &[String],
    tool: &str,
    add: &[String],
    remove: &[String],
    fresh: Option<String>,
) -> Vec<String> {
    rewrite_tool_entries(holder, entries, tool, fresh, |grant, held| {
        let original = held_kinds(holder, grant);
        let mut merged = original.clone();
        for kind in add {
            if !merged.contains(kind) {
                merged.push(kind.clone());
            }
        }
        merged.retain(|kind| !remove.contains(kind));
        if merged == original {
            Some(held.to_string())
        } else if !merged.is_empty() {
            canonical_kinds(holder, tool, &mut merged);
            Some(tool_entry(tool, &merged))
        } else {
            None
        }
    })
}

/// The entries as a display shows them.
#[must_use]
pub(crate) fn describe_all(holder: Holder, entries: &[String]) -> Vec<String> {
    parse_lossy(holder, entries)
        .iter()
        .map(|grant| describe(holder, grant))
        .collect()
}

fn describe(holder: Holder, grant: &Grant) -> String {
    match grant {
        Grant::Script { name } => script_entry(name),
        Grant::Connection { server } => connection_entry(server),
        Grant::Tool { tool, .. } => {
            let kinds = held_kinds(holder, grant);
            if kinds.is_empty() {
                tool.clone()
            } else {
                tool_entry(tool, &kinds)
            }
        }
    }
}

#[must_use]
pub(crate) fn toggle(holder: Holder, entries: &[String], tool: &str, kind: &str) -> Vec<String> {
    // Nothing to flip on a tool with no kinds, nor on a kind it does not name.
    let Some(vocab) = kinds_of(holder, tool) else {
        return entries.to_vec();
    };
    if !vocab.iter().any(|offered| offered == kind) {
        return entries.to_vec();
    }
    // A legacy spelling is a no-op the picker offers no checkbox for: rewriting the entry drops
    // it, so unchecking the last offered kind removes the tool.
    let legacy = legacy_kinds_of(holder, tool);
    rewrite_tool_entries(
        holder,
        entries,
        tool,
        Some(tool_entry(tool, &[kind.to_string()])),
        |grant, _held| {
            let mut kinds: Vec<String> = held_kinds(holder, grant)
                .into_iter()
                .filter(|held| !legacy.contains(&held.as_str()))
                .collect();
            match kinds.iter().position(|k| k == kind) {
                Some(at) => {
                    kinds.remove(at);
                }
                None => kinds.push(kind.to_string()),
            }
            canonical_kinds(holder, tool, &mut kinds);
            (!kinds.is_empty()).then(|| tool_entry(tool, &kinds))
        },
    )
}

/// Refuse `server` unless it names a configured MCP connection.
async fn ensure_connection(server: &str) -> Result<()> {
    crate::tools::mcp::validate_name(server)?;
    crate::mcp::store::store().require(server).await?;
    Ok(())
}

/// The refusal for revoking an MCP-connection entry whose server is not configured; `None` for
/// any other entry and for a malformed name a revoke still removes by its exact spelling.
pub(crate) async fn connection_revoke_refusal(entry: &str) -> Option<String> {
    let server = connection_of(entry)?;
    crate::tools::mcp::validate_name(server).ok()?;
    crate::mcp::store::store()
        .require(server)
        .await
        .err()
        .map(|error| error.to_string())
}

/// Refuse a parsed grant whose named targets are absent: a script the shared folder does not
/// serve (unless it is listed in `scripts`, the folder's listing when the caller read it), an MCP
/// connection that is not configured, or — for an account — a custom role one of its `agents`
/// kinds assigns that does not exist. The caller checks the grammar and its own tool catalogue.
pub(crate) async fn ensure_targets_exist(
    holder: Holder,
    grant: &Grant,
    scripts: Option<&[String]>,
) -> Result<()> {
    match grant {
        Grant::Script { name } => {
            let held = match scripts {
                Some(scripts) => scripts.iter().any(|script| script == name),
                None => crate::tools::custom::script_names()
                    .await?
                    .iter()
                    .any(|script| script == name),
            };
            let holder = match holder {
                Holder::Role => " to a custom role",
                Holder::Account => " to an account",
            };
            anyhow::ensure!(held, "custom tool '{name}' is not available{holder}");
        }
        Grant::Connection { server } => ensure_connection(server).await?,
        Grant::Tool { tool, .. } => {
            if holder == Holder::Account && tool == crate::tools::agents::NAME {
                for kind in held_kinds(holder, grant) {
                    if let Some(AgentsKind::SendRoleNamed(role)) = AgentsKind::parse_account(&kind)
                    {
                        anyhow::ensure!(
                            crate::custom_role::get(&role).await?.is_some(),
                            "usage: no custom role named `{role}`"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// The refusal for one account grant entry that cannot be recorded: an entry outside the shared
/// grammar or not grantable, or a target it names missing. The account itself is checked by the
/// caller, so a missing account always reports first.
pub(crate) async fn account_entry_problem(entry: &str) -> Option<String> {
    if let Some(refusal) = crate::tools::custom::grant_refusal(entry) {
        return Some(format!("usage: {refusal}"));
    }
    for grant in &parse_lossy(Holder::Account, &[entry.to_string()]) {
        if let Err(error) = ensure_targets_exist(Holder::Account, grant, None).await {
            return Some(error.to_string());
        }
    }
    None
}

/// Grant or revoke one entry on a custom role, keeping the rest, answering whether the role changed.
pub(crate) async fn set_role_grant(role: &str, entry: &str, granted: bool) -> Result<bool> {
    let existing = crate::custom_role::get(role)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no custom role named '{role}'"))?;
    if !granted && let Some(refusal) = connection_revoke_refusal(entry).await {
        anyhow::bail!("{refusal}");
    }
    let tools = apply_entry(Holder::Role, &existing.tools, entry, granted)?;
    let changed = tools != existing.tools;
    if changed {
        crate::custom_role::update(role, None, Some(&tools), None).await?;
    }
    Ok(changed)
}

/// Take `entry` away from every account and custom role, telling each live session.
pub(crate) async fn revoke_everywhere(entry: &str) -> Result<()> {
    for (user, grants) in crate::users::store().list_grants().await? {
        if grants.iter().any(|grant| grant == entry)
            && crate::users::store()
                .update_grant_entry(&user, entry, false)
                .await?
                == crate::users::GrantChange::Changed
        {
            crate::tools::custom::notify_grant_change(&user, entry, false).await;
        }
    }
    for role in crate::custom_role::list().await? {
        if role.tools.iter().any(|tool| tool == entry) {
            set_role_grant(&role.name, entry, false).await?;
        }
    }
    Ok(())
}

/// The entry that names one tool and its kinds; no kinds is the bare tool name.
#[must_use]
fn tool_entry(tool: &str, kinds: &[String]) -> String {
    if kinds.is_empty() {
        tool.to_string()
    } else {
        format!("{tool}:{}", kinds.join(","))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    /// A connection grant names a server, never a tool or a script.
    #[test]
    fn a_connection_entry_names_a_server() {
        assert_eq!(connection_of("mcp:filesystem"), Some("filesystem"));
        assert_eq!(connection_entry("filesystem"), "mcp:filesystem");
        let parsed =
            parse(Holder::Role, &entries(&["mcp:filesystem"])).expect("a connection entry parses");
        assert_eq!(parsed[0].connection(), Some("filesystem"));
        assert_eq!(parsed[0].tool(), None);
        assert_eq!(parsed[0].script(), None);
        assert!(
            parse(Holder::Role, &entries(&["mcp:"])).is_err(),
            "an empty server is refused"
        );
        assert!(
            parse(Holder::Role, &entries(&["mcp:has space"])).is_err(),
            "a connection name follows the grammar `mahbot mcp add` enforces"
        );
        assert!(
            parse(Holder::Role, &entries(&["mcp:.hidden"])).is_err(),
            "a leading dot is refused by that grammar too"
        );
        assert_eq!(
            connections_of(Holder::Role, &entries(&["mcp:a", "mcp:b", "read"])),
            entries(&["a", "b"])
        );
        assert_eq!(
            describe_all(Holder::Role, &entries(&["mcp:filesystem"])),
            entries(&["mcp:filesystem"])
        );
    }

    /// The grammar accepts only [`AgentsKind::accepted_spellings`], which [`AgentsKind::parse`]
    /// reads too, so a kind outside the grant grammar is never parsed into a holder's reach.
    #[test]
    fn a_grant_can_never_name_the_command_lines_own_assistant_or_the_guest_handover() {
        assert!(parse(Holder::Role, &entries(&["agents:send:assistant"])).is_err());
        assert!(parse(Holder::Role, &entries(&["agents:send:guest"])).is_err());
        assert!(parse(Holder::Role, &entries(&["agents:dispatch:assistant"])).is_err());
        assert!(parse(Holder::Role, &entries(&["agents:dispatch:guest"])).is_err());
        assert!(
            parse(
                Holder::Role,
                &entries(&["agents:send:branch,dispatch:assistant"])
            )
            .is_err(),
            "a known kind beside an unknown one does not make the entry valid"
        );
        assert!(
            parse(Holder::Role, &entries(&["agents:send:branch,send:branch"])).is_err(),
            "a kind named twice is refused"
        );
    }

    /// The new send/research vocabulary is grantable and a stored legacy spelling still parses,
    /// mapping to the kind it granted.
    #[test]
    fn the_agents_vocabulary_is_the_new_send_and_research_kinds() {
        assert_eq!(
            kinds_of(Holder::Role, "agents"),
            Some(
                [
                    "research:quick",
                    "research:deep",
                    "research",
                    "send:branch",
                    "send:manager",
                    "send:role",
                    "stop",
                    "result",
                ]
                .map(str::to_string)
                .to_vec()
            )
        );
        for kind in [
            "research:quick",
            "research:deep",
            "research",
            "send:branch",
            "send:manager",
            "send:role",
            "stop",
            "result",
        ] {
            let entry = format!("agents:{kind}");
            assert!(
                parse(Holder::Role, &entries(&[entry.as_str()])).is_ok(),
                "agents:{kind} must parse"
            );
        }
        for legacy in [
            "list",
            "dispatch:worker",
            "dispatch:worker_branch",
            "dispatch:manager",
            "dispatch:role",
            "message",
        ] {
            let entry = format!("agents:{legacy}");
            let grant = parse(Holder::Role, &entries(&[entry.as_str()]))
                .unwrap_or_else(|e| panic!("legacy agents:{legacy} must parse: {e}"));
            assert_eq!(grant[0].tool(), Some("agents"));
        }
        assert!(
            parse(Holder::Role, &entries(&["agents:send:branch,send:manager"])).is_ok(),
            "several send kinds in one entry"
        );
        let described = describe_all(Holder::Role, &entries(&["agents"]));
        assert_eq!(described, entries(&["agents:research:quick"]));
        let bare = parse(Holder::Role, &entries(&["agents"])).expect("a bare entry parses");
        assert_eq!(
            held_kinds(Holder::Role, &bare[0]),
            entries(&["research:quick"])
        );
    }

    /// A script entry is one script: `custom:read` is not `read`.
    #[test]
    fn script_entries_are_individual_and_never_collapse() {
        let stored = entries(&["custom:read", "custom:weather", "read"]);
        let parsed = parse(Holder::Role, &stored).unwrap();
        assert_eq!(
            parsed,
            vec![
                Grant::Script {
                    name: "read".to_string()
                },
                Grant::Script {
                    name: "weather".to_string()
                },
                Grant::Tool {
                    tool: "read".to_string(),
                    kinds: Vec::new()
                },
            ]
        );
        assert_eq!(
            scripts_of(Holder::Role, &stored),
            entries(&["read", "weather"])
        );
        assert_eq!(
            describe_all(Holder::Role, &stored),
            stored,
            "a script entry is shown as itself"
        );
        assert_eq!(
            toggle(Holder::Role, &stored, "read", "quick"),
            stored,
            "a tool with no kinds leaves every entry alone, scripts included"
        );
    }

    /// A script entry names a plain file name once; the lenient read drops the rest.
    #[test]
    fn a_script_entry_is_a_plain_file_name_named_once() {
        for bad in ["custom:", "custom:.hidden", "custom:a/b", "custom:a\\b"] {
            assert!(
                parse(Holder::Role, &entries(&[bad])).is_err(),
                "{bad:?} must be refused"
            );
            assert!(
                parse_lossy(Holder::Role, &entries(&[bad])).is_empty(),
                "{bad:?} must be dropped on the read side"
            );
        }
        assert!(
            parse(
                Holder::Role,
                &entries(&["custom:weather", "custom:weather"])
            )
            .is_err(),
            "one script named twice is refused"
        );
        assert_eq!(
            parse_lossy(
                Holder::Role,
                &entries(&["custom:weather", "custom:weather"])
            )
            .len(),
            1,
            "the repeat is dropped like any other refused entry"
        );
    }

    /// A legacy spelling is a no-op the picker cannot tick: toggling any offered kind rewrites
    /// the entry without it, so unchecking the last offered kind removes the tool.
    #[test]
    fn toggling_rewrites_a_legacy_grant_without_its_legacy_spelling() {
        let legacy = entries(&["agents:list"]);
        assert_eq!(
            toggle(Holder::Role, &legacy, "agents", "list"),
            legacy,
            "a legacy spelling is not offered, so it cannot be ticked or unticked"
        );
        assert_eq!(
            toggle(Holder::Role, &legacy, "agents", "stop"),
            entries(&["agents:stop"]),
            "rewriting drops the legacy spelling"
        );
        assert_eq!(
            toggle(
                Holder::Role,
                &entries(&["agents:list,stop"]),
                "agents",
                "stop"
            ),
            Vec::<String>::new(),
            "unchecking the last offered kind removes the entry"
        );
        assert_eq!(
            toggle(
                Holder::Role,
                &entries(&["agents:dispatch:worker"]),
                "agents",
                "stop"
            ),
            entries(&["agents:stop"]),
            "a legacy dispatch spelling is dropped when the entry is rewritten"
        );
    }

    /// The automations vocabulary is the tool's own list, and a bare entry takes its first kind —
    /// the read-only listing the tool builds for it.
    #[test]
    fn the_automations_vocabulary_is_the_tools_own_and_narrowest_first() {
        assert_eq!(
            kinds_of(Holder::Role, "automations"),
            Some(
                crate::tools::automations::ACTIONS
                    .map(str::to_string)
                    .to_vec()
            )
        );
        let bare = parse(Holder::Role, &entries(&["automations"])).expect("a bare entry parses");
        assert_eq!(held_kinds(Holder::Role, &bare[0]), entries(&["list"]));
        assert_eq!(
            describe_all(Holder::Role, &entries(&["automations"])),
            entries(&["automations:list"])
        );
    }

    /// Account grants carry the account's `agents` kinds; custom-role kinds are refused there.
    #[test]
    fn account_agents_kinds_use_the_account_vocabulary() {
        let stored = entries(&["agents:list,send:admin,send:own,send:role:helper"]);
        let parsed = parse(Holder::Account, &stored).expect("account kinds parse");
        assert_eq!(parsed[0].tool(), Some("agents"));
        assert_eq!(
            held_kinds(Holder::Account, &parsed[0]),
            entries(&["list", "send:admin", "send:own", "send:role:helper"])
        );
        for bad in [
            "agents:send:branch",
            "agents:send:manager",
            "agents:send:role",
            "agents:research:deep",
            "agents:research",
        ] {
            assert!(
                parse(Holder::Account, &entries(&[bad])).is_err(),
                "{bad} must not be an account kind"
            );
        }
        let refused = parse(Holder::Account, &entries(&["agents:research:deep"]))
            .unwrap_err()
            .to_string();
        for kind in [
            "list",
            "research:quick",
            "send:admin",
            "send:own",
            "send:role:<name>",
        ] {
            assert!(refused.contains(kind), "{refused}");
        }
        let bare = parse(Holder::Account, &entries(&["agents"])).expect("a bare entry parses");
        assert_eq!(held_kinds(Holder::Account, &bare[0]), entries(&["list"]));
        assert_eq!(
            kinds_of(Holder::Account, "agents"),
            Some(
                ["list", "research:quick", "send:admin", "send:own"]
                    .map(str::to_string)
                    .to_vec()
            )
        );
    }

    /// Granting a kind unions it into the existing entry; revoking it removes just that kind.
    #[test]
    fn applying_an_account_entry_merges_and_removes_kinds() {
        let added = apply_entry(Holder::Account, &[], "agents:send:admin", true).unwrap();
        assert_eq!(added, entries(&["agents:send:admin"]));
        let with_list = apply_entry(Holder::Account, &added, "agents", true).unwrap();
        assert_eq!(with_list, entries(&["agents:list,send:admin"]));
        let removed = apply_entry(Holder::Account, &with_list, "agents:send:admin", false).unwrap();
        assert_eq!(removed, entries(&["agents:list"]));
        let dropped = apply_entry(Holder::Account, &removed, "agents", false).unwrap();
        assert!(dropped.is_empty());
        assert_eq!(
            apply_entry(Holder::Account, &[], "custom:tool", true).unwrap(),
            entries(&["custom:tool"])
        );
        assert!(
            apply_entry(Holder::Account, &[], "agents:send:branch", true).is_err(),
            "a role kind is refused on an account entry"
        );
        // A stored entry the grammar now refuses can still be revoked by its exact spelling.
        assert!(
            apply_entry(
                Holder::Account,
                &entries(&["agents:send:branch"]),
                "agents:send:branch",
                false
            )
            .unwrap()
            .is_empty(),
            "an inert stored entry is removable"
        );
    }
}
