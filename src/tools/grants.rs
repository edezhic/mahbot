//! Tool grants: the grammar of a custom role's `custom_roles.tools` column, and the dispatch tools'
//! kind vocabulary.
//!
//! One entry is `"tool"` (with its narrowest kind), `"tool:kind1,kind2"`, `"custom:<script>"` — one
//! script from the admin's `shared` folder, the only way a role holds the `custom` dispatcher — or
//! `"mcp:<server>"`, one MCP connection, the only way a guest or custom role holds `mcp`.
//! [`kinds_of`] is the single source of each dispatch tool's offered kind vocabulary, so a kind
//! can never be advertised by a tool without it; [`accepted_kinds_of`] adds the legacy spellings
//! a stored grant may still name. The catalog a role may be given is decided elsewhere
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
pub(crate) fn connections_of(entries: &[String]) -> Vec<String> {
    parse_lossy(entries)
        .iter()
        .filter_map(|grant| grant.connection().map(str::to_string))
        .collect()
}

/// The scripts a stored list names, in stored order, dropping refused entries.
#[must_use]
pub(crate) fn scripts_of(entries: &[String]) -> Vec<String> {
    parse_lossy(entries)
        .iter()
        .filter_map(|grant| grant.script().map(str::to_string))
        .collect()
}

/// The kinds a role may newly be granted, in interface order — the vocabulary the editor offers.
#[must_use]
pub(crate) fn kinds_of(tool: &str) -> Option<Vec<&'static str>> {
    match tool {
        "agents" => Some(AgentsKind::canonical_spellings()),
        "automations" => Some(crate::tools::automations::ACTIONS.to_vec()),
        _ => None,
    }
}

/// The spellings the grammar accepts for `tool`, legacy ones included: what a stored grant may
/// name even though the tool no longer offers it.
fn accepted_kinds_of(tool: &str) -> Option<Vec<&'static str>> {
    match tool {
        "agents" => Some(AgentsKind::accepted_spellings()),
        _ => kinds_of(tool),
    }
}

/// The spellings a stored grant may still name that the tool no longer offers.
fn legacy_kinds_of(tool: &str) -> Vec<&'static str> {
    match tool {
        "agents" => AgentsKind::legacy_spellings(),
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

fn canonical_kinds(tool: &str, kinds: &mut [String]) {
    if let Some(vocab) = accepted_kinds_of(tool) {
        kinds.sort_by_key(|kind| vocab.iter().position(|v| v == kind).unwrap_or(usize::MAX));
    }
}

/// One entry per tool, in stored order, kinds in interface order; a name twice is refused.
pub(crate) fn parse(entries: &[String]) -> Result<Vec<Grant>> {
    let mut out: Vec<Grant> = Vec::with_capacity(entries.len());
    for entry in entries {
        let grant = parse_entry(entry)?;
        anyhow::ensure!(
            !out.iter().any(|held| held.names_the_same(&grant)),
            "'{entry}' is named twice"
        );
        out.push(grant);
    }
    Ok(out)
}

/// Parse, dropping the entries the grammar refuses and any repeat.
pub(crate) fn parse_lossy(entries: &[String]) -> Vec<Grant> {
    let mut out: Vec<Grant> = Vec::with_capacity(entries.len());
    for entry in entries {
        let Ok(grant) = parse_entry(entry) else {
            continue;
        };
        if !out.iter().any(|held| held.names_the_same(&grant)) {
            out.push(grant);
        }
    }
    out
}

/// A script entry, a connection entry, or a tool entry with kinds split on `,`.
fn parse_entry(entry: &str) -> Result<Grant> {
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
            let vocab = accepted_kinds_of(tool).ok_or_else(|| {
                anyhow::anyhow!("tool '{tool}' takes no kinds, but '{entry}' names some")
            })?;
            let mut kinds: Vec<String> = Vec::new();
            for kind in raw.split(',') {
                let kind = kind.trim();
                anyhow::ensure!(
                    vocab.contains(&kind),
                    "unknown kind '{kind}' for tool '{tool}'"
                );
                anyhow::ensure!(
                    !kinds.iter().any(|k| k == kind),
                    "kind '{kind}' is named twice for tool '{tool}'"
                );
                kinds.push(kind.to_string());
            }
            kinds
        }
    };
    canonical_kinds(tool, &mut kinds);
    Ok(Grant::Tool {
        tool: tool.to_string(),
        kinds,
    })
}

#[must_use]
pub(crate) fn held_kinds(grant: &Grant) -> Vec<String> {
    let Grant::Tool { tool, kinds } = grant else {
        return Vec::new();
    };
    if !kinds.is_empty() {
        return kinds.clone();
    }
    match kinds_of(tool).and_then(|vocab| vocab.first().copied()) {
        Some(narrowest) => vec![narrowest.to_string()],
        None => Vec::new(),
    }
}

/// The entries as a display shows them.
#[must_use]
pub(crate) fn describe_all(entries: &[String]) -> Vec<String> {
    parse_lossy(entries).iter().map(describe).collect()
}

fn describe(grant: &Grant) -> String {
    match grant {
        Grant::Script { name } => script_entry(name),
        Grant::Connection { server } => connection_entry(server),
        Grant::Tool { tool, .. } => tool_entry(tool, &held_kinds(grant)),
    }
}

#[must_use]
pub(crate) fn toggle(entries: &[String], tool: &str, kind: &str) -> Vec<String> {
    // Nothing to flip on a tool with no kinds, nor on a kind it does not name.
    let Some(vocab) = kinds_of(tool) else {
        return entries.to_vec();
    };
    if !vocab.contains(&kind) {
        return entries.to_vec();
    }
    // An entry the grammar refuses is carried through untouched.
    let mut out: Vec<String> = Vec::with_capacity(entries.len() + 1);
    let mut found = false;
    for entry in entries {
        let Ok(grant) = parse_entry(entry) else {
            out.push(entry.clone());
            continue;
        };
        // A script entry (or another tool's) is carried through untouched.
        if grant.tool() != Some(tool) {
            out.push(entry.clone());
            continue;
        }
        found = true;
        // A legacy spelling is a no-op the picker offers no checkbox for: rewriting the entry
        // drops it, so unchecking the last offered kind removes the tool.
        let mut kinds: Vec<String> = held_kinds(&grant)
            .into_iter()
            .filter(|held| !legacy_kinds_of(tool).contains(&held.as_str()))
            .collect();
        match kinds.iter().position(|k| k == kind) {
            Some(at) => {
                kinds.remove(at);
            }
            None => kinds.push(kind.to_string()),
        }
        canonical_kinds(tool, &mut kinds);
        if !kinds.is_empty() {
            out.push(tool_entry(tool, &kinds));
        }
    }
    if !found {
        out.push(tool_entry(tool, &[kind.to_string()]));
    }
    out
}

/// Grant or revoke one entry on a custom role, keeping the rest, answering whether the role changed.
pub(crate) async fn set_role_grant(role: &str, entry: &str, granted: bool) -> Result<bool> {
    let existing = crate::custom_role::get(role)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no custom role named '{role}'"))?;
    let mut tools = existing.tools.clone();
    let changed = if granted {
        if tools.iter().any(|tool| tool == entry) {
            false
        } else {
            tools.push(entry.to_string());
            true
        }
    } else {
        let before = tools.len();
        tools.retain(|tool| tool != entry);
        tools.len() != before
    };
    if changed {
        crate::custom_role::update(role, None, Some(&tools), None).await?;
    }
    Ok(changed)
}

/// Take `entry` away from every account and custom role, telling each live session.
pub(crate) async fn revoke_everywhere(entry: &str) -> Result<()> {
    for (user, grants) in crate::users::store().list_grants().await? {
        if grants.iter().any(|grant| grant == entry) {
            crate::users::store().remove_grant(&user, entry).await?;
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
        let parsed = parse(&entries(&["mcp:filesystem"])).expect("a connection entry parses");
        assert_eq!(parsed[0].connection(), Some("filesystem"));
        assert_eq!(parsed[0].tool(), None);
        assert_eq!(parsed[0].script(), None);
        assert!(
            parse(&entries(&["mcp:"])).is_err(),
            "an empty server is refused"
        );
        assert!(
            parse(&entries(&["mcp:has space"])).is_err(),
            "a connection name follows the grammar `mahbot mcp add` enforces"
        );
        assert!(
            parse(&entries(&["mcp:.hidden"])).is_err(),
            "a leading dot is refused by that grammar too"
        );
        assert_eq!(
            connections_of(&entries(&["mcp:a", "mcp:b", "read"])),
            entries(&["a", "b"])
        );
        assert_eq!(
            describe_all(&entries(&["mcp:filesystem"])),
            entries(&["mcp:filesystem"])
        );
    }

    /// The grammar accepts only [`AgentsKind::accepted_spellings`], which [`AgentsKind::parse`]
    /// reads too, so a kind outside the grant grammar is never parsed into a holder's reach.
    #[test]
    fn a_grant_can_never_name_the_command_lines_own_assistant_or_the_guest_handover() {
        assert!(parse(&entries(&["agents:send:assistant"])).is_err());
        assert!(parse(&entries(&["agents:send:guest"])).is_err());
        assert!(parse(&entries(&["agents:dispatch:assistant"])).is_err());
        assert!(parse(&entries(&["agents:dispatch:guest"])).is_err());
        assert!(
            parse(&entries(&["agents:send:branch,dispatch:assistant"])).is_err(),
            "a known kind beside an unknown one does not make the entry valid"
        );
        assert!(
            parse(&entries(&["agents:send:branch,send:branch"])).is_err(),
            "a kind named twice is refused"
        );
    }

    /// The new send/research vocabulary is grantable and a stored legacy spelling still parses,
    /// mapping to the kind it granted.
    #[test]
    fn the_agents_vocabulary_is_the_new_send_and_research_kinds() {
        assert_eq!(
            kinds_of("agents"),
            Some(vec![
                "research:quick",
                "research:deep",
                "research",
                "send:branch",
                "send:manager",
                "send:role",
                "stop",
                "result",
            ])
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
                parse(&entries(&[entry.as_str()])).is_ok(),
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
            let grant = parse(&entries(&[entry.as_str()]))
                .unwrap_or_else(|e| panic!("legacy agents:{legacy} must parse: {e}"));
            assert_eq!(grant[0].tool(), Some("agents"));
        }
        assert!(
            parse(&entries(&["agents:send:branch,send:manager"])).is_ok(),
            "several send kinds in one entry"
        );
        let described = describe_all(&entries(&["agents"]));
        assert_eq!(described, entries(&["agents:research:quick"]));
        let bare = parse(&entries(&["agents"])).expect("a bare entry parses");
        assert_eq!(held_kinds(&bare[0]), entries(&["research:quick"]));
    }

    /// A script entry is one script: `custom:read` is not `read`.
    #[test]
    fn script_entries_are_individual_and_never_collapse() {
        let stored = entries(&["custom:read", "custom:weather", "read"]);
        let parsed = parse(&stored).unwrap();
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
        assert_eq!(scripts_of(&stored), entries(&["read", "weather"]));
        assert_eq!(
            describe_all(&stored),
            stored,
            "a script entry is shown as itself"
        );
        assert_eq!(
            toggle(&stored, "read", "quick"),
            stored,
            "a tool with no kinds leaves every entry alone, scripts included"
        );
    }

    /// A script entry names a plain file name once; the lenient read drops the rest.
    #[test]
    fn a_script_entry_is_a_plain_file_name_named_once() {
        for bad in ["custom:", "custom:.hidden", "custom:a/b", "custom:a\\b"] {
            assert!(parse(&entries(&[bad])).is_err(), "{bad:?} must be refused");
            assert!(
                parse_lossy(&entries(&[bad])).is_empty(),
                "{bad:?} must be dropped on the read side"
            );
        }
        assert!(
            parse(&entries(&["custom:weather", "custom:weather"])).is_err(),
            "one script named twice is refused"
        );
        assert_eq!(
            parse_lossy(&entries(&["custom:weather", "custom:weather"])).len(),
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
            toggle(&legacy, "agents", "list"),
            legacy,
            "a legacy spelling is not offered, so it cannot be ticked or unticked"
        );
        assert_eq!(
            toggle(&legacy, "agents", "stop"),
            entries(&["agents:stop"]),
            "rewriting drops the legacy spelling"
        );
        assert_eq!(
            toggle(&entries(&["agents:list,stop"]), "agents", "stop"),
            Vec::<String>::new(),
            "unchecking the last offered kind removes the entry"
        );
        assert_eq!(
            toggle(&entries(&["agents:dispatch:worker"]), "agents", "stop"),
            entries(&["agents:stop"]),
            "a legacy dispatch spelling is dropped when the entry is rewritten"
        );
    }

    /// The automations vocabulary is the tool's own list, and a bare entry takes its first kind —
    /// the read-only listing the tool builds for it.
    #[test]
    fn the_automations_vocabulary_is_the_tools_own_and_narrowest_first() {
        assert_eq!(
            kinds_of("automations"),
            Some(crate::tools::automations::ACTIONS.to_vec())
        );
        let bare = parse(&entries(&["automations"])).expect("a bare entry parses");
        assert_eq!(held_kinds(&bare[0]), entries(&["list"]));
        assert_eq!(
            describe_all(&entries(&["automations"])),
            entries(&["automations:list"])
        );
    }
}
