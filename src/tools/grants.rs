//! Tool grants: the grammar of a custom role's `custom_roles.tools` column, and the dispatch tools'
//! kind vocabulary.
//!
//! One entry is `"tool"` (with its narrowest kind), `"tool:kind1,kind2"`, `"custom:<script>"` — one
//! script from the admin's `shared` folder, the only way a role holds the `custom` dispatcher — or
//! `"mcp:<server>"`, one MCP connection, the only way a guest or custom role holds `mcp`.
//! [`kinds_of`] is the single source of each dispatch tool's kind vocabulary, so a kind can never
//! be advertised by a tool without it. The catalog a role may be given is decided elsewhere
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

#[must_use]
pub(crate) fn kinds_of(tool: &str) -> Option<&'static [&'static str]> {
    match tool {
        "agents" => Some(&AgentsKind::STRS),
        "automations" => Some(&crate::tools::automations::ACTIONS),
        _ => None,
    }
}

/// The tool name of a raw entry — everything before the first `:`. A script entry
/// ([`is_script_entry`]) names a script instead, whose name is [`script_of`]; every reader of a
/// stored entry checks that first.
#[must_use]
pub(crate) fn tool_name(entry: &str) -> &str {
    entry.split(':').next().unwrap_or(entry)
}

/// Whether one entry lets the role change the workspace's files: the editor, a shell, `custom`,
/// every tool that writes into the workspace, and an `agents` entry that can dispatch or leave a
/// note (its worker edits the tree). A reader's entry is not one — an `agents` entry that only
/// researches, lists, reads or stops never writes here — and an unknown entry grants nothing.
#[must_use]
pub(crate) fn edits_tree(entry: &str) -> bool {
    match tool_name(entry) {
        "edit"
        | "shell"
        | "custom"
        | "files"
        | "hyperframes"
        | "image_gen"
        | "video_gen"
        | "photocraft"
        // An MCP server can do anything its author wrote, the same class as `custom`.
        | "mcp" => true,
        "agents" => entry.split_once(':').is_some_and(|(_, kinds)| {
            kinds
                .split(',')
                .any(|kind| AgentsKind::parse(kind.trim()).is_some_and(AgentsKind::edits_tree))
        }),
        _ => false,
    }
}

fn canonical_kinds(tool: &str, kinds: &mut [String]) {
    if let Some(vocab) = kinds_of(tool) {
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

/// Parse, dropping only the entries the grammar refuses.
pub(crate) fn parse_lossy(entries: &[String]) -> Vec<Grant> {
    let mut out: Vec<Grant> = Vec::with_capacity(entries.len());
    for entry in entries {
        let Ok(grant) = parse_entry(entry) else {
            continue;
        };
        // A repeat is dropped like any other refused entry.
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
            let vocab = kinds_of(tool).ok_or_else(|| {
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
    match kinds_of(tool).and_then(|vocab| vocab.first()) {
        Some(narrowest) => vec![(*narrowest).to_string()],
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
        Grant::Tool { tool, .. } => encode(&Grant::Tool {
            tool: tool.clone(),
            kinds: held_kinds(grant),
        }),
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
        let mut kinds = held_kinds(&grant);
        match kinds.iter().position(|k| k == kind) {
            Some(at) => {
                kinds.remove(at);
            }
            None => kinds.push(kind.to_string()),
        }
        canonical_kinds(tool, &mut kinds);
        if !kinds.is_empty() {
            out.push(encode(&Grant::Tool {
                tool: tool.to_string(),
                kinds,
            }));
        }
    }
    if !found {
        out.push(encode(&Grant::Tool {
            tool: tool.to_string(),
            kinds: vec![kind.to_string()],
        }));
    }
    out
}

/// Add or remove `entry` in one custom role's list, keeping the rest.
pub(crate) async fn set_role_grant(role: &str, entry: &str, granted: bool) -> Result<()> {
    let existing = crate::custom_role::get(role)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no custom role named '{role}'"))?;
    let mut tools = existing.tools.clone();
    if granted {
        if !tools.iter().any(|tool| tool == entry) {
            tools.push(entry.to_string());
        }
    } else {
        tools.retain(|tool| tool != entry);
    }
    crate::custom_role::update(role, None, Some(&tools), None).await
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

#[must_use]
fn encode(grant: &Grant) -> String {
    match grant {
        Grant::Script { name } => script_entry(name),
        Grant::Connection { server } => connection_entry(server),
        Grant::Tool { tool, kinds } if kinds.is_empty() => tool.clone(),
        Grant::Tool { tool, kinds } => format!("{tool}:{}", kinds.join(",")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every registered tool is classified here, so a new one cannot silently pass as a reader.
    #[test]
    fn every_registered_tool_is_classified() {
        let (mut writers, mut readers) = (Vec::new(), Vec::new());
        for name in crate::tools::registry::names() {
            if edits_tree(name) {
                writers.push(name);
            } else {
                readers.push(name);
            }
        }
        assert_eq!(
            writers,
            [
                "shell",
                "edit",
                "image_gen",
                "video_gen",
                "hyperframes",
                "photocraft",
                "files",
                "custom",
                "mcp",
            ],
            "the tools that write the workspace tree"
        );
        assert_eq!(
            readers,
            [
                "automations",
                "agents",
                "search",
                "stray_processes",
                "sleep",
                "report_gap",
                "computer",
                "show_tab",
                "config",
                "debug",
                "workspace",
                "say",
                "search_archived_tickets",
            ],
            "the tools that cannot write the workspace tree"
        );
        // `read` is composed per run, so it cannot be named here; it is still a reader.
    }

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
        assert!(edits_tree("mcp:filesystem"));
        assert_eq!(
            describe_all(&entries(&["mcp:filesystem"])),
            entries(&["mcp:filesystem"])
        );
    }

    /// The vocabulary is [`AgentsKind::STRS`], which [`AgentsKind::parse`] reads too, so a kind
    /// outside the grant grammar is never parsed into a holder's reach.
    #[test]
    fn a_grant_can_never_name_the_command_lines_own_assistant_or_the_guest_handover() {
        assert!(parse(&entries(&["agents:dispatch:assistant"])).is_err());
        assert!(parse(&entries(&["agents:dispatch:guest"])).is_err());
        assert!(
            parse(&entries(&["agents:dispatch:worker,dispatch:assistant"])).is_err(),
            "a known kind beside an unknown one does not make the entry valid"
        );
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

    /// An entry naming a tool this build no longer knows is not write access.
    #[test]
    fn a_stored_rasterize_entry_never_counts_as_write_access() {
        assert!(
            !edits_tree("rasterize"),
            "an entry this build cannot build cannot write the tree"
        );
        // The grammar knows no tool names; the registry is what drops it.
        assert_eq!(parse_lossy(&entries(&["rasterize"])).len(), 1);
    }

    /// An `agents` entry writes the tree exactly when a dispatch or a note kind is granted — the
    /// same vocabulary the grammar validates against, never a second spelling of it.
    #[test]
    fn an_agents_entry_writes_the_tree_only_for_a_dispatch_or_a_note() {
        for entry in [
            "agents:message",
            "agents:dispatch:worker",
            "agents:list,dispatch:role",
        ] {
            assert!(edits_tree(entry), "{entry} starts a worker");
        }
        for entry in [
            "agents",
            "agents:list",
            "agents:research",
            "agents:stop,result",
        ] {
            assert!(!edits_tree(entry), "{entry} starts no writer");
        }
    }

    /// The automations vocabulary is the tool's own list, and a bare entry takes its first kind —
    /// the read-only listing the tool builds for it.
    #[test]
    fn the_automations_vocabulary_is_the_tools_own_and_narrowest_first() {
        assert_eq!(
            kinds_of("automations"),
            Some(&crate::tools::automations::ACTIONS[..])
        );
        let bare = parse(&entries(&["automations"])).expect("a bare entry parses");
        assert_eq!(held_kinds(&bare[0]), entries(&["list"]));
        assert_eq!(
            describe_all(&entries(&["automations"])),
            entries(&["automations:list"])
        );
    }
}
