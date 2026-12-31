//! One source of truth for a [`Role`]'s static metadata: descriptions, discovery prompts, tool
//! assignments and [`RoleInfo`].

use std::sync::LazyLock;

use strum::IntoEnumIterator;

use crate::Role;

/// Role string for the project commands — `"diagnostics"`. A stored key compared against
/// `comment.role` and agent ids, so a change must be coordinated.
pub(crate) const DIAGNOSTICS_ROLE: &str = "diagnostics";

/// Role string for system comments — `"system"`, where a ticket has no agent author; it reaches a
/// stored `ticket_chronicle.actor` too.
pub(crate) const SYSTEM_ROLE: &str = "system";

// Static metadata for a [`Role`] variant, one match in [`role_info()`]; prompt accessors read the
// embedded `.md` assets.
//
// Adding a role: the [`Role`] enum, `src/prompt/role/{name}.md` and `summarize/{name}.md` (plus
// `discovery/{name}.md` when `has_discovery`), an arm here, the [`Role::tools()`] arm and
// `theme::role_icon()`. A role asset holds only the role's own text: the shared identity sentence
// is prepended when the session assembles the prompt (`session::manager::role_opening`), for a
// custom role too. [`Role::Custom`] has no compiled prompt and no static tool set, so the guards
// below exempt it.

pub struct RoleInfo {
    pub has_discovery: bool,
    /// Badge foreground colour for `gui/theme.rs`; the background is this at 0.1 alpha.
    pub badge_fg: (f32, f32, f32),
    /// Default reasoning effort: baked into the binary, so request time always uses it.
    pub default_reasoning_effort: &'static str,
    pub display_label: &'static str,
}

// Defaults for most variants via `..BASE_ROLE_INFO`; arms spelling every field avoid clippy's
// `needless_update`.
const BASE_ROLE_INFO: RoleInfo = RoleInfo {
    has_discovery: true,
    badge_fg: (0.0, 0.0, 0.0),
    default_reasoning_effort: "high",
    display_label: "",
};

/// Static metadata for a role.
///
/// # Panics
/// Never — a complete match.
#[must_use]
#[allow(clippy::trivially_copy_pass_by_ref)]
pub const fn role_info(role: &Role) -> &'static RoleInfo {
    match role {
        Role::Manager => &RoleInfo {
            badge_fg: (0.816, 0.635, 0.082),
            default_reasoning_effort: "xhigh",
            display_label: "Manager",
            ..BASE_ROLE_INFO
        },
        Role::Engineer => &RoleInfo {
            badge_fg: (0.855, 0.439, 0.173),
            default_reasoning_effort: "xhigh",
            display_label: "Engineer",
            ..BASE_ROLE_INFO
        },
        Role::Analyst => &RoleInfo {
            badge_fg: (0.263, 0.522, 0.745),
            display_label: "Analyst",
            ..BASE_ROLE_INFO
        },
        Role::Worker => &RoleInfo {
            badge_fg: (0.353, 0.604, 0.416),
            display_label: "Worker",
            ..BASE_ROLE_INFO
        },
        Role::Qa => &RoleInfo {
            badge_fg: (0.545, 0.494, 0.784),
            display_label: "QA",
            ..BASE_ROLE_INFO
        },
        Role::Reviewer => &RoleInfo {
            badge_fg: (0.431, 0.494, 0.784),
            display_label: "Reviewer",
            ..BASE_ROLE_INFO
        },
        Role::Discovery => &RoleInfo {
            has_discovery: false,
            default_reasoning_effort: "xhigh",
            badge_fg: (0.227, 0.663, 0.624),
            display_label: "Discovery",
        },
        Role::Maintainer => &RoleInfo {
            badge_fg: (0.753, 0.376, 0.502),
            default_reasoning_effort: "xhigh",
            display_label: "Maintainer",
            ..BASE_ROLE_INFO
        },
        Role::Sanitation => &RoleInfo {
            badge_fg: (0.482, 0.482, 0.482),
            display_label: "Sanitation",
            ..BASE_ROLE_INFO
        },
        Role::Assistant => &RoleInfo {
            has_discovery: false,
            badge_fg: (0.153, 0.820, 0.757),
            default_reasoning_effort: "xhigh",
            display_label: "Assistant",
        },
        Role::Custom => &RoleInfo {
            has_discovery: false,
            badge_fg: (0.62, 0.47, 0.86),
            default_reasoning_effort: "high",
            display_label: "Custom",
        },
    }
}

static ALL_ROLE_NAMES: LazyLock<String> = LazyLock::new(|| {
    Role::iter()
        .map(|r| r.as_str())
        .collect::<Vec<_>>()
        .join(", ")
});

impl std::str::FromStr for Role {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let lower = s.to_ascii_lowercase();
        Role::iter().find(|r| r.as_str() == lower).ok_or_else(|| {
            anyhow::anyhow!("Unknown role '{s}', expected one of: {}", *ALL_ROLE_NAMES)
        })
    }
}

/// The marker a transcript carries where the recogniser heard speech and read nothing — one
/// constant, so prompt and transcript cannot drift.
const UNTRANSCRIBED: (&str, &str) = ("{{untranscribed}}", crate::speech::UNTRANSCRIBED);

/// The guest Assistant's capability sections: the gated built-in whose grant decides each, and its
/// asset.
pub(crate) const ASSISTANT_CAPABILITY_ASSETS: [(&str, &str); 3] = [
    (GATED_IMAGE_GEN, "role/assistant_image_gen.md"),
    (GATED_VIDEO_GEN, "role/assistant_video_gen.md"),
    (GATED_AGENTS, "role/assistant_agents.md"),
];

impl Role {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        self.into()
    }

    #[must_use]
    pub const fn display_label(&self) -> &'static str {
        role_info(self).display_label
    }

    #[must_use]
    pub fn role_description(&self) -> String {
        let media_delivery = crate::prompt::media_delivery();
        crate::prompt::substitute(
            &crate::prompt::load_prompt(&format!("role/{}.md", self.as_str())),
            &[UNTRANSCRIBED, ("{{media_delivery}}", &media_delivery)],
        )
    }

    /// Role description widened for the admin's Assistant and a guest's grants.
    #[must_use]
    pub(crate) fn role_description_for(self, account: &AccountTools) -> String {
        if self != Role::Assistant {
            return self.role_description();
        }
        if account.is_admin() {
            let say_note = crate::prompt::load_prompt("role/assistant_admin_say.md");
            let media_delivery = crate::prompt::media_delivery();
            return crate::prompt::substitute(
                &crate::prompt::load_prompt("role/assistant_admin.md"),
                &[
                    ("{{say_tool}}", say_note.trim()),
                    UNTRANSCRIBED,
                    ("{{media_delivery}}", &media_delivery),
                ],
            );
        }
        let mut description = self.role_description();
        for (tool, asset) in ASSISTANT_CAPABILITY_ASSETS {
            if account.holds(tool) {
                let mut text = crate::prompt::load_prompt(asset);
                if tool == GATED_AGENTS {
                    let capabilities =
                        crate::tools::agents::account_capabilities_text(&account.agents_kinds());
                    text = crate::prompt::substitute(
                        &text,
                        &[("{{agents_capabilities}}", &capabilities)],
                    );
                }
                description.push_str("\n\n");
                description.push_str(text.trim_end());
            }
        }
        description
    }

    /// Discovery prompt.
    ///
    /// # Panics
    /// Panics if the role has none (see [`RoleInfo::has_discovery`]).
    #[must_use]
    pub fn discovery_prompt(&self) -> String {
        let info = role_info(self);
        if info.has_discovery {
            crate::prompt::load_prompt(&format!("discovery/{}.md", self.as_str()))
        } else {
            panic!("Discovery prompt for role '{self}' does not exist")
        }
    }

    #[must_use]
    pub fn summary_prompt(&self) -> String {
        crate::prompt::load_prompt(&format!("summarize/{}.md", self.as_str()))
    }
}

use crate::Tool;
use crate::Workspace;
use crate::config::CONFIG;
use crate::tools::custom::{AccountTools, GATED_AGENTS, GATED_IMAGE_GEN, GATED_VIDEO_GEN};
use crate::tools::path::PathAccess;
use crate::tools::registry::ToolGrant;
use crate::tools::{
    AddCommentTool, AgentsKind, AgentsTool, ChromeTool, CreateTicketTool, CustomTool, EditTool,
    GetTicketTool, ListTicketsTool, McpTool, ReadTool, ReferenceTool, SearchTool, ShellMode,
    UpdateTicketTool, WebSearchTool,
};

/// Tools the admin Assistant holds that a custom role is never offered: `computer`, `say`,
/// `show_tab`, and the admin-only settings, accounts and peer surfaces `config`, `users` and
/// `peers`.
const CUSTOM_ROLE_WITHHELD_TOOLS: &[&str] =
    &["computer", "say", "show_tab", "config", "users", "peers"];

/// Every built-in tool's name, whatever role holds it.
#[must_use]
pub(crate) fn builtin_tool_names() -> Vec<&'static str> {
    let mut names = crate::tools::registry::names();
    // These are composed rather than registered, so the grant surface must refuse them by name.
    names.extend([
        "read",
        "chrome",
        "reference",
        "web_search",
        "create_ticket",
        "update_ticket",
        "list_tickets",
        "get_ticket",
        "add_comment",
        "mcp",
    ]);
    names
}

impl Role {
    /// Core read/search tools — plus the shell in `shell` mode — for the inspector roles. None may
    /// mutate the workspace, so none gets `edit`.
    fn inspector_core_tools(
        shell: Option<ShellMode>,
        sessions: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Vec<Box<dyn Tool>> {
        let mut tools: Vec<Box<dyn Tool>> = vec![
            Self::read_tool(ToolGrant::PathAllowlisted, sessions),
            Self::from_registry("search", ToolGrant::Default),
        ];
        if let Some(mode) = shell {
            let grant = match mode {
                ShellMode::Full => ToolGrant::ShellFull,
                ShellMode::ReadOnly => ToolGrant::ShellReadOnly,
            };
            tools.push(Self::from_registry("shell", grant));
        }
        tools
    }

    /// Whether an Analyst in `ws` keeps its read-only shell. Analysts carry no identity, so the
    /// inherited workspace is the only carrier of who called. A guest's Assistant is pinned to
    /// `personal:<user>`, so its analysts lose the shell — no reading restriction, a direct route
    /// into the admin's `shared` folder.
    fn analyst_shell_allowed(ws: &Workspace) -> bool {
        match crate::users::personal_user_name(&ws.name) {
            Some(user) => crate::users::is_admin_name(user),
            None => true,
        }
    }

    fn full_core_tools(
        sessions: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Vec<Box<dyn Tool>> {
        vec![
            Self::from_registry("shell", ToolGrant::ShellFull),
            Self::read_tool(ToolGrant::PathAllowlisted, sessions),
            Self::from_registry("edit", ToolGrant::PathWorkspace),
            Self::from_registry("search", ToolGrant::Default),
        ]
    }

    /// The run's own `read`: `grant` fixes its access, and every read shares the run's chrome
    /// tracker.
    fn read_tool(
        grant: ToolGrant,
        sessions: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Box<dyn Tool> {
        Box::new(ReadTool::new(
            crate::tools::registry::path_access(grant),
            std::sync::Arc::clone(sessions),
        ))
    }

    /// Build a registered tool in the variant the role uses; a missing name is a programming error.
    fn from_registry(name: &'static str, grant: ToolGrant) -> Box<dyn Tool> {
        crate::tools::registry::build(name, grant)
            .unwrap_or_else(|| panic!("tool `{name}` is not registered"))
    }

    /// The Assistant's static core set: the admin's own minus `web_search` ([`Role::tools`] appends
    /// it), plus the guest-only `files`; the admin flag widens it with the admin-only tools and
    /// drops that one.
    ///
    /// The order is the prompt-cache prefix: gated entries are built in their old positions.
    fn assistant_core_tools(
        account: &AccountTools,
        sessions: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Vec<Box<dyn Tool>> {
        let is_admin = account.is_admin();
        // The admin's Assistant reaches the machine; a guest's is confined to its own workspace.
        let path = if is_admin {
            ToolGrant::PathUnrestricted
        } else {
            ToolGrant::PathWorkspace
        };
        let mut t: Vec<Box<dyn Tool>> = Vec::new();
        // `place` belongs to the admin's Assistant: a guest's round runs in its own workspace.
        if account.holds(GATED_AGENTS) {
            t.push(if is_admin {
                Self::from_registry(GATED_AGENTS, ToolGrant::Agents(Role::Assistant))
            } else {
                Box::new(AgentsTool::for_account(&account.agents_kinds()))
            });
        }
        t.extend([
            Self::from_registry("automations", ToolGrant::Default),
            Self::from_registry("edit", path),
            Self::from_registry("search", ToolGrant::Default),
            Self::from_registry("sleep", ToolGrant::Default),
        ]);
        // The media tools follow the grant in their old positions.
        if account.holds(GATED_IMAGE_GEN) {
            t.push(Self::from_registry(GATED_IMAGE_GEN, ToolGrant::Default));
        }
        if account.holds(GATED_VIDEO_GEN) {
            t.push(Self::from_registry(GATED_VIDEO_GEN, ToolGrant::Default));
        }
        t.extend([
            Self::from_registry("hyperframes", path),
            // PhotoCraft holds no path boundary, so it is built without one.
            Self::from_registry("photocraft", ToolGrant::Default),
        ]);
        // A guest's Assistant has no shell, so arranging its own files needs a tool of its own.
        if !is_admin {
            t.push(Self::from_registry("files", ToolGrant::Default));
        }
        // The grant-gated forwarding tool: the grant decides what a call may reach.
        t.push(Self::from_registry("custom", ToolGrant::Default));
        // A guest's read access is workspace-bounded; the admin's reaches any path the shell could
        // name.
        t.push(Self::read_tool(path, sessions));
        if is_admin {
            t.push(Self::from_registry("shell", ToolGrant::ShellFull));
            // The admin's session is trusted local, so the Assistant may observe/act on the GUI
            // beyond `is_admin`; macOS privacy grants belong to the daemon's terminal. A custom
            // role never holds it.
            t.push(Self::from_registry("computer", ToolGrant::Default));
            // Raising a tab takes the owner's focus, and no CLI verb could carry it: a verb is open
            // to anything that can run a command. The chrome tool never holds it, reaching guest
            // workspaces with no identity to refuse on.
            t.push(Self::from_registry("show_tab", ToolGrant::Default));
            // The admin's settings and accounts surfaces: `config`, `users` and the read-only DB
            // query tool.
            t.push(Self::from_registry("config", ToolGrant::Default));
            t.push(Self::from_registry("users", ToolGrant::Default));
            t.push(Self::from_registry("debug", ToolGrant::Default));
            t.push(Self::from_registry("workspace", ToolGrant::Default));
            t.push(Self::from_registry("say", ToolGrant::Default));
            // The admin's peer-to-peer messaging surface: pairing and «переписка» with
            // another owner's assistant.
            t.push(Self::from_registry("peers", ToolGrant::Default));
        }
        // The one dispatcher onto the MCP connections: the owner always holds it, a guest only when
        // one was granted.
        if account.holds_mcp() {
            t.push(Box::new(if account.is_admin() {
                McpTool::admin()
            } else {
                McpTool::granted(account.mcp_connections())
            }));
        }
        // The browser tool drives the owner's real, logged-in Chrome, so a guest's Assistant must
        // not hold it.
        if is_admin {
            t.push(Box::new(ChromeTool::new(std::sync::Arc::clone(sessions))));
        }
        t
    }

    /// The tools an automation's check may name, built exactly as the armer's turn builds them, so
    /// a variant is never checked under one grant and run under another. `launch` is a custom
    /// role's record; `None` is the caller's own Assistant set.
    ///
    /// Absent: tools needing the turn's identity ([`Tool::runs_as_a_check`]) and the two non-check
    /// entry points, `custom` and `reference`; whether the machine serves a tool now is the
    /// caller's question, because the answer changes between arming and firing.
    #[must_use]
    pub(crate) fn check_tools(
        account: &AccountTools,
        launch: Option<&[String]>,
    ) -> Vec<Box<dyn Tool>> {
        // A check runs outside any run, so its reads open in a session of its own, stopped when the
        // tools drop or by the orphan sweep.
        let sessions = crate::tools::chrome::ChromeRunSessions::ephemeral();
        let tools = if let Some(entries) = launch {
            Self::custom_role_tools(entries, &sessions, &[])
        } else {
            let mut tools = Self::assistant_core_tools(account, &sessions);
            Self::add_web_search_tool(&mut tools);
            tools
        };
        tools
            .into_iter()
            .filter(|tool| {
                tool.runs_as_a_check()
                    && !matches!(tool.name(), CustomTool::NAME | ReferenceTool::NAME)
            })
            .collect()
    }

    /// The admin Assistant's set as a custom role sees it: the same list minus
    /// [`CUSTOM_ROLE_WITHHELD_TOOLS`], so neither the catalogue nor the built set can offer a
    /// withheld tool. The `custom` and `mcp` dispatchers are built per record from its script and
    /// connection names, so the base set has neither.
    fn custom_role_base_tools(
        sessions: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Vec<Box<dyn Tool>> {
        Self::assistant_core_tools(&AccountTools::admin(), sessions)
            .into_iter()
            .filter(|tool| !CUSTOM_ROLE_WITHHELD_TOOLS.contains(&tool.name()))
            .filter(|tool| !matches!(tool.name(), CustomTool::NAME | McpTool::NAME))
            .collect()
    }

    /// Build the tool set for this role. Ticket tools are bound to `ws` at construction: every
    /// operation is confined to it, except that archive search spans the installation and
    /// `get_ticket` opens a prefixed ID from any workspace. The admin flag widens the Assistant's
    /// set and drops the guest-only `files`; every other role's set is
    /// byte-identical. A guest's grants decide `agents`, `image_gen` and `video_gen`;
    /// [`Tool::is_advertised`] drops what this machine cannot serve.
    #[must_use]
    pub(crate) fn tools(
        self,
        ws: &Workspace,
        account: &AccountTools,
        chrome_sessions: std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
    ) -> Vec<Box<dyn Tool>> {
        let mut tools: Vec<Box<dyn Tool>> = match self {
            Role::Engineer => {
                let mut t = Self::full_core_tools(&chrome_sessions);
                t.push(Self::from_registry(
                    "agents",
                    ToolGrant::Agents(Role::Engineer),
                ));
                t
            }
            Role::Manager => {
                let reporter = self.as_str();
                let mut t: Vec<Box<dyn Tool>> = vec![
                    Box::new(CreateTicketTool::new(reporter, ws)),
                    Box::new(UpdateTicketTool::new(ws)),
                    Box::new(ListTicketsTool::new(ws)),
                    Box::new(GetTicketTool::new(reporter, ws)),
                    Box::new(AddCommentTool::new(ws)),
                    Self::from_registry("search_archived_tickets", ToolGrant::Default),
                    Self::from_registry("agents", ToolGrant::Agents(Role::Manager)),
                    // The Manager often has nothing to say until a ticket advances or an async
                    // analysis lands.
                    Self::from_registry("sleep", ToolGrant::Default),
                ];
                if let Some(plans_ws) = crate::plans::workspace(ws) {
                    t.push(Box::new(
                        ReadTool::new(PathAccess::Plans, std::sync::Arc::clone(&chrome_sessions))
                            .bound(plans_ws.clone()),
                    ));
                    t.push(Box::new(
                        EditTool::new(PathAccess::Plans).bound(plans_ws.clone()),
                    ));
                    t.push(Box::new(SearchTool::plans(plans_ws)));
                }
                t
            }
            Role::Analyst => {
                let shell = Self::analyst_shell_allowed(ws).then_some(ShellMode::ReadOnly);
                let mut t = Self::inspector_core_tools(shell, &chrome_sessions);
                t.push(Box::new(ChromeTool::new(chrome_sessions)));
                t
            }
            Role::Worker => Self::full_core_tools(&chrome_sessions),
            // QA runs the build roles' unrestricted shell so it can start the product; no `edit`,
            // the no-mutation rule lives in `role/qa.md`.
            Role::Qa => Self::inspector_core_tools(Some(ShellMode::Full), &chrome_sessions),
            Role::Reviewer | Role::Discovery => {
                Self::inspector_core_tools(Some(ShellMode::ReadOnly), &chrome_sessions)
            }
            Role::Sanitation => {
                // Sanitation has NO search tools: a `search` over the temp tree would index junk
                // and start watchers. `stray_processes` is its one way to end the processes behind
                // the garbage.
                vec![
                    Self::read_tool(ToolGrant::PathAllowlisted, &chrome_sessions),
                    Self::from_registry("shell", ToolGrant::ShellReadOnly),
                    Self::from_registry("stray_processes", ToolGrant::Default),
                ]
            }
            Role::Maintainer => {
                let mut t = Self::inspector_core_tools(Some(ShellMode::ReadOnly), &chrome_sessions);
                t.push(Self::from_registry(
                    "agents",
                    ToolGrant::Agents(Role::Maintainer),
                ));
                t.push(Box::new(CreateTicketTool::new(
                    Role::Maintainer.as_str(),
                    ws,
                )));
                t
            }
            Role::Assistant => Self::assistant_core_tools(account, &chrome_sessions),
            Role::Custom => Vec::new(),
        };

        if !matches!(self, Role::Manager | Role::Sanitation | Role::Custom) {
            Self::add_web_search_tool(&mut tools);
        }
        // The reference entry point: every role's short descriptions point here. It is handed the
        // tools this machine serves, so a role is never told about a capability it cannot call.
        if self != Role::Custom {
            // Only the admin Assistant's set holds `agents`, so only its reference carries
            // `extract`, `for` and the custom-role actions ([`Role::is_owner_assistant`]).
            let owner_detail = account.is_admin() && self.is_owner_assistant();
            let mut reference = ReferenceTool::new(Self::holders(&tools), owner_detail);
            if self == Role::Manager {
                reference = reference.plans_bound();
            }
            tools.push(Box::new(reference));
        }

        tools
    }

    /// The tool set of a custom role: the admin Assistant's core tools (at the admin's own
    /// strength) minus [`CUSTOM_ROLE_WITHHELD_TOOLS`], as the record names them, plus the
    /// configured `web_search`, the granted dispatch tools with their kinds, the `custom`
    /// dispatcher holding the record's scripts, and the shared `reference`. An entry is `"tool"`
    /// (its narrowest kind), `"tool:kind1,kind2"` or `"custom:<script>"`; `agents` is rebuilt from
    /// the grants, and an unparsable entry drops itself alone. `assigned_accounts` are the accounts
    /// whose grants assigned this role to them, so its `agents` tool may address their assistants —
    /// and exists for that reach alone when the record grants no `agents` entry.
    ///
    /// The dispatcher follows the record, not the folder: a deleted script still leaves `custom`
    /// held. The result is unfiltered — the caller applies `is_advertised()`.
    #[must_use]
    pub(crate) fn custom_role_tools(
        entries: &[String],
        sessions: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
        assigned_accounts: &[String],
    ) -> Vec<Box<dyn Tool>> {
        // One unparsable stored entry drops itself alone, never the record's whole tool set.
        let grants = crate::tools::grants::parse_lossy(crate::tools::grants::Holder::Role, entries);
        let granted: Vec<&str> = grants
            .iter()
            .filter_map(crate::tools::grants::Grant::tool)
            .collect();
        let mut tools: Vec<Box<dyn Tool>> = Self::custom_role_base_tools(sessions)
            .into_iter()
            .filter(|tool| {
                crate::tools::grants::kinds_of(crate::tools::grants::Holder::Role, tool.name())
                    .is_none()
            })
            .filter(|tool| granted.contains(&tool.name()))
            .collect();
        if granted.contains(&"web_search") {
            Self::add_web_search_tool(&mut tools);
        }
        let scripts: Vec<String> = grants
            .iter()
            .filter_map(|grant| grant.script().map(str::to_string))
            .collect();
        if !scripts.is_empty() {
            tools.push(Box::new(CustomTool::held(scripts)));
        }
        // The MCP dispatcher is not a plain grant: it exists exactly when the record names a
        // connection, and follows `custom` so the prompt-cache prefix is unchanged.
        let connections: Vec<String> = grants
            .iter()
            .filter_map(|grant| grant.connection().map(str::to_string))
            .collect();
        if !connections.is_empty() {
            tools.push(Box::new(McpTool::granted(connections)));
        }
        let mut granted_agents = false;
        for grant in &grants {
            let crate::tools::grants::Grant::Tool { tool, kinds } = grant else {
                continue;
            };
            match tool.as_str() {
                crate::tools::agents::NAME => {
                    granted_agents = true;
                    let held =
                        crate::tools::grants::held_kinds(crate::tools::grants::Holder::Role, grant);
                    let kinds: Vec<AgentsKind> = held
                        .iter()
                        .filter_map(|kind| AgentsKind::parse(kind))
                        .collect();
                    tools.push(Box::new(AgentsTool::granted(&kinds, assigned_accounts)));
                }
                "automations" => {
                    tools.push(Box::new(crate::tools::AutomationsTool::granted(kinds)));
                }
                _ => {}
            }
        }
        // An account's assignment of this role reaches its assistant back, even when the record
        // itself grants no `agents` kinds.
        if !granted_agents && !assigned_accounts.is_empty() {
            tools.push(Box::new(AgentsTool::granted(&[], assigned_accounts)));
        }
        // The shared reference is not a grant: every set has it, and it is added once the whole set
        // is assembled, so it serves exactly what this record granted.
        tools.push(Box::new(ReferenceTool::new(Self::holders(&tools), false)));
        tools
    }

    /// The names the shared reference serves: the tools this machine advertises.
    fn holders(tools: &[Box<dyn Tool>]) -> Vec<&'static str> {
        tools
            .iter()
            .filter(|tool| tool.is_advertised())
            .map(|tool| tool.name())
            .collect()
    }

    /// The catalog a custom role's subset is chosen from: the admin Assistant's static core names
    /// minus [`CUSTOM_ROLE_WITHHELD_TOOLS`] and `custom`, plus `"web_search"` — offered before a
    /// provider is configured, so a role keeps its choice.
    #[must_use]
    pub(crate) fn custom_role_tool_catalog() -> Vec<&'static str> {
        // Only the names are wanted, so the set is built with a tracker that never opens a page.
        let sessions = std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default());
        let mut names: Vec<&'static str> = Self::custom_role_base_tools(&sessions)
            .iter()
            .map(|tool| tool.name())
            .collect();
        if !names.contains(&"web_search") {
            names.push("web_search");
        }
        names
    }

    /// Append a web search tool for the configured providers; at most one is registered. An
    /// explicit choice is honoured even when the other key exists; with none, text goes to DeepSeek
    /// and pictures to Exa.
    fn add_web_search_tool(tools: &mut Vec<Box<dyn Tool>>) {
        let provider = CONFIG.web_search_provider();
        let tool = WebSearchTool::from_config(
            provider.as_deref(),
            CONFIG.deepseek_key(),
            CONFIG.exa_key(),
        );
        if let Some(tool) = tool {
            tools.push(Box::new(tool));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run-scoped chrome session tracker for toolset tests — these tests never open a browser.
    fn test_sessions() -> std::sync::Arc<crate::tools::chrome::ChromeRunSessions> {
        std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default())
    }

    /// A trigger's entitlement is the caller's own set, built: it differs where the Assistants do,
    /// identity-bound tools are absent, and neither `custom` nor `reference` is offered.
    #[test]
    fn check_tools_is_the_callers_own_set_minus_what_cannot_be_a_check() {
        let names = |tools: Vec<Box<dyn crate::Tool>>| -> Vec<&'static str> {
            tools.iter().map(|tool| tool.name()).collect()
        };
        let admin = names(Role::check_tools(&AccountTools::admin(), None));
        let guest = names(Role::check_tools(&AccountTools::default(), None));

        for name in [
            "shell",
            "computer",
            "say",
            "show_tab",
            "chrome",
            "config",
            "users",
            "workspace",
        ] {
            assert!(admin.contains(&name), "the admin holds `{name}`");
            assert!(!guest.contains(&name), "a guest does not hold `{name}`");
        }
        for name in ["read", "search", "sleep"] {
            assert!(guest.contains(&name), "a guest holds `{name}`");
        }
        for absent in [
            // Acting on the calling session's own automations, or answering through its channel.
            "automations",
            "agents",
            // Owner-only pairing and messaging, and identity-bound to a live conversation.
            "peers",
            CustomTool::NAME,
            ReferenceTool::NAME,
        ] {
            assert!(!admin.contains(&absent), "`{absent}` is not a check");
            assert!(!guest.contains(&absent), "`{absent}` is not a check");
        }

        // A custom role's own record is the entitlement, so a withheld tool stays out.
        assert_eq!(
            names(Role::check_tools(
                &AccountTools::admin(),
                Some(&["read".to_string(), "computer".to_string()])
            )),
            vec!["read"],
            "a custom role's checks are the tools its record grants, minus what cannot be a check"
        );
    }

    /// The owner's Assistant serves exactly the surviving tree: one door per capability, the four
    /// media tools included.
    #[test]
    fn the_owner_assistant_serves_the_surviving_tree() {
        let ws = crate::workspace::test_ws("tree");
        let mut names: Vec<&str> = Role::Assistant
            .tools(&ws, &AccountTools::admin(), test_sessions())
            .iter()
            .map(|tool| tool.name())
            .collect();
        names.sort_unstable();
        assert_eq!(
            names,
            [
                "agents",
                "automations",
                "chrome",
                "computer",
                "config",
                "custom",
                "debug",
                "edit",
                "hyperframes",
                "image_gen",
                "mcp",
                "peers",
                "photocraft",
                "read",
                "reference",
                "say",
                "search",
                "shell",
                "show_tab",
                "sleep",
                "users",
                "video_gen",
                "workspace",
            ],
            "`web_search` joins where a provider is configured"
        );
    }

    /// A gated built-in is named in a guest's prompt exactly when the account holds it.
    #[test]
    fn a_guest_prompt_names_a_gated_tool_exactly_when_it_is_granted() {
        let ungranted = Role::Assistant.role_description_for(&AccountTools::default());
        for name in crate::tools::custom::GRANTED_BUILTINS {
            let backticked = format!("`{name}`");
            assert!(
                !ungranted.contains(&backticked),
                "an ungranted guest's prompt must not name `{name}`"
            );
            let granted = Role::Assistant
                .role_description_for(&AccountTools::new(false, &[name.to_string()]));
            assert!(
                granted.contains(&backticked),
                "a guest granted `{name}` must be told about it"
            );
            for other in crate::tools::custom::GRANTED_BUILTINS
                .into_iter()
                .filter(|other| *other != name)
            {
                assert!(
                    !granted.contains(&format!("`{other}`")),
                    "granting `{name}` must not describe `{other}`"
                );
            }
        }

        // The owner holds all three unconditionally.
        let admin = Role::Assistant.role_description_for(&AccountTools::admin());
        for name in crate::tools::custom::GRANTED_BUILTINS {
            assert!(
                admin.contains(&format!("`{name}`")),
                "the owner's prompt must name `{name}`"
            );
        }

        // No other role reads a grant list; a custom role has no static prompt at all.
        for role in Role::iter().filter(|role| *role != Role::Assistant && *role != Role::Custom) {
            assert_eq!(
                role.role_description_for(&AccountTools::default()),
                role.role_description(),
                "{}: only the Assistant reads a grant list",
                role.as_str()
            );
        }
    }

    /// A guest's Assistant holds the three gated built-ins exactly when its grant list names them;
    /// the owner holds all three without a grant.
    #[test]
    fn a_guest_holds_the_gated_builtins_only_when_granted() {
        let ws = crate::workspace::test_ws("gated");
        let names = |grants: &[String]| -> Vec<&'static str> {
            Role::Assistant
                .tools(&ws, &AccountTools::new(false, grants), test_sessions())
                .iter()
                .map(|tool| tool.name())
                .collect()
        };

        let ungranted = names(&[]);
        for name in crate::tools::custom::GRANTED_BUILTINS {
            assert!(
                !ungranted.contains(&name),
                "an ungranted guest holds no `{name}`"
            );
        }
        for name in [
            "read",
            "edit",
            "search",
            "files",
            "custom",
            "sleep",
            "automations",
            "hyperframes",
            "photocraft",
        ] {
            assert!(
                ungranted.contains(&name),
                "a guest holds `{name}` without a grant"
            );
        }

        for name in crate::tools::custom::GRANTED_BUILTINS {
            let granted = names(&[name.to_string()]);
            assert!(granted.contains(&name), "a guest granted `{name}` holds it");
            for other in crate::tools::custom::GRANTED_BUILTINS
                .into_iter()
                .filter(|other| *other != name)
            {
                assert!(
                    !granted.contains(&other),
                    "granting `{name}` must not build `{other}`"
                );
            }
        }

        let admin: Vec<&str> = Role::Assistant
            .tools(&ws, &AccountTools::admin(), test_sessions())
            .iter()
            .map(|tool| tool.name())
            .collect();
        for name in crate::tools::custom::GRANTED_BUILTINS {
            assert!(
                admin.contains(&name),
                "the owner holds `{name}` without a grant"
            );
        }
    }

    #[test]
    fn custom_role_tools_are_the_chosen_subset_of_the_admin_set() {
        let catalog = Role::custom_role_tool_catalog();
        assert!(
            catalog.contains(&"sleep"),
            "sleep must be selectable — it is how a role ends a quiet turn"
        );
        assert!(
            catalog.contains(&"chrome"),
            "chrome must be selectable for a custom role"
        );
        let sessions = test_sessions();
        let mut expected: Vec<&str> = Role::assistant_core_tools(&AccountTools::admin(), &sessions)
            .iter()
            .map(|tool| tool.name())
            .filter(|name| !CUSTOM_ROLE_WITHHELD_TOOLS.contains(name))
            .filter(|name| !matches!(*name, CustomTool::NAME | McpTool::NAME))
            .collect();
        expected.push("web_search");
        assert_eq!(
            catalog, expected,
            "the catalogue is the admin set minus {CUSTOM_ROLE_WITHHELD_TOOLS:?} and the \
             dispatcher, plus web_search"
        );
        let all_names: Vec<String> = catalog.iter().map(ToString::to_string).collect();
        let built: Vec<&str> = Role::custom_role_tools(&all_names, &sessions, &[])
            .iter()
            .map(|tool| tool.name())
            .collect();
        // The shared reference is not a grant: every set carries it.
        assert!(
            built
                .iter()
                .all(|name| *name == "reference" || catalog.contains(name)),
            "nothing outside the catalog may be built: {built:?}"
        );
        for name in &catalog {
            // `web_search` is offered before a provider is configured and builds only once one is.
            if *name == "web_search" {
                continue;
            }
            assert!(built.contains(name), "'{name}' must build");
        }

        let chosen = Role::custom_role_tools(
            &[
                "read".to_string(),
                "sleep".to_string(),
                "not-a-tool".to_string(),
                // A stored entry naming the retired renderer: the registry no longer builds it.
                "rasterize".to_string(),
            ],
            &sessions,
            &[],
        );
        let mut chosen_names: Vec<&str> = chosen.iter().map(|tool| tool.name()).collect();
        chosen_names.sort_unstable();
        assert_eq!(chosen_names, vec!["read", "reference", "sleep"]);
        let empty: Vec<&str> = Role::custom_role_tools(&[], &sessions, &[])
            .iter()
            .map(|tool| tool.name())
            .collect();
        assert_eq!(
            empty,
            ["reference"],
            "a record granting nothing builds nothing but the shared reference"
        );

        // Computer use stays with the administrator's Assistant: the record keeps the grant,
        // nothing builds.
        assert!(
            !catalog.contains(&"computer"),
            "computer use must not be offered to a custom role"
        );
        let granted = |entries: &[&str]| -> Vec<String> {
            let entries: Vec<String> = entries.iter().map(|s| (*s).to_string()).collect();
            Role::custom_role_tools(&entries, &sessions, &[])
                .iter()
                .map(|tool| tool.name().to_string())
                .filter(|name| name != "reference")
                .collect()
        };
        assert!(
            granted(&["computer"]).is_empty(),
            "a stored `computer` grant must build nothing"
        );
        assert_eq!(
            granted(&["read", "computer"]),
            vec!["read"],
            "the withheld entry costs the record nothing else"
        );

        assert!(
            !catalog.contains(&CustomTool::NAME),
            "the dispatcher is not a grantable tool"
        );
        assert!(
            !granted(&["custom"]).contains(&CustomTool::NAME.to_string()),
            "a bare `custom` entry must build no dispatcher"
        );
        assert!(
            granted(&["custom:weather"]).contains(&CustomTool::NAME.to_string()),
            "one named script must build the dispatcher"
        );
        assert_eq!(
            granted(&["custom:weather", "read"]),
            vec!["read", "custom"],
            "the dispatcher sits beside the other granted tools"
        );
        assert_eq!(
            granted(&["custom:weather", "mcp:weather", "read"]),
            vec!["read", "custom", "mcp"],
            "the MCP dispatcher follows `custom`, whose position the prompt cache was built on"
        );
    }

    #[test]
    fn granted_dispatch_tools_offer_exactly_the_granted_kinds() {
        let sessions = test_sessions();
        let granted = |entries: &[&str]| {
            let entries: Vec<String> = entries.iter().map(|s| (*s).to_string()).collect();
            Role::custom_role_tools(&entries, &sessions, &[])
        };
        let props =
            |tools: &[Box<dyn Tool>], name: &str| -> serde_json::Map<String, serde_json::Value> {
                let tool = tools
                    .iter()
                    .find(|t| t.name() == name)
                    .unwrap_or_else(|| panic!("'{name}' must build"));
                tool.parameters_schema()["properties"]
                    .as_object()
                    .cloned()
                    .unwrap_or_default()
            };
        let deep = granted(&["agents:research:deep"]);
        let research = props(&deep, "agents");
        assert_eq!(
            research["analysis"]["enum"],
            serde_json::json!(["deep"]),
            "a one-depth holder declares the depth it holds: {research:?}"
        );
        assert!(
            research.get("workspace").is_none(),
            "the deep depth takes no folder: {research:?}"
        );
        assert!(
            research.get("addressee").is_none(),
            "a research-only holder addresses no conversation: {research:?}"
        );
        let both = granted(&["agents:research:quick,research:deep"]);
        assert_eq!(
            props(&both, "agents")["analysis"]["enum"],
            serde_json::json!(["quick", "deep"])
        );
        let branches = granted(&["agents:send:branch,send:role"]);
        let agents = props(&branches, "agents");
        assert_eq!(
            agents["addressee"]["enum"],
            serde_json::json!(["branch", "role"]),
            "only the granted addressees are offered: {agents:?}"
        );
        assert!(
            agents.contains_key("branch"),
            "a branch or role send takes a branch name: {agents:?}"
        );
        assert!(
            agents.contains_key("name"),
            "a role send takes its role name: {agents:?}"
        );
        assert!(
            agents.contains_key("workspace"),
            "a branch or role send takes a folder: {agents:?}"
        );
        assert!(
            agents.get("analysis").is_none(),
            "no research grant, no analysis argument: {agents:?}"
        );
        let manager = granted(&["agents:send:manager"]);
        let agents = props(&manager, "agents");
        assert_eq!(
            agents["addressee"]["enum"],
            serde_json::json!(["manager"]),
            "a manager-only holder declares the choice it holds: {agents:?}"
        );
        assert!(
            agents.contains_key("workspace"),
            "a manager-only send names its workspace: {agents:?}"
        );
        assert!(
            agents.get("branch").is_none() && agents.get("name").is_none(),
            "no branch or role kind, no `branch`/`name`: {agents:?}"
        );
        let bare = granted(&["agents"]);
        assert_eq!(
            props(&bare, "agents")["action"]["enum"],
            serde_json::json!(["send", "list"]),
            "a bare entry is the narrowest kind, and every holder may list"
        );
        let legacy = granted(&["agents:list"]);
        assert_eq!(
            props(&legacy, "agents")["action"]["enum"],
            serde_json::json!(["list"]),
            "a stored `agents:list` grant still builds the tool with its list"
        );
    }

    /// A custom role assigned to an account reaches that account's assistant even when its own
    /// record grants no `agents` kinds.
    #[test]
    fn an_assigned_custom_role_builds_agents_to_reach_the_assistant_back() {
        let sessions = test_sessions();
        let assigned = vec!["guest".to_string()];
        let tools = Role::custom_role_tools(&[], &sessions, &assigned);
        let agents = tools
            .iter()
            .find(|tool| tool.name() == "agents")
            .expect("an assigned custom role holds `agents` for its reply reach");
        let schema = agents.parameters_schema();
        let properties = &schema["properties"];
        assert_eq!(
            properties["action"]["enum"],
            serde_json::json!(["send", "list"])
        );
        assert_eq!(
            properties["addressee"]["enum"],
            serde_json::json!(["assistant"])
        );
    }

    #[test]
    fn assistant_toolset_gates_admin_tools() {
        // The Assistant toolset must differ by whether the triggering account is the admin: a
        // guest's has no shell/send/computer, the admin's does.
        let ws = crate::workspace::test_ws("test");
        // The guest holds `agents` when granted, so the `place` comparison is between the two
        // variants.
        let guest = crate::Role::Assistant.tools(
            &ws,
            &AccountTools::new(false, &["agents".to_string()]),
            test_sessions(),
        );
        let admin = crate::Role::Assistant.tools(&ws, &AccountTools::admin(), test_sessions());

        // `computer` and `chrome` are admin-only wherever the platform can serve them.
        for &name in &["shell", "computer", "chrome", "peers"] {
            assert!(
                !guest.iter().any(|t| t.name() == name),
                "a guest's Assistant toolset must not contain '{name}'"
            );
            assert!(
                admin.iter().any(|t| t.name() == name),
                "the admin's Assistant toolset must contain '{name}'"
            );
        }
        // `agents` is the one dispatch surface: both Assistants hold it when granted.
        assert!(
            guest.iter().any(|t| t.name() == "agents"),
            "a guest granted bare `agents` holds the tool (list-only)"
        );
        // `files` is the guest's alone: the admin's Assistant moves files with its shell.
        assert!(
            guest.iter().any(|t| t.name() == "files"),
            "a guest's Assistant needs `files`: it has no shell to arrange its own files"
        );
        assert!(
            !admin.iter().any(|t| t.name() == "files"),
            "the admin's Assistant must not advertise `files` — its shell already moves files"
        );
        // The `for` and `extract` arguments are the admin's alone: the admin's `agents`
        // advertises them, the guest's does not.
        let advertises = |tools: &[Box<dyn Tool>], name: &str, key: &str| {
            tools.iter().find(|t| t.name() == name).is_some_and(|t| {
                t.parameters_schema()["properties"]
                    .as_object()
                    .is_some_and(|props| props.contains_key(key))
            })
        };
        assert!(
            advertises(&admin, "agents", "for") && advertises(&admin, "agents", "extract"),
            "the admin's Assistant must advertise `for` and `extract` on `agents`"
        );
        assert!(
            !advertises(&guest, "agents", "for") && !advertises(&guest, "agents", "extract"),
            "a guest's Assistant must not advertise `for` or `extract`"
        );
    }

    /// One row per specially-restricted tool: it reaches exactly the roles its predicate names.
    #[test]
    fn restricted_tools_reach_only_the_roles_that_may_hold_them() {
        fn admin_assistant(role: crate::Role, is_admin: bool) -> bool {
            role == crate::Role::Assistant && is_admin
        }
        fn any_assistant(role: crate::Role, _is_admin: bool) -> bool {
            role == crate::Role::Assistant
        }
        fn guest_assistant(role: crate::Role, is_admin: bool) -> bool {
            role == crate::Role::Assistant && !is_admin
        }
        fn assistant_or_manager(role: crate::Role, _is_admin: bool) -> bool {
            matches!(role, crate::Role::Assistant | crate::Role::Manager)
        }
        fn admin_assistant_or_analyst(role: crate::Role, is_admin: bool) -> bool {
            role == crate::Role::Analyst || (role == crate::Role::Assistant && is_admin)
        }

        /// A tool name and the roles that may hold it.
        type Rule = (&'static str, fn(crate::Role, bool) -> bool);

        let ws = crate::workspace::test_ws("test");
        let rules: Vec<Rule> = vec![
            ("config", admin_assistant),
            ("chrome", admin_assistant_or_analyst),
            ("users", admin_assistant),
            ("peers", admin_assistant),
            ("debug", admin_assistant),
            ("workspace", admin_assistant),
            ("computer", admin_assistant),
            ("custom", any_assistant),
            // PhotoCraft holds no path boundary, so its access rule is the whole gate: every
            // Assistant and no pipeline role.
            ("photocraft", any_assistant),
            ("files", guest_assistant),
            ("sleep", assistant_or_manager),
            ("say", admin_assistant),
            ("show_tab", admin_assistant),
        ];
        for (name, may_hold) in rules {
            for role in Role::iter() {
                for is_admin in [false, true] {
                    let has = role
                        .tools(&ws, &AccountTools::new(is_admin, &[]), test_sessions())
                        .iter()
                        .any(|t| t.name() == name);
                    assert_eq!(
                        has,
                        may_hold(role, is_admin),
                        "{}{} `{name}` availability",
                        role.as_str(),
                        if is_admin { " (admin)" } else { "" }
                    );
                }
            }
        }
        assert!(
            !Role::custom_role_tool_catalog().contains(&"say"),
            "a custom role must not be offered the voice"
        );
        assert!(
            !Role::custom_role_tool_catalog().contains(&"show_tab"),
            "a custom role must not be offered the browser raise"
        );
        assert!(
            !Role::custom_role_tool_catalog().contains(&"config"),
            "a custom role must not be offered the admin settings surface"
        );
        assert!(
            !Role::custom_role_tool_catalog().contains(&"users"),
            "a custom role must not be offered the admin accounts surface"
        );
        assert!(
            !Role::custom_role_tool_catalog().contains(&"peers"),
            "a custom role must not be offered the admin peers surface"
        );
        assert!(
            Role::custom_role_tool_catalog().contains(&"photocraft"),
            "a custom role's base must hold `photocraft`"
        );
        // `edit` reaches the writing roles: both Assistants and the Engineer/Worker core sets.
        for role in Role::iter() {
            for is_admin in [false, true] {
                let holds = role
                    .tools(&ws, &AccountTools::new(is_admin, &[]), test_sessions())
                    .iter()
                    .any(|t| t.name() == "edit");
                assert_eq!(
                    holds,
                    matches!(
                        role,
                        crate::Role::Assistant
                            | crate::Role::Engineer
                            | crate::Role::Worker
                            | crate::Role::Manager
                    ),
                    "{} `edit` availability",
                    role.as_str()
                );
            }
        }
    }

    /// The roles that hold `agents` build the schema their grant kind gives them: the new
    /// `send`/`research`/`list` surface, with only the addressees and depths each role holds.
    #[test]
    fn role_tool_sets_build_the_agents_schema_their_kind_holds() {
        let ws = crate::workspace::test_ws("agents_schema");
        let sessions = test_sessions();
        let props = |role: crate::Role, account: &AccountTools| -> serde_json::Value {
            role.tools(&ws, account, std::sync::Arc::clone(&sessions))
                .into_iter()
                .find(|tool| tool.name() == "agents")
                .unwrap_or_else(|| panic!("{} holds agents", role.as_str()))
                .parameters_schema()["properties"]
                .clone()
        };

        let admin = props(crate::Role::Assistant, &AccountTools::admin());
        assert_eq!(
            admin["addressee"]["enum"],
            serde_json::json!(["assistant", "branch", "manager", "role"])
        );
        assert_eq!(
            admin["analysis"]["enum"],
            serde_json::json!(["quick", "deep"])
        );
        assert!(admin.get("for").is_some());
        assert!(admin.get("extract").is_some());

        let manager = props(crate::Role::Manager, &AccountTools::default());
        // A manager conversation does not address a manager.
        assert_eq!(
            manager["addressee"]["enum"],
            serde_json::json!(["branch", "role"])
        );
        assert!(manager.get("analysis").is_some());

        let engineer = props(crate::Role::Engineer, &AccountTools::default());
        assert_eq!(engineer["addressee"]["enum"], serde_json::json!(["branch"]));
        assert!(engineer.get("analysis").is_some());

        let maintainer = props(crate::Role::Maintainer, &AccountTools::default());
        assert!(maintainer.get("addressee").is_none());
        assert!(maintainer.get("analysis").is_some());

        for role in [
            crate::Role::Worker,
            crate::Role::Qa,
            crate::Role::Reviewer,
            crate::Role::Analyst,
            crate::Role::Discovery,
            crate::Role::Sanitation,
        ] {
            assert!(
                role.tools(
                    &ws,
                    &AccountTools::default(),
                    std::sync::Arc::clone(&sessions)
                )
                .iter()
                .all(|tool| tool.name() != "agents"),
                "{} does not hold agents",
                role.as_str()
            );
        }
    }

    /// The Manager's read/edit/search are bound to its workspace's plans folder: outside paths and
    /// http(s) addresses are refused, edits inside land in the plans folder, and search sees only
    /// plan files.
    #[tokio::test]
    async fn manager_plans_tools_are_confined_to_the_plans_folder() {
        let dir = tempfile::TempDir::new().unwrap();
        let name = format!("plans_role_{}", crate::generate_id());
        let ws = crate::workspace::test_ws_named(&dir.path().to_string_lossy(), &name);
        let plans = crate::plans::ensure(&name).await.unwrap();
        std::fs::write(plans.join("draft.md"), "PLANS_TOKEN inside").unwrap();
        let outside = dir.path().join("outside.md");
        std::fs::write(&outside, "OUTSIDE_TOKEN secret").unwrap();

        let tools = Role::Manager.tools(&ws, &AccountTools::default(), test_sessions());
        let tool = |tool_name: &str| {
            tools
                .iter()
                .find(|tool| tool.name() == tool_name)
                .expect("the Manager holds the tool")
        };
        let read = tool("read");
        let edit = tool("edit");
        let search = tool("search");

        let err = read
            .execute(&ws, serde_json::json!({"path": outside.to_string_lossy()}))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("forbidden") && err.contains("plans folder"),
            "an absolute outside path is refused: {err}"
        );
        let err = read
            .execute(&ws, serde_json::json!({"path": "../outside.md"}))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("plans folder"), "{err}");
        let err = read
            .execute(&ws, serde_json::json!({"path": "https://example.com"}))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("http(s)") && err.contains("plans folder"),
            "an http(s) address is refused without reaching the network: {err}"
        );

        edit.execute(
            &ws,
            serde_json::json!({"action": "create", "path": "new_plan.md", "content": "NEW_PLAN"}),
        )
        .await
        .expect("an edit inside the plans folder succeeds");
        assert!(plans.join("new_plan.md").is_file());
        let err = edit
            .execute(
                &ws,
                serde_json::json!({
                    "action": "create",
                    "path": outside.to_string_lossy(),
                    "content": "x"
                }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("forbidden") && err.contains("plans folder"),
            "an edit outside the plans folder is refused: {err}"
        );

        let out = search
            .execute(&ws, serde_json::json!({"mode": "exact", "query": "TOKEN"}))
            .await
            .expect("exact search over the plans folder");
        assert!(out.contains("draft.md"), "{out}");
        assert!(!out.contains("outside.md"), "{out}");
        crate::plans::remove(&name).await.unwrap();
    }
}
