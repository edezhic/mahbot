//! The tool registry: every tool the product can offer, keyed by the name the model calls.
//!
//! A tool is a registration: its name and the factory that builds it. The built-in order is kept
//! exactly, because the model's prompt-cache prefix depends on it.
//!
//! A tool needing the run's workspace, the holder list or the chrome tracker cannot be built from a
//! [`ToolGrant`] alone: the ticket tools, `chrome`, `reference`, the held `custom` dispatcher and
//! the configuration-gated `web_search` stay composed in [`crate::agent::role`] — a factory taking
//! the whole agent would make the registry a second role table. Everything else is registered here.

use std::sync::{Mutex, Once};

use crate::Role;
use crate::Tool;
use crate::util::UnwrapPoison;

use super::path::PathAccess;
use super::shell::ShellMode;
use super::{
    AgentsTool, AutomationsTool, ComputerTool, ConfigTool, CustomTool, DebugTool, EditTool,
    FilesTool, HyperframesTool, ImageGenTool, McpTool, PhotocraftTool, ReportGapTool, SayTool,
    SearchArchivedTicketsTool, SearchTool, ShellTool, ShowTabTool, SleepTool, StrayProcessesTool,
    VideoGenTool, WorkspaceTool,
};

/// One tool the product can offer: the name the model calls and the factory that builds it.
pub struct Registration {
    pub name: &'static str,
    pub build: fn(ToolGrant) -> Box<dyn Tool>,
}

/// What a role asks for: the plain tool, or the variant the role uses. A tool with only one form
/// ignores the grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolGrant {
    Default,
    ShellFull,
    ShellReadOnly,
    /// Any path (the admin's Assistant).
    PathUnrestricted,
    PathWorkspace,
    /// `read` under the general allowlist (pipeline roles).
    PathAllowlisted,
    /// `agents` for `role`: the Engineer's worker dispatch plus research, the Maintainer's and
    /// Manager's research, or the owner's Assistant's full surface. A custom role's and a guest's
    /// `agents` are built from their own records, not from this grant.
    Agents(Role),
}

/// The registered tools, in registration order.
static REGISTRY: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

static INIT: Once = Once::new();

/// Add a registration, or replace the one under the same name: the name is the key.
pub fn register(registration: Registration) {
    let mut registry = REGISTRY.lock().unwrap_poison();
    if let Some(existing) = registry
        .iter_mut()
        .find(|existing| existing.name == registration.name)
    {
        *existing = registration;
        return;
    }
    registry.push(registration);
}

/// Register the built-ins once, on first use.
pub fn init_global() {
    INIT.call_once(|| {
        fn add(name: &'static str, build: fn(ToolGrant) -> Box<dyn Tool>) {
            register(Registration { name, build });
        }
        add("automations", |_| Box::new(AutomationsTool::new()));
        add("agents", build_agents);
        add("shell", build_shell);
        add("edit", build_edit);
        add("search", |_| Box::new(SearchTool));
        add("stray_processes", |_| Box::new(StrayProcessesTool));
        add("sleep", |_| Box::new(SleepTool));
        add("image_gen", |_| Box::new(ImageGenTool));
        add("video_gen", |_| Box::new(VideoGenTool));
        add("hyperframes", build_hyperframes);
        add("photocraft", |_| Box::new(PhotocraftTool));
        add("files", |_| Box::new(FilesTool));
        add("report_gap", |_| Box::new(ReportGapTool));
        add("custom", |_| Box::new(CustomTool::for_account()));
        add("computer", |_| Box::new(ComputerTool));
        add("show_tab", |_| Box::new(ShowTabTool));
        add("config", |_| Box::new(ConfigTool));
        add("debug", |_| Box::new(DebugTool));
        add("workspace", |_| Box::new(WorkspaceTool));
        add("say", |_| Box::new(SayTool));
        add("search_archived_tickets", |_| {
            Box::new(SearchArchivedTicketsTool)
        });
        // The account-scoped dispatcher is composed in `agent::role`; this registration only makes
        // the name a known built-in. The instance it builds reaches nothing.
        add("mcp", |_| Box::new(McpTool::granted(Vec::new())));
    });
}

/// Build the tool registered under `name`, in the variant `grant` asks for; `None` when there is no
/// such registration.
#[must_use]
pub fn build(name: &str, grant: ToolGrant) -> Option<Box<dyn Tool>> {
    init_global();
    // The factory is copied out of the lock before it runs: a constructor consulting the registry
    // would deadlock on a mutex std does not make reentrant.
    let build = {
        let registry = REGISTRY.lock().unwrap_poison();
        registry
            .iter()
            .find(|registration| registration.name == name)
            .map(|registration| registration.build)?
    };
    Some(build(grant))
}

/// Every registered tool's name, in registration order. Read by
/// [`crate::agent::role::builtin_tool_names`], which refuses an account grant naming any built-in
/// outside [`crate::tools::custom::GRANTED_BUILTINS`], and by the grant surface's test that its
/// classification covers the whole registry.
pub(crate) fn names() -> Vec<&'static str> {
    init_global();
    REGISTRY
        .lock()
        .unwrap_poison()
        .iter()
        .map(|registration| registration.name)
        .collect()
}

fn build_shell(grant: ToolGrant) -> Box<dyn Tool> {
    let mode = match grant {
        ToolGrant::ShellFull => ShellMode::Full,
        _ => ShellMode::ReadOnly,
    };
    Box::new(ShellTool::new(mode))
}

fn build_edit(grant: ToolGrant) -> Box<dyn Tool> {
    let tool = match grant {
        ToolGrant::PathUnrestricted => EditTool::new(PathAccess::Unrestricted),
        _ => EditTool::confined(),
    };
    Box::new(tool)
}

fn build_hyperframes(grant: ToolGrant) -> Box<dyn Tool> {
    Box::new(HyperframesTool::new(path_access(grant)))
}

/// The access a path-scoped tool gets from its grant.
pub(crate) fn path_access(grant: ToolGrant) -> PathAccess {
    match grant {
        ToolGrant::PathUnrestricted => PathAccess::Unrestricted,
        ToolGrant::PathAllowlisted => PathAccess::Allowlisted,
        _ => PathAccess::Workspace,
    }
}

fn build_agents(grant: ToolGrant) -> Box<dyn Tool> {
    match grant {
        ToolGrant::Agents(Role::Engineer) => Box::new(AgentsTool::engineer()),
        ToolGrant::Agents(Role::Maintainer) => Box::new(AgentsTool::maintainer()),
        ToolGrant::Agents(Role::Manager) => Box::new(AgentsTool::manager()),
        ToolGrant::Agents(Role::Assistant) => Box::new(AgentsTool::admin()),
        ToolGrant::Agents(
            Role::Analyst
            | Role::Worker
            | Role::Qa
            | Role::Reviewer
            | Role::Discovery
            | Role::Sanitation
            | Role::Custom,
        ) => unreachable!("these roles never build `agents` from the registry"),
        ToolGrant::Default
        | ToolGrant::ShellFull
        | ToolGrant::ShellReadOnly
        | ToolGrant::PathUnrestricted
        | ToolGrant::PathWorkspace
        | ToolGrant::PathAllowlisted => unreachable!("only an agents grant builds `agents`"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// Every name is registered once, and the entry under a name builds a tool answering to it.
    #[test]
    fn every_registered_tool_builds_and_keeps_its_key() {
        let names = names();
        let mut seen = HashSet::new();
        for name in &names {
            assert!(seen.insert(*name), "`{name}` is registered twice");
            let grant = if *name == "agents" {
                ToolGrant::Agents(Role::Assistant)
            } else {
                ToolGrant::Default
            };
            let tool = build(name, grant)
                .unwrap_or_else(|| panic!("`{name}` is registered but does not build"));
            assert_eq!(tool.name(), *name);
        }
    }
}
