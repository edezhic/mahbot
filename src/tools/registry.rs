//! The tool registry: every tool the product can offer, in one place, keyed by the name the
//! model calls.
//!
//! A tool used to be reachable only through a closed `match` over the role, so nothing could be
//! added without editing the crate. Here a tool is a registration: its name and the factory that
//! builds it. The role's set is assembled from the registry, and the built-in order is kept exactly,
//! because the model's prompt-cache prefix depends on it.
//!
//! Not every tool can be a registration. A tool whose construction needs the run's workspace, the
//! assembled holder list or the run-scoped chrome tracker cannot be built from a [`ToolGrant`]
//! alone — the ticket tools, `chrome`, `reference`, the held `custom` dispatcher and the
//! configuration-gated `web_search` stay composed in [`crate::agent::role`]. Everything else is
//! registered here, and [`crate::agent::role`] resolves those entries through [`build`], so a
//! change to a registration reaches every role without a second edit. The split is deliberate:
//! the alternative is a factory that takes the whole agent, which would make the registry a second
//! role table.

use std::sync::{Mutex, Once};

use crate::Role;
use crate::Tool;
use crate::util::UnwrapPoison;

use super::analyze::DispatchMode;
use super::path::PathAccess;
use super::shell::ShellMode;
use super::{
    AddAutomationTool, AnalyzeTool, ComputerTool, CustomTool, DocumentTool, EditTool, FilesTool,
    HyperframesTool, ImageGenTool, ListAutomationsTool, MahbotConfigTool, MahbotDebugTool,
    PhotocraftTool, RasterizeTool, ReadTool, RemoveAutomationTool, ReportGapTool, SayTool,
    SearchArchivedTicketsTool, SearchTool, SendTool, ShellTool, ShowTabTool, SleepTool,
    StrayProcessesTool, VideoGenTool, WorkspaceTool,
};

/// One tool the product can offer: the name the model calls and the factory that builds it.
pub struct Registration {
    pub name: &'static str,
    pub build: fn(ToolGrant) -> Box<dyn Tool>,
}

/// What a role asks for: the plain tool, or the variant the role uses.
///
/// The variants are the axes the closed role match used to spell with constructors: the shell's
/// mode, a path-scoped tool's access, the dispatch tools' caller and mode, and the `send` addressee
/// set. A tool that has only one form ignores the grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolGrant {
    /// The tool's plain form.
    Default,
    /// `shell` with the unrestricted command surface.
    ShellFull,
    /// `shell` restricted to read-only commands.
    ShellReadOnly,
    /// A path-scoped tool reaching any path the shell could name (the admin's Assistant).
    PathUnrestricted,
    /// A path-scoped tool confined to the caller's workspace.
    PathWorkspace,
    /// `read` under the general allowlist (the pipeline roles).
    PathAllowlisted,
    /// `analyze` for the Engineer: synchronous, quick only.
    AnalyzeSyncEngineer,
    /// `analyze` for the Maintainer: synchronous, quick only.
    AnalyzeSyncMaintainer,
    /// `analyze` for the Manager: asynchronous, quick only.
    AnalyzeAsyncManager,
    /// `analyze` for the admin's Assistant: asynchronous, both depths, `place`.
    AnalyzeAdmin,
    /// `analyze` for a guest's Assistant: asynchronous, quick only.
    AnalyzeGuest,
    /// `send` for the Engineer: synchronous, the worker only.
    SendEngineer,
    /// `send` for the admin's Assistant: asynchronous, every addressee.
    SendAdmin,
}

/// The registered tools, in registration order.
static REGISTRY: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

/// Registers the built-ins once, on first use.
static INIT: Once = Once::new();

/// Add a registration, or replace the one under the same name. Idempotent by name: the name is the
/// key, so a second registration under it is an update rather than a duplicate.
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

/// Register the built-in tools once. Called on first use, so a caller never has to remember to.
pub fn init_global() {
    INIT.call_once(|| {
        fn add(name: &'static str, build: fn(ToolGrant) -> Box<dyn Tool>) {
            register(Registration { name, build });
        }
        add("add_automation", |_| Box::new(AddAutomationTool));
        add("list_automations", |_| Box::new(ListAutomationsTool));
        add("remove_automation", |_| Box::new(RemoveAutomationTool));
        add("analyze", build_analyze);
        add("send", build_send);
        add("shell", build_shell);
        add("read", build_read);
        add("edit", build_edit);
        add("search", |_| Box::new(SearchTool));
        add("stray_processes", |_| Box::new(StrayProcessesTool));
        add("sleep", |_| Box::new(SleepTool));
        add("image_gen", |_| Box::new(ImageGenTool));
        add("video_gen", |_| Box::new(VideoGenTool));
        add("rasterize", build_rasterize);
        add("document", build_document);
        add("hyperframes", build_hyperframes);
        add("photocraft", |_| Box::new(PhotocraftTool));
        add("files", |_| Box::new(FilesTool));
        add("report_gap", |_| Box::new(ReportGapTool));
        add("custom", |_| Box::new(CustomTool::for_account()));
        add("computer", |_| Box::new(ComputerTool));
        add("show_tab", |_| Box::new(ShowTabTool));
        add("mahbot_config", |_| Box::new(MahbotConfigTool));
        add("mahbot_debug", |_| Box::new(MahbotDebugTool));
        add("workspace", |_| Box::new(WorkspaceTool));
        add("say", |_| Box::new(SayTool));
        add("search_archived_tickets", |_| {
            Box::new(SearchArchivedTicketsTool)
        });
    });
}

/// Build the tool registered under `name`, in the variant `grant` asks for. `None` when no tool is
/// registered under that name.
#[must_use]
pub fn build(name: &str, grant: ToolGrant) -> Option<Box<dyn Tool>> {
    init_global();
    // The factory is copied out of the lock before it runs: a constructor that ever consults the
    // registry would otherwise deadlock on a mutex std does not make reentrant.
    let build = {
        let registry = REGISTRY.lock().unwrap_poison();
        registry
            .iter()
            .find(|registration| registration.name == name)
            .map(|registration| registration.build)?
    };
    Some(build(grant))
}

/// Every registered tool's name, in registration order. Read by the grant surface's built-in check
/// ([`crate::agent::role::builtin_tool_names`]), which refuses an account grant naming any built-in
/// outside [`crate::tools::custom::GRANTED_BUILTINS`], and by the two consistency tests
/// ([`crate::tools::grants`]' classification of which tools write the tree, and this module's own
/// order check).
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

fn build_read(grant: ToolGrant) -> Box<dyn Tool> {
    let tool = match grant {
        ToolGrant::PathUnrestricted => ReadTool::new(PathAccess::Unrestricted),
        ToolGrant::PathWorkspace => ReadTool::new(PathAccess::Workspace),
        _ => ReadTool::general(),
    };
    Box::new(tool)
}

fn build_edit(grant: ToolGrant) -> Box<dyn Tool> {
    let tool = match grant {
        ToolGrant::PathUnrestricted => EditTool::new(PathAccess::Unrestricted),
        _ => EditTool::confined(),
    };
    Box::new(tool)
}

fn build_rasterize(grant: ToolGrant) -> Box<dyn Tool> {
    Box::new(RasterizeTool::new(path_access(grant)))
}

fn build_document(grant: ToolGrant) -> Box<dyn Tool> {
    Box::new(DocumentTool::new(path_access(grant)))
}

fn build_hyperframes(grant: ToolGrant) -> Box<dyn Tool> {
    Box::new(HyperframesTool::new(path_access(grant)))
}

/// The access a media/document tool gets: the admin's Assistant reaches any path, everyone else
/// stays in the workspace. `Allowlisted` reads as `Workspace` for writes, so it is not a third
/// answer here.
fn path_access(grant: ToolGrant) -> PathAccess {
    match grant {
        ToolGrant::PathUnrestricted => PathAccess::Unrestricted,
        _ => PathAccess::Workspace,
    }
}

fn build_analyze(grant: ToolGrant) -> Box<dyn Tool> {
    let tool = match grant {
        ToolGrant::AnalyzeSyncEngineer => AnalyzeTool::new(DispatchMode::Sync, Role::Engineer),
        ToolGrant::AnalyzeSyncMaintainer => AnalyzeTool::new(DispatchMode::Sync, Role::Maintainer),
        ToolGrant::AnalyzeAsyncManager => AnalyzeTool::new(DispatchMode::Async, Role::Manager),
        ToolGrant::AnalyzeAdmin => AnalyzeTool::admin(Role::Assistant),
        _ => AnalyzeTool::new(DispatchMode::Async, Role::Assistant),
    };
    Box::new(tool)
}

fn build_send(grant: ToolGrant) -> Box<dyn Tool> {
    let tool = match grant {
        ToolGrant::SendAdmin => SendTool::admin(Role::Assistant),
        _ => SendTool::engineer(),
    };
    Box::new(tool)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// The registry is a keyed table, not a list: every name is registered once, and the entry
    /// under a name builds a tool that answers to that same name. A mismatch would make the model
    /// call a tool the dispatcher cannot find.
    #[test]
    fn every_registered_tool_builds_and_keeps_its_key() {
        let names = names();
        let mut seen = HashSet::new();
        for name in &names {
            assert!(seen.insert(*name), "`{name}` is registered twice");
            let tool = build(name, ToolGrant::Default)
                .unwrap_or_else(|| panic!("`{name}` is registered but does not build"));
            assert_eq!(tool.name(), *name);
        }
    }
}
