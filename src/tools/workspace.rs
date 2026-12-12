//! The admin's own view into the managed workspaces: list them, add one (which activates
//! it), inspect one, delete one, freeze/unfreeze their pipelines, switch maintenance on or
//! off, restart discovery, write their diagnostics commands, read and change
//! their profile, make one the active project, read a board and a single ticket, and leave a
//! clarification note on a ticket.
//!
//! The detail of that surface is not here: every action and every field is documented in the
//! `reference` action ([`crate::settings::reference`], the same text `mahbot config reference`
//! prints), so the standing description stays small and every field's description stays short.
//!
//! It manages no board. Adding a managed workspace activates it; the desktop itself moves
//! the active project when the active one is deleted, and onto a project at start-up
//! whenever the stored one no longer exists.
use anyhow::anyhow;
use async_trait::async_trait;
use serde_json::json;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::pipeline::board::{TicketPhase, store as board_store};
use crate::tools::ToolAnswer;
use crate::tools::ticket::{GET_TICKET_COMMENT_MAX, GET_TICKET_DESC_MAX, GET_TICKET_LAST_N_FULL};
use crate::workspace::WorkspaceStore;
use crate::workspace_profile;
use crate::workspace_profile::{Profile, Runs, Slot, SlotRole};
use crate::{Role, Tool, Workspace, WorkspaceStatus};

/// The tool's own byte budget, needed because the framework's ~5 KB tool-output truncation is
/// off for it (see [`WorkspaceTool::preserve_full_output`]): the `board` listing and the
/// shortened `ticket` view bound themselves, and a byte cap is required alongside
/// `BOARD_LINE_LIMIT` because a title, a description and a comment are all unbounded.
/// `ticket` with `full: true` is deliberately exempt.
const OUTPUT_BYTE_LIMIT: usize = 24_000;
const BOARD_LINE_LIMIT: usize = 100;

/// The most of one criteria text the profile read-back prints. A longer text is omitted whole with
/// a pointer to where the owner reads it, rather than cut short. The answer itself is delivered
/// whole on every surface, so this is a context-cost choice, not a truncation guard: one answer
/// should not carry two lists at their 20 KB bound.
const CRITERIA_SHOWN_BYTES: usize = 1_800;

/// What an action that covers the whole managed set answers when there is none — one
/// wording, so `list` and a fleet-wide pause say the same thing.
const NO_WORKSPACE: &str = "No managed workspaces exist.";

/// The `workspace` tool: the admin's project view and the settings of each project —
/// `reference`, `list`, `show`, `add`, `delete`, `pause`, `resume`, `maintenance`,
/// `rediscover`, `rediscover_diagnostics`, `set_diagnostics`, `use`, `profile`,
/// `confirm_profile`, `set_profile`, `reset_profile`, `board`, `ticket`, `comment`.
pub(crate) struct WorkspaceTool;

/// This tool's schema, built once: [`Tool::parameters_schema`] hands out a copy, and the
/// unknown-field guard reads the same list without rebuilding it on every call.
fn schema() -> &'static serde_json::Value {
    static SCHEMA: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(build_schema);
    &SCHEMA
}

/// Every action the tool serves, in the order the struct doc lists them.
const ACTIONS: [&str; 19] = [
    "reference",
    "list",
    "show",
    "add",
    "delete",
    "pause",
    "resume",
    "maintenance",
    "rediscover",
    "rediscover_diagnostics",
    "set_diagnostics",
    "use",
    "profile",
    "confirm_profile",
    "set_profile",
    "reset_profile",
    "board",
    "ticket",
    "comment",
];

/// The profile fields' descriptions, shared by the `workspace` and `config` schemas: one text for
/// the one setting, whichever tool the assistant reaches it through. The stage field names the
/// staffable stages themselves, so the schema cannot advertise one the profile does not have.
pub(crate) fn stage_field() -> String {
    format!(
        "The stage whose staffing changes: {} — passed with `role` or `criteria`.",
        Slot::staffable_words()
    )
}
pub(crate) const ROLE_FIELD: &str = "Who staffs the stage: `builtin` for the shipped role, \
                                     `none` to drop the reviewer, or one of your custom roles by \
                                     name.";
pub(crate) const CRITERIA_FIELD: &str = "The criteria the reviewer or tester judges by — \
                                         replaces the shipped list; empty restores it.";

fn build_schema() -> serde_json::Value {
    let fields = json!({
        "action": {
            "type": "string",
            "enum": ACTIONS,
            "description": "The operation; its `reference` action lists every one."
        },
        "workspace": {
            "type": "string",
            "description": "The managed workspace, spelled as `list` spells it."
        },
        "name": {
            "type": "string",
            "description": "(add) Short unique name."
        },
        "path": {
            "type": "string",
            "description": "(add) The project directory."
        },
        "phase": {
            "type": "string",
            "description": "(board) One ticket phase."
        },
        "ticket_id": {
            "type": "string",
            "description": "(ticket/comment) Full id `<workspace>-<number>`."
        },
        "full": {
            "type": "boolean",
            "description": "(ticket) Whole and unclipped. Default false."
        },
        "content": {
            "type": "string",
            "description": "(comment) The note to leave."
        },
        "maintenance": {
            "type": "boolean",
            "description": "(maintenance) Background maintainer on or off."
        },
        "format": {
            "type": "string",
            "description": "(set_diagnostics) Format command."
        },
        "format_check": {
            "type": "string",
            "description": "(set_diagnostics) Format-check command."
        },
        "lint": {
            "type": "string",
            "description": "(set_diagnostics) Lint command."
        },
        "lint_fix": {
            "type": "string",
            "description": "(set_diagnostics) Lint-fix command."
        },
        "type_check": {
            "type": "string",
            "description": "(set_diagnostics) Type-check command."
        },
        "build": {
            "type": "string",
            "description": "(set_diagnostics) Build command."
        },
        "unit_test": {
            "type": "string",
            "description": "(set_diagnostics) Unit-test command."
        },
        "stage": {
            "type": "string",
            "description": stage_field()
        },
        "role": {
            "type": "string",
            "description": ROLE_FIELD
        },
        "criteria": {
            "type": "string",
            "description": CRITERIA_FIELD
        }
    });
    super::tool_params_schema(&fields, &["action"])
}

#[async_trait]
impl Tool for WorkspaceTool {
    fn name(&self) -> &'static str {
        "workspace"
    }

    fn parameters_schema(&self) -> serde_json::Value {
        schema().clone()
    }

    fn preserve_full_output(&self) -> bool {
        // A `ticket` answer can carry hundreds of KB of comments, so the fixed ~5 KB
        // truncation is wrong for the whole tool; the read paths bound themselves.
        true
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        Ok(self.answer(args).await?.text)
    }

    async fn execute_answer(
        &self,
        _ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<ToolAnswer> {
        self.answer(args).await
    }
}

impl WorkspaceTool {
    /// The one action dispatch both faces of the tool go through: `execute` renders it to its
    /// text, and [`Tool::execute_answer`] hands it over with the partiality flag a command-line
    /// caller reads. There is no second code path to drift from this one.
    async fn answer(&self, args: serde_json::Value) -> anyhow::Result<ToolAnswer> {
        // Before anything is read: a field the schema does not declare is a usage error naming
        // the reference, never silently ignored — a misspelled `workspace` would otherwise act
        // on the whole fleet.
        super::refuse_unknown_fields(schema(), &args, super::REFERENCE_ACTION_HINT)?;
        match super::get_str(&args, "action")? {
            "reference" => Ok(ToolAnswer::done(crate::settings::reference())),
            "list" => Ok(ToolAnswer::done(
                list_workspaces(super::get_opt_str_strict(&args, "workspace")?).await?,
            )),
            "show" => Ok(ToolAnswer::done(
                show_workspace(super::get_str(&args, "workspace")?).await?,
            )),
            "add" => add_workspace(&args).await,
            "delete" => Ok(ToolAnswer::done(
                delete_workspace(super::get_str(&args, "workspace")?).await?,
            )),
            "pause" => pause_or_resume(write_address(&args, "pause")?, true).await,
            "resume" => pause_or_resume(write_address(&args, "resume")?, false).await,
            "maintenance" => Ok(ToolAnswer::done(set_maintenance(&args).await?)),
            "rediscover" => Ok(ToolAnswer::done(
                rediscover(super::get_str(&args, "workspace")?).await?,
            )),
            "rediscover_diagnostics" => Ok(ToolAnswer::done(
                rediscover_diagnostics(super::get_str(&args, "workspace")?).await?,
            )),
            "set_diagnostics" => Ok(ToolAnswer::done(set_diagnostics(&args).await?)),
            "profile" => Ok(ToolAnswer::done(
                show_profile(super::get_str(&args, "workspace")?).await?,
            )),
            "confirm_profile" => Ok(ToolAnswer::done(
                confirm_profile(super::get_str(&args, "workspace")?).await?,
            )),
            "set_profile" => Ok(ToolAnswer::done(set_profile(&args).await?)),
            "reset_profile" => Ok(ToolAnswer::done(
                reset_profile(super::get_str(&args, "workspace")?).await?,
            )),
            "use" => Ok(ToolAnswer::done(
                use_workspace(super::get_str(&args, "workspace")?).await?,
            )),
            "board" => Ok(ToolAnswer::done(
                list_board(
                    super::get_opt_str_strict(&args, "workspace")?,
                    super::get_opt_str_strict(&args, "phase")?,
                )
                .await?,
            )),
            "ticket" => Ok(ToolAnswer::done(
                show_ticket(
                    super::get_str(&args, "ticket_id")?,
                    super::get_bool(&args, "full", false)?,
                )
                .await?,
            )),
            "comment" => Ok(ToolAnswer::done(
                add_note(
                    super::get_str(&args, "ticket_id")?,
                    super::get_str(&args, "content")?,
                )
                .await?,
            )),
            other => Err(anyhow!(
                "unknown action '{other}' — call the `reference` action for every action and field"
            )),
        }
    }
}

/// The workspace a `pause` / `resume` was pointed at: the `workspace` argument, or `None`
/// for every managed workspace when none is named.
///
/// The one action pair that can act on a single workspace or on all of them must never widen
/// because the address was spelled some other way — a folder path, a ticket id, or `add`'s
/// `name` — so with no `workspace` argument such a call may name nothing else at all. An
/// extra declared field is a usage error phrased around that rule, never around the key that
/// carried it; a key no schema declares is refused earlier, for every action
/// ([`super::refuse_unknown_fields`]). The read actions take the same address but ignore a
/// stray declared field; only a write that would cover the fleet has to say so.
///
/// A JSON `null` counts as absent, as everywhere in the product (providers fill omitted
/// arguments with nulls).
fn write_address<'a>(args: &'a serde_json::Value, action: &str) -> anyhow::Result<Option<&'a str>> {
    if let Some(address) = super::get_opt_str_strict(args, "workspace")? {
        return Ok(Some(address));
    }
    if args.as_object().is_some_and(|obj| {
        obj.iter()
            .any(|(key, value)| key.as_str() != "action" && !value.is_null())
    }) {
        return Err(anyhow!(
            "usage: with no \"workspace\" this `{action}` covers every managed workspace, so \
             the call may name nothing else — hint: pass \"workspace\" to act on one workspace, or \
             drop the extra field to really cover every managed workspace"
        ));
    }
    Ok(None)
}

/// Resolve `name` to a managed workspace — never a personal space, including a legacy
/// `personal:*` row. Matching is exact, and a miss names the live set because the admin names
/// workspaces from a session-start context block that may predate an add or a delete.
async fn managed_workspace(name: &str) -> anyhow::Result<Workspace> {
    let name = name.trim();
    let workspaces = crate::users::managed_workspaces().await?;
    if let Some(ws) = workspaces.iter().find(|ws| ws.name == name) {
        return Ok(ws.clone());
    }
    let managed = if workspaces.is_empty() {
        "none".to_string()
    } else {
        workspaces
            .iter()
            .map(|ws| ws.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    Err(if crate::users::is_personal_workspace(name) {
        anyhow!(
            "'{name}' is a personal space, not a managed workspace — personal spaces have \
             no pipeline and no board; managed workspaces: {managed}"
        )
    } else {
        anyhow!(
            "No managed workspace exists under the name '{name}' — managed workspaces: {managed}"
        )
    })
}

/// Resolve a full `<workspace>-<number>` ticket id, refusing every other spelling with the
/// expected form, and an id whose workspace prefix is not a managed workspace.
async fn managed_ticket_id(raw: &str) -> anyhow::Result<String> {
    // Only the full spelling addresses a ticket here: the manager's own ticket tools resolve a
    // bare number against the workspace they are bound to, and this tool is bound to none.
    let Ok((Some(prefix), full)) = crate::tools::ticket::parse_ticket_id(raw) else {
        return Err(anyhow!(
            "Ticket id '{}' is not a full '<workspace>-<number>' id — `ticket` and `comment` \
             are addressed by a ticket's full id, which already carries its workspace.",
            raw.trim()
        ));
    };
    // An id naming a workspace that is not managed is refused as an unknown workspace, with
    // the managed set named.
    managed_workspace(prefix).await?;
    Ok(full.to_string())
}

/// The managed workspaces, one line each, with the admin's active one marked.
///
/// The active workspace is the stored selection and counts only when it is one of the managed
/// names: a personal value, or a name no longer managed, means nothing is active — while the
/// resolver's `None` is a failed read, reported as such. The desktop repairs such a selection
/// at start-up and after a deletion, so the two surfaces agree in the steady state.
async fn list_workspaces(only: Option<&str>) -> anyhow::Result<String> {
    let workspaces = crate::users::managed_workspaces().await?;
    // A named workspace is answered about itself: with none managed at all, that is the not-found
    // refusal naming the name, not a report on the empty fleet.
    if workspaces.is_empty() && only.is_none() {
        return Ok(NO_WORKSPACE.to_string());
    }
    let resolved =
        crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME).await;
    let active = resolved
        .as_deref()
        .filter(|name| workspaces.iter().any(|ws| &ws.name == name));
    let listed = match only {
        Some(name) => vec![managed_workspace(name).await?],
        None => workspaces,
    };
    let mut listing = String::from("Managed workspaces:\n");
    for ws in &listed {
        let paused = if ws.paused { ", paused" } else { "" };
        let maintenance = if ws.maintenance_enabled {
            ", maintenance on"
        } else {
            ""
        };
        let active_marker = if active == Some(ws.name.as_str()) {
            " [active]"
        } else {
            ""
        };
        let waiting = crate::workspace::status_reason(ws, &workspace_profile::read(ws))
            .map(|reason| format!(", {reason}"))
            .unwrap_or_default();
        let _ = writeln!(
            listing,
            "- {} ({}{paused}{maintenance}{waiting}): {}{active_marker}",
            ws.name, ws.status, ws.path
        );
    }
    if resolved.is_none() {
        let _ = writeln!(listing, "The active workspace could not be read.");
    } else if active.is_none() {
        let _ = writeln!(listing, "No workspace is active.");
    }
    Ok(listing.trim_end().to_string())
}

/// Add a managed workspace and make it the admin's active one — adding and activating are one
/// rule on every path (the desktop's own add form does the same).
///
/// PARTIAL exactly when the add succeeded but the activation write did not.
async fn add_workspace(args: &serde_json::Value) -> anyhow::Result<ToolAnswer> {
    let name = super::get_str(args, "name")?;
    let path = super::get_str(args, "path")?;
    // The stored path, not the caller's spelling: the store canonicalises it, and an answer that
    // echoed `./proj` back would read as a different folder from the one `list` shows.
    let added = crate::workspace::store().add(name, path).await?;
    let path = added.path;
    // Adding activates: the row exists by now, so a failed selection write is reported as the
    // partial outcome it is rather than as an add that did not happen.
    match crate::users::store()
        .set_selected_workspace(crate::users::ADMIN_USER_NAME, Some(name))
        .await
    {
        Ok(()) => Ok(ToolAnswer::done(format!(
            "Added managed workspace '{name}' at {path} and made it your active workspace. \
             The workspace is being picked up — if the model provider is configured its first \
             discovery pass will start shortly. Its pipeline does not run until you confirm its \
             profile, which is the profile as shipped unless you edit it first: confirm it with \
             the `workspace` tool's `confirm_profile` action (or the `config` tool's)."
        ))),
        Err(e) => Ok(ToolAnswer::partial(format!(
            "Added managed workspace '{name}' at {path}, but making it your active workspace \
             failed: {e} — make it active again with the `use` action."
        ))),
    }
}

/// The `- pipeline:` line of [`show_workspace`]: paused, then the one reason nothing advances —
/// [`crate::workspace::status_reason`]'s, the same sentence the listing line carries — then a
/// workspace that claims nothing by its status, then running. A folder an agent edits is a reason
/// of that first kind: it holds back the `Queued -> InDevelopment` claim and the dispatch of every
/// stage whose staffed role can edit the tree, and nothing else — a stage staffed by a reading role
/// runs beside it.
fn pipeline_line(ws: &crate::Workspace, read: &workspace_profile::ProfileRead) -> String {
    if ws.paused {
        return "paused".to_string();
    }
    if let Some(reason) = crate::workspace::status_reason(ws, read) {
        return reason;
    }
    if matches!(
        ws.status,
        WorkspaceStatus::Pending | WorkspaceStatus::Failed
    ) {
        return format!("nothing to claim while the workspace is {}", ws.status);
    }
    // Ready, or re-analysing: a pass over the folder is reading, so it never holds the pipeline
    // out.
    "running".to_string()
}

/// One workspace in full: what `list` shows, plus the diagnostics commands, so the admin can see
/// what verification will run.
///
/// The commands come out label by label, an absent one spelled "not discovered".
async fn show_workspace(name: &str) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    // The read's two negatives are different facts: for the admin a successful read always yields
    // `Some` (the personal workspace at worst), so `None` is a failed read and is reported as
    // unknown — never as "not active".
    let active = crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME).await;
    let commands = crate::workspace::store().get_diagnostics(&ws.name).await?;
    let read = workspace_profile::read(&ws);
    let mut out = format!("Workspace '{}':\n", ws.name);
    let _ = writeln!(out, "- path: {}", ws.path);
    let _ = writeln!(out, "- status: {}", ws.status);
    // One line, not two: what the pipeline is doing, and the one thing it is waiting for inside
    // itself. A folder's hold does not stop the pipeline — a reader neither waits for a writer nor
    // keeps one out — so a hold names the stages that edit the folder waiting for it, not a
    // stopped pipeline.
    let _ = writeln!(out, "- pipeline: {}", pipeline_line(&ws, &read));
    // The parse error stays out of the listing line and is spelled here, where the owner asked.
    if let workspace_profile::ProfileState::Invalid(error) = &read.state {
        let _ = writeln!(out, "  (what cannot be read: {error})");
    }
    let _ = writeln!(
        out,
        "- maintenance: {}",
        if ws.maintenance_enabled { "on" } else { "off" }
    );
    let _ = writeln!(
        out,
        "- active project: {}",
        match active.as_deref() {
            Some(active) if active == ws.name => "yes",
            Some(_) => "no",
            None => "unknown (the selection could not be read)",
        }
    );
    match commands.as_ref().filter(|commands| !commands.is_empty()) {
        Some(commands) => {
            let _ = writeln!(out, "- diagnostics:");
            write_commands(&mut out, commands, "  ");
        }
        None => {
            let _ = writeln!(out, "- diagnostics: not discovered");
        }
    }
    Ok(out.trim_end().to_string())
}

/// Render the effective profile for a read-back: one line per slot, then verification's criteria.
/// A staffing name whose custom role did not run reads as the shipped role, because that is what
/// runs, with a note saying why. Every slot is resolved once — the criteria lines reuse the same
/// resolution rather than reading the role store again.
async fn render_profile(profile: &Profile) -> String {
    let mut out = String::new();
    let mut resolved: BTreeMap<Slot, SlotRole> = BTreeMap::new();
    for slot in Slot::ALL {
        let role = profile.staffed(slot).await;
        let _ = writeln!(out, "- {}: {}", slot.token(), staffing_line(&role));
        resolved.insert(slot, role);
    }
    let _ = writeln!(out, "criteria:");
    for slot in [Slot::Reviewer, Slot::Tester] {
        let _ = writeln!(out, "{}", criteria_line(profile, slot, &resolved[&slot]));
    }
    out.trim_end().to_string()
}

/// The staffing as the read-back prints it: the role's name, the shipped role's word, or the word
/// for nobody — with a note when the named role did not run.
fn staffing_line(role: &SlotRole) -> String {
    let builtin = workspace_profile::BUILTIN;
    match role.runs() {
        Runs::Builtin => builtin.to_string(),
        Runs::Custom(name) => name.to_string(),
        Runs::Deleted(deleted) => format!(
            "{builtin} (the custom role '{deleted}' no longer exists — `set_profile` with \
             \"role\": \"{builtin}\" clears this)"
        ),
        Runs::Waiting(name) => format!("{name} (could not be read — the stage waits for it)"),
        Runs::Dropped => workspace_profile::NONE.to_string(),
    }
}

/// The criteria a verification slot judges by, as the read-back prints them: the list in force from
/// the one resolution the round's prompt also uses ([`Profile::criteria_read`]), and why there is
/// none when there is not one. A slot that is not running — dropped, or waiting for a role it could
/// not read — says so beside a list it keeps for later.
fn criteria_line(profile: &Profile, slot: Slot, role: &SlotRole) -> String {
    use workspace_profile::CriteriaSource;

    let read = profile.criteria_read(slot, role);
    let from = match &read.source {
        CriteriaSource::OwnInstructions => {
            return format!("- {} criteria: the role's own instructions", slot.token());
        }
        CriteriaSource::Waiting(_) if read.text.is_empty() => {
            return format!("- {} criteria: the stage waits for its role", slot.token());
        }
        CriteriaSource::Dropped if read.text.is_empty() => {
            return format!("- {} criteria: not staffed", slot.token());
        }
        CriteriaSource::Shipped => Some("the shipped list"),
        CriteriaSource::Waiting(_) => Some("not in force — the stage waits for its role"),
        CriteriaSource::Dropped => Some("not staffed; kept for when it is"),
        CriteriaSource::Owner => None,
    };
    let head = from.map(|from| format!(" ({from})")).unwrap_or_default();
    // A list starts a line of its own under the label; prose stays beside it.
    let rendered = if !read.text.contains('\n') && !read.text.starts_with("- ") {
        format!("- {} criteria{head}: {}", slot.token(), read.text)
    } else {
        let mut out = format!("- {} criteria{head}:", slot.token());
        for text_line in read.text.lines() {
            out.push_str("\n  ");
            out.push_str(text_line);
        }
        out
    };
    // Never cut a list short: one too long for an answer is omitted, and the owner is told where to
    // read it whole.
    if rendered.len() > CRITERIA_SHOWN_BYTES {
        return format!(
            "- {} criteria{head}: omitted — {} bytes, too long for this answer; read it in full in \
             the desktop window's Settings → Workspaces → profile",
            slot.token(),
            read.text.len()
        );
    }
    rendered
}

/// The workspace profile as the owner's assistant reads it: what is in force, and the project's
/// checks — the check list keeps its own column and its own writers.
pub(crate) async fn show_profile(name: &str) -> anyhow::Result<String> {
    use crate::workspace_profile::ProfileState;
    let ws = managed_workspace(name).await?;
    let read = workspace_profile::read(&ws);
    let state = &read.state;
    let mut out = format!("Workspace '{}' profile:\n", ws.name);
    match state {
        ProfileState::Unconfirmed => {
            let _ = writeln!(
                out,
                "- status: waiting for confirmation — the pipeline does not run until the \
                 profile is confirmed; the `confirm_profile` action (here, or on the `config` \
                 tool) accepts it"
            );
        }
        ProfileState::Invalid(error) => {
            let _ = writeln!(
                out,
                "- status: the confirmed profile is invalid ({error}) — the workspace runs on \
                 the default profile until it is fixed"
            );
        }
        ProfileState::Confirmed => {
            let _ = writeln!(out, "- status: confirmed");
        }
    }
    // For an unconfirmed workspace the staffing below is what confirmation would put in force, so
    // the header says so rather than reading as what the pipeline runs on.
    if matches!(state, ProfileState::Unconfirmed) {
        let _ = writeln!(out, "staffing (what confirmation puts in force):");
    } else {
        let _ = writeln!(out, "staffing:");
    }
    out.push_str(&render_profile(&read.profile).await);
    let _ = writeln!(out);
    let commands = crate::workspace::store().get_diagnostics(&ws.name).await?;
    match commands.as_ref().filter(|commands| !commands.is_empty()) {
        Some(commands) => {
            let _ = writeln!(out, "checks:");
            write_commands(&mut out, commands, "  ");
        }
        None => {
            let _ = writeln!(out, "checks: not discovered");
        }
    }
    Ok(out.trim_end().to_string())
}

/// Accept the workspace's profile. Confirmation records that the owner saw and accepted the
/// workspace's settings; it copies no value, so an unpinned field keeps following the default.
pub(crate) async fn confirm_profile(name: &str) -> anyhow::Result<String> {
    use crate::workspace_profile::Profile;
    let ws = managed_workspace(name).await?;
    let unreadable = ws
        .profile
        .as_deref()
        .and_then(|profile| Profile::resolve(Some(profile)).err());
    // Confirming is the one moment the owner is told, and the workspace then runs on the default
    // until the profile is repaired. The owner action returns the same information, so this is one
    // warning beside it, not a record the poll round has to remember.
    if let Some(error) = &unreadable {
        tracing::warn!(
            workspace_name = ws.name,
            error = %error,
            "The confirmed workspace profile cannot be used — running on the default profile \
             until it is fixed",
        );
    }
    crate::workspace::store()
        .confirm_profile(&ws.name)
        .await
        .map(|_| ())?;
    if unreadable.is_some() {
        return Ok(format!(
            "Workspace '{}' profile confirmed, but the stored profile cannot be read — the \
             workspace runs on the default profile until it is fixed; hint: `reset_profile` \
             returns it to the default, which repairs it.",
            ws.name
        ));
    }
    Ok(format!(
        "Workspace '{}' profile confirmed — the pipeline runs from the next stage round.",
        ws.name
    ))
}

/// Change part of the workspace's profile: one slot's staffing, one verification role's criteria,
/// or both. A field the call does not name is untouched; naming a role or criteria without its
/// stage is a usage error, because neither names a slot on its own.
///
/// Staffing is `builtin` (the entry is removed, so a later shipped default reaches the slot),
/// `none` (only the reviewer may be dropped), or an existing custom role's name. Criteria belong
/// to the reviewer and tester alone; empty text restores the shipped list. An invalid edit is
/// refused and nothing is stored.
pub(crate) async fn set_profile(args: &serde_json::Value) -> anyhow::Result<String> {
    use crate::workspace_profile::{Edit, EditError, Slot};
    let ws = managed_workspace(super::get_str(args, "workspace")?).await?;
    let stage = super::get_opt_str_strict(args, "stage")?;
    let role = super::get_opt_str_strict(args, "role")?;
    let criteria = super::get_opt_str_strict(args, "criteria")?;
    let staffable = Slot::staffable_words();
    let Some(stage) = stage else {
        if role.is_some() || criteria.is_some() {
            return Err(anyhow!(
                "usage: \"role\" and \"criteria\" describe a stage, so the call must name the \
                 \"stage\" too — hint: pass \"stage\" with {staffable}"
            ));
        }
        return Err(anyhow!(
            "usage: nothing to change — hint: pass \"stage\" with \"role\" or \"criteria\""
        ));
    };
    let slot = Slot::parse(stage).ok_or_else(|| {
        anyhow!(
            "usage: '{}' is not a staffable stage — pass {staffable}",
            stage.trim()
        )
    })?;
    let mut edits = Vec::new();
    if let Some(role) = role {
        edits.push(Edit::Role {
            slot,
            role: role.to_string(),
        });
    }
    if let Some(criteria) = criteria {
        edits.push(Edit::Criteria {
            slot,
            text: criteria.to_string(),
        });
    }
    if edits.is_empty() {
        return Err(anyhow!(
            "usage: nothing to change — hint: pass \"role\" or \"criteria\" beside the \"stage\""
        ));
    }
    crate::workspace_profile::apply(&ws, edits)
        .await
        .map_err(|e| match e {
            EditError::Refused(message) => {
                anyhow!("usage: {message} — the profile was not changed")
            }
            EditError::Unreadable(error) => anyhow!(
                "{error} — hint: `reset_profile` returns the profile to the default, which \
                 repairs a stored profile this build cannot read"
            ),
            // A store fault is not the owner's argument: it keeps its own message.
            EditError::Store(error) => anyhow!("{error} — the profile was not changed"),
        })?;
    // An unconfirmed workspace's pipeline is not waiting for the next round — it is not running at
    // all, and this edit is not what lifts that.
    Ok(if ws.profile_confirmed {
        format!(
            "Workspace '{}' profile updated — it takes effect from the next stage round; a round \
             already running finishes on the settings it started with.",
            ws.name
        )
    } else {
        format!(
            "Workspace '{}' profile updated — its pipeline still waits for the profile to be \
             confirmed, and runs from the next stage round once it is.",
            ws.name
        )
    })
}

/// Return every profile field to the shipped default, keeping the confirmation.
pub(crate) async fn reset_profile(name: &str) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    crate::workspace_profile::reset(&ws.name).await?;
    Ok(if ws.profile_confirmed {
        format!("Workspace '{}' profile reset to the default.", ws.name)
    } else {
        format!(
            "Workspace '{}' profile reset to the default — its pipeline still waits for the \
             profile to be confirmed.",
            ws.name
        )
    })
}

/// Delete a managed workspace: its row, its jobs and its research runs go; the project on disk
/// is untouched, which the answer names so the admin knows the folder can be added back.
///
/// The active project afterwards is the store's own answer — the deletion resolves the admin's
/// selection inside its transaction — so the reply reports where the product stands rather than
/// a derivation of it.
async fn delete_workspace(name: &str) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    let active = match crate::workspace::store().delete(&ws.name).await? {
        Some(next) => format!("Your active project is now '{next}'."),
        None => "You are back on your personal workspace.".to_string(),
    };
    Ok(format!(
        "Deleted managed workspace '{name}'. Its jobs and its research runs are gone with it. \
         {folder_note} The tickets filed against it stay in the board but are no longer listed. \
         {active}",
        name = ws.name,
        folder_note = folder_note(&ws.path)
    ))
}

/// What a deleted workspace left on disk, as far as the folder itself can prove: a folder removed
/// by hand is not reported as still there, and one that is no repository has none to name.
fn folder_note(path: &str) -> String {
    let folder = std::path::Path::new(path);
    if !folder.exists() {
        format!("The project folder at {path} is gone.")
    } else if crate::git::commands::is_git_repo(folder) {
        format!("The project folder at {path} (git repository included) stays.")
    } else {
        format!("The project folder at {path} stays.")
    }
}

/// Turn the background maintainer on or off for one workspace.
///
/// Both effects are the store's own write: enabling clears the debounce so the maintainer runs
/// on the next poll, and disabling cancels a maintainer agent already running there — so the
/// answer reports the state, never a second implementation of either.
async fn set_maintenance(args: &serde_json::Value) -> anyhow::Result<String> {
    // The argument is judged before a store is read, so a bad call touches nothing.
    let Some(on) = super::get_opt_bool(args, "maintenance")? else {
        return Err(anyhow!(
            "usage: missing required argument \"maintenance\" (expected a boolean) — hint: pass \
             true to run the background maintainer or false to stop it"
        ));
    };
    let ws = managed_workspace(super::get_str(args, "workspace")?).await?;
    crate::workspace::store()
        .set_maintenance_enabled(&ws.name, on)
        .await?;
    Ok(if on {
        format!(
            "Maintenance is now on for workspace '{}'. The debounce is cleared, so the maintainer \
             runs on the next poll.",
            ws.name
        )
    } else {
        format!(
            "Maintenance is now off for workspace '{}'. Any maintainer agent running there was \
             cancelled.",
            ws.name
        )
    })
}

/// Re-analyse a workspace: the store sets it back to `analyzing`, clears the per-role contexts
/// and spawns a fresh discovery. Nothing refuses it — reading is outside the freeze and the
/// folder's hold — and the answer says the pipeline keeps running beside the pass and that the
/// owner's pause is untouched.
async fn rediscover(name: &str) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    crate::workspace::store().rediscover(&ws.name).await?;
    Ok(format!(
        "Discovery restarted for workspace '{}': its per-role contexts were cleared. The \
         pipeline keeps running beside the pass; its pause state is untouched.",
        ws.name
    ))
}

/// Re-detect only the project's commands: the store leaves the status, the pause and the
/// per-role contexts alone, which is the whole difference from [`rediscover`].
async fn rediscover_diagnostics(name: &str) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    crate::workspace::store()
        .rediscover_diagnostics(&ws.name)
        .await?;
    Ok(format!(
        "Diagnostics discovery restarted for workspace '{}': its stored commands were cleared and \
         are being re-detected — its status, its pause and its per-role contexts are untouched.",
        ws.name
    ))
}

/// Apply one given command field over the stored one: absent keeps it, an empty string clears
/// it, a value sets it.
fn apply_command(slot: &mut Option<String>, given: Option<&str>) {
    if let Some(value) = given {
        *slot = crate::util::none_if_empty(value);
    }
}

/// One line per diagnostics command, an absent one spelled "not discovered", indented under
/// whatever header the caller printed.
fn write_commands(out: &mut String, commands: &crate::DiagnosticsCommands, indent: &str) {
    for (label, command) in commands.commands() {
        let _ = writeln!(
            out,
            "{indent}- {label}: {}",
            command.unwrap_or("not discovered")
        );
    }
}

/// Write the project's diagnostics commands by hand.
///
/// The stored blob is read first and the given fields applied over it, so a partial call can
/// never blank the commands it did not name. A call naming no command field at all is refused
/// before the store: it would re-write the identical blob and bump `diagnostics_generation`,
/// cancelling an in-flight discovery for nothing. The store bumps that generation on a real write,
/// which is what invalidates a discovery already in flight; the answer says so, because a
/// hand-written command would otherwise seem to vanish when the stale discovery landed.
async fn set_diagnostics(args: &serde_json::Value) -> anyhow::Result<String> {
    let format = super::get_opt_str_strict(args, "format")?;
    let format_check = super::get_opt_str_strict(args, "format_check")?;
    let lint = super::get_opt_str_strict(args, "lint")?;
    let lint_fix = super::get_opt_str_strict(args, "lint_fix")?;
    let type_check = super::get_opt_str_strict(args, "type_check")?;
    let build = super::get_opt_str_strict(args, "build")?;
    let unit_test = super::get_opt_str_strict(args, "unit_test")?;
    anyhow::ensure!(
        [
            format,
            format_check,
            lint,
            lint_fix,
            type_check,
            build,
            unit_test
        ]
        .iter()
        .any(Option::is_some),
        "usage: name at least one command field — format, format_check, lint, lint_fix, \
         type_check, build, unit_test (an empty string clears one)"
    );

    let ws = managed_workspace(super::get_str(args, "workspace")?).await?;
    let mut commands = crate::workspace::store()
        .get_diagnostics(&ws.name)
        .await?
        .unwrap_or_default();
    apply_command(&mut commands.format, format);
    apply_command(&mut commands.format_check, format_check);
    apply_command(&mut commands.lint, lint);
    apply_command(&mut commands.lint_fix, lint_fix);
    apply_command(&mut commands.type_check, type_check);
    apply_command(&mut commands.build, build);
    apply_command(&mut commands.unit_test, unit_test);
    crate::workspace::store()
        .set_diagnostics(&ws.name, &commands)
        .await?;
    let mut out = format!("Diagnostics for workspace '{}':\n", ws.name);
    write_commands(&mut out, &commands, "");
    let _ = write!(
        out,
        "\nWriting invalidated any diagnostics discovery already in flight, so its stale result \
         cannot overwrite these."
    );
    Ok(out)
}

/// Make one managed workspace the admin's active project — the same stored selection the
/// desktop's own switcher writes, so it takes effect without a restart: the dashboard reads the
/// selection back on a users change.
async fn use_workspace(name: &str) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    crate::users::store()
        .set_selected_workspace(crate::users::ADMIN_USER_NAME, Some(&ws.name))
        .await?;
    Ok(format!(
        "'{}' is now your active project at {}. It takes effect without a restart — the \
         dashboard reads the stored selection back on a users change.",
        ws.name, ws.path
    ))
}

/// What a pause/resume request does to one workspace — the rule both forms follow, so the
/// named and the fleet-wide answer can never disagree about which rows are written. A pause is
/// written for any status: every workspace has work a freeze holds, and one whose first discovery
/// has not run is held out of the pipeline by the `pending` status until it has.
enum PipelineChange {
    /// Already in the requested state: reported as such, never written again.
    Already,
    Write,
}

fn pipeline_change(ws: &Workspace, paused: bool) -> PipelineChange {
    if ws.paused == paused {
        PipelineChange::Already
    } else {
        PipelineChange::Write
    }
}

/// Pause or resume the named workspace's pipeline, or every managed workspace at once when no
/// name was given.
async fn pause_or_resume(name: Option<&str>, paused: bool) -> anyhow::Result<ToolAnswer> {
    match name {
        Some(name) => Ok(ToolAnswer::done(
            set_one_pipeline_paused(name, paused).await?,
        )),
        None => set_all_pipelines_paused(paused).await,
    }
}

async fn set_one_pipeline_paused(name: &str, paused: bool) -> anyhow::Result<String> {
    let ws = managed_workspace(name).await?;
    match pipeline_change(&ws, paused) {
        PipelineChange::Already => Ok(if paused {
            format!("The pipeline of workspace '{}' is already paused.", ws.name)
        } else {
            format!(
                "The pipeline of workspace '{}' is not paused — nothing to resume.",
                ws.name
            )
        }),
        PipelineChange::Write => {
            crate::workspace::store()
                .set_paused(&ws.name, paused)
                .await?;
            let verb = if paused { "paused" } else { "resumed" };
            Ok(format!("Pipeline {verb} for workspace '{}'.", ws.name))
        }
    }
}

/// Pause or resume every workspace of `workspaces` where the write is honest — see
/// [`pipeline_change`] — one line per workspace, or [`NO_WORKSPACE`] for an empty set.
///
/// Takes the store the writes go to and the set they cover, so the fleet-wide form is not
/// hardwired to the process-global store: a fleet-wide write can then never reach a row a test
/// created.
///
/// PARTIAL exactly when the requested state was not reached for a workspace: a write that failed.
/// A workspace already in the requested state leaves the operation whole.
async fn set_pipelines_paused(
    store: &WorkspaceStore,
    workspaces: &[Workspace],
    paused: bool,
) -> anyhow::Result<ToolAnswer> {
    if workspaces.is_empty() {
        return Ok(ToolAnswer::done(NO_WORKSPACE));
    }
    let header = if paused {
        "Paused every managed workspace where possible:"
    } else {
        "Resumed every managed workspace where possible:"
    };
    let mut out = format!("{header}\n");
    let mut incomplete = false;
    for ws in workspaces {
        let line = match pipeline_change(ws, paused) {
            PipelineChange::Already if paused => format!("- {}: already paused", ws.name),
            PipelineChange::Already => format!("- {}: not paused", ws.name),
            PipelineChange::Write => match store.set_paused(&ws.name, paused).await {
                Ok(()) if paused => format!("- {}: paused", ws.name),
                Ok(()) => format!("- {}: resumed", ws.name),
                // Reported like every other outcome: the rows written before a failure are real, so
                // the report must cover each workspace.
                Err(e) => {
                    incomplete = true;
                    format!("- {}: failed — {e}", ws.name)
                }
            },
        };
        let _ = writeln!(out, "{line}");
    }
    let report = out.trim_end().to_string();
    Ok(if incomplete {
        ToolAnswer::partial(report)
    } else {
        ToolAnswer::done(report)
    })
}

/// Every managed workspace at once: the global store and the set it must cover.
async fn set_all_pipelines_paused(paused: bool) -> anyhow::Result<ToolAnswer> {
    let workspaces = crate::users::managed_workspaces().await?;
    set_pipelines_paused(crate::workspace::store(), &workspaces, paused).await
}

/// List the live tickets of the managed workspaces, optionally narrowed to one workspace
/// and/or one phase.
async fn list_board(only: Option<&str>, phase: Option<&str>) -> anyhow::Result<String> {
    let workspaces = crate::users::managed_workspaces().await?;
    let phase_filter = match phase {
        Some(s) if s.eq_ignore_ascii_case("archived") => {
            anyhow::bail!(
                "Archived tickets are never listed — archiving is a one-way visibility switch that hides a ticket from every listing, and a single archived ticket stays readable with `ticket` by its id."
            );
        }
        // `TicketPhase::from_str`'s error already lists the valid phases.
        Some(s) => Some(s.parse::<TicketPhase>()?),
        None => None,
    };
    let only = match only {
        Some(name) => Some(managed_workspace(name).await?.name),
        None => None,
    };
    let mut tickets = board_store().list_all_tickets(None, phase_filter).await?;
    // A ticket of a workspace that no longer exists is never listed.
    tickets.retain(|t| {
        workspaces.iter().any(|ws| ws.name == t.workspace_name)
            && only.as_ref().is_none_or(|name| name == &t.workspace_name)
    });
    if tickets.is_empty() {
        return Ok("No tickets found.".to_string());
    }
    let total = tickets.len();
    let mut lines = Vec::new();
    let mut bytes = 0;
    for t in &tickets {
        let mut line = t.short_display();
        if !lines.is_empty()
            && (lines.len() == BOARD_LINE_LIMIT || bytes + line.len() > OUTPUT_BYTE_LIMIT)
        {
            break;
        }
        // The first line is always shown — the notice must never read "the first 0 of N
        // tickets" — so a line larger than the whole budget is cut.
        line = crate::util::cut_bytes(&line, OUTPUT_BYTE_LIMIT);
        bytes += line.len() + 1;
        lines.push(line);
    }
    let shown = lines.len();
    let mut out = String::from("Tickets:\n");
    for line in &lines {
        let _ = writeln!(out, "{line}");
    }
    if shown < total {
        let _ = write!(
            out,
            "\n(partial listing: showing the first {shown} of {total} tickets — \
             narrow it with `phase`, name a single `workspace`, or read one ticket with `ticket`.)"
        );
    }
    Ok(out)
}

/// Read one ticket by its full id. The default is the shortened form for every ticket,
/// whoever filed it.
async fn show_ticket(ticket_id: &str, full: bool) -> anyhow::Result<String> {
    let id = managed_ticket_id(ticket_id).await?;
    let Some(ticket) = board_store().get_ticket(&id).await? else {
        return Err(anyhow!("Ticket {id} not found."));
    };
    if full {
        return Ok(ticket.detailed_display());
    }
    let shortened = ticket.detailed_display_limited(
        GET_TICKET_DESC_MAX,
        GET_TICKET_COMMENT_MAX,
        GET_TICKET_LAST_N_FULL,
    );
    // The newest comments come back in full, so a ticket carrying a huge one is still bounded
    // here — `full: true` is the unbounded read.
    if shortened.len() <= OUTPUT_BYTE_LIMIT {
        return Ok(shortened);
    }
    Ok(format!(
        "{}…\n(shortened view cut short — pass `full: true` for the ticket whole and unclipped.)",
        crate::util::truncate_bytes(&shortened, OUTPUT_BYTE_LIMIT)
    ))
}

/// Leave a clarification note on a ticket. Refused when the ticket does not exist, so a note
/// is never stored for a missing ticket.
async fn add_note(ticket_id: &str, content: &str) -> anyhow::Result<String> {
    anyhow::ensure!(
        !content.trim().is_empty(),
        "usage: \"content\" is empty — hint: pass the note's text to leave on the ticket"
    );
    let id = managed_ticket_id(ticket_id).await?;
    if board_store().get_ticket_phase(&id).await?.is_none() {
        return Err(anyhow!("Ticket {id} not found — no note was left."));
    }
    board_store()
        .add_comment(&id, Role::Assistant.as_str(), None, content)
        .await?;
    Ok(format!("Note added to ticket {id} as 'assistant'."))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_args(action: &str, name: Option<&str>) -> serde_json::Value {
        match name {
            Some(name) => json!({ "action": action, "workspace": name }),
            None => json!({ "action": action }),
        }
    }

    #[tokio::test]
    async fn pause_and_resume_a_ready_workspace() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/ws_ready");
        let tool = WorkspaceTool;
        crate::util::test::create_test_workspace("/tmp/ws_ready", "ws_ready").await;
        crate::workspace::store()
            .set_status("ws_ready", &WorkspaceStatus::Ready)
            .await
            .expect("mark ready");

        let reply = tool
            .execute(&ws, tool_args("pause", Some("ws_ready")))
            .await
            .expect("pause");
        assert!(
            reply.contains("ws_ready") && reply.contains("paused"),
            "got: {reply}"
        );
        assert!(
            crate::workspace::get_by_name("ws_ready")
                .await
                .expect("read")
                .expect("exists")
                .paused
        );

        let listing = tool
            .execute(&ws, tool_args("list", None))
            .await
            .expect("list");
        assert!(
            listing.contains("- ws_ready (ready, paused):"),
            "got: {listing}"
        );

        // Re-pausing reports the state it is already in, never a second freeze.
        let reply = tool
            .execute(&ws, tool_args("pause", Some("ws_ready")))
            .await
            .expect("re-pause");
        assert!(reply.contains("already paused"), "got: {reply}");

        let reply = tool
            .execute(&ws, tool_args("resume", Some("ws_ready")))
            .await
            .expect("resume");
        assert!(reply.contains("resumed"), "got: {reply}");
        assert!(
            !crate::workspace::get_by_name("ws_ready")
                .await
                .expect("read")
                .expect("exists")
                .paused
        );
        assert!(
            !tool
                .execute(&ws, tool_args("list", None))
                .await
                .expect("list")
                .contains("- ws_ready (ready, paused)"),
            "a resumed workspace must not carry the pause marker"
        );
    }

    /// The unnamed form of `pause` / `resume` is the fleet-wide write, so it may only be
    /// reached by a call that names nothing else: any other *declared* field — whether it names
    /// a place (`name` and `path` belong to `add`, a ticket id to the ticket actions) or the
    /// ticket id the product's argument repair makes of a mistaken `id` — is a usage error. A key
    /// no schema declares is refused earlier, for every action. The read actions take the same
    /// address and ignore a declared field they do not use.
    #[tokio::test]
    async fn a_misspelled_address_never_escalates_to_the_fleet() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let tool = WorkspaceTool;
        crate::util::test::create_test_workspace("/tmp/ws_address", "ws_address").await;
        crate::workspace::store()
            .set_status("ws_address", &WorkspaceStatus::Ready)
            .await
            .expect("mark ready");
        let ws = crate::workspace::test_ws("/tmp/ws_address");

        for call in [
            json!({ "action": "pause", "name": "ws_address" }),
            json!({ "action": "resume", "path": "/tmp/ws_address" }),
            json!({ "action": "resume", "ticket_id": "ws_address-1" }),
            crate::tools::normalize_tool_call(
                "workspace",
                json!({ "action": "pause", "id": "ws_address" }),
            )
            .1,
        ] {
            let err = tool
                .execute(&ws, call.clone())
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains("usage:"), "for {call}: {err}");
        }

        // A key no schema declares never reaches the address rule at all: the one unknown-field
        // check every action goes through refuses it first, naming the reference.
        for call in [
            json!({ "action": "pause", "workspace_name": "ws_address" }),
            json!({ "action": "list", "workspace": "ws_address", "folder": "/tmp/ws_address" }),
        ] {
            let err = tool
                .execute(&ws, call.clone())
                .await
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("unknown field") && err.contains("reference"),
                "for {call}: {err}"
            );
        }

        // A wrong-typed address is a usage error too, and it names the field the caller wrote.
        for value in [
            json!(3),
            json!(["ws_address"]),
            json!({ "name": "ws_address" }),
        ] {
            let err = tool
                .execute(&ws, json!({ "action": "resume", "workspace": value }))
                .await
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("usage:") && err.contains("workspace"),
                "got: {err}"
            );
        }
        assert!(
            !crate::workspace::get_by_name("ws_address")
                .await
                .expect("read")
                .expect("exists")
                .paused,
            "a refused address must not pause anything"
        );

        // A stray *declared* field on a read action is ignored rather than refused: the answer is
        // the listing the call gives without it, neither widened nor dropped. (Narrowed to this
        // one workspace, so a test running beside this one cannot change what is listed.)
        for args in [
            json!({ "action": "list", "workspace": "ws_address" }),
            json!({ "action": "list", "workspace": "ws_address", "phase": "done" }),
        ] {
            let listing = tool.execute(&ws, args.clone()).await.expect("list");
            assert!(
                listing.starts_with("Managed workspaces:\n- ws_address ("),
                "for {args}: {listing}"
            );
        }

        // The named form still reaches exactly the workspace it names.
        let reply = tool
            .execute(&ws, json!({ "action": "pause", "workspace": "ws_address" }))
            .await
            .expect("pause");
        assert!(
            reply.contains("Pipeline paused for workspace 'ws_address'"),
            "got: {reply}"
        );
    }

    /// `comment` on a ticket that does not exist leaves no note.
    #[tokio::test]
    async fn comment_refuses_a_missing_ticket() {
        crate::util::test::init_test_stores().await;
        let tool = WorkspaceTool;
        crate::util::test::create_test_workspace("/tmp/ws_note", "ws_note").await;
        let ws = crate::workspace::test_ws("/tmp/ws_note");

        let err = tool
            .execute(
                &ws,
                json!({ "action": "comment", "ticket_id": "ws_note-9999", "content": "   " }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("usage:"), "got: {err}");

        let err = tool
            .execute(
                &ws,
                json!({ "action": "comment", "ticket_id": "ws_note-9999", "content": "hi" }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("not found") && err.contains("no note"),
            "got: {err}"
        );
        assert!(
            board_store()
                .get_comments("ws_note-9999")
                .await
                .expect("read")
                .is_empty(),
            "a missing ticket must gain no note"
        );
    }

    /// `board` refuses the archived phase, lists finished tickets of managed workspaces and
    /// never a ticket of one that is not managed.
    #[tokio::test]
    async fn board_refuses_archived_and_skips_workspaces_that_are_not_managed() {
        crate::util::test::init_test_stores().await;
        let tool = WorkspaceTool;
        let ws = crate::util::test::create_test_workspace("/tmp/ws_board", "ws_board").await;
        let done_id = crate::util::test::make_ticket(
            board_store(),
            &ws,
            "workspace board done",
            TicketPhase::Done,
        )
        .await;
        // A ticket of a workspace that is not managed.
        let ghost = crate::workspace::test_ws_named("/tmp/ws_ghost", "ws_ghost");
        let ghost_id =
            crate::util::test::make_ticket(board_store(), &ghost, "ghost done", TicketPhase::Done)
                .await;

        let err = tool
            .execute(&ws, json!({ "action": "board", "phase": "archived" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Archived tickets are never listed"),
            "got: {err}"
        );

        let listing = tool
            .execute(&ws, json!({ "action": "board", "phase": "done" }))
            .await
            .expect("board");
        assert!(
            listing.contains(&done_id),
            "a done ticket of a managed workspace must be listed: {listing}"
        );
        assert!(
            !listing.contains(&ghost_id),
            "a ticket of a workspace that is not managed must never be listed: {listing}"
        );
        // The default listing keeps finished tickets — deliberately unlike the manager's own
        // listing, which hides them.
        let listing = tool
            .execute(&ws, json!({ "action": "board" }))
            .await
            .expect("board");
        assert!(
            listing.contains(&done_id),
            "a done ticket must be listed without a phase filter: {listing}"
        );
    }

    /// `show` is the one read that carries a workspace's own settings: its address and state and
    /// the commands verification will run.
    #[tokio::test]
    async fn show_reports_a_workspaces_settings() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let tool = WorkspaceTool;
        let ws = crate::workspace::test_ws("/tmp/ws_show");
        crate::util::test::create_test_workspace("/tmp/ws_show", "ws_show").await;
        crate::workspace::store()
            .set_maintenance_enabled("ws_show", true)
            .await
            .expect("maintenance on");
        crate::workspace::store()
            .set_diagnostics(
                "ws_show",
                &crate::DiagnosticsCommands {
                    format: Some("cargo fmt".to_string()),
                    ..Default::default()
                },
            )
            .await
            .expect("diagnostics");

        let reply = tool
            .execute(&ws, tool_args("show", Some("ws_show")))
            .await
            .expect("show");
        assert!(reply.starts_with("Workspace 'ws_show':"), "got: {reply}");
        for expected in [
            "- path: /tmp/ws_show",
            "- status: pending",
            "- pipeline: nothing to claim while the workspace is pending",
            "- maintenance: on",
            "- active project: no",
            "  - format: cargo fmt",
            "  - build: not discovered",
        ] {
            assert!(reply.contains(expected), "missing {expected:?} in: {reply}");
        }

        // No commands yet: spelled out rather than left blank.
        crate::util::test::create_test_workspace("/tmp/ws_show_bare", "ws_show_bare").await;
        let reply = tool
            .execute(&ws, tool_args("show", Some("ws_show_bare")))
            .await
            .expect("show bare");
        assert!(
            reply.contains("- diagnostics: not discovered"),
            "got: {reply}"
        );
        assert!(reply.contains("- maintenance: off"), "got: {reply}");
    }

    /// An absent command keeps what the row holds and an empty string clears it, so a partial
    /// `set_diagnostics` can never blank the commands it did not name.
    #[tokio::test]
    async fn set_diagnostics_keeps_an_omitted_field_and_clears_an_empty_one() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let tool = WorkspaceTool;
        let ws = crate::workspace::test_ws("/tmp/ws_cmds");
        crate::util::test::create_test_workspace("/tmp/ws_cmds", "ws_cmds").await;

        let reply = tool
            .execute(
                &ws,
                json!({
                    "action": "set_diagnostics",
                    "workspace": "ws_cmds",
                    "format": "cargo fmt",
                    "unit_test": "cargo test",
                }),
            )
            .await
            .expect("set diagnostics");
        assert!(
            reply.contains("- format: cargo fmt")
                && reply.contains("- unit-test: cargo test")
                && reply.contains("- build: not discovered"),
            "got: {reply}"
        );
        assert!(reply.contains("invalidated"), "got: {reply}");

        // `format` cleared by the empty string, `unit_test` kept by its absence.
        let reply = tool
            .execute(
                &ws,
                json!({ "action": "set_diagnostics", "workspace": "ws_cmds", "format": "" }),
            )
            .await
            .expect("clear format");
        assert!(reply.contains("- format: not discovered"), "got: {reply}");
        let stored = crate::workspace::store()
            .get_diagnostics("ws_cmds")
            .await
            .expect("read")
            .expect("diagnostics");
        assert_eq!(stored.format, None);
        assert_eq!(stored.unit_test.as_deref(), Some("cargo test"));
    }

    /// `maintenance` judges its switch before it reads a workspace, and reports the state the
    /// store itself wrote.
    #[tokio::test]
    async fn maintenance_needs_its_switch_before_a_workspace() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/ws_maint");
        crate::util::test::create_test_workspace("/tmp/ws_maint", "ws_maint").await;

        let err = WorkspaceTool
            .execute(
                &ws,
                json!({ "action": "maintenance", "workspace": "ws_maint_ghost" }),
            )
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("missing required argument \"maintenance\""),
            "a bad call must not reach the workspace lookup: {err}"
        );

        let reply = WorkspaceTool
            .execute(
                &ws,
                json!({ "action": "maintenance", "workspace": "ws_maint", "maintenance": true }),
            )
            .await
            .expect("maintenance on");
        assert!(
            reply.contains("Maintenance is now on for workspace 'ws_maint'")
                && reply.contains("next poll"),
            "got: {reply}"
        );
        assert!(
            crate::workspace::get_by_name("ws_maint")
                .await
                .expect("read")
                .expect("exists")
                .maintenance_enabled
        );
    }

    /// `delete` removes the row and names what it left behind, so the admin knows the folder can
    /// be added back and the tickets are still there.
    #[tokio::test]
    #[serial_test::serial(gui_admin_workspace)] // writes the shared seeded admin row
    async fn delete_names_what_remains_on_disk() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        crate::users::test_util::with_admin_workspace_restored(async {
            let tool = WorkspaceTool;
            let ws = crate::workspace::test_ws("/tmp/ws_del_gone");
            let gone =
                crate::util::test::create_test_workspace("/tmp/ws_del_gone", "ws_del_gone").await;
            crate::util::test::create_test_workspace("/tmp/ws_del_keep", "ws_del_keep").await;
            let ticket = crate::util::test::make_ticket(
                board_store(),
                &gone,
                "delete leaves me",
                TicketPhase::Queued,
            )
            .await;
            crate::users::store()
                .set_selected_workspace(crate::users::ADMIN_USER_NAME, Some("ws_del_gone"))
                .await
                .expect("select");

            let reply = tool
                .execute(&ws, tool_args("delete", Some("ws_del_gone")))
                .await
                .expect("delete");
            assert!(
                reply.contains("Deleted managed workspace 'ws_del_gone'"),
                "got: {reply}"
            );
            assert!(reply.contains("/tmp/ws_del_gone"), "got: {reply}");
            // The answer names a repository only when the folder really has one — a deleted
            // project that is no repository has none to keep.
            assert_eq!(
                reply.contains("git repository"),
                crate::git::commands::is_git_repo(std::path::Path::new("/tmp/ws_del_gone")),
                "the repository half must match what is on disk: {reply}"
            );
            assert!(reply.contains("tickets"), "got: {reply}");
            assert!(
                reply.contains("Your active project is now '"),
                "another managed workspace survives, so the selection must move to it: {reply}"
            );
            assert!(
                crate::workspace::get_by_name("ws_del_gone")
                    .await
                    .expect("read")
                    .is_none(),
                "the row is gone"
            );
            assert!(
                board_store()
                    .get_ticket(&ticket)
                    .await
                    .expect("read")
                    .is_some(),
                "deleting a workspace must not delete its tickets"
            );
            assert_ne!(
                crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME)
                    .await
                    .as_deref(),
                Some("ws_del_gone"),
                "the active project must not stay on the deleted workspace"
            );

            // A second delete is refused with the live set named.
            let err = tool
                .execute(&ws, tool_args("delete", Some("ws_del_gone")))
                .await
                .unwrap_err()
                .to_string();
            assert!(err.contains("No managed workspace exists"), "got: {err}");
        })
        .await;
    }

    /// `use` writes the admin's stored selection — the same row the desktop's switcher writes —
    /// so it takes effect without a restart.
    #[tokio::test]
    #[serial_test::serial(gui_admin_workspace)] // writes the shared seeded admin row
    async fn use_makes_a_workspace_the_active_project() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        crate::users::test_util::with_test_workspaces(
            &[("/tmp/ws_use", "ws_use")],
            crate::users::test_util::with_admin_workspace_restored(async {
                let ws = crate::workspace::test_ws("/tmp/ws_use");
                let reply = WorkspaceTool
                    .execute(&ws, tool_args("use", Some("ws_use")))
                    .await
                    .expect("use");
                assert!(
                    reply.contains("'ws_use' is now your active project")
                        && reply.contains("without a restart"),
                    "got: {reply}"
                );
                assert_eq!(
                    crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME)
                        .await
                        .as_deref(),
                    Some("ws_use")
                );

                // A name that is not managed is refused, and the selection is left alone.
                let err = WorkspaceTool
                    .execute(&ws, tool_args("use", Some("ws_ghost")))
                    .await
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("No managed workspace exists"), "got: {err}");
                assert_eq!(
                    crate::users::resolve_selected_workspace_name(crate::users::ADMIN_USER_NAME)
                        .await
                        .as_deref(),
                    Some("ws_use")
                );
            }),
        )
        .await;
    }

    /// A document that still staffs the retired stages reads as if those entries were absent, and
    /// the next write drops them — through the tool, not just the parser.
    #[tokio::test]
    async fn a_stored_profile_that_still_staffs_the_retired_stages_reads_as_absent() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/ws_retired_stages");
        crate::util::test::create_test_workspace("/tmp/ws_retired_stages", "ws_retired_stages")
            .await;
        crate::workspace::store()
            .set_profile(
                "ws_retired_stages",
                Some(
                    r#"{"roles":{"analysis":"builtin","in_sanitation":"builtin","reviewer":"none"},
                        "criteria":{"analysis":"an old list"}}"#,
                ),
            )
            .await
            .expect("seed a document an older build wrote");

        let read = show_profile("ws_retired_stages")
            .await
            .expect("read the profile");
        assert!(
            !read.contains("analysis") && !read.contains("in_sanitation"),
            "the retired stages are not named: {read}"
        );
        assert!(
            read.contains("- reviewer: none"),
            "the live entries beside them survive: {read}"
        );

        WorkspaceTool
            .execute(
                &ws,
                json!({
                    "action": "set_profile",
                    "workspace": "ws_retired_stages",
                    "stage": "tester",
                    "criteria": "the diff holds up",
                }),
            )
            .await
            .expect("write the profile");
        let stored = crate::workspace::get_by_name("ws_retired_stages")
            .await
            .expect("read the workspace")
            .expect("the workspace exists")
            .profile
            .expect("the profile is not the default");
        assert!(
            !stored.contains("analysis") && !stored.contains("in_sanitation"),
            "the write drops the retired stages: {stored}"
        );
        assert!(
            stored.contains(r#""reviewer":"none""#),
            "the live entries survive: {stored}"
        );
    }

    /// An edit on an unconfirmed workspace promises no next round: the pipeline is not running at
    /// all, and neither the edit nor the reset is what lifts that.
    #[tokio::test]
    async fn an_edit_on_an_unconfirmed_workspace_says_its_pipeline_still_waits() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/ws_unconfirmed_edit");
        crate::util::test::create_test_workspace("/tmp/ws_unconfirmed_edit", "ws_unconfirmed_edit")
            .await;
        crate::util::test::unconfirm_test_workspace("ws_unconfirmed_edit").await;

        let reply = WorkspaceTool
            .execute(
                &ws,
                json!({
                    "action": "set_profile",
                    "workspace": "ws_unconfirmed_edit",
                    "stage": "reviewer",
                    "role": "none",
                }),
            )
            .await
            .expect("set profile");
        assert!(
            reply.contains("still waits for the profile to be confirmed")
                && !reply.contains("takes effect from the next stage round"),
            "got: {reply}"
        );

        let reply = WorkspaceTool
            .execute(&ws, tool_args("reset_profile", Some("ws_unconfirmed_edit")))
            .await
            .expect("reset");
        assert!(
            reply.contains("reset to the default")
                && reply.contains("still waits for the profile to be confirmed"),
            "got: {reply}"
        );
    }

    /// A criteria text at the new bound is accepted and used, two of them fit one profile, and the
    /// read-back never cuts one short: a text too long for the answer is omitted with a pointer to
    /// where the owner reads it whole.
    #[tokio::test]
    async fn criteria_at_the_bound_are_stored_and_an_oversized_read_back_points_at_the_editor() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let ws = crate::workspace::test_ws("/tmp/ws_profile_bound");
        let tool = WorkspaceTool;
        crate::util::test::create_test_workspace("/tmp/ws_profile_bound", "ws_profile_bound").await;
        tool.execute(&ws, tool_args("confirm_profile", Some("ws_profile_bound")))
            .await
            .expect("confirm");

        // Multi-line, so the JSON escaping the document cap must absorb is exercised.
        let mut text = String::new();
        while text.len() + 101 <= crate::workspace_profile::MAX_CRITERIA_BYTES {
            text.push_str(&"x".repeat(100));
            text.push('\n');
        }
        text.push_str(&"x".repeat(crate::workspace_profile::MAX_CRITERIA_BYTES - text.len()));
        assert_eq!(text.len(), crate::workspace_profile::MAX_CRITERIA_BYTES);
        for stage in ["reviewer", "tester"] {
            tool.execute(
                &ws,
                json!({
                    "action": "set_profile",
                    "workspace": "ws_profile_bound",
                    "stage": stage,
                    "criteria": text,
                }),
            )
            .await
            .expect("a text at the bound is accepted");
        }
        let profile = crate::workspace_profile::Profile::resolve(
            managed_workspace("ws_profile_bound")
                .await
                .expect("workspace")
                .profile
                .as_deref(),
        )
        .expect("two texts at the bound make one readable profile");
        assert_eq!(
            profile.criteria(Slot::Reviewer).map(str::len),
            Some(crate::workspace_profile::MAX_CRITERIA_BYTES)
        );
        assert_eq!(
            profile.criteria(Slot::Tester).map(str::len),
            Some(crate::workspace_profile::MAX_CRITERIA_BYTES)
        );

        let read = tool
            .execute(&ws, tool_args("profile", Some("ws_profile_bound")))
            .await
            .expect("profile");
        for stage in ["reviewer", "tester"] {
            assert!(
                read.contains(&format!("- {stage} criteria: omitted — 20480 bytes")),
                "a text too long for the answer is omitted whole: {read}"
            );
        }
        assert!(
            read.contains("Settings → Workspaces → profile"),
            "the owner is told where to read it in full: {read}"
        );
        assert!(
            read.len() < crate::util::TOOL_OUTPUT_BUDGET_BYTES,
            "the answer stays inside the tool-output budget, so nothing is cut: {}",
            read.len()
        );
    }
}
