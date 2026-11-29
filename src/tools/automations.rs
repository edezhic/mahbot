//! Automation tools — add, list, and remove the Assistant's own automations: create one that
//! fires a notification back into its conversation when due, list the active ones, remove one.
//!
//! Also the argument contract a trigger's check has to meet: [`refuse_unusable_arguments`] settles
//! from the tool's own schema whether a stored call can ever run. The arming path applies it before
//! storing one and the fire path applies it again, so a built-in and a shared-folder script answer
//! an argument that no longer fits the same way.
//!
//! A result is a tool result like any other.
//!
//! All three act on the calling session's own automations, so none of them can be an automation's
//! own check: there is no session behind one ([`Tool::runs_as_a_check`]).

use std::borrow::Cow;
use std::fmt::Write as _;

use anyhow::Result;
use async_trait::async_trait;
use serde_json::json;

use crate::Workspace;
use crate::automations::{
    AutomationTarget, Entitlement, Trigger, add_automation, format_fire_time, list_automations,
    remove_automation,
};
use crate::tools::Tool;
use crate::tools::one_action;

/// The hint an arming refusal gives: a check's arguments are the tool's own, so only the ones it
/// declares are accepted.
const TRIGGER_ARGUMENTS_HINT: &str =
    "a trigger passes only the arguments the tool declares, with its own types and required fields";

/// The agent id plus the raw user name (for storing the owner and routing the firing).
struct AssistantIdentity {
    agent_id: String,
    user_name: String,
}

/// From the tool task-locals; bails when there is no user/agent context.
fn identity() -> Result<AssistantIdentity> {
    let (agent_id, user_name) = crate::agent::tool_identity()?;
    Ok(AssistantIdentity {
        agent_id,
        user_name,
    })
}

/// The `add_automation` tool. An automation may carry a `trigger`: one tool the armer can call —
/// a shared-folder script its record names, or one of the tools its own set holds — plus that
/// tool's arguments, run at fire time so the Assistant is woken only when the check reports
/// something.
pub struct AddAutomationTool;

#[async_trait]
impl Tool for AddAutomationTool {
    fn name(&self) -> &'static str {
        "add_automation"
    }

    fn runs_as_a_check(&self) -> bool {
        false
    }

    fn parameters_schema(&self) -> serde_json::Value {
        let mut properties = serde_json::Map::new();
        properties.insert(
            "text".to_string(),
            json!({
                "type": "string",
                "description": "The automation text to store"
            }),
        );
        properties.insert(
            "fire_at".to_string(),
            json!({
                "type": "string",
                "description": "RFC3339/ISO-8601 absolute fire time in UTC (e.g. 2026-08-28T10:30:00Z). Convert user-provided local times to UTC."
            }),
        );
        properties.insert(
            "interval_seconds".to_string(),
            json!({
                "type": "integer",
                "description": "Periodic interval in seconds (minimum 5). Exactly one of fire_at or interval_seconds must be provided."
            }),
        );
        properties.insert(
            "trigger".to_string(),
            json!({
                "type": "object",
                "description": crate::prompt::load_prompt("tool/add_automation_trigger.md").trim(),
                "properties": {
                    "tool": { "type": "string", "description": "Name of the tool: a usable custom tool from the <custom-tools> block, or one of the built-in tools your own tool list holds" },
                    "args": { "type": "object", "description": "The tool's arguments, keyed by parameter name; only the parameters it declares are accepted" }
                },
                "required": ["tool"]
            }),
        );
        properties.insert(
            "role".to_string(),
            json!({
                "type": "string",
                "description": "Wake this custom role instead of the assistant; the role's name"
            }),
        );
        properties.insert(
            "identifier".to_string(),
            json!({
                "type": "string",
                "description": "Optional branch identifier for the role; omit for the role's default behaviour"
            }),
        );
        properties.insert(
            "workspace".to_string(),
            json!({
                "type": "string",
                "description": "Optional folder the role works in — a managed workspace name or an absolute path; omit for your own personal folder"
            }),
        );
        super::tool_params_schema(&json!(properties), &["text"])
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> Result<String> {
        // The shell-command arm was removed: refuse the parameter rather than quietly arming a
        // plain automation. An explicit null counts as not passing it, as elsewhere; any other
        // value is refused.
        if args.get("command").is_some_and(|v| !v.is_null()) {
            anyhow::bail!(
                "forbidden: the `command` parameter was removed — hint: a trigger names a \
                 custom tool from your shared folder or one of the tools your Assistant holds; \
                 pass `trigger` with the tool's name and its arguments"
            );
        }
        let ident = identity()?;
        let text = super::get_str(&args, "text")?;
        let fire_at = super::get_opt_str(&args, "fire_at");
        let interval_seconds = super::get_opt_u64(&args, "interval_seconds")?;
        let trigger = read_trigger(&ident, &args).await?;
        let target = read_target(&args)?;
        // A custom-role caller's session is resolved inside `add_automation`; the raw agent id is
        // passed through.
        let automation = add_automation(
            &ident.agent_id,
            &ident.user_name,
            text,
            fire_at,
            interval_seconds,
            trigger,
            target,
        )
        .await?;
        let display = format_fire_time(&automation.next_fire_at)?;
        let mut base = if let Some(interval) = automation.interval_seconds {
            format!(
                "Automation scheduled every {interval} seconds. Next fire at {display}.\nText: {text}"
            )
        } else {
            format!("Automation set for {display}.\nText: {text}")
        };
        if let Some(trigger) = &automation.trigger {
            let _ = write!(base, "\nTrigger: {}", trigger.render());
        }
        if let Some(target) = automation.role_target() {
            let _ = write!(base, "\n{target}");
        }
        Ok(base)
    }
}

/// An empty/whitespace value counts as absent; `identifier`/`workspace` without a `role` are a
/// caller error. The authority check (only the admin may address a role) lives in
/// [`add_automation`].
fn read_target(args: &serde_json::Value) -> Result<Option<AutomationTarget>> {
    let normalized = |key: &str| {
        super::get_opt_str(args, key)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    };
    let Some(role) = normalized("role") else {
        anyhow::ensure!(
            normalized("identifier").is_none() && normalized("workspace").is_none(),
            "usage: `identifier` and `workspace` only apply to an automation addressed to a custom \
             role — pass `role` too"
        );
        return Ok(None);
    };
    Ok(Some(AutomationTarget {
        role,
        identifier: normalized("identifier"),
        workspace: normalized("workspace"),
    }))
}

/// The `trigger` argument as a stored check. The tool it names must be one the caller can call, and
/// the arguments must fit that tool's declared interface exactly — an argument the tool does not
/// declare is refused here rather than stored, because an automation passing arguments that do
/// nothing is the dead state this exists to avoid. Which of the two namespaces the name belongs to
/// is [`resolve_check`]'s answer, recorded with the check so the fire path dispatches on it.
async fn read_trigger(
    ident: &AssistantIdentity,
    args: &serde_json::Value,
) -> Result<Option<Trigger>> {
    let trigger = match args.get("trigger") {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(v @ serde_json::Value::Object(_)) => v,
        Some(other) => return Err(super::wrong_type("trigger", "an object", other)),
    };
    let tool = super::get_str(trigger, "tool")?;
    let supplied = super::get_object(trigger, "args")?;
    // Recorded with the trigger so the fire-time check rebuilds the very set this one builds.
    let role = armer_role(&ident.agent_id);
    let Some(entitlement) = Entitlement::of(&ident.user_name, role.as_deref()).await? else {
        anyhow::bail!("forbidden: the custom role this turn runs under no longer exists");
    };
    let (builtin, stored) = resolve_check(&entitlement, tool, &supplied).await?;
    Ok(Some(Trigger {
        tool: tool.to_string(),
        args: stored,
        builtin,
        entitled_by_role: role,
    }))
}

/// Which namespace a check's name belongs to, and the arguments it stores: `true` for a built-in.
///
/// The shared folder decides. A usable script of that name is resolved under the armer's own script
/// grants, a broken one is refused as unusable rather than quietly arming the built-in of the same
/// name, and any other name is a built-in the caller's own set holds — checked by building that set,
/// so the tool that fires is the very variant the check entitled. A name the armer's own grant does
/// not reach never reads the folder: it is answered as a built-in exactly as if no script of that
/// name existed, so arming cannot be used to learn what the folder holds. The grant is read for a
/// built-in too, because a script of that name the armer reaches would take precedence.
async fn resolve_check(
    entitlement: &Entitlement,
    tool: &str,
    supplied: &serde_json::Map<String, serde_json::Value>,
) -> Result<(bool, serde_json::Map<String, serde_json::Value>)> {
    let grant = entitlement.scripts().await?;
    if !grant.reaches(tool) {
        return builtin_arguments(entitlement, tool, supplied).map(|args| (true, args));
    }
    let listings = crate::tools::custom::list_tool_listings()
        .await
        .map_err(|e| anyhow::anyhow!("the shared folder could not be read: {e}"))?;
    match listings.iter().find(|listing| listing.name() == tool) {
        // A script is resolved under the entitlement's own rule: a custom role reaches exactly the
        // scripts its record names, never the account's wider grants.
        Some(crate::tools::custom::ToolListing::Usable(_)) => {
            let resolved = grant
                .resolve_in(&listings, tool, supplied, true)
                .map_err(crate::tools::custom::CallRefusal::into_error)?;
            Ok((false, resolved.args))
        }
        // A script of that name exists and its header is unusable: refusing it is what keeps
        // the built-in of the same name from quietly taking its place at fire time.
        Some(crate::tools::custom::ToolListing::Broken(_)) => {
            Err(crate::tools::custom::CallRefusal::NotUsable {
                name: tool.to_string(),
            }
            .into_error())
        }
        None => builtin_arguments(entitlement, tool, supplied).map(|args| (true, args)),
    }
}

/// A built-in check's stored arguments. Its schema is the only list of arguments it accepts: a
/// guessed name, a required field left out or a value of the wrong shape is refused before it is
/// stored, so a stored check always has a chance to run.
fn builtin_arguments(
    entitlement: &Entitlement,
    tool: &str,
    supplied: &serde_json::Map<String, serde_json::Value>,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let builtin = builtin_of(tool, entitlement.tools())?;
    refuse_unusable_arguments(
        builtin.as_ref(),
        &serde_json::Value::Object(supplied.clone()),
        TRIGGER_ARGUMENTS_HINT,
    )
    .map_err(|e| anyhow::anyhow!("usage: {e}"))?;
    Ok(supplied.clone())
}

/// The built-in a check may name, out of the armer's own set: a refusal when the set does not hold
/// it, and its own refusal when the set holds one this machine cannot serve right now — arming is
/// the one moment the caller can still pick another tool, and a check stored now would only wait.
fn builtin_of(tool: &str, held: Vec<Box<dyn Tool>>) -> anyhow::Result<Box<dyn Tool>> {
    let Some(builtin) = held.into_iter().find(|held| held.name() == tool) else {
        return Err(cannot_be_a_trigger(tool));
    };
    if !builtin.is_advertised() {
        return Err(not_served_now(tool));
    }
    Ok(builtin)
}

/// The refusal for a name the caller cannot arm as a check: a tool its own role does not hold, or
/// one that does its work through the conversation rather than on its own — one message, because the
/// caller's remedy is the same. A script the caller does not reach never reads the folder, so this
/// is also the answer for a script it does not hold: it reveals nothing about what the folder
/// carries.
fn cannot_be_a_trigger(tool: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "forbidden: \"{tool}\" cannot be a trigger — hint: a trigger names a usable shared-folder \
         script, or one of the built-in tools your own role holds that does its work on its own and \
         reports back; a tool that acts through the conversation (adding or removing automations, \
         sending a message, dispatching a round) is not a check"
    )
}

/// The refusal for a tool the caller does hold but this machine cannot serve at the moment: its
/// remedy is to install what the tool needs, not to pick another tool.
fn not_served_now(tool: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "forbidden: \"{tool}\" is not available on this machine right now — hint: what it needs \
         (a managed runtime, a browser) must be installed and working before a check can name it"
    )
}

/// The custom role the calling agent belongs to, or `None` when the caller is an Assistant. A
/// custom role's own set — not the account Assistant's — is what its trigger is entitled against,
/// so a role that may not call `computer` cannot arm one that fires with the owner's identity; the
/// name is recorded with the trigger so the fire-time check rebuilds that same set.
fn armer_role(agent_id: &str) -> Option<String> {
    crate::address::AgentAddress::parse(agent_id)
        .and_then(|address| address.custom_role_name().map(str::to_string))
}

pub struct ListAutomationsTool;

#[async_trait]
impl Tool for ListAutomationsTool {
    fn name(&self) -> &'static str {
        "list_automations"
    }

    fn runs_as_a_check(&self) -> bool {
        false
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(&json!({}), &[])
    }

    fn side_effects(&self) -> bool {
        false // read-only listing
    }

    fn preserve_full_output(&self) -> bool {
        // The Assistant asks to see its automations, so the whole listing must reach it:
        // sandwich-truncating would drop every automation between head and tail, invisibly.
        true
    }

    async fn execute(&self, _ws: &Workspace, _args: serde_json::Value) -> Result<String> {
        let ident = identity()?;
        let session_id =
            crate::automations::owner_automation_session(&ident.agent_id, &ident.user_name);
        let automations = list_automations(&session_id).await?;
        if automations.is_empty() {
            return Ok("(no active automations)".to_string());
        }
        let mut out = String::new();
        for automation in automations {
            let display = format_fire_time(&automation.next_fire_at)?;
            let _ = write!(
                out,
                "- {}, {}, {}, next fire: {}",
                automation.id, automation.kind, automation.text, display
            );
            if let Some(target) = automation.role_target() {
                let _ = write!(out, ", {target}");
            }
            if let Some(trigger) = &automation.trigger {
                let _ = write!(out, ", trigger: {}", trigger.render());
            }
            out.push('\n');
        }
        Ok(out.trim().to_string())
    }
}

pub struct RemoveAutomationTool;

#[async_trait]
impl Tool for RemoveAutomationTool {
    fn name(&self) -> &'static str {
        "remove_automation"
    }

    fn runs_as_a_check(&self) -> bool {
        false
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &json!({
                "id": {
                    "type": "string",
                    "description": "The automation id to remove/stop"
                }
            }),
            &["id"],
        )
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> Result<String> {
        let ident = identity()?;
        let session_id =
            crate::automations::owner_automation_session(&ident.agent_id, &ident.user_name);
        let id = super::get_str(&args, "id")?;
        match remove_automation(&session_id, id).await? {
            Some(automation) => {
                let display = format_fire_time(&automation.next_fire_at)?;
                Ok(format!("Removed automation {id} (was set for {display})."))
            }
            None => Ok("No active automation with that id.".to_string()),
        }
    }
}

/// The action a call spelled as an `action` object names, when it names exactly one: the one
/// spelling that can only mean an action, so a name the envelope does not declare is refused rather
/// than left to the tool. A string action is the tool's own — `chrome` reads a bare URL there — so
/// only this spelling is read for the refusal.
fn object_action_name(args: &serde_json::Value) -> Option<&str> {
    match args.get("action") {
        Some(serde_json::Value::Object(inner)) => one_action(inner).map(|(action, _)| action),
        _ => None,
    }
}

/// One action's entry in the tool's `properties.action.oneOf` envelope, when it declares one.
fn action_entry<'a>(schema: &'a serde_json::Value, action: &str) -> Option<&'a serde_json::Value> {
    schema
        .get("properties")?
        .get("action")?
        .get("oneOf")?
        .as_array()?
        .iter()
        .find_map(|branch| branch.get("properties")?.get(action))
}

/// The schema that governs a flat call: the tool's own properties plus the named action's, the
/// tool's own winning where both declare one — an action opts into a tool-level argument by naming
/// it bare — with both `required` lists.
fn resolved_schema<'a>(
    schema: &'a serde_json::Value,
    args: &serde_json::Value,
) -> Cow<'a, serde_json::Value> {
    let Some(entry) = args
        .get("action")
        .and_then(serde_json::Value::as_str)
        .and_then(|action| action_entry(schema, action))
    else {
        return Cow::Borrowed(schema);
    };
    let mut resolved = schema.clone();
    if let Some(declared) = entry
        .get("properties")
        .and_then(serde_json::Value::as_object)
        && let Some(properties) = resolved
            .get_mut("properties")
            .and_then(serde_json::Value::as_object_mut)
    {
        for (key, value) in declared {
            properties
                .entry(key.clone())
                .or_insert_with(|| value.clone());
        }
    }
    if let Some(required) = entry.get("required").and_then(serde_json::Value::as_array)
        && let Some(resolved) = resolved.as_object_mut()
    {
        let list = resolved
            .entry("required")
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));
        if let Some(list) = list.as_array_mut() {
            for field in required {
                if !list.contains(field) {
                    list.push(field.clone());
                }
            }
        }
    }
    Cow::Owned(resolved)
}

/// Refuse arguments the tool's own schema could not accept: a field it does not declare, a
/// `required` field that is missing, and a value whose declared `type` it does not match. A call
/// that fails any of them can never run, which for a stored call is an automation that deletes
/// itself on its first firing — so all three are settled in one pass over one resolution of the
/// call's shape.
///
/// The call's shape is the tool's own statement of it ([`crate::Tool::normalized_arguments`]), so
/// the check reads the very call the tool would dispatch; a multi-action tool's envelope is then
/// resolved by the action that call names ([`resolved_schema`]), a `oneOf` of bare `required` lists
/// is the tool's own "exactly one of these sets per call" (`web_search` takes `query` or `expand`,
/// never both), and a declared object's own `required`/`type` entries are checked recursively.
///
/// # Errors
///
/// A field the schema does not declare, a required field that is absent or null, none or more than
/// one of a `oneOf`'s alternatives holding, a declared value of another JSON type, an action the
/// envelope does not declare, or a call the tool cannot read in any shape it accepts.
pub(crate) fn refuse_unusable_arguments(
    tool: &dyn crate::Tool,
    args: &serde_json::Value,
    hint: &str,
) -> anyhow::Result<()> {
    let schema = tool.parameters_schema();
    if let Some(action) = object_action_name(args)
        && action_entry(&schema, action).is_none()
    {
        anyhow::bail!("unknown action '{action}' — {hint}");
    }
    let args = tool
        .normalized_arguments(args)
        .map_err(|error| anyhow::anyhow!("{error} — {hint}"))?;
    check_arguments(&schema, &args, hint, true)
}

/// The whole check over one resolved call. `exhaustive` is a tool's own top level, which declares
/// everything it takes; a nested object says so itself, with `additionalProperties: false`.
fn check_arguments(
    schema: &serde_json::Value,
    args: &serde_json::Value,
    hint: &str,
    exhaustive: bool,
) -> anyhow::Result<()> {
    let Some(object) = args.as_object() else {
        return Ok(());
    };
    let resolved = resolved_schema(schema, args);
    let schema = resolved.as_ref();
    // A property declared as a bare `object` — `document`'s name-keyed `values`, `photocraft`'s
    // `canvas` — is a map the tool reads itself and accepts any keys; refusing them would refuse a
    // call the tool runs.
    if exhaustive || schema.get("additionalProperties") == Some(&serde_json::Value::Bool(false)) {
        super::refuse_unknown_fields(schema, args, hint)?;
    }
    let alternatives: Vec<&Vec<serde_json::Value>> = schema
        .get("oneOf")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|branch| branch.get("required").and_then(serde_json::Value::as_array))
        .collect();
    if !alternatives.is_empty() {
        let holds = |required: &Vec<serde_json::Value>| {
            required
                .iter()
                .filter_map(serde_json::Value::as_str)
                .all(|field| object.get(field).is_some_and(|value| !value.is_null()))
        };
        let satisfied: Vec<&Vec<serde_json::Value>> = alternatives
            .iter()
            .copied()
            .filter(|required| holds(required))
            .collect();
        let named = |sets: &[&Vec<serde_json::Value>]| {
            sets.iter()
                .map(|required| {
                    required
                        .iter()
                        .filter_map(serde_json::Value::as_str)
                        .map(|field| format!("`{field}`"))
                        .collect::<Vec<_>>()
                        .join(" + ")
                })
                .collect::<Vec<_>>()
                .join(" or ")
        };
        match satisfied.len() {
            0 => anyhow::bail!("missing required field: {} — {hint}", named(&alternatives)),
            1 => {}
            _ => anyhow::bail!(
                "{} are alternatives — pass only one of them per call — {hint}",
                named(&satisfied)
            ),
        }
    }
    if let Some(required) = schema.get("required").and_then(serde_json::Value::as_array) {
        for field in required.iter().filter_map(serde_json::Value::as_str) {
            if object.get(field).is_none_or(serde_json::Value::is_null) {
                anyhow::bail!("missing required field '{field}' — {hint}");
            }
        }
    }
    let Some(declared) = schema
        .get("properties")
        .and_then(serde_json::Value::as_object)
    else {
        return Ok(());
    };
    for (key, value) in object {
        if value.is_null() {
            continue;
        }
        let Some(property) = declared.get(key) else {
            continue;
        };
        let Some(expected) = property.get("type").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if !has_json_type(expected, value) {
            anyhow::bail!("field '{key}' must be {expected} — {hint}");
        }
        if expected == "object" {
            check_arguments(property, value, hint, false)?;
        }
    }
    Ok(())
}

/// Whether `value` is of the JSON type a schema declares. An unknown type name — a `oneOf`, a
/// `$ref` — is not this check's business.
fn has_json_type(expected: &str, value: &serde_json::Value) -> bool {
    match expected {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.as_i64().is_some() || value.as_u64().is_some(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "null" => value.is_null(),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::ProbeFile;

    /// Arm an automation as `user`, under the agent identity a live call carries.
    async fn arm(user: &str, args: serde_json::Value) -> Result<String> {
        arm_as(&format!("assistant:{user}"), user, args).await
    }

    /// Arm under a chosen agent identity: a custom role's own session is what its entitlement is
    /// read from.
    async fn arm_as(agent_id: &str, user: &str, args: serde_json::Value) -> Result<String> {
        let ws = crate::workspace::test_ws("arming-probe");
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(agent_id.to_string()), async {
                crate::agent::CURRENT_TOOL_USER_NAME
                    .scope(user.to_string(), AddAutomationTool.execute(&ws, args))
                    .await
            })
            .await
    }

    /// Whether the trigger stored on `user`'s automation naming `tool` is a built-in — the one bit
    /// the firing path dispatches on.
    async fn stored_builtin(user: &str, tool: &str) -> bool {
        let session_id =
            crate::automations::owner_automation_session(&format!("assistant:{user}"), user);
        crate::automations::list_automations(&session_id)
            .await
            .unwrap()
            .into_iter()
            .find_map(|automation| match automation.trigger {
                Some(crate::automations::StoredTrigger::Tool(trigger)) if trigger.tool == tool => {
                    Some(trigger.builtin)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("no stored trigger naming {tool} for {user}"))
    }

    /// The arming gate: the removed `command` parameter is refused for any value (an explicit null
    /// counts as not passing it), a tool the caller cannot call is refused before anything is
    /// looked up, and an argument the named tool does not declare is refused rather than stored.
    #[tokio::test]
    async fn arming_refuses_the_removed_command_an_unavailable_tool_and_undeclared_arguments() {
        crate::util::test::init_management_test_stores().await;
        let (text, fire) = ("check the city", "2099-01-01T00:00:00Z");

        for command in [json!("echo hi"), json!("")] {
            let err = arm(
                "admin",
                json!({ "text": text, "fire_at": fire, "command": command }),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.contains("was removed"), "got: {err}");
        }
        // An explicit null is not passing it, so a plain automation arms.
        arm(
            "admin",
            json!({ "text": text, "fire_at": fire, "command": null }),
        )
        .await
        .expect("a null command is not a command");

        // A guest with no grants cannot name a script that exists — and is told exactly what it is
        // told for a name nothing carries, so arming cannot be used to probe the shared folder.
        let dir = crate::tools::custom::shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("arming_probe.ts"));
        std::fs::write(
            &probe.0,
            "// @description Probe.\n// @param city string required the city\n",
        )
        .expect("write the probe tool");
        for tool in ["arming_probe", "no_such_tool_at_all"] {
            let err = arm(
                "arming_guest",
                json!({ "text": text, "fire_at": fire, "trigger": { "tool": tool } }),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.contains("cannot be a trigger"), "{tool}: {err}");
        }

        // ...and an argument the nominated tool does not declare is refused.
        let err = arm(
            "admin",
            json!({
                "text": text,
                "fire_at": fire,
                "trigger": { "tool": "arming_probe", "args": { "extra": 1 } },
            }),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.starts_with("usage: "), "got: {err}");
        assert!(err.contains("[ignored arguments: extra]"), "got: {err}");

        // The declared arguments arm, and the confirmation shows the trigger.
        let arming = json!({
            "text": text,
            "fire_at": fire,
            "trigger": { "tool": "arming_probe", "args": { "city": "Minsk" } },
        });
        let out = arm("admin", arming.clone())
            .await
            .expect("a caller with the tool arms its trigger");
        assert!(
            out.contains("Trigger: arming_probe {\"city\":\"Minsk\"}"),
            "got: {out}"
        );

        // A grant is what makes the same name reachable for a guest.
        let store = crate::users::USER_STORE.get().expect("user store");
        store.add_user("arming_grantee").await.unwrap();
        store
            .add_grant("arming_grantee", "arming_probe")
            .await
            .unwrap();
        arm("arming_grantee", arming)
            .await
            .expect("a guest granted the tool arms its trigger");

        // A script is recorded as one, so a later deletion reports itself broken instead of
        // becoming the built-in of the same name.
        assert!(!stored_builtin("admin", "arming_probe").await);
    }

    /// A trigger may name a built-in tool: it arms by name through the registry, and a guessed
    /// argument is refused against that tool's own schema before anything is stored.
    #[tokio::test]
    async fn arming_accepts_a_registry_tool_and_refuses_an_undeclared_argument() {
        crate::util::test::init_management_test_stores().await;
        let (text, fire) = ("check the clock", "2099-01-01T00:00:00Z");

        let out = arm(
            "admin",
            json!({
                "text": text,
                "fire_at": fire,
                "trigger": { "tool": "sleep", "args": {} },
            }),
        )
        .await
        .expect("a registry tool arms");
        assert!(out.contains("Trigger: sleep"), "got: {out}");
        assert!(
            stored_builtin("admin", "sleep").await,
            "a name the shared folder does not hold is recorded as a built-in"
        );

        let err = arm(
            "admin",
            json!({
                "text": text,
                "fire_at": fire,
                "trigger": { "tool": "sleep", "args": { "extra": 1 } },
            }),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.starts_with("usage: "), "got: {err}");
        assert!(err.contains("unknown field 'extra'"), "got: {err}");
    }

    /// A built-in trigger's arguments are checked against the tool's own schema when the automation
    /// is armed: a required field left out or a value of the wrong shape cannot be stored and then
    /// delete the automation on its first firing.
    #[tokio::test]
    async fn arming_refuses_a_builtin_missing_a_required_argument_or_of_the_wrong_type() {
        crate::util::test::init_management_test_stores().await;
        let (text, fire) = ("check the file", "2099-01-01T00:00:00Z");

        for args in [json!({}), json!({ "path": 5 })] {
            let err = arm(
                "admin",
                json!({
                    "text": text,
                    "fire_at": fire,
                    "trigger": { "tool": "read", "args": args },
                }),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.starts_with("usage: "), "{args}: {err}");
        }

        arm(
            "admin",
            json!({
                "text": text,
                "fire_at": fire,
                "trigger": { "tool": "read", "args": { "path": "README.md" } },
            }),
        )
        .await
        .expect("a complete call arms");
    }

    /// A tool the caller's set does not hold, and one it holds that this machine cannot serve, are
    /// both refused — with the remedy that applies to each.
    #[test]
    fn a_builtin_is_the_armers_own_and_this_machines_to_serve() {
        /// A tool whose answer to "can this machine serve me" is the test's.
        struct ProbeTool(&'static str, bool);

        #[async_trait::async_trait]
        impl Tool for ProbeTool {
            fn name(&self) -> &'static str {
                self.0
            }
            fn parameters_schema(&self) -> serde_json::Value {
                json!({ "type": "object", "properties": {} })
            }
            fn is_advertised(&self) -> bool {
                self.1
            }
            async fn execute(&self, _ws: &Workspace, _args: serde_json::Value) -> Result<String> {
                Ok(String::new())
            }
        }

        let served = || vec![Box::new(ProbeTool("probe", true)) as Box<dyn Tool>];
        let unserved = || vec![Box::new(ProbeTool("probe", false)) as Box<dyn Tool>];

        builtin_of("probe", served()).expect("a tool the set holds and this machine serves arms");

        let err = builtin_of("probe", vec![])
            .err()
            .expect("a name the set does not hold is refused")
            .to_string();
        assert!(err.contains("cannot be a trigger"), "got: {err}");
        assert!(err.contains("your own role holds"), "got: {err}");

        let err = builtin_of("probe", unserved())
            .err()
            .expect("a tool this machine cannot serve is refused")
            .to_string();
        assert!(
            err.contains("not available on this machine right now"),
            "got: {err}"
        );
        assert!(err.contains("installed and working"), "got: {err}");
    }

    /// A built-in trigger is entitled like any other tool: a guest holds `add_automation` but not
    /// `say`, `shell` or `mahbot_config`, so naming one would arm a check that runs under the
    /// owner's identity at fire time — refused when the automation is armed, before its arguments
    /// are read, and a tool the guest's Assistant does hold still arms.
    #[tokio::test]
    async fn arming_refuses_a_builtin_the_armers_assistant_does_not_hold() {
        crate::util::test::init_management_test_stores().await;
        let users = crate::users::USER_STORE.get().expect("user store");
        users.add_user("arming_builtin_guest").await.unwrap();
        let (text, fire) = ("check the machine", "2099-01-01T00:00:00Z");

        for tool in ["say", "shell", "mahbot_config", "computer"] {
            let err = arm(
                "arming_builtin_guest",
                json!({ "text": text, "fire_at": fire, "trigger": { "tool": tool } }),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.starts_with("forbidden: "), "{tool}: {err}");
            assert!(err.contains("cannot be a trigger"), "{tool}: {err}");
        }

        // A tool the guest's own Assistant holds arms, and the admin's wider set keeps its own.
        let out = arm(
            "arming_builtin_guest",
            json!({ "text": text, "fire_at": fire, "trigger": { "tool": "sleep" } }),
        )
        .await
        .expect("a tool the armer holds arms");
        assert!(out.contains("Trigger: sleep"), "got: {out}");
        arm(
            "admin",
            json!({
                "text": text,
                "fire_at": fire,
                "trigger": { "tool": "say", "args": { "text": "still here" } },
            }),
        )
        .await
        .expect("the admin's Assistant holds the voice");
    }

    /// A check runs with no conversation behind it, so a tool that acts on the calling session's
    /// own automations, or that answers through the turn's channel, can never be one: it is
    /// refused when the automation is armed, rather than deleting the automation on its first
    /// firing.
    #[tokio::test]
    async fn arming_refuses_a_tool_that_only_works_inside_a_conversation() {
        crate::util::test::init_management_test_stores().await;
        let (text, fire) = ("check the list", "2099-01-01T00:00:00Z");

        for tool in [
            "add_automation",
            "list_automations",
            "remove_automation",
            "send",
            "analyze",
        ] {
            let err = arm(
                "admin",
                json!({ "text": text, "fire_at": fire, "trigger": { "tool": tool } }),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.starts_with("forbidden: "), "{tool}: {err}");
            assert!(err.contains("cannot be a trigger"), "{tool}: {err}");
        }
    }

    /// A script whose header is unusable is refused as unusable: it must never be quietly replaced
    /// by the built-in of the same name, which would fire a check the user did not name.
    #[tokio::test]
    async fn arming_refuses_a_broken_script_instead_of_the_builtin_of_the_same_name() {
        crate::util::test::init_management_test_stores().await;
        let dir = crate::tools::custom::shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        // `search` is a built-in the admin's Assistant holds; the file carries that name with no
        // header at all, so the name is a broken script rather than the built-in.
        let probe = ProbeFile(dir.join("search.ts"));
        std::fs::write(&probe.0, "const x = 1;\n").expect("write the broken script");

        let err = arm(
            "admin",
            json!({
                "text": "check the thing",
                "fire_at": "2099-01-01T00:00:00Z",
                "trigger": { "tool": "search" },
            }),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("is not usable"), "got: {err}");
    }

    /// A custom role is entitled against its own record, not the account's Assistant set: a tool
    /// its record does not name is refused even though the owner's Assistant holds it, because the
    /// check fires with the owner's identity.
    #[tokio::test]
    async fn arming_a_custom_role_is_entitled_by_its_own_record() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "arming_role",
            "Watch the machine.",
            &["read".to_string(), "add_automation".to_string()],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the role");
        let agent_id = crate::address::AgentAddress::custom_role("arming_role", None).id();
        let (text, fire) = ("check the machine", "2099-01-01T00:00:00Z");

        for tool in ["computer", "shell", "say", "mahbot_config"] {
            let err = arm_as(
                &agent_id,
                crate::users::ADMIN_USER_NAME,
                json!({ "text": text, "fire_at": fire, "trigger": { "tool": tool } }),
            )
            .await
            .unwrap_err()
            .to_string();
            assert!(err.starts_with("forbidden: "), "{tool}: {err}");
        }

        let out = arm_as(
            &agent_id,
            crate::users::ADMIN_USER_NAME,
            json!({
                "text": text,
                "fire_at": fire,
                "trigger": { "tool": "read", "args": { "path": "README.md" } },
            }),
        )
        .await
        .expect("a tool the role's own record grants arms");
        assert!(out.contains("Trigger: read"), "got: {out}");
    }

    /// A script is entitled like a built-in: a custom role reaches exactly the scripts its own
    /// record names, never the account's grants — the check fires with the owner's identity, so the
    /// account's reach would be a privilege the role never had.
    #[tokio::test]
    async fn arming_a_script_is_entitled_by_the_arming_roles_own_record() {
        crate::util::test::init_management_test_stores().await;
        let dir = crate::tools::custom::shared_dir();
        std::fs::create_dir_all(&dir).expect("create the shared folder");
        let probe = ProbeFile(dir.join("role_script.ts"));
        std::fs::write(
            &probe.0,
            "// @description Probe.\n// @param city string required the city\n",
        )
        .expect("write the probe tool");
        // A role is created after the script it may name, so its record validates.
        for (role, tools) in [
            ("scriptless_role", Vec::new()),
            (
                "script_holding_role",
                vec![crate::tools::grants::script_entry("role_script")],
            ),
        ] {
            crate::custom_role::create(
                role,
                "Watch the city.",
                &tools,
                crate::custom_role::CustomRoleBehavior::OneOff,
            )
            .await
            .expect("create the role");
        }
        let (text, fire) = ("check the city", "2099-01-01T00:00:00Z");
        let arming = json!({
            "text": text,
            "fire_at": fire,
            "trigger": { "tool": "role_script", "args": { "city": "Minsk" } },
        });

        let scriptless = crate::address::AgentAddress::custom_role("scriptless_role", None).id();
        let err = arm_as(&scriptless, crate::users::ADMIN_USER_NAME, arming.clone())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("cannot be a trigger"), "got: {err}");

        let holding = crate::address::AgentAddress::custom_role("script_holding_role", None).id();
        let out = arm_as(&holding, crate::users::ADMIN_USER_NAME, arming.clone())
            .await
            .expect("a role that names the script arms it");
        assert!(out.contains("Trigger: role_script"), "got: {out}");

        // The account's own rule still reaches every script.
        arm("admin", arming)
            .await
            .expect("the admin's Assistant reaches the shared folder");
    }

    /// A multi-action tool keeps each action's own fields in a `properties.action.oneOf` entry and
    /// documents its calls flat, with those fields beside `action`: the checks resolve that entry by
    /// the action the call names, so an action's fields are checked as the call writes them — and a
    /// missing required one is refused rather than stored. The two other spellings of the same call
    /// (the chrome-shaped one, and the nested one the tool's own refusal advertises) are checked as
    /// the flat call they mean.
    #[test]
    fn an_actions_fields_are_checked_through_the_one_of_envelope() {
        let document =
            crate::tools::document::DocumentTool::new(crate::tools::path::PathAccess::Unrestricted);
        let check = |args: &serde_json::Value| {
            refuse_unusable_arguments(&document, args, TRIGGER_ARGUMENTS_HINT)
        };
        let flat = serde_json::json!({ "action": "pdf_rotate", "path": "in.pdf", "degrees": 90 });
        check(&flat).expect("the flat call shape the tool documents is the shape it declares");
        check(&serde_json::json!({
            "action": "pdf_rotate",
            "pdf_rotate": { "path": "in.pdf", "degrees": 90 },
        }))
        .expect("the chrome-shaped call names the same action's fields");
        check(&serde_json::json!({
            "action": { "pdf_rotate": { "path": "in.pdf", "degrees": 90 } },
        }))
        .expect("the nested call names the same action's fields");

        let missing = serde_json::json!({ "action": "pdf_rotate", "path": "in.pdf" });
        let err = refuse_unusable_arguments(&document, &missing, TRIGGER_ARGUMENTS_HINT)
            .expect_err("an action's own required field is checked");
        assert!(err.to_string().contains("degrees"), "got: {err}");
        let err = refuse_unusable_arguments(
            &document,
            &serde_json::json!({ "action": { "pdf_rotate": { "path": "in.pdf" } } }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("the nested call is checked for the action's own required fields");
        assert!(err.to_string().contains("degrees"), "got: {err}");
        let err = refuse_unusable_arguments(
            &document,
            &serde_json::json!({ "action": { "pdf_rotate": "in.pdf" } }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("a nested action whose value is not an object is refused");
        assert!(err.to_string().contains("with its arguments"), "got: {err}");

        let wrong =
            serde_json::json!({ "action": "pdf_rotate", "path": "in.pdf", "degrees": "90" });
        let err = refuse_unusable_arguments(&document, &wrong, TRIGGER_ARGUMENTS_HINT)
            .expect_err("an action's own field type is checked");
        assert!(err.to_string().contains("must be integer"), "got: {err}");

        // An `action` object is the one spelling that can only mean an action, so a name the
        // envelope does not declare is refused — carrying the hint the arming path gives. A
        // string action is the tool's own spelling to judge (see the chrome case below).
        let unknown = serde_json::json!({ "action": { "no_such_action": {} } });
        let err = refuse_unusable_arguments(&document, &unknown, TRIGGER_ARGUMENTS_HINT)
            .expect_err("an action the envelope does not declare is named");
        assert!(err.to_string().contains("unknown action"), "got: {err}");
        assert!(
            err.to_string().ends_with(TRIGGER_ARGUMENTS_HINT),
            "the refusal carries the arming hint: {err}"
        );

        let err = refuse_unusable_arguments(
            &document,
            &serde_json::json!({ "action": { "pdf_rotate": {}, "pdf_merge": {} } }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("an `action` object naming two actions is refused");
        assert!(err.to_string().contains("exactly one action"), "got: {err}");

        let err = refuse_unusable_arguments(
            &document,
            &serde_json::json!({ "action": "pdf_rotate", "path": "in.pdf", "degrees": 90, "x": 1 }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("an undeclared field is refused by the same one pass");
        assert!(err.to_string().contains("unknown field 'x'"), "got: {err}");
    }

    /// A property declared as a bare `object` is a map the tool reads itself — `document`'s
    /// name-keyed `values` — so any key is legitimate; refusing them would refuse a call the tool
    /// runs. An action that opts into a tool-level argument by naming it bare does not overwrite
    /// the fields the tool declares for it, so `metadata` is still checked by name.
    #[test]
    fn a_name_keyed_map_takes_any_key_and_a_shared_argument_keeps_its_fields() {
        let document =
            crate::tools::document::DocumentTool::new(crate::tools::path::PathAccess::Unrestricted);
        let check = |args: &serde_json::Value| {
            refuse_unusable_arguments(&document, args, TRIGGER_ARGUMENTS_HINT)
        };

        check(&serde_json::json!({
            "action": "fill_template",
            "path": "sample.docx",
            "values": { "name": "World", "anything": 1 },
        }))
        .expect("a name-keyed map declares no field to guess");

        // `metadata` is declared by the tool itself and each PDF action opts into it by naming it
        // bare: the tool's own fields survive the merge, so a guessed one is still refused.
        check(&serde_json::json!({
            "action": "pdf_rotate",
            "path": "in.pdf",
            "degrees": 90,
            "metadata": { "title": "A report" },
        }))
        .expect("a declared metadata field is accepted");

        let err = refuse_unusable_arguments(
            &document,
            &serde_json::json!({
                "action": "pdf_rotate",
                "path": "in.pdf",
                "degrees": 90,
                "metadata": { "no_such_pdf_field": "x" },
            }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("the tool's own metadata fields are still the exhaustive list");
        assert!(
            err.to_string()
                .contains("unknown field 'no_such_pdf_field'"),
            "got: {err}"
        );
    }

    /// A string `action` the envelope does not name is the tool's own spelling to judge: `chrome`
    /// reads a bare URL there, so the schema-level check leaves it alone rather than refusing a call
    /// the tool would run.
    #[test]
    fn a_string_action_outside_the_envelope_is_left_to_the_tool() {
        let chrome = crate::tools::chrome::ChromeTool::new(
            crate::tools::chrome::ChromeRunSessions::for_run("schema-probe"),
        );
        refuse_unusable_arguments(
            &chrome,
            &serde_json::json!({ "action": "https://example.com" }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect("a bare URL is chrome's own spelling of `open`");
        refuse_unusable_arguments(
            &chrome,
            &serde_json::json!({ "action": "no_such_action" }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect("a string the envelope does not name is the tool's to refuse");
        // An object naming an action is a call no tool can read.
        let err = refuse_unusable_arguments(
            &chrome,
            &serde_json::json!({ "action": { "no_such_action": {} } }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("an object naming an unknown action is refused");
        assert!(err.to_string().contains("unknown action"), "got: {err}");
    }

    /// A `oneOf` of bare `required` lists is the tool's own "exactly one of these sets per call": a
    /// call satisfying none — or more than one — is one the tool refuses, so it is refused at arm
    /// time instead of being stored and deleted on its first firing.
    #[test]
    fn a_one_of_of_required_lists_takes_exactly_one() {
        let web_search = crate::tools::web_search::WebSearchTool::from_config(
            Some("deepseek"),
            Some("key".to_string()),
            None,
        )
        .expect("a configured provider builds the tool");
        let err =
            refuse_unusable_arguments(&web_search, &serde_json::json!({}), TRIGGER_ARGUMENTS_HINT)
                .expect_err("a call satisfying neither alternative is refused");
        assert!(
            err.to_string().contains("`query` or `expand`"),
            "got: {err}"
        );
        let err = refuse_unusable_arguments(
            &web_search,
            &serde_json::json!({ "query": "x", "expand": 3 }),
            TRIGGER_ARGUMENTS_HINT,
        )
        .expect_err("a call satisfying both alternatives is refused");
        assert!(err.to_string().contains("are alternatives"), "got: {err}");
        for args in [
            serde_json::json!({ "query": "x" }),
            serde_json::json!({ "expand": 3 }),
        ] {
            refuse_unusable_arguments(&web_search, &args, TRIGGER_ARGUMENTS_HINT)
                .expect("one alternative satisfies the call");
        }
    }
}
