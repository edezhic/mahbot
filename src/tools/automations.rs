//! The `automations` tool: the Assistant's own automations — one that fires a notification back
//! into its conversation when due, the active ones, and removal — behind one `action`.
//!
//! Also the argument contract a trigger's check must meet: [`refuse_unusable_arguments`] settles
//! from the tool's own schema whether a stored call can ever run, at arming and again at fire time.
//!
//! Every action acts on the calling session's own automations, so the tool cannot be an
//! automation's own check: there is no session behind one ([`Tool::runs_as_a_check`]).

use std::borrow::Cow;
use std::fmt::Write as _;

use super::string_property;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::json;

use crate::Workspace;
use crate::automations::{
    AutomationTarget, Entitlement, Schedule, Trigger, add_automation, format_fire_time,
    list_automations, remove_automation,
};
use crate::tools::Tool;
use crate::tools::one_action;
use crate::util::one_line;

const TRIGGER_ARGUMENTS_HINT: &str =
    "a trigger passes only the arguments the tool declares, with its own types and required fields";

struct AssistantIdentity {
    agent_id: String,
    user_name: String,
}

fn identity() -> Result<AssistantIdentity> {
    let (agent_id, user_name) = crate::agent::tool_identity()?;
    Ok(AssistantIdentity {
        agent_id,
        user_name,
    })
}

/// The one automation tool the model sees: `action` selects the engine below.
pub struct AutomationsTool {
    /// The actions this holder may run; a grant narrows them.
    actions: Vec<&'static str>,
}

/// The actions the tool dispatches, narrowest first: a bare `automations` grant is the read-only
/// listing, which is also the first entry [`crate::tools::grants::held_kinds`] displays for it.
pub(crate) const ACTIONS: [&str; 3] = ["list", "add", "remove"];

impl Default for AutomationsTool {
    fn default() -> Self {
        Self {
            actions: ACTIONS.to_vec(),
        }
    }
}

impl AutomationsTool {
    /// Every action — the Assistant's own tool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A custom role's variant: exactly the granted actions, never empty.
    #[must_use]
    pub fn granted(kinds: &[String]) -> Self {
        let mut actions: Vec<&'static str> = ACTIONS
            .into_iter()
            .filter(|action| kinds.iter().any(|kind| kind == action))
            .collect();
        if actions.is_empty() {
            // A grant naming no kind takes the narrowest: the read-only listing.
            actions.push(ACTIONS[0]);
        }
        Self { actions }
    }
}

#[async_trait]
impl Tool for AutomationsTool {
    fn name(&self) -> &'static str {
        "automations"
    }

    fn runs_as_a_check(&self) -> bool {
        // Every action acts on the calling session's own automations.
        false
    }

    fn parameters_schema(&self) -> serde_json::Value {
        let mut properties = add_properties();
        properties.extend(remove_properties());
        properties.insert(
            "action".to_string(),
            json!({
                "type": "string",
                "enum": self.actions.clone(),
                "description": "`add` arms an automation; `list` prints the active ones; `remove` stops one by id."
            }),
        );
        super::tool_params_schema(&serde_json::Value::Object(properties), &["action"])
    }

    fn preserve_full_output(&self) -> bool {
        // Sandwich-truncating a listing would drop every automation between head and tail.
        true
    }

    async fn execute(&self, _ws: &Workspace, args: serde_json::Value) -> Result<String> {
        let action = super::get_str(&args, "action")?.trim().to_ascii_lowercase();
        let mut rest = args;
        if let Some(object) = rest.as_object_mut() {
            object.remove("action");
        }
        // Each action is the engine that used to be its own tool, so its validation and wording
        // are the ones it always had.
        match action.as_str() {
            "add" => run_add(rest).await,
            "list" => run_list().await,
            "remove" => run_remove(rest).await,
            other => Err(super::refuse_choice("action", other, &self.actions)),
        }
    }
}

/// The `add` action's arguments, declared by the one schema the model sees.
#[must_use]
fn add_properties() -> serde_json::Map<String, serde_json::Value> {
    let mut properties = serde_json::Map::new();
    properties.insert(
        "text".to_string(),
        string_property("The automation text to store"),
    );
    properties.insert(
        "fire_at".to_string(),
        string_property(
            "RFC3339/ISO-8601 absolute fire time in UTC (e.g. 2026-08-28T10:30:00Z). Convert \
             user-provided local times to UTC. Exactly one of fire_at, interval_seconds or \
             daily_time must be provided.",
        ),
    );
    properties.insert(
        "interval_seconds".to_string(),
        json!({
            "type": "integer",
            "description": "Periodic interval in seconds (minimum 5). Exactly one of fire_at, interval_seconds or daily_time must be provided."
        }),
    );
    properties.insert(
        "daily_time".to_string(),
        string_property(
            "Daily local time of day in 24-hour HH:MM (e.g. 09:00), fired every day at that time \
             in the host's local timezone. Pass the user's local time as written — do NOT convert \
             it to UTC. Exactly one of fire_at, interval_seconds or daily_time must be provided.",
        ),
    );
    properties.insert(
        "trigger".to_string(),
        json!({
            "type": "object",
            "description": crate::prompt::load_prompt("tool/add_automation_trigger.md").trim(),
            "properties": {
                "tool": string_property(
                    "Name of the tool: a usable custom tool from the <custom-tools> block, or one \
                     of the built-in tools your own tool list holds"
                ),
                "args": { "type": "object", "description": "The tool's arguments, keyed by parameter name; only the parameters it declares are accepted" }
            },
            "required": ["tool"]
        }),
    );
    properties.insert(
        "role".to_string(),
        string_property("Wake this custom role instead of the assistant; the role's name"),
    );
    properties.insert(
        "identifier".to_string(),
        string_property(
            "Optional branch identifier for the role; omit for the role's default behaviour",
        ),
    );
    properties.insert(
        "workspace".to_string(),
        string_property(
            "Optional folder the role works in — a folder path or 'personal:<user>' (a managed \
             workspace is entered only through its Manager); omit for your own personal folder",
        ),
    );
    properties
}

/// The `add` action: arms an automation, its trigger and, when it names one, its custom role.
async fn run_add(args: serde_json::Value) -> Result<String> {
    // The shell-command arm was removed: refuse the parameter rather than quietly arming a plain
    // automation; an explicit null counts as not passing it.
    if args.get("command").is_some_and(|v| !v.is_null()) {
        anyhow::bail!(
            "forbidden: the `command` parameter was removed — hint: a trigger names a \
             custom tool from your shared folder or one of the tools your Assistant holds; \
             pass `trigger` with the tool's name and its arguments"
        );
    }
    let ident = identity()?;
    let text = super::get_str(&args, "text")?;
    let fire_at = super::get_opt_str(&args, "fire_at")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let interval_seconds = super::get_opt_u64(&args, "interval_seconds")?;
    let daily_time = super::get_opt_str(&args, "daily_time")
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let schedule = match (fire_at, interval_seconds, daily_time) {
        (Some(fire), None, None) => Schedule::OneShot(fire),
        (None, Some(interval), None) => Schedule::Periodic(interval),
        (None, None, Some(time)) => Schedule::Daily(time),
        _ => anyhow::bail!(
            "Exactly one of fire_at, interval_seconds or daily_time must be provided: pass fire_at for a one-shot automation, interval_seconds for a periodic one, or daily_time for a daily local time, never more than one"
        ),
    };
    let trigger = read_trigger(&ident, &args).await?;
    let target = read_target(&args)?;
    let automation = add_automation(
        &ident.agent_id,
        &ident.user_name,
        text,
        schedule,
        trigger,
        target,
    )
    .await?;
    let display = format_fire_time(&automation.next_fire_at)?;
    let mut base = if let Some(time) = &automation.daily_time {
        format!(
            "Automation scheduled daily at {time} local time. Next fire at {display}.\nText: {text}"
        )
    } else if let Some(interval) = automation.interval_seconds {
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

/// An empty value counts as absent; `identifier`/`workspace` without a `role` are a caller error.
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

/// The tool must be one the caller can call and the arguments must fit its declared interface
/// exactly: an undeclared argument is refused rather than stored, since an automation passing
/// arguments that do nothing is the dead state this exists to avoid. Which namespace the name
/// belongs to is [`resolve_check`]'s answer, recorded with the check for the fire path.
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

/// Which namespace a check's name belongs to — `true` for a built-in — and the arguments it
/// stores.
///
/// The shared folder decides: a usable script of that name resolves under the armer's script
/// grants, a broken one is refused rather than quietly arming the built-in of the same name, and
/// any other name is a built-in the caller's set holds. A name the grant does not reach never
/// reads the folder. The grant is read for a built-in too, since a script of that name the armer
/// reaches would take precedence.
async fn resolve_check(
    entitlement: &Entitlement,
    tool: &str,
    supplied: &serde_json::Map<String, serde_json::Value>,
) -> Result<(bool, serde_json::Map<String, serde_json::Value>)> {
    let grant = entitlement.scripts();
    if !grant.reaches(tool) {
        return builtin_arguments(entitlement, tool, supplied).map(|args| (true, args));
    }
    let listings = crate::tools::custom::list_tool_listings()
        .await
        .map_err(|e| anyhow::anyhow!("the shared folder could not be read: {e}"))?;
    match listings.iter().find(|listing| listing.name() == tool) {
        Some(crate::tools::custom::ToolListing::Usable(_)) => {
            let resolved = grant
                .resolve_in(&listings, tool, supplied, true)
                .map_err(crate::tools::custom::CallRefusal::into_error)?;
            Ok((false, resolved.args))
        }
        // Refusing it keeps the built-in of the same name from quietly taking its place at fire
        // time.
        Some(crate::tools::custom::ToolListing::Broken(_)) => {
            Err(crate::tools::custom::CallRefusal::NotUsable {
                name: tool.to_string(),
            }
            .into_error())
        }
        None => builtin_arguments(entitlement, tool, supplied).map(|args| (true, args)),
    }
}

/// A guessed name, a missing required field or a wrongly-shaped value is refused before it is
/// stored.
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

/// A refusal when the armer's set does not hold it, or holds one this machine cannot serve.
fn builtin_of(tool: &str, held: Vec<Box<dyn Tool>>) -> anyhow::Result<Box<dyn Tool>> {
    let Some(builtin) = held.into_iter().find(|held| held.name() == tool) else {
        return Err(cannot_be_a_trigger(tool));
    };
    if !builtin.is_advertised() {
        return Err(not_served_now(tool));
    }
    Ok(builtin)
}

/// One message, because the caller's remedy is the same, and it reveals nothing about the folder.
fn cannot_be_a_trigger(tool: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "forbidden: \"{tool}\" cannot be a trigger — hint: a trigger names a usable shared-folder \
         script, or one of the built-in tools your own role holds that does its work on its own and \
         reports back; a tool that acts through the conversation (adding or removing automations, \
         sending a message, dispatching a round) is not a check"
    )
}

/// Its remedy is to install what the tool needs, not to pick another tool.
fn not_served_now(tool: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "forbidden: \"{tool}\" is not available on this machine right now — hint: what it needs \
         (a managed runtime, a browser) must be installed and working before a check can name it"
    )
}

/// `None` when the caller is an Assistant. A custom role's own set, not the account Assistant's, is
/// what its trigger is entitled against, so a role that may not call `computer` cannot arm one.
fn armer_role(agent_id: &str) -> Option<String> {
    crate::address::AgentAddress::parse(agent_id)
        .and_then(|address| address.custom_role_name().map(str::to_string))
}

/// The `list` action: the calling session's own active automations.
async fn run_list() -> Result<String> {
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
        let schedule = automation.schedule_label();
        let text = one_line(&automation.text);
        let _ = write!(
            out,
            "- {}, {schedule}, {text}, next fire: {}",
            automation.id, display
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

/// The `remove` action's argument.
#[must_use]
fn remove_properties() -> serde_json::Map<String, serde_json::Value> {
    let mut properties = serde_json::Map::new();
    properties.insert(
        "id".to_string(),
        string_property("The automation id to remove/stop"),
    );
    properties
}

/// The `remove` action: stops one of the calling session's automations by id.
async fn run_remove(args: serde_json::Value) -> Result<String> {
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

/// The action an object envelope names; an undeclared name is refused here. A plain string action
/// is checked against the schema's declared choices by [`check_choices`] after flattening.
fn object_action_name(args: &serde_json::Value) -> Option<&str> {
    match args.get("action") {
        Some(serde_json::Value::Object(inner)) => one_action(inner).map(|(action, _)| action),
        _ => None,
    }
}

fn action_entry<'a>(schema: &'a serde_json::Value, action: &str) -> Option<&'a serde_json::Value> {
    schema
        .get("properties")?
        .get("action")?
        .get("oneOf")?
        .as_array()?
        .iter()
        .find_map(|branch| branch.get("properties")?.get(action))
}

/// The tool's own properties plus the named action's, the tool's winning where both declare one.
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

/// Whether a plain string is shaped like one of a schema's choice names. The alternative
/// spellings a tool also accepts — stringified JSON, XML, CDATA, a bare URL — never are.
fn is_choice_shaped(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// The action names a `oneOf` action property declares: each branch's single property key.
fn one_of_action_names(action_property: &serde_json::Value) -> Option<Vec<&str>> {
    action_property
        .get("oneOf")?
        .as_array()?
        .iter()
        .map(|branch| {
            let properties = branch.get("properties")?.as_object()?;
            if properties.len() != 1 {
                return None;
            }
            properties.keys().next().map(String::as_str)
        })
        .collect()
}

/// The string values a property's `enum` declares.
fn enum_choices(property: &serde_json::Value) -> Option<Vec<&str>> {
    let choices: Vec<&str> = property
        .get("enum")?
        .as_array()?
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    (!choices.is_empty()).then_some(choices)
}

/// The exact string choices a property declares: an `enum` of strings, or the branch names of a
/// `oneOf` action property. `None` declares no exact choice, so any value is left to the tool.
fn declared_choices(property: &serde_json::Value) -> Option<Vec<&str>> {
    one_of_action_names(property).or_else(|| enum_choices(property))
}

/// Whether the tool normalizes a field's spelling before matching its declared choices: the
/// `automations` and `stray_processes` actions, and `read`'s picture `format`. Every other field
/// matches its declared choice exactly, so a case variant the tool would refuse is refused here
/// too.
fn normalizes_case(tool: &str, field: &str) -> bool {
    matches!(
        (tool, field),
        ("automations" | "stray_processes", "action") | ("read", "format")
    )
}

/// Whether a property's declared choices accept `value`; a property declaring none accepts any.
fn choice_accepts(tool: &str, field: &str, property: &serde_json::Value, value: &str) -> bool {
    declared_choices(property).is_none_or(|choices| {
        choices.iter().any(|choice| {
            if normalizes_case(tool, field) {
                choice.eq_ignore_ascii_case(value)
            } else {
                *choice == value
            }
        })
    })
}

/// Refuse a plain string outside the exact choices a property declares. Only a choice-shaped value
/// is checked; a field the tool normalizes matches case-insensitively.
fn refuse_undeclared_choice(
    tool: &str,
    field: &str,
    property: &serde_json::Value,
    value: &str,
    hint: &str,
) -> anyhow::Result<()> {
    if !is_choice_shaped(value) || choice_accepts(tool, field, property, value) {
        return Ok(());
    }
    anyhow::bail!("unknown {field} '{value}' — {hint}");
}

/// A `oneOf`/`anyOf` of object variants (`document`'s content blocks): a string field is refused
/// only when every branch that constrains it refuses the value. A branch that omits the key
/// accepts it unless it forbids extra properties.
fn check_variant_choices(
    tool: &str,
    branches: &[serde_json::Value],
    object: &serde_json::Map<String, serde_json::Value>,
    hint: &str,
) -> anyhow::Result<()> {
    for (key, value) in object {
        let Some(text) = value.as_str() else {
            continue;
        };
        if !is_choice_shaped(text) {
            continue;
        }
        let mut constrained = false;
        let mut accepted = false;
        for branch in branches {
            let Some(property) = branch
                .get("properties")
                .and_then(serde_json::Value::as_object)
                .and_then(|properties| properties.get(key))
            else {
                if branch.get("additionalProperties") != Some(&serde_json::Value::Bool(false)) {
                    accepted = true;
                    break;
                }
                continue;
            };
            if declared_choices(property).is_some() {
                constrained = true;
            }
            if choice_accepts(tool, key, property, text) {
                accepted = true;
                break;
            }
        }
        if constrained && !accepted {
            anyhow::bail!("unknown {key} '{text}' — {hint}");
        }
    }
    Ok(())
}

/// Walk the arguments beside their schema for every declared choice: a plain string outside it is
/// a call the tool cannot dispatch, which for a stored trigger retries forever. Nested objects,
/// array items (`edits[].op`, `modifiers[]`) and `oneOf` object variants (`content[].type`) are
/// walked too. Only a choice-shaped string is refused: a tool may accept alternative spellings
/// (chrome and computer's stringified JSON, XML, CDATA, bare URL), and under-refusing never costs
/// a call the tool would run.
fn check_choices(
    tool: &str,
    field: Option<&str>,
    schema: &serde_json::Value,
    value: &serde_json::Value,
    hint: &str,
) -> anyhow::Result<()> {
    match value {
        serde_json::Value::String(text) => {
            refuse_undeclared_choice(tool, field.unwrap_or("value"), schema, text, hint)
        }
        serde_json::Value::Object(object) => {
            // A `propertyNames` enum declares the exact keys an object takes — the `computer`
            // `batch` steps, whose schema titles the key.
            if let Some(names) = schema.get("propertyNames").and_then(enum_choices) {
                let label = schema
                    .get("title")
                    .and_then(serde_json::Value::as_str)
                    .or(field)
                    .unwrap_or("value");
                for key in object.keys() {
                    if !names.iter().any(|name| *name == key) {
                        anyhow::bail!("unsupported {label} '{key}' — {hint}");
                    }
                }
            }
            if let Some(properties) = schema
                .get("properties")
                .and_then(serde_json::Value::as_object)
            {
                for (key, value) in object {
                    let Some(property) = properties.get(key) else {
                        continue;
                    };
                    check_choices(tool, Some(key), property, value, hint)?;
                }
            } else if let Some(branches) = schema
                .get("oneOf")
                .or_else(|| schema.get("anyOf"))
                .and_then(serde_json::Value::as_array)
            {
                check_variant_choices(tool, branches, object, hint)?;
            }
            Ok(())
        }
        serde_json::Value::Array(items) => {
            let items_schema = schema.get("items").or_else(|| {
                let mut with_items = schema
                    .get("oneOf")
                    .or_else(|| schema.get("anyOf"))
                    .and_then(serde_json::Value::as_array)?
                    .iter()
                    .filter_map(|branch| branch.get("items"));
                let first = with_items.next()?;
                with_items.next().is_none().then_some(first)
            });
            if let Some(items_schema) = items_schema {
                for item in items {
                    check_choices(tool, field, items_schema, item, hint)?;
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// A field it does not declare, a `required` field that is missing, a value of the wrong declared
/// `type`, or a plain string outside a declared choice: a call failing any of them can never run,
/// which for a stored call is an automation that deletes itself on its first firing. The shape
/// checked is the tool's own ([`crate::tools::flatten_action`]), so it reads the very call the tool
/// would dispatch; a multi-action envelope is resolved by the action the call names
/// ([`resolved_schema`]). A `oneOf` of bare `required` lists means "exactly one of these sets per
/// call" (`web_search` takes `query` or `expand`, never both).
///
/// # Errors
///
/// An undeclared field, a required field absent or null, none or more than one of a `oneOf`'s
/// alternatives holding, a value of another JSON type, an undeclared action or choice, or an
/// unreadable call.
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
    let args =
        crate::tools::flatten_action(args).map_err(|error| anyhow::anyhow!("{error} — {hint}"))?;
    check_arguments(tool.name(), &schema, &args, hint, true)
}

/// `exhaustive` is a tool's own top level, which declares everything it takes.
fn check_arguments(
    tool: &str,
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
    if exhaustive {
        check_choices(tool, None, schema, args, hint)?;
    }
    // A bare `object` property is a map the tool reads itself; refusing its keys would refuse a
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
            check_arguments(tool, property, value, hint, false)?;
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

    async fn arm(user: &str, args: serde_json::Value) -> Result<String> {
        arm_as(&format!("assistant:{user}"), user, args).await
    }

    /// The `add` action of the one tool, as the old tool took it.
    async fn arm_as(agent_id: &str, user: &str, mut args: serde_json::Value) -> Result<String> {
        if let Some(object) = args.as_object_mut() {
            object.insert("action".to_string(), json!("add"));
        }
        run_as(agent_id, user, args).await
    }

    async fn run_as(agent_id: &str, user: &str, args: serde_json::Value) -> Result<String> {
        let ws = crate::workspace::test_ws("arming-probe");
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some(agent_id.to_string()), async {
                crate::agent::CURRENT_TOOL_USER_NAME
                    .scope(user.to_string(), AutomationsTool::new().execute(&ws, args))
                    .await
            })
            .await
    }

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

    /// The removed `command` parameter is refused for any value, a tool the caller cannot call is
    /// refused before anything is looked up, and an undeclared argument is refused rather than
    /// stored.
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

        // Told exactly what a name nothing carries is told, so arming cannot probe the folder.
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

    /// A check runs with no conversation behind it, so a tool that acts on the calling session's
    /// own automations, or answers through the turn's channel, is refused when the automation is
    /// armed.
    #[tokio::test]
    async fn arming_refuses_a_tool_that_only_works_inside_a_conversation() {
        crate::util::test::init_management_test_stores().await;
        let (text, fire) = ("check the list", "2099-01-01T00:00:00Z");

        for tool in ["automations", "agents"] {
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

    /// Refused as unusable: never quietly replaced by the built-in of the same name, which would
    /// fire a check the user did not name.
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

    /// A custom role is entitled against its own record, not the account's Assistant set.
    #[tokio::test]
    async fn arming_a_custom_role_is_entitled_by_its_own_record() {
        crate::util::test::init_management_test_stores().await;
        crate::custom_role::create(
            "arming_role",
            "Watch the machine.",
            &["read".to_string(), "automations:add".to_string()],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create the role");
        let agent_id = crate::address::AgentAddress::custom_role("arming_role", None).id();
        let (text, fire) = ("check the machine", "2099-01-01T00:00:00Z");

        for tool in ["computer", "shell", "say", "config"] {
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

    /// A custom role reaches exactly the scripts its own record names, never the account's grants.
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

    /// One tool, three actions: each keeps its engine's own answer, and an action the tool does not
    /// declare is refused before any of them runs.
    #[tokio::test]
    async fn the_one_tool_dispatches_add_list_and_remove() {
        crate::util::test::init_management_test_stores().await;
        assert_eq!(AutomationsTool::new().name(), "automations");
        assert!(!AutomationsTool::new().runs_as_a_check());
        assert!(AutomationsTool::new().preserve_full_output());
        assert_eq!(
            AutomationsTool::new().parameters_schema()["required"],
            json!(["action"]),
            "only the action is required at the schema level"
        );
        assert_eq!(
            AutomationsTool::new().parameters_schema()["properties"]["action"]["enum"],
            json!(["list", "add", "remove"])
        );

        let user = "dispatch_guest";
        let agent = format!("assistant:{user}");
        let listed = run_as(&agent, user, json!({ "action": "list" }))
            .await
            .expect("an empty listing");
        assert_eq!(listed, "(no active automations)");

        let added = run_as(
            &agent,
            user,
            json!({
                "action": "add",
                "text": "water the plants",
                "fire_at": "2099-01-01T00:00:00Z",
            }),
        )
        .await
        .expect("the add action arms");
        assert!(added.contains("Automation set for"), "got: {added}");
        assert!(added.contains("water the plants"), "got: {added}");

        let listed = run_as(&agent, user, json!({ "action": "list" }))
            .await
            .expect("the listing reads");
        assert!(listed.contains("water the plants"), "got: {listed}");
        let id = listed
            .trim()
            .trim_start_matches("- ")
            .split(',')
            .next()
            .expect("the line starts with the id")
            .to_string();

        let removed = run_as(&agent, user, json!({ "action": "remove", "id": id }))
            .await
            .expect("the remove action stops it");
        assert!(
            removed.starts_with(&format!("Removed automation {id}")),
            "got: {removed}"
        );
        let again = run_as(&agent, user, json!({ "action": "remove", "id": id }))
            .await
            .expect("a second removal is not a failure");
        assert_eq!(again, "No active automation with that id.");

        let err = run_as(&agent, user, json!({ "action": "stop" }))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.starts_with("usage: `action` must be one of list, add, remove"),
            "got: {err}"
        );
        let err = run_as(&agent, user, json!({}))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("missing required argument \"action\""),
            "got: {err}"
        );
    }

    #[test]
    fn schema_declares_daily_time() {
        let schema = AutomationsTool::new().parameters_schema();
        let description = schema["properties"]["daily_time"]["description"]
            .as_str()
            .expect("daily_time description");
        assert!(description.contains("HH:MM"), "got: {description}");
        assert!(description.contains("do NOT convert it to UTC"));
    }

    #[tokio::test]
    async fn daily_time_arms_lists_and_refuses_bad_combinations() {
        crate::util::test::init_management_test_stores().await;
        let user = "daily_guest";
        let agent = format!("assistant:{user}");
        let added = run_as(
            &agent,
            user,
            json!({ "action": "add", "text": "morning check", "daily_time": "09:00" }),
        )
        .await
        .expect("daily add");
        assert!(
            added.contains("scheduled daily at 09:00 local time"),
            "got: {added}"
        );
        let listed = run_as(&agent, user, json!({ "action": "list" }))
            .await
            .expect("list");
        assert!(listed.contains("daily at 09:00 local"), "got: {listed}");

        let err = run_as(
            &agent,
            user,
            json!({ "action": "add", "text": "bad", "daily_time": "9:00" }),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("Invalid daily time"), "got: {err}");

        let err = run_as(
            &agent,
            user,
            json!({
                "action": "add",
                "text": "both",
                "daily_time": "09:00",
                "fire_at": "2099-01-01T00:00:00Z",
            }),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("Exactly one of fire_at, interval_seconds or daily_time"),
            "got: {err}"
        );
    }

    #[tokio::test]
    async fn list_flattens_multiline_automation_text_to_one_line() {
        crate::util::test::init_management_test_stores().await;
        let user = "flatten_guest";
        let agent = format!("assistant:{user}");
        run_as(
            &agent,
            user,
            json!({
                "action": "add",
                "text": "first line\n\nsecond   line",
                "daily_time": "13:00",
            }),
        )
        .await
        .expect("add");
        let listed = run_as(&agent, user, json!({ "action": "list" }))
            .await
            .expect("list");
        assert_eq!(listed.lines().count(), 1, "got: {listed}");
        let line = listed.lines().next().expect("one line");
        assert!(line.contains("first line second line"), "got: {line}");
    }

    /// A plain string outside a field's declared choices is refused at arming — for a `oneOf`
    /// action, an enum action, an `operation`, a nested array item and a content block — while a
    /// declared choice, a normalized spelling and an alternative spelling the tool accepts still
    /// pass.
    #[test]
    fn arming_refuses_an_undeclared_plain_string_choice_and_keeps_the_under_refusal() {
        let hint = "hint";

        let edit = crate::tools::EditTool::confined();
        let err = refuse_unusable_arguments(&edit, &json!({ "action": "pdf_rotat" }), hint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown action 'pdf_rotat'"), "got: {err}");
        refuse_unusable_arguments(
            &edit,
            &json!({ "action": "pdf_rotate", "path": "a.pdf", "degrees": 90 }),
            hint,
        )
        .expect("a declared action passes");
        let err = refuse_unusable_arguments(
            &edit,
            &json!({
                "action": "docx_edit",
                "path": "a.docx",
                "edits": [{ "op": "replace_txt", "find": "x", "replace": "y" }],
            }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown op 'replace_txt'"), "got: {err}");
        let err = refuse_unusable_arguments(
            &edit,
            &json!({
                "action": "create",
                "path": "a.docx",
                "content": [{ "type": "headng", "text": "x" }],
            }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown type 'headng'"), "got: {err}");
        refuse_unusable_arguments(
            &edit,
            &json!({
                "action": "create",
                "path": "a.docx",
                "content": [{ "type": "heading", "text": "x" }],
            }),
            hint,
        )
        .expect("a declared content block type passes");

        let config = crate::tools::ConfigTool;
        let err = refuse_unusable_arguments(&config, &json!({ "action": "snapshott" }), hint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown action 'snapshott'"), "got: {err}");
        refuse_unusable_arguments(&config, &json!({ "action": "list" }), hint)
            .expect("a declared config action passes");
        let err = refuse_unusable_arguments(&config, &json!({ "action": "LIST" }), hint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown action 'LIST'"), "got: {err}");

        let workspace = crate::tools::WorkspaceTool;
        let err = refuse_unusable_arguments(&workspace, &json!({ "action": "snapshott" }), hint)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown action 'snapshott'"), "got: {err}");
        refuse_unusable_arguments(&workspace, &json!({ "action": "list" }), hint)
            .expect("a declared workspace action passes");

        let mcp = crate::tools::McpTool::admin();
        let err =
            refuse_unusable_arguments(&mcp, &json!({ "action": "snapshott", "server": "s" }), hint)
                .unwrap_err()
                .to_string();
        assert!(err.contains("unknown action 'snapshott'"), "got: {err}");
        refuse_unusable_arguments(&mcp, &json!({ "action": "describe", "server": "s" }), hint)
            .expect("a declared mcp action passes");

        let files = crate::tools::FilesTool;
        let err =
            refuse_unusable_arguments(&files, &json!({ "operation": "remove", "path": "x" }), hint)
                .unwrap_err()
                .to_string();
        assert!(err.contains("unknown operation 'remove'"), "got: {err}");

        let computer = crate::tools::ComputerTool;
        refuse_unusable_arguments(
            &computer,
            &json!({ "action": "{\"click\": {\"x\": 1, \"y\": 1}}" }),
            hint,
        )
        .expect("stringified JSON action passes");
        let err = refuse_unusable_arguments(
            &computer,
            &json!({ "action": "click", "x": 1, "y": 1, "button": "side" }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown button 'side'"), "got: {err}");
        let err = refuse_unusable_arguments(
            &computer,
            &json!({ "action": "scroll", "direction": "sideways" }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown direction 'sideways'"), "got: {err}");
        let err = refuse_unusable_arguments(
            &computer,
            &json!({ "action": "click", "x": 1, "y": 1, "modifiers": ["meta"] }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown modifiers 'meta'"), "got: {err}");
        let err = refuse_unusable_arguments(
            &computer,
            &json!({ "action": "batch", "actions": [{ "snapshott": {} }] }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unsupported batch action 'snapshott'"),
            "got: {err}"
        );
        let err = refuse_unusable_arguments(
            &computer,
            &json!({ "action": "batch", "actions": [{ "observe": {} }] }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("unsupported batch action 'observe'"),
            "got: {err}"
        );
        refuse_unusable_arguments(
            &computer,
            &json!({ "action": "batch", "actions": [{ "click": { "x": 1, "y": 1 } }] }),
            hint,
        )
        .expect("a declared batch action passes");

        let search = crate::tools::SearchTool::default();
        let err =
            refuse_unusable_arguments(&search, &json!({ "mode": "regex", "query": "x" }), hint)
                .unwrap_err()
                .to_string();
        assert!(err.contains("unknown mode 'regex'"), "got: {err}");
        let err =
            refuse_unusable_arguments(&search, &json!({ "mode": "EXACT", "query": "x" }), hint)
                .unwrap_err()
                .to_string();
        assert!(err.contains("unknown mode 'EXACT'"), "got: {err}");

        let photocraft = crate::tools::PhotocraftTool;
        let err = refuse_unusable_arguments(
            &photocraft,
            &json!({
                "action": "run",
                "input": "a.png",
                "output": "b.png",
                "metadata": "keep",
            }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown metadata 'keep'"), "got: {err}");

        let hyperframes =
            crate::tools::HyperframesTool::new(crate::tools::path::PathAccess::Workspace);
        let err = refuse_unusable_arguments(
            &hyperframes,
            &json!({
                "action": "render",
                "input": "a.html",
                "output": "b.avi",
                "format": "avi",
            }),
            hint,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown format 'avi'"), "got: {err}");

        let chrome =
            crate::tools::ChromeTool::new(crate::tools::chrome::ChromeRunSessions::ephemeral());
        refuse_unusable_arguments(&chrome, &json!({ "action": "https://example.com" }), hint)
            .expect("a bare URL action passes");
        let read = crate::tools::ReadTool::new(
            crate::tools::path::PathAccess::Workspace,
            crate::tools::chrome::ChromeRunSessions::ephemeral(),
        );
        refuse_unusable_arguments(&read, &json!({ "path": "a.png", "format": "jpg" }), hint)
            .expect("the `jpg` alias passes");
        let err =
            refuse_unusable_arguments(&read, &json!({ "path": "a.png", "format": "gif" }), hint)
                .unwrap_err()
                .to_string();
        assert!(err.contains("unknown format 'gif'"), "got: {err}");
        let stray = crate::tools::StrayProcessesTool;
        refuse_unusable_arguments(&stray, &json!({ "action": "LIST", "path": "x" }), hint)
            .expect("a normalized spelling passes");
    }
}
