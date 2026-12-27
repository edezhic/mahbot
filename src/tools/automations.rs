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
    Automation, AutomationTarget, Entitlement, Schedule, Trigger, add_automation, format_fire_time,
    list_user_automations, remove_user_automation,
};
use crate::tools::Tool;
use crate::tools::one_action;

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

/// An optional string argument trimmed; empty counts as absent, and a present non-string reads as
/// absent (the lenient `get_opt_str` contract).
fn optional_trimmed(args: &serde_json::Value, key: &str) -> Option<String> {
    super::get_opt_str(args, key)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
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
    let fire_at = optional_trimmed(&args, "fire_at");
    let interval_seconds = super::get_opt_u64(&args, "interval_seconds")?;
    let daily_time = optional_trimmed(&args, "daily_time");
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
    let automation = add_automation(&ident.user_name, text, schedule, trigger, target).await?;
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
    let Some(role) = optional_trimmed(args, "role") else {
        anyhow::ensure!(
            optional_trimmed(args, "identifier").is_none()
                && optional_trimmed(args, "workspace").is_none(),
            "usage: `identifier` and `workspace` only apply to an automation addressed to a custom \
             role — pass `role` too"
        );
        return Ok(None);
    };
    Ok(Some(AutomationTarget {
        role,
        identifier: optional_trimmed(args, "identifier"),
        workspace: optional_trimmed(args, "workspace"),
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
fn armer_role(_agent_id: &str) -> Option<String> {
    crate::agent::tool_conversation().and_then(|conv| {
        matches!(
            conv.kind,
            crate::conversations::Kind::Role
                | crate::conversations::Kind::RoleBranch
                | crate::conversations::Kind::RoleRun
        )
        .then_some(conv.role)
        .filter(|role| !role.is_empty())
    })
}

/// The account whose automations a call acts on: the calling conversation's account, or the
/// command line's user.
#[expect(
    clippy::unused_async,
    reason = "kept async to match the other tool action helpers"
)]
async fn owner_account() -> Result<String> {
    if let Some(conv) = crate::agent::tool_conversation() {
        return Ok(conv.account);
    }
    Ok(crate::agent::tool_user_name())
}

/// The `list` action: the calling account's own active automations, role-addressed ones included.
async fn run_list() -> Result<String> {
    let owner_account = owner_account().await?;
    let automations = list_user_automations(&owner_account).await?;
    if automations.is_empty() {
        return Ok("(no active automations)".to_string());
    }
    Ok(automations
        .iter()
        .map(Automation::list_line)
        .collect::<Vec<_>>()
        .join("\n"))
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

/// The `remove` action: stops one of the calling account's automations by id.
async fn run_remove(args: serde_json::Value) -> Result<String> {
    let owner_account = owner_account().await?;
    let id = super::get_str(&args, "id")?;
    match remove_user_automation(&owner_account, id).await? {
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

    #[test]
    fn automations_tool_exposes_actions_and_grants_narrow_to_list() {
        let tool = AutomationsTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(
            schema["properties"]["action"]["enum"],
            json!(["list", "add", "remove"])
        );
        let narrow = AutomationsTool::granted(&["remove".to_string()]);
        assert_eq!(
            narrow.parameters_schema()["properties"]["action"]["enum"],
            json!(["remove"])
        );
        let bare = AutomationsTool::granted(&[]);
        assert_eq!(
            bare.parameters_schema()["properties"]["action"]["enum"],
            json!(["list"])
        );
    }

    #[test]
    fn object_action_name_reads_only_object_envelopes() {
        assert_eq!(
            object_action_name(&json!({"action": {"list": {}}})),
            Some("list")
        );
        assert_eq!(
            object_action_name(&json!({"action": {"list": {}, "add": {}}})),
            None
        );
        assert_eq!(object_action_name(&json!({"action": "list"})), None);
    }

    #[test]
    fn optional_trimmed_treats_empty_and_non_string_as_absent() {
        let args = json!({"a": "  value  ", "b": "   ", "c": 42, "d": null});
        assert_eq!(optional_trimmed(&args, "a"), Some("value".to_string()));
        assert_eq!(optional_trimmed(&args, "b"), None);
        assert_eq!(optional_trimmed(&args, "c"), None);
        assert_eq!(optional_trimmed(&args, "d"), None);
        assert_eq!(optional_trimmed(&args, "missing"), None);
    }

    #[test]
    fn resolved_schema_merges_the_named_action_properties() {
        let schema = json!({
            "type": "object",
            "properties": {
                "action": {
                    "oneOf": [
                        {
                            "type": "object",
                            "properties": {
                                "add": {
                                    "type": "object",
                                    "properties": {"text": {"type": "string"}},
                                    "required": ["text"]
                                }
                            }
                        },
                        {
                            "type": "object",
                            "properties": {"list": {"type": "object"}}
                        }
                    ]
                },
                "shared": {"type": "string"}
            }
        });
        let resolved = resolved_schema(&schema, &json!({"action": "add"}));
        assert_eq!(resolved["properties"]["text"]["type"], "string");
        assert!(
            resolved["required"]
                .as_array()
                .unwrap()
                .contains(&json!("text"))
        );
        assert_eq!(resolved["properties"]["shared"]["type"], "string");
        let unknown = resolved_schema(&schema, &json!({"action": "remove"}));
        assert!(matches!(unknown, Cow::Borrowed(_)));
    }

    #[test]
    fn check_choices_refuses_unknown_enum_and_accepts_case_for_normalized_action() {
        let schema = json!({"enum": ["list", "add"]});
        assert!(
            check_choices(
                "automations",
                Some("action"),
                &schema,
                &json!("List"),
                "hint"
            )
            .is_ok()
        );
        assert!(
            check_choices(
                "automations",
                Some("action"),
                &schema,
                &json!("remove"),
                "hint"
            )
            .is_err()
        );
        assert!(check_choices("shell", Some("action"), &schema, &json!("List"), "hint").is_err());
        assert!(
            check_choices(
                "automations",
                Some("text"),
                &json!({"type": "string"}),
                &json!("anything"),
                "hint"
            )
            .is_ok()
        );
    }

    #[test]
    fn choice_shape_and_declared_choices_read_the_schema() {
        assert!(is_choice_shaped("add-item_2"));
        assert!(!is_choice_shaped(""));
        assert!(!is_choice_shaped("two words"));
        let action = json!({
            "oneOf": [
                {"properties": {"list": {}}},
                {"properties": {"add": {}}}
            ]
        });
        assert_eq!(declared_choices(&action), Some(vec!["list", "add"]));
        assert_eq!(
            declared_choices(&json!({"enum": ["a", "b"]})),
            Some(vec!["a", "b"])
        );
        assert_eq!(declared_choices(&json!({"type": "string"})), None);
    }

    #[test]
    fn read_target_requires_role_for_identifier_and_workspace() {
        let target = read_target(&json!({
            "role": "qa", "identifier": "b", "workspace": "w"
        }))
        .unwrap()
        .expect("a role target");
        assert_eq!(target.role, "qa");
        assert_eq!(target.identifier.as_deref(), Some("b"));
        assert_eq!(target.workspace.as_deref(), Some("w"));
        let err = read_target(&json!({"identifier": "b"}))
            .err()
            .expect("identifier without role is refused")
            .to_string();
        assert!(err.contains("role"), "{err}");
        assert!(
            read_target(&json!({"role": "", "identifier": ""}))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn add_and_remove_properties_declare_their_fields() {
        let add = add_properties();
        for field in [
            "text",
            "fire_at",
            "interval_seconds",
            "daily_time",
            "trigger",
            "role",
            "identifier",
            "workspace",
        ] {
            assert!(add.contains_key(field), "add declares {field}");
        }
        assert!(remove_properties().contains_key("id"));
    }
}
