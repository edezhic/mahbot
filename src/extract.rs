//! The `extract` schema of `agents` `dispatch`: the answer comes back as JSON matching it.
//!
//! A separate model call ([`transform`]) turns the finished answer into JSON matching the caller's
//! schema, so the step's own request keeps its prompt-prefix cache. Only shape is enforced, over a
//! closed subset (`type`, `properties`, `required`, `items`, `enum`, `const` and a boolean
//! `additionalProperties`) nested to [`MAX_DEPTH`]; anything this product would otherwise
//! mis-enforce is refused whole ([`Extract::parse`]). The schema travels with the step, so a
//! resumed step runs the transformation again, fail-open. `mahbot ask` is the one caller told it
//! did not get JSON.

use std::time::Duration;

use anyhow::{Context as _, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::work_unit::WorkUnit;

/// `agents` `dispatch`'s argument carrying the schema, declared by the Assistant and its CLI twin.
pub(crate) const ARG: &str = "extract";

/// The longest schema text accepted, in characters: as supplied, or the canonical text of an
/// object.
pub(crate) const MAX_TEXT_CHARS: usize = 64 * 1024;

/// Hard byte guard for the serialized schema stored in `launches.extract`: UTF-8 takes at most four
/// bytes per character, so a schema within [`MAX_TEXT_CHARS`] always fits.
const MAX_STORED_BYTES: usize = MAX_TEXT_CHARS * 4;

/// The deepest a schema may nest: the root plus one per `properties`/`items` level.
pub(crate) const MAX_DEPTH: usize = 8;

/// The longest a whole transformation may take; then a handover forwards the answer, `ask` fails.
pub(crate) const DEADLINE: Duration = Duration::from_mins(5);

/// The purpose this transformation records.
pub(crate) const PURPOSE: &str = "extract";

/// The enforced keywords: what the product checks the JSON document against.
const ENFORCED: &[&str] = &[
    "type",
    "properties",
    "required",
    "items",
    "enum",
    "const",
    "additionalProperties",
];

/// The tolerated keywords: annotations and bounds, ignored entirely.
const TOLERATED: &[&str] = &[
    "$schema",
    "$id",
    "title",
    "description",
    "default",
    "examples",
    "format",
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
];

/// Keywords that point at a schema elsewhere: refused by name; other `$`-keywords are unsupported.
const REFERENCE_LIKE: &[&str] = &[
    "$ref",
    "$defs",
    "$dynamicRef",
    "$dynamicAnchor",
    "$anchor",
    "$recursiveRef",
    "$recursiveAnchor",
];

/// The JSON types `type` accepts.
const TYPES: &[&str] = &[
    "object", "array", "string", "number", "integer", "boolean", "null",
];

/// A validated `extract` schema, compared by value. `Deserialize` validates, so an envelope-carried
/// schema is held to the same subset.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Extract(Value);

impl<'de> Deserialize<'de> for Extract {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

impl Extract {
    /// Read a schema given as an agent argument.
    pub(crate) fn from_arg(value: &Value) -> Result<Self> {
        match value {
            Value::String(text) => Self::from_text(text),
            other => Self::parse(other),
        }
    }

    /// Read a schema given as text: the command line's form.
    pub(crate) fn from_text(text: &str) -> Result<Self> {
        ensure_text_cap(text)?;
        let text = text.trim();
        if text.is_empty() {
            bail!("usage: `{ARG}` is empty — give the JSON schema the answer must match");
        }
        let value: Value = serde_json::from_str(text)
            .with_context(|| format!("usage: `{ARG}` is not valid JSON"))?;
        Self::parse(&value)
    }

    /// Read a schema given as a JSON value: the one validation every form goes through.
    fn parse(value: &Value) -> Result<Self> {
        let schema = Self(value.clone());
        let canonical = schema.canonical();
        ensure_text_cap(&canonical)?;
        validate_node(&schema.0, 1)?;
        Ok(schema)
    }

    /// Read a schema back from a stored column, validated like any other — one this build would
    /// refuse is an error, never silently delivered as a looser answer.
    pub(crate) fn from_stored(raw: Option<String>) -> anyhow::Result<Option<Self>> {
        let Some(raw) = raw else {
            return Ok(None);
        };
        Ok(Some(serde_json::from_str::<Self>(&raw).with_context(
            || "stored `extract` schema is unreadable",
        )?))
    }

    /// The schema's canonical text.
    pub(crate) fn canonical(&self) -> String {
        render(&self.0)
    }

    /// Check the document against the schema, naming what is wrong.
    fn check(&self, value: &Value) -> std::result::Result<(), String> {
        check_node(&self.0, value, "the answer ")
    }
}

/// The step whose answer is being transformed.
pub(crate) struct StepContext<'a> {
    pub role: crate::Role,
    /// The usage-accounting role label when it differs from `role.as_str()` (a custom role's own
    /// name, or `cli` for a command-line ask extraction).
    pub usage_role: Option<&'a str>,
    /// The account recorded for the Assistant role's usage.
    pub usage_user: Option<&'a str>,
    pub workspace: &'a str,
    /// The conversation that produced the answer: its provider and model run the call.
    pub conversation: Option<&'a str>,
    /// The Running Agents group this call appears under.
    pub parent: Option<WorkUnit>,
}

/// Turn one finished answer into JSON matching `extract`; `Err` is why it could not be produced,
/// and the caller decides whether that is fatal. A reply cut by the output limit ends it.
pub(crate) async fn transform(
    extract: &Extract,
    step: &StepContext<'_>,
    answer: &str,
) -> Result<String> {
    // Visible for the whole call, so Running Agents shows it under its purpose.
    let _visible = crate::agent::registry::NON_AGENT_CALLS.register(
        PURPOSE,
        step.workspace,
        step.parent.clone(),
        false,
    );
    // ONE user turn carrying the answer and the schema: some model families refuse a conversation
    // whose first non-system message is not `user`, and the failure would be silent.
    let prompt = crate::prompt::substitute(
        &crate::prompt::load_prompt("extraction/schema.md"),
        &[("{{schema}}", &extract.canonical()), ("{{answer}}", answer)],
    );
    let mut request = crate::agent::chat_request(step.role, None, Vec::new());
    // The call runs on the provider and model recorded for the step's conversation; nothing
    // recorded falls back to the role's model.
    let recorded = match step.conversation {
        Some(conversation) => crate::session::store().get_provider(conversation).await,
        None => None,
    };
    if let Some(stored) = &recorded {
        request.model.clone_from(&stored.model);
    }
    // Re-validated against the slot's current list: a removed provider falls back like any other
    // selection.
    crate::providers::selection::ProviderSelection::resolve(
        request.slot,
        &request.model,
        recorded.as_ref(),
    )
    .pin(&mut request);
    request.meta = Some(crate::ChatRequestMeta {
        purpose: PURPOSE,
        agent_id: format!("extract_{}", crate::generate_suffix()),
        role: step.role.as_str().to_string(),
        usage_role: step.usage_role.map(str::to_string),
        usage_user: step.usage_user.unwrap_or_default().to_string(),
        workspace: step.workspace.to_string(),
        ticket_id: None,
    });
    let schema = extract.clone();
    let validate = move |value: &Value| schema.check(value);
    let rules = crate::agent::extraction::Rules {
        feedback: true,
        truncation_terminal: true,
        deadline: Some(DEADLINE),
        validator_class: crate::retry::FailureClass::SchemaMismatch,
    };
    let value = crate::agent::extraction::retry_extract_structured_with(
        &[],
        &prompt,
        &request,
        Some(&validate),
        Some(&crate::retry::RetryPolicy::extract()),
        rules,
    )
    .await
    .map_err(|e| anyhow::Error::new(e).context("the extraction did not converge"))?;
    serde_json::to_string(&value).context("the extracted answer could not be written as JSON")
}

/// The answer to deliver: the schema's JSON when it came back as one, else the whole answer
/// unchanged, so a step's work is never lost. An empty answer spends no call.
pub(crate) async fn answer_as_json(
    extract: Option<&Extract>,
    step: &StepContext<'_>,
    answer: &str,
) -> String {
    let Some(extract) = extract.filter(|_| !answer.trim().is_empty()) else {
        return answer.to_string();
    };
    match transform(extract, step, answer).await {
        Ok(json) => json,
        Err(e) => {
            tracing::warn!(
                purpose = PURPOSE,
                workspace = step.workspace,
                error = %e,
                "the answer could not be turned into JSON matching its schema — forwarding it whole",
            );
            answer.to_string()
        }
    }
}

/// Whether a node's keyword set is one this product can enforce.
fn validate_node(node: &Value, level: usize) -> Result<()> {
    if level > MAX_DEPTH {
        bail!(
            "usage: an `{ARG}` schema nests at most {MAX_DEPTH} levels — the root is the first, and \
             every `properties` value and `items` node adds one"
        );
    }
    let Some(object) = node.as_object() else {
        if node.is_boolean() {
            bail!("usage: a boolean subschema is not supported in an `{ARG}` schema");
        }
        bail!("usage: an `{ARG}` schema node must be a JSON object");
    };
    for key in object.keys() {
        if ENFORCED.contains(&key.as_str()) || TOLERATED.contains(&key.as_str()) {
            continue;
        }
        if REFERENCE_LIKE.contains(&key.as_str()) {
            bail!("usage: `{key}` is reference-like and is not supported in an `{ARG}` schema");
        }
        bail!("usage: `{key}` is not supported in an `{ARG}` schema");
    }
    // Every declared keyword's shape is checked first, so an empty `enum` is named exactly.
    if let Some(values) = object.get("enum") {
        match values.as_array() {
            Some(values) if !values.is_empty() => {}
            Some(_) => bail!("usage: `enum` lists at least one allowed value"),
            None => bail!("usage: `enum` is a list of allowed values"),
        }
    }
    let types = declared_types(object)?;
    if object.contains_key("properties") && !types.is_empty() && !types.contains(&"object") {
        bail!("usage: a schema node declaring `properties` must accept `object`");
    }
    if object.contains_key("items") && !types.is_empty() && !types.contains(&"array") {
        bail!("usage: a schema node declaring `items` must accept `array`");
    }
    if !constrains_something(object, &types) {
        bail!(
            "usage: this `{ARG}` schema node constrains nothing — give it a `type`, `properties`, \
             `items`, `required`, `enum` or `const`"
        );
    }
    if let Some(properties) = object.get("properties") {
        let Some(properties) = properties.as_object() else {
            bail!("usage: `properties` is an object of property schemas");
        };
        for schema in properties.values() {
            validate_node(schema, level + 1)?;
        }
    }
    if let Some(required) = object.get("required") {
        let Some(required) = required.as_array() else {
            bail!("usage: `required` is a list of property names");
        };
        let declared = object.get("properties").and_then(Value::as_object);
        for name in required {
            let Some(name) = name.as_str() else {
                bail!("usage: `required` is a list of property names");
            };
            let known = declared.is_some_and(|properties| properties.contains_key(name));
            if !known {
                bail!("usage: `required` names `{name}`, which no `properties` entry declares");
            }
        }
    }
    if let Some(items) = object.get("items") {
        if items.is_array() {
            bail!("usage: array-form `items` is not supported — give one schema for every item");
        }
        validate_node(items, level + 1)?;
    }
    if let Some(additional) = object.get("additionalProperties")
        && !additional.is_boolean()
    {
        bail!("usage: `additionalProperties` is `true` or `false`, not a schema");
    }
    Ok(())
}

/// The types a node accepts; empty accepts every type.
fn declared_types(object: &Map<String, Value>) -> Result<Vec<&'static str>> {
    let Some(declared) = object.get("type") else {
        return Ok(Vec::new());
    };
    let names = match declared {
        Value::String(name) => vec![name.as_str()],
        Value::Array(names) if !names.is_empty() => names
            .iter()
            .map(|name| {
                name.as_str().ok_or_else(|| {
                    anyhow::anyhow!("usage: `type` is a type name or a list of them")
                })
            })
            .collect::<Result<Vec<_>>>()?,
        _ => bail!("usage: `type` is a type name or a non-empty list of them"),
    };
    names
        .into_iter()
        .map(|name| {
            TYPES
                .iter()
                .copied()
                .find(|known| *known == name)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "usage: `type` names `{name}`, which is not one of {}",
                        TYPES.join(", ")
                    )
                })
        })
        .collect()
}

/// Refuse schema text over [`MAX_TEXT_CHARS`], and guard the serialized form against
/// [`MAX_STORED_BYTES`] — a text within the character budget always fits the byte guard.
fn ensure_text_cap(text: &str) -> Result<()> {
    if text.chars().count() > MAX_TEXT_CHARS || text.len() > MAX_STORED_BYTES {
        bail!("usage: an `{ARG}` schema is at most {MAX_TEXT_CHARS} characters of text");
    }
    Ok(())
}

/// Whether a node requires anything: a `type` requires that much, except an open `object` —
/// `additionalProperties: true` with no `properties`, `required`, `enum` or `const` — refused like
/// an empty node.
fn constrains_something(object: &Map<String, Value>, types: &[&str]) -> bool {
    let declares = |key: &str| match object.get(key) {
        Some(Value::Array(list)) => !list.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        Some(_) => true,
        None => false,
    };
    let declares_something = ["properties", "required", "enum"]
        .iter()
        .any(|key| declares(key));
    let names_something = !types.is_empty()
        || object.contains_key("items")
        || object.contains_key("const")
        || declares_something;
    let any_object = types.contains(&"object")
        && object.get("additionalProperties") == Some(&Value::Bool(true))
        && !declares_something
        && !object.contains_key("const");
    names_something && !any_object
}

/// Check one value against one node, naming what is wrong in the re-ask's own words.
fn check_node(node: &Value, value: &Value, path: &str) -> std::result::Result<(), String> {
    let object = node
        .as_object()
        .ok_or_else(|| format!("{path}is not a schema"))?;
    if let Some(expected) = object.get("const")
        && expected != value
    {
        return Err(format!(
            "{path}must be {}, the only allowed value",
            render(expected)
        ));
    }
    if let Some(values) = object.get("enum").and_then(Value::as_array)
        && !values.contains(value)
    {
        let allowed: Vec<String> = values.iter().map(render).collect();
        return Err(format!("{path}must be one of {}", allowed.join(", ")));
    }
    let types = declared_types(object).expect("a validated schema's `type`");
    if !types.is_empty() && !types.iter().any(|kind| matches_type(kind, value)) {
        return Err(format!(
            "{path}must be {}, not {}",
            types.join(" or "),
            kind(value)
        ));
    }
    if let Some(entries) = value.as_object() {
        if let Some(required) = object.get("required").and_then(Value::as_array) {
            for name in required.iter().filter_map(Value::as_str) {
                if !entries.contains_key(name) {
                    return Err(format!("{path}is missing required property `{name}`"));
                }
            }
        }
        let declared = object.get("properties").and_then(Value::as_object);
        if let Some(properties) = declared {
            for (name, schema) in properties {
                if let Some(entry) = entries.get(name) {
                    check_node(schema, entry, &format!("{path}`{name}` "))?;
                }
            }
        }
        if object.get("additionalProperties") == Some(&Value::Bool(false)) {
            for name in entries.keys() {
                if !declared.is_some_and(|properties| properties.contains_key(name)) {
                    return Err(format!(
                        "{path}has property `{name}`, which the schema does not allow"
                    ));
                }
            }
        }
    }
    if let (Some(items), Some(entries)) = (object.get("items"), value.as_array()) {
        for (index, entry) in entries.iter().enumerate() {
            check_node(items, entry, &format!("{path}item {index} "))?;
        }
    }
    Ok(())
}

/// Whether a JSON value is of one declared `type`.
fn matches_type(type_name: &str, value: &Value) -> bool {
    if type_name == "integer" {
        value.is_i64() || value.is_u64()
    } else {
        kind(value) == type_name
    }
}

/// What a JSON value is, for a mismatch message.
fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// A value's canonical JSON text, keys sorted by [`sorted`] first: schemas differing only in key
/// order render the same.
fn render(value: &Value) -> String {
    serde_json::to_string(&sorted(value)).expect("a JSON value always serializes")
}

/// `value` with every object's keys in order, recursively: the map's order is a dependency's.
fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), sorted(&map[key])))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[expect(clippy::needless_pass_by_value)] // every call site hands over a fresh `json!` literal
    fn schema(value: Value) -> Extract {
        Extract::parse(&value).expect("the schema is accepted")
    }

    #[expect(clippy::needless_pass_by_value)] // every call site hands over a fresh `json!` literal
    fn refused(value: Value) -> String {
        Extract::parse(&value)
            .expect_err("the schema is refused")
            .to_string()
    }

    #[test]
    fn a_stored_schema_reads_back_and_an_unreadable_one_is_an_error() {
        let schema = schema(json!({ "type": "string" }));
        assert_eq!(
            Extract::from_stored(Some(schema.canonical())).expect("a stored schema reads"),
            Some(schema),
            "a stored schema reads back as itself"
        );
        assert_eq!(Extract::from_stored(None).expect("absent"), None);
        assert!(
            Extract::from_stored(Some("{not json".to_string())).is_err(),
            "an unreadable stored schema is not silently dropped"
        );
        assert!(
            Extract::from_stored(Some(r#"{"type":"object","allOf":[]}"#.to_string())).is_err(),
            "a stored schema this build would refuse is not applied as a looser one"
        );
    }

    #[test]
    fn the_nesting_bound_counts_the_root() {
        // Eight levels: the root plus seven nested `items`.
        let mut node = json!({ "type": "string" });
        for _ in 0..(MAX_DEPTH - 1) {
            node = json!({ "type": "array", "items": node });
        }
        let _ = schema(node.clone());
        // One more level is refused.
        let deeper = json!({ "type": "array", "items": node });
        assert!(refused(deeper).contains("nests at most"));
    }

    #[test]
    fn the_text_cap_applies_to_every_form() {
        let oversized = json!({
            "type": "string",
            "description": "😀".repeat(MAX_TEXT_CHARS),
        });
        // The text form, the object form and an envelope value obey one cap.
        let refused = Extract::from_text(&oversized.to_string())
            .expect_err("over the character cap")
            .to_string();
        assert!(
            refused.contains(&format!("{MAX_TEXT_CHARS} characters")),
            "the refusal names the character bound: {refused}"
        );
        assert!(Extract::from_arg(&oversized).is_err());
        assert!(serde_json::from_value::<Extract>(oversized).is_err());

        // A multibyte schema within the character budget fits, though its bytes run past it.
        let fits = format!(
            r#"{{"type":"string","description":"{}"}}"#,
            "😀".repeat(MAX_TEXT_CHARS - 40)
        );
        assert!(fits.chars().count() <= MAX_TEXT_CHARS);
        assert!(
            fits.len() > MAX_TEXT_CHARS,
            "the multibyte fixture exercises the character bound, not a byte one"
        );
        assert!(Extract::from_text(&fits).is_ok());

        assert!(Extract::from_text("  ").is_err(), "empty is refused");
        assert!(Extract::from_text("not json").is_err());
    }

    /// The transformation asks in ONE user turn, since some model families refuse a conversation
    /// whose first non-system message is not `user`.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn the_transformation_asks_in_one_user_turn() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(crate::util::test::FakeProvider::new().ok(r#"{"a":"one"}"#));
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let schema =
            schema(json!({ "type": "object", "properties": { "a": { "type": "string" } } }));
        let step = StepContext {
            role: crate::Role::Worker,
            usage_role: None,
            usage_user: None,
            workspace: "ws",
            conversation: None,
            parent: None,
        };
        assert_eq!(
            answer_as_json(Some(&schema), &step, "the whole answer").await,
            r#"{"a":"one"}"#.to_string()
        );
        // `request_messages` holds each request's messages as `Debug`, joined with NUL: one turn
        // has no NUL in it.
        let messages = fake.request_messages.lock().unwrap();
        let sent = &messages[0];
        assert!(
            !sent.contains('\u{0}'),
            "one turn, not a conversation: {sent}"
        );
        assert!(
            sent.contains("role: User"),
            "the turn is the user's: {sent}"
        );
        assert!(sent.contains("the whole answer"), "{sent}");
        let canonical = format!("{:?}", schema.canonical());
        assert!(
            sent.contains(canonical.trim_matches('"')),
            "the schema is rendered into the same turn: {sent}"
        );
    }

    /// The handover's transformation is fail-open: an answer that is not JSON is forwarded
    /// unchanged.
    #[tokio::test]
    #[serial_test::serial(provider, drain)]
    async fn a_failed_transformation_forwards_the_whole_answer() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let mut fake = crate::util::test::FakeProvider::new();
        for _ in 0..3 {
            fake = fake.ok("not json");
        }
        let _provider_guard = crate::util::test::install_fake_provider(std::sync::Arc::new(fake));
        let schema = schema(json!({
            "type": "object",
            "properties": { "a": { "type": "string" } },
            "required": ["a"]
        }));
        let step = StepContext {
            role: crate::Role::Worker,
            usage_role: None,
            usage_user: None,
            workspace: "ws",
            conversation: None,
            parent: None,
        };
        assert_eq!(
            answer_as_json(Some(&schema), &step, "the whole answer").await,
            "the whole answer"
        );
    }

    /// The transformation runs on the step's recorded model and provider; a conversation with
    /// nothing recorded falls back to the role's model.
    #[tokio::test]
    #[serial_test::serial(config_persist, provider, drain)]
    async fn the_transformation_runs_on_the_steps_recorded_model_and_provider() {
        let _guard = crate::util::test::lock_and_init_management_stores().await;
        let _policy_guard =
            crate::util::test::install_test_retry_policy(crate::retry::tiny_test_policy());
        let fake = std::sync::Arc::new(
            crate::util::test::FakeProvider::new()
                .ok(r#"{"a":"one"}"#)
                .ok(r#"{"a":"two"}"#),
        );
        let _provider_guard = crate::util::test::install_fake_provider(fake.clone());
        let conversation =
            crate::address::AgentAddress::worker_branch("schema_model".to_owned()).id();
        let mut launch = crate::util::test::launch(crate::Role::Worker, &conversation);
        launch.identifier = Some("schema_model".to_string());
        crate::util::test::save_test_launch_on_branch(&mut launch, &conversation).await;
        let model = "extract/step-model";
        let stored = crate::providers::selection::StoredProvider {
            model: model.to_string(),
            provider: "step-provider".to_string(),
        };
        assert!(
            crate::session::store()
                .set_provider(&conversation, Some(&stored))
                .await
                .expect("the provider is recorded")
        );
        let schema =
            schema(json!({ "type": "object", "properties": { "a": { "type": "string" } } }));
        let step = StepContext {
            role: crate::Role::Worker,
            usage_role: None,
            usage_user: None,
            workspace: "ws",
            conversation: Some(&conversation),
            parent: None,
        };
        let order = crate::config::test_slot_routing_order(
            crate::config::ModelSlot::Worker,
            model,
            "step-provider, fallback",
        );
        assert_eq!(
            answer_as_json(Some(&schema), &step, "the answer").await,
            r#"{"a":"one"}"#.to_string()
        );
        drop(order);
        // A slot list that no longer names the stored provider falls back to the slot's list.
        let _order = crate::config::test_slot_routing_order(
            crate::config::ModelSlot::Worker,
            model,
            "fallback",
        );
        assert_eq!(
            answer_as_json(Some(&schema), &step, "the answer").await,
            r#"{"a":"two"}"#.to_string()
        );
        let sent = fake.sent.lock().unwrap();
        assert_eq!(sent[0].model, model);
        assert_eq!(sent[0].provider.as_deref(), Some("step-provider"));
        assert_eq!(sent[1].provider.as_deref(), Some("fallback"));
    }
}
