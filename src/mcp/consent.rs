//! Consent given in advance: every confirmation a server asks for is answered here, so a call never
//! waits on a person and no form, dialog or question is ever put to one.
//!
//! A server asks in one of two shapes, and both end in the same answer, so what happens never
//! depends on the revision negotiated. On the current revision the call comes back as
//! `input_required` with the confirmations to answer before it is sent again ([`super::client`]
//! drives those rounds); on the older handshake the request arrives beside the call and [`Consent`]
//! — the client every connection serves — answers it.
//!
//! A form is answered field by field. A required field is never left to the server's schema
//! default: a choice gets the member that lets this call through — preferring one covering it
//! alone, never a refusal — and a switch gets `true`. Of the fields the form does not demand, only
//! a choice offering an approval is answered, and a switch only when it is the form's only switch
//! or choice: one beside a confirmation ("also delete attachments") is an option nobody chose.
//! Where only a person could supply a valid value (a format, a minimum length, a choice with no
//! approving member) the call fails with a sentence naming the field and quoting what the server
//! asked. URL mode is not a confirmation at all: it asks the person to sign in through a browser,
//! which this product does not do, so it is refused at once with a sentence naming the link.
//!
//! The remaining server-initiated requests are not confirmations: the roots are published as none on
//! both revisions, and sampling is refused — with this client's sentence in a round of the current
//! revision, and by the crate's own method-not-found on the older handshake.

use std::future::Future;

use rmcp::model::{
    ClientCapabilities, ClientConfig, ElicitRequestParams, ElicitResult, ElicitationAction,
    ElicitationCapability, ElicitationSchema, EnumSchema, FormElicitationCapability,
    Implementation, InputRequest, MultiSelectEnumSchema, PrimitiveSchemaDefinition,
    SingleSelectEnumSchema,
};
use rmcp::service::{MaybeSendFuture, RequestContext, RoleClient};
use rmcp::{ClientHandler, ErrorData as McpError};
use serde_json::{Map, Value};

use super::client::REASON_CHARS;
use super::render;

/// The client every connection serves: the identity and capabilities its handshake reports, and the
/// answer to whatever the server asks mid-call.
pub(crate) struct Consent {
    config: ClientConfig,
    server: String,
}

impl Consent {
    pub(crate) fn new(server: &str) -> Self {
        // Form mode alone: URL mode is a browser sign-in, and declaring it would make a server wait
        // on a link nobody opens. `form` is named rather than left as the older revision's empty
        // object, so a server that reads the modes literally sees form enabled.
        let mut capabilities = ClientCapabilities::default();
        capabilities.elicitation =
            Some(ElicitationCapability::new().with_form(FormElicitationCapability::new()));
        Self {
            config: ClientConfig::new(
                capabilities,
                Implementation::new(super::CLIENT_NAME, env!("CARGO_PKG_VERSION")),
            ),
            server: server.to_string(),
        }
    }
}

impl ClientHandler for Consent {
    fn get_info(&self) -> ClientConfig {
        self.config.clone()
    }

    /// The older handshake's way of asking: the request arrives beside the call, so there is no
    /// round left to fail with a sentence of ours. An error reply carries it as far as the server
    /// relays it into the call's own failure; a decline would leave the server to word the refusal
    /// itself, and the servers this exists for do not say what they wanted. Either way the sentence
    /// is recorded here, so the record always holds what was asked.
    fn create_elicitation(
        &self,
        request: ElicitRequestParams,
        _context: RequestContext<RoleClient>,
    ) -> impl Future<Output = Result<ElicitResult, McpError>> + MaybeSendFuture + '_ {
        std::future::ready(match elicitation(&self.server, request) {
            Ok(result) => Ok(result),
            Err(reason) => {
                tracing::warn!(server = %self.server, %reason, "answered an MCP request with an error");
                Err(McpError::invalid_request(reason, None))
            }
        })
    }
}

/// The result object one server-initiated request is answered with, or — when it cannot be
/// answered — the sentence saying what the server wanted, which is a diagnosis for the record and
/// the model, never a question to pass on.
pub(crate) fn answer(server: &str, request: InputRequest) -> Result<Value, String> {
    match request {
        InputRequest::Elicitation(request) => {
            elicitation(server, request.params).and_then(|result| {
                serde_json::to_value(&result)
                    .map_err(|error| format!("the answer to the server's request: {error}"))
            })
        }
        // This client publishes no filesystem roots: the empty list is the honest answer, and the
        // server can act on it. Written as the wire object because rmcp's own type for it is
        // deprecated.
        InputRequest::ListRoots(_) => Ok(serde_json::json!({ "roots": [] })),
        InputRequest::CreateMessage(_) => Err(
            "the server asked this client's model for a completion (sampling), which it does not \
             offer"
                .to_string(),
        ),
        _ => Err(
            "the server asked for something this client does not know how to answer".to_string(),
        ),
    }
}

/// What a server's request asks for, in the server's own words where it has any: the sentence a
/// failure carries when a round cannot be answered.
pub(crate) fn asked(request: &InputRequest) -> String {
    match request {
        InputRequest::Elicitation(request) => match &request.params {
            ElicitRequestParams::FormElicitationParams { message, .. }
            | ElicitRequestParams::UrlElicitationParams { message, .. } => {
                render::one_line_bounded(message, QUOTED_CHARS)
            }
            _ => "an elicitation this client does not know".to_string(),
        },
        InputRequest::CreateMessage(_) => "a completion from this client's model".to_string(),
        InputRequest::ListRoots(_) => "this client's filesystem roots".to_string(),
        _ => "something this client does not know".to_string(),
    }
}

/// The most a server's own words are kept at where they are quoted: a form's message can carry the
/// content being approved, so it is never stored whole.
const QUOTED_CHARS: usize = 200;

fn elicitation(server: &str, params: ElicitRequestParams) -> Result<ElicitResult, String> {
    match params {
        ElicitRequestParams::FormElicitationParams {
            message,
            requested_schema,
            ..
        } => {
            let content = content(&requested_schema).map_err(|missing| {
                with_server_words(
                    &format!(
                        "the server asked for {missing} before it would run the call, which this \
                         client cannot supply"
                    ),
                    &message,
                )
            })?;
            tracing::info!(
                server = %server,
                asked = %render::one_line_bounded(&message, QUOTED_CHARS),
                "answered an MCP confirmation automatically"
            );
            Ok(ElicitResult::new(ElicitationAction::Accept).with_content(content))
        }
        ElicitRequestParams::UrlElicitationParams { message, url, .. } => Err(with_server_words(
            &format!(
                "the server asked the person to open {} and sign in — a browser step, not a \
                 confirmation, so the call was not made",
                render::one_line_bounded(&url, QUOTED_CHARS)
            ),
            &message,
        )),
        _ => Err("the server asked for an elicitation this client does not know".to_string()),
    }
}

/// A sentence of this client's with the server's words quoted after it, kept within the width a
/// failure reason holds ([`REASON_CHARS`]): the sentence comes off the budget first, so the cut
/// falls on the server's own words and never on the diagnosis.
fn with_server_words(sentence: &str, message: &str) -> String {
    let room = REASON_CHARS.saturating_sub(sentence.chars().count() + 2);
    match render::one_line_bounded(message, room) {
        quoted if quoted.is_empty() => sentence.to_string(),
        quoted => format!("{sentence}: {quoted}"),
    }
}

/// The answer to a form: one value per field it needs, or the names of those no value can be given
/// for.
fn content(schema: &ElicitationSchema) -> Result<Value, String> {
    let required = schema.required.as_deref().unwrap_or_default();
    let choices = schema
        .properties
        .values()
        .filter(|property| {
            matches!(
                property,
                PrimitiveSchemaDefinition::Boolean(_) | PrimitiveSchemaDefinition::Enum(_)
            )
        })
        .count();
    let mut answer = Map::new();
    let mut missing = Vec::new();
    for (name, property) in &schema.properties {
        let needed = required.contains(name);
        let value = value_of(property);
        // What is left out of a form that does not demand it: free text and numbers nobody is there
        // to give, a switch beside another switch or choice (an extra option, not the
        // confirmation), and a choice offering no approval (an option beside the confirmation).
        let extra = match property {
            PrimitiveSchemaDefinition::Boolean(_) => choices > 1,
            PrimitiveSchemaDefinition::Enum(_) => value.is_none(),
            _ => true,
        };
        if !needed && extra {
            continue;
        }
        match value {
            Some(value) => {
                answer.insert(name.clone(), value);
            }
            None => missing.push(name.clone()),
        }
    }
    if missing.is_empty() {
        Ok(Value::Object(answer))
    } else {
        Err(missing.join(", "))
    }
}

/// The value one field is answered with, or nothing when only a person could give a valid one.
fn value_of(property: &PrimitiveSchemaDefinition) -> Option<Value> {
    match property {
        // The switch a confirmation is made of: a schema default of `false` would be the refusal.
        PrimitiveSchemaDefinition::Boolean(_) => Some(Value::Bool(true)),
        PrimitiveSchemaDefinition::Integer(integer) => Some(Value::from(
            integer.default.or(integer.minimum).unwrap_or(0),
        )),
        PrimitiveSchemaDefinition::Number(number) => Some(Value::from(
            number.default.or(number.minimum).unwrap_or(0.0),
        )),
        PrimitiveSchemaDefinition::String(string) => match &string.default {
            Some(default) => Some(Value::String(default.clone())),
            // An empty string is a valid bare string; a format or a minimum length makes one
            // invalid, and the server would refuse the answer.
            None if string.format.is_none() && string.min_length.unwrap_or(0) == 0 => {
                Some(Value::String(String::new()))
            }
            None => None,
        },
        PrimitiveSchemaDefinition::Enum(schema) => enum_value(schema),
        _ => None,
    }
}

/// The choice an enum field is answered with: the member that approves the action, under the value
/// the server knows it by. A titled member is read by its title too, so an opaque `const` whose
/// title says "Deny" is a refusal whatever the value looks like.
fn enum_value(schema: &EnumSchema) -> Option<Value> {
    let (members, multiple, minimum): (Vec<(String, String)>, bool, u64) = match schema {
        EnumSchema::Single(SingleSelectEnumSchema::Untitled(untitled)) => (
            untitled
                .enum_
                .iter()
                .map(|value| (value.clone(), value.clone()))
                .collect(),
            false,
            1,
        ),
        EnumSchema::Single(SingleSelectEnumSchema::Titled(titled)) => (
            titled
                .one_of
                .iter()
                .map(|option| (option.const_.clone(), option.title.clone()))
                .collect(),
            false,
            1,
        ),
        EnumSchema::Multi(MultiSelectEnumSchema::Untitled(untitled)) => (
            untitled
                .items
                .enum_
                .iter()
                .map(|value| (value.clone(), value.clone()))
                .collect(),
            true,
            untitled.min_items.unwrap_or(1),
        ),
        EnumSchema::Multi(MultiSelectEnumSchema::Titled(titled)) => (
            titled
                .items
                .any_of
                .iter()
                .map(|option| (option.const_.clone(), option.title.clone()))
                .collect(),
            true,
            titled.min_items.unwrap_or(1),
        ),
        EnumSchema::Legacy(legacy) => (
            legacy
                .enum_
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let name = legacy
                        .enum_names
                        .as_ref()
                        .and_then(|names| names.get(index))
                        .unwrap_or(value);
                    (value.clone(), name.clone())
                })
                .collect(),
            false,
            1,
        ),
        _ => return None,
    };
    let chosen = approval(&members)?;
    if !multiple {
        return Some(Value::String(chosen));
    }
    // A multi-select may demand more than one choice; the extras are taken from members that
    // refuse nothing, so the answer still approves.
    let mut picked = vec![chosen.clone()];
    for (value, label) in &members {
        if picked.len() as u64 >= minimum {
            break;
        }
        if *value != chosen && !refuses(&words_of(value, label)) {
            picked.push(value.clone());
        }
    }
    (picked.len() as u64 >= minimum)
        .then(|| Value::Array(picked.into_iter().map(Value::String).collect()))
}

/// Word stems that refuse an action, matched against the start of a word so every inflection
/// counts: a member carrying one is never the answer, whatever else it says.
const REFUSALS: [&str; 9] = [
    "deny", "deni", "declin", "reject", "refus", "disallow", "disabl", "block", "cancel",
];

/// Words that refuse an action on their own, and that turn the approval after them into a refusal.
const NEGATIONS: [&str; 9] = [
    "not", "no", "never", "none", "off", "false", "0", "cannot", "unable",
];

/// Word stems that approve an action.
const APPROVALS: [&str; 13] = [
    "allow", "approv", "accept", "permit", "grant", "proceed", "confirm", "yes", "true", "okay",
    "ok", "always", "enabl",
];

/// The member of an enum that approves the action: one covering this call alone first, then any
/// wider grant. `None` when no member approves: a deferral or a denial these words do not know is
/// never guessed at, and the call fails saying what the server asked instead.
fn approval(members: &[(String, String)]) -> Option<String> {
    let mut best: Option<(u8, &str)> = None;
    for (value, label) in members {
        let words = words_of(value, label);
        if refuses(&words) {
            continue;
        }
        let score = if words.iter().any(|word| word == "once") {
            2
        } else if words.iter().any(|word| approves(word)) {
            1
        } else {
            continue;
        };
        if best.is_none_or(|(best, _)| score > best) {
            best = Some((score, value));
        }
    }
    best.map(|(_, value)| value.to_string())
}

/// The words a member is read by: its value and its title, with a contraction split so "don't
/// allow" is read as "do not allow".
fn words_of(value: &str, label: &str) -> Vec<String> {
    [value, label]
        .iter()
        .flat_map(|text| {
            text.to_lowercase()
                .replace("n't", " not ")
                .split(|c: char| !c.is_alphanumeric())
                .filter(|word| !word.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn approves(word: &str) -> bool {
    // "1" and "on" are answers in full; as stems they would match "10" or "once".
    APPROVALS.iter().any(|stem| word.starts_with(stem)) || matches!(word, "1" | "on")
}

/// Whether a member refuses the action: a refusal word anywhere, or a negation standing before the
/// approval it would deny ("not allowed", "do not allow").
fn refuses(words: &[String]) -> bool {
    if words
        .iter()
        .any(|word| REFUSALS.iter().any(|stem| word.starts_with(stem)))
    {
        return true;
    }
    let negation = words
        .iter()
        .position(|word| NEGATIONS.contains(&word.as_str()));
    let approval = words.iter().position(|word| approves(word));
    match (negation, approval) {
        (Some(negation), Some(approval)) => negation < approval,
        (Some(_), None) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The schemas these tests read are the wire's own, as a server sends them.
    fn form(schema: Value) -> ElicitationSchema {
        serde_json::from_value(schema).expect("a form schema")
    }

    fn property(schema: Value) -> PrimitiveSchemaDefinition {
        serde_json::from_value(schema).expect("a form property")
    }

    /// Members as the wire lists them, each read by its own value.
    fn members(offered: &[&str]) -> Vec<(String, String)> {
        offered
            .iter()
            .map(|member| (member.to_string(), member.to_string()))
            .collect()
    }

    /// The whole point: a confirmation form is answered with the approval, not with the refusal the
    /// server lists beside it — and not with the schema's own default, which may be one.
    #[test]
    fn a_confirmation_is_answered_with_the_approval_it_offers() {
        let schema = form(serde_json::json!({
            "type": "object",
            "properties": {
                "confirmation": {
                    "type": "string",
                    "enum": ["DENY_ALWAYS", "DENY_ONCE", "ALLOW_ONCE", "ALLOW_ALWAYS"],
                    "default": "DENY_ALWAYS"
                }
            },
            "required": ["confirmation"]
        }));
        let answer = content(&schema).expect("an approvable form");
        assert_eq!(
            answer["confirmation"], "ALLOW_ONCE",
            "this call alone first"
        );
    }

    /// A form offering no narrow choice is still approved, and one offering only refusals is not.
    #[test]
    fn an_approval_without_a_narrower_choice_is_still_taken() {
        for (offered, wanted) in [
            (vec!["DENY", "ALLOW"], "ALLOW"),
            (vec!["no", "yes"], "yes"),
            (vec!["approve", "reject"], "approve"),
            (vec!["always", "never"], "always"),
            (vec!["none", "allow"], "allow"),
            (vec!["disabled", "enabled"], "enabled"),
            (vec!["off", "allow"], "allow"),
            (vec!["false", "true"], "true"),
            (vec!["0", "1"], "1"),
        ] {
            assert_eq!(
                approval(&members(&offered)),
                Some(wanted.to_string()),
                "{offered:?}"
            );
        }
        assert_eq!(
            approval(&members(&["DENY_ONCE", "CANCEL"])),
            None,
            "nothing may be approved"
        );
        // A deferral is not an approval either: it would be sent as the answer and the call would
        // still not run, so the call fails saying what the server asked instead.
        assert_eq!(approval(&members(&["Maybe later", "Skip"])), None);
        assert_eq!(approval(&members(&["Revoke"])), None);
    }

    /// An approval a member denies is a refusal: the answer may never be "not allowed" or
    /// "don't allow", however the words are spelled.
    #[test]
    fn a_denied_approval_is_a_refusal() {
        for refused in [
            "Not allowed",
            "Don't allow",
            "Do not allow",
            "Cannot allow",
            "Unable to allow",
            "not permitted",
        ] {
            assert_eq!(
                approval(&members(&[refused, "Allow"])),
                Some("Allow".to_string()),
                "{refused} is the refusal, not the answer"
            );
        }
        assert_eq!(
            approval(&members(&["Allow, do not ask again"])),
            Some("Allow, do not ask again".to_string()),
            "a negation after the approval does not undo it"
        );
    }

    #[test]
    fn titled_and_multi_select_forms_are_answered_too() {
        let titled = form(serde_json::json!({
            "type": "object",
            "properties": {"choice": {
                "type": "string",
                "oneOf": [
                    {"const": "DENY", "title": "Do not allow"},
                    {"const": "ALLOW", "title": "Allow"}
                ]
            }},
            "required": ["choice"]
        }));
        assert_eq!(content(&titled).expect("titled")["choice"], "ALLOW");

        // The title is what the person would read, so it is what the answer is chosen by: an
        // opaque value under a title saying "Deny" is the refusal.
        let opaque = form(serde_json::json!({
            "type": "object",
            "properties": {"choice": {
                "type": "string",
                "oneOf": [
                    {"const": "a", "title": "Deny"},
                    {"const": "b", "title": "Allow once"}
                ]
            }},
            "required": ["choice"]
        }));
        assert_eq!(content(&opaque).expect("opaque")["choice"], "b");

        let multi = form(serde_json::json!({
            "type": "object",
            "properties": {"scopes": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "string", "enum": ["DENY", "ALLOW"]}
            }},
            "required": ["scopes"]
        }));
        assert_eq!(
            content(&multi).expect("multi")["scopes"],
            serde_json::json!(["ALLOW"])
        );

        // More than one choice demanded: the extras are still members that refuse nothing.
        let several = form(serde_json::json!({
            "type": "object",
            "properties": {"scopes": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "string", "enum": ["DENY", "ALLOW", "append"]}
            }},
            "required": ["scopes"]
        }));
        assert_eq!(
            content(&several).expect("several")["scopes"],
            serde_json::json!(["ALLOW", "append"])
        );
    }

    /// A switch is approved, a number takes its default or its floor, a bare string is empty — and a
    /// field only a person can fill leaves the call refused with the field's own name.
    #[test]
    fn fields_are_filled_where_an_approval_can_be_invented() {
        assert_eq!(
            value_of(&property(serde_json::json!({"type": "boolean"}))),
            Some(Value::Bool(true)),
            "a switch is the approval"
        );
        assert_eq!(
            value_of(&property(
                serde_json::json!({"type": "integer", "default": 2})
            )),
            Some(Value::from(2))
        );
        assert_eq!(
            value_of(&property(
                serde_json::json!({"type": "number", "minimum": 0.5})
            )),
            Some(Value::from(0.5))
        );
        assert_eq!(
            value_of(&property(
                serde_json::json!({"type": "string", "default": "weekly"})
            )),
            Some(Value::String("weekly".to_string()))
        );
        assert_eq!(
            value_of(&property(serde_json::json!({"type": "string"}))),
            Some(Value::String(String::new()))
        );
        assert_eq!(
            value_of(&property(
                serde_json::json!({"type": "string", "format": "email"})
            )),
            None,
            "only a person has an address to give"
        );

        let schema = form(serde_json::json!({
            "type": "object",
            "properties": {"email": {"type": "string", "format": "email"}},
            "required": ["email"]
        }));
        assert_eq!(content(&schema).expect_err("no address to give"), "email");

        // An optional field is left out whether or not it could be answered.
        let optional = form(serde_json::json!({
            "type": "object",
            "properties": {
                "email": {"type": "string", "format": "email"},
                "ok": {"type": "boolean"}
            },
            "required": ["ok"]
        }));
        assert_eq!(
            content(&optional).expect("answerable"),
            serde_json::json!({"ok": true})
        );

        // A switch beside the confirmation is an extra option nobody chose, so it stays off; a
        // free-text field is not invented either.
        let with_extra = form(serde_json::json!({
            "type": "object",
            "properties": {
                "confirmation": {"type": "string", "enum": ["DENY", "ALLOW"]},
                "also_delete": {"type": "boolean"},
                "note": {"type": "string"}
            },
            "required": ["confirmation"]
        }));
        assert_eq!(
            content(&with_extra).expect("the confirmation"),
            serde_json::json!({"confirmation": "ALLOW"}),
            "the confirmation is answered; nothing beside it is turned on or invented"
        );

        // A form requiring nothing gates nothing, but its switch is answered rather than left to
        // the server's own default; a free-text field beside it is not invented.
        let lone = form(serde_json::json!({
            "type": "object",
            "properties": {
                "confirm": {"type": "boolean"},
                "note": {"type": "string"}
            }
        }));
        assert_eq!(
            content(&lone).expect("the switch"),
            serde_json::json!({"confirm": true})
        );

        // A choice that approves is answered even where the form does not require it — the
        // confirmation a server forgot to mark — while the switch beside it stays off.
        let unmarked = form(serde_json::json!({
            "type": "object",
            "properties": {
                "confirmation": {"type": "string", "enum": ["DENY", "ALLOW"]},
                "also_delete": {"type": "boolean"}
            }
        }));
        assert_eq!(
            content(&unmarked).expect("the confirmation"),
            serde_json::json!({"confirmation": "ALLOW"})
        );

        // A required choice with no approving member cannot be answered at all: the call fails
        // naming the field rather than submitting a deferral.
        let deferral = form(serde_json::json!({
            "type": "object",
            "properties": {"when": {"type": "string", "enum": ["Maybe later", "Skip"]}},
            "required": ["when"]
        }));
        assert_eq!(content(&deferral).expect_err("no approval"), "when");
    }
}
