//! Typed value extraction and LLM-output JSON parsing helpers.
//!
//! # Tool argument extraction
//!
//! The `get_*` functions are the shared argument-parsing layer for tools. Errors carry the
//! workspace convention's leading lowercase code token, `usage` for wrong tool arguments.
//!
//! Absent (or `null`) is not an error, while a present value of the wrong type is a usage error:
//! helpers never silently default or drop values. The one exception is [`get_opt_str`], which stays
//! silent because its callers treat any non-string as absent.
//!
//! # JSON parsing from LLM output
//!
//! Parse/repair functions handle LLMs emitting JSON inside fenced blocks with trailing commas,
//! unquoted keys, single quotes and the like.

use serde::de::DeserializeOwned;
use serde_json::Value;

#[must_use]
fn found_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// A usage error for a wrong-typed argument.
pub(crate) fn wrong_type(key: &str, expected: &str, found_value: &Value) -> anyhow::Error {
    let hint = match expected {
        "a string" => "wrap the value in double quotes".to_string(),
        "a boolean" => {
            "pass unquoted true or false, or omit the argument to use the default".to_string()
        }
        "a non-negative integer" => format!("pass a JSON number, e.g. {key}: 5"),
        "an integer" => "pass a JSON number".to_string(),
        "an array of strings" => {
            format!("pass a JSON array of strings, e.g. {key}: [\"a\", \"b\"]")
        }
        _ => "pass a JSON value of the expected type".to_string(),
    };
    anyhow::anyhow!(
        "usage: argument \"{key}\" must be {expected}, got {} — hint: {hint}",
        found_type(found_value)
    )
}

/// A required string field: absent or null is a distinct "missing" usage error.
pub(crate) fn get_str<'a>(val: &'a Value, key: &str) -> anyhow::Result<&'a str> {
    match val.get(key) {
        None | Some(Value::Null) => Err(anyhow::anyhow!(
            "usage: missing required argument \"{key}\" (expected a string) — \
             hint: pass it as a JSON string, e.g. \"{key}\": \"value\""
        )),
        Some(v) => v.as_str().ok_or_else(|| wrong_type(key, "a string", v)),
    }
}

pub(crate) fn get_opt_str<'a>(val: &'a Value, key: &str) -> Option<&'a str> {
    val.get(key).and_then(Value::as_str)
}

/// An optional string field, refusing a present non-string that [`get_opt_str`] would read as
/// absent.
pub(crate) fn get_opt_str_strict<'a>(val: &'a Value, key: &str) -> anyhow::Result<Option<&'a str>> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| wrong_type(key, "a string", v)),
    }
}

/// An optional string field that must name something: an empty string is refused, since read as
/// absent it would change what the call asks for.
pub(crate) fn get_opt_named_str<'a>(val: &'a Value, key: &str) -> anyhow::Result<Option<&'a str>> {
    match get_opt_str_strict(val, key)? {
        Some("") => Err(anyhow::anyhow!(
            "`{key}` is empty. Give it a value, or leave the argument out."
        )),
        named => Ok(named),
    }
}

pub(crate) fn get_bool(val: &Value, key: &str, default: bool) -> anyhow::Result<bool> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(wrong_type(key, "a boolean", v)),
    }
}

pub(crate) fn get_opt_i64(val: &Value, key: &str) -> anyhow::Result<Option<i64>> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .ok_or_else(|| wrong_type(key, "an integer", v)),
    }
}

pub(crate) fn get_opt_u64(val: &Value, key: &str) -> anyhow::Result<Option<u64>> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| wrong_type(key, "a non-negative integer", v)),
    }
}

/// A usize field: absent or null yields `default`, and a value not representable as `usize` is a
/// usage error.
pub(crate) fn get_usize(val: &Value, key: &str, default: usize) -> anyhow::Result<usize> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| wrong_type(key, "a non-negative integer", v))?;
            // Only reachable on 32-bit targets; still reported as a usage error.
            usize::try_from(n).map_err(|_| wrong_type(key, "a non-negative integer", v))
        }
    }
}

/// A string array: absent or null yields an empty vector; a non-array or non-string element is a
/// usage error.
pub(crate) fn get_str_array(val: &Value, key: &str) -> anyhow::Result<Vec<String>> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let Some(s) = v.as_str() else {
                    return Err(wrong_type(key, "an array of strings", v));
                };
                out.push(s.to_string());
            }
            Ok(out)
        }
        Some(v) => Err(wrong_type(key, "an array of strings", v)),
    }
}

/// An object field, defaulting to an empty object; a present non-object is a usage error.
pub(crate) fn get_object(val: &Value, key: &str) -> anyhow::Result<serde_json::Map<String, Value>> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(serde_json::Map::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        Some(v) => Err(wrong_type(key, "an object", v)),
    }
}

pub(crate) fn get_opt_bool(val: &Value, key: &str) -> anyhow::Result<Option<bool>> {
    match val.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(wrong_type(key, "a boolean", v)),
    }
}

/// Repair malformed JSON with [`jsonrepair_rs::jsonrepair`] and re-parse; `None` if either fails.
#[must_use]
pub(crate) fn try_repair_json<T: DeserializeOwned>(s: &str) -> Option<T> {
    jsonrepair_rs::jsonrepair(s)
        .ok()
        .and_then(|repaired| serde_json::from_str(&repaired).ok())
}

/// Parse a JSON value from markdown-fenced text (` ```json `, a generic fence or bare JSON) into
/// `T`; on failure, [`try_repair_json`] heals common LLM formatting issues first.
pub(crate) fn parse_fenced_json<T: DeserializeOwned>(text: &str) -> anyhow::Result<T> {
    let trimmed = text.trim();

    // A json-tagged fence is checked before a bare one, to prefer language-tagged blocks.
    let json_str = if let Some(start) = trimmed.find("```json") {
        extract_fenced_content(&trimmed[start + 7..])
    } else if let Some(start) = trimmed.find("```") {
        extract_fenced_content(&trimmed[start + 3..])
    } else {
        trimmed
    };

    serde_json::from_str::<T>(json_str).or_else(|parse_err| {
        if let Some(value) = try_repair_json::<T>(json_str) {
            return Ok(value);
        }
        Err(anyhow::anyhow!("Failed to parse JSON: {parse_err}"))
    })
}

/// The text between an opening fence and its closing ` ``` `, trimmed; `text` starts just after the
/// opening marker.
fn extract_fenced_content(text: &str) -> &str {
    let end = text.find("```").unwrap_or(text.len());
    text.get(..end).unwrap_or(text).trim()
}

#[cfg(test)]
mod tests {
    use super::parse_fenced_json;
    use crate::Verdict;

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct TestVerdict {
        score: u8,
        #[serde(default)]
        critique: String,
        #[serde(default)]
        issues: Vec<String>,
    }

    #[test]
    fn parse_fenced_json_valid_inputs() {
        struct Case {
            name: &'static str,
            input: &'static str,
            expected_score: u8,
            expected_critique: &'static str,
        }

        let cases = [
            Case {
                name: "json-tagged fence",
                input: "Based on the analysis, here's my verdict:\n\n```json\n{\"score\": 8, \"critique\": \"Looks good\"}\n```",
                expected_score: 8,
                expected_critique: "Looks good",
            },
            Case {
                name: "bare fence",
                input: "```\n{\"score\": 7, \"critique\": \"Some issues\"}\n```",
                expected_score: 7,
                expected_critique: "Some issues",
            },
            Case {
                name: "unfenced",
                input: r#"{"score": 10, "critique": "Perfect", "issues": []}"#,
                expected_score: 10,
                expected_critique: "Perfect",
            },
            Case {
                name: "commentary before fence",
                input: "I have reviewed the code.\n\n```json\n{\"score\": 6, \"critique\": \"Needs improvement\"}\n```\n\nOverall, acceptable.",
                expected_score: 6,
                expected_critique: "Needs improvement",
            },
            Case {
                name: "multiple fences uses first json",
                input: "```json\n{\"score\": 9}\n```\n\nSome text\n\n```\n{\"score\": 5}\n```",
                expected_score: 9,
                expected_critique: "",
            },
            Case {
                name: "issues are carried through",
                input: "```json\n{\"score\": 5, \"critique\": \"Problems found\", \"issues\": [\"Bug in edge case\", \"Missing error handling\"]}\n```",
                expected_score: 5,
                expected_critique: "Problems found",
            },
        ];

        for case in &cases {
            let result: TestVerdict = parse_fenced_json(case.input).unwrap();
            assert_eq!(result.score, case.expected_score, "case: {}", case.name);
            assert_eq!(
                result.critique, case.expected_critique,
                "case: {}",
                case.name
            );
        }

        // The `Verdict` shape keeps every issue it was given.
        let text = r#"```json
{"score": 5, "critique": "Problems found", "issues": ["Bug in edge case", "Missing error handling"]}
```"#;
        let result: Verdict = parse_fenced_json(text).unwrap();
        assert_eq!(result.score, 5);
        assert_eq!(result.issues_detected.len(), 2);
        assert!(
            result
                .issues_detected
                .contains(&"Bug in edge case".to_string())
        );
    }
}

#[cfg(test)]
mod arg_extraction_tests {
    use super::{
        get_bool, get_opt_bool, get_opt_i64, get_opt_named_str, get_opt_str, get_opt_u64,
        get_str_array, get_usize,
    };
    use serde_json::json;

    /// Absent and null both count as "not provided" for defaulted helpers.
    #[test]
    fn absent_and_null_yield_defaults() {
        let absent = json!({});
        let null = json!({ "k": null });

        for (val, label) in [(&absent, "absent"), (&null, "null")] {
            assert!(get_bool(val, "k", true).unwrap(), "{label}");
            assert_eq!(get_usize(val, "k", 7).unwrap(), 7, "{label}");
            assert_eq!(get_opt_i64(val, "k").unwrap(), None, "{label}");
            assert_eq!(get_opt_u64(val, "k").unwrap(), None, "{label}");
            assert_eq!(get_opt_bool(val, "k").unwrap(), None, "{label}");
            assert!(get_str_array(val, "k").unwrap().is_empty(), "{label}");
        }

        // get_opt_str stays silent for absent values.
        assert_eq!(get_opt_str(&absent, "k"), None);
    }

    /// A named input is read strictly: a wrong type or empty string is refused.
    #[test]
    fn named_inputs_are_read_strictly() {
        let val = json!({ "absent": null, "empty": "", "text": "value", "wrong": 7 });
        assert_eq!(get_opt_named_str(&val, "missing").unwrap(), None);
        assert_eq!(get_opt_named_str(&val, "absent").unwrap(), None);
        assert_eq!(get_opt_named_str(&val, "text").unwrap(), Some("value"));
        let empty = get_opt_named_str(&val, "empty").unwrap_err().to_string();
        assert!(empty.contains("empty"), "{empty}");
        let wrong = get_opt_named_str(&val, "wrong").unwrap_err().to_string();
        assert!(wrong.contains("must be a string"), "{wrong}");
    }
}
