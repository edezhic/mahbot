//! Safe chrome-use argv forms for the `chrome` tool and CLI: no numeric `wait <ms>`, and an expect
//! allowlist.

use crate::chrome::escape_js_single_quoted;
use serde_json::Value;

/// A leading-dash `fill`/`type` text is shielded with `--`, which chrome-use drops and forwards
/// verbatim, or a same-named flag swallows it.
pub(crate) fn text_value_argv(text: &str) -> Vec<String> {
    if text.starts_with('-') {
        vec!["--".to_string(), text.to_string()]
    } else {
        vec![text.to_string()]
    }
}

/// What a `wait` waits for; the numeric sleep (`wait 5000`) has no variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WaitTarget {
    Selector(String),
    Url(String),
    Text(String),
}

impl WaitTarget {
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::Selector(s) => format!("selector '{s}'"),
            Self::Url(p) => format!("url pattern '{p}'"),
            Self::Text(t) => format!("text '{t}'"),
        }
    }
}

/// `--timeout <ms>` IS forwarded — chrome-use's wait forms honor it (1.5.101); callers also bound
/// the step.
pub(crate) fn wait_args(target: &WaitTarget, timeout_ms: u128) -> Vec<String> {
    let mut args = match target {
        WaitTarget::Selector(s) => vec!["wait".to_string(), s.clone()],
        WaitTarget::Url(p) => vec!["wait".to_string(), "--url".to_string(), p.clone()],
        WaitTarget::Text(t) => vec!["wait".to_string(), "--text".to_string(), t.clone()],
    };
    args.push("--timeout".to_string());
    args.push(timeout_ms.to_string());
    args
}

pub(crate) enum ExpectCond {
    State {
        selector: String,
        state: &'static str,
    }, // visible | hidden | present
    Count {
        selector: String,
        op: String,
        n: u64,
    },
    Text {
        selector: String,
        predicate: &'static str,
        value: String,
    },
    Value {
        selector: String,
        predicate: &'static str,
        value: String,
    },
    Attr {
        selector: String,
        name: String,
        predicate: &'static str,
        value: String,
    },
    Url {
        predicate: &'static str,
        pattern: String,
    },
}

pub(crate) fn parse_state(s: &str) -> Option<&'static str> {
    match s {
        "visible" => Some("visible"),
        "hidden" => Some("hidden"),
        "present" => Some("present"),
        _ => None,
    }
}

pub(crate) fn parse_predicate(s: &str) -> Option<&'static str> {
    match s {
        "equals" => Some("equals"),
        "contains" => Some("contains"),
        "matches" => Some("matches"),
        _ => None,
    }
}

pub(crate) fn parse_count_op(s: &str) -> Option<String> {
    let valid = [
        "==", "!=", ">", "<", ">=", "<=", "eq", "ne", "gt", "lt", "ge", "le",
    ];
    valid.contains(&s).then(|| s.to_string())
}

/// `expect` argv (chrome-use 1.5.101 grammar, selector first) plus the `--timeout <ms>`.
pub(crate) fn expect_args(cond: &ExpectCond, timeout_ms: u128) -> Vec<String> {
    let mut args = match cond {
        ExpectCond::State { selector, state } => {
            vec!["expect".to_string(), selector.clone(), (*state).to_string()]
        }
        ExpectCond::Count { selector, op, n } => vec![
            "expect".to_string(),
            "count".to_string(),
            selector.clone(),
            op.clone(),
            n.to_string(),
        ],
        ExpectCond::Text {
            selector,
            predicate,
            value,
        } => vec![
            "expect".to_string(),
            "text".to_string(),
            selector.clone(),
            (*predicate).to_string(),
            value.clone(),
        ],
        ExpectCond::Value {
            selector,
            predicate,
            value,
        } => vec![
            "expect".to_string(),
            "value".to_string(),
            selector.clone(),
            (*predicate).to_string(),
            value.clone(),
        ],
        ExpectCond::Attr {
            selector,
            name,
            predicate,
            value,
        } => vec![
            "expect".to_string(),
            "attr".to_string(),
            selector.clone(),
            name.clone(),
            (*predicate).to_string(),
            value.clone(),
        ],
        ExpectCond::Url { predicate, pattern } => vec![
            "expect".to_string(),
            "url".to_string(),
            (*predicate).to_string(),
            pattern.clone(),
        ],
    };
    args.push("--timeout".to_string());
    args.push(timeout_ms.to_string());
    args
}

pub(crate) fn describe(cond: &ExpectCond) -> String {
    match cond {
        ExpectCond::State { selector, state } => format!("'{selector}' is {state}"),
        ExpectCond::Count { selector, op, n } => format!("count('{selector}') {op} {n}"),
        ExpectCond::Text {
            selector,
            predicate,
            value,
        } => format!("text of '{selector}' {predicate} \"{value}\""),
        ExpectCond::Value {
            selector,
            predicate,
            value,
        } => format!("value of '{selector}' {predicate} \"{value}\""),
        ExpectCond::Attr {
            selector,
            name,
            predicate,
            value,
        } => format!("attr '{name}' of '{selector}' {predicate} \"{value}\""),
        ExpectCond::Url { predicate, pattern } => format!("url {predicate} \"{pattern}\""),
    }
}

/// Exactly one of selector/url/text, one policy for both frontends. A numeric selector is the
/// silent-sleep form (rc 0, no wait): refused.
pub(crate) fn wait_target(
    selector: Option<&str>,
    url: Option<&str>,
    text: Option<&str>,
) -> Result<WaitTarget, String> {
    match (selector, url, text) {
        (Some(s), None, None) if s.parse::<u64>().is_err() => {
            Ok(WaitTarget::Selector(s.to_string()))
        }
        (Some(_), None, None) => Err(
            "numeric wait is a silent sleep — not supported; wait for a selector, a URL pattern, or page text"
                .to_string(),
        ),
        (None, Some(u), None) => Ok(WaitTarget::Url(u.to_string())),
        (None, None, Some(t)) => Ok(WaitTarget::Text(t.to_string())),
        _ => Err(
            "give exactly one wait target — a selector, a URL pattern, or page text".to_string(),
        ),
    }
}

/// Eval JS counting matches for `selector`: chrome-use has no count verb. Top-document scope,
/// unlike its frame-aware extract, is accepted — the gate keeps phantom rows out.
pub(crate) fn count_eval_js(selector: &str) -> String {
    format!(
        "document.querySelectorAll('{}').length",
        escape_js_single_quoted(selector)
    )
}

pub(crate) enum ExtractGate<E> {
    /// 0 matches — report the empty region WITHOUT invoking extract: chrome-use's rows-mode extract
    /// returns phantom rows.
    Empty,
    Proceed,
    /// The count eval failed (an invalid CSS selector threw): an explicit error, never a fallback
    /// to extract.
    Fail(E),
}

pub(crate) fn extract_gate<E>(count: Result<u64, E>) -> ExtractGate<E> {
    match count {
        Ok(0) => ExtractGate::Empty,
        Ok(_) => ExtractGate::Proceed,
        Err(e) => ExtractGate::Fail(e),
    }
}

const GETTER_GRAMMAR: &str = "valid getters are \"text\" (default), \"html\", \"value\", or \
     \"@<attribute>\" (e.g. \"@href\"); attributes require the \"@\" prefix — a bare \
     attribute name is not a getter";

/// `get` must be "text" (default) | "@<attribute>" | "html" | "value"; "@" alone is invalid.
/// chrome-use silently falls back to textContent for unknown getters — plausible-but-wrong
/// `ok:true` extractions (rc 0, no signal) — so mahbot rejects them loudly.
pub(crate) fn validate_extract_getters(schema: &Value) -> Result<(), String> {
    let Some(fields) = schema.get("fields").and_then(Value::as_object) else {
        // Missing or non-object "fields" is shape-checked elsewhere.
        return Ok(());
    };
    for (name, field) in fields {
        let Some(obj) = field.as_object() else {
            continue; // plain CSS-selector string fields need no getter check.
        };
        let Some(get) = obj.get("get") else {
            continue;
        };
        let Some(getter) = get.as_str() else {
            return Err(format!(
                "extract field '{name}' has a non-string getter {get} — {GETTER_GRAMMAR}"
            ));
        };
        if let Some(attr) = getter.strip_prefix('@') {
            if attr.is_empty() {
                return Err(format!(
                    "extract field '{name}' has an empty getter \"@\" — {GETTER_GRAMMAR}"
                ));
            }
            continue;
        }
        if !matches!(getter, "text" | "html" | "value") {
            return Err(format!(
                "extract field '{name}' has an invalid getter \"{getter}\" — {GETTER_GRAMMAR}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(args: &[String]) -> Vec<&str> {
        args.iter().map(String::as_str).collect()
    }

    #[test]
    fn wait_and_expect_args_carry_every_target() {
        {
            let case = "wait args forwards timeout for every target";
            let wait_cases = [
                (
                    "selector",
                    WaitTarget::Selector("#main".into()),
                    vec!["wait", "#main"],
                ),
                (
                    "url",
                    WaitTarget::Url("https://example.com".into()),
                    vec!["wait", "--url", "https://example.com"],
                ),
                (
                    "text",
                    WaitTarget::Text("Loaded".into()),
                    vec!["wait", "--text", "Loaded"],
                ),
            ];
            for (name, target, mut expected) in wait_cases {
                expected.extend(["--timeout", "8000"]);
                assert_eq!(
                    argv(&wait_args(&target, 8000)),
                    expected,
                    "case {case}: {name}"
                );
            }
        }

        {
            let case = "expect args covers every variant";
            let expect_cases = [
                (
                    "state",
                    ExpectCond::State {
                        selector: "#main".into(),
                        state: "visible",
                    },
                    vec!["expect", "#main", "visible"],
                ),
                (
                    "count",
                    ExpectCond::Count {
                        selector: ".card".into(),
                        op: "==".into(),
                        n: 3,
                    },
                    vec!["expect", "count", ".card", "==", "3"],
                ),
                (
                    "text",
                    ExpectCond::Text {
                        selector: "#main".into(),
                        predicate: "contains",
                        value: "hello".into(),
                    },
                    vec!["expect", "text", "#main", "contains", "hello"],
                ),
                (
                    "value",
                    ExpectCond::Value {
                        selector: "input".into(),
                        predicate: "equals",
                        value: "abc".into(),
                    },
                    vec!["expect", "value", "input", "equals", "abc"],
                ),
                (
                    "attr",
                    ExpectCond::Attr {
                        selector: "a".into(),
                        name: "href".into(),
                        predicate: "matches",
                        value: "example.com".into(),
                    },
                    vec!["expect", "attr", "a", "href", "matches", "example.com"],
                ),
                (
                    "url",
                    ExpectCond::Url {
                        predicate: "contains",
                        pattern: "dashboard".into(),
                    },
                    vec!["expect", "url", "contains", "dashboard"],
                ),
            ];
            for (name, cond, mut expected) in expect_cases {
                expected.extend(["--timeout", "8000"]);
                assert_eq!(
                    argv(&expect_args(&cond, 8000)),
                    expected,
                    "case {case}: {name}"
                );
            }
        }
    }

    #[test]
    fn wait_target_rejects_numeric_and_multiple_targets() {
        assert_eq!(
            wait_target(Some("#x"), None, None),
            Ok(WaitTarget::Selector("#x".into()))
        );
        assert_eq!(
            wait_target(None, Some("dash"), None),
            Ok(WaitTarget::Url("dash".into()))
        );
        assert_eq!(
            wait_target(None, None, Some("hi")),
            Ok(WaitTarget::Text("hi".into()))
        );
        let err = wait_target(Some("5000"), None, None).unwrap_err();
        assert!(err.contains("silent sleep"), "err: {err}");
        assert!(wait_target(Some("#x"), Some("dash"), None).is_err());
        assert!(wait_target(None, None, None).is_err());
        assert!(wait_target(Some("#x"), Some("d"), Some("t")).is_err());
    }
}
