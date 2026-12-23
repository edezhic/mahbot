//! The on-demand detail behind every tool's short standing description: everything else lives in
//! `src/prompt/reference/{tool}.md`, fetched whole so the budget cannot truncate it mid-sentence.
//! One shared entry point rather than a `reference` action on thirty tools: the model is told about
//! exactly one way to ask, and adding the detail costs one optional argument.
use super::string_property;
use serde_json::json;

use crate::Tool;

/// The asset directory the references live in.
const PREFIX: &str = "reference/";

/// The pointer asset a composed description ends with.
const POINTER_ASSET: &str = "tool/reference_pointer.md";

/// Tools whose own `reference` action returns their detail.
const SELF_SERVING: &[&str] = &["config", "workspace", "hyperframes", "photocraft"];

/// The reference text for `tool`, with the plans-bound wording for `read`, `edit` and `search`
/// when `plans` is set. Defaults reproduce the non-plans text byte for byte.
#[must_use]
pub(crate) fn text_for(tool: &str, plans: bool) -> Option<String> {
    let raw = crate::prompt::prompt_asset(&format!("{PREFIX}{tool}.md"))?;
    let rendered = match tool {
        "read" => {
            let (path_argument, address_range_line, address_section) = if plans {
                (
                    crate::prompt::load_prompt("reference/read_path_argument_plans.md")
                        .trim()
                        .to_owned(),
                    String::new(),
                    crate::prompt::load_prompt("reference/read_address_plans.md")
                        .trim()
                        .to_owned(),
                )
            } else {
                (
                    crate::prompt::load_prompt("reference/read_path_argument.md")
                        .trim()
                        .to_owned(),
                    format!(
                        "\n{}",
                        crate::prompt::load_prompt("reference/read_address_range.md").trim()
                    ),
                    crate::prompt::load_prompt("reference/read_address.md")
                        .trim()
                        .to_owned(),
                )
            };
            crate::prompt::substitute(
                &raw,
                &[
                    ("{{read_path_argument}}", path_argument.as_str()),
                    ("{{address_range_line}}", address_range_line.as_str()),
                    ("{{address_section}}", address_section.as_str()),
                ],
            )
        }
        "edit" => {
            let location = if plans {
                crate::prompt::load_prompt("reference/edit_location_plans.md")
            } else {
                crate::prompt::load_prompt("reference/edit_location.md")
            };
            crate::prompt::substitute(&raw, &[("{{bare_name_location}}", location.trim())])
        }
        "search" => {
            let scope = if plans {
                format!(
                    "{}\n\n",
                    crate::prompt::load_prompt("reference/search_scope_plans.md").trim()
                )
            } else {
                String::new()
            };
            crate::prompt::substitute(&raw, &[("{{search_scope}}", scope.as_str())])
        }
        _ => raw,
    };
    Some(rendered.trim_end().to_owned())
}

/// The tool name an argument names: quotes and a trailing sentence mark stripped.
#[must_use]
pub(crate) fn resolve(tool: &str) -> String {
    let bare = tool.trim().trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '`' | '"' | '\'' | '.' | ',' | ';' | ':')
    });
    bare.to_ascii_lowercase()
}

/// The line a standing description ends with: one asset, shown as the arguments themselves.
#[must_use]
pub(crate) fn pointer(tool: &str) -> String {
    crate::prompt::substitute(
        &crate::prompt::load_prompt(POINTER_ASSET),
        &[("{{tool}}", tool)],
    )
    .trim()
    .to_owned()
}

/// Whether a tool keeps its detail in `src/prompt/reference/{name}.md`.
#[must_use]
pub(crate) fn keeps_detail(tool: &str) -> bool {
    tool != ReferenceTool::NAME && !SELF_SERVING.contains(&tool)
}

/// A tool's standing description: its own text, then that pointer.
#[must_use]
pub(crate) fn standing(tool: &str, body: &str) -> String {
    let body = body.trim_end();
    if !keeps_detail(tool) {
        return body.to_owned();
    }
    format!("{body}\n\n{}", pointer(tool))
}

pub(crate) struct ReferenceTool {
    /// The tools the caller holds — the only references it may ask for.
    holders: Vec<&'static str>,
    /// Whether this caller is the owner's own Assistant: only it takes the `agents` `extract` and
    /// `for` arguments and manages custom roles.
    owner_detail: bool,
    /// Whether this caller's read/edit/search are confined to its workspace's plans folder.
    plans: bool,
}

/// The detail the owner's own Assistant may read on top of the shared `agents` reference.
const AGENTS_OWNER_DETAIL: &[&str] = &[
    "reference/agents_extract.md",
    "reference/agents_for.md",
    "reference/agents_custom_roles.md",
];

impl ReferenceTool {
    /// This tool's own name.
    pub(crate) const NAME: &'static str = "reference";

    #[must_use]
    pub(crate) fn new(holders: Vec<&'static str>, owner_detail: bool) -> Self {
        Self {
            holders,
            owner_detail,
            plans: false,
        }
    }

    /// This caller's read/edit/search are the plans-bound variants.
    #[must_use]
    pub(crate) fn plans_bound(mut self) -> Self {
        self.plans = true;
        self
    }

    /// The index an argument-less call answers with.
    fn index(&self) -> String {
        let names = self.askable();
        if names.is_empty() {
            return "No references are kept for this tool set.".to_owned();
        }
        format!(
            "References are kept for: {}. Call `reference` with one of those names as `tool`.",
            names.join(", ")
        )
    }

    fn askable(&self) -> Vec<&'static str> {
        self.holders
            .iter()
            .copied()
            .filter(|name| keeps_detail(name))
            .collect()
    }
}

#[async_trait::async_trait]
impl Tool for ReferenceTool {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn parameters_schema(&self) -> serde_json::Value {
        crate::tools::tool_params_schema(
            &json!({
                "tool": string_property(
                    "The tool whose detail you want, as its own description spells it. Omit for \
                     the list of names."
                )
            }),
            &[],
        )
    }

    /// A reference is read to be followed: the ~5000-character budget would cut it.
    fn preserve_full_output(&self) -> bool {
        true
    }

    /// A set with nothing to offer is not advertised: its index would name no tool.
    fn is_advertised(&self) -> bool {
        self.holders.iter().any(|name| keeps_detail(name))
    }

    async fn execute(
        &self,
        _ws: &crate::Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        if !args.is_null() && !args.is_object() {
            anyhow::bail!("arguments must be an object");
        }
        crate::tools::refuse_unknown_fields(
            &self.parameters_schema(),
            &args,
            "this tool takes only `tool`",
        )?;
        // A provider padding an optional argument sends `null`, which is the omitted argument.
        let Some(named) = args.get("tool").filter(|value| !value.is_null()) else {
            return Ok(self.index());
        };
        let named = named
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("`tool` is the tool's name, as a string"))?;
        let tool = resolve(named);
        if tool.is_empty() {
            return Ok(self.index());
        }
        if tool == self.name() {
            anyhow::bail!(
                "`reference` is this tool: call it with no `tool` for the index of names"
            );
        }
        // The holder check comes first: a tool this caller lacks is never named.
        if !self.holders.contains(&tool.as_str()) {
            anyhow::bail!("no reference for `{tool}` — {}", self.index());
        }
        if SELF_SERVING.contains(&tool.as_str()) {
            anyhow::bail!("`{tool}` answers for itself: ask it with its own `reference` action");
        }
        let mut text = text_for(&tool, self.plans)
            .ok_or_else(|| anyhow::anyhow!("`{tool}` has no reference — {}", self.index()))?;
        if tool == "agents" && self.owner_detail {
            for asset in AGENTS_OWNER_DETAIL {
                text.push_str("\n\n");
                text.push_str(crate::prompt::load_prompt(asset).trim_end());
            }
        }
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use crate::tools::custom::AccountTools;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use strum::IntoEnumIterator;

    use super::*;
    use crate::Role;
    use crate::tools::WebSearchTool;

    /// Every tool the product can offer, unfiltered, plus the configured `web_search`.
    fn all_tools() -> Vec<Box<dyn Tool>> {
        let ws = crate::workspace::test_ws("reference");
        let mut by_name: BTreeMap<&'static str, Box<dyn Tool>> = BTreeMap::new();
        for role in Role::iter() {
            if role == Role::Custom {
                continue;
            }
            for tool in role.tools(&ws, &AccountTools::admin(), Arc::default()) {
                by_name.insert(tool.name(), tool);
            }
        }
        let web_search = WebSearchTool::from_config(
            None,
            Some("test-key".to_owned()),
            Some("test-key".to_owned()),
        )
        .expect("a configured provider builds the tool");
        by_name.insert("web_search", Box::new(web_search));
        by_name.into_values().collect()
    }

    /// A tool that points at the reference must have a non-empty asset behind it.
    #[test]
    fn every_tool_that_points_at_a_reference_has_one() {
        for tool in all_tools() {
            if keeps_detail(tool.name()) {
                assert!(
                    text_for(tool.name(), false).is_some_and(|text| !text.trim().is_empty()),
                    "`{}` points at a reference asset that does not exist or is empty",
                    tool.name()
                );
            }
        }
    }

    /// Whether a schema declares a `reference` action.
    fn declares_reference_action(schema: &serde_json::Value) -> bool {
        match schema {
            serde_json::Value::Object(map) => map.iter().any(|(key, value)| {
                (key == "action"
                    && (value
                        .get("enum")
                        .and_then(serde_json::Value::as_array)
                        .is_some_and(|values| {
                            values.iter().any(|v| v.as_str() == Some("reference"))
                        })
                        || value
                            .get("oneOf")
                            .and_then(serde_json::Value::as_array)
                            .is_some_and(|entries| {
                                entries.iter().any(|entry| {
                                    entry
                                        .get("properties")
                                        .and_then(serde_json::Value::as_object)
                                        .is_some_and(|properties| {
                                            properties.contains_key("reference")
                                        })
                                })
                            })))
                    || declares_reference_action(value)
            }),
            serde_json::Value::Array(values) => values.iter().any(declares_reference_action),
            _ => false,
        }
    }

    /// The self-serving list is the schemas' own statement.
    #[test]
    fn the_self_serving_list_matches_the_schemas() {
        let mut declared = Vec::new();
        for tool in all_tools() {
            if declares_reference_action(&tool.parameters_schema()) {
                declared.push(tool.name());
            }
        }
        declared.sort_unstable();
        let mut listed = SELF_SERVING.to_vec();
        listed.sort_unstable();
        assert_eq!(
            declared, listed,
            "the tools whose schema declares a `reference` action and the ones this module refuses \
             to answer for have drifted apart"
        );
    }

    /// A reference is handed only to a holder of that tool.
    #[tokio::test]
    async fn the_reference_is_scoped_to_the_callers_tools() {
        let ws = crate::workspace::test_ws("reference");
        let engineer = ReferenceTool::new(vec!["read", "edit", "search", "shell"], false);

        engineer
            .execute(&ws, serde_json::json!({"tool": "read"}))
            .await
            .expect("a held tool's reference arrives");
        for withheld in ["computer", "workspace"] {
            let refused = engineer
                .execute(&ws, serde_json::json!({"tool": withheld}))
                .await
                .expect_err("a tool this holder does not have is refused");
            assert!(
                refused
                    .to_string()
                    .contains(&format!("no reference for `{withheld}`")),
                "a withheld tool is never named as one that answers for itself: {refused}"
            );
        }

        let index = engineer
            .execute(&ws, serde_json::json!({}))
            .await
            .expect("the index");
        assert!(index.contains("read, edit, search, shell"));
        for withheld in ["computer", "debug", "photocraft"] {
            assert!(
                !index.contains(withheld),
                "the index offers `{withheld}`, which this holder cannot call"
            );
        }

        // A set with nothing to offer is not advertised at all.
        assert!(!ReferenceTool::new(Vec::new(), false).is_advertised());
        assert!(!ReferenceTool::new(vec!["workspace"], false).is_advertised());
        assert!(engineer.is_advertised());
    }

    /// The owner's detail reaches only the owner's Assistant; every other holder reads the shared
    /// reference without the admin-only arguments and custom-role actions.
    #[tokio::test]
    async fn the_owner_detail_reaches_only_the_owner_assistant() {
        let ws = crate::workspace::test_ws("reference");
        let plain = ReferenceTool::new(vec!["agents"], false)
            .execute(&ws, serde_json::json!({"tool": "agents"}))
            .await
            .expect("a held tool's reference arrives");
        // The base reference states every common action once, for every holder; only the detail
        // assets are withheld. Each one opens with its own heading, which is what a plain holder
        // never reads.
        for asset in AGENTS_OWNER_DETAIL {
            let heading = crate::prompt::load_prompt(asset)
                .lines()
                .next()
                .unwrap_or_default()
                .to_owned();
            assert!(
                !heading.is_empty() && !plain.contains(&heading),
                "a holder without the owner detail never reads `{asset}`: {plain}"
            );
        }
        let full = ReferenceTool::new(vec!["agents"], true)
            .execute(&ws, serde_json::json!({"tool": "agents"}))
            .await
            .expect("a held tool's reference arrives");
        // Every asset the table keeps for `agents`, in order.
        let mut expected = plain;
        for asset in AGENTS_OWNER_DETAIL {
            expected.push_str("\n\n");
            expected.push_str(crate::prompt::load_prompt(asset).trim_end());
        }
        assert_eq!(
            full, expected,
            "the detail is appended whole to the same reference"
        );
        assert!(
            full.contains("`for`"),
            "the holder of `for` is actually handed its entry: {full}"
        );
        assert!(
            full.contains("the folder the nearest earlier step named"),
            "and the folder a chain step that names none works in: {full}"
        );
        assert!(
            full.contains("create_custom_role"),
            "the owner's custom-role detail is handed over: {full}"
        );
    }
    /// Plans-bound references differ from the defaults, carry no placeholders, and replace the
    /// address section for `read`.
    #[tokio::test]
    async fn plans_references_carry_the_plans_boundary_wording() {
        let read_plans = text_for("read", true).expect("read reference");
        let read_default = text_for("read", false).expect("read reference");
        assert_ne!(read_plans, read_default);
        assert!(
            !read_plans.contains("An http(s) address is read as a page"),
            "the address section is replaced for plans: {read_plans}"
        );
        let edit_plans = text_for("edit", true).expect("edit reference");
        let edit_default = text_for("edit", false).expect("edit reference");
        let search_plans = text_for("search", true).expect("search reference");
        let search_default = text_for("search", false).expect("search reference");
        for (plans, default) in [
            (read_plans.as_str(), read_default.as_str()),
            (edit_plans.as_str(), edit_default.as_str()),
            (search_plans.as_str(), search_default.as_str()),
        ] {
            assert_ne!(plans, default);
            assert!(!plans.contains("{{"), "no placeholder survives: {plans}");
        }

        let ws = crate::workspace::test_ws("reference");
        let reference = ReferenceTool::new(vec!["read"], false).plans_bound();
        let out = reference
            .execute(&ws, serde_json::json!({"tool": "read"}))
            .await
            .expect("plans-bound reference arrives");
        assert_eq!(out, read_plans);
    }
}
