//! The embedded prompt assets and the one-pass machinery that fills them in: `rust_embed` over
//! `src/prompt/`, the `\n---\n` section splitter, the `{{key}}` substituter, and the workspace and
//! ticket context blocks installed into a call.
//!
//! `tool/{name}.md` is a tool's standing description, `reference/{name}.md` the detail behind it
//! fetched on demand by the `reference` tool; a sentence a tool returns as part of its answer is
//! reply text and lives at the top level (`ticket_in_flight.md`, …). Substitution is one pass and
//! never cascades.

use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;

use regex::Regex;
use std::sync::LazyLock;

#[derive(rust_embed::RustEmbed)]
#[folder = "src/prompt"]
struct PromptAssets;

/// `(?-u)` enforces ASCII-only `\w`: only `[a-zA-Z0-9_]` matches, so a key must not contain
/// hyphens, dots or spaces, and `{{résumé}}` is not a key.
pub(crate) static TEMPLATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u)\{\{(\w+)\}\}").expect("TEMPLATE_RE must compile"));

/// `rust_embed` embeds the working copy as it is, so a CRLF checkout (`core.autocrlf`) would change
/// the text a model is sent and, by hiding the `\n---\n` separator, collapse a variant asset into
/// one section. LF is pinned, so this is a no-op on a correct checkout.
fn asset_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
}

/// `None` when no such asset is embedded — the on-demand tool references, whose keys the model
/// picks at runtime.
#[must_use]
pub(crate) fn prompt_asset(asset_key: &str) -> Option<String> {
    PromptAssets::get(asset_key).map(|file| asset_text(file.data.as_ref()))
}

/// Panics when the asset is missing: a stale key or a partial checkout.
#[must_use]
pub(crate) fn load_prompt(asset_key: &str) -> String {
    prompt_asset(asset_key).unwrap_or_else(|| {
        panic!(
            "Embedded prompt '{asset_key}' not found. \
             Create the file at src/prompt/{asset_key} and rebuild."
        )
    })
}

/// The one statement of the delivery rule — a produced file reaches the user only when the reply
/// names it — substituted as `{{media_delivery}}`.
#[must_use]
pub(crate) fn media_delivery() -> String {
    load_prompt("context/media_delivery.md").trim().to_owned()
}

#[must_use]
pub(crate) fn load_prompt_sections(asset_key: &str) -> Vec<String> {
    split_sections(&load_prompt(asset_key))
}

/// Slot `k`'s strided share: no section is left unhanded, and the surplus stacks onto the leading
/// slots when there are fewer slots than sections.
#[must_use]
pub(crate) fn deal_sections(sections: &[String], count: usize, k: usize) -> String {
    sections
        .iter()
        .skip(k)
        .step_by(count)
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn split_sections(text: &str) -> Vec<String> {
    text.split("\n---\n")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// The `\n---\n` sections of one asset addressed by the `@@ <name>` line that opens each; the
/// marker is stripped. Panics on an unnamed or repeated name, so a schema clause is picked by name
/// and reordering or adding a section can never swap what a field says.
pub(crate) fn load_named_sections(asset_key: &str) -> HashMap<String, String> {
    let mut sections = HashMap::new();
    for raw in load_prompt_sections(asset_key) {
        let (header, body) = raw.split_once('\n').unwrap_or((raw.as_str(), ""));
        let name = header.strip_prefix("@@ ").unwrap_or_else(|| {
            panic!("Prompt '{asset_key}' has an unnamed section: {header:?}");
        });
        let name = name.trim();
        if sections
            .insert(name.to_string(), body.trim().to_string())
            .is_some()
        {
            panic!("Prompt '{asset_key}' repeats section '@@{name}'");
        }
    }
    sections
}

/// The section names of a named asset, for the prompt-key tripwire and tests.
#[cfg(test)]
#[must_use]
pub(crate) fn named_section_names(asset_key: &str) -> Vec<String> {
    let mut names: Vec<String> = load_named_sections(asset_key).into_keys().collect();
    names.sort();
    names
}

/// One named section of an asset, panicking when it is absent.
#[must_use]
pub(crate) fn load_named_section(asset_key: &str, name: &str) -> String {
    load_named_sections(asset_key)
        .remove(name)
        .unwrap_or_else(|| panic!("Prompt '{asset_key}' has no section '@@{name}'"))
}

fn append_file_section(out: &mut String, name: &str, content: &str, limit: usize) {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return;
    }
    let _ = writeln!(out, "--- {name} ---\n");
    push_truncated(out, trimmed, limit);
}

/// Continuity for its own Assistant only, never context for another role or account.
pub(crate) const MEMORY_FILE: &str = "MEMORY.md";

const README_FILE: &str = "README.md";
const AGENTS_FILE: &str = "AGENTS.md";
/// The agent-instruction file read only when `AGENTS.md` is absent altogether.
const CLAUDE_FILE: &str = "CLAUDE.md";

/// Characters (Unicode scalar values), not bytes; the root [`MEMORY_FILE`] has its own ceiling.
pub(crate) const MAX_WORKSPACE_FILE_CHARS: usize = 10_000;

/// A continuity record earns more room than the project files beside it.
pub(crate) const MAX_MEMORY_FILE_CHARS: usize = 20_000;

/// Well below [`MAX_MEMORY_FILE_CHARS`], so the Assistant is asked to organise its memory while
/// that memory still reaches it whole.
pub(crate) const MEMORY_TIDY_TRIGGER_CHARS: usize = 10_000;

async fn read_workspace_file(workspace: &Path, name: &str) -> Option<String> {
    tokio::fs::read_to_string(workspace.join(name)).await.ok()
}

/// `personal_memory` admits the [`MEMORY_FILE`] section: only the Assistant of the account whose
/// personal folder this is passes `true`.
pub(crate) async fn build_workspace_context(workspace: &Path, personal_memory: bool) -> String {
    let mut out = String::new();
    if let Some(text) = read_workspace_file(workspace, README_FILE).await {
        append_file_section(&mut out, README_FILE, &text, MAX_WORKSPACE_FILE_CHARS);
    }
    // `CLAUDE.md` stands in only when `AGENTS.md` is absent altogether: one that exists is the
    // answer even when empty (a deliberate "nothing to say") or unreadable.
    let instructions = if tokio::fs::metadata(workspace.join(AGENTS_FILE))
        .await
        .is_ok()
    {
        AGENTS_FILE
    } else {
        CLAUDE_FILE
    };
    if let Some(text) = read_workspace_file(workspace, instructions).await {
        append_file_section(&mut out, instructions, &text, MAX_WORKSPACE_FILE_CHARS);
    }
    if personal_memory && let Some(text) = read_workspace_file(workspace, MEMORY_FILE).await {
        append_file_section(&mut out, MEMORY_FILE, &text, MAX_MEMORY_FILE_CHARS);
    }
    out
}

/// The `<workspace-context>` tag carrying the stored Discovery context. `provenance` is `Some` only
/// when the tag includes that stored context, so a file-only render never carries a collection's
/// attributes.
pub(crate) fn wrap_workspace_context(
    content: &str,
    provenance: Option<&crate::Workspace>,
) -> String {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let attributes = provenance.map_or_else(String::new, context_provenance_attributes);
    format!("\n<workspace-context{attributes}>\n{trimmed}\n</workspace-context>\n")
}

/// ` collected-at-datetime="HH:MM:SS DD/MM/YY"` and, when the collection ran on a commit,
/// ` collected-at-commit="short SHA"`; empty until Discovery has recorded a collection.
fn context_provenance_attributes(ws: &crate::Workspace) -> String {
    let Some(collected_at) = ws.context_collected_at.as_deref() else {
        return String::new();
    };
    let mut attributes = format!(
        " collected-at-datetime=\"{}\"",
        format_local_collection_time(collected_at)
    );
    if let Some(commit) = ws
        .context_collected_commit
        .as_deref()
        .map(str::trim)
        .filter(|commit| !commit.is_empty())
    {
        let short: String = commit.chars().take(7).collect();
        let _ = write!(attributes, " collected-at-commit=\"{short}\"");
    }
    attributes
}

fn format_local_collection_time(iso_str: &str) -> String {
    crate::db::parse_utc_timestamp(iso_str).map_or_else(
        |e| {
            tracing::warn!(iso_str = %iso_str, error = %e, "Failed to parse collection timestamp, falling back to raw string");
            iso_str.to_string()
        },
        |dt| {
            dt.with_timezone(&chrono::Local)
                .format("%H:%M:%S %d/%m/%y")
                .to_string()
        },
    )
}

pub(crate) async fn stored_general_context(ws: &crate::Workspace) -> Option<String> {
    // Degrade to `None` when the store is uninitialized (early tests) — never panic on a missing
    // global.
    let stored = match crate::workspace::WORKSPACES.get() {
        Some(store) => store.get_general_context(&ws.name).await.ok().flatten(),
        None => None,
    };
    stored.filter(|ctx| !ctx.trim().is_empty())
}

/// The stored summary when discovery produced one, else the file-derived builder minus the personal
/// memory — a non-agent call is nobody's Assistant session.
pub(crate) async fn prepend_general_context(
    messages: &mut Vec<crate::ChatMessage>,
    ws: &crate::Workspace,
) {
    let (text, provenance) = match stored_general_context(ws).await {
        Some(summary) => (summary, Some(ws)),
        None => (build_workspace_context(ws.as_path(), false).await, None),
    };
    let block = wrap_workspace_context(&text, provenance);
    if !block.is_empty() {
        messages.insert(0, crate::ChatMessage::system(&block));
    }
}

/// Injected as its own system message: after the workspace context, before the user message.
pub(crate) fn format_ticket_block(ticket: &crate::pipeline::board::Ticket) -> String {
    let mut comments = String::new();
    if !ticket.comments.is_empty() {
        let _ = writeln!(comments);
        let _ = writeln!(comments, "### Comments ({})", ticket.comments.len());
        let _ = writeln!(comments);

        for comment in &ticket.comments {
            let ts = format_local_timestamp(&comment.created_at);
            let author = comment.role_name.as_deref().unwrap_or(&comment.role);
            let _ = writeln!(comments, "**{author}** ({ts}):");
            let _ = writeln!(comments, "{}", comment.content);
            let _ = writeln!(comments);
            let _ = writeln!(comments, "---");
            let _ = writeln!(comments);
        }
    }

    substitute(
        &load_prompt("context/ticket.md"),
        &[
            ("{{ticket_id}}", &ticket.id),
            ("{{ticket_title}}", &ticket.title),
            ("{{ticket_reporter}}", &ticket.reporter),
            ("{{ticket_priority}}", &format!("P{}", ticket.priority)),
            ("{{ticket_description}}", &ticket.description),
            ("{{ticket_comments}}", &comments),
        ],
    )
}

fn format_local_timestamp(iso_str: &str) -> String {
    crate::db::parse_utc_timestamp(iso_str).map_or_else(
        |e| {
            tracing::warn!(iso_str = %iso_str, error = %e, "Failed to parse timestamp, falling back to raw string");
            iso_str.to_string()
        },
        |dt| {
            dt.with_timezone(&chrono::Local)
                .format("%Y-%m-%d %H:%M:%S")
                .to_string()
        },
    )
}

fn truncation_point(text: &str, limit: usize) -> Option<usize> {
    text.char_indices().nth(limit).map(|(idx, _)| idx)
}

pub(crate) fn memory_tidy_due(memory: &str) -> bool {
    memory.chars().count() > MEMORY_TIDY_TRIGGER_CHARS
}

fn push_truncated(out: &mut String, text: &str, limit: usize) {
    if let Some(idx) = truncation_point(text, limit) {
        out.push_str(&text[..idx]);
        let _ = writeln!(
            out,
            "\n\n{}\n",
            substitute(
                &load_prompt("context/truncation_notice.md"),
                &[("{{max_chars}}", &limit.to_string())],
            ),
        );
    } else {
        out.push_str(text);
        out.push_str("\n\n");
    }
}

/// Single-pass: all `{{key}}` patterns are replaced at once, so a value containing a later key
/// appears literally and is never re-substituted.
///
/// Keys must be word characters (`[a-zA-Z0-9_]`); one with hyphens or dots stays unexpanded. An
/// unmatched key is left literal and warns at runtime, so a typo shows in the log. Callers pass the
/// full wrapper (`"{{ticket_id}}"`).
pub(crate) fn substitute(template: &str, replacements: &[(&str, &str)]) -> String {
    let map: HashMap<&str, &str> = replacements.iter().copied().collect();
    TEMPLATE_RE
        .replace_all(template, |caps: &regex::Captures| {
            let whole = caps
                .get(0)
                .expect("capture group 0 always matches")
                .as_str();
            if let Some(val) = map.get(whole) {
                (*val).to_owned()
            } else {
                tracing::warn!(
                    template_var = %whole,
                    "prompt substitution: no replacement provided for '{whole}' — \
                     literal text will appear in the prompt output. \
                     Check that the variable name in the template matches a \
                     replacement key at the call site."
                );
                whole.to_owned()
            }
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `load_prompt` panics on a missing asset, so a stale key or a deleted file would be a runtime
    /// panic in the field; a dynamically built key is not matched here.
    #[test]
    fn every_named_prompt_key_is_embedded() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let key = Regex::new(
            r#"(?:load_prompt(?:_sections)?|load_named_section|filled_prompt|filled_asset|address_description)\(\s*"([^"]+)"\s*[,)]"#,
        )
        .expect("the prompt-key pattern compiles");
        let named = Regex::new(r#"load_named_section\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)"#)
            .expect("the named-section pattern compiles");
        let mut missing = Vec::new();
        for file in crate::util::test::rs_files_under(&manifest_dir.join("src")) {
            let source = std::fs::read_to_string(&file).expect("read a source file");
            // A comment may quote a key it deliberately does not load. Match across the whole
            // source because rustfmt wraps long calls over several lines.
            let code = source
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for capture in key.captures_iter(&code) {
                let asset = &capture[1];
                if prompt_asset(asset).is_none() {
                    missing.push(format!(
                        "{}: {asset}",
                        crate::util::test::rel_source_path(manifest_dir, &file)
                    ));
                }
            }
            for capture in named.captures_iter(&code) {
                let (asset, section) = (&capture[1], &capture[2]);
                if prompt_asset(asset).is_some()
                    && !named_section_names(asset)
                        .iter()
                        .any(|name| name == section)
                {
                    missing.push(format!(
                        "{}: {asset} has no section '@@{section}'",
                        crate::util::test::rel_source_path(manifest_dir, &file)
                    ));
                }
            }
        }
        // A table of asset paths is not a literal `load_prompt` call, so it is checked by name.
        for (_, asset) in crate::agent::role::ASSISTANT_CAPABILITY_ASSETS {
            if prompt_asset(asset).is_none() {
                missing.push(format!("ASSISTANT_CAPABILITY_ASSETS: {asset}"));
            }
        }
        for asset in crate::tools::agents::account_prompt_assets() {
            if prompt_asset(asset).is_none() {
                missing.push(format!("AGENTS_ACCOUNT_ASSETS: {asset}"));
            }
        }
        assert!(
            missing.is_empty(),
            "prompt assets named by the code but not embedded: {missing:?}"
        );
    }

    #[test]
    fn substitute_no_cascade() {
        // A replacement value containing a later key pattern must NOT be re-substituted — the
        // cascade bug from sequential str::replace().
        let result = substitute(
            "First: {{a}}, Second: {{b}}",
            &[("{{a}}", "value-{{b}}"), ("{{b}}", "actual-b")],
        );
        assert_eq!(result, "First: value-{{b}}, Second: actual-b");
    }

    #[tokio::test]
    async fn the_instruction_file_follows_agents_then_claude() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(README_FILE), "READ-ME").unwrap();
        std::fs::write(dir.path().join(CLAUDE_FILE), "CLAUDE-TEXT").unwrap();

        let claude_only = build_workspace_context(dir.path(), false).await;
        assert!(
            claude_only.contains("--- README.md ---") && claude_only.contains("READ-ME"),
            "the project's own words are read: {claude_only}"
        );
        assert!(
            claude_only.contains("--- CLAUDE.md ---") && claude_only.contains("CLAUDE-TEXT"),
            "CLAUDE.md stands in when AGENTS.md is absent: {claude_only}"
        );

        std::fs::write(dir.path().join(AGENTS_FILE), "AGENTS-TEXT").unwrap();
        let both = build_workspace_context(dir.path(), false).await;
        assert!(
            both.contains("--- AGENTS.md ---") && both.contains("AGENTS-TEXT"),
            "AGENTS.md wins when both are there: {both}"
        );
        assert!(
            !both.contains("CLAUDE-TEXT"),
            "CLAUDE.md is not read beside an AGENTS.md: {both}"
        );
    }

    #[tokio::test]
    async fn no_other_workspace_file_reaches_the_context() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("BOOTSTRAP.md"), "BOOTSTRAP-TEXT").unwrap();
        std::fs::write(dir.path().join("AGENTS.local.md"), "AGENTS-LOCAL").unwrap();
        std::fs::write(dir.path().join("CLAUDE.local.md"), "CLAUDE-LOCAL").unwrap();
        std::fs::write(dir.path().join(".cursorrules"), "CURSOR-RULES").unwrap();
        std::fs::write(dir.path().join("copilot-instructions.md"), "COPILOT").unwrap();
        let nested = dir.path().join(".github");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("copilot-instructions.md"), "COPILOT-NESTED").unwrap();
        let rules = dir.path().join(".claude").join("rules");
        std::fs::create_dir_all(&rules).unwrap();
        std::fs::write(rules.join("style.md"), "RULE-STYLE").unwrap();

        let ctx = build_workspace_context(dir.path(), true).await;
        assert!(ctx.trim().is_empty(), "nothing else is read: {ctx}");
    }

    #[tokio::test]
    async fn the_memory_renders_whole_to_its_own_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let memory = dir.path().join(MEMORY_FILE);

        std::fs::write(&memory, "ё".repeat(20_000)).unwrap();
        let ctx = build_workspace_context(dir.path(), true).await;
        assert!(
            ctx.contains(&"ё".repeat(20_000)),
            "20,000 characters arrive whole"
        );
        assert!(
            !ctx.contains("truncated at"),
            "nothing is cut at the ceiling"
        );

        std::fs::write(&memory, "ё".repeat(20_001)).unwrap();
        let ctx = build_workspace_context(dir.path(), true).await;
        assert!(
            ctx.contains(&"ё".repeat(20_000)),
            "the first 20,000 characters arrive"
        );
        assert!(
            ctx.contains("truncated at 20000 chars"),
            "the marker names the memory's own ceiling: {ctx}"
        );
    }

    #[test]
    fn workspace_context_tag_carries_collection_provenance() {
        let iso = "2026-03-04T05:06:07Z";
        let expected_time = crate::db::parse_utc_timestamp(iso)
            .unwrap()
            .with_timezone(&chrono::Local)
            .format("%H:%M:%S %d/%m/%y")
            .to_string();
        let mut ws = crate::Workspace::default();
        ws.context_collected_at = Some(iso.to_string());
        ws.context_collected_commit = Some("0123456789abcdef0123456789abcdef01234567".to_string());

        let block = wrap_workspace_context("summary", Some(&ws));
        assert!(
            block.contains(&format!(
                "<workspace-context collected-at-datetime=\"{expected_time}\" \
                 collected-at-commit=\"0123456\">"
            )),
            "the tag carries local time and the 7-character commit: {block}"
        );

        ws.context_collected_commit = None;
        let block = wrap_workspace_context("summary", Some(&ws));
        assert!(
            block.contains(&format!(
                "<workspace-context collected-at-datetime=\"{expected_time}\">"
            )),
            "a commit-less collection still shows the time: {block}"
        );
        assert!(
            !block.contains("collected-at-commit"),
            "the commit attribute is omitted: {block}"
        );

        let block = wrap_workspace_context("files only", None);
        assert!(
            block.contains("<workspace-context>\nfiles only\n</workspace-context>"),
            "a render without stored context carries no attributes: {block}"
        );
        assert!(!block.contains("collected-at"), "{block}");
    }

    #[tokio::test]
    async fn prepend_general_context_carries_provenance_only_with_a_stored_summary() {
        let _lock = crate::util::test::lock_and_init_test_stores().await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(README_FILE), "READ-ME").unwrap();
        let name = format!("ws_prompt_prov_{}", crate::generate_id().replace('-', "_"));
        crate::util::test::create_test_workspace(dir.path().to_str().unwrap(), &name).await;
        let store = crate::workspace::store();
        store
            .conn
            .execute(
                "UPDATE workspaces SET context_collected_at = ?1, context_collected_commit = ?2 \
                 WHERE name = ?3",
                crate::db::params![
                    "2026-03-04T05:06:07Z",
                    "abcdef0123456789abcdef0123456789abcdef01",
                    name.as_str()
                ],
            )
            .await
            .unwrap();
        let ws = store.get_by_name(&name).await.unwrap().unwrap();

        let mut messages = Vec::new();
        prepend_general_context(&mut messages, &ws).await;
        assert!(
            messages[0].content.contains("READ-ME")
                && !messages[0].content.contains("collected-at"),
            "the file-only fallback carries no attributes: {:?}",
            messages[0].content
        );

        store.set_general_context(&name, "summary").await.unwrap();
        let mut messages = Vec::new();
        prepend_general_context(&mut messages, &ws).await;
        assert!(
            messages[0]
                .content
                .contains("collected-at-commit=\"abcdef0\"")
                && messages[0].content.contains("collected-at-datetime=\""),
            "the stored summary carries the provenance attributes: {:?}",
            messages[0].content
        );

        store
            .conn
            .execute(
                "DELETE FROM workspaces WHERE name = ?1",
                crate::db::params![name.as_str()],
            )
            .await
            .unwrap();
    }
}
