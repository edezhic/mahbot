//! The embedded prompt assets and the one-pass machinery that fills them in: `rust_embed`
//! over `src/prompt/`, the `\n---\n` section splitter, the `{{key}}` substituter, and the
//! workspace and ticket context blocks installed into a call.
//!
//! Two directories carry tool text: `tool/{name}.md` is a tool's standing description — how to
//! use it, why, and one clause about what it returns — and `reference/{name}.md` is the detail
//! behind it, fetched on demand by the `reference` tool
//! ([`crate::tools::tool_reference`]). A sentence a tool returns as part of its answer is reply
//! text, not description: it lives at the top level beside its siblings (`ticket_in_flight.md`,
//! `queue_park_warning.md`, `worker_failure.md`).
//!
//! Not the prompts themselves — those are the `.md` files, loaded by asset key — and not a
//! template engine: substitution is one pass and never cascades.

use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;

use regex::Regex;
use std::sync::LazyLock;

#[derive(rust_embed::RustEmbed)]
#[folder = "src/prompt"]
struct PromptAssets;

/// Regex for single-pass template substitution. Only word characters (`[a-zA-Z0-9_]`)
/// match, so a future key must not contain hyphens, dots or spaces; `(?-u)` enforces
/// ASCII-only `\w`, without which `{{résumé}}` would be accepted.
pub(crate) static TEMPLATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?-u)\{\{(\w+)\}\}").expect("TEMPLATE_RE must compile"));

/// The text an embedded asset delivers: its bytes with the checkout's line endings
/// normalised to LF.
///
/// `rust_embed` embeds an asset as the working copy holds it, so a checkout that rewrites
/// line endings (`core.autocrlf`) would hand the build CRLF — changing the text a model is
/// sent and, by hiding the `\n---\n` separator, collapsing a variant asset into one section.
/// The repository pins LF for these files, so this is a no-op on a correct checkout.
fn asset_text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
}

/// An embedded asset's text, or `None` when no such asset is embedded — for the on-demand tool
/// references, whose keys are chosen at runtime by the model rather than by the code.
#[must_use]
pub(crate) fn prompt_asset(asset_key: &str) -> Option<String> {
    PromptAssets::get(asset_key).map(|file| asset_text(file.data.as_ref()))
}

/// Load a prompt template from embedded assets. Panics if the asset is missing — prompt
/// files are always present, so that is a stale key or a partial checkout.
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
/// names it — substituted as `{{media_delivery}}` into every prompt an agent that can produce files
/// writes a reply from.
#[must_use]
pub(crate) fn media_delivery() -> String {
    load_prompt("context/media_delivery.md").trim().to_owned()
}

/// Load a prompt asset and split it into `---`-delimited sections (trimmed, empty dropped).
#[must_use]
pub(crate) fn load_prompt_sections(asset_key: &str) -> Vec<String> {
    split_sections(&load_prompt(asset_key))
}

/// Deal a section list out strided across `count` slots, rendered as slot `k`'s own share.
/// No section is left unhanded: the slots share the list in rotation and the surplus stacks
/// onto the leading slots when there are fewer slots than sections. Every section reaches
/// exactly one slot.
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

/// Append a named file section to the context string, with a markdown header and content cut at
/// `limit` characters. Skips empty content.
fn append_file_section(out: &mut String, name: &str, content: &str, limit: usize) {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return;
    }
    let _ = writeln!(out, "--- {name} ---\n");
    push_truncated(out, trimmed, limit);
}

/// The account's personal memory — a continuity record for its own Assistant only, never
/// context for another role or another account.
pub(crate) const MEMORY_FILE: &str = "MEMORY.md";

/// The project's own words: what it says about itself, then its agent instructions.
const README_FILE: &str = "README.md";
/// The agent-instruction file, read in preference to [`CLAUDE_FILE`].
const AGENTS_FILE: &str = "AGENTS.md";
/// The agent-instruction file read only when `AGENTS.md` is absent altogether.
const CLAUDE_FILE: &str = "CLAUDE.md";

/// How much of a workspace context file a render keeps, in characters (Unicode scalar values),
/// not bytes. The root [`MEMORY_FILE`] has a larger ceiling of its own —
/// [`MAX_MEMORY_FILE_CHARS`].
pub(crate) const MAX_WORKSPACE_FILE_CHARS: usize = 10_000;

/// How much of the root [`MEMORY_FILE`] a context render keeps. A continuity record earns more
/// room than the project files beside it, so it has a ceiling of its own.
pub(crate) const MAX_MEMORY_FILE_CHARS: usize = 20_000;

/// The nightly tidy-up ask fires once the memory is longer than this. Well below
/// [`MAX_MEMORY_FILE_CHARS`], so the Assistant is asked to organise its memory while that memory
/// still reaches it whole.
pub(crate) const MEMORY_TIDY_TRIGGER_CHARS: usize = 10_000;

/// One workspace file's text, or `None` when it is absent or cannot be read.
async fn read_workspace_file(workspace: &Path, name: &str) -> Option<String> {
    tokio::fs::read_to_string(workspace.join(name)).await.ok()
}

/// Build workspace context content from the workspace's own files. `personal_memory` admits the
/// [`MEMORY_FILE`] section: only the Assistant of the account whose personal folder this is
/// passes `true`, so this builder never renders a continuity record for anyone else.
pub(crate) async fn build_workspace_context(workspace: &Path, personal_memory: bool) -> String {
    let mut out = String::new();
    if let Some(text) = read_workspace_file(workspace, README_FILE).await {
        append_file_section(&mut out, README_FILE, &text, MAX_WORKSPACE_FILE_CHARS);
    }
    // `AGENTS.md` is the agent-instruction file, and `CLAUDE.md` stands in for it only when
    // `AGENTS.md` is absent altogether: one that exists is the answer even when it is empty (a
    // deliberate "nothing to say") or unreadable, and never a reason to substitute another file.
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

/// Wrap workspace context content in a stable `<workspace-context>` block; empty when
/// `content` is blank.
pub(crate) fn wrap_workspace_context(content: &str) -> String {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    format!("\n<workspace-context>\n{trimmed}\n</workspace-context>\n")
}

/// The general (non-role) workspace summary, when discovery produced one: the text a single
/// non-agent model call and a custom role's session both read. A blank row counts as absent.
pub(crate) async fn stored_general_context(ws: &crate::Workspace) -> Option<String> {
    // Degrade to `None` when the store is uninitialized (early tests) — never panic on a missing
    // global.
    let stored = match crate::workspace::WORKSPACES.get() {
        Some(store) => store.get_general_context(&ws.name).await.ok().flatten(),
        None => None,
    };
    stored.filter(|ctx| !ctx.trim().is_empty())
}

/// Prepend the general workspace context to `messages` as the leading system message: the stored
/// general summary when discovery produced one, else the file-derived builder minus the personal
/// memory (a non-agent call is nobody's Assistant session). No-op when neither source has content.
pub(crate) async fn prepend_general_context(
    messages: &mut Vec<crate::ChatMessage>,
    ws: &crate::Workspace,
) {
    let text = match stored_general_context(ws).await {
        Some(summary) => summary,
        None => build_workspace_context(ws.as_path(), false).await,
    };
    let block = wrap_workspace_context(&text);
    if !block.is_empty() {
        messages.insert(0, crate::ChatMessage::system(&block));
    }
}

/// Format a ticket as a `<current-ticket>` block for injection as a separate system message
/// (after the workspace context, before the user message).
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

/// Whether the nightly tidy-up ask is due: the memory has grown past
/// [`MEMORY_TIDY_TRIGGER_CHARS`]. Independent of the render ceiling — a memory that still
/// reaches the assistant whole is asked about too.
pub(crate) fn memory_tidy_due(memory: &str) -> bool {
    memory.chars().count() > MEMORY_TIDY_TRIGGER_CHARS
}

/// Whether a memory of this text reaches the assistant whole rather than being cut at
/// [`MAX_MEMORY_FILE_CHARS`]. The nightly notice asks the same question, so its claim and the
/// truncation marker rendered in the same turn cannot disagree.
pub(crate) fn memory_renders_whole(memory: &str) -> bool {
    truncation_point(memory.trim(), MAX_MEMORY_FILE_CHARS).is_none()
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

/// Single-pass template substitution: all `{{key}}` patterns are replaced at once from
/// `replacements`, so values are never re-substituted — a value containing a later key appears
/// literally.
///
/// Keys must be word characters (`[a-zA-Z0-9_]`); a key with hyphens or dots stays in the
/// output unexpanded. A key with no replacement is left literal and warns at runtime, so a typo
/// shows up in the log instead of silently corrupting the prompt. Callers pass keys with the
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

    /// Every prompt key the code names as a literal is embedded: `load_prompt` panics on a
    /// missing asset, so a stale key or a deleted file would surface as a runtime panic in the
    /// field. A dynamically built key (the per-addressee tool notes) is not matched here.
    #[test]
    fn every_named_prompt_key_is_embedded() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let key = Regex::new(r#"load_prompt(?:_sections)?\("([^"]+)"\)"#)
            .expect("the prompt-key pattern compiles");
        let mut missing = Vec::new();
        for file in crate::util::test::rs_files_under(&manifest_dir.join("src")) {
            let source = std::fs::read_to_string(&file).expect("read a source file");
            // A comment may quote a key it deliberately does not load.
            for line in source
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
            {
                for capture in key.captures_iter(line) {
                    let asset = &capture[1];
                    if prompt_asset(asset).is_none() {
                        missing.push(format!(
                            "{}: {asset}",
                            crate::util::test::rel_source_path(manifest_dir, &file)
                        ));
                    }
                }
            }
        }
        // A table of asset paths is not a literal `load_prompt` call, so it is checked by name.
        for (_, asset) in crate::agent::role::ASSISTANT_CAPABILITY_ASSETS {
            if prompt_asset(asset).is_none() {
                missing.push(format!("ASSISTANT_CAPABILITY_ASSETS: {asset}"));
            }
        }
        assert!(
            missing.is_empty(),
            "prompt assets named by the code but not embedded: {missing:?}"
        );
    }

    /// One pass over the template with the replacements at hand: a key with no replacement is
    /// left as the literal `{{key}}`, and a template with no placeholders comes back unchanged.
    #[test]
    fn substitute_cases() {
        type Pair = (&'static str, &'static str);
        /// Case name, template, replacements, expected output.
        type Case = (&'static str, &'static str, &'static [Pair], &'static str);

        let cases: &[Case] = &[
            (
                "both keys replaced",
                "Hello {{name}}, your {{item}} is ready.",
                &[("{{name}}", "Alice"), ("{{item}}", "order")],
                "Hello Alice, your order is ready.",
            ),
            (
                "unknown key preserved",
                "Hello {{name}}, here is {{missing}} key.",
                &[("{{name}}", "Alice")],
                "Hello Alice, here is {{missing}} key.",
            ),
            ("empty template", "", &[("{{key}}", "value")], ""),
            ("no replacements", "Hello {{name}}!", &[], "Hello {{name}}!"),
        ];
        for (case, template, replacements, expected) in cases {
            assert_eq!(
                substitute(template, replacements),
                *expected,
                "case '{case}'"
            );
        }
    }

    #[test]
    fn substitute_no_cascade() {
        // A replacement value containing a later key pattern must NOT be re-substituted —
        // the cascade bug from sequential str::replace().
        let result = substitute(
            "First: {{a}}, Second: {{b}}",
            &[("{{a}}", "value-{{b}}"), ("{{b}}", "actual-b")],
        );
        assert_eq!(result, "First: value-{{b}}, Second: actual-b");
    }

    /// The instruction file the workspace chose: `AGENTS.md` when it is there, `CLAUDE.md` only
    /// when `AGENTS.md` is absent altogether, and `README.md` beside either.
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

    /// An `AGENTS.md` that exists is the answer even when it says nothing: an empty one is a
    /// deliberate "nothing to say" and never falls back to `CLAUDE.md`.
    #[tokio::test]
    async fn an_empty_agents_file_suppresses_claude() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(CLAUDE_FILE), "CLAUDE-TEXT").unwrap();
        std::fs::write(dir.path().join(AGENTS_FILE), "  \n\n").unwrap();

        let ctx = build_workspace_context(dir.path(), false).await;
        assert!(ctx.trim().is_empty(), "neither file is rendered: {ctx}");
    }

    /// Nothing but the two project files and the personal memory is read: the other names the
    /// product used to take — five at the folder root and one under `.github/` — and the whole
    /// `.claude/rules/` set are gone.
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

    /// The memory still reaches the account's own Assistant, and still only that one.
    #[tokio::test]
    async fn the_memory_reaches_only_the_owning_assistant() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(MEMORY_FILE), "MEMORY-TEXT").unwrap();

        let own = build_workspace_context(dir.path(), true).await;
        assert!(
            own.contains("--- MEMORY.md ---") && own.contains("MEMORY-TEXT"),
            "the owning Assistant reads its memory: {own}"
        );
        assert!(
            build_workspace_context(dir.path(), false)
                .await
                .trim()
                .is_empty(),
            "no other role reads it"
        );
    }

    /// The memory has a render ceiling of its own: 20,000 characters arrive whole, 20,001 are
    /// cut, and the marker names the ceiling that applied to this file. The count is characters —
    /// a multi-byte file measures the same.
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

    /// Every other workspace file keeps the ordinary ceiling, and its marker names that ceiling
    /// rather than the memory's.
    #[tokio::test]
    async fn other_workspace_files_keep_the_ordinary_ceiling() {
        let dir = tempfile::tempdir().unwrap();
        let readme = dir.path().join("README.md");

        std::fs::write(&readme, "a".repeat(10_000)).unwrap();
        let ctx = build_workspace_context(dir.path(), false).await;
        assert!(
            ctx.contains(&"a".repeat(10_000)),
            "10,000 characters arrive whole"
        );
        assert!(!ctx.contains("truncated at"));

        std::fs::write(&readme, "a".repeat(10_001)).unwrap();
        let ctx = build_workspace_context(dir.path(), false).await;
        assert!(
            ctx.contains("truncated at 10000 chars"),
            "the marker names the ordinary ceiling: {ctx}"
        );
    }

    /// The nightly trigger is its own number, and it sits inside the band where the memory still
    /// renders whole: exactly 10,000 characters do not ask, 10,001 do.
    #[test]
    fn the_tidy_trigger_is_its_own_number() {
        assert!(!memory_tidy_due(&"a".repeat(10_000)));
        assert!(memory_tidy_due(&"a".repeat(10_001)));
        assert!(memory_tidy_due(&"a".repeat(15_000)));
        assert!(
            MEMORY_TIDY_TRIGGER_CHARS < MAX_MEMORY_FILE_CHARS,
            "the trigger sits below the memory ceiling"
        );
        assert!(
            memory_renders_whole(&"a".repeat(15_000)),
            "the nudge arrives while the memory still renders whole"
        );
    }
}
