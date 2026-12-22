//! The `edit` tool: everything that writes — plain text and documents — within the caller's path
//! access.
//!
//! Fourteen actions. `create` and `replace` write plain text, and `create` produces a document when
//! the target names one. The rest are the document actions (`fill_template`, the three Office
//! editors and every PDF operation), whose structural vocabulary — runs, cells, sheets, slides,
//! pages, ranges and the output name — stays their own; the PDF actions also take `metadata`.
//!
//! One replacement vocabulary everywhere a string is found: `old_string`/`new_string` with a single
//! `multiple` flag. A replacement must match exactly once unless `multiple` is set; any other count
//! refuses instead of replacing everything. Text counts the spans it splices; a document counts
//! what the writing side produced by probing the same edit into a scratch copy, so neither is a
//! guess over extracted text. Where a document's count cannot be established the call refuses.
//!
//! `create` never overwrites: an existing text file is refused, and a produced document gets a
//! suffix. `replace` edits its target in place. A document action produces a new file and never
//! touches its input.

use super::document::{ACTIONS as DOCUMENT_ACTIONS, DocumentTool};
use super::path::PathAccess;
use crate::tools::ToolAnswer;
use crate::{Tool, Workspace};
use anyhow::Result;
use async_trait::async_trait;
use serde_json::{Value, json};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

/// The document actions with `replace` beside `create`.
const fn edit_actions() -> [&'static str; DOCUMENT_ACTIONS.len() + 1] {
    let document = DOCUMENT_ACTIONS;
    let mut actions = [""; DOCUMENT_ACTIONS.len() + 1];
    actions[0] = document[0];
    actions[1] = "replace";
    let mut i = 1;
    while i < document.len() {
        actions[i + 1] = document[i];
        i += 1;
    }
    actions
}

/// The fourteen actions, in the schema's order.
pub(crate) const ACTIONS: [&str; DOCUMENT_ACTIONS.len() + 1] = edit_actions();

/// The one marker a probe writes so the count comes from the produced file, never from a reading of
/// the input.
const PROBE_MARKER: &str = "MAHBOTPROBE";

/// Edit a file by replacing a string match with new content, or produce a document.
pub struct EditTool {
    access: PathAccess,
    /// A synthetic workspace bound at construction (the Manager's plans folder), overriding the
    /// call's workspace.
    bound: Option<Workspace>,
}

impl EditTool {
    #[must_use]
    pub(crate) const fn new(access: PathAccess) -> Self {
        Self {
            access,
            bound: None,
        }
    }

    #[must_use]
    pub(crate) fn bound(mut self, ws: Workspace) -> Self {
        self.bound = Some(ws);
        self
    }

    #[must_use]
    pub fn confined() -> Self {
        Self::new(PathAccess::Workspace)
    }

    fn document(&self) -> DocumentTool {
        DocumentTool::new(self.access)
    }
}

/// Extensions that name a document the engine cannot produce: a `create` at one of them refuses
/// rather than handing back a plain-text file under a document's name.
const FOREIGN_DOCUMENT_EXTENSIONS: &[&str] = &[
    "doc", "docm", "dot", "dotm", "dotx", "xls", "xlsm", "xlt", "xltx", "ppt", "pptm", "pot",
    "potx",
];

/// Whether a path names a document the engine produces.
fn document_extension(path: &str) -> Option<&'static str> {
    let extension = Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())?
        .to_ascii_lowercase();
    ["docx", "xlsx", "pptx", "pdf"]
        .into_iter()
        .find(|known| *known == extension)
}

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "edit"
    }

    /// Advertises the `[FILE:…]` marker kind: a produced document must name it to be delivered.
    fn media_marker(&self) -> Option<&'static str> {
        Some(super::document::FILE_MARKER)
    }

    /// A reply can carry many markers (`pdf_split` lists one per range): never truncated.
    fn preserve_full_output(&self) -> bool {
        true
    }

    /// The shared prompt skeleton with this write's path policy in, so the two cannot drift.
    fn description(&self) -> String {
        let path_policy = crate::prompt::load_prompt(match self.access {
            PathAccess::Unrestricted => "tool/edit_paths_admin.md",
            PathAccess::Plans => "tool/edit_paths_plans.md",
            PathAccess::Workspace | PathAccess::Allowlisted => "tool/edit_paths_workspace.md",
        });
        let input_location = self.document().input_location();
        let input_mb = super::document::megabytes(crate::util::FILE_MAX_BYTES).to_string();
        crate::tools::tool_reference::standing(
            self.name(),
            &crate::prompt::substitute(
                &crate::prompt::load_prompt("tool/edit.md"),
                &[
                    ("{{path_policy}}", &path_policy),
                    ("{{input_location}}", input_location),
                    ("{{input_mb}}", &input_mb),
                ],
            ),
        )
    }

    fn parameters_schema(&self) -> Value {
        let mut schema = DocumentTool::parameters_schema();
        let replacement = json!({
            "old_string": {
                "type": "string",
                "description": "The text to find; it must match exactly once unless `multiple` is set."
            },
            "new_string": {
                "type": "string",
                "description": "The replacement text; empty deletes."
            },
            "multiple": {
                "type": "boolean",
                "description": "Replace every occurrence (default: false).",
                "default": false
            }
        });
        if let Some(properties) = schema["properties"].as_object_mut() {
            properties.insert("path".to_string(), json!({
                "type": "string",
                "description": "The input to work on, or the file to create — a bare name lands in the documents folder."
            }));
            // `create` reads this one field for both faces: a string is a text file's whole
            // content, an array is a document's blocks. `path`'s extension says which.
            properties.insert("content".to_string(), json!({
                "type": ["string", "array"],
                "description": "(create) A text file's whole content as a string, or a document's blocks as an array."
            }));
            // The output name belongs to the document actions; `create` names its file by `path`.
            if let Some(file_name) = properties.get_mut("file_name") {
                *file_name = json!({
                    "type": "string",
                    "description": "(document actions) The name of the produced file; `create` takes its name from `path`."
                });
            }
        }
        if let Some(entries) = schema["properties"]["action"]["oneOf"].as_array_mut() {
            for entry in entries.iter_mut() {
                let Some(properties) = entry["properties"].as_object_mut() else {
                    continue;
                };
                if let Some(create) = properties.get_mut("create") {
                    create["properties"]["path"] = json!({
                        "type": "string",
                        "description": "The file to write: a text file, or the document to produce — a path, or a bare name under the documents folder; a name already taken gets a suffix."
                    });
                    // The action's own `content` is the document blocks; a text file's content is
                    // the same field as a string, so both spellings are expressible here.
                    let blocks = create["properties"]["content"].clone();
                    create["properties"]["content"] = json!({
                        "oneOf": [
                            {
                                "type": "string",
                                "description": "A text file's whole content."
                            },
                            blocks
                        ],
                        "description": "A text file's whole content as a string, or a document's blocks as an array."
                    });
                    // The target's own extension says which family is written, so a `format`
                    // argument could only contradict the path it was given.
                    if let Some(fields) = create["properties"].as_object_mut() {
                        fields.remove("format");
                    }
                    create["required"] = json!(["path"]);
                    create["description"] = json!(
                        "Write a new file at `path`: a text file with `content` as a string, or a docx/pptx/pdf document from `content` blocks, or an xlsx workbook from `sheets` — the path's extension says which."
                    );
                }
                if (properties.contains_key("docx_edit") || properties.contains_key("pptx_edit"))
                    && let Some(replacement) = replacement.as_object()
                    && let Some(edit) = properties.iter_mut().find_map(|(name, value)| {
                        matches!(name.as_str(), "docx_edit" | "pptx_edit").then_some(value)
                    })
                    && let Some(fields) = edit["properties"].as_object_mut()
                {
                    fields.extend(replacement.clone());
                }
                // A top-level replacement on a deck names its slide; on a document it need not.
                if let Some(edit) = properties.get_mut("pptx_edit")
                    && let Some(fields) = edit["properties"].as_object_mut()
                {
                    fields.insert(
                        "slide".to_string(),
                        json!({
                            "type": "integer",
                            "description": "The slide the replacement is on, 1-based."
                        }),
                    );
                }
            }
            entries.push(super::action_entry_schema(
                "replace",
                "Edit a text file in place, replacing a string that matches exactly once unless `multiple` is set.",
                &["path", "old_string", "new_string"],
                &json!({
                    "path": {"type": "string", "description": "The text file to edit in place."},
                    "old_string": {"type": "string", "description": "The text to find; exactly once unless `multiple` is set."},
                    "new_string": {"type": "string", "description": "The replacement text; empty deletes."},
                    "multiple": {"type": "boolean", "default": false, "description": "Replace every occurrence."}
                }),
            ));
        }
        schema["properties"]["action"]["description"] = json!(
            "`create` writes a text file or produces a document; `replace` edits a text file in place; every other action is a document operation."
        );
        schema
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> Result<String> {
        Ok(self.execute_answer(ws, args).await?.text)
    }

    async fn execute_answer(&self, ws: &Workspace, args: Value) -> Result<ToolAnswer> {
        let ws = self.bound.as_ref().unwrap_or(ws);
        if self.access == PathAccess::Plans {
            crate::plans::ensure_bound(ws).await?;
        }
        // The schema advertises `oneOf` entries keyed by action, so the nested spelling must reach
        // the dispatch as the flat call every action reads.
        let args = super::flatten_action(&args)?;
        let action = super::get_str(&args, "action")?.trim().to_string();
        match action.as_str() {
            "create" => self.create(ws, &args).await,
            "replace" => self.replace(ws, &args).await,
            other if DOCUMENT_ACTIONS.contains(&other) => self.document_action(ws, &args).await,
            other => Err(super::refuse_choice("action", other, &ACTIONS)),
        }
    }
}

impl EditTool {
    /// `create` — a text file at the given path, or a document at the given path (or under the
    /// documents folder when only a name is given). Never overwrites.
    async fn create(&self, ws: &Workspace, args: &Value) -> Result<ToolAnswer> {
        let path = super::get_str(args, "path")?.trim();
        anyhow::ensure!(
            !path.is_empty(),
            "usage: `path` must name the file to create"
        );
        // The target's own name is what is created, so an output name stated beside it could only
        // be discarded.
        anyhow::ensure!(
            super::get_opt_str(args, "file_name").is_none_or(|name| name.trim().is_empty()),
            "usage: `create` takes its name from `path` — `file_name` belongs to the document \
             actions"
        );
        let Some(extension) = document_extension(path) else {
            if FOREIGN_DOCUMENT_EXTENSIONS.iter().any(|foreign| {
                Path::new(path)
                    .extension()
                    .is_some_and(|extension| extension.eq_ignore_ascii_case(foreign))
            }) {
                anyhow::bail!(
                    "usage: `{path}` names a document this product cannot produce — name a \
                     .docx, .xlsx, .pptx or .pdf, or a text file with its own extension"
                );
            }
            let content = super::get_opt_str(args, "content").ok_or_else(|| {
                anyhow::anyhow!("usage: `create` needs `content` for a text file")
            })?;
            return Ok(ToolAnswer::done(
                self.execute_write(ws, path, content).await?,
            ));
        };
        // A document: the produced name is the target's stem, and its directory the target's own
        // (or the tool's documents folder for a bare name).
        let target = Path::new(path);
        let stem = target
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("document");
        let mut call = args.clone();
        let object = call
            .as_object_mut()
            .ok_or_else(|| anyhow::anyhow!("usage: the call must be an object"))?;
        object.insert("file_name".to_string(), json!(stem));
        // The target's own extension decides the format and the produced name; a `format` the call
        // still carries would silently rename what it asked for.
        object.insert("format".to_string(), json!(extension));
        object.remove("path");
        // A bare name lands in the documents folder; a path names its own directory, resolved
        // under the caller's access and created when it is not there yet.
        let output = if target
            .parent()
            .is_some_and(|parent| !parent.as_os_str().is_empty())
        {
            let resolved =
                super::path::resolve_write_target(ws.as_path(), path, true, self.access).await?;
            resolved.parent().map_or_else(
                || super::output_directory(ws, super::GENERATED_DIR),
                std::path::Path::to_path_buf,
            )
        } else {
            super::output_directory(ws, super::GENERATED_DIR)
        };
        tokio::fs::create_dir_all(&output)
            .await
            .map_err(|e| anyhow::anyhow!("io: cannot create {}: {e}", output.display()))?;
        crate::agent::CURRENT_TOOL_OUTPUT_DIR
            .scope(Some(output), async {
                self.document().execute_answer(ws, call).await
            })
            .await
    }

    /// `replace` — a text file edited in place.
    async fn replace(&self, ws: &Workspace, args: &Value) -> Result<ToolAnswer> {
        let path = super::get_str(args, "path")?;
        let old = super::get_str(args, "old_string")?;
        let new = super::get_str(args, "new_string")?;
        let multiple = super::get_bool(args, "multiple", false)?;
        Ok(ToolAnswer::done(
            self.execute_edit(ws, path, old, new, multiple).await?,
        ))
    }

    /// A document action, with the one replacement vocabulary normalized into the engine's own
    /// `edits` and the exact-one rule enforced from a probe write.
    async fn document_action(&self, ws: &Workspace, args: &Value) -> Result<ToolAnswer> {
        let action = super::get_str(args, "action")?.to_string();
        let mut call = args.clone();
        if matches!(action.as_str(), "docx_edit" | "pptx_edit") {
            self.normalize_replacement(ws, &action, args, &mut call)
                .await?;
        }
        self.document().execute_answer(ws, call).await
    }

    /// Move the tool's one replacement vocabulary into the engine's `edits`, and hold every edit
    /// that changes text to the exact-one rule — in order, against the state the engine will see,
    /// so an edit is counted after the ones before it have been applied.
    #[expect(clippy::too_many_lines)] // the vocabulary, the exact-one rule and the probe writes meet here
    async fn normalize_replacement(
        &self,
        ws: &Workspace,
        action: &str,
        args: &Value,
        call: &mut Value,
    ) -> Result<()> {
        let mut edits: Vec<(Value, bool)> = call
            .get("edits")
            .and_then(Value::as_array)
            .map(|entries| {
                entries
                    .iter()
                    .map(|edit| {
                        let multiple = edit
                            .get("multiple")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        (edit.clone(), multiple)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if let Some(old) = super::get_opt_str(args, "old_string").filter(|old| !old.is_empty()) {
            let new = super::get_opt_str(args, "new_string").unwrap_or_default();
            // `multiple` is the same one vocabulary as the strings: it decides whether the find
            // must be unique, and never enters the engine's edit.
            let multiple = super::get_opt_bool(args, "multiple")?.unwrap_or(false);
            let mut edit = json!({
                "op": "replace_text",
                "find": old,
                "replace": new,
            });
            if let Some(slide) = super::get_opt_u64(args, "slide")? {
                edit["slide"] = json!(slide);
            }
            edits.push((edit, multiple));
        }
        if edits.is_empty() {
            return Ok(());
        }
        // Every count is taken from, and every edit applied to, a scratch copy of the input: the
        // engine applies the list sequentially, so a later count must see the earlier edits.
        let input = super::path::resolve_read_target(
            ws.as_path(),
            super::get_str(args, "path")?,
            self.access,
        )
        .await?;
        let scratch = tempfile::tempdir()
            .map_err(|e| anyhow::anyhow!("io: cannot create a scratch folder: {e}"))?;
        let mut state = input;
        let last = edits.len() - 1;
        for (index, (edit, multiple)) in edits.iter_mut().enumerate() {
            if let Some(op) = edit.get("op").and_then(Value::as_str).map(str::to_string)
                && super::document::edit_takes_find(action, &op)
            {
                let replaces = matches!(op.as_str(), "replace_text" | "replace_notes");
                let old = edit
                    .get("old_string")
                    .or_else(|| edit.get("find"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .filter(|old| !old.is_empty())
                    .ok_or_else(|| {
                        anyhow::anyhow!("usage: `{op}` needs `old_string`, the text to find")
                    })?;
                anyhow::ensure!(
                    replaces || edit.get("new_string").is_none(),
                    "usage: `{op}` does not replace the text it finds, so it takes no `new_string`"
                );
                let new = edit
                    .get("new_string")
                    .or_else(|| edit.get("replace"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if !*multiple && super::document::edit_finds_each_occurrence(&op) {
                    let count = Self::count_replacements(
                        &state,
                        scratch.path(),
                        action,
                        &op,
                        &old,
                        edit.get("slide").cloned(),
                    )
                    .await?;
                    anyhow::ensure!(
                        count == 1,
                        "`old_string` matches {count} times; it must match exactly once (or pass \
                         `multiple` to change every occurrence)"
                    );
                }
                edit["find"] = json!(old);
                if replaces {
                    edit["replace"] = json!(new);
                }
                if let Some(object) = edit.as_object_mut() {
                    for key in ["old_string", "new_string", "multiple"] {
                        object.remove(key);
                    }
                }
            }
            // What this edit leaves is the next one's input.
            if index < last {
                state = Self::run_edit(&state, scratch.path(), action, edit).await?;
            }
        }
        call["edits"] = Value::Array(edits.into_iter().map(|(edit, _)| edit).collect());
        // The engine's own contract refuses an argument an action does not declare, so the
        // replacement vocabulary is this tool's alone and leaves the call here.
        if let Some(object) = call.as_object_mut() {
            for key in ["old_string", "new_string", "multiple", "slide"] {
                object.remove(key);
            }
        }
        Ok(())
    }

    /// How many times the writing side replaces `old_string`: the counting op is run into a scratch
    /// copy with a unique marker, and the marker is counted in the file that run produced.
    async fn count_replacements(
        input: &std::path::Path,
        scratch: &std::path::Path,
        action: &str,
        op: &str,
        old_string: &str,
        slide: Option<Value>,
    ) -> Result<usize> {
        let marker = format!("{PROBE_MARKER}{}", rand::random::<u64>());
        let mut edit = json!({
            "op": super::document::edit_counting_op(op),
            "find": old_string,
            "replace": marker,
        });
        if let Some(slide) = slide {
            edit["slide"] = slide;
        }
        let produced = Self::run_edit(input, scratch, action, &edit).await?;
        tokio::task::spawn_blocking(move || count_in_parts(&produced, &marker))
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "cannot establish how many times old_string occurs — the counting pass failed"
                )
            })?
    }

    /// Run one edit into the scratch folder, returning the file it produced.
    async fn run_edit(
        input: &std::path::Path,
        scratch: &std::path::Path,
        action: &str,
        edit: &Value,
    ) -> Result<std::path::PathBuf> {
        let request = document_engine::operation::Request {
            operation: action.to_string(),
            values: serde_json::Map::from_iter([
                ("input".to_string(), json!(input.to_string_lossy())),
                ("edits".to_string(), json!([edit])),
            ]),
            destination: document_engine::operation::Destination {
                directory: scratch.to_path_buf(),
                base_name: format!("probe-{}", rand::random::<u64>()),
            },
        };
        let outcome =
            tokio::task::spawn_blocking(move || document_engine::operation::execute(&request))
                .await
                .map_err(|_| anyhow::anyhow!("the document engine failed on the scratch copy"))?;
        if let Some(failure) = outcome.failure {
            anyhow::bail!(
                "{}{}",
                if failure.is_usage() { "usage: " } else { "" },
                failure.reason
            );
        }
        outcome.outputs.into_iter().next().ok_or_else(|| {
            anyhow::anyhow!(
                "cannot establish how many times old_string occurs — the writing side produced \
                 nothing to count"
            )
        })
    }
}

/// How many times `marker` appears in the produced document's own parts: what the writer wrote,
/// never a reading of the text, which can show fewer copies than the file holds. A file that is not
/// a package of XML parts has no count, and the call refuses.
fn count_in_parts(produced: &std::path::Path, marker: &str) -> Result<usize> {
    let file = std::fs::File::open(produced)
        .map_err(|e| anyhow::anyhow!("cannot establish how many times old_string occurs: {e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| {
        anyhow::anyhow!(
            "cannot establish how many times old_string occurs — the produced file could not be \
             read back: {e}"
        )
    })?;
    let mut count = 0;
    for index in 0..archive.len() {
        let mut part = archive.by_index(index).map_err(|e| {
            anyhow::anyhow!("cannot establish how many times old_string occurs: {e}")
        })?;
        let name = part.name().unwrap_or_default().to_string();
        let is_xml = std::path::Path::new(&name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("xml"));
        if !is_xml {
            continue;
        }
        let mut text = String::new();
        std::io::Read::read_to_string(&mut part, &mut text).map_err(|e| {
            anyhow::anyhow!("cannot establish how many times old_string occurs: {e}")
        })?;
        count += text.matches(marker).count();
    }
    Ok(count)
}

/// Build the canonical `not-found` tool error for a failed `old_string` match; `detail` carries the
/// optional variant clause.
fn not_found_error(path: &str, detail: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "not-found: cannot edit {path}: old_string not found in file{detail} \
         — hint: re-read the file and copy old_string exactly from its current contents"
    )
}

impl EditTool {
    async fn execute_write(&self, ws: &Workspace, path: &str, new_string: &str) -> Result<String> {
        let resolved_target =
            super::path::resolve_write_target(ws.as_path(), path, true, self.access).await?;

        if tokio::fs::try_exists(&resolved_target)
            .await
            .map_err(|e| anyhow::anyhow!("Cannot verify whether {path} exists: {e}"))?
        {
            anyhow::bail!(
                "File already exists: {path}. Use `old_string` to edit it instead of overwriting."
            );
        }

        tokio::fs::write(&resolved_target, new_string)
            .await
            .map_err(|e| anyhow::anyhow!("io: cannot write {path}: failed to write file: {e} — hint: check that the parent directory exists and is writable"))?;
        update_search_index_after_write(ws, &resolved_target);
        Ok(format!("Written {} bytes to {path}", new_string.len()))
    }

    async fn execute_edit(
        &self,
        ws: &Workspace,
        path: &str,
        old_string: &str,
        new_string: &str,
        multiple: bool,
    ) -> Result<String> {
        // No-op guard: reject edits where old and new are identical, by raw bytes, before touching
        // the file. A whitespace-normalization edit whose bytes do differ is wrongly rejected here,
        // but letting literal no-ops pass as "replaced 1 occurrence" is worse. An edit that only
        // turns out to be a no-op once a match is found is caught below, after the splice.
        if old_string == new_string {
            anyhow::bail!("old_string equals new_string — no change needed");
        }

        let resolved_target =
            super::path::resolve_write_target(ws.as_path(), path, false, self.access).await?;

        let use_ws_matching = is_ws_insensitive_extension(path);

        match tokio::fs::metadata(&resolved_target).await {
            Ok(meta) => {
                super::check_size_within(&meta, super::MAX_FILE_SIZE_BYTES, "File too large")?;
            }
            Err(e) => anyhow::bail!("Cannot access file {path}: {e}"),
        }

        let content = match tokio::fs::read_to_string(&resolved_target).await {
            Ok(c) => c,
            Err(e) => {
                anyhow::bail!(
                    "io: cannot edit {path}: failed to read file: {e} — hint: verify the file exists and contains valid UTF-8 text"
                );
            }
        };

        let plan = plan_edits(
            path,
            &content,
            old_string,
            new_string,
            multiple,
            use_ws_matching,
        )?;
        let edits = &plan.edits;

        let mut new_content = String::with_capacity(content.len());
        let mut cursor = 0;
        for edit in edits {
            new_content.push_str(&content[cursor..edit.span.start]);
            new_content.push_str(&edit.replacement);
            cursor = edit.span.end;
        }
        new_content.push_str(&content[cursor..]);

        if new_content == content && !plan.whitespace_fallback {
            anyhow::bail!(
                "old_string equals new_string once line endings are accounted for — no change needed"
            );
        }

        tokio::fs::write(&resolved_target, &new_content)
            .await
            .map_err(|e| anyhow::anyhow!("io: cannot edit {path}: failed to write file: {e} — hint: check disk space and file permissions"))?;
        update_search_index_after_write(ws, &resolved_target);
        Ok(format!(
            "Edited {path}: replaced {} occurrence{} ({} bytes)",
            edits.len(),
            if edits.len() == 1 { "" } else { "s" },
            new_content.len()
        ))
    }
}

/// One planned replacement: the byte span of a match in the raw content, and the text to write
/// there, its endings already adapted to the file.
struct Edit {
    span: std::ops::Range<usize>,
    replacement: String,
}

impl Edit {
    /// Plan a replacement of `span` by `new_string`: the text takes the ending of the line the span
    /// starts on, else the file's prevailing ending, else the one it was spelled with.
    fn new(
        content: &str,
        span: std::ops::Range<usize>,
        new_string: &str,
        prevailing: Option<LineEnding>,
    ) -> Self {
        let replacement = match local_ending(content, span.start).or(prevailing) {
            Some(ending) => {
                let adapted = ending.apply(new_string);
                // A lone `\r` — content, not an ending — can sit right before the span, the real
                // endings kept whole by `resolve`. It already supplies the carriage return of the
                // break the written text opens with, so that break must not bring its own.
                if adapted.starts_with("\r\n") && content[..span.start].ends_with('\r') {
                    adapted[1..].to_string()
                } else {
                    adapted
                }
            }
            None => new_string.to_string(),
        };
        Self { span, replacement }
    }
}

struct Plan {
    edits: Vec<Edit>,
    /// Set when the match came from the whitespace-tolerant fallback: its span can over-extend and
    /// already hold the written text, so an identical splice there is not a line-ending no-op.
    whitespace_fallback: bool,
}

/// Plan the replacements for an edit: an exact match, then one differing in line endings only (for
/// every file type), then the whitespace-tolerant fallback, restricted to the code types that have
/// it and to single mode. `multiple` replaces every match; otherwise a count other than one is an
/// error — not found, or ambiguous.
fn plan_edits(
    path: &str,
    content: &str,
    old_string: &str,
    new_string: &str,
    multiple: bool,
    use_ws_matching: bool,
) -> Result<Plan> {
    let exact = exact_spans(content, old_string);
    if !exact.is_empty() {
        return Ok(Plan {
            edits: resolve(exact, content, new_string, multiple)?,
            whitespace_fallback: false,
        });
    }

    let by_ending = line_ending_spans(content, old_string);
    if !by_ending.is_empty() {
        return Ok(Plan {
            edits: resolve(by_ending, content, new_string, multiple)?,
            whitespace_fallback: false,
        });
    }

    if !multiple && use_ws_matching {
        return match find_ws_insensitive(content, old_string)? {
            Some(span) => Ok(Plan {
                edits: resolve(vec![span], content, new_string, multiple)?,
                whitespace_fallback: true,
            }),
            None => Err(not_found_error(
                path,
                " (whitespace-insensitive matching tried)",
            )),
        };
    }

    if multiple {
        if use_ws_matching && find_ws_insensitive(content, old_string).is_ok_and(|s| s.is_some()) {
            return Err(not_found_error(
                path,
                " (whitespace differs; try without multiple=true)",
            ));
        }
        return Err(not_found_error(path, " (multiple=true mode)"));
    }
    Err(not_found_error(
        path,
        " (exact match required apart from line endings)",
    ))
}

fn resolve(
    spans: Vec<std::ops::Range<usize>>,
    content: &str,
    new_string: &str,
    multiple: bool,
) -> Result<Vec<Edit>> {
    let spans = if multiple {
        spans
    } else {
        match spans.as_slice() {
            [span] => vec![span.clone()],
            spans => anyhow::bail!(
                "old_string matches {} times; must match exactly once (or pass multiple=true to replace all)",
                spans.len()
            ),
        }
    };

    // A span starting on the `\n` of a `\r\n` covers the break the caller's text spells, so the
    // pair's `\r` belongs to it too; widening the start over it keeps the pair from splitting into
    // a stray carriage return. The previous span's end bounds the widening.
    let mut previous_end = 0;
    let spans: Vec<_> = spans
        .into_iter()
        .map(|span| {
            let widened = span.start > previous_end
                && content[..span.start].ends_with('\r')
                && content[span.start..].starts_with('\n');
            previous_end = span.end;
            let start = if widened { span.start - 1 } else { span.start };
            start..span.end
        })
        .collect();

    let prevailing = prevailing_ending(content);
    Ok(spans
        .into_iter()
        .map(|span| Edit::new(content, span, new_string, prevailing))
        .collect())
}

fn exact_spans(content: &str, old_string: &str) -> Vec<std::ops::Range<usize>> {
    content
        .match_indices(old_string)
        .map(|(start, matched)| start..start + matched.len())
        .collect()
}

/// Byte spans of `old_string` when line endings are its only difference: both sides are reduced to
/// `\n` first, so an anchor that omits the carriage returns matches the file's `\r\n` bytes and one
/// spelled with them matches content that has none. A lone `\r` is content on both sides. Matches
/// do not overlap, as in an exact search.
fn line_ending_spans(content: &str, old_string: &str) -> Vec<std::ops::Range<usize>> {
    if !content.contains("\r\n") && !old_string.contains("\r\n") {
        return Vec::new();
    }
    let view = LfView::new(content);
    let needle = LfView::new(old_string).text;
    view.text
        .match_indices(&needle)
        .map(|(start, matched)| view.raw_span(start, start + matched.len()))
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum LineEnding {
    Lf,
    CrLf,
}

impl LineEnding {
    fn apply(self, text: &str) -> String {
        let lf_only = text.replace("\r\n", "\n");
        match self {
            Self::Lf => lf_only,
            Self::CrLf => lf_only.replace('\n', "\r\n"),
        }
    }
}

fn ending_of(content: &str, newline: usize) -> LineEnding {
    if newline > 0 && content.as_bytes()[newline - 1] == b'\r' {
        LineEnding::CrLf
    } else {
        LineEnding::Lf
    }
}

/// The ending of the line that `at` lies on: that of the file's first `\n` at or after `at`. `None`
/// over a final line the file left unterminated.
fn local_ending(content: &str, at: usize) -> Option<LineEnding> {
    content[at..]
        .find('\n')
        .map(|offset| ending_of(content, at + offset))
}

/// The ending most of the file's lines use; a tie goes to the first one seen.
fn prevailing_ending(content: &str) -> Option<LineEnding> {
    let bytes = content.as_bytes();
    let (mut crlf, mut lf) = (0usize, 0usize);
    let mut first = None;
    for (i, byte) in bytes.iter().enumerate() {
        if *byte != b'\n' {
            continue;
        }
        let ending = ending_of(content, i);
        first.get_or_insert(ending);
        match ending {
            LineEnding::CrLf => crlf += 1,
            LineEnding::Lf => lf += 1,
        }
    }
    match crlf.cmp(&lf) {
        std::cmp::Ordering::Greater => Some(LineEnding::CrLf),
        std::cmp::Ordering::Less => Some(LineEnding::Lf),
        std::cmp::Ordering::Equal => first,
    }
}

/// The content with `\r\n` reduced to `\n` (a lone `\r` survives), plus the offsets where the
/// carriage returns sat, so a match maps back onto the raw content.
struct LfView {
    text: String,
    removed_cr: Vec<usize>,
}

impl LfView {
    fn new(content: &str) -> Self {
        let mut text = String::with_capacity(content.len());
        let mut removed_cr = Vec::new();
        let mut chars = content.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                removed_cr.push(text.len());
                continue;
            }
            text.push(ch);
        }
        Self { text, removed_cr }
    }

    /// The raw span of a match at `[start, end)` in [`LfView::text`]: one starting at, or covering,
    /// the `\n` of a `\r\n` maps onto the whole ending, so a replacement never splits a pair.
    fn raw_span(&self, start: usize, end: usize) -> std::ops::Range<usize> {
        let removed_before = |at: usize| self.removed_cr.partition_point(|&cr| cr < at);
        start + removed_before(start)..end + removed_before(end)
    }
}

/// Synchronously update the search engine's file index after a write, mirroring the background
/// watcher without its latency (fsevents/inotify may take hundreds of milliseconds), so an agent
/// that searches right after an edit does not read stale results. A workspace with no initialised
/// search engine, or an index at capacity, is logged and not failed: the watcher's full rescan
/// follows.
fn update_search_index_after_write(ws: &Workspace, file_path: &std::path::Path) {
    // The index maps the workspace tree, so a write outside it — the admin Assistant's — cannot be
    // held. The edited path arrives with its parent canonicalized, so the root is compared in that
    // form: kept as configured (`/tmp/…` beside `/private/tmp/…`, the sandbox `HOME`) it would read
    // every in-workspace write as an outside one.
    let ws_root =
        std::fs::canonicalize(ws.as_path()).unwrap_or_else(|_| ws.as_path().to_path_buf());
    if !crate::util::is_within(file_path, &ws_root) {
        return;
    }
    let Some(entry) = crate::workspace_index::get_engine_by_name(&ws.name) else {
        return;
    };

    // parking_lot's RwLock is non-poisoning, so write() cannot fail. Held for microseconds; the
    // stat and binary-detection read inside are acceptable.
    if let Ok(mut guard) = entry.picker.write()
        && let Some(ref mut picker) = *guard
        && picker.handle_create_or_modify(file_path).is_none()
    {
        tracing::warn!(
            workspace = ws.name,
            path = %file_path.display(),
            "Search index capacity exhausted after file write — \
             background rescan needed"
        );
    }
}

const WS_INSENSITIVE_EXTENSIONS: &[&str] = &[
    "rs", "js", "jsx", "ts", "tsx", "c", "h", "cpp", "hpp", "cc", "cxx", "java", "kt", "kts", "go",
    "swift", "dart", "cs", "zig", "scala",
];

fn is_ws_insensitive_extension(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    WS_INSENSITIVE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

#[derive(Debug, Clone)]
struct Segment {
    norm_range: std::ops::Range<usize>,
    orig_range: std::ops::Range<usize>,
}

/// Collapse consecutive ASCII whitespace outside string literals to single spaces, returning the
/// normalized string and the segments mapping it back to the original.
fn normalize_ws(s: &str) -> (String, Vec<Segment>) {
    let mut normalized = String::new();
    let mut segments = Vec::new();
    let mut chars = s.char_indices().peekable();

    while let Some((i, ch)) = chars.next() {
        let norm_start = normalized.len();
        let orig_start = i;
        let mut orig_end = i;

        match ch {
            '"' | '\'' | '`' => {
                normalized.push(ch);
                while let Some((j, next_ch)) = chars.next() {
                    normalized.push(next_ch);
                    orig_end = j.saturating_add(next_ch.len_utf8());
                    if next_ch == '\\' {
                        if let Some((k, esc_ch)) = chars.next() {
                            normalized.push(esc_ch);
                            orig_end = k.saturating_add(esc_ch.len_utf8());
                        }
                    } else if next_ch == ch {
                        break;
                    }
                }
            }
            _ if ch.is_ascii_whitespace() => {
                orig_end = i.saturating_add(ch.len_utf8());
                normalized.push(' ');
                while let Some(&(j, next_ch)) = chars.peek() {
                    if next_ch.is_ascii_whitespace() {
                        chars.next();
                        orig_end = j.saturating_add(next_ch.len_utf8());
                    } else {
                        break;
                    }
                }
            }
            _ => {
                normalized.push(ch);
                orig_end = i.saturating_add(ch.len_utf8());
                while let Some(&(j, next_ch)) = chars.peek() {
                    if next_ch.is_ascii_whitespace()
                        || next_ch == '"'
                        || next_ch == '\''
                        || next_ch == '`'
                    {
                        break;
                    }
                    normalized.push(next_ch);
                    chars.next();
                    orig_end = j.saturating_add(next_ch.len_utf8());
                }
            }
        }

        let norm_end = normalized.len();
        if norm_end > norm_start {
            segments.push(Segment {
                norm_range: norm_start..norm_end,
                orig_range: orig_start..orig_end,
            });
        }
    }

    (normalized, segments)
}

fn segment_at(pos: usize, segments: &[Segment]) -> Result<&Segment> {
    segments
        .iter()
        .find(|seg| pos < seg.norm_range.end && pos >= seg.norm_range.start)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "segment_at: position {pos} not found in {len} segments",
                len = segments.len()
            )
        })
}

/// Map a span of normalized byte positions back to original ones. Collapsing a whitespace run is
/// lossy, so a position inside one maps to the run's boundary — its start for `norm_start`, its end
/// for `norm_end` — and the result may cover more than necessary. Replacing a little too much is
/// safer than too little: a consumer must expect a superset when whitespace was normalized.
fn map_norm_span(
    norm_start: usize,
    norm_end: usize,
    segments: &[Segment],
) -> Result<std::ops::Range<usize>> {
    let seg = segment_at(norm_start, segments)?;
    let orig_start = if seg.orig_range.len() == seg.norm_range.len() {
        seg.orig_range
            .start
            .saturating_add(norm_start.saturating_sub(seg.norm_range.start))
    } else {
        seg.orig_range.start
    };

    let end_seg = segment_at(norm_end.saturating_sub(1), segments)?;
    let orig_end = if end_seg.orig_range.len() == end_seg.norm_range.len() {
        end_seg
            .orig_range
            .start
            .saturating_add(norm_end.saturating_sub(end_seg.norm_range.start))
    } else {
        end_seg.orig_range.end
    };

    Ok(orig_start..orig_end)
}

/// Find `old_string` in `content` with consecutive whitespace outside string literals collapsed to
/// single spaces: both sides are normalized once, then a second normalized occurrence counts as
/// ambiguous.
///
/// - `Ok(Some(range))` — a single unambiguous match.
/// - `Ok(None)` — not found after normalization.
/// - `Err(..)` — ambiguous, or a normalization bug in `map_norm_span`.
fn find_ws_insensitive(content: &str, old_string: &str) -> Result<Option<std::ops::Range<usize>>> {
    if old_string.is_empty() || content.is_empty() {
        return Ok(None);
    }

    let (norm_content, segments) = normalize_ws(content);
    let (norm_old, _) = normalize_ws(old_string);

    let Some(norm_pos) = norm_content.find(&norm_old) else {
        return Ok(None);
    };
    let norm_end = norm_pos + norm_old.len();

    // Check for ambiguity: a second occurrence after the first char of norm_old. A char boundary
    // instead of raw `+1` avoids panicking on multi-byte chars.
    let first_char_len = norm_old.chars().next().unwrap().len_utf8();
    let search_start = norm_pos + first_char_len;
    if norm_content[search_start..].find(&norm_old).is_some() {
        anyhow::bail!(
            "old_string matches multiple times after whitespace normalization; \
             provide more surrounding context to disambiguate"
        );
    }

    Ok(Some(map_norm_span(norm_pos, norm_end, &segments)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_ws;
    use tempfile::TempDir;

    /// A temp workspace for an edit test, holding `files`; [`TempDir`] cleans it up even if the
    /// closure panics.
    async fn with_temp_workspace<F, Fut>(files: &[(&str, &str)], test: F)
    where
        F: FnOnce(PathBuf) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let dir = TempDir::new().unwrap();
        for (filename, content) in files {
            let full_path = dir.path().join(filename);
            tokio::fs::create_dir_all(
                full_path
                    .parent()
                    .expect("TempDir-joined path always has a parent"),
            )
            .await
            .unwrap();
            tokio::fs::write(&full_path, content).await.unwrap();
        }
        let path = dir.path().to_path_buf();
        test(path).await;
    }

    /// Cases for whitespace-insensitive ambiguity: `expected_ambiguous` means the normalized
    /// `old_string` appears more than once.
    #[test]
    fn ws_match_is_ambiguous() {
        let cases: &[(&str, &str, &str, bool)] = &[
            ("repeated_pattern", "a  b  a  b  a  b", "a b", true),
            (
                "two_lines_normalize_same",
                "let  x  =  1;\nlet  x  =  1;",
                "let x = 1;",
                true,
            ),
            ("overlapping_repeated_tokens", "a a a", "a a", true),
            ("multibyte_2byte_latin", "ñ b ñ b", "ñ b", true),
            ("multibyte_3byte_cjk", "字 符 字 符", "字 符", true),
            ("multibyte_4byte_emoji", "🚀 b 🚀 b", "🚀 b", true),
            ("single_match", "fn  foo()  {}", "fn foo() {}", false),
            (
                "two_functions_one_matches",
                "fn  foo()  {}\nfn  bar()  {}",
                "fn bar() {}",
                false,
            ),
            (
                "appears_once_after_normalization",
                "let  x  =  5;\nlet  y  =  10;\n    x  +  y",
                "let x = 5;",
                false,
            ),
            ("empty_old_string", "anything", "", false),
            ("not_found", "fn foo() {}", "fn bar() {}", false),
            (
                "multibyte_2byte_latin_single",
                "fn  ñ  foo()  {}",
                "fn ñ foo()",
                false,
            ),
            (
                "multibyte_3byte_cjk_single",
                "let  字  =  1;",
                "let 字 = 1;",
                false,
            ),
            (
                "multibyte_4byte_emoji_single",
                "let  🚀  =  1;",
                "let 🚀 = 1;",
                false,
            ),
        ];
        for &(name, content, old, expected_ambiguous) in cases {
            let result = find_ws_insensitive(content, old);
            if expected_ambiguous {
                assert!(
                    result.is_err(),
                    "case: {name} — expected ambiguous error, content={content:?} old={old:?} got {result:?}"
                );
                let err = format!("{}", result.unwrap_err());
                assert!(
                    err.contains("multiple times after whitespace normalization"),
                    "case: {name} — error should mention ambiguity, got: {err}"
                );
            } else {
                assert!(
                    result.is_ok(),
                    "case: {name} — expected no ambiguity error, content={content:?} old={old:?} got {result:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn edit_write_mode_creates_parent_dirs() {
        let dir = TempDir::new().unwrap();

        let result = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({ "action": "create","path": "a/b/c/deep.txt", "content": "deep"}),
            )
            .await;
        assert!(result.is_ok(), "write with parent dirs: {result:?}");
        let content = tokio::fs::read_to_string(dir.path().join("a/b/c/deep.txt"))
            .await
            .unwrap();
        assert_eq!(content, "deep");

        for (name, old_string) in [
            ("an omitted old_string", None),
            ("an empty old_string", Some("")),
        ] {
            let dir = TempDir::new().unwrap();
            let mut args = json!({ "action": "create","path": "out.txt", "content": "written!"});
            if let Some(old) = old_string {
                args["old_string"] = json!(old);
            }
            let result = EditTool::confined()
                .execute(&test_ws(dir.path()), args)
                .await;
            assert!(result.is_ok(), "{name} should write: {result:?}");
            assert!(
                result.unwrap().contains("8 bytes"),
                "{name} should report the written size"
            );
            assert_eq!(
                tokio::fs::read_to_string(dir.path().join("out.txt"))
                    .await
                    .unwrap(),
                "written!",
                "{name}"
            );
        }
    }

    /// The memory's render ceiling is not a write ceiling: a memory larger than what reaches the
    /// assistant is still written whole, and only the render cuts it.
    #[tokio::test]
    async fn a_memory_past_its_render_ceiling_is_still_writable() {
        let dir = TempDir::new().unwrap();
        let memory = "a".repeat(crate::prompt::MAX_MEMORY_FILE_CHARS + 1);

        let result = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({ "action": "create","path": "MEMORY.md", "content": memory}),
            )
            .await;
        assert!(
            result.is_ok(),
            "a memory past the render ceiling is still writable: {result:?}"
        );
        assert_eq!(
            tokio::fs::read_to_string(dir.path().join("MEMORY.md"))
                .await
                .unwrap(),
            memory
        );
    }

    #[tokio::test]
    async fn file_edit_blocks_dangerous_paths() {
        with_temp_workspace(&[], |dir| async move {
            let result = EditTool::confined()
                .execute(
                    &test_ws(&dir),
                    json!({ "action": "replace","path": "../../etc/passwd", "old_string": "root", "new_string": "x"}),
                )
                .await;
            assert!(result.is_err(), "traversal should be blocked: {result:?}");
            let err = format!("{}", result.unwrap_err());
            assert!(
                err.contains("forbidden: cannot write to ../../etc/passwd"),
                "canonical forbidden shape: {err}"
            );
            let result = EditTool::confined()
                .execute(
                    &test_ws(&dir),
                    json!({ "action": "replace","path": "/etc/passwd", "old_string": "root", "new_string": "x"}),
                )
                .await;
            assert!(
                result.is_err(),
                "absolute path should be blocked: {result:?}"
            );
            let err = format!("{}", result.unwrap_err());
            assert!(
                err.contains("forbidden: cannot write to /etc/passwd"),
                "canonical forbidden shape: {err}"
            );
        })
        .await;
    }

    #[tokio::test]
    async fn file_edit_normalizes_relative_path() {
        with_temp_workspace(
            &[("workspace/nested/target.txt", "hello world")],
            |root| async move {
                let workspace = root.join("workspace");
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&workspace), json!({ "action": "replace","path": "nested/target.txt", "old_string": "world", "new_string": "mahbot"}),
                    )
                    .await;

                assert!(result.is_ok(), "relative path edit: {result:?}");
                let content = tokio::fs::read_to_string(workspace.join("nested/target.txt")).await.unwrap();
                assert_eq!(content, "hello mahbot");

                let workspace = tokio::fs::canonicalize(&workspace).await.unwrap();
                let absolute_edit = workspace.join("nested/target.txt");
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&workspace),
                        json!({
                            "action": "replace",
                            "path": absolute_edit.to_string_lossy().to_string(),
                            "old_string": "mahbot",
                            "new_string": "absolute",
                        }),
                    )
                    .await;
                assert!(
                    result.is_ok(),
                    "editing via an absolute workspace path: {result:?}"
                );
                assert_eq!(
                    tokio::fs::read_to_string(&absolute_edit).await.unwrap(),
                    "hello absolute"
                );

                let absolute_write = workspace.join("written.txt");
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&workspace),
                        json!({
                            "action": "create",
                            "path": absolute_write.to_string_lossy().to_string(),
                            "content": "written",
                        }),
                    )
                    .await;
                assert!(
                    result.is_ok(),
                    "writing via an absolute workspace path: {result:?}"
                );
                assert_eq!(
                    tokio::fs::read_to_string(&absolute_write).await.unwrap(),
                    "written"
                );
            },
        )
        .await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_edit_blocks_symlink_target_file() {
        use std::os::unix::fs::symlink;

        let root = TempDir::new().unwrap();
        let workspace = root.path().join("workspace");
        let outside = root.path().join("outside");

        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::create_dir_all(&outside).await.unwrap();

        tokio::fs::write(outside.join("target.txt"), "original")
            .await
            .unwrap();
        symlink(outside.join("target.txt"), workspace.join("linked.txt")).unwrap();

        let result = EditTool::confined()
            .execute(
                &test_ws(&workspace),
                json!({
                    "action": "replace",
                    "path": "linked.txt",
                    "old_string": "original",
                    "new_string": "hacked"
                }),
            )
            .await;

        assert!(
            result.is_err(),
            "editing through symlink must be blocked: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains("symlink"),
            "error should mention symlink, got: {err}"
        );

        let content = tokio::fs::read_to_string(outside.join("target.txt"))
            .await
            .unwrap();
        assert_eq!(content, "original", "original file must not be modified");
    }

    #[tokio::test]
    async fn ws_ambiguous_rejects_multiple_matches() {
        with_temp_workspace(
            &[("lib.rs", "let  x  =  1;\nlet  x  =  1;\nlet  y  =  2;\n")],
            |dir| async move {
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&dir),
                        json!({
                            "action": "replace",
                            "path": "lib.rs",
                            "old_string": "let x = 1;",  // exact match not found, WS fallback
                            "new_string": "let x = 42;"
                        }),
                    )
                    .await;
                assert!(result.is_err(), "WS-ambiguous edit should fail: {result:?}");
                let err = format!("{}", result.unwrap_err());
                assert!(
                    err.contains("multiple times after whitespace normalization"),
                    "Error should mention whitespace normalization ambiguity, got: {err}"
                );
                assert!(
                    err.contains("surrounding context"),
                    "Error should suggest adding surrounding context, got: {err}"
                );
                let content = tokio::fs::read_to_string(dir.join("lib.rs")).await.unwrap();
                assert_eq!(content, "let  x  =  1;\nlet  x  =  1;\nlet  y  =  2;\n");
            },
        )
        .await;
    }

    /// The raw bytes of `name` in `dir`. Every reading surface hides a CRLF's carriage return, so a
    /// line-ending claim can only be checked on bytes.
    async fn file_bytes(dir: &Path, name: &str) -> Vec<u8> {
        tokio::fs::read(dir.join(name))
            .await
            .expect("read file bytes")
    }

    /// In a code file the whitespace fallback still fires for a spacing difference, and the text it
    /// writes takes the file's ending.
    #[tokio::test]
    async fn whitespace_fallback_in_a_crlf_code_file_keeps_the_ending() {
        let dir = TempDir::new().unwrap();
        tokio::fs::write(
            dir.path().join("lib.rs"),
            b"let  x  =  1;\r\nlet  y  =  2;\r\n",
        )
        .await
        .unwrap();

        let result = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({
                    "action": "replace",
                    "path": "lib.rs",
                    "old_string": "let x = 1;\nlet y = 2;", // spacing and endings differ
                    "new_string": "let x = 42;\nlet y = 2;",
                }),
            )
            .await;
        assert!(result.is_ok(), "whitespace fallback: {result:?}");
        assert_eq!(
            file_bytes(dir.path(), "lib.rs").await,
            b"let x = 42;\r\nlet y = 2;\r\n".as_slice()
        );
    }
}

#[cfg(test)]
mod document_tests {
    use super::*;
    use crate::workspace::test_ws;
    use tempfile::TempDir;

    /// The file a document answer produced, read from its `[FILE:…]` marker.
    fn produced_path(answer: &str) -> std::path::PathBuf {
        let marker = crate::tools::document::FILE_MARKER;
        let start = answer
            .rfind(marker)
            .unwrap_or_else(|| panic!("the answer names no produced file: {answer}"))
            + marker.len();
        let rest = &answer[start..];
        let end = rest
            .find(']')
            .unwrap_or_else(|| panic!("the produced-file marker is unterminated: {answer}"));
        std::path::PathBuf::from(&rest[..end])
    }

    /// `create` produces a document at the path it was given, never overwriting.
    #[tokio::test]
    async fn create_produces_a_document_at_the_given_path() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        let answer = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "out/report.docx",
                    "content": [{"type": "paragraph", "text": "ALPHA"}],
                }),
            )
            .await
            .expect("a document is produced");
        assert!(
            dir.path().join("out/report.docx").is_file(),
            "the document lands at the given path: {answer}"
        );
        assert!(
            answer.contains("[FILE:"),
            "the produced file is delivered: {answer}"
        );
    }

    /// The schema advertises `oneOf` entries keyed by action, so the nested spelling must reach
    /// the dispatch — including a text file's content inside the `create` entry.
    #[tokio::test]
    async fn a_nested_action_call_is_flattened() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": {"create": {"path": "nested.txt", "content": "nested"}}
                }),
            )
            .await
            .expect("the nested create runs");
        assert_eq!(
            tokio::fs::read_to_string(dir.path().join("nested.txt"))
                .await
                .unwrap(),
            "nested"
        );
    }

    /// A document replacement counts what the writing side replaced: two matches refuse without
    /// `multiple`, and one match is replaced.
    #[tokio::test]
    async fn a_document_replacement_requires_exactly_one_match() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "generated/twice.docx",
                    "content": [
                        {"type": "paragraph", "text": "ALPHA"},
                        {"type": "paragraph", "text": "ALPHA"},
                    ],
                }),
            )
            .await
            .expect("the sample is produced");
        let refused = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/twice.docx",
                    "old_string": "ALPHA",
                    "new_string": "BETA",
                }),
            )
            .await
            .expect_err("two matches must refuse without `multiple`");
        assert!(
            refused.to_string().contains("matches 2 times"),
            "the count comes from the writing side: {refused}"
        );

        let answer = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/twice.docx",
                    "old_string": "ALPHA",
                    "new_string": "BETA",
                    "multiple": true,
                }),
            )
            .await
            .expect("`multiple` replaces every occurrence");
        let produced = produced_path(&answer);
        assert_eq!(
            count_in_parts(&produced, "BETA").expect("the produced docx is a package"),
            2,
            "every occurrence is replaced: {answer}"
        );
        assert_eq!(
            count_in_parts(&produced, "ALPHA").expect("the produced docx is a package"),
            0,
            "nothing is left unreplaced: {answer}"
        );

        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "generated/once.docx",
                    "content": [{"type": "paragraph", "text": "ALPHA"}],
                }),
            )
            .await
            .expect("the sample is produced");
        let answer = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/once.docx",
                    "old_string": "ALPHA",
                    "new_string": "BETA",
                }),
            )
            .await
            .expect("one match is replaced");
        assert!(
            answer.contains("[FILE:"),
            "the edited copy is delivered: {answer}"
        );
    }

    /// The exact-one rule reaches a paragraph op: its find occurs once (in one paragraph), so the
    /// removal is allowed, and the count is of the find — never fewer than the paragraphs it
    /// touches.
    #[tokio::test]
    async fn a_paragraph_removal_is_held_to_the_same_exactly_one_match() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "generated/paragraph.docx",
                    "content": [
                        {"type": "paragraph", "text": "KEEP"},
                        {"type": "paragraph", "text": "GAMMA"},
                    ],
                }),
            )
            .await
            .expect("the sample is produced");
        let answer = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/paragraph.docx",
                    "edits": [{"op": "remove_paragraph", "find": "GAMMA"}],
                }),
            )
            .await
            .expect("one occurrence is removed");
        let produced = produced_path(&answer);
        assert_eq!(
            count_in_parts(&produced, "GAMMA").expect("the produced docx is a package"),
            0,
            "the matching paragraph is gone: {answer}"
        );
        assert_eq!(
            count_in_parts(&produced, "KEEP").expect("the produced docx is a package"),
            1,
            "the other paragraph is kept: {answer}"
        );

        // The rule is the same one the text ops obey: two matching paragraphs refuse without
        // `multiple`, and both go when it is set.
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "generated/twice.docx",
                    "content": [
                        {"type": "paragraph", "text": "DELTA"},
                        {"type": "paragraph", "text": "DELTA"},
                        {"type": "paragraph", "text": "KEEP"},
                    ],
                }),
            )
            .await
            .expect("the sample is produced");
        let refused = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/twice.docx",
                    "edits": [{"op": "remove_paragraph", "find": "DELTA"}],
                }),
            )
            .await
            .expect_err("two matching paragraphs must refuse without `multiple`");
        assert!(
            refused.to_string().contains("matches 2 times"),
            "the count comes from the writing side: {refused}"
        );
        let answer = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/twice.docx",
                    "edits": [{"op": "remove_paragraph", "find": "DELTA", "multiple": true}],
                }),
            )
            .await
            .expect("`multiple` removes every matching paragraph");
        let produced = produced_path(&answer);
        assert_eq!(
            count_in_parts(&produced, "DELTA").expect("the produced docx is a package"),
            0,
            "both matching paragraphs are gone: {answer}"
        );
    }

    /// A document this product cannot produce is refused, never written as text under its name.
    #[tokio::test]
    async fn create_refuses_a_document_it_cannot_produce() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        let refused = EditTool::confined()
            .execute(
                &ws,
                json!({"action": "create", "path": "out/report.doc", "content": "text"}),
            )
            .await
            .expect_err("a .doc cannot be produced");
        assert!(refused.to_string().contains("cannot produce"), "{refused}");
        assert!(
            !dir.path().join("out/report.doc").exists(),
            "nothing was written"
        );
    }

    /// `create` never overwrites: an existing file is refused and left exactly as it was.
    #[tokio::test]
    async fn create_never_overwrites_a_file_that_exists() {
        let dir = TempDir::new().unwrap();
        tokio::fs::write(dir.path().join("keep.txt"), "original")
            .await
            .unwrap();
        let refused = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({"action": "create", "path": "keep.txt", "content": "replacement"}),
            )
            .await
            .expect_err("an existing file is never overwritten");
        assert!(
            refused.to_string().contains("File already exists"),
            "{refused}"
        );
        assert_eq!(
            tokio::fs::read_to_string(dir.path().join("keep.txt"))
                .await
                .unwrap(),
            "original",
            "the file is left exactly as it was"
        );
    }

    /// The count is taken over the produced file's own parts, never over one reading of it: a
    /// marker the writer left in two parts is two replacements.
    #[test]
    fn the_probe_counts_every_part_of_the_produced_file() {
        use std::io::Write as _;

        let dir = TempDir::new().unwrap();
        let path = dir.path().join("probe.docx");
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        let options = zip::write::SimpleFileOptions::default();
        for part in [
            "word/document.xml",
            "word/header1.xml",
            "word/media/image1.png",
        ] {
            zip.start_file(part, options).unwrap();
            zip.write_all(b"MAHBOTPROBE1 MAHBOTPROBE1").unwrap();
        }
        zip.finish().unwrap();
        assert_eq!(count_in_parts(&path, "MAHBOTPROBE1").unwrap(), 4);
    }

    /// The count is taken from the state the engine will see: an earlier edit that multiplies the
    /// find is counted, so the second edit refuses instead of replacing both.
    #[tokio::test]
    async fn a_later_edit_is_counted_after_the_earlier_one() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "generated/chain.docx",
                    "content": [{"type": "paragraph", "text": "ALPHA"}],
                }),
            )
            .await
            .expect("the sample is produced");
        let refused = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/chain.docx",
                    "edits": [
                        {"op": "replace_text", "old_string": "ALPHA", "new_string": "ALPHA ALPHA"},
                        {"op": "replace_text", "old_string": "ALPHA", "new_string": "BETA"},
                    ],
                }),
            )
            .await
            .expect_err("the first edit doubles the find, so the second sees two");
        assert!(
            refused.to_string().contains("matches 2 times"),
            "the second count sees the first edit: {refused}"
        );
    }

    /// A find-based edit that does not replace takes the same vocabulary: `old_string` is its find,
    /// `multiple` its rule, and `new_string` is refused as meaningless.
    #[tokio::test]
    async fn every_find_based_edit_takes_the_one_vocabulary() {
        let dir = TempDir::new().unwrap();
        let ws = test_ws(dir.path());
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "create",
                    "path": "generated/remove.docx",
                    "content": [
                        {"type": "paragraph", "text": "ALPHA"},
                        {"type": "paragraph", "text": "ALPHA"},
                    ],
                }),
            )
            .await
            .expect("the sample is produced");
        let refused = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/remove.docx",
                    "edits": [{"op": "remove_text", "old_string": "ALPHA"}],
                }),
            )
            .await
            .expect_err("two matches refuse without `multiple`");
        assert!(
            refused.to_string().contains("matches 2 times"),
            "a removal counts like a replacement: {refused}"
        );
        let refused = EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/remove.docx",
                    "edits": [{"op": "remove_text", "old_string": "ALPHA", "new_string": "BETA"}],
                }),
            )
            .await
            .expect_err("a removal takes no replacement text");
        assert!(
            refused.to_string().contains("takes no `new_string`"),
            "{refused}"
        );
        EditTool::confined()
            .execute(
                &ws,
                json!({
                    "action": "docx_edit",
                    "path": "generated/remove.docx",
                    "edits": [{"op": "remove_text", "old_string": "ALPHA", "multiple": true}],
                }),
            )
            .await
            .expect("`multiple` lets a removal take every occurrence");
    }
}

#[cfg(test)]
mod schema_tests {
    use super::*;

    #[test]
    fn the_surface_is_the_fourteen_actions_and_render_is_gone() {
        let schema = EditTool::confined().parameters_schema();
        let mut declared: Vec<String> = schema["properties"]["action"]["oneOf"]
            .as_array()
            .expect("one entry per action")
            .iter()
            .flat_map(|entry| {
                entry["properties"]
                    .as_object()
                    .expect("an action entry")
                    .keys()
                    .cloned()
            })
            .collect();
        declared.sort();
        let mut expected: Vec<String> =
            ACTIONS.iter().map(|action| (*action).to_string()).collect();
        expected.sort();
        assert_eq!(declared, expected);
        assert!(!declared.iter().any(|action| action == "render"));
        assert!(declared.iter().any(|action| action == "replace"));
        assert!(
            schema["properties"]["path"].is_object(),
            "`path` is a top-level argument"
        );
        // The replacement vocabulary belongs to the actions that take a string to find, never to
        // all fourteen.
        assert!(
            !schema["properties"]["old_string"].is_object(),
            "the vocabulary is not an argument of every action"
        );
        let entries = schema["properties"]["action"]["oneOf"]
            .as_array()
            .expect("one entry per action");
        let fields = |action: &str| -> Vec<String> {
            entries
                .iter()
                .filter_map(|entry| entry["properties"].as_object())
                .find_map(|properties| properties.get(action))
                .and_then(|value| value["properties"].as_object())
                .map_or_else(Vec::new, |fields| fields.keys().cloned().collect())
        };
        for action in ["docx_edit", "pptx_edit", "replace"] {
            let declared = fields(action);
            for key in ["old_string", "new_string", "multiple"] {
                assert!(
                    declared.iter().any(|field| field == key),
                    "`{action}` takes `{key}`"
                );
            }
        }
        assert!(
            fields("pptx_edit").iter().any(|field| field == "slide"),
            "a deck's replacement names its slide"
        );
        let create = entries
            .iter()
            .find_map(|entry| entry["properties"].get("create"))
            .expect("the create entry");
        assert_eq!(
            create["required"],
            json!(["path"]),
            "`create` names the file it writes, and takes the format from its extension"
        );
        assert!(
            create["properties"]["content"]["oneOf"].is_array(),
            "a text file's content is expressible beside a document's blocks"
        );
    }

    /// The description is the model's only statement of the surface: a placeholder left in it, or
    /// an action the asset forgot to name, is a broken door.
    #[test]
    fn the_description_is_substituted_and_names_every_action() {
        let description = EditTool::confined().description();
        for placeholder in ["{{path_policy}}", "{{input_location}}", "{{input_mb}}"] {
            assert!(
                !description.contains(placeholder),
                "the description still carries {placeholder}: {description}"
            );
        }
        for action in ACTIONS {
            assert!(
                description.contains(action),
                "the description does not name `{action}`: {description}"
            );
        }
    }
}
