//! The `document` tool: create `.docx`/`.xlsx`/`.pptx`/`.pdf` files, fill a
//! user's own sample, edit an existing Office file, edit PDF pages, and render a
//! drawing, one page of a document, an HTML page or an address into a PNG.
//!
//! All work is data — never code or an expression — handed to the document engine
//! ([`document_engine::operation`]), which carries each operation out in this process: the model
//! picks an action and its data, never a path. `render` is the one action that runs no operation:
//! it draws through [`crate::tools::render`], which the `read` tool shares.
//!
//! Every model-supplied input path is resolved with
//! [`crate::tools::path::resolve_read_target`] under the caller's [`PathAccess`]
//! — workspace-only for a guest's Assistant, anywhere the shell could name for
//! the admin's. The OUTPUT path is always the tool's: one unique name in the
//! caller's `generated/` (or the destination a command-line call was given),
//! reserved with a create-new probe before the engine runs, held against every
//! other call in this process ([`Claim`]), and created by the engine's own
//! create-new write.
//!
//! Every shape the engine's writers cannot render is refused here, before the
//! operation runs; the bounds and enumerations the tool, the engine and the
//! reader share live once in the engine's vocabulary
//! ([`document_engine::vocabulary::rules`]), so they cannot drift.
//!
//! `docx_edit`, `xlsx_edit` and `pptx_edit` never modify their input: the result
//! is a new file that carries every part the edit does not name — a chart, a
//! comment, a header, a media file — with the content it had. Bytes are not
//! promised identical, only content; aggregate formatting, layouts, animations
//! and complex objects are not rebuilt, and the engine's `notes` report what it
//! could not keep rather than passing a loss off as success.
//!
//! `file_name` is sanitized to one unique path component — a name can neither
//! escape the output directory nor overwrite an earlier file — with the produced
//! extension appended after a trailing `.docx`/`.docm`/`.xlsx`/`.xlsm`/`.pptx`/
//! `.pptm`/`.pdf` is dropped, so a name is never doubled.

use crate::tools::path::PathAccess;
use crate::util::UnwrapPoison;
use crate::{Tool, Workspace};
use anyhow::{Context as _, Result};
use async_trait::async_trait;
use chrono::{Datelike as _, Timelike as _};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use document_engine::operation::{Destination, Outcome, Request, execute};
use document_engine::reading::{Kind, detect};
use document_engine::vocabulary::{Family, pdf_metadata_fields, rules};

use super::GENERATED_DIR;

/// The marker every produced file reaches a caller through: `[FILE:<path>]`.
pub(crate) const FILE_MARKER: &str = "[FILE:";

/// Longest base name kept from `file_name`; the extension and the uniqueness
/// suffix are added on top.
const MAX_BASE_CHARS: usize = 80;

/// Most files ONE `pdf_split` call may produce: the selection list is the
/// model's, and more than this is more than a reply can carry.
const MAX_SPLIT_PARTS: usize = 50;

/// Upper bound on the files ONE `pdf_merge` call may take; more is refused.
const MAX_MERGE_INPUTS: usize = 50;

/// Most one `pdf_merge` may load in total — the engine reads every input at once,
/// so without a total a large merge ends as a killed run blamed on the product.
const MAX_MERGE_BYTES: u64 = 200 * 1024 * 1024;

/// Most uncovered characters the "missing from the file" note names; the engine's
/// own `unsupported` array still carries every one.
const UNSUPPORTED_NOTE_MAX: usize = 10;

/// The fixed operation set, in the schema's order: the `oneOf` entries, the
/// unknown-action hint and the dispatch `match` all come from it.
const ACTIONS: [&str; 14] = [
    "create",
    "fill_template",
    "docx_edit",
    "xlsx_edit",
    "pptx_edit",
    "pdf_merge",
    "pdf_split",
    "pdf_rotate",
    "pdf_crop",
    "pdf_resize",
    "pdf_text",
    "pdf_image",
    "pdf_form_fill",
    "render",
];

/// One family's edit vocabulary, in the order the description states it: the `op`
/// enum, the fields text and both field refusals read this one table, and the
/// rules a field list cannot carry are stated in the family's `edits_arg`.
#[expect(clippy::too_many_lines)] // the one table every family's vocabulary lives in
fn edit_op_fields(family: Family) -> &'static [(&'static str, &'static [&'static str])] {
    match family {
        Family::Docx => &[
            ("replace_text", &["find", "replace"]),
            ("insert_text", &["find", "insert", "position"]),
            ("remove_text", &["find"]),
            ("remove_paragraph", &["find"]),
            (
                "format_text",
                &[
                    "find",
                    "bold",
                    "italic",
                    "underline",
                    "strike",
                    "size",
                    "color",
                ],
            ),
            (
                "format_paragraph",
                &[
                    "find",
                    "align",
                    "style",
                    "indent_left",
                    "indent_right",
                    "indent_first_line",
                    "spacing_before",
                    "spacing_after",
                    "line_spacing",
                    "list",
                    "level",
                ],
            ),
            ("add_paragraph", &["text", "after"]),
            ("add_image", &["after", "image", "width", "height"]),
            ("add_table", &["after", "headers", "rows"]),
        ],
        Family::Xlsx => &[
            ("set_cell", &["sheet", "cell", "value", "number_format"]),
            ("clear_cell", &["sheet", "cell"]),
            (
                "format_cells",
                &[
                    "sheet",
                    "range",
                    "column",
                    "row",
                    "font",
                    "size",
                    "bold",
                    "italic",
                    "underline",
                    "strike",
                    "color",
                    "fill",
                    "border",
                    "align",
                    "vertical",
                    "wrap",
                    "number_format",
                    "width_chars",
                    "height_points",
                ],
            ),
            ("insert_row", &["sheet", "row"]),
            ("delete_row", &["sheet", "row"]),
            ("insert_column", &["sheet", "column"]),
            ("delete_column", &["sheet", "column"]),
            ("merge_cells", &["sheet", "range"]),
            ("unmerge_cells", &["sheet", "range"]),
            ("add_sheet", &["name"]),
            ("rename_sheet", &["sheet", "name"]),
            ("delete_sheet", &["sheet"]),
            ("move_sheet", &["sheet", "to"]),
            ("add_image", &["sheet", "cell", "image", "width", "height"]),
        ],
        Family::Pptx => &[
            ("replace_text", &["slide", "find", "replace"]),
            ("remove_text", &["slide", "find"]),
            (
                "format_text",
                &[
                    "slide",
                    "find",
                    "bold",
                    "italic",
                    "underline",
                    "strike",
                    "size",
                    "color",
                    "align",
                ],
            ),
            ("add_paragraph", &["slide", "text", "after", "level"]),
            ("remove_paragraph", &["slide", "find"]),
            (
                "add_image",
                &[
                    "slide",
                    "image",
                    "x_fraction",
                    "y_fraction",
                    "width_fraction",
                    "height_fraction",
                ],
            ),
            (
                "add_table",
                &[
                    "slide",
                    "headers",
                    "rows",
                    "x_fraction",
                    "y_fraction",
                    "width_fraction",
                    "height_fraction",
                ],
            ),
            ("add_slide", &["after", "title", "bullets"]),
            ("delete_slide", &["slide"]),
            ("move_slide", &["slide", "to"]),
            ("duplicate_slide", &["slide"]),
            ("replace_notes", &["slide", "find", "replace"]),
            ("remove_notes", &["slide", "find"]),
            ("add_notes", &["slide", "text"]),
        ],
        // No action edits a PDF package: its own operations are the `pdf_*` actions, whose
        // arguments the schema states rather than this table.
        Family::Pdf => &[],
    }
}

fn op_fields(family: Family, op: &str) -> &'static [&'static str] {
    edit_op_fields(family)
        .iter()
        .find(|(name, _)| *name == op)
        .map(|(_, fields)| *fields)
        .expect("the op was checked against the family's vocabulary")
}

/// The formats `create` understands; the value doubles as the extension.
const SUPPORTED_FORMATS: [&str; 4] = [
    Family::Docx.as_str(),
    Family::Xlsx.as_str(),
    Family::Pptx.as_str(),
    Family::Pdf.as_str(),
];

/// A closed numeric range from [`RULES`], `min_exclusive` marking a low end to
/// exceed rather than reach.
#[derive(serde::Deserialize)]
struct Span {
    min: f64,
    max: f64,
    #[serde(default)]
    min_exclusive: bool,
}

impl Span {
    fn contains(&self, value: f64) -> bool {
        let above_min = if self.min_exclusive {
            value > self.min
        } else {
            value >= self.min
        };
        above_min && value <= self.max
    }

    fn bounds(&self) -> String {
        if self.min_exclusive {
            format!("greater than {} and at most {}", self.min, self.max)
        } else {
            format!("between {} and {}", self.min, self.max)
        }
    }
}

#[derive(serde::Deserialize)]
struct Rules {
    heading_levels: Vec<f64>,
    scalar_kinds: Vec<String>,
    image_extensions: Vec<String>,
    /// The most columns a Word table may hold — Word refuses a row of more than 63
    /// cells; a presentation's or a PDF's table has no such bound.
    table_columns_max: usize,
    /// A length in points where zero is not a length: a placed picture's width or
    /// height and a `pdf_text` font size, one bound wherever a page measure is stated.
    dimension_points: Span,
    slide_position_fraction: Span,
    slide_size_fraction: Span,
    /// A docx `format_text` size in points; `<w:sz>` counts half-points and caps at
    /// 1638 (819 points), so the engine writes the doubled number.
    text_size_points: Span,
    paragraph_alignments: Vec<(String, String)>,
    paragraph_lists: Vec<(String, String)>,
    /// A docx `format_paragraph` indent in points, which the engine writes to Word's
    /// twips; below zero it is a `<w:hanging>` first line.
    paragraph_indent_points: Span,
    paragraph_spacing_points: Span,
    /// A docx `format_paragraph` line height in points, written in whole twips by
    /// rounding: the floor is a round 0.05 above the 0.025 that would round to zero.
    paragraph_line_points: Span,
    /// The longest docx `format_paragraph` `style` name — a length, not a check that
    /// the style exists.
    paragraph_style_max: usize,
    /// A pptx `format_text` size in points; `<a:rPr sz>` counts hundredths, unlike
    /// Word's half-points.
    slide_text_size_points: Span,
    /// A xlsx `format_cells` font size in points; Excel's own box holds 1 to 409.
    cell_font_points: Span,
    column_width_chars: Span,
    row_height_points: Span,
    /// The longest xlsx `format_cells` font name — Excel's own limit.
    font_name_max: usize,
    /// The most cells one `format_cells` range may address: the engine writes it out cell
    /// by cell, so a whole-column spelling would write a sheet-sized body.
    format_cells_max: usize,
    max_pages_per_request: usize,
    pdf_point_abs_max: f64,
    /// The fraction of a page's visible area a `pdf_crop` names per side, from the
    /// displayed top-left; zero is a legal edge, an area with no width or height is not.
    pdf_page_fraction: Span,
    /// The slack a `pdf_crop` area may reach past [`Self::pdf_page_fraction`]'s top
    /// end, so a computed `1/3`-wide area is not refused for a bit a double cannot hold.
    pdf_fraction_slack: f64,
    pdf_opacity: Span,
    color_digits: usize,
    slide_alignments: Vec<(String, String)>,
    cell_alignments: Vec<String>,
    cell_verticals: Vec<String>,
    cell_border_sides: Vec<String>,
    degrees_step: i64,
    sheet_name_max: usize,
    sheet_name_forbidden: String,
    edit_text_max: usize,
    edits_max: usize,
    bullets_max: usize,
    paragraph_level_max: u32,
    sheet_row_max: u32,
    sheet_column_max: u32,
    /// The longest `set_cell`/`format_cells` `number_format`: text inside the shared cap.
    number_format_max: usize,
    /// The slide sizes a created presentation may name, in the prompt's order.
    pptx_sizes: Vec<PptxSize>,
    /// The deck this tool wrote before a size could be named — 10 × 5.625 in
    /// (`LAYOUT_16x9`) — which is what an unnamed `create` still writes.
    pptx_default_size: DeckSize,
}

/// A slide size in EMU, the unit `<p:sldSz>` states and every deck measure scales from.
#[derive(serde::Deserialize)]
struct DeckSize {
    width_emu: u64,
    height_emu: u64,
}

impl DeckSize {
    /// The size in inches to a thousandth, integer arithmetic with no rounding, so
    /// 13.333… in is truncated where 10 × 5.625 in is exact.
    fn inches(&self) -> String {
        const EMU_PER_INCH: u64 = 914_400;
        let side = |emu: u64| {
            let fraction = format!("{:03}", emu % EMU_PER_INCH * 1000 / EMU_PER_INCH);
            let fraction = fraction.trim_end_matches('0');
            let dot = if fraction.is_empty() { "" } else { "." };
            format!("{}{dot}{fraction}", emu / EMU_PER_INCH)
        };
        format!("{} × {} in", side(self.width_emu), side(self.height_emu))
    }
}

/// One size [`Rules::pptx_sizes`] states: the word the model chooses from.
#[derive(serde::Deserialize)]
struct PptxSize {
    name: String,
}

/// [`document_engine::vocabulary::rules`] parsed into this tool's shape: the engine's own statement
/// of the bounds, read here as this tool enforces them; a shape it cannot supply panics at first
/// use, not at a call.
static RULES: LazyLock<Rules> = LazyLock::new(|| {
    serde::Deserialize::deserialize(rules())
        .expect("the engine's vocabulary must state the rules the document tool enforces")
});

/// Create and edit office documents and PDFs. See the module docs.
///
/// `access` decides where *inputs* come from; output always lands in the caller's
/// own `generated/` ([`crate::agent::tool_output_dir`]).
pub(crate) struct DocumentTool {
    access: PathAccess,
}

impl DocumentTool {
    #[must_use]
    pub(crate) const fn new(access: PathAccess) -> Self {
        Self { access }
    }

    /// Where inputs may be read from, in the access level's own wording: only the
    /// admin's and a guest's levels reach this tool, the allowlisted one being worded
    /// as the workspace it certainly covers.
    const fn input_location(&self) -> &'static str {
        match self.access {
            PathAccess::Unrestricted => {
                "readable from anywhere on this machine (the product's own live databases excepted)"
            }
            PathAccess::Workspace | PathAccess::Allowlisted => "confined to your workspace",
        }
    }
}

#[async_trait]
impl Tool for DocumentTool {
    fn name(&self) -> &'static str {
        "document"
    }

    /// Advertises the `[FILE:…]` marker kind: the reply must name it to deliver the file, and
    /// the marker this result carries is what mentions the file to the media sweep.
    fn media_marker(&self) -> Option<&'static str> {
        Some(FILE_MARKER)
    }

    /// A rendered picture is delivered as a picture rather than as a document — the `[IMAGE:…]`
    /// marker, so the PNG arrives as a photo and not as a file attachment. Every other output
    /// this tool writes is a document and keeps `[FILE:…]`.
    fn format_media_result(&self, output_path: &Path) -> String {
        super::document::produced_file_marker(output_path)
    }

    /// A reply can carry many markers (`pdf_split` lists one per range), so the list is
    /// never truncated.
    fn preserve_full_output(&self) -> bool {
        true
    }

    /// The standing asset, which carries the rules the schema cannot state, then the one pointer;
    /// the refusals and the per-action manual are the on-demand reference.
    fn description(&self) -> String {
        let input_mb = megabytes(crate::util::FILE_MAX_BYTES).to_string();
        let pairs: Vec<(&str, &str)> = vec![
            ("{{input_location}}", self.input_location()),
            ("{{input_mb}}", &input_mb),
        ];
        crate::tools::tool_reference::standing(
            self.name(),
            &crate::prompt::substitute(&crate::prompt::load_prompt("tool/document.md"), &pairs),
        )
    }

    /// The per-action contract, in `chrome`'s shape: `action` is a `oneOf` with one
    /// [`super::action_entry_schema`] entry per action, so the arguments taken,
    /// required and allowed are the schema's own statement rather than prose.
    fn parameters_schema(&self) -> Value {
        super::tool_params_schema(
            &json!({
                "action": {
                    "oneOf": ACTIONS.iter().map(|action| action_schema(action)).collect::<Vec<_>>()
                },
                "file_name": file_name_arg(),
                "metadata": metadata_arg(),
            }),
            &["action"],
        )
    }

    async fn execute(&self, ws: &Workspace, args: Value) -> Result<String> {
        Ok(self.dispatch(ws, args).await?.text)
    }

    async fn execute_answer(&self, ws: &Workspace, args: Value) -> Result<super::ToolAnswer> {
        self.dispatch(ws, args).await
    }
}

/// A call's arguments flattened for the dispatch: the nested `{"action": {"pdf_rotate": {…}}}` shape
/// and the chrome-shaped one both land here. The spellings are `super::flatten_action`'s — the same
/// resolution the arming check reads a call through, so the two cannot drift — and the refusal is
/// this tool's own, because it can list its actions.
///
/// An action-level `file_name` wins over one stated beside the action, because the action's own
/// fields are extended last: the schema declares `file_name` at the tool's level, so a call stating
/// both is already one the caller composed by hand.
fn normalize_call(args: &Value) -> Result<Value> {
    super::flatten_action(args)
        .ok()
        .filter(|call| call.get("action").and_then(Value::as_str).is_some())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "usage: \"action\" must name one of {} as a string with the action's own arguments \
                 beside it, or as an object naming one action — hint: like {{\"action\": \
                 \"pdf_rotate\", \"path\": \"…\", \"degrees\": 90}} or {{\"action\": \
                 {{\"pdf_rotate\": {{…}}}}}}",
                ACTIONS.join(", ")
            )
        })
}

/// Refuse an argument the action does not take: the interface is the contract, so a
/// key with no place for it is named rather than ignored. `action` and `file_name` are
/// every action's own, and a `null` value is not stated.
fn require_declared_arguments(action: &str, args: &Value) -> Result<()> {
    let entry = action_schema(action);
    let declared = entry["properties"][action]["properties"]
        .as_object()
        .expect("every action's entry declares its arguments");
    // Sorted, so the hint names the arguments in one order whatever order the schema's own map
    // holds them in.
    let mut accepted = std::iter::once("action")
        .chain(std::iter::once("file_name"))
        .chain(declared.keys().map(String::as_str))
        .collect::<Vec<_>>();
    accepted.sort_unstable();
    let Some(object) = args.as_object() else {
        return Ok(());
    };
    let unknown = object
        .keys()
        .map(String::as_str)
        .filter(|key| !accepted.contains(key) && stated(object, key))
        .collect::<Vec<_>>();
    if !unknown.is_empty() {
        let named = listed(
            &unknown
                .iter()
                .map(|key| format!("\"{key}\""))
                .collect::<Vec<_>>(),
        );
        anyhow::bail!(
            "usage: {action} takes no argument {named} — hint: it takes {}",
            listed(&accepted)
        );
    }
    Ok(())
}

fn text_arg(description: &str) -> Value {
    json!({ "type": "string", "description": description })
}

fn number_arg(description: &str) -> Value {
    json!({ "type": "number", "description": description })
}

fn integer_arg(description: &str) -> Value {
    json!({ "type": "integer", "description": description })
}

fn toggle_arg() -> Value {
    json!({ "type": "boolean" })
}

fn bool_arg(description: &str) -> Value {
    json!({ "type": "boolean", "description": description })
}

fn choice_arg<S: AsRef<str>>(values: &[S], description: &str) -> Value {
    let values: Vec<&str> = values.iter().map(AsRef::as_ref).collect();
    json!({ "type": "string", "enum": values, "description": description })
}

fn array_arg(items: &Value, description: &str) -> Value {
    json!({ "type": "array", "items": items, "description": description })
}

fn scalar_arg() -> Value {
    json!({ "type": RULES.scalar_kinds })
}

/// `file_name`: the produced file's base name, capped at [`MAX_BASE_CHARS`].
fn file_name_arg() -> Value {
    text_arg(&format!(
        "Base name for the produced file (max {MAX_BASE_CHARS} chars)."
    ))
}

/// `metadata`: the PDF's own description, which every PDF-writing action takes; a
/// field left out is left as the file has it (an edit advances `modified`).
fn metadata_arg() -> Value {
    let properties = pdf_metadata_fields()
        .iter()
        .map(|field| (field.key.clone(), text_arg(&field.description)))
        .collect::<serde_json::Map<_, _>>();
    json!({
        "type": "object",
        "minProperties": 1,
        "additionalProperties": false,
        "description": "The PDF's own description; a field left out stays as the file has it.",
        "properties": properties,
    })
}

/// `metadata` as a PDF action declares it: it opts into the tool-level argument
/// rather than restating its fields per action.
fn metadata_entry() -> Value {
    json!({ "type": "object" })
}

/// `path`: the one input document every action but `pdf_merge` takes — never
/// modified, and its own bytes decide the format.
fn path_arg() -> Value {
    text_arg("The document to work on.")
}

/// `pdf_image`: the picture to place; a PDF holds pictures in its own two encodings.
fn pdf_image_arg() -> Value {
    picture_arg(pdf_pictures().names)
}

/// `image`: a PNG, JPEG or WebP by its content, and the one sizing rule every
/// placement shares.
///
/// Every field built here NAMES A FILE, which is the tie the command line reads to
/// resolve each one in the caller's own directory.
fn image_arg() -> Value {
    picture_arg(embedded_pictures().names)
}

/// `image` inside a `create` block: [`image_arg`]'s picture with the narrower PDF set.
fn content_image_arg() -> Value {
    picture_arg(&format!(
        "{}; a PDF takes {}",
        embedded_pictures().names,
        pdf_pictures().names
    ))
}

/// What a picture argument states, with `names` the formats its target takes.
fn picture_arg(names: &str) -> Value {
    text_arg(&format!("The picture to place ({names})."))
}

/// `paths`: a merge's inputs — the count as `minItems`/`maxItems`, the total size only
/// the description can state.
fn paths_arg() -> Value {
    json!({
        "type": "array",
        "items": text_arg("Path of one PDF."),
        "minItems": 2,
        "maxItems": MAX_MERGE_INPUTS,
        "description": format!(
            "The PDFs to merge, in order: at most {} MB in total.",
            megabytes(MAX_MERGE_BYTES)
        ),
    })
}

/// `values`: the name-keyed map both fills take; at least one entry, as `minProperties`
/// and the boundary alike require.
fn values_arg(kind: &str) -> Value {
    json!({
        "type": "object",
        "minProperties": 1,
        "description": format!(
            "One entry per {kind}, keyed by its name."
        ),
    })
}

/// `pages`: the one page grammar every PDF action takes — `"all"` or a
/// comma-separated list of `N` and `N-M`; a split cuts one file per element, the other
/// actions act on their union.
fn pages_arg(split: bool) -> Value {
    let element = text_arg("A page, a range, or a comma list like \"1-3,5\".");
    if split {
        json!({
            "type": "array",
            "items": element,
            "minItems": 1,
            "maxItems": MAX_SPLIT_PARTS,
            "description": format!(
                "One output file per entry, in order; at most {MAX_SPLIT_PARTS} files and {} \
                 pages.",
                RULES.max_pages_per_request
            ),
        })
    } else {
        array_arg(&element, "The pages; absent means all.")
    }
}

/// A row of a table or a sheet: the scalars the shared rules name (a sheet cell may
/// also be a formula object).
fn row_arg() -> Value {
    json!({ "type": "array", "items": scalar_arg() })
}

/// The one statement of a placed picture's size: the unit and the bound.
fn picture_size_rule() -> String {
    format!("in points, {}", RULES.dimension_points.bounds())
}

/// A size a picture is placed at, in points — a content-block or `add_image` height,
/// and a `pdf_image`'s placed size.
fn placed_size_arg(what: &str) -> Value {
    number_arg(&format!("{what} {}.", picture_size_rule()))
}

/// A `format_cells` `border`: the sides to set, each a boolean; an object naming no
/// side states nothing and is refused, which a declaration cannot say.
fn border_arg() -> Value {
    let sides = RULES
        .cell_border_sides
        .iter()
        .map(|side| (side.clone(), bool_arg("Set this side.")))
        .collect::<serde_json::Map<String, Value>>();
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": sides,
        "description": "The sides to set; at least one.",
    })
}

/// A colour in the shared rules' hex digits, with the optional leading `#`.
fn color_arg(what: &str) -> Value {
    text_arg(&format!("{what}: {} hex digits.", RULES.color_digits))
}

/// A `format_paragraph` `list`: a word from `RULES.paragraph_lists`, or `false` taking
/// the paragraph's numbering away.
fn list_arg() -> Value {
    let mut values = pair_words(&RULES.paragraph_lists)
        .into_iter()
        .map(|word| json!(word))
        .collect::<Vec<_>>();
    values.push(json!(false));
    json!({
        "type": ["string", "boolean"],
        "enum": values,
        "description": "The list kind, or false to remove it.",
    })
}

/// A `format_cells` `fill`: a colour, or `false` taking the fill away — no colour means
/// "no fill".
fn fill_arg() -> Value {
    json!({
        "anyOf": [
            { "type": "string" },
            { "enum": [false] },
        ],
        "description": format!(
            "Background: {} hex digits, or false to clear it.",
            RULES.color_digits
        ),
    })
}

/// The block kinds `create`'s `content` accepts: each kind's fields and the ones it
/// requires — one table the declaration and the boundary's refusal both read.
const CONTENT_BLOCKS: &[(&str, &[&str], &[&str])] = &[
    // kind, its fields, the fields it requires
    ("heading", &["text", "level"], &["text"]),
    ("paragraph", &["text", "footnote"], &["text"]),
    ("notes", &["text"], &["text"]),
    ("list", &["items", "ordered"], &["items"]),
    ("table", &["headers", "rows"], &[]),
    ("image", &["image", "width", "height"], &["image"]),
    ("link", &["text", "url"], &["text", "url"]),
    ("page_break", &[], &[]),
    ("contents", &[], &[]),
];

/// What a block kind's own `type` declaration says, for the kinds a name alone does not carry.
fn block_kind_note(kind: &str) -> Option<String> {
    match kind {
        "page_break" => Some("A page break: the next block starts a new page.".to_owned()),
        "link" => Some("A paragraph holding a link: its text and the address it opens.".to_owned()),
        "contents" => Some("A table of contents over the headings; one per document.".to_owned()),
        _ => None,
    }
}

fn block_field(name: &str) -> Value {
    match name {
        "text" => text_arg("The block's text."),
        "level" => integer_arg(&format!("Level {}.", listed(&RULES.heading_levels))),
        "items" => array_arg(&scalar_arg(), "The bullets."),
        "ordered" => bool_arg("Number them."),
        "headers" => array_arg(
            &scalar_arg(),
            &format!(
                "The header cells; at most {} columns.",
                RULES.table_columns_max
            ),
        ),
        "rows" => array_arg(
            &row_arg(),
            &format!(
                "The rows, each an array of cells; at most {} columns.",
                RULES.table_columns_max
            ),
        ),
        "image" => content_image_arg(),
        "width" => placed_size_arg("Placed width"),
        "height" => placed_size_arg("Placed height"),
        "footnote" => text_arg("A footnote printed at the foot of the paragraph's page."),
        "url" => text_arg("The address the link opens (http, https, mailto or tel)."),
        other => unreachable!("every block field has a declaration: {other}"),
    }
}

/// `content`: the blocks a docx/pptx/pdf create lays out, in order — one variant per
/// kind, declaring the fields the boundary refuses a block of another kind against.
fn content_arg() -> Value {
    let variants = CONTENT_BLOCKS
        .iter()
        .map(|(kind, fields, required)| {
            let mut properties = serde_json::Map::new();
            properties.insert(
                "type".to_owned(),
                match block_kind_note(kind) {
                    Some(note) => json!({ "enum": [kind], "description": note }),
                    None => json!({ "enum": [kind] }),
                },
            );
            properties.extend(
                fields
                    .iter()
                    .map(|name| ((*name).to_owned(), block_field(name))),
            );
            json!({
                "type": "object",
                "additionalProperties": false,
                "required": std::iter::once("type").chain(required.iter().copied()).collect::<Vec<_>>(),
                "properties": properties,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "type": "array",
        "minItems": 1,
        "items": { "oneOf": variants },
        "description": "The blocks, in order, each with its own \"type\".",
    })
}

/// The fields `create` declares for a sheet and the one it cannot do without: the one
/// owner, read by [`sheets_arg`] and by the boundary's refusal alike.
const SHEET_FIELDS: &[(&str, bool)] = &[
    // field, required
    ("name", false),
    ("rows", true),
    ("merges", false),
];

fn sheet_field_names() -> Vec<&'static str> {
    SHEET_FIELDS.iter().map(|(name, _)| *name).collect()
}

/// `sheets`: a workbook's sheets, each with a name, its rows and the ranges it merges;
/// the characters a name may not hold are stated inline.
fn sheets_arg() -> Value {
    let properties = SHEET_FIELDS
        .iter()
        .map(|(name, _)| ((*name).to_owned(), sheet_field(name)))
        .collect::<serde_json::Map<String, Value>>();
    let required = SHEET_FIELDS
        .iter()
        .filter(|(_, required)| *required)
        .map(|(name, _)| *name)
        .collect::<Vec<_>>();
    json!({
        "type": "array",
        "minItems": 1,
        "items": {
            "type": "object",
            "additionalProperties": false,
            "required": required,
            "properties": properties,
        },
        "description": "The workbook's sheets, in order.",
    })
}

fn sheet_field(name: &str) -> Value {
    match name {
        "name" => text_arg(&format!(
            "Sheet name: at most {} characters, none of {:?}.",
            RULES.sheet_name_max, RULES.sheet_name_forbidden,
        )),
        "rows" => array_arg(&sheet_row_arg(), "The rows, top to bottom."),
        "merges" => array_arg(
            &text_arg("A range like A1:C1, corners in either order."),
            "Ranges to merge, each covering at least two cells.",
        ),
        other => unreachable!("every sheet field has a declaration: {other}"),
    }
}

/// A cell's value: text (a string starting with `=` stays text), a number, a boolean, or
/// a formula object, written as a formula and never evaluated.
fn cell_arg() -> Value {
    json!({
        "anyOf": [
            scalar_arg(),
            {
                "type": "object",
                "additionalProperties": false,
                "properties": { "formula": text_arg("The formula, without a leading =.") },
                "required": ["formula"],
            },
        ],
        "description": "Text, a number, a boolean, or {\"formula\": \"SUM(A1:A2)\"}.",
    })
}

fn sheet_row_arg() -> Value {
    array_arg(
        &cell_arg(),
        "One row, one cell after another, left to right.",
    )
}

/// `edits`: one edit object per family, declaring that family's `op` enum and the union
/// of its fields; the per-op field list lives in the reference.
fn edits_arg(family: Family, fields: &Value) -> Value {
    let op_fields = edit_op_fields(family);
    let ops: Vec<&str> = op_fields.iter().map(|(op, _)| *op).collect();
    let mut properties = fields.clone();
    properties["op"] = choice_arg(&ops, "The operation.");
    json!({
        "type": "array",
        "minItems": 1,
        "maxItems": RULES.edits_max,
        "items": {
            "type": "object",
            "additionalProperties": false,
            "properties": properties,
            "required": ["op"],
        },
        "description": format!("The edits, in order, at most {}.", RULES.edits_max),
    })
}

/// The schema's `oneOf` entry for one action: what it does with the refusal a caller
/// would otherwise learn by calling, the arguments it requires and those it takes.
#[expect(clippy::too_many_lines)] // the one place every action's arguments are stated
fn action_schema(action: &str) -> Value {
    match action {
        "create" => super::action_entry_schema(
            "create",
            "Write a new file: blocks for docx/pptx/pdf, sheets for xlsx.",
            &["format"],
            &json!({
                "format": choice_arg(&SUPPORTED_FORMATS, "The format to write."),
                "content": content_arg(),
                "sheets": sheets_arg(),
                "metadata": metadata_entry(),
                "size": choice_arg(
                    &pptx_size_words(),
                    &format!("A pptx slide size; unnamed is {}.", RULES.pptx_default_size.inches()),
                ),
                "header": text_arg("A running header, one paragraph per line."),
                "footer": text_arg("A running footer, one paragraph per line."),
            }),
        ),
        "fill_template" => super::action_entry_schema(
            "fill_template",
            "Fill a copy of the user's own sample's placeholders.",
            &["path", "values"],
            &json!({ "path": path_arg(), "values": values_arg("placeholder") }),
        ),
        "docx_edit" => super::action_entry_schema(
            "docx_edit",
            "Edit a .docx/.docm; a .docx package is required.",
            &["path", "edits"],
            &json!({
                "path": path_arg(),
                "edits": edits_arg(
                    Family::Docx,
                    &json!({
                        "find": text_arg("Text to find."),
                        "replace": text_arg("Text to write."),
                        "insert": text_arg("Text to insert."),
                        "position": choice_arg(&["before", "after"], "Where it lands."),
                        "text": text_arg("The paragraph's text."),
                        "after": text_arg("The paragraph to land after."),
                        "bold": toggle_arg(),
                        "italic": toggle_arg(),
                        "underline": toggle_arg(),
                        "strike": toggle_arg(),
                        "size": number_arg(&format!(
                            "Font size, {} points.",
                            RULES.text_size_points.bounds()
                        )),
                        "color": color_arg("Text colour"),
                        "align": choice_arg(
                            &pair_words(&RULES.paragraph_alignments),
                            "Paragraph alignment."
                        ),
                        "style": text_arg(&format!(
                            "A paragraph style, at most {} characters.",
                            RULES.paragraph_style_max
                        )),
                        "indent_left": number_arg(&format!(
                            "Left indent, {} points.",
                            RULES.paragraph_indent_points.bounds()
                        )),
                        "indent_right": number_arg(&format!(
                            "Right indent, {} points.",
                            RULES.paragraph_indent_points.bounds()
                        )),
                        "indent_first_line": number_arg(&format!(
                            "First-line indent, {} points.",
                            RULES.paragraph_indent_points.bounds()
                        )),
                        "spacing_before": number_arg(&format!(
                            "Space above, {} points.",
                            RULES.paragraph_spacing_points.bounds()
                        )),
                        "spacing_after": number_arg(&format!(
                            "Space below, {} points.",
                            RULES.paragraph_spacing_points.bounds()
                        )),
                        "line_spacing": number_arg(&format!(
                            "Line height, {} points.",
                            RULES.paragraph_line_points.bounds()
                        )),
                        "list": list_arg(),
                        "level": integer_arg(&format!("List level, 0 to {}.", RULES.paragraph_level_max)),
                        "image": image_arg(),
                        "width": placed_size_arg("Picture width"),
                        "height": placed_size_arg("Picture height"),
                        "headers": array_arg(
                            &scalar_arg(),
                            &format!(
                                "add_table: the headings row; at most {} columns.",
                                RULES.table_columns_max
                            ),
                        ),
                        "rows": array_arg(
                            &array_arg(&scalar_arg(), "A row of cells."),
                            "add_table: the rows, each an array of cells.",
                        ),
                    }),
                ),
            }),
        ),
        "xlsx_edit" => super::action_entry_schema(
            "xlsx_edit",
            "Edit an .xlsx/.xlsm; an .xlsx package is required.",
            &["path", "edits"],
            &json!({
                "path": path_arg(),
                "edits": edits_arg(
                    Family::Xlsx,
                    &json!({
                        "sheet": text_arg("Sheet name."),
                        "name": text_arg(&format!(
                            "A sheet name: at most {} characters, none of {:?}.",
                            RULES.sheet_name_max, RULES.sheet_name_forbidden
                        )),
                        "to": integer_arg("The 1-based position."),
                        "cell": text_arg("A1 address, like B7."),
                        "value": cell_arg(),
                        "number_format": text_arg(&format!(
                            "An Excel format code, at most {} characters.",
                            RULES.number_format_max
                        )),
                        "range": text_arg(&format!(
                            "Cells, like B2:D2, corners in either order; at most {} cells.",
                            RULES.format_cells_max
                        )),
                        "column": text_arg(&format!(
                            "Column letters, up to the {}th column.",
                            RULES.sheet_column_max
                        )),
                        "row": integer_arg(&format!(
                            "The 1-based row, up to {}.",
                            RULES.sheet_row_max
                        )),
                        "width_chars": number_arg(&format!(
                            "Column width, {} characters.",
                            RULES.column_width_chars.bounds()
                        )),
                        "height_points": number_arg(&format!(
                            "Row height, {} points.",
                            RULES.row_height_points.bounds()
                        )),
                        "font": text_arg(&format!(
                            "Font name, at most {} characters.",
                            RULES.font_name_max
                        )),
                        "size": number_arg(&format!(
                            "Font size, {} points.",
                            RULES.cell_font_points.bounds()
                        )),
                        "bold": toggle_arg(),
                        "italic": toggle_arg(),
                        "underline": toggle_arg(),
                        "strike": toggle_arg(),
                        "color": color_arg("Text colour"),
                        "fill": fill_arg(),
                        "border": border_arg(),
                        "align": choice_arg(&RULES.cell_alignments, "Horizontal alignment."),
                        "vertical": choice_arg(&RULES.cell_verticals, "Vertical alignment."),
                        "wrap": bool_arg("Wrap the text."),
                        "image": image_arg(),
                        "width": placed_size_arg("Picture width"),
                        "height": placed_size_arg("Picture height"),
                    }),
                ),
            }),
        ),
        "pptx_edit" => super::action_entry_schema(
            "pptx_edit",
            "Edit a .pptx/.pptm; a slide is its 1-based number.",
            &["path", "edits"],
            &json!({
                "path": path_arg(),
                "edits": edits_arg(
                    Family::Pptx,
                    &json!({
                        "slide": integer_arg("Slide number, as a reading prints it, 1-based."),
                        "find": text_arg("Text to find on the slide."),
                        "replace": text_arg("Text to write."),
                        "text": text_arg("The text to write."),
                        "after": {
                            "type": ["string", "integer"],
                            "description": "add_paragraph: the text it follows; add_slide: the slide.",
                        },
                        "level": integer_arg(&format!("Outline level, 0 to {}.", RULES.paragraph_level_max)),
                        "bold": toggle_arg(),
                        "italic": toggle_arg(),
                        "underline": toggle_arg(),
                        "strike": toggle_arg(),
                        "size": number_arg(&format!(
                            "Font size, {} points.",
                            RULES.slide_text_size_points.bounds()
                        )),
                        "color": color_arg("Text colour"),
                        "align": choice_arg(&pair_words(&RULES.slide_alignments), "Alignment."),
                        "image": image_arg(),
                        "headers": array_arg(
                            &scalar_arg(),
                            "add_table: the headings row.",
                        ),
                        "rows": array_arg(
                            &array_arg(&scalar_arg(), "A row of cells."),
                            "add_table: the rows, each an array of cells.",
                        ),
                        "x_fraction": number_arg(&format!(
                            "Across the slide, {} of its width.",
                            RULES.slide_position_fraction.bounds()
                        )),
                        "y_fraction": number_arg(&format!(
                            "Down the slide, {} of its height.",
                            RULES.slide_position_fraction.bounds()
                        )),
                        "width_fraction": number_arg(&format!(
                            "Width, {} of the slide's width.",
                            RULES.slide_size_fraction.bounds()
                        )),
                        "height_fraction": number_arg(&format!(
                            "Height, {} of the slide's height.",
                            RULES.slide_size_fraction.bounds()
                        )),
                        "title": text_arg("The slide's title."),
                        "bullets": array_arg(
                            &scalar_arg(),
                            &format!("The slide's bullets, at most {}.", RULES.bullets_max),
                        ),
                        "to": integer_arg("The slide it moves to."),
                    }),
                ),
            }),
        ),
        "pdf_merge" => super::action_entry_schema(
            "pdf_merge",
            "Merge PDFs into one new file.",
            &["paths"],
            &json!({ "paths": paths_arg(), "metadata": metadata_entry() }),
        ),
        "pdf_split" => super::action_entry_schema(
            "pdf_split",
            "Split a PDF, one output file per page entry.",
            &["path", "pages"],
            &json!({ "path": path_arg(), "pages": pages_arg(true), "metadata": metadata_entry() }),
        ),
        "pdf_rotate" => super::action_entry_schema(
            "pdf_rotate",
            "Add a rotation to a PDF's pages.",
            &["path", "degrees"],
            &json!({ "path": path_arg(), "degrees": degrees_arg(), "pages": pages_arg(false),
                     "metadata": metadata_entry() }),
        ),
        "pdf_crop" => super::action_entry_schema(
            "pdf_crop",
            "Crop a PDF page's visible area.",
            &["path", "area"],
            &json!({ "path": path_arg(), "area": page_area_arg(), "pages": pages_arg(false),
                     "metadata": metadata_entry() }),
        ),
        "pdf_resize" => super::action_entry_schema(
            "pdf_resize",
            "Resize a PDF page, scaling its content to fit.",
            &["path", "width", "height"],
            &json!({
                "path": path_arg(),
                "width": number_arg(&format!(
                    "Page width, {} points.",
                    RULES.dimension_points.bounds()
                )),
                "height": number_arg(&format!(
                    "Page height, {} points.",
                    RULES.dimension_points.bounds()
                )),
                "pages": pages_arg(false),
                "metadata": metadata_entry(),
            }),
        ),
        "pdf_text" => super::action_entry_schema(
            "pdf_text",
            "Draw text on a PDF's pages as page content.",
            &["path", "text"],
            &json!({
                "path": path_arg(),
                "text": text_arg("The text to draw."),
                "pages": pages_arg(false),
                "x": point_arg("X position"),
                "y": point_arg("Y position"),
                "size": number_arg(&format!(
                    "Font size, {} points.",
                    RULES.dimension_points.bounds()
                )),
                "color": color_arg("Text colour"),
                "stamp": bool_arg("Draw a box around the text."),
                "opacity": number_arg(&format!(
                    "Opacity, {}; unstated is solid.",
                    RULES.pdf_opacity.bounds()
                )),
                "rotate": number_arg(&format!(
                    "Rotation in degrees, within ±{}.",
                    RULES.pdf_point_abs_max
                )),
                "metadata": metadata_entry(),
            }),
        ),
        "pdf_image" => super::action_entry_schema(
            "pdf_image",
            "Place a PNG or JPEG on a PDF's pages.",
            &["path", "image"],
            &json!({
                "path": path_arg(),
                "image": pdf_image_arg(),
                "pages": pages_arg(false),
                "x": point_arg("X position"),
                "y": point_arg("Y position"),
                "width": placed_size_arg("Placed width"),
                "height": placed_size_arg("Placed height"),
                "metadata": metadata_entry(),
            }),
        ),
        "pdf_form_fill" => super::action_entry_schema(
            "pdf_form_fill",
            "Fill a PDF's form fields into a copy.",
            &["path", "values"],
            &json!({
                "path": path_arg(),
                "values": values_arg("form field"),
                "flatten": bool_arg("Bake the fields into the page content."),
                "metadata": metadata_entry(),
            }),
        ),
        "render" => super::action_entry_schema(
            "render",
            "Turn an SVG, one page of a PDF or Office document, an HTML file or an http(s) address \
             into a PNG.",
            &["path"],
            &json!({
                "path": text_arg(
                    "The file or address to render: an SVG, a PDF, a Word document, a workbook, a \
                     deck, an HTML file, or an http(s) address"
                ),
                "page": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "The 1-based page to render: required for a Word document, a \
                                    workbook or a deck (a deck's slides are its pages), and for a \
                                    PDF of more than one page — naming a page for any other input \
                                    is refused"
                },
            }),
        ),
        other => unreachable!("the schema lists exactly the dispatched actions: {other}"),
    }
}

/// A PDF position in points, bounded by the shared rules.
fn point_arg(what: &str) -> Value {
    number_arg(&format!(
        "{what} in points, within ±{}.",
        RULES.pdf_point_abs_max
    ))
}
fn degrees_arg() -> Value {
    integer_arg(&format!(
        "A multiple of {}, not a whole turn.",
        RULES.degrees_step
    ))
}

/// `area`: the fraction of what a page currently shows a `pdf_crop` keeps.
fn page_area_arg() -> Value {
    let side = |what: &str| number_arg(&format!("{what}, {}.", RULES.pdf_page_fraction.bounds()));
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["x", "y", "width", "height"],
        "properties": {
            "x": side("The left edge"),
            "y": side("The top edge"),
            "width": side("The width"),
            "height": side("The height"),
        },
        "description": "The area to keep, in fractions of the page's current visible area.",
    })
}

impl DocumentTool {
    /// The one dispatch both faces go through: `execute` renders it, and
    /// [`Tool::execute_answer`] hands it over with the partiality flag.
    async fn dispatch(&self, ws: &Workspace, args: Value) -> Result<super::ToolAnswer> {
        let args = normalize_call(&args)?;
        let action = super::get_str(&args, "action")?;
        // Only a real action is checked against its schema entry; an unknown one keeps
        // its own refusal below.
        if ACTIONS.contains(&action) {
            require_declared_arguments(action, &args)?;
        }
        let output = super::output_directory(ws, GENERATED_DIR);
        match action {
            "create" => self.create(ws, &args, &output).await,
            "fill_template" => self.fill_template(ws, &args, &output).await,
            "docx_edit" => self.edit(ws, &args, &output, Family::Docx).await,
            "xlsx_edit" => self.edit(ws, &args, &output, Family::Xlsx).await,
            "pptx_edit" => self.edit(ws, &args, &output, Family::Pptx).await,
            "pdf_merge" => self.pdf_merge(ws, &args, &output).await,
            "pdf_split" => self.pdf_split(ws, &args, &output).await,
            "pdf_rotate" => self.pdf_rotate(ws, &args, &output).await,
            "pdf_crop" => self.pdf_crop(ws, &args, &output).await,
            "pdf_resize" => self.pdf_resize(ws, &args, &output).await,
            "pdf_text" => self.pdf_text(ws, &args, &output).await,
            "pdf_image" => self.pdf_image(ws, &args, &output).await,
            "pdf_form_fill" => self.pdf_form_fill(ws, &args, &output).await,
            "render" => self.render(ws, &args, &output).await,
            other => anyhow::bail!(
                "usage: unknown action \"{other}\" — hint: use {}",
                ACTIONS.join(", ")
            ),
        }
    }

    /// `create` — a fresh document from content blocks or sheets.
    async fn create(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let format = super::get_str(args, "format")?;
        if !SUPPORTED_FORMATS.contains(&format) {
            anyhow::bail!(
                "usage: unknown format \"{format}\" — hint: use {}",
                SUPPORTED_FORMATS.join(", ")
            );
        }
        let metadata = opt_metadata(args)?;
        if metadata.is_some() && format != "pdf" {
            anyhow::bail!(
                "usage: a {format} file carries no PDF description — hint: pass \"metadata\" only \
                 for format \"pdf\""
            );
        }
        let mut values = json!({ "format": format });
        set_metadata(&mut values, metadata);
        // A running header or footer is a document's own — a presentation, a workbook and
        // this tool's PDF have none, so one named for them is refused rather than dropped.
        for (key, what) in [
            ("header", "a running header"),
            ("footer", "a running footer"),
        ] {
            let Some(text) = super::get_opt_str_strict(args, key)? else {
                continue;
            };
            if format != "docx" {
                anyhow::bail!(
                    "usage: \"{key}\" is {what}, and only a .docx has one — hint: leave it out \
                     for format \"{format}\""
                );
            }
            // A blank one is a header the reader never sees: refused, as a blank link text
            // and a blank footnote are.
            require_visible(
                &format!("\"{key}\""),
                text,
                &format!("give its text, or leave \"{key}\" out"),
            )?;
            values[key] = json!(text);
        }
        // A slide size is a presentation's own; the page of a document or a PDF is not
        // choosable, so a `size` named for one is refused rather than dropped.
        let size = super::get_opt_str_strict(args, "size")?;
        if let Some(size) = size {
            if format != "pptx" {
                anyhow::bail!(
                    "usage: \"size\" is a slide size, and only format \"pptx\" has slides — \
                     hint: pass \"size\" only for format \"pptx\""
                );
            }
            let sizes = pptx_size_words();
            if !sizes.contains(&size) {
                anyhow::bail!(
                    "usage: unknown slide size \"{size}\" — hint: use {}",
                    listed(&sizes)
                );
            }
            values["size"] = json!(size);
        }
        if format == "xlsx" {
            // Content blocks passed beside a workbook's `sheets` would be dropped in silence,
            // so they are refused.
            if args.get("content").is_some_and(|value| !value.is_null()) {
                anyhow::bail!(
                    "usage: \"content\" is not used for format \"xlsx\" — hint: pass \"sheets\" to \
                     write a spreadsheet"
                );
            }
            values["sheets"] = resolve_sheets(args)?;
        } else {
            if args.get("sheets").is_some_and(|value| !value.is_null()) {
                anyhow::bail!(
                    "usage: \"sheets\" is not used for format \"{format}\" — hint: pass \"content\" \
                     to write a {format} document"
                );
            }
            values["content"] = resolve_content(ws, args, format, self.access).await?;
        }
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &format!("{}_{}", default_base(format), crate::util::unix_millis()),
        );
        let (base, path) = reserve(output, &base, format).await?;
        let request = operation_request("create", &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "created")
            .await
    }

    /// `fill_template` — a copy of the user's own sample with `{name}` placeholders replaced.
    async fn fill_template(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (sample, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let values = require_values(args, "placeholder")?;
        require_scalar_values(&values)?;
        // The engine's `format` is the sample's FAMILY — a workbook has its own cell-wise
        // filler, a document and a presentation go through the template library — and the
        // sample's own bytes must hold it: another family, an old binary or an encrypted
        // package is refused here, before the engine runs.
        let family = require_sample_family(&sample).await?;
        let extension = copy_extension(&sample, family);
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&sample, "filled"),
        );
        let (base, path) = reserve(output, &base, &extension).await?;
        let values = json!({
            "template": sample.to_string_lossy(),
            "format": family.as_str(),
            "values": values,
        });
        let request = operation_request("fill_template", &values, output, &base);
        self.deliver(
            request,
            std::slice::from_ref(&path),
            "filled the sample into",
        )
        .await
    }

    /// `docx_edit`/`xlsx_edit`/`pptx_edit` — a surgical edit of one family's package
    /// into a new file.
    async fn edit(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
        family: Family,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        // The bytes decide what the file is, never its name: another family, a PDF, a
        // container that is no document and an old binary `.doc`/`.xls`/`.ppt` are each
        // refused naming what they are, and a genuinely encrypted package is the password verdict.
        require_edit_family(&input, family).await?;
        let mut edits = validate_edits(family, args)?;
        // Every family's `add_image` resolves its picture path before the engine sees it.
        resolve_edit_images(ws, &mut edits, self.access).await?;
        let extension = copy_extension(&input, family);
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "edited"),
        );
        let (base, path) = reserve(output, &base, &extension).await?;
        let values = json!({
            "input": input.to_string_lossy(),
            "edits": edits,
        });
        let request =
            operation_request(&format!("{}_edit", family.as_str()), &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "edited")
            .await
    }

    /// `pdf_merge` — every input's pages, in order, in one file.
    async fn pdf_merge(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let paths = super::get_str_array(args, "paths")?;
        let metadata = opt_metadata(args)?;
        if paths.len() < 2 {
            anyhow::bail!(
                "usage: `paths` needs at least 2 PDFs to merge, got {} — hint: pass two or \
                 more PDF paths",
                paths.len()
            );
        }
        if paths.len() > MAX_MERGE_INPUTS {
            anyhow::bail!(
                "usage: `paths` holds {} files, more than one merge takes (limit \
                 {MAX_MERGE_INPUTS}) — hint: merge them in batches",
                paths.len()
            );
        }
        let mut inputs = Vec::with_capacity(paths.len());
        // The engine decodes every input at once, so the size of the whole call is bounded.
        let mut total = 0u64;
        for path in &paths {
            let (resolved, size) = resolve_input(ws, path, self.access).await?;
            total += size;
            inputs.push(resolved);
        }
        if total > MAX_MERGE_BYTES {
            anyhow::bail!(
                "usage: `paths` totals {} MB, more than one merge takes (limit {} MB) — hint: \
                 merge them in batches",
                megabytes(total),
                megabytes(MAX_MERGE_BYTES)
            );
        }
        // Every argument is read before anything is reserved, and the content
        // verdict comes with them: a merge of anything but PDFs is refused here,
        // naming what each input really holds.
        for input in &inputs {
            require_pdf(input).await?;
        }
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&inputs[0], "merged"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let mut values = json!({ "inputs": path_strings(&inputs) });
        set_metadata(&mut values, metadata);
        let request = operation_request("pdf_merge", &values, output, &base);
        self.deliver(
            request,
            std::slice::from_ref(&path),
            "merged the files into",
        )
        .await
    }

    /// `pdf_split` — one file per page selection.
    async fn pdf_split(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let groups = split_groups(args)?;
        let metadata = opt_metadata(args)?;
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            crate::util::name_stem(&file_name_of(&input)),
        );
        // The engine derives one name per part from the base, so the whole set is proved free
        // under one base before the call.
        let (base, outputs) = reserve_parts(output, &base, groups.len(), "pdf").await?;
        let mut values = json!({
            "input": input.to_string_lossy(),
            "groups": groups,
        });
        set_metadata(&mut values, metadata);
        let request = operation_request("pdf_split", &values, output, &base);
        self.deliver(request, &outputs, "split the file into").await
    }

    async fn pdf_rotate(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let degrees = match super::get_opt_i64(args, "degrees")? {
            // Reduced here so the request carries a bounded value: a rotation IS its angle
            // modulo 360, and a caller can send one as large as an i64 allows.
            Some(degrees) if degrees % RULES.degrees_step == 0 && degrees.rem_euclid(360) != 0 => {
                degrees.rem_euclid(360)
            }
            Some(degrees) if degrees % RULES.degrees_step == 0 => anyhow::bail!(
                "usage: {degrees} degrees would leave the pages as they are — hint: use a \
                 multiple of {} below a full turn",
                RULES.degrees_step
            ),
            Some(_) => anyhow::bail!(
                "usage: \"degrees\" must be a multiple of {}",
                RULES.degrees_step
            ),
            None => anyhow::bail!(
                "usage: missing required argument \"degrees\" — hint: pass a multiple of {} below a \
                 full turn",
                RULES.degrees_step
            ),
        };
        // Every argument is checked before anything is reserved: a call the tool
        // refuses must not leave an empty output file behind.
        let mut values = json!({
            "input": input.to_string_lossy(),
            "degrees": degrees,
        });
        values["pages"] = opt_pages(args)?.engine_value();
        set_metadata(&mut values, opt_metadata(args)?);
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "rotated"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let request = operation_request("pdf_rotate", &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "rotated")
            .await
    }

    async fn pdf_crop(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let area = require_page_area(args)?;
        let mut values = json!({
            "input": input.to_string_lossy(),
            "area": area,
        });
        values["pages"] = opt_pages(args)?.engine_value();
        set_metadata(&mut values, opt_metadata(args)?);
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "cropped"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let request = operation_request("pdf_crop", &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "cropped")
            .await
    }

    async fn pdf_resize(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let mut values = json!({
            "input": input.to_string_lossy(),
        });
        set_positive_number(&mut values, args, "width", &RULES.dimension_points)?;
        set_positive_number(&mut values, args, "height", &RULES.dimension_points)?;
        // A side left out is not "keep the page's own": a resize always names the page it makes.
        if let Some(missing) = ["width", "height"]
            .into_iter()
            .find(|side| values.get(*side).is_none())
        {
            anyhow::bail!(
                "usage: missing required argument \"{missing}\" — a resize names both sides — \
                 hint: give both \"width\" and \"height\" in points"
            );
        }
        values["pages"] = opt_pages(args)?.engine_value();
        set_metadata(&mut values, opt_metadata(args)?);
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "resized"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let request = operation_request("pdf_resize", &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "resized")
            .await
    }

    /// `pdf_text` — draw text (optionally stamped and rotated) on the pages.
    async fn pdf_text(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let text = super::get_str(args, "text")?;
        let mut values = json!({
            "input": input.to_string_lossy(),
            "text": text,
        });
        values["pages"] = opt_pages(args)?.engine_value();
        set_number(&mut values, args, "x")?;
        set_number(&mut values, args, "y")?;
        set_positive_number(&mut values, args, "size", &RULES.dimension_points)?;
        set_bounded_number(
            &mut values,
            args,
            "opacity",
            &RULES.pdf_opacity,
            "give a fraction just above zero",
        )?;
        set_number(&mut values, args, "rotate")?;
        if let Some(color) = super::get_opt_str_strict(args, "color")? {
            // A pdf argument is named quoted, as the neighbouring refusals do.
            require_hex_color("\"color\"", color)?;
            values["color"] = json!(color);
        }
        if let Some(stamp) = super::get_opt_bool(args, "stamp")? {
            values["stamp"] = json!(stamp);
        }
        set_metadata(&mut values, opt_metadata(args)?);
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "text"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let request = operation_request("pdf_text", &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "stamped text into")
            .await
    }

    /// `pdf_image` — place a PNG/JPEG on the pages.
    async fn pdf_image(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let (image, _) = resolve_input(ws, super::get_str(args, "image")?, self.access).await?;
        ensure_picture(&image, &pdf_pictures())?;
        let mut values = json!({
            "input": input.to_string_lossy(),
            "image": image.to_string_lossy(),
        });
        values["pages"] = opt_pages(args)?.engine_value();
        set_number(&mut values, args, "x")?;
        set_number(&mut values, args, "y")?;
        set_positive_number(&mut values, args, "width", &RULES.dimension_points)?;
        set_positive_number(&mut values, args, "height", &RULES.dimension_points)?;
        set_metadata(&mut values, opt_metadata(args)?);
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "image"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let request = operation_request("pdf_image", &values, output, &base);
        self.deliver(
            request,
            std::slice::from_ref(&path),
            "inserted the image into",
        )
        .await
    }

    /// `pdf_form_fill` — fill a PDF's AcroForm fields.
    async fn pdf_form_fill(
        &self,
        ws: &Workspace,
        args: &Value,
        output: &Path,
    ) -> Result<super::ToolAnswer> {
        let (input, _) = resolve_input(ws, super::get_str(args, "path")?, self.access).await?;
        let values = require_values(args, "form field")?;
        require_scalar_values(&values)?;
        // Every argument is read before anything is reserved: a call the tool
        // refuses must not leave an empty output file behind.
        let flatten = super::get_bool(args, "flatten", false)?;
        let metadata = opt_metadata(args)?;
        require_pdf(&input).await?;
        let base = sanitize_base(
            super::get_opt_str_strict(args, "file_name")?,
            &input_base(&input, "filled"),
        );
        let (base, path) = reserve(output, &base, "pdf").await?;
        let mut values = json!({
            "input": input.to_string_lossy(),
            "values": values,
            "flatten": flatten,
        });
        set_metadata(&mut values, metadata);
        let request = operation_request("pdf_form_fill", &values, output, &base);
        self.deliver(request, std::slice::from_ref(&path), "filled the form into")
            .await
    }

    /// `render` — an SVG, a page of a PDF, of a Word document, of a workbook or of a deck, an HTML
    /// page or an address as a PNG picture.
    ///
    /// `_output` is the tool's generated directory, which `save_generated_file` picks for itself.
    async fn render(
        &self,
        ws: &Workspace,
        args: &Value,
        _output: &Path,
    ) -> Result<super::ToolAnswer> {
        let path = super::get_str(args, "path")?;
        let page = super::get_opt_u64(args, "page")?;
        // The renderer holds its own input gate — the 10 MB one — rather than this tool's 50 MB
        // conversion ceiling: nothing here is loaded by this tool.
        let picture = super::render::picture(ws, self.access, path, page, None).await?;
        let output = super::save_generated_file(ws, &picture, "rendered", "png").await?;
        Ok(super::ToolAnswer::done(self.format_media_result(&output)))
    }

    /// Run one prepared operation and turn its result into the reply: verify every output exists,
    /// describe it and list its `[FILE:…]` markers.
    ///
    /// The outputs are held for the whole call ([`Claim`]), so no other call in this process writes
    /// them, and a failure removes only files this call made. A refusal the caller can fix is the
    /// tool's own `usage:` sentence and leaves them alone: the engine writes create-new and removes
    /// what it wrote when it fails, so a name it found taken is an earlier call's file.
    async fn deliver(
        &self,
        request: Request,
        outputs: &[PathBuf],
        prefix: &str,
    ) -> Result<super::ToolAnswer> {
        // The engine is synchronous and contains its own panics; it runs on a blocking thread so a
        // long write never holds the caller's turn, and under the document bound the reading half
        // already holds, so a burst of writes cannot multiply peak memory.
        let _permit = crate::document::DOCUMENT_CONVERSIONS.acquire().await;
        let _claim = Claim::take(outputs)?;
        let outcome = match tokio::task::spawn_blocking(move || execute(&request)).await {
            Ok(outcome) => outcome,
            Err(_died) => {
                remove_files(outputs).await;
                return Err(super::internal_fault(
                    "the document engine failed on this call",
                ));
            }
        };
        if let Some(failure) = outcome.failure {
            return Err(if failure.is_usage() {
                anyhow::anyhow!("usage: {}", failure.reason)
            } else {
                remove_files(outputs).await;
                super::internal_fault(&failure.reason)
            });
        }
        let Ok(sizes) = reported_sizes(&outcome, outputs).await else {
            remove_files(outputs).await;
            return Err(super::internal_fault(
                "the document engine did not write every file it was asked for",
            ));
        };

        let names: Vec<String> = outputs.iter().map(|path| file_name_of(path)).collect();
        let mut text = describe(prefix, &names, &sizes);
        if !outcome.missing.is_empty() {
            text = super::with_note(
                &text,
                &format!(
                    "[no values for these placeholders, left unchanged: {}]",
                    outcome.missing.join(", ")
                ),
            );
        }
        // The embedded font draws an unknown character as a blank box, so the answer says
        // what the engine could not draw is missing from the file.
        if !outcome.unsupported.is_empty() {
            let listed = outcome
                .unsupported
                .iter()
                .take(UNSUPPORTED_NOTE_MAX)
                .map(|character| format!("'{}'", character.escape_debug()))
                .collect::<Vec<_>>()
                .join(" ");
            let more = outcome
                .unsupported
                .len()
                .saturating_sub(UNSUPPORTED_NOTE_MAX);
            let characters = if more == 0 {
                listed
            } else {
                format!("{listed} and {more} more")
            };
            text = super::with_note(
                &text,
                &format!("[missing from the file, the embedded font cannot draw: {characters}]"),
            );
        }
        // Only a template fill can say this, and the engine's own count is what makes it a
        // fact: a copy cannot be compared with its sample, the engine re-serialising parts. The
        // count covers only the parts the filler rewrites — a chart label, a comment or a
        // footnote is outside it.
        if outcome.placeholders == Some(0) {
            text = super::with_note(
                &text,
                "[no {name} placeholders in the parts this operation rewrites — nothing was \
                 substituted; the copy is unchanged]",
            );
        }
        // Each note is the engine's own already-bracketed caveat about the input or about how
        // a part was carried over, appended verbatim; whether work is MISSING is the engine's
        // own loss list, never this text.
        for note in &outcome.notes {
            text = super::with_note(&text, note);
        }
        for path in outputs {
            text.push('\n');
            text.push_str(&self.format_media_result(path));
        }
        // `missing`, `unsupported`, `placeholders == Some(0)` and a reported loss are what
        // make part of the answer a shortfall.
        let partial = !outcome.losses.is_empty()
            || !outcome.missing.is_empty()
            || !outcome.unsupported.is_empty()
            || outcome.placeholders == Some(0);
        Ok(if partial {
            super::ToolAnswer::partial(text)
        } else {
            super::ToolAnswer::done(text)
        })
    }
}

/// Resolve a model-supplied input path under `access`, requiring a regular file the engine
/// can load whole; its length comes back too, so no caller stats it twice.
async fn resolve_input(ws: &Workspace, path: &str, access: PathAccess) -> Result<(PathBuf, u64)> {
    let resolved = super::path::resolve_read_target(ws.as_path(), path, access).await?;
    let meta = tokio::fs::metadata(&resolved)
        .await
        .with_context(|| format!("cannot read {}", resolved.display()))?;
    if !meta.is_file() {
        anyhow::bail!(
            "usage: {} is not a file — hint: pass the path of a file",
            resolved.display()
        );
    }
    // The product's own conversion limit, not a transfer limit: the engine loads an input
    // whole, and an oversized one would end as a killed run blamed on the product.
    if meta.len() > crate::util::FILE_MAX_BYTES {
        anyhow::bail!(
            "usage: {} is over the {} MB limit for a document operation, got {} — hint: shrink \
             the file and retry",
            resolved.display(),
            megabytes(crate::util::FILE_MAX_BYTES),
            super::listing::human_readable_size(meta.len())
        );
    }
    Ok((resolved, meta.len()))
}

/// What the engine makes of the file at `path`, from its own bytes: the content decides first and
/// the name only what the content cannot. The whole-file read and the container parse run on a
/// blocking thread under the document bound, so a third-party reader's panic costs the call rather
/// than the caller's turn.
async fn kind_of(path: &Path) -> Result<Kind> {
    let owned = path.to_owned();
    let name = file_name_of(path);
    match crate::document::run_document_parse(move || detect(&owned, &name)).await {
        Some(Ok(kind)) => Ok(kind),
        Some(Err(error)) => anyhow::bail!(
            "usage: {} could not be read ({error}) — hint: retry it, or check the file is intact",
            file_name_of(path)
        ),
        None => anyhow::bail!(
            "usage: {} could not be read — hint: retry it, or check the file is intact",
            file_name_of(path)
        ),
    }
}

/// The verdict a genuinely encrypted input gets whatever its name says; `wanted` lets the
/// refusal name what a password-free copy is for in the caller's own voice.
fn password_refusal(path: &Path, wanted: Wanted) -> anyhow::Error {
    anyhow::anyhow!(
        "usage: {} is password-protected — hint: remove the protection, save an unprotected copy \
         and {}",
        file_name_of(path),
        wanted.unprotected()
    )
}

/// The middle clause of a refusal: the file's real format when its bytes name one;
/// otherwise a package name means unreadable, and any other name means no document.
fn real_clause(real: Option<RealFormat>, path: &Path) -> String {
    if let Some(format) = real {
        return format!("which is really {}", format.phrase());
    }
    family_of(path).map_or_else(
        || "which is not a Word, Excel, PowerPoint or PDF document".to_owned(),
        |family| {
            format!(
                "which is {}",
                document_engine::vocabulary::vocabulary().marks.format(
                    "reason_corrupt_or_unsupported",
                    &[("extension", family.as_str())]
                )
            )
        },
    )
}

/// What a refusal names a file as: the one mapping from the engine's [`Kind`] to the three kinds
/// every refusal sentence is written against.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RealFormat {
    Pdf,
    Package(Family),
    /// An old binary `.doc`/`.xls`/`.ppt`, as a refusal names it.
    Legacy(&'static str),
}

impl RealFormat {
    /// The format `kind` is, or `None` for a file that names none.
    fn of(kind: Kind) -> Option<Self> {
        match kind {
            Kind::Pdf => Some(Self::Pdf),
            Kind::Docx => Some(Self::Package(Family::Docx)),
            Kind::Xlsx => Some(Self::Package(Family::Xlsx)),
            Kind::Pptx => Some(Self::Package(Family::Pptx)),
            Kind::LegacyDoc => Some(Self::Legacy("an old .doc file")),
            Kind::LegacyXls => Some(Self::Legacy("an old .xls file")),
            Kind::LegacyPpt => Some(Self::Legacy("an old .ppt file")),
            Kind::Encrypted | Kind::PlainText | Kind::Unsupported | Kind::Unreadable => None,
        }
    }

    /// What it is, as a refusal names it.
    fn phrase(self) -> &'static str {
        match self {
            Self::Pdf => "a PDF",
            Self::Package(Family::Docx) => "a .docx package",
            Self::Package(Family::Xlsx) => "an .xlsx package",
            // A PDF is never a package, so its spelling here is a refusal's own, unreachable
            // through the engine's verdicts — and a .pptx package is the one left.
            Self::Package(Family::Pptx | Family::Pdf) => "a .pptx package",
            Self::Legacy(phrase) => phrase,
        }
    }
}

/// What the caller's action can do with a file of its own family: which door to point
/// the caller at, and what the old formats are owed.
#[derive(Clone, Copy)]
enum Wanted {
    /// One of the three editable packages: a caller that works on files, like `Self::Pdf`.
    Package,
    Sample,
    /// A PDF, for the actions that work on one; a real PDF is never refused for it.
    Pdf,
}

impl Wanted {
    const fn verb(self) -> &'static str {
        match self {
            Self::Package => "edited",
            Self::Sample => "filled",
            Self::Pdf => "written",
        }
    }

    /// What the old formats' sentence tells the caller to convert the file to.
    const fn convert(self) -> &'static str {
        match self {
            Self::Pdf => "save it as a PDF first",
            Self::Package | Self::Sample => "save it as one of the OOXML families first",
        }
    }

    /// What a wrong-family PDF is owed: a caller that fills cannot fill pages, so it is
    /// pointed at the one action that fills a PDF's own fields.
    const fn pdf(self) -> &'static str {
        match self {
            Self::Sample => "a PDF's form fields are filled with pdf_form_fill",
            Self::Package | Self::Pdf => {
                "a PDF's own actions are pdf_merge, pdf_split, pdf_rotate, pdf_crop, pdf_resize, \
                 pdf_text, pdf_image and pdf_form_fill"
            }
        }
    }

    /// What the password refusal tells the caller to save a password-free copy as, in this
    /// action's own voice.
    const fn unprotected(self) -> &'static str {
        match self {
            Self::Package => "edit that",
            Self::Sample => "fill that",
            Self::Pdf => "convert it to a PDF",
        }
    }
}

/// The advice a wrong-family refusal ends with: another OOXML package points at the action
/// that edits it, an old-format file keeps the sentence the old formats are owed, and a file
/// that names no format is passed as what the action takes.
fn wrong_family_advice(real: Option<RealFormat>, takes: &str, wanted: Wanted) -> String {
    match real {
        Some(RealFormat::Package(family)) => match wanted {
            Wanted::Package => format!("use {}_edit to edit it", family.as_str()),
            // A package a fill can fill is filled, so the package it is refused is one whose
            // name disagrees with its bytes.
            Wanted::Sample => "rename it to match its content".to_owned(),
            Wanted::Pdf => "convert it to a PDF first".to_owned(),
        },
        Some(RealFormat::Legacy(_)) => old_format_advice(wanted),
        Some(RealFormat::Pdf) => wanted.pdf().to_owned(),
        None => format!("pass {takes}"),
    }
}

/// The sentence the old binary formats are owed — read, but never written — in the
/// caller's own verb.
fn old_format_advice(wanted: Wanted) -> String {
    format!(
        "an old .doc/.xls/.ppt file is read but never {}; {}",
        wanted.verb(),
        wanted.convert()
    )
}

/// The refusal an input of the wrong family is owed: `what` the action takes, `takes` the
/// short form a hint carries, `kind` what the bytes hold and `wanted` what the action would
/// have done. The verdict follows the bytes; the name is consulted only for bytes that are
/// no document.
fn wrong_family(what: &str, takes: &str, path: &Path, kind: Kind, wanted: Wanted) -> anyhow::Error {
    // The password verdict is owed whatever the action asked: every sentence below names a
    // format, and an encrypted file's own is not one the caller can act on.
    if kind == Kind::Encrypted {
        return password_refusal(path, wanted);
    }
    let format = RealFormat::of(kind);
    anyhow::anyhow!(
        "usage: {what}, got {}, {} — hint: {}",
        file_name_of(path),
        real_clause(format, path),
        wrong_family_advice(format, takes, wanted)
    )
}

/// Require an edit input to be the package family its action edits, from its bytes: another
/// family, a PDF, no document and an old binary `.doc`/`.xls`/`.ppt` are each named for what
/// they are, and an encrypted package gets the password verdict.
async fn require_edit_family(path: &Path, family: Family) -> Result<()> {
    let kind = kind_of(path).await?;
    if RealFormat::of(kind) == Some(RealFormat::Package(family)) {
        return Ok(());
    }
    let accepted = match family {
        Family::Docx => "a .docx/.docm file",
        Family::Xlsx => "a .xlsx/.xlsm file",
        Family::Pptx => "a .pptx/.pptm file",
        Family::Pdf => "a PDF",
    };
    Err(wrong_family(
        &format!("{}_edit edits only {accepted}", family.as_str()),
        accepted,
        path,
        kind,
        Wanted::Package,
    ))
}

/// The family a fill treats `sample` as: the family its NAME claims — that picks the filler,
/// the copy's extension and the file the copy is compared against — which the bytes must be.
/// A package one rename away is refused with the name it needs.
async fn require_sample_family(sample: &Path) -> Result<Family> {
    let kind = kind_of(sample).await?;
    let format = RealFormat::of(kind);
    if let Some(RealFormat::Package(family)) = format
        && family_of(sample) == Some(family)
    {
        return Ok(family);
    }
    let accepted = "a .docx/.docm, .pptx/.pptm or .xlsx/.xlsm sample";
    let what = if matches!(format, Some(RealFormat::Package(_))) {
        "the sample's name must be the family its bytes are".to_owned()
    } else {
        format!("a sample must be {accepted}")
    };
    Err(wrong_family(&what, accepted, sample, kind, Wanted::Sample))
}

/// Require a `pdf_*` input to really be a PDF, from its own bytes: a valid PDF under a
/// non-PDF name keeps working, and anything else is refused naming what it holds.
async fn require_pdf(path: &Path) -> Result<()> {
    let kind = kind_of(path).await?;
    if kind == Kind::Pdf {
        return Ok(());
    }
    Err(wrong_family(
        "the input must be a PDF",
        "a PDF",
        path,
        kind,
        Wanted::Pdf,
    ))
}

/// Validate and normalize one family's `edits`, refusing every shape the engine would fail on
/// before the engine runs; returns the array the request carries.
fn validate_edits(family: Family, args: &Value) -> Result<Value> {
    let names = edit_op_fields(family)
        .iter()
        .map(|(op, _)| *op)
        .collect::<Vec<_>>();
    let edits = match args.get("edits") {
        Some(Value::Array(edits)) if !edits.is_empty() => edits,
        Some(Value::Array(_)) => {
            anyhow::bail!("usage: \"edits\" is empty — hint: name at least one edit")
        }
        Some(v) => return Err(super::wrong_type("edits", "an array", v)),
        None => anyhow::bail!(
            "usage: missing required argument \"edits\" — hint: pass a JSON array of edit objects, \
             e.g. [{{\"op\": \"replace_text\", \"find\": \"…\", \"replace\": \"…\"}}]"
        ),
    };
    if edits.len() > RULES.edits_max {
        anyhow::bail!(
            "usage: {} edits is more than one call takes (limit {}) — hint: split them across \
             calls",
            edits.len(),
            RULES.edits_max
        );
    }
    let mut out = Vec::with_capacity(edits.len());
    for (index, edit) in edits.iter().enumerate() {
        let at = format!("edits[{index}]");
        let Some(object) = edit.as_object() else {
            anyhow::bail!("usage: {at} must be an object — hint: give every edit an \"op\"");
        };
        let Some(op) = object.get("op").and_then(Value::as_str) else {
            anyhow::bail!("usage: {at} has no \"op\" — hint: use {}", names.join(", "));
        };
        if !names.contains(&op) {
            anyhow::bail!(
                "usage: unknown {} edit \"{op}\" — hint: use {}",
                family.as_str(),
                names.join(", ")
            );
        }
        out.push(validate_edit(family, edit, object, op, &at)?);
    }
    Ok(Value::Array(out))
}

/// Validate one edit: an xlsx `set_cell`'s formula is normalized to its text, every other
/// family's edit passes through, and a `null` field is dropped from all three.
fn validate_edit(
    family: Family,
    edit: &Value,
    object: &serde_json::Map<String, Value>,
    op: &str,
    at: &str,
) -> Result<Value> {
    require_taken_keys(
        object,
        at,
        &format!("{} \"{op}\"", family.as_str()),
        op_fields(family, op),
        &["op"],
    )?;
    let validated = match family {
        Family::Docx => {
            validate_docx_edit(object, op, at)?;
            edit.clone()
        }
        Family::Xlsx => validate_xlsx_edit(edit, object, op, at)?,
        Family::Pptx => {
            validate_pptx_edit(object, op, at)?;
            edit.clone()
        }
        // No action edits a PDF package, so no edit list reaches here for one.
        Family::Pdf => edit.clone(),
    };
    Ok(without_nulls(validated))
}

/// `edit` with its null-valued keys dropped: the boundary reads a `null` as absent, and a
/// `format_text`'s `bold: null` would otherwise strip the run's own bold rather than leave it
/// alone. The drop reaches into object-valued fields' own keys; an array is left as it is.
/// Validation runs before the drop, so a `null` where a value is required is still refused.
fn without_nulls(edit: Value) -> Value {
    match edit {
        Value::Object(object) => Value::Object(
            object
                .into_iter()
                .filter(|(_, value)| !value.is_null())
                .map(|(key, value)| (key, without_nulls(value)))
                .collect(),
        ),
        other => other,
    }
}

/// One string field of an edit, bounded by the shared `edit_text_max`.
fn edit_string<'a>(
    object: &'a serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<Option<&'a str>> {
    match optional_string(object.get(key), at, key)? {
        Some(text) => {
            let length = text.chars().count();
            if length > RULES.edit_text_max {
                anyhow::bail!(
                    "usage: {at}.{key} must be at most {} characters, got {length} — hint: shorten \
                     the text",
                    RULES.edit_text_max
                );
            }
            Ok(Some(text))
        }
        None => Ok(None),
    }
}

/// Require an edit's string field to be present; an empty value is still a value, which is what
/// several ops accept.
fn edit_string_present<'a>(
    object: &'a serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<&'a str> {
    match edit_string(object, key, at)? {
        Some(text) => Ok(text),
        None => {
            anyhow::bail!("usage: {at} has no \"{key}\" — hint: give the edit its \"{key}\" text")
        }
    }
}

fn edit_string_non_empty<'a>(
    object: &'a serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<&'a str> {
    match edit_string(object, key, at)? {
        Some(text) if !text.is_empty() => Ok(text),
        _ => anyhow::bail!("usage: {at}.{key} must not be empty"),
    }
}

/// Require an optional string field, when present, to be a non-empty value.
fn require_optional_text(
    object: &serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<()> {
    match edit_string(object, key, at)? {
        Some("") => anyhow::bail!("usage: {at}.{key} must not be empty"),
        _ => Ok(()),
    }
}

/// One optional whole-number field of an edit; a negative, fractional or non-numeric value
/// is refused here.
fn edit_integer(
    object: &serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<Option<u64>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            super::wrong_type(&format!("{at}.{key}"), "a non-negative integer", value)
        }),
    }
}

/// One optional number field of an edit; a non-numeric or non-finite value is refused here.
fn edit_number(
    object: &serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<Option<f64>> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .map(Some)
            .ok_or_else(|| super::wrong_type(&format!("{at}.{key}"), "a number", value)),
    }
}

/// The docx edit vocabulary: text ops address the joined text of a paragraph's runs in the body.
fn validate_docx_edit(object: &serde_json::Map<String, Value>, op: &str, at: &str) -> Result<()> {
    match op {
        "replace_text" => {
            edit_string_non_empty(object, "find", at)?;
            edit_string_present(object, "replace", at)?;
        }
        "insert_text" => {
            edit_string_non_empty(object, "find", at)?;
            edit_string_non_empty(object, "insert", at)?;
            require_position(object, at)?;
        }
        "remove_text" | "remove_paragraph" => {
            edit_string_non_empty(object, "find", at)?;
        }
        "format_text" => {
            edit_string_non_empty(object, "find", at)?;
            require_format(object, at)?;
        }
        "format_paragraph" => {
            edit_string_non_empty(object, "find", at)?;
            require_paragraph_format(object, at)?;
        }
        "add_paragraph" => {
            edit_string_present(object, "text", at)?;
            require_optional_text(object, "after", at)?;
        }
        "add_image" => {
            edit_string_non_empty(object, "after", at)?;
            edit_string_non_empty(object, "image", at)?;
            require_span_number(
                object,
                "width",
                &RULES.dimension_points,
                "a picture's width in points",
                at,
            )?;
            require_span_number(
                object,
                "height",
                &RULES.dimension_points,
                "a picture's height in points",
                at,
            )?;
        }
        "add_table" => {
            edit_string_non_empty(object, "after", at)?;
            require_table(object, at, Some(RULES.table_columns_max))?;
        }
        _ => unreachable!("the op was checked against the family's vocabulary"),
    }
    Ok(())
}

/// Require an `insert_text`'s optional `position` to be `after` or `before`.
fn require_position(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    match optional_string(object.get("position"), at, "position")? {
        None | Some("after" | "before") => Ok(()),
        Some(position) => anyhow::bail!(
            "usage: {at}.position must be \"after\" or \"before\", got \"{position}\""
        ),
    }
}

/// Require each named toggle, when present and not null, to be a boolean; returns whether any
/// was stated.
fn require_toggles(
    object: &serde_json::Map<String, Value>,
    keys: &[&str],
    at: &str,
) -> Result<bool> {
    let mut any = false;
    for key in keys {
        match object.get(*key) {
            None | Some(Value::Null) => {}
            Some(Value::Bool(_)) => any = true,
            Some(v) => return Err(super::wrong_type(&format!("{at}.{key}"), "a boolean", v)),
        }
    }
    Ok(any)
}

/// Require an optional numeric field to sit inside `span`; `what` names the number in a refusal.
fn require_span_number(
    object: &serde_json::Map<String, Value>,
    key: &str,
    span: &Span,
    what: &str,
    at: &str,
) -> Result<()> {
    match edit_number(object, key, at)? {
        Some(number) if span.contains(number) => Ok(()),
        Some(number) => anyhow::bail!(
            "usage: {at}.{key} must be {}, got {number} — hint: {what}",
            span.bounds()
        ),
        None => Ok(()),
    }
}

/// Require an optional numeric field to sit inside `span`, reporting whether it was stated —
/// the "at least one property" test's count, read the way [`edit_number`] reads one.
fn require_stated_number(
    object: &serde_json::Map<String, Value>,
    key: &str,
    span: &Span,
    what: &str,
    at: &str,
) -> Result<bool> {
    require_span_number(object, key, span, what, at)?;
    Ok(stated(object, key))
}

/// Require a `format_text` to name at least one property, each the shape the engine writes: a
/// toggle, a point size inside the shared bound, or a colour.
fn require_format(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let mut any = require_toggles(object, &["bold", "italic", "underline", "strike"], at)?;
    any |= require_stated_number(
        object,
        "size",
        &RULES.text_size_points,
        "give a size in points",
        at,
    )?;
    any |= require_color(object, at)?;
    if !any {
        anyhow::bail!(
            "usage: {at} (format_text) needs at least one of bold, italic, underline, strike, \
             size or color — hint: a boolean toggles bold, italic, underline or strike, size is \
             in points and color is {} hex digits",
            RULES.color_digits
        );
    }
    Ok(())
}

/// Require a `format_paragraph` to name at least one property: an alignment word, a style, an
/// indent, a spacing, a line height, or a list (a kind with an optional level, or `false`).
fn require_paragraph_format(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let indent = "give an indent in points";
    let spacing = "give spacing in points";
    let mut any = require_alignment(
        object,
        "align",
        &pair_words(&RULES.paragraph_alignments),
        at,
    )?;
    // Nothing here can check that a named style exists; the engine resolves it and refuses an
    // unknown one.
    any |= require_name(object, "style", RULES.paragraph_style_max, at)?;
    for (key, span, what) in [
        ("indent_left", &RULES.paragraph_indent_points, indent),
        ("indent_right", &RULES.paragraph_indent_points, indent),
        ("indent_first_line", &RULES.paragraph_indent_points, indent),
        ("spacing_before", &RULES.paragraph_spacing_points, spacing),
        ("spacing_after", &RULES.paragraph_spacing_points, spacing),
        (
            "line_spacing",
            &RULES.paragraph_line_points,
            "give a line height in points",
        ),
    ] {
        any |= require_stated_number(object, key, span, what, at)?;
    }
    any |= require_list(object, at)?;
    require_list_level(object, at)?;
    if !any {
        anyhow::bail!(
            "usage: {at} (format_paragraph) needs at least one of align, style, indent_left, \
             indent_right, indent_first_line, spacing_before, spacing_after, line_spacing or \
             list — hint: name the property the paragraph is to take"
        );
    }
    Ok(())
}

/// Require an optional name-shaped field (a style, a font, a number format) to be a non-empty
/// string of at most `max` characters; reports whether it was stated.
fn require_name(
    object: &serde_json::Map<String, Value>,
    key: &str,
    max: usize,
    at: &str,
) -> Result<bool> {
    match edit_string(object, key, at)? {
        None => Ok(false),
        Some("") => anyhow::bail!("usage: {at}.{key} must not be empty"),
        Some(name) if name.chars().count() <= max => Ok(true),
        Some(name) => anyhow::bail!(
            "usage: {at}.{key} must be at most {max} characters, got {}",
            name.chars().count()
        ),
    }
}

/// Require an optional `format_paragraph` `list`: a word the shared rules state, or `false`
/// taking it away; reports whether the field was stated, the `false` included.
fn require_list(object: &serde_json::Map<String, Value>, at: &str) -> Result<bool> {
    let kinds = pair_words(&RULES.paragraph_lists);
    match object.get("list") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(false)) => Ok(true),
        Some(Value::String(kind)) if kinds.contains(&kind.as_str()) => Ok(true),
        Some(Value::String(kind)) => anyhow::bail!(
            "usage: {at}.list must be {}, or false to take the paragraph's list away, got \
             \"{kind}\"",
            listed(&kinds)
        ),
        Some(value) => Err(super::wrong_type(
            &format!("{at}.list"),
            "a list kind or false",
            value,
        )),
    }
}

/// Require an optional `format_paragraph` `level` to be inside the shared cap and to have a
/// list to belong to — a level beside no `list` names a depth there is none at.
fn require_list_level(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let Some(level) = edit_integer(object, "level", at)? else {
        return Ok(());
    };
    if !matches!(object.get("list"), Some(Value::String(_))) {
        anyhow::bail!(
            "usage: {at}.level needs a list to belong to — hint: name \"list\" as {} beside it",
            listed(&pair_words(&RULES.paragraph_lists))
        );
    }
    if level > u64::from(RULES.paragraph_level_max) {
        anyhow::bail!(
            "usage: {at}.level must be a whole number from 0 to {}, got {level}",
            RULES.paragraph_level_max
        );
    }
    Ok(())
}

/// A `format_cells`'s one target: a cell rectangle, a column's width or a row's height —
/// exclusive, so an edit naming two is refused rather than settled by precedence.
#[derive(Clone, Copy)]
enum FormatCellsTarget {
    Range,
    Column,
    Row,
}

impl FormatCellsTarget {
    fn key(self) -> &'static str {
        match self {
            Self::Range => "range",
            Self::Column => "column",
            Self::Row => "row",
        }
    }

    /// The formatting properties this target takes, and the keys an unknown one is refused against.
    fn attributes(self) -> &'static [&'static str] {
        match self {
            Self::Range => &[
                "font",
                "size",
                "bold",
                "italic",
                "underline",
                "strike",
                "color",
                "fill",
                "border",
                "align",
                "vertical",
                "wrap",
                "number_format",
            ],
            Self::Column => &["width_chars"],
            Self::Row => &["height_points"],
        }
    }

    /// Every key this target's edit takes: the sheet, the target itself and the properties
    /// it formats.
    fn keys(self) -> Vec<&'static str> {
        let mut keys = vec!["sheet", self.key()];
        keys.extend_from_slice(self.attributes());
        keys
    }
}

/// Whether an edit stated a field: a `null` is absent, as the whole boundary reads one.
fn stated(object: &serde_json::Map<String, Value>, key: &str) -> bool {
    !matches!(object.get(key), None | Some(Value::Null))
}

fn require_format_cells_target(
    object: &serde_json::Map<String, Value>,
    at: &str,
) -> Result<FormatCellsTarget> {
    let named = ["range", "column", "row"]
        .into_iter()
        .filter(|key| stated(object, key))
        .collect::<Vec<_>>();
    match named.as_slice() {
        [] => anyhow::bail!(
            "usage: {at} names no target — hint: name \"range\" (a cell or a range of cells), \
             \"column\" (a column's letters, for its width) or \"row\" (a 1-based row, for its \
             height)"
        ),
        ["range"] => Ok(FormatCellsTarget::Range),
        ["column"] => Ok(FormatCellsTarget::Column),
        ["row"] => Ok(FormatCellsTarget::Row),
        both => {
            let listed = both
                .iter()
                .map(|key| format!("\"{key}\""))
                .collect::<Vec<_>>()
                .join(" and ");
            anyhow::bail!(
                "usage: {at} names more than one target ({listed}) — hint: an edit formats one of \
                 \"range\", \"column\" or \"row\""
            )
        }
    }
}

/// The corners an A1 range names, inside the sheet's grid; `what` names the field in a refusal.
fn range_corners(range: &str, what: &str) -> Result<((u32, u32), (u32, u32))> {
    let mut corners = range.split(':');
    let first = corners.next().unwrap_or_default();
    let second = corners.next();
    if corners.next().is_some() {
        anyhow::bail!(
            "usage: {what} must be a cell or a rectangular range like B2:D2, got \"{range}\""
        );
    }
    let first = check_cell_address(first, what)?;
    let second = match second {
        Some(second) => check_cell_address(second, what)?,
        None => first,
    };
    Ok((first, second))
}

/// Require a `format_cells` `range` to be a cell or a rectangle inside the sheet's grid, at
/// most `format_cells_max` cells: the engine writes it out cell by cell.
fn require_format_cells_range(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let field = format!("{at}.range");
    let range = edit_string_non_empty(object, "range", at)?;
    let ((first_row, first_column), (last_row, last_column)) = range_corners(range, &field)?;
    let rows = u64::from(last_row.abs_diff(first_row)) + 1;
    let columns = u64::from(last_column.abs_diff(first_column)) + 1;
    let cells = rows * columns;
    if cells > RULES.format_cells_max as u64 {
        anyhow::bail!(
            "usage: {field} \"{range}\" holds {cells} cells, more than one edit formats ({}) — \
             hint: name the rows and columns you mean",
            RULES.format_cells_max
        );
    }
    Ok(())
}

/// Require `range` to name one merge: two corners in either order inside the grid, covering
/// at least two cells. Overlap is the engine's to refuse.
fn require_merge_text(range: &str, what: &str) -> Result<()> {
    let ((first_row, first_column), (last_row, last_column)) = range_corners(range, what)?;
    let cells = (u64::from(last_row.abs_diff(first_row)) + 1)
        * (u64::from(last_column.abs_diff(first_column)) + 1);
    if cells < 2 {
        anyhow::bail!(
            "usage: {what} \"{range}\" covers one cell, and a merge needs at least two — hint: name \
             a range like A1:B2"
        );
    }
    Ok(())
}

fn require_merge_range(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let range = edit_string_non_empty(object, "range", at)?;
    require_merge_text(range, &format!("{at}.range"))
}

/// Require an optional colour to be the shape the engine parses (see [`require_hex_color`]);
/// reports whether it was stated.
fn require_color(object: &serde_json::Map<String, Value>, at: &str) -> Result<bool> {
    match optional_string(object.get("color"), at, "color")? {
        None => Ok(false),
        Some(color) => {
            require_hex_color(&format!("{at}.color"), color)?;
            Ok(true)
        }
    }
}

/// Require an optional `format_cells` `fill`: a colour, or `false` taking the fill away.
fn require_fill(object: &serde_json::Map<String, Value>, at: &str) -> Result<bool> {
    match object.get("fill") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(false)) => Ok(true),
        Some(Value::Bool(true)) => anyhow::bail!(
            "usage: {at}.fill must be a colour or false — hint: false takes the cell's fill away, \
             and a fill cannot be named without its colour"
        ),
        Some(Value::String(color)) => {
            // The colour is refused with the shared message, naming "none" beside it: the
            // spelling a caller reaches for when they mean "take the fill away".
            require_hex_color(&format!("{at}.fill"), color).map_err(|color_error| {
                anyhow::anyhow!("{color_error} — or pass false to take the cell's fill away")
            })?;
            Ok(true)
        }
        Some(value) => Err(super::wrong_type(
            &format!("{at}.fill"),
            "a colour or false",
            value,
        )),
    }
}

/// Require an optional `border`: an object naming at least one side, each a boolean; an
/// object naming no side and an unknown side are both refused. Reports whether it was stated.
fn require_border(object: &serde_json::Map<String, Value>, at: &str) -> Result<bool> {
    let border = match object.get("border") {
        None | Some(Value::Null) => return Ok(false),
        Some(Value::Object(border)) => border,
        Some(value) => {
            return Err(super::wrong_type(
                &format!("{at}.border"),
                "an object of sides",
                value,
            ));
        }
    };
    let stated = border
        .iter()
        .filter(|(_, value)| !value.is_null())
        .collect::<Vec<_>>();
    if stated.is_empty() {
        anyhow::bail!(
            "usage: {at}.border names no side — hint: it takes {}",
            listed(&RULES.cell_border_sides)
        );
    }
    for (side, value) in stated {
        if !RULES.cell_border_sides.contains(side) {
            anyhow::bail!(
                "usage: {at}.border.{side} is not a side — hint: it takes {}",
                listed(&RULES.cell_border_sides)
            );
        }
        if !matches!(value, Value::Bool(_)) {
            return Err(super::wrong_type(
                &format!("{at}.border.{side}"),
                "a boolean",
                value,
            ));
        }
    }
    Ok(true)
}

/// Require an optional alignment field to be one the writer has — a word whose values are the
/// tokens themselves.
fn require_alignment<W: AsRef<str> + std::fmt::Display>(
    object: &serde_json::Map<String, Value>,
    key: &str,
    values: &[W],
    at: &str,
) -> Result<bool> {
    match optional_string(object.get(key), at, key)? {
        None => Ok(false),
        Some(value) if values.iter().any(|allowed| allowed.as_ref() == value) => Ok(true),
        Some(value) => anyhow::bail!(
            "usage: {at}.{key} must be {}, got \"{value}\"",
            listed(values)
        ),
    }
}

/// Refuse a key the shape `subject` does not take, naming the ones it does: the engine reads only
/// those, so an extra key would be dropped in silence. `fields` is the vocabulary and `always`
/// the keys every shape takes; a null value is not stated.
fn require_taken_keys(
    object: &serde_json::Map<String, Value>,
    at: &str,
    subject: &str,
    fields: &[&str],
    always: &[&str],
) -> Result<()> {
    for key in object.keys() {
        if !always.contains(&key.as_str()) && !fields.contains(&key.as_str()) && stated(object, key)
        {
            let taken = always.iter().chain(fields).copied().collect::<Vec<_>>();
            anyhow::bail!(
                "usage: {at}.{key} is not a field of {subject} — hint: it takes {}",
                listed(&taken)
            );
        }
    }
    Ok(())
}

/// Refuse a content block's key its own kind does not take, against [`CONTENT_BLOCKS`].
fn require_block_keys(object: &serde_json::Map<String, Value>, at: &str, kind: &str) -> Result<()> {
    let fields = CONTENT_BLOCKS
        .iter()
        .find_map(|(name, fields, _)| (*name == kind).then_some(*fields))
        .expect("every block kind the boundary reads is one the declaration names");
    require_taken_keys(object, at, &format!("the {kind} block"), fields, &["type"])
}

/// Content only a Word document can carry — a link, a page break, a table of contents or a
/// footnote: refused for a presentation and this tool's PDF rather than handed to a writer
/// that would drop it.
fn require_docx_block(format: &str, at: &str, kind: &str) -> Result<()> {
    if format == "docx" {
        return Ok(());
    }
    anyhow::bail!(
        "usage: {at} ({kind}) is content only a .docx holds — hint: leave it out of a {format} \
         create"
    )
}

/// A link's address must be one an office application can follow: `http`, `https`, `mailto`
/// and `tel`, anything else refused with the reason. The parsed address is the one carried,
/// since parsing trims the space around it and skips an embedded tab or newline.
fn link_address(raw: &str, index: usize) -> Result<String> {
    let Ok(url) = url::Url::parse(raw) else {
        anyhow::bail!(
            "usage: content[{index}].url must be an absolute URL, e.g. https://example.com — \
             got: {raw:?}"
        );
    };
    if !matches!(url.scheme(), "http" | "https" | "mailto" | "tel") {
        anyhow::bail!(
            "usage: content[{index}].url must be an http, https, mailto or tel address — got: \
             {raw:?}"
        );
    }
    Ok(url.to_string())
}

/// The xlsx edit vocabulary: a sheet is named by every op but `add_sheet`, a cell is an A1
/// address, a row and a column are the 1-based units the reader shows, and a merge is a range
/// of at least two cells.
#[expect(clippy::too_many_lines)] // the one place the xlsx op vocabulary is checked
fn validate_xlsx_edit(
    edit: &Value,
    object: &serde_json::Map<String, Value>,
    op: &str,
    at: &str,
) -> Result<Value> {
    // Ahead of the arm, so an op added later cannot forget it.
    if op != "add_sheet" {
        require_sheet_field(object, at)?;
    }
    match op {
        "set_cell" => {
            require_cell(object, at)?;
            require_name(object, "number_format", RULES.number_format_max, at)?;
            let mut normalized = edit.clone();
            normalized["value"] = require_cell_value(object, at)?;
            return Ok(normalized);
        }
        "clear_cell" => {
            require_cell(object, at)?;
        }
        "format_cells" => {
            let target = require_format_cells_target(object, at)?;
            // A property another target owns (`bold` on a column, which sets only a width) is
            // refused by name.
            require_taken_keys(
                object,
                at,
                &format!("a {} target", target.key()),
                &target.keys(),
                &["op"],
            )?;
            let named = match target {
                FormatCellsTarget::Range => {
                    require_format_cells_range(object, at)?;
                    let mut named = require_toggles(
                        object,
                        &["bold", "italic", "underline", "strike", "wrap"],
                        at,
                    )?;
                    // Excel's own name length; `<name val>` carries the name verbatim.
                    named |= require_name(object, "font", RULES.font_name_max, at)?;
                    named |= require_stated_number(
                        object,
                        "size",
                        &RULES.cell_font_points,
                        "give a size in points",
                        at,
                    )?;
                    named |= require_color(object, at)?;
                    named |= require_fill(object, at)?;
                    named |= require_border(object, at)?;
                    named |= require_alignment(object, "align", &RULES.cell_alignments, at)?;
                    named |= require_alignment(object, "vertical", &RULES.cell_verticals, at)?;
                    if stated(object, "number_format") {
                        require_name(object, "number_format", RULES.number_format_max, at)?;
                        named = true;
                    }
                    named
                }
                FormatCellsTarget::Column => {
                    require_column(object, at)?;
                    require_stated_number(
                        object,
                        "width_chars",
                        &RULES.column_width_chars,
                        "give a width in characters, as Excel shows one",
                        at,
                    )?
                }
                FormatCellsTarget::Row => {
                    require_row(object, at)?;
                    require_stated_number(
                        object,
                        "height_points",
                        &RULES.row_height_points,
                        "give a height in points",
                        at,
                    )?
                }
            };
            if !named {
                anyhow::bail!(
                    "usage: {at} names no formatting — hint: name at least one of {}, beyond the \
                     target it applies to",
                    target.attributes().join(", ")
                );
            }
        }
        "insert_row" | "delete_row" => {
            require_row(object, at)?;
        }
        "insert_column" | "delete_column" => {
            require_column(object, at)?;
        }
        "merge_cells" => {
            require_merge_range(object, at)?;
        }
        "unmerge_cells" => {
            // The corners alone: a one-cell range is refused by the engine, which names the merges
            // the sheet really has.
            let field = format!("{at}.range");
            range_corners(edit_string_non_empty(object, "range", at)?, &field)?;
        }
        "add_sheet" | "rename_sheet" => {
            require_sheet_name_field(object, at)?;
        }
        // Nothing beyond `sheet`: the last-sheet and last-visible refusals are the engine's, which
        // sees the list.
        "delete_sheet" => {}
        "move_sheet" => {
            require_one_based_number(object, "to", at)?;
        }
        "add_image" => {
            require_cell(object, at)?;
            edit_string_non_empty(object, "image", at)?;
            require_span_number(
                object,
                "width",
                &RULES.dimension_points,
                "a picture's width in points",
                at,
            )?;
            require_span_number(
                object,
                "height",
                &RULES.dimension_points,
                "a picture's height in points",
                at,
            )?;
        }
        _ => unreachable!("the op was checked against the family's vocabulary"),
    }
    Ok(edit.clone())
}

/// Require an xlsx edit's `sheet` — every op but `add_sheet` names one — and its length.
fn require_sheet_field(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let sheet = edit_string_non_empty(object, "sheet", at)?;
    require_sheet_name_length(sheet, &format!("{at}.sheet"))
}

/// Require an xlsx edit's `name` to be a sheet name of the shared shape; a duplicate is the
/// engine's refusal.
fn require_sheet_name_field(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let name = edit_string_non_empty(object, "name", at)?;
    require_sheet_name_text(name, &format!("{at}.name"))
}

/// The spreadsheet column letters for a zero-based column index (`0` is `A`). The writing half names
/// a cell with them, so one address is never spelled two ways.
fn column_letters(mut index: u32) -> String {
    let mut letters: Vec<char> = Vec::new();
    loop {
        let digit = u32::from(b'A') + index % 26;
        letters.push(char::from_u32(digit).unwrap_or('A'));
        if index < 26 {
            break;
        }
        index = index / 26 - 1;
    }
    letters.reverse();
    letters.into_iter().collect()
}

/// The zero-based column index of a cell reference (`"B12"` -> `1`), or `None` when it does
/// not start with a column letter — the inverse of [`column_letters`].
fn column_index(reference: &str) -> Option<u32> {
    let mut index = 0u32;
    let mut seen = false;
    for byte in reference.bytes() {
        if !byte.is_ascii_alphabetic() {
            break;
        }
        // An address past `u32` is clamped rather than worth a panic.
        index = index
            .saturating_mul(26)
            .saturating_add(u32::from(byte.to_ascii_uppercase() - b'A') + 1);
        seen = true;
    }
    // `then_some` would evaluate the subtraction even when no letter was seen,
    // which is a panic on a reference that starts with anything else (`1`, `$A1`).
    seen.then(|| index - 1)
}

/// The 1-based column number A1-style letters name (`"A"` -> 1, `"XFD"` -> 16384), or `None`;
/// the letters' shape is checked here and nowhere else.
fn column_number(letters: &str) -> Option<u32> {
    if !((1..=3).contains(&letters.len()) && letters.bytes().all(|byte| byte.is_ascii_uppercase()))
    {
        return None;
    }
    column_index(letters).map(|index| index + 1)
}

/// The row and column an A1 address names, or `None`; at most seven digits, so the row cannot
/// overflow a `u32`.
fn cell_address(cell: &str) -> Option<(u32, u32)> {
    let split = cell.find(|c: char| c.is_ascii_digit())?;
    let (letters, digits) = cell.split_at(split);
    let column = column_number(letters)?;
    let digits_ok = digits.len() <= 7
        && digits
            .as_bytes()
            .first()
            .is_some_and(|byte| (b'1'..=b'9').contains(byte))
        && digits.bytes().all(|byte| byte.is_ascii_digit());
    if !digits_ok {
        return None;
    }
    Some((digits.parse().ok()?, column))
}

/// The row and column an A1 address names inside the sheet's grid, refused with `what` naming
/// the field a caller gave it in.
fn check_cell_address(cell: &str, what: &str) -> Result<(u32, u32)> {
    let Some((row, column)) = cell_address(cell) else {
        anyhow::bail!("usage: {what} must be an A1 address like B7, got \"{cell}\"");
    };
    if row > RULES.sheet_row_max {
        anyhow::bail!(
            "usage: {what} \"{cell}\": the row must be between 1 and {}",
            RULES.sheet_row_max
        );
    }
    if column > RULES.sheet_column_max {
        anyhow::bail!(
            "usage: {what} \"{cell}\": the column must be between A and {}",
            column_letters(RULES.sheet_column_max - 1)
        );
    }
    Ok((row, column))
}

/// Require an edit's `cell` to be an A1 address inside the sheet's grid.
fn require_cell(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let cell = edit_string_non_empty(object, "cell", at)?;
    check_cell_address(cell, &format!("{at}.cell")).map(|_| ())
}

/// The `value` a `set_cell` writes: a scalar the writer stringifies, or a `{"formula": "…"}`
/// object normalized to its text, as `create`'s cells are. A `null` is absent.
fn require_cell_value(object: &serde_json::Map<String, Value>, at: &str) -> Result<Value> {
    let Some(value) = object.get("value").filter(|value| !value.is_null()) else {
        anyhow::bail!(
            "usage: {at} has no \"value\" — hint: pass a string, a number, a boolean or \
             {{\"formula\": \"SUM(A1:A2)\"}}, or use the \"format_cells\" op to change only the \
             cell's formatting"
        );
    };
    if is_scalar(value) {
        return Ok(value.clone());
    }
    match value {
        Value::Object(formula) => normalized_formula(&format!("{at}.value"), formula),
        other => Err(super::wrong_type(
            &format!("{at}.value"),
            SCALAR_TYPE,
            other,
        )),
    }
}

/// Require an edit's `row` to be a sheet row the workbook's grid holds.
fn require_row(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    match edit_integer(object, "row", at)? {
        Some(row) if (1..=u64::from(RULES.sheet_row_max)).contains(&row) => Ok(()),
        _ => anyhow::bail!(
            "usage: {at}.row must be a whole number between 1 and {} — hint: a 1-based sheet row",
            RULES.sheet_row_max
        ),
    }
}

/// Require an edit's `column` to be column letters the workbook's grid holds.
fn require_column(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let column = edit_string_non_empty(object, "column", at)?;
    match column_number(column) {
        Some(number) if number <= RULES.sheet_column_max => Ok(()),
        _ => anyhow::bail!(
            "usage: {at}.column must be column letters between A and {}, got \"{column}\"",
            column_letters(RULES.sheet_column_max - 1)
        ),
    }
}

/// The pptx edit vocabulary: a slide is its 1-based number, and a text op names a fragment
/// that must be on it.
fn validate_pptx_edit(object: &serde_json::Map<String, Value>, op: &str, at: &str) -> Result<()> {
    match op {
        "replace_text" | "replace_notes" => {
            require_slide(object, at)?;
            require_pptx_lookup(edit_string_non_empty(object, "find", at)?, "find", at)?;
            edit_string_present(object, "replace", at)?;
        }
        "remove_text" | "remove_paragraph" | "remove_notes" => {
            require_slide(object, at)?;
            require_pptx_lookup(edit_string_non_empty(object, "find", at)?, "find", at)?;
        }
        "format_text" => {
            require_slide(object, at)?;
            require_pptx_lookup(edit_string_non_empty(object, "find", at)?, "find", at)?;
            require_pptx_format(object, at)?;
        }
        "add_paragraph" => {
            require_slide(object, at)?;
            edit_string_present(object, "text", at)?;
            // An absent anchor places the paragraph last; a blank one is refused like a blank
            // `find`.
            if let Some(after) = edit_string(object, "after", at)? {
                require_pptx_lookup(after, "after", at)?;
            }
            require_optional_level(object, at)?;
        }
        "add_image" => {
            require_slide(object, at)?;
            edit_string_non_empty(object, "image", at)?;
            require_slide_geometry(object, at)?;
        }
        "add_table" => {
            require_slide(object, at)?;
            // A presentation's table has no column bound (see [`require_table`]).
            require_table(object, at, None)?;
            require_slide_geometry(object, at)?;
        }
        "add_slide" => {
            if edit_integer(object, "after", at)? == Some(0) {
                anyhow::bail!("usage: {at}.after must be a whole number of at least 1");
            }
            require_optional_text(object, "title", at)?;
            require_bullets(object, at)?;
        }
        "delete_slide" | "duplicate_slide" => {
            require_slide(object, at)?;
        }
        "move_slide" => {
            require_slide(object, at)?;
            require_one_based_number(object, "to", at)?;
        }
        "add_notes" => {
            require_slide(object, at)?;
            edit_string_present(object, "text", at)?;
        }
        _ => unreachable!("the op was checked against the family's vocabulary"),
    }
    Ok(())
}

/// Require a pptx edit's lookup — the `find` a text op searches for, or the `after` anchor —
/// to name text; one empty once trimmed is refused before the deck is read.
fn require_pptx_lookup(text: &str, key: &str, at: &str) -> Result<()> {
    if text.trim().is_empty() {
        anyhow::bail!(
            "usage: {at}.{key} must name text — whitespace alone names nothing to search for"
        );
    }
    Ok(())
}

/// Require an edit's `slide` to be a 1-based slide number; a deck's length is the engine's to know.
fn require_slide(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    require_one_based_number(object, "slide", at)
}

/// Require a 1-based number under `key`: an edit's `slide`, or a `move_slide`/`move_sheet` `to`.
fn require_one_based_number(
    object: &serde_json::Map<String, Value>,
    key: &str,
    at: &str,
) -> Result<()> {
    match edit_integer(object, key, at)? {
        Some(number) if number >= 1 => Ok(()),
        _ => anyhow::bail!("usage: {at}.{key} must be a whole number of at least 1"),
    }
}

/// Require an `add_paragraph`'s optional outline `level` to be one the slide writer has (0 is
/// the slide's own level).
fn require_optional_level(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    match edit_integer(object, "level", at)? {
        None => Ok(()),
        Some(level) if level <= u64::from(RULES.paragraph_level_max) => Ok(()),
        Some(level) => {
            anyhow::bail!(
                "usage: {at}.level must be a whole number from 0 to {}, got {level}",
                RULES.paragraph_level_max
            )
        }
    }
}

/// Require an `add_slide`'s optional `bullets` to be a list of bounded strings.
fn require_bullets(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let bullets = match object.get("bullets") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Array(bullets)) => bullets,
        Some(v) => return Err(super::wrong_type(&format!("{at}.bullets"), "an array", v)),
    };
    if bullets.len() > RULES.bullets_max {
        anyhow::bail!(
            "usage: {at}.bullets must hold at most {} bullets, got {} — hint: split the slide",
            RULES.bullets_max,
            bullets.len()
        );
    }
    for (index, bullet) in bullets.iter().enumerate() {
        let Some(text) = bullet.as_str() else {
            return Err(super::wrong_type(
                &format!("{at}.bullets[{index}]"),
                "a string",
                bullet,
            ));
        };
        let length = text.chars().count();
        if length > RULES.edit_text_max {
            anyhow::bail!(
                "usage: {at}.bullets[{index}] must be at most {} characters, got {length}",
                RULES.edit_text_max
            );
        }
    }
    Ok(())
}

/// The words of a shared `(word, value)` list, in the order the rules state them: what a
/// refusal and the model-facing hint both read.
fn pair_words(list: &[(String, String)]) -> Vec<&str> {
    list.iter().map(|(word, _)| word.as_str()).collect()
}

/// The slide sizes a `create` may name, as the words the model chooses from.
fn pptx_size_words() -> Vec<&'static str> {
    RULES
        .pptx_sizes
        .iter()
        .map(|size| size.name.as_str())
        .collect()
}

/// Require a pptx `format_text` to name at least one property, each the shape the engine writes:
/// a toggle, a point size inside the presentation's bound, a hex colour, or an alignment.
fn require_pptx_format(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let mut any = require_toggles(object, &["bold", "italic", "underline", "strike"], at)?;
    any |= require_stated_number(
        object,
        "size",
        &RULES.slide_text_size_points,
        "give a size in points",
        at,
    )?;
    any |= require_color(object, at)?;
    any |= require_alignment(object, "align", &pair_words(&RULES.slide_alignments), at)?;
    if !any {
        anyhow::bail!(
            "usage: {at} (format_text) needs at least one of bold, italic, underline, strike, \
             size, color or align — hint: a boolean sets bold, italic, underline or strike (false \
             switches it off), size is in points, color is hex digits and align is {}",
            listed(&pair_words(&RULES.slide_alignments))
        );
    }
    Ok(())
}

/// Require a shape's optional placement and size: `x_fraction`/`y_fraction` may sit on the
/// slide's edge, `width_fraction`/`height_fraction` may not be zero.
fn require_slide_geometry(object: &serde_json::Map<String, Value>, at: &str) -> Result<()> {
    let place = "give the fraction of the slide the shape is placed at";
    let size = "give the fraction of the slide the shape is scaled to";
    for (key, span, what) in [
        ("x_fraction", &RULES.slide_position_fraction, place),
        ("y_fraction", &RULES.slide_position_fraction, place),
        ("width_fraction", &RULES.slide_size_fraction, size),
        ("height_fraction", &RULES.slide_size_fraction, size),
    ] {
        require_span_number(object, key, span, what, at)?;
    }
    Ok(())
}

/// Resolve and validate the `content` blocks, resolving every embedded image path under the
/// caller's [`PathAccess`].
async fn resolve_content(
    ws: &Workspace,
    args: &Value,
    format: &str,
    access: PathAccess,
) -> Result<Value> {
    let blocks = match args.get("content") {
        Some(Value::Array(blocks)) if !blocks.is_empty() => blocks,
        Some(Value::Array(_)) => {
            anyhow::bail!("usage: \"content\" is empty — hint: pass at least one block")
        }
        Some(v) => return Err(super::wrong_type("content", "an array", v)),
        None => anyhow::bail!(
            "usage: missing required argument \"content\" — hint: pass a JSON array of blocks, \
             e.g. [{{\"type\": \"paragraph\", \"text\": \"…\"}}]"
        ),
    };
    let mut out = Vec::with_capacity(blocks.len());
    // The kinds a block may name, from the one table that states them.
    let kinds = CONTENT_BLOCKS
        .iter()
        .map(|(kind, _, _)| *kind)
        .collect::<Vec<_>>();
    let mut contents = false;
    for (index, block) in blocks.iter().enumerate() {
        let Some(object) = block.as_object() else {
            anyhow::bail!(
                "usage: content[{index}] must be an object — hint: give every block a \"type\""
            );
        };
        let Some(kind) = object.get("type").and_then(Value::as_str) else {
            anyhow::bail!(
                "usage: content[{index}] has no \"type\" — hint: use {}",
                listed(&kinds)
            );
        };
        let at = format!("content[{index}]");
        // Every arm produces the block to push, validating its shape and handing back what the
        // request carries, the image's path resolved against the workspace.
        let resolved = match kind {
            "heading" => {
                require_block_keys(object, &at, "heading")?;
                require_string(object, "text", index)?;
                require_heading_level(object, index)?;
                block.clone()
            }
            "paragraph" => {
                require_block_keys(object, &at, "paragraph")?;
                require_string(object, "text", index)?;
                // A footnote is a Word document's own — a presentation and a PDF have nowhere to
                // print one — and an explicit null is an absent footnote.
                if object.get("footnote").is_some_and(|value| !value.is_null()) {
                    require_docx_block(format, &at, "footnote")?;
                    require_text(object, "footnote", index)?;
                }
                block.clone()
            }
            // Speaker notes exist only on a presentation: dropping the block for a document or a
            // PDF would lose text the caller asked for.
            "notes" => {
                if format != "pptx" {
                    anyhow::bail!(
                        "usage: content[{index}] (notes) is a presentation's speaker notes — \
                         only pptx has notes — hint: write a paragraph block instead"
                    );
                }
                require_block_keys(object, &at, "notes")?;
                require_string(object, "text", index)?;
                block.clone()
            }
            "list" => {
                require_block_keys(object, &at, "list")?;
                let Some(items) = object.get("items") else {
                    anyhow::bail!("usage: content[{index}] has no \"items\"");
                };
                require_scalar_array(items, &format!("content[{index}].items"))?;
                require_optional_bool(object, "ordered", index)?;
                block.clone()
            }
            "table" => {
                require_block_keys(object, &at, "table")?;
                // The block reaches the writers as the one shape both take: an empty header set and
                // a cell-less row are dropped here. Only a Word table has a column bound.
                let table = normalize_table(object);
                let max = (format == "docx").then_some(RULES.table_columns_max);
                require_table(&table, &at, max)?;
                Value::Object(table)
            }
            "image" => resolve_image_block(ws, block, object, index, format, access).await?,
            "link" | "page_break" | "contents" => {
                docx_only_block(block, object, kind, index, format, &mut contents)?
            }
            other => anyhow::bail!(
                "usage: content[{index}] has unknown type \"{other}\" — hint: use {}",
                listed(&kinds)
            ),
        };
        out.push(resolved);
    }
    Ok(Value::Array(out))
}

/// A block only a Word document holds — a link, a page break or a table of contents — in the
/// shape its kind declares, carrying the address its own parse produced.
fn docx_only_block(
    block: &Value,
    object: &serde_json::Map<String, Value>,
    kind: &str,
    index: usize,
    format: &str,
    contents: &mut bool,
) -> Result<Value> {
    let at = format!("content[{index}]");
    require_block_keys(object, &at, kind)?;
    require_docx_block(format, &at, kind)?;
    let mut resolved = block.clone();
    match kind {
        "link" => {
            require_text(object, "text", index)?;
            resolved["url"] = json!(link_address(require_string(object, "url", index)?, index)?);
        }
        "contents" if *contents => anyhow::bail!(
            "usage: content[{index}] is a second table of contents — a document has one"
        ),
        "contents" => *contents = true,
        _ => {}
    }
    Ok(resolved)
}

/// One `image` content block resolved: its path under the caller's [`PathAccess`], checked
/// against the formats the target can hold.
async fn resolve_image_block(
    ws: &Workspace,
    block: &Value,
    object: &serde_json::Map<String, Value>,
    index: usize,
    format: &str,
    access: PathAccess,
) -> Result<Value> {
    require_block_keys(object, &format!("content[{index}]"), "image")?;
    require_optional_size(object, "width", index)?;
    require_optional_size(object, "height", index)?;
    let Some(raw) = object.get("image").and_then(Value::as_str) else {
        anyhow::bail!(
            "usage: content[{index}] (image) has no \"image\" — hint: give the image's path"
        );
    };
    let (image, _) = resolve_input(ws, raw, access).await?;
    // A PDF's own two encodings take no WebP; the block is refused before an output is reserved.
    if format == "pdf" {
        ensure_picture(&image, &pdf_pictures())?;
    } else {
        ensure_picture(&image, &embedded_pictures())?;
    }
    let mut resolved = block.clone();
    resolved["image"] = json!(image.to_string_lossy());
    Ok(resolved)
}

/// Resolve every `add_image` picture in a validated edit list under [`PathAccess`], the way
/// `create`'s image block is, so an edit cannot embed a file outside the caller's reach.
async fn resolve_edit_images(ws: &Workspace, edits: &mut Value, access: PathAccess) -> Result<()> {
    let list = edits
        .as_array_mut()
        .expect("validate_edits hands an edit list back as an array");
    for edit in list {
        let object = edit
            .as_object_mut()
            .expect("validate_edits hands every edit back as an object");
        if object.get("op").and_then(Value::as_str) != Some("add_image") {
            continue;
        }
        let raw = object
            .get("image")
            .and_then(Value::as_str)
            .expect("the edit validator requires an add_image image")
            .to_owned();
        let (image, _) = resolve_input(ws, &raw, access).await?;
        ensure_picture(&image, &embedded_pictures())?;
        object.insert("image".to_owned(), json!(image.to_string_lossy()));
    }
    Ok(())
}

/// Resolve and validate the `sheets` argument, every cell a shape the engine's writer knows.
fn resolve_sheets(args: &Value) -> Result<Value> {
    let sheets = match args.get("sheets") {
        Some(Value::Array(sheets)) if !sheets.is_empty() => sheets,
        Some(Value::Array(_)) => {
            anyhow::bail!("usage: \"sheets\" is empty — hint: pass at least one sheet")
        }
        Some(v) => return Err(super::wrong_type("sheets", "an array", v)),
        None => anyhow::bail!(
            "usage: missing required argument \"sheets\" — hint: pass a JSON array of sheets, \
             e.g. [{{\"rows\": [[\"Cell\", 1]]}}]"
        ),
    };
    let mut normalized = Vec::with_capacity(sheets.len());
    let mut seen_names = HashSet::new();
    for (index, sheet) in sheets.iter().enumerate() {
        let Some(object) = sheet.as_object() else {
            anyhow::bail!(
                "usage: sheets[{index}] must be an object — hint: {{\"name\": …, \"rows\": [[…]]}}"
            );
        };
        let at = format!("sheets[{index}]");
        require_taken_keys(object, &at, "a sheet", &sheet_field_names(), &[])?;
        let name = optional_string(object.get("name"), &at, "name")?;
        // A sheet with no name is written as `Sheet<n>` by position: resolving it here means the
        // request always carries an explicit name, held to the shared rules too.
        let name = name.filter(|name| !name.is_empty()).map_or_else(
            || format!("Sheet{}", index + 1),
            std::string::ToString::to_string,
        );
        require_sheet_name(&name, index, &mut seen_names)?;
        let rows = match object.get("rows") {
            Some(Value::Array(rows)) => normalize_sheet_cells(rows, index)?,
            Some(v) => {
                return Err(super::wrong_type(
                    &format!("sheets[{index}].rows"),
                    "an array",
                    v,
                ));
            }
            None => anyhow::bail!(
                "usage: sheets[{index}] has no \"rows\" — hint: {{\"rows\": [[\"Cell\", 1]]}}"
            ),
        };
        let mut normalized_sheet = object.clone();
        normalized_sheet.insert("name".to_owned(), json!(name));
        normalized_sheet.insert("rows".to_owned(), rows);
        // The clone carries the sheet's own `merges` in place; a null reads as absent, as the engine
        // tests only `!== undefined`.
        match object.get("merges") {
            None => {}
            Some(Value::Null) => {
                normalized_sheet.remove("merges");
            }
            Some(Value::Array(merges)) => require_sheet_merges(merges, index)?,
            Some(v) => {
                return Err(super::wrong_type(
                    &format!("sheets[{index}].merges"),
                    "an array",
                    v,
                ));
            }
        }
        normalized.push(Value::Object(normalized_sheet));
    }
    Ok(Value::Array(normalized))
}

/// Require a `create` sheet's `merges`: each an A1 range inside the grid covering at least two
/// cells. Overlap is the engine's to refuse.
fn require_sheet_merges(merges: &[Value], index: usize) -> Result<()> {
    for (position, merge) in merges.iter().enumerate() {
        let at = format!("sheets[{index}].merges[{position}]");
        match merge {
            Value::String(range) => require_merge_text(range, &at)?,
            other => return Err(super::wrong_type(&at, "a string", other)),
        }
    }
    Ok(())
}

/// Refuse a sheet name longer than the shared cap, naming `at` in the message. The length rule is
/// the same one `create`'s `sheets[{index}].name` enforces, so the two sites must stay in step.
fn require_sheet_name_length(name: &str, at: &str) -> Result<()> {
    if name.chars().count() > RULES.sheet_name_max {
        anyhow::bail!(
            "usage: {at} must be at most {} characters, got \"{name}\" — hint: shorten the sheet \
             name",
            RULES.sheet_name_max
        );
    }
    Ok(())
}

/// Require a sheet name to satisfy the shared rules — the cap, none of the forbidden characters
/// and no earlier sheet sharing it ignoring case; only the upper bound is checked here.
fn require_sheet_name(name: &str, index: usize, seen: &mut HashSet<String>) -> Result<()> {
    let at = format!("sheets[{index}].name");
    require_sheet_name_text(name, &at)?;
    if !seen.insert(name.to_lowercase()) {
        anyhow::bail!(
            "usage: {at} is not unique, ignoring case, got \"{name}\" — hint: give every sheet a \
             distinct name"
        );
    }
    Ok(())
}

/// Require a sheet name to have the shared shape: the cap and no forbidden character.
/// Uniqueness is `create`'s and the engine's.
fn require_sheet_name_text(name: &str, at: &str) -> Result<()> {
    require_sheet_name_length(name, at)?;
    if let Some(forbidden) = RULES
        .sheet_name_forbidden
        .chars()
        .find(|character| name.contains(*character))
    {
        // The offending character as a JSON string; a bare `\` before a closing quote reads as an
        // escaped quote instead.
        anyhow::bail!(
            "usage: {at} must not contain {:?} — hint: a sheet name cannot hold any of {:?}",
            forbidden.to_string(),
            RULES.sheet_name_forbidden
        );
    }
    Ok(())
}

/// A sheet cell holding a formula: an object with nothing but a `formula` whose text, trimmed
/// with one leading `=` removed, is not empty and no longer starts with `=` — returned as
/// `{"formula": …}` so the cell holds a formula. The engine repeats the rule.
fn normalized_formula(at: &str, object: &serde_json::Map<String, Value>) -> Result<Value> {
    let normalized = object
        .get("formula")
        .and_then(Value::as_str)
        .map(str::trim)
        .map(|text| text.strip_prefix('=').unwrap_or(text).trim())
        .filter(|text| !text.is_empty() && !text.starts_with('='));
    match normalized {
        Some(text) if object.len() == 1 => Ok(json!({ "formula": text })),
        _ => anyhow::bail!(
            "usage: {at} must be text, a number, a boolean or {{\"formula\": \"SUM(A1:A2)\"}} — \
             hint: the formula's text alone, as in \"SUM(A1:A2)\""
        ),
    }
}

/// Normalize every row of a sheet: an array of cells the writer knows, a string starting with
/// `=` staying text; a formula cell goes through [`normalized_formula`].
fn normalize_sheet_cells(rows: &[Value], sheet: usize) -> Result<Value> {
    let mut normalized_rows = Vec::with_capacity(rows.len());
    for (row_index, row) in rows.iter().enumerate() {
        let Some(cells) = row.as_array() else {
            return Err(super::wrong_type(
                &format!("sheets[{sheet}].rows[{row_index}]"),
                "an array",
                row,
            ));
        };
        let mut normalized_cells = Vec::with_capacity(cells.len());
        for (cell_index, cell) in cells.iter().enumerate() {
            let at = format!("sheets[{sheet}].rows[{row_index}][{cell_index}]");
            match cell {
                value if is_scalar(value) => normalized_cells.push(value.clone()),
                Value::Object(object) => {
                    let formula = normalized_formula(&at, object)?;
                    normalized_cells.push(formula);
                }
                other => return Err(super::wrong_type(&at, SCALAR_TYPE, other)),
            }
        }
        normalized_rows.push(Value::Array(normalized_cells));
    }
    Ok(Value::Array(normalized_rows))
}

/// A table's shape as both producers take it: `headers` and `rows` of scalars, something to lay
/// out, and — where the target has one — the column bound (`None` for a pptx or a PDF).
fn require_table(
    object: &serde_json::Map<String, Value>,
    at: &str,
    max_columns: Option<usize>,
) -> Result<()> {
    // `headers` is optional — null counts as absent here exactly as it does for `rows`.
    let headers = match object.get("headers").filter(|value| !value.is_null()) {
        None => 0,
        Some(headers) => {
            require_scalar_array(headers, &format!("{at}.headers"))?;
            headers.as_array().map_or(0, Vec::len)
        }
    };
    // The headings row is a row too: its cells count toward the columns the table states.
    let mut widest = headers;
    let mut laid_out = 0;
    if let Some(rows) = object.get("rows").filter(|value| !value.is_null()) {
        let Some(rows) = rows.as_array() else {
            return Err(super::wrong_type(&format!("{at}.rows"), "an array", rows));
        };
        for (row_index, row) in rows.iter().enumerate() {
            let Some(cells) = row.as_array() else {
                return Err(super::wrong_type(
                    &format!("{at}.rows[{row_index}]"),
                    "an array",
                    row,
                ));
            };
            if let Some((cell_index, cell)) = scalar_array_violation(cells) {
                return Err(super::wrong_type(
                    &format!("{at}.rows[{row_index}][{cell_index}]"),
                    SCALAR_TYPE,
                    cell,
                ));
            }
            widest = widest.max(cells.len());
            // A row with no cells lays out nothing, and a `<w:tr/>` is one Word refuses to open
            // (see [`normalize_table`]).
            laid_out += usize::from(!cells.is_empty());
        }
    }
    // A table with nothing to lay out is refused: the docx arm would emit a `<w:tbl>` with no
    // row, which Word refuses to open.
    if laid_out + headers == 0 {
        anyhow::bail!(
            "usage: {at} states a table with no rows and no headers — hint: give it at least one \
             row or one header"
        );
    }
    if let Some(max) = max_columns.filter(|max| widest > *max) {
        anyhow::bail!(
            "usage: {at} states {widest} columns — a table holds at most {max} — hint: split the \
             table"
        );
    }
    Ok(())
}

/// Require `value` to be an array of scalars (see [`SCALAR_TYPE`]), naming the offending
/// position by `at` — the full path.
fn require_scalar_array(value: &Value, at: &str) -> Result<()> {
    let Some(values) = value.as_array() else {
        return Err(super::wrong_type(at, "an array", value));
    };
    match scalar_array_violation(values) {
        Some((position, scalar)) => Err(super::wrong_type(
            &format!("{at}[{position}]"),
            SCALAR_TYPE,
            scalar,
        )),
        None => Ok(()),
    }
}

/// What a bullet and a table cell can hold: the types the engine's writers stringify.
const SCALAR_TYPE: &str = "text, a number or a boolean";

/// The type name a scalar has in the shared rules' vocabulary, or `None` for a structure (and
/// for null).
fn scalar_kind(value: &Value) -> Option<&'static str> {
    match value {
        Value::String(_) => Some("string"),
        Value::Number(_) => Some("number"),
        Value::Bool(_) => Some("boolean"),
        _ => None,
    }
}

/// Whether `value` is one of the scalar kinds the shared rules allow.
fn is_scalar(value: &Value) -> bool {
    scalar_kind(value).is_some_and(|kind| RULES.scalar_kinds.iter().any(|allowed| allowed == kind))
}

/// The first element of `values` that is not a scalar, with its position.
fn scalar_array_violation(values: &[Value]) -> Option<(usize, &Value)> {
    values
        .iter()
        .enumerate()
        .find(|(_, value)| !is_scalar(value))
}

/// Normalize a table block: an empty set is an absent one, so an empty `headers` array is
/// removed and a cell-less row is dropped; [`require_table`] shape-checks what is left.
fn normalize_table(object: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    let mut table = object.clone();
    if table
        .get("headers")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        table.remove("headers");
    }
    if let Some(Value::Array(rows)) = table.get_mut("rows") {
        rows.retain(|row| !row.as_array().is_some_and(Vec::is_empty));
    }
    table
}

/// `1, 2 or 3` — how a refusal hint and the description name the values a rule allows.
fn listed<T: std::fmt::Display>(values: &[T]) -> String {
    crate::util::listed(values, "or")
}

/// Whole megabytes of `bytes`, the unit the tool's messages state a size in.
fn megabytes(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

/// Require a heading's `level` to be one of the levels the writers have.
fn require_heading_level(object: &serde_json::Map<String, Value>, index: usize) -> Result<()> {
    match object.get("level") {
        None | Some(Value::Null) => Ok(()),
        Some(value) => {
            let valid = value
                .as_f64()
                .is_some_and(|level| level.fract() == 0.0 && RULES.heading_levels.contains(&level));
            if valid {
                Ok(())
            } else {
                anyhow::bail!(
                    "usage: content[{index}].level must be {} — hint: a lower number is the more \
                     important heading",
                    listed(&RULES.heading_levels)
                )
            }
        }
    }
}

/// Require an optional content-block size field to be a number inside the shared
/// `dimension_points` range: zero or a negative number is not a size.
fn require_optional_size(
    object: &serde_json::Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<()> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(value) => {
            let number = value.as_f64().ok_or_else(|| {
                super::wrong_type(&format!("content[{index}].{key}"), "a number", value)
            })?;
            if !RULES.dimension_points.contains(number) {
                anyhow::bail!(
                    "usage: content[{index}].{key} must be {} points, got {number} — hint: give \
                     the size the image should be placed at",
                    RULES.dimension_points.bounds()
                );
            }
            Ok(())
        }
    }
}

fn require_optional_bool(
    object: &serde_json::Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<()> {
    match object.get(key) {
        None | Some(Value::Null | Value::Bool(_)) => Ok(()),
        Some(value) => Err(super::wrong_type(
            &format!("content[{index}].{key}"),
            "a boolean",
            value,
        )),
    }
}

/// A present optional string: an absent or null value is `None`, a value of another type is
/// refused rather than read as absent. `at` prefixes the path a refusal names.
fn optional_string<'a>(value: Option<&'a Value>, at: &str, key: &str) -> Result<Option<&'a str>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(other) => Err(super::wrong_type(&format!("{at}.{key}"), "a string", other)),
    }
}

/// The PDF description `metadata` names, in the engine's shape: a field it does not name is absent
/// rather than null, so the file's own entry stays — except the modification date an edit advances.
fn opt_metadata(args: &Value) -> Result<Option<Value>> {
    let Some(value) = args.get("metadata") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(object) = value.as_object() else {
        return Err(super::wrong_type("metadata", "an object", value));
    };
    let fields = pdf_metadata_fields();
    let keys = fields
        .iter()
        .map(|field| field.key.as_str())
        .collect::<Vec<_>>();
    if object.is_empty() {
        anyhow::bail!(
            "usage: \"metadata\" is empty — hint: name at least one of {}",
            listed(&keys)
        );
    }
    let mut metadata = serde_json::Map::with_capacity(object.len());
    for (key, value) in object {
        let Some(field) = fields.iter().find(|field| field.key == *key) else {
            anyhow::bail!(
                "usage: unknown metadata field \"{key}\" — hint: use {}",
                listed(&keys)
            );
        };
        let Some(text) = value.as_str() else {
            return Err(super::wrong_type(
                &format!("metadata.{key}"),
                "a string",
                value,
            ));
        };
        metadata.insert(
            key.clone(),
            Value::String(if field.date {
                pdf_date(text)?
            } else {
                text.to_string()
            }),
        );
    }
    Ok(Some(Value::Object(metadata)))
}

/// Attach a PDF action's `metadata` to its request, when the caller named it.
fn set_metadata(request: &mut Value, metadata: Option<Value>) {
    if let Some(metadata) = metadata {
        request["metadata"] = metadata;
    }
}

/// The PDF spelling of a metadata date: `D:YYYYMMDDHHMMSS` with `Z` or `±HH'MM'`; a calendar
/// date alone is midnight UTC. An empty string clears the entry.
fn pdf_date(text: &str) -> Result<String> {
    if text.is_empty() {
        return Ok(String::new());
    }
    let refused = || {
        anyhow::anyhow!(
            "usage: \"{text}\" is not a date — hint: use {}",
            crate::document::pdf_date_format()
        )
    };
    let date = text.get(..10).ok_or_else(refused)?;
    let date = chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").map_err(|_| refused())?;
    let mut rest = &text[10..];
    let offset_minutes = if let Some(stripped) = rest.strip_suffix('Z') {
        rest = stripped;
        0
    } else if let Some(index) = rest.rfind(['+', '-']) {
        let (time, offset) = rest.split_at(index);
        rest = time;
        pdf_offset(offset).ok_or_else(refused)?
    } else {
        0
    };
    let time = if rest.is_empty() {
        chrono::NaiveTime::from_hms_opt(0, 0, 0).expect("midnight is a valid time")
    } else {
        let time = rest.strip_prefix('T').ok_or_else(refused)?;
        ["%H:%M", "%H:%M:%S"]
            .iter()
            .find_map(|format| chrono::NaiveTime::parse_from_str(time, format).ok())
            .ok_or_else(refused)?
    };
    let mut rendered = format!(
        "D:{:04}{:02}{:02}{:02}{:02}{:02}",
        date.year(),
        date.month(),
        date.day(),
        time.hour(),
        time.minute(),
        time.second()
    );
    if offset_minutes == 0 {
        rendered.push('Z');
    } else {
        let sign = if offset_minutes < 0 { '-' } else { '+' };
        let minutes = offset_minutes.abs();
        let _ = write!(rendered, "{sign}{:02}'{:02}'", minutes / 60, minutes % 60);
    }
    Ok(rendered)
}

/// A `±HH:MM` offset as minutes from UTC.
fn pdf_offset(text: &str) -> Option<i32> {
    let (sign, rest) = match text.as_bytes().first()? {
        b'+' => (1, &text[1..]),
        b'-' => (-1, &text[1..]),
        _ => return None,
    };
    let (hours, minutes) = rest.split_once(':')?;
    if hours.len() != 2 || minutes.len() != 2 {
        return None;
    }
    let hours: i32 = hours.parse().ok()?;
    let minutes: i32 = minutes.parse().ok()?;
    if hours > 23 || minutes > 59 {
        return None;
    }
    Some(sign * (hours * 60 + minutes))
}

/// Require a fill's `values` to be present and non-empty: a fill with no values is a copy, not
/// a fill. Both fills resolve their input first.
fn require_values(args: &Value, kind: &str) -> Result<serde_json::Map<String, Value>> {
    let values = super::get_object(args, "values")?;
    if values.is_empty() {
        anyhow::bail!(
            "usage: missing or empty argument \"values\" — hint: name at least one {kind}, e.g. \
             {{\"name\": \"Иван\"}}"
        );
    }
    Ok(values)
}

/// Require every value of a name-keyed map to be a scalar the engine can write; a structure would
/// reach the document as `[object Object]`.
fn require_scalar_values(values: &serde_json::Map<String, Value>) -> Result<()> {
    for (name, value) in values {
        if !is_scalar(value) {
            return Err(super::wrong_type(
                &format!("values.{name}"),
                SCALAR_TYPE,
                value,
            ));
        }
    }
    Ok(())
}

/// Check a colour against the shared `color_digits`, with an optional leading `#`; `at` names
/// the path a refusal spells.
fn require_hex_color(at: &str, color: &str) -> Result<()> {
    let digits = color.strip_prefix('#').unwrap_or(color);
    if digits.len() == RULES.color_digits && digits.chars().all(|digit| digit.is_ascii_hexdigit()) {
        return Ok(());
    }
    anyhow::bail!(
        "usage: {at} must be {} hex digits, with an optional leading \"#\", got \"{color}\" — \
         hint: like \"#{}\"",
        RULES.color_digits,
        "f".repeat(RULES.color_digits)
    )
}

/// Require `object[key]` to be a string, naming the block position in the error, and give its text.
fn require_string<'a>(
    object: &'a serde_json::Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<&'a str> {
    match object.get(key) {
        Some(Value::String(text)) => Ok(text),
        Some(v) => Err(super::wrong_type(
            &format!("content[{index}].{key}"),
            "a string",
            v,
        )),
        None => anyhow::bail!("usage: content[{index}] has no \"{key}\""),
    }
}

/// Require text to hold something: an empty or whitespace-only link text, footnote, header or
/// footer is content no reader shows, so it is refused rather than written. `at` names the
/// field and `hint` the way out.
fn require_visible(at: &str, text: &str, hint: &str) -> Result<()> {
    if text.trim().is_empty() {
        anyhow::bail!("usage: {at} is empty — hint: {hint}");
    }
    Ok(())
}

/// Require `object[key]` to be a string holding something (see [`require_visible`]).
fn require_text(object: &serde_json::Map<String, Value>, key: &str, index: usize) -> Result<()> {
    require_visible(
        &format!("content[{index}].{key}"),
        require_string(object, key, index)?,
        "give the text it shows",
    )
}

/// The picture formats one placement takes: the extensions a path is checked against, and the
/// phrase every argument and refusal states them by.
struct PictureFormats {
    extensions: Vec<&'static str>,
    names: &'static str,
}

/// The formats a document or a presentation embeds, holding the WebP the picture tool writes.
fn embedded_pictures() -> PictureFormats {
    PictureFormats {
        extensions: RULES.image_extensions.iter().map(String::as_str).collect(),
        names: "PNG, JPEG or WebP",
    }
}

/// A PDF's own two encodings: the WebP the document writers take is refused here, before an
/// output is reserved.
fn pdf_pictures() -> PictureFormats {
    PictureFormats {
        extensions: vec!["png", "jpg", "jpeg"],
        names: "PNG or JPEG",
    }
}

/// Require a picture's path to carry an extension of `formats`; the bytes decide the kind, and
/// the engine reads them there.
fn ensure_picture(path: &Path, formats: &PictureFormats) -> Result<()> {
    if crate::util::has_extension(path, &formats.extensions) {
        Ok(())
    } else {
        anyhow::bail!(
            "usage: a picture must be {}, got {} — hint: convert the image and retry",
            formats.names,
            path.display()
        )
    }
}

enum Pages {
    /// Every page (`"all"`, an empty `pages`, or an absent one).
    All,
    /// 1-based page numbers, in the order the elements name them.
    Explicit(Vec<u32>),
}

impl Pages {
    /// The value the engine understands: `"all"`, or an array of 1-based numbers.
    #[must_use]
    fn engine_value(&self) -> Value {
        match self {
            Self::All => json!("all"),
            Self::Explicit(pages) => json!(pages),
        }
    }
}

/// The page selections a call names: absent, null or empty means every page, and an element is
/// `"all"` or a comma-separated list of `N` and `N-M` that [`parse_range`] reads. An `"all"`
/// element takes every page, so it cannot sit beside another.
fn page_selections(args: &Value) -> Result<Vec<String>> {
    // The element's own name is what a caller can fix, so the refusal is the array's.
    let selections = super::get_str_array(args, "pages")?;
    if selections.len() > 1
        && selections
            .iter()
            .any(|selection| selection.trim().eq_ignore_ascii_case("all"))
    {
        anyhow::bail!(
            "usage: an \"all\" selection takes every page, so it cannot sit beside another \
             selection — hint: name every page explicitly, or pass \"all\" alone"
        );
    }
    Ok(selections)
}

/// Parse `pages` into the pages the action acts on: the union of every element, in their
/// order; absent, null or empty means every page, and `"all"` stands alone.
fn opt_pages(args: &Value) -> Result<Pages> {
    let mut seen = HashSet::new();
    let mut pages = Vec::new();
    let mut all = false;
    for selection in page_selections(args)? {
        let selection = selection.trim();
        if selection.eq_ignore_ascii_case("all") {
            all = true;
            continue;
        }
        pages.extend(parse_range(selection, &mut seen)?);
    }
    if all || pages.is_empty() {
        Ok(Pages::All)
    } else {
        Ok(Pages::Explicit(pages))
    }
}

/// Parse one `pdf_split` selection per output file, in order: the list is required and
/// non-empty, so the element count is the attachment count. An `"all"` element stands alone,
/// and the engine resolves it against the document's own page count.
fn split_groups(args: &Value) -> Result<Vec<Value>> {
    let selections = page_selections(args)?;
    if selections.is_empty() {
        anyhow::bail!(
            "usage: missing required argument \"pages\" — hint: one page selection per output file, \
             e.g. [\"1-3\", \"5\"]"
        );
    }
    if selections.len() > MAX_SPLIT_PARTS {
        anyhow::bail!(
            "usage: {} output files is more than one call can produce (limit {MAX_SPLIT_PARTS}) — \
             hint: ask for fewer page selections, or wider ones",
            selections.len()
        );
    }
    // The `seen` set is the request's: a page named in two elements would be written into two
    // files, and the page cap is on the whole request.
    let mut seen = HashSet::new();
    let mut groups = Vec::with_capacity(selections.len());
    for selection in &selections {
        let selection = selection.trim();
        if selection.eq_ignore_ascii_case("all") {
            groups.push(json!("all"));
            continue;
        }
        groups.push(json!(parse_range(selection, &mut seen)?));
    }
    Ok(groups)
}

/// Parse a comma-separated range (`"1-3,5"`) into ascending 1-based pages, rejecting 0, a
/// reversed range and any page `seen` already claims — its length bounds the whole request.
fn parse_range(spec: &str, seen: &mut HashSet<u32>) -> Result<Vec<u32>> {
    let mut pages = Vec::new();
    for token in spec.split(',') {
        let token = token.trim();
        if token.is_empty() {
            anyhow::bail!(
                "usage: empty page range in \"{spec}\" — hint: write a selection like \
                 \"1-3,5\""
            );
        }
        let (start, end) = if let Some((start, end)) = token.split_once('-') {
            (parse_page(start)?, parse_page(end)?)
        } else {
            let page = parse_page(token)?;
            (page, page)
        };
        if end < start {
            anyhow::bail!(
                "usage: reversed page range \"{token}\" — hint: write it low-to-high, \
                 e.g. \"{end}-{start}\""
            );
        }
        for page in start..=end {
            if !seen.insert(page) {
                anyhow::bail!(
                    "usage: page {page} appears more than once — hint: list each page once"
                );
            }
            pages.push(page);
            if seen.len() > RULES.max_pages_per_request {
                anyhow::bail!(
                    "usage: too many pages requested (limit {})",
                    RULES.max_pages_per_request
                );
            }
        }
    }
    Ok(pages)
}

/// Parse one page number, rejecting 0.
fn parse_page(text: &str) -> Result<u32> {
    let page: u32 = text.trim().parse().map_err(|_| {
        anyhow::anyhow!(
            "usage: \"{text}\" is not a page number — hint: pages are 1-based, like \"3\" or \"1-3\""
        )
    })?;
    if page == 0 {
        anyhow::bail!("usage: page 0 does not exist — hint: the first page is 1");
    }
    Ok(page)
}

/// Copy a present numeric argument into the request, bounded on its magnitude (negative
/// positions are legal): pdf-lib writes the number straight through, so an unbounded one
/// becomes a file no reader can open.
fn set_number(request: &mut Value, args: &Value, key: &str) -> Result<()> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(v) => {
            let number = v
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| super::wrong_type(key, "a number", v))?;
            if number.abs() > RULES.pdf_point_abs_max {
                anyhow::bail!(
                    "usage: \"{key}\" must be within ±{} points, got {number} — hint: \
                     give a position or size on the page",
                    RULES.pdf_point_abs_max
                );
            }
            request[key] = v.clone();
            Ok(())
        }
    }
}

/// [`set_number`] for a measure the writers lay out, where zero or a negative number is not a
/// size; the caller passes the span that governs it.
fn set_positive_number(request: &mut Value, args: &Value, key: &str, span: &Span) -> Result<()> {
    set_bounded_number(request, args, key, span, "give a size in points")
}

/// [`set_number`] for a value the shared rules bound, with the hint a refusal gives.
fn set_bounded_number(
    request: &mut Value,
    args: &Value,
    key: &str,
    span: &Span,
    hint: &str,
) -> Result<()> {
    set_number(request, args, key)?;
    if let Some(number) = request.get(key).and_then(Value::as_f64)
        && !span.contains(number)
    {
        anyhow::bail!(
            "usage: \"{key}\" must be {}, got {number} — hint: {hint}",
            span.bounds()
        );
    }
    Ok(())
}

/// The `area` a `pdf_crop` names: exactly `x`, `y`, `width` and `height`, fractions of the
/// visible area and together inside it. The format clips silently, so a larger area is
/// refused rather than answered with a smaller crop.
fn require_page_area(args: &Value) -> Result<Value> {
    let Some(area) = args.get("area").filter(|value| !value.is_null()) else {
        anyhow::bail!(
            "usage: missing required argument \"area\" — hint: name x, y, width and height as \
             fractions of the page's visible area"
        );
    };
    let Some(object) = area.as_object() else {
        return Err(super::wrong_type(
            "area",
            "an object of x, y, width and height",
            area,
        ));
    };
    let names = ["x", "y", "width", "height"];
    if let Some(unknown) = object.keys().find(|key| !names.contains(&key.as_str())) {
        anyhow::bail!(
            "usage: unknown area key \"{unknown}\" — hint: an area names exactly {}",
            listed(&names)
        );
    }
    let mut sides = [0f64; 4];
    for (side, slot) in names.iter().zip(&mut sides) {
        let Some(value) = object.get(*side) else {
            anyhow::bail!(
                "usage: \"area\" has no \"{side}\" — hint: name all four of {}",
                listed(&names)
            );
        };
        *slot = value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| super::wrong_type(&format!("area.{side}"), "a number", value))?;
        if !RULES.pdf_page_fraction.contains(*slot) {
            anyhow::bail!(
                "usage: \"area.{side}\" must be {}, got {} — hint: give a fraction of the page",
                RULES.pdf_page_fraction.bounds(),
                *slot
            );
        }
    }
    let [x, y, width, height] = sides;
    if width <= 0.0 || height <= 0.0 {
        anyhow::bail!(
            "usage: \"area\" must have a size, got {width}×{height} — hint: give a width and a \
             height above zero"
        );
    }
    // A tolerance, so a computed area (1/3 wide and 2/3 across) is not refused for the last bit
    // a double cannot hold — the engine applies the same slack.
    let slack = RULES.pdf_fraction_slack;
    if x + width > 1.0 + slack || y + height > 1.0 + slack {
        anyhow::bail!(
            "usage: \"area\" reaches past the page (x {x} + width {width}, y {y} + height \
             {height}) — hint: the format would silently clip it; name an area inside the page"
        );
    }
    Ok(area.clone())
}

/// Refuse an output directory that is a symlink: the reservations never follow a symlink for
/// the file itself, but a symlinked directory would take the whole call outside the workspace.
/// A command-line call cannot reach this — its destination is already canonicalized.
async fn refuse_symlinked_output(dir: &Path) -> Result<()> {
    if let Ok(meta) = tokio::fs::symlink_metadata(dir).await
        && meta.file_type().is_symlink()
    {
        anyhow::bail!(
            "forbidden: {} is a symlink — hint: document output needs a real directory there",
            dir.display()
        );
    }
    Ok(())
}

/// The output directory, created and proved to be a real one, before any name is reserved.
async fn prepare_output(dir: &Path) -> Result<()> {
    refuse_symlinked_output(dir).await?;
    tokio::fs::create_dir_all(dir)
        .await
        .with_context(|| format!("failed to create the output directory at {}", dir.display()))
}

/// One operation's request: its own name, the values it states, and the destination the tool
/// reserved. The values are the operation's own — a path travels inside them — and never carry an
/// output: the destination is the only place the engine learns where to write.
fn operation_request(operation: &str, values: &Value, output: &Path, base: &str) -> Request {
    let mut values = values.as_object().cloned().unwrap_or_default();
    // The one moment a produced workbook's formulas are evaluated with: the product's own, and the
    // seed left to the engine's document-derived default, so one workbook always answers the same.
    values.insert(
        "formula".to_owned(),
        serde_json::to_value(crate::document::formula_input())
            .expect("the formula input serialises"),
    );
    Request {
        operation: operation.to_string(),
        values,
        destination: Destination {
            directory: output.to_path_buf(),
            base_name: base.to_string(),
        },
    }
}

/// Reserve one unique `base.<ext>` inside `dir` and answer the unique base with the path the engine
/// will write it at. The create-new write IS the collision check (see
/// [`crate::util::create_unique_file`]), and the file is removed again at once: the engine refuses to
/// write a name that already exists, so the reservation proves the name free and the engine's own
/// create-new write is what creates the file.
async fn reserve(dir: &Path, base: &str, ext: &str) -> Result<(String, PathBuf)> {
    prepare_output(dir).await?;
    let name = format!("{base}.{ext}");
    let (file, path) = crate::util::create_unique_file(dir, &name)
        .await
        .with_context(|| format!("failed to reserve an output file in {}", dir.display()))?;
    // The handle is dropped before the file is removed: Windows refuses to remove an open one.
    drop(file);
    tokio::fs::remove_file(&path)
        .await
        .with_context(|| format!("failed to release the reservation at {}", path.display()))?;
    Ok((
        crate::util::name_stem(&file_name_of(&path)).to_string(),
        path,
    ))
}

/// Reserve the whole set of names a split's parts will carry. The engine derives `{base}_part{n}`
/// itself, so every part name is proved free under one base before the call, and a base whose part
/// is taken moves to the next suffix rather than leaving the engine to refuse the call.
async fn reserve_parts(
    dir: &Path,
    base: &str,
    count: usize,
    ext: &str,
) -> Result<(String, Vec<PathBuf>)> {
    prepare_output(dir).await?;
    for suffix in 1..=crate::util::MAX_NAME_SUFFIXES {
        let candidate = if suffix == 1 {
            base.to_string()
        } else {
            format!("{base}_{suffix}")
        };
        let paths: Vec<PathBuf> = (1..=count)
            .map(|part| dir.join(format!("{candidate}_part{part}.{ext}")))
            .collect();
        let mut free = true;
        // Only the names this probe created are released again: a part that was already there
        // belongs to an earlier call and is never touched.
        let mut created: Vec<PathBuf> = Vec::new();
        for path in &paths {
            match tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .await
            {
                Ok(file) => {
                    drop(file);
                    created.push(path.clone());
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    free = false;
                    break;
                }
                Err(error) => {
                    remove_files(&created).await;
                    return Err(error).with_context(|| {
                        format!("failed to reserve an output file in {}", dir.display())
                    });
                }
            }
        }
        remove_files(&created).await;
        if free {
            return Ok((candidate, paths));
        }
    }
    anyhow::bail!(
        "usage: every name from {base} to {base}_{} is taken in {} — hint: name the file, or \
         clean the folder",
        crate::util::MAX_NAME_SUFFIXES,
        dir.display()
    )
}

/// Remove the files a call wrote, best effort, so a call that produced nothing leaves nothing.
async fn remove_files(paths: &[PathBuf]) {
    for path in paths {
        let _ = tokio::fs::remove_file(path).await;
    }
}

/// The size of every output the engine reported writing. An output the tool reserved and the engine
/// did not name is an engine that wrote somewhere else, and one it named but left empty is an
/// engine that reported success over nothing — either way the call has nothing it can deliver.
async fn reported_sizes(outcome: &Outcome, outputs: &[PathBuf]) -> Result<Vec<u64>> {
    let mut sizes = Vec::with_capacity(outputs.len());
    for path in outputs {
        let reported = outcome
            .outputs
            .iter()
            .any(|written| written.as_path() == path.as_path());
        match tokio::fs::metadata(path).await {
            Ok(meta) if reported && meta.len() > 0 => sizes.push(meta.len()),
            _ => {
                tracing::warn!(path = %path.display(), reported, "document: the engine did not write its output");
                anyhow::bail!("the engine did not write {}", path.display());
            }
        }
    }
    Ok(sizes)
}

/// The names calls in this process are writing right now: taken before the engine runs and released
/// after, so two calls never write to one name and a failed call removes only its own files.
static WRITING: LazyLock<std::sync::Mutex<HashSet<PathBuf>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashSet::new()));

/// One call's hold on the names it writes, released when it ends however it ends.
struct Claim(Vec<PathBuf>);

impl Claim {
    /// Hold every output, or refuse when another call holds one: two calls that reserved the same
    /// free name would otherwise write it one after the other, and the loser's cleanup would remove
    /// the winner's file.
    fn take(outputs: &[PathBuf]) -> Result<Self> {
        let mut writing = WRITING.lock().unwrap_poison();
        if let Some(held) = outputs.iter().find(|path| writing.contains(*path)) {
            anyhow::bail!(
                "usage: {} is being written by another call — hint: name the file, or try again",
                held.display()
            );
        }
        writing.extend(outputs.iter().cloned());
        Ok(Self(outputs.to_vec()))
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        let mut writing = WRITING.lock().unwrap_poison();
        for path in &self.0 {
            writing.remove(path);
        }
    }
}

/// [`FILE_MARKER`] around one produced file's absolute path — the line every producing
/// operation's answer carries.
pub(crate) fn file_marker(path: &Path) -> String {
    format!("{FILE_MARKER}{}]", path.to_string_lossy())
}

/// The marker a produced file's answer carries: a deliverable picture is named with the image
/// marker, every other file with [`file_marker`], so a reply attaches the picture and links the
/// file.
pub(crate) fn produced_file_marker(path: &Path) -> String {
    if crate::util::has_extension(path, crate::util::DELIVERABLE_IMAGE_EXTENSIONS) {
        format!("[IMAGE:{}]", path.to_string_lossy())
    } else {
        file_marker(path)
    }
}

pub(crate) fn describe(prefix: &str, names: &[String], sizes: &[u64]) -> String {
    if names.len() == 1 {
        return format!(
            "{prefix} {} ({})",
            names[0],
            super::listing::human_readable_size(sizes[0])
        );
    }
    let list = names
        .iter()
        .zip(sizes)
        .map(|(name, size)| format!("{name} ({})", super::listing::human_readable_size(*size)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("{prefix} {} files: {list}", names.len())
}

/// Strip a string to one safe file-name component: the directory part dropped, the reserved
/// punctuation neutralized and removed, and the result trimmed and length-capped.
#[must_use]
fn clean_component(raw: &str) -> String {
    // Any directory part is dropped: the tool chooses the directory, so a name must not steer it.
    let last = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let cleaned: String = crate::util::neutralized_name(last)
        .chars()
        .filter(|c| !matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
        .collect();
    let capped: String = cleaned
        .trim_matches(['.', ' '])
        .chars()
        .take(MAX_BASE_CHARS)
        .collect();
    capped.trim_matches(['.', ' ']).to_string()
}

/// `name` without a trailing extension the tool appends itself.
#[must_use]
fn strip_output_extension(name: &str) -> &str {
    let Some((stem, _)) = name.rsplit_once('.') else {
        return name;
    };
    if stem.is_empty() {
        return name;
    }
    // The tool appends the family's own extension — the OOXML families' and PDF's alike — so one
    // already carried is dropped; any other trailing extension is the model's name and is kept.
    if family_of(Path::new(name)).is_some() {
        stem
    } else {
        name
    }
}

/// Sanitize a `file_name` to one safe path component, falling back to the cleaned default when
/// the model's name leaves nothing usable; a trailing extension the tool appends is stripped.
#[must_use]
pub(crate) fn sanitize_base(raw: Option<&str>, fallback: &str) -> String {
    let candidate = raw.map_or_else(|| clean_component(fallback), clean_component);
    let preferred = strip_output_extension(&candidate);
    if preferred.is_empty() {
        clean_component(fallback)
    } else {
        preferred.to_string()
    }
}

#[must_use]
fn default_base(format: &str) -> &'static str {
    match format {
        "xlsx" => "spreadsheet",
        "pptx" => "presentation",
        _ => "document",
    }
}

/// The default base name for an action that edits an input: the input's stem plus what the
/// action did to it.
#[must_use]
fn input_base(input: &Path, suffix: &str) -> String {
    format!("{}_{suffix}", crate::util::name_stem(&file_name_of(input)))
}

/// The file-name spelling of a path, or the path's whole spelling when it has none.
#[must_use]
fn file_name_of(path: &Path) -> String {
    crate::util::file_name_or_path(&path.to_string_lossy()).to_string()
}

/// The family a file NAME claims, from its extension alone — what a copy of it is written as, and
/// the one verdict left to the name where the bytes decide nothing.
#[must_use]
fn family_of(path: &Path) -> Option<Family> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    Family::ALL
        .into_iter()
        .find(|family| family.extensions().contains(&extension.as_str()))
}

/// The extension a copy of `input` is written with: the input's own when its name is the family
/// its bytes are (a `.docm` copy stays one, macros and all), the family's name otherwise. It is the
/// engine's own rule, restated here because the tool reserves the name before the engine writes it.
#[must_use]
fn copy_extension(input: &Path, family: Family) -> String {
    match family_of(input) {
        Some(named) if named == family => input.extension().map_or_else(
            || family.as_str().to_string(),
            |ext| ext.to_string_lossy().to_ascii_lowercase(),
        ),
        _ => family.as_str().to_string(),
    }
}

#[must_use]
fn path_strings(paths: &[PathBuf]) -> Vec<String> {
    paths
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_ws_named;

    /// The workspace-confined document tool — what every Assistant but the admin's gets.
    fn confined_document() -> DocumentTool {
        DocumentTool::new(PathAccess::Workspace)
    }

    fn workspace() -> (tempfile::TempDir, crate::Workspace) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        // The workspace path must be canonical, as a stored one is: a raw `/tmp` spelling
        // diverges from macOS's `/private/tmp` and every read would be refused.
        let path = std::fs::canonicalize(dir.path()).expect("canonical workspace");
        let ws = test_ws_named(&path.to_string_lossy(), "document-test");
        (dir, ws)
    }

    fn write_fixture(ws: &Workspace, name: &str, bytes: &[u8]) -> PathBuf {
        let path = ws.as_path().join(name);
        std::fs::write(&path, bytes).expect("write fixture");
        path
    }

    /// A package whose only part is `part`: the family verdict reads the container's own entry
    /// names.
    fn package_with(part: &str) -> Vec<u8> {
        crate::util::test::zip_bytes(&[(part, b"<x/>")])
    }

    /// A genuinely encrypted package: a CFB container declaring both streams genuine encryption
    /// writes.
    fn encrypted_package() -> Vec<u8> {
        crate::document::test_fixtures::cfb(&[
            ("EncryptionInfo", b"info".as_slice()),
            ("EncryptedPackage", b"data".as_slice()),
        ])
    }

    /// A legacy `.doc`: a CFB container declaring the old Word stream.
    fn legacy_doc() -> Vec<u8> {
        crate::document::test_fixtures::cfb(&[("WordDocument", b"legacy word".as_slice())])
    }

    /// A one-page PDF with a single fillable field named `name`; no writer authors a form, so the
    /// fixture is written here.
    fn fillable_pdf() -> Vec<u8> {
        crate::document::test_fixtures::assemble_pdf(&[
            b"<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] /DA (/Helv 0 Tf 0 g) >> >>"
                .to_vec(),
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
              /Resources << /Font << /Helv 4 0 R >> >> /Annots [5 0 R] >>"
                .to_vec(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
            b"<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /Rect [72 700 300 730] \
              /P 3 0 R /V () /DA (/Helv 12 Tf 0 g) >>"
                .to_vec(),
        ])
    }

    /// A block only a Word document can hold is refused for every other format, before an
    /// output is reserved.
    #[tokio::test]
    async fn a_docx_only_block_is_refused_for_another_format() {
        let (_dir, ws) = workspace();
        for (format, block) in [
            ("pptx", json!({ "type": "page_break" })),
            ("pdf", json!({ "type": "contents" })),
            (
                "pptx",
                json!({ "type": "link", "text": "x", "url": "https://example.com" }),
            ),
            (
                "pdf",
                json!({ "type": "paragraph", "text": "x", "footnote": "note" }),
            ),
        ] {
            let err = resolve_content(
                &ws,
                &json!({ "content": [block.clone()] }),
                format,
                PathAccess::Workspace,
            )
            .await
            .expect_err("a block only a .docx holds must be refused");
            assert!(
                err.to_string().contains(".docx"),
                "the refusal must name the format it belongs to: {err}"
            );
        }
    }

    /// A link's address follows an allowlist of schemes, and the document carries the address the
    /// parse produced rather than the raw string.
    #[tokio::test]
    async fn a_link_address_must_be_followable() {
        let (_dir, ws) = workspace();
        let err = resolve_content(
            &ws,
            &json!({ "content": [{ "type": "link", "text": "x", "url": "example.com" }] }),
            "docx",
            PathAccess::Workspace,
        )
        .await
        .expect_err("an address without a scheme cannot be followed");
        assert!(
            err.to_string().contains("absolute URL"),
            "the refusal must say what a link's address is: {err}"
        );
        let err = resolve_content(
            &ws,
            &json!({ "content": [{ "type": "link", "text": "x", "url": "javascript:alert(1)" }] }),
            "docx",
            PathAccess::Workspace,
        )
        .await
        .expect_err("a scheme outside the allowlist must be refused");
        assert!(
            err.to_string()
                .contains("must be an http, https, mailto or tel address"),
            "the refusal must name the schemes a link may use: {err}"
        );
        // Parsing trims the space around an address and skips an embedded tab or newline, so the
        // block carries the parsed one.
        let resolved = resolve_content(
            &ws,
            &json!({ "content": [{ "type": "link", "text": "x", "url": " https://exa\nmple.com " }] }),
            "docx",
            PathAccess::Workspace,
        )
        .await
        .expect("a padded http address is the same address");
        assert_eq!(
            resolved[0]["url"],
            json!("https://example.com/"),
            "the document would state an address other than the one that parses: {resolved}"
        );
    }

    /// A crop's area is checked at the boundary, so the format never answers with a smaller crop
    /// than was asked: an area past the page, with no size or with a missing side is refused.
    #[tokio::test]
    async fn pdf_crop_refuses_an_area_it_cannot_crop() {
        let (_dir, ws) = workspace();
        // The check runs before the file is opened as a PDF, so a stub is enough.
        let source = ws.as_path().join("stub.pdf");
        std::fs::write(&source, b"%PDF-1.4\n").expect("write stub pdf");
        for (area, expected) in [
            (
                json!({ "x": 0.5, "y": 0.0, "width": 0.6, "height": 1.0 }),
                "reaches past the page",
            ),
            (
                json!({ "x": 0.0, "y": 0.0, "width": 0.0, "height": 1.0 }),
                "must have a size",
            ),
            (
                json!({ "x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0, "top": 0.0 }),
                "unknown area key \"top\"",
            ),
            (
                json!({ "x": 0.0, "y": 0.0, "width": 1.0 }),
                "\"area\" has no \"height\"",
            ),
            (Value::Null, "missing required argument \"area\""),
        ] {
            let mut args = json!({
                "action": "pdf_crop", "path": source.to_string_lossy(),
            });
            if !area.is_null() {
                args["area"] = area;
            }
            let err = confined_document()
                .execute(&ws, args)
                .await
                .expect_err("an area the tool cannot crop must be refused");
            let message = err.to_string();
            assert!(message.starts_with("usage:"), "got: {message}");
            assert!(
                message.contains(expected),
                "expected {expected:?}, got: {message}"
            );
        }
    }

    /// A document's input follows the caller's access: the admin's from anywhere, a guest's
    /// inside its own workspace.
    #[tokio::test]
    async fn inputs_follow_the_callers_access() {
        let (dir, ws) = workspace();
        let outside = tempfile::TempDir::new().unwrap();
        let sample = outside.path().join("sample.docx");
        std::fs::write(&sample, b"a sample the engine would take").unwrap();
        let path = sample.to_string_lossy().to_string();

        let err = resolve_input(&ws, &path, PathAccess::Workspace)
            .await
            .expect_err("a guest's input must stay inside its workspace");
        assert!(
            err.to_string().contains("outside the workspace"),
            "the refusal must name the boundary: {err}"
        );
        resolve_input(&ws, &path, PathAccess::Unrestricted)
            .await
            .expect("the admin's input may be read from anywhere");

        drop((dir, outside));
    }

    /// An encrypted package is the password verdict, not the old formats' sentence or a wrong-family
    /// one: the engine's own classifier reads the container's two encryption streams. The verdict
    /// must win over every action's own family check — the write path refuses the input on it, which
    /// is what keeps an encrypted workbook from being written as if it were an ordinary one.
    #[tokio::test]
    async fn an_encrypted_package_is_the_password_verdict() {
        let (_dir, ws) = workspace();
        for name in ["secret.docx", "secret.xlsx", "secret.pptx"] {
            let secret = write_fixture(&ws, name, &encrypted_package());

            let err = confined_document()
                .execute(
                    &ws,
                    json!({
                        "action": "docx_edit", "path": secret.to_string_lossy(),
                        "edits": [{ "op": "replace_text", "find": "x", "replace": "y" }],
                    }),
                )
                .await
                .expect_err("an encrypted package cannot be edited");
            let message = err.to_string();
            assert!(
                message.contains("password-protected"),
                "{name}: the edit refusal must give the read path's verdict: {message}"
            );
            assert!(
                !message.contains("save it as one of the OOXML families"),
                "{name}: a password is not a reason to convert the file: {message}"
            );

            let err = confined_document()
                .execute(
                    &ws,
                    json!({
                        "action": "fill_template", "file_name": "copy",
                        "path": secret.to_string_lossy(), "values": { "name": "Имя" },
                    }),
                )
                .await
                .expect_err("an encrypted package cannot be filled");
            let message = err.to_string();
            assert!(
                message.contains("password-protected"),
                "{name}: the fill refusal must give the read path's verdict: {message}"
            );
            assert!(
                message.contains(name),
                "{name}: the refusal must name the file: {message}"
            );
        }
    }

    /// The one file an answer names, whichever marker it carries.
    fn produced_path(text: &str) -> PathBuf {
        for marker in [FILE_MARKER, "[IMAGE:"] {
            if let Some(path) = text
                .split(marker)
                .nth(1)
                .and_then(|rest| rest.split(']').next())
            {
                return PathBuf::from(path);
            }
        }
        panic!("the answer names the file it produced: {text}");
    }

    /// A call the tool carries out for real, answering the file it produced.
    async fn produce(ws: &Workspace, call: Value) -> PathBuf {
        let text = confined_document()
            .execute(ws, call)
            .await
            .unwrap_or_else(|error| panic!("{error:#}"));
        produced_path(&text)
    }

    /// `render` draws one page of a Word document, a workbook or a deck as well as of a PDF, and a
    /// deck's page is named by its slide's own number: with no page named the count is stated, and a
    /// page past the end is refused.
    #[tokio::test]
    async fn render_draws_an_office_page() {
        let (_dir, ws) = workspace();
        let document = produce(
            &ws,
            json!({
                "action": "create", "format": "docx", "file_name": "drawn",
                "content": [{"type": "heading", "text": "Report", "level": 1},
                            {"type": "paragraph", "text": "Body text."}],
            }),
        )
        .await;
        let deck = produce(
            &ws,
            json!({
                "action": "create", "format": "pptx", "file_name": "drawn-deck",
                "content": [{"type": "heading", "text": "One", "level": 1},
                            {"type": "paragraph", "text": "First slide."},
                            {"type": "heading", "text": "Two", "level": 1},
                            {"type": "paragraph", "text": "Second slide."}],
            }),
        )
        .await;
        let workbook = produce(
            &ws,
            json!({
                "action": "create", "format": "xlsx", "file_name": "drawn-sheet",
                "sheets": [{"name": "Data", "rows": [["Item", "Qty"], ["Bolts", 12]]}],
            }),
        )
        .await;

        for (path, page) in [(&document, 1), (&deck, 1), (&deck, 2), (&workbook, 1)] {
            let text = confined_document()
                .execute(
                    &ws,
                    json!({ "action": "render", "path": path.to_string_lossy(), "page": page }),
                )
                .await
                .unwrap_or_else(|error| panic!("{} page {page}: {error:#}", path.display()));
            let drawn = produced_path(&text);
            let bytes = std::fs::read(&drawn).expect("the picture is readable");
            assert!(
                bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]),
                "{} page {page}: a page becomes an ordinary PNG",
                path.display()
            );
        }

        // A page no document has is refused with the count, and a document of several pages must
        // be asked for one.
        let error = confined_document()
            .execute(
                &ws,
                json!({ "action": "render", "path": deck.to_string_lossy(), "page": 9 }),
            )
            .await
            .expect_err("a deck has no ninth slide");
        assert!(error.to_string().contains("no page 9"), "got: {error}");
        let error = confined_document()
            .execute(
                &ws,
                json!({ "action": "render", "path": deck.to_string_lossy() }),
            )
            .await
            .expect_err("a deck of several slides must be asked for one");
        assert!(
            error.to_string().contains("page(s) — name the page"),
            "got: {error}"
        );
    }

    /// A workspace-only tool refuses a path outside the workspace.
    #[tokio::test]
    async fn refuses_a_sample_outside_the_workspace() {
        let (_dir, ws) = workspace();
        let outside = tempfile::NamedTempFile::new().expect("temp file");
        let err = confined_document()
            .execute(
                &ws,
                json!({
                    "action": "fill_template",
                    "path": outside.path().to_string_lossy(),
                    "values": {},
                }),
            )
            .await
            .expect_err("a sample outside the workspace must be refused");
        assert!(
            err.to_string().contains("outside the workspace"),
            "got: {err}"
        );
    }

    /// A `generated` that is a symlink would take every output write wherever it points, so the
    /// reservation refuses it before it creates anything.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_symlinked_generated_directory_is_refused() {
        let (dir, ws) = workspace();
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).expect("target directory");
        let generated = ws.as_path().join("generated");
        std::os::unix::fs::symlink(&elsewhere, &generated).expect("symlink generated");

        let err = reserve(&generated, "report", "docx")
            .await
            .expect_err("a symlinked generated directory must be refused");
        assert!(err.to_string().starts_with("forbidden:"), "got: {err}");
        assert!(
            std::fs::read_dir(&elsewhere)
                .expect("target directory")
                .next()
                .is_none(),
            "nothing may be written through the symlink"
        );
    }

    /// The generated directory's entry count: how a test proves a refused call left no output
    /// behind.
    fn generated_count(ws: &Workspace) -> usize {
        std::fs::read_dir(ws.as_path().join(GENERATED_DIR)).map_or(0, std::iter::Iterator::count)
    }

    /// The three edit actions address a file's own FAMILY, from its bytes and never its name:
    /// another family, a PDF, no document and an old `.doc`/`.xls`/`.ppt` are each refused for
    /// what they really are.
    #[tokio::test]
    async fn editing_refuses_an_input_of_another_family() {
        let (_dir, ws) = workspace();
        let legacy = "an old .doc/.xls/.ppt file is read but never edited";
        let cases = [
            // The input's own bytes, not its name, are what each action takes.
            ("report.doc", legacy_doc(), "docx_edit", legacy),
            ("sheet.xls", legacy_doc(), "xlsx_edit", legacy),
            ("deck.ppt", legacy_doc(), "pptx_edit", legacy),
            (
                "paper.pdf",
                fillable_pdf(),
                "docx_edit",
                "edits only a .docx/.docm file",
            ),
            (
                "paper.pdf",
                fillable_pdf(),
                "xlsx_edit",
                "edits only a .xlsx/.xlsm file",
            ),
            (
                "paper.pdf",
                fillable_pdf(),
                "pptx_edit",
                "edits only a .pptx/.pptm file",
            ),
            // A real package under another family's name is refused as the family it really
            // holds, and pointed at the action that edits it.
            (
                "report.docx",
                package_with("xl/workbook.xml"),
                "docx_edit",
                "which is really an .xlsx package",
            ),
            (
                "sheet.xlsx",
                package_with("ppt/presentation.xml"),
                "xlsx_edit",
                "which is really a .pptx package",
            ),
            // A container that is no document is not called one.
            (
                "notes.msg",
                crate::document::test_fixtures::cfb(&[("__properties_version1.0", b"outlook")]),
                "docx_edit",
                "which is not a Word, Excel, PowerPoint or PDF document",
            ),
        ];
        for (name, bytes, action, expected) in cases {
            std::fs::write(ws.as_path().join(name), &bytes).expect("write input");
            let err = confined_document()
                .execute(
                    &ws,
                    json!({
                        "action": action, "path": name,
                        "edits": [{ "op": "replace_text", "find": "x", "replace": "y" }],
                    }),
                )
                .await
                .expect_err("a wrong-family input must be refused");
            assert!(
                err.to_string().contains(expected),
                "{action} on {name}: expected {expected:?}, got {err}"
            );
        }
        assert_eq!(generated_count(&ws), 0, "a refused call left an output");

        // An encrypted package is the password verdict whatever its name says — and an
        // old-format document under that same name is not.
        for (name, bytes, expected) in [
            ("encrypted.docx", encrypted_package(), "password-protected"),
            ("container.doc", legacy_doc(), legacy),
        ] {
            std::fs::write(ws.as_path().join(name), &bytes).expect("write input");
            let err = confined_document()
                .execute(
                    &ws,
                    json!({
                        "action": "docx_edit", "path": name,
                        "edits": [{ "op": "replace_text", "find": "x", "replace": "y" }],
                    }),
                )
                .await
                .expect_err("a container is refused for what it really holds");
            assert!(
                err.to_string().contains(expected),
                "{name}: expected {expected:?}, got {err}"
            );
        }
        assert_eq!(generated_count(&ws), 0, "a refused call left an output");
    }

    /// Both call shapes are accepted: the flat one, the nested one the schema describes, and the
    /// chrome-shaped one; anything else is refused with the shape the caller was expected to use.
    #[tokio::test]
    async fn a_nested_action_call_is_dispatched_like_a_flat_one() {
        let (_dir, ws) = workspace();
        assert_eq!(
            normalize_call(&json!({
                "action": { "pdf_rotate": { "path": "a.pdf", "degrees": 90 } },
                "file_name": "turned",
            }))
            .expect("the nested shape"),
            json!({
                "action": "pdf_rotate", "path": "a.pdf", "degrees": 90, "file_name": "turned"
            })
        );
        assert_eq!(
            normalize_call(&json!({ "action": "pdf_rotate", "pdf_rotate": { "degrees": 90 } }))
                .expect("the chrome shape"),
            json!({ "action": "pdf_rotate", "degrees": 90 })
        );
        // An argument stated beside the action object is the caller's: kept rather than dropped,
        // so a nested call cannot widen into a call the caller did not make.
        assert_eq!(
            normalize_call(&json!({
                "action": { "pdf_text": { "path": "a.pdf", "text": "x" } },
                "pages": ["1"],
            }))
            .expect("the nested shape with a selection beside it"),
            json!({ "action": "pdf_text", "path": "a.pdf", "text": "x", "pages": ["1"] })
        );
        for bad in [
            json!({ "action": 5 }),
            json!({ "action": ["pdf_rotate"] }),
            json!({ "action": { "a": 1, "b": 2 } }),
            json!({ "action": {} }),
        ] {
            let err = normalize_call(&bad).expect_err("a shape the tool cannot read");
            assert!(err.to_string().contains("\"action\""), "{bad}: {err}");
        }
        // A call naming no action at all is answered with the actions it could name, which the
        // generic "missing required field" refusal cannot.
        let err = normalize_call(&json!({ "path": "a.pdf" })).expect_err("a call with no action");
        assert!(err.to_string().contains("pdf_rotate"), "{err}");

        // Dispatch follows the normalisation: the nested call meets the same refusal the flat one
        // does.
        let pdf = write_fixture(&ws, "base.pdf", &fillable_pdf());
        let err = confined_document()
            .execute(
                &ws,
                json!({
                    "action": { "pdf_rotate": { "path": pdf.to_string_lossy(), "degrees": 45 } }
                }),
            )
            .await
            .expect_err("45 degrees is not a multiple of 90");
        assert!(err.to_string().contains("multiple of 90"), "got: {err}");
    }

    /// A `null` for an optional edit field is absent, and the request spells it that way: the
    /// engine reads a null as a value, which would strip a run's own bold or be read as text.
    #[test]
    fn edit_nulls_are_dropped_before_the_request_is_forwarded() {
        let docx = validate_edits(
            Family::Docx,
            &json!({ "edits": [
                { "op": "format_text", "find": "x", "bold": null, "size": 24 },
                { "op": "insert_text", "find": "x", "insert": "y", "position": null },
                { "op": "add_paragraph", "text": "z", "after": null },
            ]}),
        )
        .expect("valid docx edits");
        assert_eq!(
            docx,
            json!([
                { "op": "format_text", "find": "x", "size": 24 },
                { "op": "insert_text", "find": "x", "insert": "y" },
                { "op": "add_paragraph", "text": "z" },
            ])
        );

        // The normalized `value` survives beside the dropped `number_format`, and the nested
        // null inside the `border` object is dropped at that level too.
        let xlsx = validate_edits(
            Family::Xlsx,
            &json!({ "edits": [
                { "op": "set_cell", "sheet": "S", "cell": "A1", "value": 1,
                  "number_format": null },
                { "op": "format_cells", "sheet": "S", "range": "A1",
                  "border": { "top": null, "left": true } },
            ]}),
        )
        .expect("valid xlsx edits");
        assert_eq!(
            xlsx,
            json!([
                { "op": "set_cell", "sheet": "S", "cell": "A1", "value": 1 },
                { "op": "format_cells", "sheet": "S", "range": "A1",
                  "border": { "left": true } },
            ])
        );

        let pptx = validate_edits(
            Family::Pptx,
            &json!({ "edits": [
                { "op": "add_paragraph", "slide": 1, "text": "z", "after": null,
                  "level": null },
                { "op": "add_slide", "after": null, "title": null, "bullets": null },
            ]}),
        )
        .expect("valid pptx edits");
        assert_eq!(
            pptx,
            json!([
                { "op": "add_paragraph", "slide": 1, "text": "z" },
                { "op": "add_slide" },
            ])
        );
    }
}
