//! The `photocraft` tool: an image in, the engine's own commands applied, a new file out.
//!
//! The vendor program and the layer driving it live in [`crate::photocraft`]; this module owns only
//! the model-facing surface. It imposes no path boundary, but an input must exist, a `run` output
//! is claimed by creating it and a `batch` folder must be new or empty, so the tool's own output
//! never overwrites an existing file — a chain command that writes files itself writes where it is
//! told, and `error_log` replaces the file it names. A refused request leaves no file behind, while
//! a `batch` that fails partway keeps what it wrote. A `run` opens one document, or creates a canvas
//! from nothing when the caller gives `canvas` instead of `input` — a canvas has no input format, so
//! it is PNG. Advertised always: the managed copy is the product's own.

use std::path::{Path, PathBuf};

use super::string_property;
use async_trait::async_trait;
use serde_json::json;

use crate::photocraft::Step;
use crate::tools::path::PathAccess;
use crate::util::UnwrapPoison as _;
use crate::{Tool, Workspace};

/// The actions the schema declares and the dispatch serves.
const ALL: [&str; 5] = ["reference", "commands", "inspect", "run", "batch"];

/// The formats a fresh `run` output keeps: every extension the vendor can WRITE — so a PSD or PSB
/// stays layered instead of being flattened — and PNG for everything else, so a fresh output never
/// names a destination the save fails on.
const WRITABLE_OUTPUT_EXTENSIONS: [&str; 42] = [
    "png", "apng", "jpg", "jpeg", "jpe", "jfif", "webp", "gif", "bmp", "dib", "tga", "icb", "vda",
    "vst", "ico", "pnm", "pbm", "pgm", "ppm", "pam", "pfm", "dds", "qoi", "exr", "hdr", "fits",
    "fit", "fts", "dpx", "jxl", "jls", "cin", "iff", "lbm", "ilbm", "pdf", "tif", "tiff", "psd",
    "psb", "ora", "pcraft",
];

/// The `photocraft` tool: its paths are unrestricted for every caller (see the module docs).
pub(crate) struct PhotocraftTool;

impl PhotocraftTool {
    const NAME: &'static str = "photocraft";
}

const METADATA_VALUES: [&str; 3] = ["all", "none", "scrub"];
const TIFF_COMPRESSION_VALUES: [&str; 3] = ["none", "lzw", "zip"];
const TIFF_TRANSPARENCY_VALUES: [&str; 2] = ["on", "off"];
const TGA_BITS_VALUES: [u32; 2] = [24, 32];
const DPX_BITS_VALUES: [u32; 4] = [8, 10, 12, 16];
const DDS_COMPRESSION_VALUES: [&str; 4] = ["none", "bc1", "bc2", "bc3"];
const JPEG_FORMAT_VALUES: [&str; 3] = ["baseline", "optimized", "progressive"];

fn bool_arg(description: &str) -> serde_json::Value {
    json!({ "type": "boolean", "description": description })
}

fn choice_arg(values: &[&str], description: &str) -> serde_json::Value {
    json!({ "type": "string", "enum": values, "description": description })
}

fn integer_choice_arg(values: &[u32], description: &str) -> serde_json::Value {
    json!({ "type": "integer", "enum": values, "description": description })
}

fn chain_arg() -> serde_json::Value {
    json!({
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "params": { "type": "object" }
            },
            "required": ["command"]
        },
        "description": "Steps applied in order: `{\"command\": \"<id>\", \"params\": {...}}`."
    })
}

/// The export settings both `run` and `batch` take.
fn export_properties() -> serde_json::Map<String, serde_json::Value> {
    let mut props = serde_json::Map::new();
    props.insert(
        "format".to_string(),
        string_property(
            "Output format extension: names a fresh `generated/` output; with `output`, must match \
             its extension; batch converts to it when there is no `chain`/`actions`.",
        ),
    );
    props.insert(
        "quality".to_string(),
        json!({
            "type": "integer",
            "minimum": 1,
            "maximum": 100,
            "description": "JPEG/WebP quality, 1-100."
        }),
    );
    props.insert(
        "metadata".to_string(),
        choice_arg(
            &METADATA_VALUES,
            "Export metadata: `all` keeps XMP, text and EXIF; `none` drops XMP/text; `scrub` also drops EXIF.",
        ),
    );
    props.insert("tiff_layers".to_string(), bool_arg("Keep layers in TIFF."));
    props.insert(
        "tiff_compression".to_string(),
        choice_arg(&TIFF_COMPRESSION_VALUES, "TIFF compression."),
    );
    props.insert(
        "tiff_transparency".to_string(),
        choice_arg(&TIFF_TRANSPARENCY_VALUES, "TIFF transparency."),
    );
    props.insert(
        "tiff_pyramid".to_string(),
        bool_arg("Write a TIFF image pyramid."),
    );
    props.insert(
        "tga_bits".to_string(),
        integer_choice_arg(&TGA_BITS_VALUES, "TGA bits per pixel."),
    );
    props.insert(
        "dpx_bits".to_string(),
        integer_choice_arg(&DPX_BITS_VALUES, "DPX bits per sample."),
    );
    props.insert(
        "dds_compression".to_string(),
        choice_arg(&DDS_COMPRESSION_VALUES, "DDS texture compression."),
    );
    props.insert(
        "dds_mipmaps".to_string(),
        bool_arg("Write a DDS full mip chain."),
    );
    props.insert(
        "jpeg_format".to_string(),
        choice_arg(&JPEG_FORMAT_VALUES, "JPEG scan type."),
    );
    props.insert(
        "pcraft_full_composite".to_string(),
        bool_arg("Flattened composite in `.pcraft` output."),
    );
    props.insert(
        "no_maximize_compatibility".to_string(),
        bool_arg("Layered PSD/PSB without the merged image."),
    );
    props.insert(
        "gpu".to_string(),
        bool_arg("Prefer GPU rendering; `false` forces CPU."),
    );
    props
}

/// One action's `oneOf` entry: its arguments and which are required.
#[expect(clippy::too_many_lines)] // the one place every action's arguments are stated
fn action_schema(action: &str) -> serde_json::Value {
    match action {
        "reference" => super::action_entry_schema(
            "reference",
            "The full PhotoCraft reference: every action and field, formats, export options and examples.",
            &[],
            &json!({}),
        ),
        "commands" => super::action_entry_schema(
            "commands",
            "List the engine's command registry, optionally narrowed by filter.",
            &[],
            &json!({
                "filter": string_property("Text to narrow the command registry by."),
            }),
        ),
        "inspect" => super::action_entry_schema(
            "inspect",
            "Report a document's size, colour mode, depth, layers and the format its name gives; \
             JSON, or a plain-text note keeping the format when the report is too large to capture.",
            &["input"],
            &json!({
                "input": string_property("The document to inspect."),
                "detail": bool_arg("Also list text runs, paragraph runs, anti-aliasing and full layer effects."),
            }),
        ),
        "run" => {
            let mut props = export_properties();
            props.insert(
                "input".to_string(),
                string_property("The document to open."),
            );
            props.insert(
                "canvas".to_string(),
                json!({
                    "type": "object",
                    "description": "Parameters for a new canvas instead of `input`."
                }),
            );
            props.insert(
                "output".to_string(),
                string_property("The file to write; a fresh file in `generated/` when omitted."),
            );
            props.insert("chain".to_string(), chain_arg());
            props.insert(
                "pdf_dpi".to_string(),
                json!({
                    "type": "integer",
                    "minimum": 1,
                    "description": "PDF import resolution in DPI (default 300)."
                }),
            );
            props.insert(
                "pdf_pages".to_string(),
                string_property(
                    "PDF pages to import, 1-based, like \"3\" or \"2-7\" (default all).",
                ),
            );
            super::action_entry_schema(
                "run",
                "Open one document or a new canvas, apply a chain and save.",
                &[],
                &serde_json::Value::Object(props),
            )
        }
        "batch" => {
            let mut props = export_properties();
            for property in props.values_mut() {
                if let Some(property) = property.as_object_mut() {
                    property.remove("description");
                }
            }
            props.insert(
                "input".to_string(),
                string_property("The folder of documents to process."),
            );
            props.insert(
                "output".to_string(),
                string_property("The folder to write the results into; new or empty."),
            );
            props.insert("chain".to_string(), chain_arg());
            props.insert(
                "actions".to_string(),
                string_property("An existing actions file: a .atn, actions.json or droplet."),
            );
            props.insert(
                "action_name".to_string(),
                string_property("With `actions`: which named action of an Actions set to play."),
            );
            props.insert(
                "recursive".to_string(),
                bool_arg("Include images in subfolders; every result goes flat into output."),
            );
            props.insert(
                "naming".to_string(),
                string_property(
                    "Name each result with tokens such as {name}, {serial}, {date}, {ext}; the \
                     extension is appended only when the template includes {ext}.",
                ),
            );
            props.insert(
                "start_serial".to_string(),
                json!({
                    "type": "integer",
                    "minimum": 1,
                    "description": "First serial number used by `naming`."
                }),
            );
            props.insert(
                "stop_on_error".to_string(),
                bool_arg("Stop after the first failed input."),
            );
            props.insert(
                "error_log".to_string(),
                string_property(
                    "Write failed inputs and reasons to this text file, replacing any file already \
                     there.",
                ),
            );
            super::action_entry_schema(
                "batch",
                "Apply a chain, format conversion or actions file to every file in a folder, \
                 taking the same export options as `run`.",
                &["input", "output"],
                &serde_json::Value::Object(props),
            )
        }
        other => unreachable!("unknown photocraft action {other:?}"),
    }
}

#[async_trait]
impl Tool for PhotocraftTool {
    fn name(&self) -> &'static str {
        Self::NAME
    }

    fn parameters_schema(&self) -> serde_json::Value {
        let mut schema = super::tool_params_schema(
            &json!({
                "action": {
                    "oneOf": ALL.iter().map(|action| action_schema(action)).collect::<Vec<_>>()
                }
            }),
            &["action"],
        );
        schema["additionalProperties"] = json!(false);
        schema
    }

    fn preserve_full_output(&self) -> bool {
        // The reference document arrives whole; every other answer is capped at MAX_ANSWER_CHARS.
        true
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        Ok(self.dispatch(ws, args).await?.text)
    }

    /// A command-line caller reads the same answer, plus the shortfall flag for its exit code.
    async fn execute_answer(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<super::ToolAnswer> {
        self.dispatch(ws, args).await
    }

    fn format_media_result(&self, output_path: &Path) -> String {
        super::document::produced_file_marker(output_path)
    }
}

/// The hint a caller gets for the `action` argument, spelled once.
fn one_of() -> String {
    format!("use one of {}", ALL.join(", "))
}

impl PhotocraftTool {
    /// The one dispatch both entry points read: only a batch can be partial.
    async fn dispatch(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<super::ToolAnswer> {
        let args = super::flatten_action(&args)?;
        crate::tools::automations::refuse_unusable_arguments(
            self,
            &args,
            "the photocraft reference lists every action and field it accepts",
        )?;
        let Some(action) = super::get_opt_str_strict(&args, "action")? else {
            return Err(required("action", &one_of()));
        };
        match action {
            "reference" => Ok(super::ToolAnswer::done(crate::prompt::load_prompt(
                "reference/photocraft.md",
            ))),
            "commands" => {
                let filter = super::get_opt_named_str(&args, "filter")?;
                Ok(super::ToolAnswer::done(
                    crate::photocraft::listing(filter).await?,
                ))
            }
            "inspect" => {
                let input = named(&args, "input", "name the document to inspect")?;
                let input = existing(ws, input, Kind::File).await?;
                let detail = super::get_bool(&args, "detail", false)?;
                Ok(super::ToolAnswer::done(
                    crate::photocraft::inspect(&input, detail).await?,
                ))
            }
            "run" => Ok(super::ToolAnswer::done(self.run(ws, &args).await?)),
            "batch" => {
                let report = self.batch(ws, &args).await?;
                Ok(if report.partial {
                    super::ToolAnswer::partial(report.answer)
                } else {
                    super::ToolAnswer::done(report.answer)
                })
            }
            other => anyhow::bail!("usage: unknown action {other:?} — hint: {}", one_of()),
        }
    }

    /// `run` — open one document or create a canvas, apply the chain, save into a new file.
    async fn run(&self, ws: &Workspace, args: &serde_json::Value) -> anyhow::Result<String> {
        // The chain first: a malformed one is refused before anything is claimed.
        let chain = parse_chain(args)?;
        // A document to open, or the vendor's new-document parameters: exactly one.
        let canvas = canvas_arg(args)?;
        let input = match (super::get_opt_named_str(args, "input")?, canvas.is_some()) {
            (Some(input), false) => Some(existing(ws, input, Kind::File).await?),
            (Some(_), true) => anyhow::bail!(
                "usage: name `input` or `canvas`, not both — hint: `input` opens a document and \
                 `canvas` starts from nothing"
            ),
            (None, true) => None,
            (None, false) => {
                return Err(required(
                    "input",
                    "name a document to open, or `canvas` to start from nothing",
                ));
            }
        };
        let export = export_options(args)?;
        let pdf = pdf_import(args, input.as_deref())?;
        let output = match super::get_opt_named_str(args, "output")? {
            Some(requested) => {
                let path = resolve_path(ws, requested)?;
                if let Some(format) = &export.format {
                    check_format_matches_output(format, &path)?;
                }
                claim_output(&path).await?;
                path
            }
            None => fresh_output(ws, input.as_deref(), export.format.as_deref()).await?,
        };
        let answer = match crate::photocraft::run_chain(
            input.as_deref(),
            canvas.as_ref(),
            &chain,
            &output,
            &export,
            &pdf,
        )
        .await
        {
            Ok(answer) => answer,
            Err(error) => {
                // The claimed name must not be left behind empty or half-written.
                let _ = tokio::fs::remove_file(&output).await;
                return Err(error);
            }
        };
        let marker = self.format_media_result(&output);
        // The vendor answers one JSON line per step; the marker is appended after the answer.
        let answer = crate::photocraft::capped_lines(
            &answer,
            crate::photocraft::MAX_ANSWER_CHARS.saturating_sub(marker.chars().count() + 1),
            "step",
            "",
        );
        Ok(if answer.is_empty() {
            marker
        } else {
            format!("{answer}\n{marker}")
        })
    }

    /// `batch` — one chain, conversion or actions file over every file in a folder, into a new or
    /// empty folder.
    async fn batch(
        &self,
        ws: &Workspace,
        args: &serde_json::Value,
    ) -> anyhow::Result<crate::photocraft::BatchReport> {
        let chain = parse_chain(args)?;
        let input = named(args, "input", "name the folder of documents to process")?;
        let input = existing(ws, input, Kind::Dir).await?;
        let output = named(args, "output", "name the folder to write the results into")?;
        let export = export_options(args)?;
        let actions = match super::get_opt_named_str(args, "actions")? {
            Some(requested) => Some(existing(ws, requested, Kind::File).await?),
            None => None,
        };
        let action_name = super::get_opt_named_str(args, "action_name")?;
        anyhow::ensure!(
            chain.is_empty() || actions.is_none(),
            "usage: name `chain` or `actions`, not both — hint: a `batch` plays one of them"
        );
        if action_name.is_some() {
            anyhow::ensure!(
                actions.is_some(),
                "usage: `action_name` names one action of an `actions` file — hint: give `actions` too"
            );
        }
        batch_has_work(&chain, export.format.as_deref(), actions.is_some())?;
        let recursive = super::get_bool(args, "recursive", false)?;
        let naming = super::get_opt_named_str(args, "naming")?.map(str::to_string);
        let start_serial = super::get_opt_u64(args, "start_serial")?
            .map(|serial| {
                u32::try_from(serial)
                    .ok()
                    .filter(|serial| *serial >= 1)
                    .ok_or_else(|| {
                        anyhow::anyhow!("usage: `start_serial` must be 1-4294967295, got {serial}")
                    })
            })
            .transpose()?;
        let stop_on_error = super::get_bool(args, "stop_on_error", false)?;
        let error_log = match super::get_opt_named_str(args, "error_log")? {
            Some(requested) => Some(resolve_path(ws, requested)?),
            None => None,
        };
        let options = crate::photocraft::BatchOptions {
            export,
            recursive,
            naming,
            start_serial,
            stop_on_error,
            error_log,
        };
        // Last, because it creates the folder: a request refused above leaves nothing behind.
        let (output, created, _claim) = batch_output(ws, output).await?;
        let created_error_log_parent = match &options.error_log {
            Some(error_log) => match error_log.parent() {
                Some(parent) => match create_error_log_parent(parent).await {
                    Ok(created) => created,
                    Err(error) => {
                        // A refused request leaves nothing behind, including a folder made for this one.
                        if created {
                            let _ = tokio::fs::remove_dir(&output).await;
                        }
                        return Err(anyhow::anyhow!(
                            "cannot create {}: {error}",
                            parent.display()
                        ));
                    }
                },
                None => None,
            },
            None => None,
        };
        let source = match &actions {
            Some(path) => crate::photocraft::ActionsSource::File(path),
            None => crate::photocraft::ActionsSource::Chain(&chain),
        };
        match crate::photocraft::batch(source, action_name, &input, &output, &options).await {
            Ok(report) => Ok(report),
            Err(error) => {
                Err(partway(error, &output, created, created_error_log_parent.as_deref()).await)
            }
        }
    }
}

/// Create `parent` for a batch error log, returning the top folder this call created, if any.
async fn create_error_log_parent(parent: &Path) -> std::io::Result<Option<PathBuf>> {
    match tokio::fs::metadata(parent).await {
        Ok(meta) if meta.is_dir() => return Ok(None),
        Ok(_) => {
            // Let `create_dir_all` produce the refusal: the path exists but is not a folder.
            tokio::fs::create_dir_all(parent).await?;
            return Ok(None);
        }
        Err(_) => {}
    }
    let mut top = parent.to_path_buf();
    while let Some(ancestor) = top.parent() {
        if tokio::fs::metadata(ancestor).await.is_ok() {
            break;
        }
        top = ancestor.to_path_buf();
    }
    tokio::fs::create_dir_all(parent).await?;
    Ok(Some(top))
}

/// The export options both `run` and `batch` take, validated against the vendor's choices.
fn export_options(args: &serde_json::Value) -> anyhow::Result<crate::photocraft::ExportOptions> {
    let format = match super::get_opt_named_str(args, "format")? {
        Some(format) => {
            if !WRITABLE_OUTPUT_EXTENSIONS
                .iter()
                .any(|extension| extension.eq_ignore_ascii_case(format))
            {
                return Err(super::refuse_choice(
                    "format",
                    format,
                    &WRITABLE_OUTPUT_EXTENSIONS,
                ));
            }
            Some(format.to_string())
        }
        None => None,
    };
    let quality = super::get_opt_u64(args, "quality")?
        .map(|quality| {
            u32::try_from(quality)
                .ok()
                .filter(|quality| (1..=100).contains(quality))
                .ok_or_else(|| anyhow::anyhow!("usage: `quality` must be 1-100, got {quality}"))
        })
        .transpose()?;
    Ok(crate::photocraft::ExportOptions {
        format,
        quality,
        metadata: choice(args, "metadata", &METADATA_VALUES)?,
        tiff_layers: super::get_bool(args, "tiff_layers", false)?,
        tiff_compression: choice(args, "tiff_compression", &TIFF_COMPRESSION_VALUES)?,
        tiff_transparency: choice(args, "tiff_transparency", &TIFF_TRANSPARENCY_VALUES)?,
        tiff_pyramid: super::get_bool(args, "tiff_pyramid", false)?,
        tga_bits: int_choice(args, "tga_bits", &TGA_BITS_VALUES)?,
        dpx_bits: int_choice(args, "dpx_bits", &DPX_BITS_VALUES)?,
        dds_compression: choice(args, "dds_compression", &DDS_COMPRESSION_VALUES)?,
        dds_mipmaps: super::get_bool(args, "dds_mipmaps", false)?,
        jpeg_format: choice(args, "jpeg_format", &JPEG_FORMAT_VALUES)?,
        pcraft_full_composite: super::get_bool(args, "pcraft_full_composite", false)?,
        no_maximize_compatibility: super::get_bool(args, "no_maximize_compatibility", false)?,
        gpu: super::get_opt_bool(args, "gpu")?,
    })
}

/// A string choice argument, refused when it is not one of `allowed`.
fn choice(args: &serde_json::Value, key: &str, allowed: &[&str]) -> anyhow::Result<Option<String>> {
    let Some(value) = super::get_opt_named_str(args, key)? else {
        return Ok(None);
    };
    if !allowed.contains(&value) {
        return Err(super::refuse_choice(key, value, allowed));
    }
    Ok(Some(value.to_string()))
}

/// An integer choice argument, refused when it is not one of `allowed`.
fn int_choice(args: &serde_json::Value, key: &str, allowed: &[u32]) -> anyhow::Result<Option<u32>> {
    let Some(value) = super::get_opt_u64(args, key)? else {
        return Ok(None);
    };
    let Some(parsed) = u32::try_from(value)
        .ok()
        .filter(|value| allowed.contains(value))
    else {
        let choices: Vec<String> = allowed.iter().map(ToString::to_string).collect();
        let choices: Vec<&str> = choices.iter().map(String::as_str).collect();
        return Err(super::refuse_choice(key, &value.to_string(), &choices));
    };
    Ok(Some(parsed))
}

/// The PDF import options, refused unless the call opens a `.pdf` document.
fn pdf_import(
    args: &serde_json::Value,
    input: Option<&Path>,
) -> anyhow::Result<crate::photocraft::PdfImport> {
    let dpi = super::get_opt_u64(args, "pdf_dpi")?
        .map(|dpi| {
            u32::try_from(dpi)
                .ok()
                .filter(|dpi| *dpi >= 1)
                .ok_or_else(|| anyhow::anyhow!("usage: `pdf_dpi` must be at least 1, got {dpi}"))
        })
        .transpose()?;
    let pages = super::get_opt_named_str(args, "pdf_pages")?.map(str::to_string);
    let pdf = crate::photocraft::PdfImport { dpi, pages };
    if pdf.dpi.is_some() || pdf.pages.is_some() {
        let is_pdf = input
            .and_then(crate::util::extension_of)
            .is_some_and(|extension| extension == "pdf");
        anyhow::ensure!(
            is_pdf,
            "usage: `pdf_dpi` and `pdf_pages` import a PDF — hint: name a .pdf `input`"
        );
    }
    Ok(pdf)
}

/// A `format` that names one extension writes a file with that extension, so an `output` named
/// another is refused before anything is created.
fn check_format_matches_output(format: &str, output: &Path) -> anyhow::Result<()> {
    let extension = crate::util::extension_of(output);
    if extension
        .as_deref()
        .is_some_and(|extension| extension.eq_ignore_ascii_case(format))
    {
        return Ok(());
    }
    let named = extension.map_or_else(
        || "no extension".to_string(),
        |extension| format!(".{extension}"),
    );
    anyhow::bail!(
        "usage: format {format} writes a .{format} file, but the output is named {named} — hint: \
         name a .{format} file or drop format"
    )
}

/// A `batch` must change something: no steps and no actions is a conversion when `format` names
/// the extension.
fn batch_has_work(chain: &[Step], format: Option<&str>, actions: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        !chain.is_empty() || format.is_some() || actions,
        "usage: `batch` needs a `chain`, a `format` or an `actions` file — hint: with none, every \
         file would be copied under a new name"
    );
    Ok(())
}

/// The `canvas` argument: the vendor's own parameters for a document created from nothing, absent
/// when the caller opens a file instead. An empty object is refused: `--new` needs a canvas to
/// size, so a nameless one is a mistake rather than a default.
fn canvas_arg(args: &serde_json::Value) -> anyhow::Result<Option<serde_json::Value>> {
    const SHAPE: &str = r#"{"width": 800, "height": 600}"#;
    match args.get("canvas") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(value @ serde_json::Value::Object(fields)) if !fields.is_empty() => {
            Ok(Some(value.clone()))
        }
        Some(serde_json::Value::Object(_)) => anyhow::bail!(
            "usage: `canvas` is empty — hint: name the new document's parameters, like {SHAPE}"
        ),
        Some(_) => anyhow::bail!(
            "usage: `canvas` must be an object of the new document's parameters — hint: {SHAPE}"
        ),
    }
}

/// A required argument that must name something: absent, null and empty are refused, the last
/// because read as absent it would silently change what the call asks for.
fn named<'a>(args: &'a serde_json::Value, key: &str, hint: &str) -> anyhow::Result<&'a str> {
    super::get_opt_named_str(args, key)?.ok_or_else(|| required(key, hint))
}

/// The one phrasing of a missing required argument.
fn required(key: &str, hint: &str) -> anyhow::Error {
    anyhow::anyhow!("usage: missing required argument \"{key}\" — hint: {hint}")
}

/// Resolve a caller path as every tool does, with no boundary.
fn resolve_path(ws: &Workspace, requested: &str) -> anyhow::Result<PathBuf> {
    super::path::resolve_tool_path_with_base(requested, ws.as_path(), PathAccess::Unrestricted)
}

/// Claim a caller-named output by creating it: the claim IS the existence check.
async fn claim(path: &Path) -> anyhow::Result<()> {
    match tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .await
    {
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => anyhow::bail!(
            "cannot write {}: it already exists — hint: choose another name",
            path.display()
        ),
        Err(error) => anyhow::bail!("cannot create {}: {error}", path.display()),
    }
}

/// Create the output's missing parent folders and then claim it.
async fn claim_output(path: &Path) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|error| anyhow::anyhow!("cannot create {}: {error}", parent.display()))?;
    }
    claim(path).await
}

/// What an input path must be.
#[derive(Clone, Copy)]
enum Kind {
    File,
    Dir,
}

impl Kind {
    fn matches(self, meta: &std::fs::Metadata) -> bool {
        match self {
            Self::File => meta.is_file(),
            Self::Dir => meta.is_dir(),
        }
    }

    /// What the path had to be, for a refusal.
    const fn needs(self) -> &'static str {
        match self {
            Self::File => "it is not a regular file — hint: name the document itself, not a folder",
            Self::Dir => "it is not a folder — hint: name the folder to process",
        }
    }

    /// The hint for a path that is not there at all.
    const fn missing(self) -> &'static str {
        match self {
            Self::File => "name an existing document",
            Self::Dir => "name an existing folder",
        }
    }
}

/// An input path that must exist and be what the action needs.
async fn existing(ws: &Workspace, requested: &str, kind: Kind) -> anyhow::Result<PathBuf> {
    let path = resolve_path(ws, requested)?;
    let meta = tokio::fs::metadata(&path).await.map_err(|error| {
        anyhow::anyhow!(
            "cannot open {}: {error} — hint: {}",
            path.display(),
            kind.missing()
        )
    })?;
    anyhow::ensure!(
        kind.matches(&meta),
        "cannot open {}: {}",
        path.display(),
        kind.needs()
    );
    Ok(path)
}

/// A `batch` output folder: created when absent, used when empty, refused when it holds anything;
/// made first, then claimed by canonical path.
async fn batch_output(
    ws: &Workspace,
    requested: &str,
) -> anyhow::Result<(PathBuf, bool, FolderClaim)> {
    let path = resolve_path(ws, requested)?;
    let created = prepare_batch_output(&path).await?;
    let claim = FolderClaim::take(&path).await?;
    Ok((path, created, claim))
}

/// Make sure the `batch` folder is there and empty; answers whether this call created it.
async fn prepare_batch_output(path: &Path) -> anyhow::Result<bool> {
    match tokio::fs::metadata(path).await {
        Ok(meta) => {
            anyhow::ensure!(
                meta.is_dir(),
                "cannot write into {}: it is not a folder — hint: name a folder",
                path.display()
            );
            let mut entries = tokio::fs::read_dir(&path)
                .await
                .map_err(|error| anyhow::anyhow!("cannot read {}: {error}", path.display()))?;
            let occupied = entries
                .next_entry()
                .await
                .map_err(|error| anyhow::anyhow!("cannot read {}: {error}", path.display()))?;
            anyhow::ensure!(
                occupied.is_none(),
                "cannot write into {}: the folder is not empty — hint: choose a new folder",
                path.display()
            );
            Ok(false)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if let Some(parent) = path.parent() {
                tokio::fs::create_dir_all(parent).await.map_err(|error| {
                    anyhow::anyhow!("cannot create {}: {error}", parent.display())
                })?;
            }
            match tokio::fs::create_dir(path).await {
                Ok(()) => Ok(true),
                // Another call claimed the name between the check and the create: it is that
                // call's.
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => anyhow::bail!(
                    "cannot create {}: another call claimed it first — hint: choose a new folder",
                    path.display()
                ),
                Err(error) => {
                    anyhow::bail!("cannot create {}: {error}", path.display())
                }
            }
        }
        Err(error) => {
            anyhow::bail!("cannot write into {}: {error}", path.display());
        }
    }
}

/// The batch folders this process writes into: two batches sharing one would overwrite each other.
static CLAIMED_FOLDERS: std::sync::LazyLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> =
    std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashSet::new()));

/// A batch folder claimed for one call, released when the call ends.
#[derive(Debug)]
struct FolderClaim(PathBuf);

impl FolderClaim {
    /// Claim `dir` for this call, or refuse it as another's; the canonical path is the key, so
    /// every spelling is one claim, and a folder that cannot be resolved falls back to the path as
    /// spelled — a narrower claim, never a wrong one.
    async fn take(dir: &Path) -> anyhow::Result<Self> {
        let key = tokio::fs::canonicalize(dir)
            .await
            .unwrap_or_else(|_| dir.to_path_buf());
        let mut claimed = CLAIMED_FOLDERS.lock().unwrap_poison();
        anyhow::ensure!(
            claimed.insert(key.clone()),
            "cannot write into {}: another call is writing into it — hint: choose a new folder",
            dir.display()
        );
        Ok(Self(key))
    }
}

impl Drop for FolderClaim {
    fn drop(&mut self) {
        CLAIMED_FOLDERS.lock().unwrap_poison().remove(&self.0);
    }
}

/// What a failed `batch` answers: the files it wrote stay and are counted.
async fn partway(
    error: anyhow::Error,
    output: &Path,
    created: bool,
    created_error_log_parent: Option<&Path>,
) -> anyhow::Error {
    let written = crate::photocraft::files_written(output).await;
    if written.count == 0 && written.whole {
        if let Some(parent) = created_error_log_parent {
            let _ = tokio::fs::remove_dir_all(parent).await;
        }
        if created {
            let _ = tokio::fs::remove_dir(output).await;
        }
        return anyhow::anyhow!("{error}\n{}", written.written_into(output));
    }
    anyhow::anyhow!(
        "{error}\nthe batch failed partway: {}",
        written.written_into(output)
    )
}

/// A fresh `run` output: the `format` when named, else the input's own extension, `png` when it
/// has none, names a format the list does not keep, or when the canvas was created from nothing;
/// the name is CLAIMED by creating it, so two concurrent runs cannot pick the same name and nothing
/// already there is replaced.
async fn fresh_output(
    ws: &Workspace,
    input: Option<&Path>,
    format: Option<&str>,
) -> anyhow::Result<PathBuf> {
    let dir = super::output_directory(ws, super::GENERATED_DIR);
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|error| anyhow::anyhow!("cannot create {}: {error}", dir.display()))?;
    let extension = format
        .map(str::to_ascii_lowercase)
        .or_else(|| {
            input
                .and_then(crate::util::extension_of)
                .filter(|extension| WRITABLE_OUTPUT_EXTENSIONS.contains(&extension.as_str()))
        })
        .unwrap_or_else(|| "png".to_string());
    let name = format!("photocraft_{}.{extension}", crate::util::unix_millis());
    let (file, path) = crate::util::create_unique_file(&dir, &name)
        .await
        .map_err(|error| anyhow::anyhow!("cannot create a name in {}: {error}", dir.display()))?;
    drop(file);
    Ok(path)
}

/// The shape of one chain step, spelled once for every refusal that has to show one.
const STEP_SHAPE: &str = r#"{"command": "<id>", "params": {...}}"#;

/// The chain an argument carries: an array of [`STEP_SHAPE`], absent or null being empty.
fn parse_chain(args: &serde_json::Value) -> anyhow::Result<Vec<Step>> {
    let Some(chain) = args.get("chain") else {
        return Ok(Vec::new());
    };
    if chain.is_null() {
        return Ok(Vec::new());
    }
    let Some(steps) = chain.as_array() else {
        anyhow::bail!("usage: `chain` must be an array of steps — hint: {STEP_SHAPE} per step");
    };
    steps.iter().map(parse_step).collect()
}

/// One chain step: a non-empty string `command`, and an optional object `params`.
fn parse_step(step: &serde_json::Value) -> anyhow::Result<Step> {
    let Some(object) = step.as_object() else {
        anyhow::bail!("usage: each `chain` step must be an object — hint: {STEP_SHAPE}");
    };
    let Some(command) = object.get("command").and_then(serde_json::Value::as_str) else {
        anyhow::bail!("usage: each `chain` step needs a string `command` — hint: {STEP_SHAPE}");
    };
    anyhow::ensure!(
        !command.is_empty(),
        "usage: a `chain` step's `command` must not be empty — hint: name an id from the \
         `commands` action"
    );
    let params = match object.get("params") {
        None | Some(serde_json::Value::Null) => None,
        Some(value @ serde_json::Value::Object(_)) => Some(value.clone()),
        Some(_) => {
            anyhow::bail!("usage: a `chain` step's `params` must be an object — hint: {STEP_SHAPE}")
        }
    };
    Ok(Step {
        command: command.to_string(),
        params,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace() -> (tempfile::TempDir, Workspace) {
        let dir = tempfile::tempdir().expect("test dir");
        let ws = Workspace::from_path(dir.path());
        (dir, ws)
    }

    #[test]
    fn a_chain_is_the_steps_it_carries_and_an_absent_one_is_empty() {
        assert!(parse_chain(&json!({})).expect("absent chain").is_empty());
        assert!(
            parse_chain(&json!({"chain": null}))
                .expect("null chain")
                .is_empty()
        );

        let chain = parse_chain(&json!({
            "chain": [
                {"command": "resize", "params": {"width": 800}},
                {"command": "sharpen"},
                {"command": "autocrop", "params": null}
            ]
        }))
        .expect("a valid chain");
        assert_eq!(chain.len(), 3);
        assert_eq!(chain[0].command, "resize");
        assert_eq!(chain[0].params, Some(json!({"width": 800})));
        assert_eq!(chain[1].command, "sharpen");
        assert_eq!(chain[1].params, None);
        // A null `params` counts as absent.
        assert_eq!(chain[2].params, None);
    }

    #[test]
    fn a_path_expands_a_tilde_and_resolves_a_relative_one_against_the_workspace() {
        let (_dir, ws) = workspace();
        let home = directories::UserDirs::new()
            .expect("a home directory")
            .home_dir()
            .to_path_buf();
        assert_eq!(
            resolve_path(&ws, "~/x.png").expect("a home path"),
            home.join("x.png")
        );

        let absolute = std::env::temp_dir().join("x.png");
        assert_eq!(
            resolve_path(&ws, absolute.to_str().expect("utf-8 temp path"))
                .expect("an absolute path"),
            absolute
        );

        assert_eq!(
            resolve_path(&ws, "sub/x.png").expect("a workspace-relative path"),
            ws.as_path().join("sub/x.png")
        );
        // `~user` is refused rather than answered with `$HOME/user`, as everywhere else.
        assert!(resolve_path(&ws, "~someone/x.png").is_err());
    }

    #[tokio::test]
    async fn an_existing_run_output_is_refused_and_left_untouched() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in.png");
        std::fs::write(&input, b"x").unwrap();
        let output = dir.path().join("out.png");
        std::fs::write(&output, b"x").unwrap();
        let tool = PhotocraftTool;
        let error = tool
            .execute(
                &ws,
                json!({"action": "run", "input": input.to_str().unwrap(), "output": output.to_str().unwrap()}),
            )
            .await
            .expect_err("an existing output is refused");
        assert!(error.to_string().contains("choose another name"), "{error}");
        // Refused, not replaced: the caller's file is untouched.
        assert_eq!(std::fs::read(&output).unwrap(), b"x");
    }

    #[tokio::test]
    async fn a_fresh_name_is_never_reused() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in.png");
        std::fs::write(&input, b"x").unwrap();
        let generated = ws.as_path().join(super::super::GENERATED_DIR);
        std::fs::create_dir_all(&generated).unwrap();
        // A name already in the way is stepped over, never handed out twice.
        let taken = generated.join(format!("photocraft_{}.png", crate::util::unix_millis()));
        std::fs::write(&taken, b"x").unwrap();
        let first = fresh_output(&ws, Some(&input), None)
            .await
            .expect("a fresh name");
        let second = fresh_output(&ws, Some(&input), None)
            .await
            .expect("a fresh name");
        assert_ne!(first, taken);
        assert_ne!(first, second);
        // Both are claimed by creating them, so neither can go to another run.
        assert!(
            first.exists(),
            "a fresh name is claimed: {}",
            first.display()
        );
        assert!(
            second.exists(),
            "a fresh name is claimed: {}",
            second.display()
        );
    }

    #[tokio::test]
    async fn a_refused_chain_claims_nothing_on_disk() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in.png");
        std::fs::write(&input, b"x").unwrap();
        let tool = PhotocraftTool;
        let error = tool
            .execute(
                &ws,
                json!({"action": "run", "input": input.to_str().unwrap(), "chain": "resize"}),
            )
            .await
            .expect_err("a malformed chain is refused");
        assert!(error.to_string().contains("must be array"), "{error}");
        let generated = ws.as_path().join(super::super::GENERATED_DIR);
        let claimed = std::fs::read_dir(&generated).map_or(0, std::iter::Iterator::count);
        assert_eq!(claimed, 0, "a refused request leaves nothing behind");
    }

    #[tokio::test]
    async fn a_batch_output_folder_may_be_absent_or_empty_but_never_occupied() {
        let (dir, ws) = workspace();
        let absent = dir.path().join("fresh");
        let (created, made, claim) = batch_output(&ws, absent.to_str().unwrap())
            .await
            .expect("an absent folder is created");
        assert_eq!(created, absent);
        assert!(created.is_dir());
        assert!(made, "a folder this call created is reported as such");
        // The claim travels with the folder, held for as long as the batch writes.
        let busy = batch_output(&ws, absent.to_str().unwrap())
            .await
            .expect_err("a folder this call is writing into is refused");
        assert!(
            busy.to_string().contains("another call is writing into it"),
            "{busy}"
        );
        // The refused call leaves the folder alone: only the claim holder writes into it.
        assert!(absent.is_dir(), "a refused claim removes nothing");
        drop(claim);

        let empty = dir.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let (used, made, claim) = batch_output(&ws, empty.to_str().unwrap())
            .await
            .expect("empty");
        assert_eq!(used, empty);
        assert!(
            !made,
            "a folder the caller made is not this call's to remove"
        );
        drop(claim);

        std::fs::write(empty.join("already.png"), b"x").unwrap();
        let error = batch_output(&ws, empty.to_str().unwrap())
            .await
            .expect_err("a non-empty folder is refused");
        assert!(error.to_string().contains("not empty"), "{error}");

        // A folder whose parents are absent too: the one step two calls can race on.
        let nested = dir.path().join("a/b/out");
        let (made_dir, made, _claim) = batch_output(&ws, nested.to_str().unwrap())
            .await
            .expect("a nested folder is created with its parents");
        assert!(made_dir.is_dir(), "{}", made_dir.display());
        assert!(made, "a folder this call created is reported as such");
    }

    #[tokio::test]
    async fn a_failed_batch_keeps_what_it_wrote_and_removes_an_empty_folder_it_made() {
        let (dir, _ws) = workspace();
        // Nothing written and the folder was this call's own: it goes.
        let fresh = dir.path().join("fresh");
        std::fs::create_dir_all(&fresh).unwrap();
        let answer = partway(
            anyhow::anyhow!("the vendor program could not be installed"),
            &fresh,
            true,
            None,
        )
        .await;
        let text = answer.to_string();
        assert!(text.contains("no file was written into"), "{text}");
        assert!(!text.contains("the batch failed"), "{text}");
        assert!(!fresh.exists(), "an empty folder this call made is removed");

        // Twelve of twenty written: the work stays, and the answer says how much.
        let part = dir.path().join("part");
        std::fs::create_dir_all(&part).unwrap();
        for name in ["a.png", "b.png", "c.png"] {
            std::fs::write(part.join(name), b"x").unwrap();
        }
        let answer = partway(anyhow::anyhow!("exit status 1"), &part, true, None).await;
        let text = answer.to_string();
        assert!(text.contains("failed partway"), "{text}");
        assert!(text.contains("3 file(s)"), "{text}");
        assert_eq!(std::fs::read_dir(&part).unwrap().count(), 3);
    }

    #[tokio::test]
    async fn a_run_output_creates_its_missing_parent_folders() {
        let (dir, _ws) = workspace();
        let output = dir.path().join("a/b/out.png");
        claim_output(&output)
            .await
            .expect("missing parents are created");
        assert!(output.exists());
        let error = claim_output(&output)
            .await
            .expect_err("an existing output is still refused");
        assert!(error.to_string().contains("already exists"), "{error}");
    }

    #[tokio::test]
    async fn pdf_options_are_refused_on_a_non_pdf_input() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in.png");
        std::fs::write(&input, b"x").unwrap();
        let output = dir.path().join("out.png");
        let error = PhotocraftTool
            .execute(
                &ws,
                json!({
                    "action": "run",
                    "input": input.to_str().unwrap(),
                    "output": output.to_str().unwrap(),
                    "pdf_dpi": 300
                }),
            )
            .await
            .expect_err("PDF import options need a PDF input");
        assert!(error.to_string().contains("import a PDF"), "{error}");
        assert!(!output.exists(), "nothing is claimed");
    }

    #[tokio::test]
    async fn a_format_that_disagrees_with_the_output_name_is_refused() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in.png");
        std::fs::write(&input, b"x").unwrap();
        let output = dir.path().join("out.jpg");
        let error = PhotocraftTool
            .execute(
                &ws,
                json!({
                    "action": "run",
                    "input": input.to_str().unwrap(),
                    "output": output.to_str().unwrap(),
                    "format": "png"
                }),
            )
            .await
            .expect_err("format must match the output extension");
        let message = error.to_string();
        assert!(
            message.contains("format png writes a .png file, but the output is named .jpg"),
            "{message}"
        );
        assert!(message.contains("drop format"), "{message}");
        assert!(!output.exists(), "nothing is claimed");
    }

    #[tokio::test]
    async fn batch_refuses_conflicting_and_missing_work_arguments() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in");
        std::fs::create_dir_all(&input).unwrap();
        let output = dir.path().join("out");
        let actions = dir.path().join("set.json");
        std::fs::write(&actions, b"[]").unwrap();
        let tool = PhotocraftTool;
        let base = json!({
            "action": "batch",
            "input": input.to_str().unwrap(),
            "output": output.to_str().unwrap()
        });
        let with = |fields: serde_json::Value| {
            let mut call = base.clone();
            for (key, value) in fields.as_object().unwrap() {
                call[key.as_str()] = value.clone();
            }
            call
        };
        let error = tool
            .execute(
                &ws,
                with(json!({
                    "chain": [{"command": "autocrop"}],
                    "actions": actions.to_str().unwrap()
                })),
            )
            .await
            .expect_err("chain and actions are alternatives");
        assert!(
            error
                .to_string()
                .contains("name `chain` or `actions`, not both"),
            "{error}"
        );

        let error = tool
            .execute(
                &ws,
                json!({
                    "action": {
                        "batch": {
                            "input": input.to_str().unwrap(),
                            "output": output.to_str().unwrap(),
                            "format": "png",
                            "action_name": "Portrait"
                        }
                    }
                }),
            )
            .await
            .expect_err("an action needs an actions file");
        assert!(error.to_string().contains("give `actions` too"), "{error}");

        let error = tool
            .execute(&ws, with(json!({})))
            .await
            .expect_err("a batch needs work");
        assert!(
            error
                .to_string()
                .contains("needs a `chain`, a `format` or an `actions` file"),
            "{error}"
        );

        let error = tool
            .execute(&ws, with(json!({"format": "png", "start_serial": 0})))
            .await
            .expect_err("start_serial must be positive");
        assert!(
            error
                .to_string()
                .contains("`start_serial` must be 1-4294967295"),
            "{error}"
        );
        assert!(!output.exists(), "a refused batch creates nothing");
    }

    #[tokio::test]
    async fn a_failed_batch_removes_an_error_log_parent_it_created() {
        let (dir, _ws) = workspace();
        let fresh = dir.path().join("fresh");
        std::fs::create_dir_all(&fresh).unwrap();
        let log_parent = dir.path().join("logs/nested");
        let created = create_error_log_parent(&log_parent)
            .await
            .expect("the missing error-log parents are created");
        assert_eq!(created.as_deref(), Some(dir.path().join("logs").as_path()));
        let answer = partway(
            anyhow::anyhow!("exit status 1"),
            &fresh,
            true,
            created.as_deref(),
        )
        .await;
        assert!(answer.to_string().contains("no file was written into"));
        assert!(!fresh.exists(), "the empty output folder is removed");
        assert!(
            !dir.path().join("logs").exists(),
            "the error-log parent created for the failed batch is removed"
        );
    }

    #[tokio::test]
    async fn a_batch_whose_error_log_parent_cannot_be_created_leaves_no_output_folder() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in");
        std::fs::create_dir_all(&input).unwrap();
        let output = dir.path().join("out");
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"x").unwrap();
        let error = PhotocraftTool
            .execute(
                &ws,
                json!({
                    "action": "batch",
                    "input": input.to_str().unwrap(),
                    "output": output.to_str().unwrap(),
                    "format": "png",
                    "error_log": blocker.join("errors.txt").to_str().unwrap()
                }),
            )
            .await
            .expect_err("the error log parent cannot be created");
        assert!(error.to_string().contains("cannot create"), "{error}");
        assert!(
            !output.exists(),
            "the folder made for the refused request is removed"
        );
    }

    #[tokio::test]
    async fn a_fresh_output_keeps_jls_and_uses_a_named_format() {
        let (dir, ws) = workspace();
        let input = dir.path().join("in.jls");
        std::fs::write(&input, b"x").unwrap();
        let path = fresh_output(&ws, Some(&input), None)
            .await
            .expect("a fresh jls name");
        assert_eq!(crate::util::extension_of(&path).as_deref(), Some("jls"));
        let canvas = fresh_output(&ws, None, Some("JLS"))
            .await
            .expect("a fresh named format");
        assert_eq!(crate::util::extension_of(&canvas).as_deref(), Some("jls"));
    }

    #[test]
    fn export_and_pdf_choices_are_validated() {
        assert!(export_options(&json!({"metadata": "keep"})).is_err());
        assert!(export_options(&json!({"quality": 0})).is_err());
        assert!(export_options(&json!({"format": "bogus"})).is_err());
        assert!(export_options(&json!({"tga_bits": 16})).is_err());
        assert!(export_options(&json!({"dpx_bits": 9})).is_err());
        assert!(export_options(&json!({"gpu": "yes"})).is_err());
        assert!(pdf_import(&json!({"pdf_dpi": 0}), Some(Path::new("/x.pdf"))).is_err());
        assert!(pdf_import(&json!({"pdf_pages": "1"}), Some(Path::new("/x.png"))).is_err());
    }
}
