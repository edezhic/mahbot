//! PhotoCraft (`photocraft-cli`, published as ArtCraft): the vendor's stateless headless image
//! editor and the thin layer that drives it. One document is opened, a chain of the vendor's own
//! commands is applied in order, and the result is saved.
//!
//! Every invocation runs through [`run`]; [`drive`] answers with the vendor's own output and turns
//! a non-zero exit into the failure, while [`batch`] reads the outcome itself because a report
//! naming failed files is still its answer. The vendor runs under the product's existing
//! containment and memory watchdog, from the install root as its working directory — never the
//! caller's — with no wall-clock ceiling and no cap on canvas size, input size or run time. Every
//! invocation that opens a document carries `--approve-high-memory`, so the watchdog is the only
//! real bound. Paths are not confined, and no invocation carries the vendor's in-place mode, so the
//! document the tool opened is never saved over in place; a chain command that writes files itself
//! writes where it is told.
//!
//! Every generated answer is capped at [`MAX_ANSWER_CHARS`] before the product's own tool-output
//! cut, so what a model receives is the product's own shortened answer rather than a raw omission
//! marker; the reference document is returned whole.

use std::path::{Path, PathBuf};

use crate::tools::shell::{ProgramOutcome, Stop, run_internal_program_outcome};

mod install;

/// The most of one vendor answer the product keeps — a registry listing, a batch's report or an
/// inspection: the product's own tool-output budget, which is what a model receives. Every builder
/// here keeps its answer inside it, note included.
pub(crate) const MAX_ANSWER_CHARS: usize = crate::util::TOOL_OUTPUT_BUDGET_CHARS;

/// The most a note saying what an answer left out may take: [`capped_lines`], [`capped_rows`] and
/// [`capped_batch_answer`] keep it back out of their budget.
const NOTE_ROOM_CHARS: usize = 96;

/// The most of a failed run's output one answer quotes. Cut as a head and a tail: a fatal error is
/// the last thing the vendor says.
const MAX_FAILURE_CHARS: usize = 2_000;

/// One step of a chain: the vendor's own command id and its parameters.
pub(crate) struct Step {
    pub(crate) command: String,
    pub(crate) params: Option<serde_json::Value>,
}

/// The export settings shared by `convert`, `run` and `batch`.
#[expect(clippy::struct_excessive_bools)] // independent vendor flags, not states
#[derive(Debug, Default, Clone)]
pub(crate) struct ExportOptions {
    pub(crate) format: Option<String>,
    pub(crate) quality: Option<u32>,
    pub(crate) metadata: Option<String>,
    pub(crate) tiff_layers: bool,
    pub(crate) tiff_compression: Option<String>,
    pub(crate) tiff_transparency: Option<String>,
    pub(crate) tiff_pyramid: bool,
    pub(crate) tga_bits: Option<u32>,
    pub(crate) dpx_bits: Option<u32>,
    pub(crate) dds_compression: Option<String>,
    pub(crate) dds_mipmaps: bool,
    pub(crate) jpeg_format: Option<String>,
    pub(crate) pcraft_full_composite: bool,
    pub(crate) no_maximize_compatibility: bool,
    pub(crate) gpu: Option<bool>,
}

/// The PDF import settings: resolution and the 1-based page selection.
#[derive(Debug, Default, Clone)]
pub(crate) struct PdfImport {
    pub(crate) dpi: Option<u32>,
    pub(crate) pages: Option<String>,
}

/// The batch-only settings beside its export options.
#[derive(Debug, Default, Clone)]
pub(crate) struct BatchOptions {
    pub(crate) export: ExportOptions,
    pub(crate) recursive: bool,
    pub(crate) naming: Option<String>,
    pub(crate) start_serial: Option<u32>,
    pub(crate) stop_on_error: bool,
    pub(crate) error_log: Option<PathBuf>,
}

/// What a `batch` plays: a chain serialized into a temporary recipe file, or an existing actions
/// file passed to the vendor as it is.
pub(crate) enum ActionsSource<'a> {
    Chain(&'a [Step]),
    File(&'a Path),
}

/// A batch's answer and whether the vendor failed on any file. The report is the answer either way;
/// the flag is what a command-line caller exits non-zero on.
#[derive(Debug)]
pub(crate) struct BatchReport {
    pub(crate) answer: String,
    pub(crate) partial: bool,
}

pub use install::install_on_start;

/// Open `input`, apply `chain` in order, save to `output`. An empty chain is the vendor's
/// `convert`; with no input at all, `canvas` is the vendor's `--new` parameters and the document is
/// created from nothing.
///
/// A PDF opened with `chain` steps and PDF import options is imported into a temporary `.pcraft`
/// document first, because `run` has no PDF import flags; the chain then runs on that document.
pub(crate) async fn run_chain(
    input: Option<&Path>,
    canvas: Option<&serde_json::Value>,
    chain: &[Step],
    output: &Path,
    export: &ExportOptions,
    pdf: &PdfImport,
) -> anyhow::Result<String> {
    if needs_pdf_preconvert(input, chain, pdf) {
        use anyhow::Context as _;

        let input = input.expect("a PDF pre-convert has an input");
        let dir = tempfile::Builder::new()
            .prefix("photocraft-")
            .tempdir_in(crate::temp::shell_tmpdir())
            .context("the PDF import's temporary directory could not be created")?;
        let imported = dir.path().join("import.pcraft");
        let import_args = pdf_import_args(input, &imported, pdf);
        drive(&import_args).await?;
        let chain_argv = chain_args(
            Some(&imported),
            None,
            chain,
            output,
            export,
            &PdfImport::default(),
        );
        return drive(&chain_argv).await;
    }
    drive(&chain_args(input, canvas, chain, output, export, pdf)).await
}

/// Whether `run_chain` must import the PDF into a temporary `.pcraft` before running the chain:
/// only a PDF input with steps and PDF import options.
fn needs_pdf_preconvert(input: Option<&Path>, chain: &[Step], pdf: &PdfImport) -> bool {
    let Some(input) = input else {
        return false;
    };
    !chain.is_empty()
        && (pdf.dpi.is_some() || pdf.pages.is_some())
        && crate::util::extension_of(input).is_some_and(|extension| extension == "pdf")
}

/// The argv of the temporary PDF import: `convert <input> <imported.pcraft>` with the PDF flags
/// that were given.
fn pdf_import_args(input: &Path, imported: &Path, pdf: &PdfImport) -> Vec<String> {
    let mut args = vec!["convert".to_string(), path_arg(input), path_arg(imported)];
    push_pdf_args(&mut args, pdf);
    args.push(APPROVE_HIGH_MEMORY.to_string());
    args
}

/// Append the PDF import flags that were given, in the vendor's order.
fn push_pdf_args(args: &mut Vec<String>, pdf: &PdfImport) {
    if let Some(dpi) = pdf.dpi {
        args.push("--pdf-dpi".to_string());
        args.push(dpi.to_string());
    }
    if let Some(pages) = &pdf.pages {
        args.push("--pdf-pages".to_string());
        args.push(pages.clone());
    }
}

/// The document's size, mode, depth and layers as the vendor reports them, with the container
/// format its own name gives added as one field: the vendor's `info` carries none.
pub(crate) async fn inspect(input: &Path, detail: bool) -> anyhow::Result<String> {
    let answer = drive(&inspect_args(input, detail)).await?;
    Ok(inspection_answer(&answer, input))
}

/// The container format a file's own name gives — the one fact the engine's `info` does not report.
fn format_field(input: &Path) -> String {
    match crate::util::extension_of(input) {
        Some(format) => format!("{format} (from the file name)"),
        None => "unknown (the file name has no extension)".to_string(),
    }
}

/// The inspection answer: the engine's document with [`format_field`] added as its `format` field,
/// so the answer is one JSON document, with whatever the engine wrote beside it still after it.
fn inspection_answer(answer: &str, input: &Path) -> String {
    let format = format_field(input);
    let (value, beside) = first_json(answer);
    let Some(serde_json::Value::Object(mut fields)) = value else {
        if answer.contains(crate::util::TRUNCATED_MIDDLE) {
            return format!("… the inspection was too large to capture whole; format: {format}");
        }
        let line = format!("format: {format}");
        let text = capped_lines(
            answer.trim_end(),
            MAX_ANSWER_CHARS.saturating_sub(line.chars().count() + 1),
            "line",
            "",
        );
        return if text.is_empty() {
            line
        } else {
            format!("{text}\n{line}")
        };
    };
    fields.insert("format".to_string(), serde_json::Value::String(format));
    let beside = capped_lines(beside, MAX_ANSWER_CHARS / 4, "line", "");
    let room = MAX_ANSWER_CHARS.saturating_sub(beside.chars().count() + 1);
    let document = capped_document(fields, room);
    if beside.is_empty() {
        document
    } else {
        format!("{document}\n{beside}")
    }
}

/// One inspection document cut to `room` characters. A document that fits is answered exactly as
/// the engine wrote it; past that, its own fields are kept whole and an array keeps the whole
/// entries that fit, with the count of those left out as its last element. Every choice is made by
/// measuring the text that will be emitted.
///
/// The cheapest array is filled first and each one still to come keeps its floor, so a layer tree
/// takes what the small ones leave instead of starving them.
fn capped_document(fields: serde_json::Map<String, serde_json::Value>, room: usize) -> String {
    let total = fields.len();
    if let Ok(text) = serde_json::to_string(&fields)
        && text.chars().count() <= room
    {
        return text;
    }
    let mut facts = serde_json::Map::new();
    let mut arrays: Vec<(String, Vec<serde_json::Value>)> = Vec::new();
    for (name, value) in fields {
        match value {
            serde_json::Value::Array(entries) => arrays.push((name, entries)),
            fact => {
                facts.insert(name, fact);
            }
        }
    }
    if !fits(&facts, room) {
        return crowded_document(&facts, total);
    }
    arrays.sort_by_key(|(_, entries)| json_len(entries));
    for (index, (name, entries)) in arrays.iter().enumerate() {
        let kept = kept_entries(&facts, name, entries, &arrays[index + 1..], room);
        facts.insert(name.clone(), serde_json::Value::Array(kept));
    }
    match serde_json::to_string(&facts) {
        Ok(text) if text.chars().count() <= room => text,
        _ => crowded_document(&facts, total),
    }
}

/// The whole entries of `entries` that fit beside `facts` in `room` characters, with the count of
/// those left out as the last element. `later` are the arrays still to be filled: each keeps its
/// floor in every measurement.
fn kept_entries(
    facts: &serde_json::Map<String, serde_json::Value>,
    name: &str,
    entries: &[serde_json::Value],
    later: &[(String, Vec<serde_json::Value>)],
    room: usize,
) -> Vec<serde_json::Value> {
    let (mut fits_count, mut too_many) = (0, entries.len() + 1);
    while too_many - fits_count > 1 {
        let middle = fits_count + (too_many - fits_count) / 2;
        if measured(facts, name, entries, middle, later, room) {
            fits_count = middle;
        } else {
            too_many = middle;
        }
    }
    kept(entries, fits_count)
}

fn measured(
    facts: &serde_json::Map<String, serde_json::Value>,
    name: &str,
    entries: &[serde_json::Value],
    count: usize,
    later: &[(String, Vec<serde_json::Value>)],
    room: usize,
) -> bool {
    let mut candidate = facts.clone();
    candidate.insert(
        name.to_string(),
        serde_json::Value::Array(kept(entries, count)),
    );
    for (name, entries) in later {
        candidate.insert(name.clone(), serde_json::Value::Array(kept(entries, 0)));
    }
    fits(&candidate, room)
}

fn kept(entries: &[serde_json::Value], count: usize) -> Vec<serde_json::Value> {
    let mut shown = entries[..count].to_vec();
    if count < entries.len() {
        shown.push(serde_json::Value::String(count_note(
            entries.len() - count,
            entries.len(),
        )));
    }
    shown
}

fn fits(document: &serde_json::Map<String, serde_json::Value>, room: usize) -> bool {
    serde_json::to_string(document).is_ok_and(|text| text.chars().count() <= room)
}

/// How long an array is as JSON. Only the order the arrays are filled in depends on it — never a
/// budget decision.
fn json_len(entries: &[serde_json::Value]) -> usize {
    serde_json::to_string(entries).map_or(0, |json| json.len())
}

/// What a cut array says after the entries it keeps: how many of them the answer does not show.
fn count_note(left_out: usize, total: usize) -> String {
    format!("… {left_out} of {total} further entries not shown")
}

/// The whole answer for a document that cannot be cut down to fit: the format the product adds and
/// one note counting the members the answer does not show, so a shortened answer is still one JSON
/// document rather than half a value.
fn crowded_document(facts: &serde_json::Map<String, serde_json::Value>, total: usize) -> String {
    let mut answer = serde_json::Map::new();
    let mut omitted = total;
    if let Some(format) = facts.get("format") {
        answer.insert("format".to_string(), format.clone());
        omitted -= 1;
    }
    answer.insert(
        "omitted".to_string(),
        serde_json::Value::String(format!("… {omitted} further member(s) not shown")),
    );
    serde_json::Value::Object(answer).to_string()
}

/// The first JSON value in an engine answer, and what the engine wrote after it: stderr is
/// concatenated after stdout, so the value comes first and a warning follows it.
fn first_json(text: &str) -> (Option<serde_json::Value>, &str) {
    let text = text.trim_start();
    let mut values = serde_json::Deserializer::from_str(text).into_iter::<serde_json::Value>();
    match values.next() {
        Some(Ok(value)) => (Some(value), text[values.byte_offset()..].trim()),
        _ => (None, text.trim()),
    }
}

/// The vendor's whole command registry, optionally narrowed by `filter`. A narrowed answer carries
/// each match's parameter documentation; the unfiltered registry is an index of ids and labels.
pub(crate) async fn listing(filter: Option<&str>) -> anyhow::Result<String> {
    let output = drive(&listing_args(filter)).await?;
    if is_empty_listing(&output) {
        return Ok(no_commands(filter));
    }
    Ok(registry_answer(filter, &output))
}

/// The answer a registry response turns into: under the cap the vendor's own text; past it, a
/// narrowed answer drops whole commands and the unfiltered one is cut on a line boundary.
fn registry_answer(filter: Option<&str>, output: &str) -> String {
    let output = output.trim_start();
    if output.contains(crate::util::TRUNCATED_MIDDLE) {
        return format!("… the registry answer was too large to capture whole; {NARROWER}");
    }
    if output.chars().count() <= MAX_ANSWER_CHARS {
        return output.to_string();
    }
    match filter {
        Some(_) => capped_rows(output),
        None => capped_listing(output),
    }
}

/// Whether the vendor answered with nothing at all, or with the empty JSON array a filter that
/// matches no command produces.
fn is_empty_listing(output: &str) -> bool {
    let trimmed = output.trim();
    trimmed.is_empty()
        || (trimmed.len() >= 2
            && trimmed.starts_with('[')
            && trimmed.ends_with(']')
            && trimmed[1..trimmed.len() - 1].trim().is_empty())
}

/// What an empty registry answer says instead of nothing: a filter that matches no command is the
/// ordinary way to get one, and a blank tool result tells a model nothing.
fn no_commands(filter: Option<&str>) -> String {
    match filter {
        Some(filter) => format!("no command matches {filter:?}"),
        None => "the vendor's command registry is empty".to_string(),
    }
}

/// Apply the actions source (a chain serialized into a recipe, or an existing actions file) to
/// every file in the `input` folder, writing into the `output` folder.
///
/// The vendor reports a batch line by line — `ok    <input> -> <output>` per produced file and
/// `FAIL  <input>: <reason>` per file it could not do — with `<n> succeeded, <m> failed` as the
/// last line of its stdout when it ran the folder to the end. That summary decides between an
/// answer and a failure here.
pub(crate) async fn batch(
    actions: ActionsSource<'_>,
    action: Option<&str>,
    input: &Path,
    output: &Path,
    options: &BatchOptions,
) -> anyhow::Result<BatchReport> {
    let (_recipe_dir, recipe) = match actions {
        ActionsSource::Chain(chain) => {
            let (dir, path) = recipe_file(chain)?;
            (Some(dir), path)
        }
        ActionsSource::File(path) => (None, path.to_path_buf()),
    };
    let argv = batch_args(&recipe, action, input, output, options);
    let outcome = run(&argv).await?;
    let written = files_written(output).await;
    batch_outcome(&outcome, &written, output).map_err(anyhow::Error::msg)
}

/// A batch's run turned into its answer. The vendor prints its closing summary only when it ran the
/// folder to the end, so a summary present means the run got there and a non-zero exit only repeats
/// what it says. Without one the run never got that far and its failure is the answer. A run that
/// failed on any file answers with the shortfall flag set, so a command-line caller exits non-zero
/// on the report it still receives.
fn batch_outcome(
    outcome: &ProgramOutcome,
    written: &FilesWritten,
    output_dir: &Path,
) -> Result<BatchReport, String> {
    if outcome.success || outcome.output.lines().any(is_summary) {
        Ok(BatchReport {
            answer: batch_answer(&outcome.output, written, output_dir),
            partial: failed_some(&outcome.output),
        })
    } else {
        Err(failure("batch", outcome))
    }
}

/// A batch's answer. It opens with the product's own sentence about what the batch wrote and then
/// the vendor's report: whole per-file lines from the start and from the end, the engine's warnings
/// collapsed to one line per kind, the lines naming files it failed on, and its closing summary.
/// The failures take their room first, then the per-file lines, and the collapsed warnings get what
/// is left; whatever is dropped goes whole and is counted.
fn batch_answer(output: &str, written: &FilesWritten, output_dir: &Path) -> String {
    let header = written.written_into(output_dir);
    let text = output.trim();
    if text.is_empty() {
        return header;
    }
    let lines: Vec<&str> = text.lines().collect();
    let summary: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| is_summary(line))
        .collect();
    let failures: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| is_failure(line))
        .collect();
    let warnings = collapsed_warnings(lines.iter().copied().filter(|line| is_warning(line)));
    let results: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|line| !is_summary(line) && !is_failure(line) && !is_warning(line))
        .collect();

    let mut answer = header.clone();
    for line in &results {
        crate::util::push_line(&mut answer, line);
    }
    for line in &warnings {
        crate::util::push_line(&mut answer, line);
    }
    for line in &failures {
        crate::util::push_line(&mut answer, line);
    }
    for line in &summary {
        crate::util::push_line(&mut answer, line);
    }
    if answer.chars().count() <= MAX_ANSWER_CHARS {
        return answer;
    }
    let mut notes = 0;
    loop {
        let (answer, used) =
            capped_batch_answer(&header, &results, &warnings, &failures, &summary, notes);
        if used <= notes {
            return answer;
        }
        notes = used;
    }
}

fn capped_batch_answer(
    header: &str,
    results: &[&str],
    warnings: &[String],
    failures: &[&str],
    summary: &[&str],
    notes: usize,
) -> (String, usize) {
    let mut used = 0;
    let mut left = MAX_ANSWER_CHARS.saturating_sub(
        header.chars().count() + 1 + lines_chars(summary) + notes * NOTE_ROOM_CHARS,
    );
    let kept_failures = lines_within(failures.iter().copied(), left);
    if kept_failures < failures.len() {
        used += 1;
    }
    left = left.saturating_sub(lines_chars(&failures[..kept_failures]));
    let side = left / 2;
    let head = lines_within(results.iter().copied(), side);
    let tail = lines_within(results[head..].iter().rev().copied(), side);
    let omitted = results.len() - head - tail;
    if omitted > 0 {
        used += 1;
    }
    left = left.saturating_sub(
        lines_chars(&results[..head]) + lines_chars(&results[results.len() - tail..]),
    );
    let kept_warnings = lines_within(warnings.iter().map(String::as_str), left);
    if kept_warnings < warnings.len() {
        used += 1;
    }

    let mut answer = header.to_string();
    for line in &results[..head] {
        crate::util::push_line(&mut answer, line);
    }
    if omitted > 0 {
        crate::util::push_line(
            &mut answer,
            &format!("… {omitted} further result lines not shown"),
        );
    }
    for line in &results[results.len() - tail..] {
        crate::util::push_line(&mut answer, line);
    }
    for line in &warnings[..kept_warnings] {
        crate::util::push_line(&mut answer, line);
    }
    if kept_warnings < warnings.len() {
        crate::util::push_line(
            &mut answer,
            &format!(
                "… {} further warning kinds not shown",
                warnings.len() - kept_warnings
            ),
        );
    }
    if kept_failures < failures.len() {
        crate::util::push_line(
            &mut answer,
            &format!(
                "… {} further failures not shown",
                failures.len() - kept_failures
            ),
        );
    }
    for line in &failures[..kept_failures] {
        crate::util::push_line(&mut answer, line);
    }
    for line in summary {
        crate::util::push_line(&mut answer, line);
    }
    (answer, used)
}

/// The vendor's per-file warnings, one line per kind: its own wording with the numbers that differ
/// between files shown as `N`, and how many warning lines of that kind it printed.
fn collapsed_warnings<'a>(warnings: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut kinds: Vec<WarningKind> = Vec::new();
    for line in warnings {
        let parts = warning_parts(line.trim_end().strip_prefix(WARNING_PREFIX).unwrap_or(line));
        match kinds.iter_mut().find(|kind| kind.same_as(&parts)) {
            Some(kind) => kind.merge(&parts),
            None => kinds.push(WarningKind::new(parts)),
        }
    }
    kinds
        .into_iter()
        .map(|kind| {
            let lines = if kind.count == 1 { "line" } else { "lines" };
            format!("warning ({} {lines}): {}", kind.count, kind.wording())
        })
        .collect()
}

/// One warning kind: its wording, a number kept until another line differs, and its line count.
struct WarningKind {
    parts: Vec<WarningPart>,
    count: usize,
}

enum WarningPart {
    Text(String),
    Number { value: String, varies: bool },
}

impl WarningKind {
    fn new(parts: Vec<WarningPart>) -> Self {
        Self { parts, count: 1 }
    }

    fn same_as(&self, parts: &[WarningPart]) -> bool {
        self.parts.len() == parts.len()
            && self
                .parts
                .iter()
                .zip(parts)
                .all(|(known, part)| match (known, part) {
                    (WarningPart::Text(known), WarningPart::Text(text)) => known == text,
                    (WarningPart::Number { .. }, WarningPart::Number { .. }) => true,
                    _ => false,
                })
    }

    fn merge(&mut self, parts: &[WarningPart]) {
        self.count += 1;
        for (known, part) in self.parts.iter_mut().zip(parts) {
            if let (WarningPart::Number { value, varies }, WarningPart::Number { value: seen, .. }) =
                (known, part)
                && !*varies
                && value != seen
            {
                *varies = true;
            }
        }
    }

    fn wording(&self) -> String {
        let mut wording = String::new();
        for part in &self.parts {
            match part {
                WarningPart::Text(text) => wording.push_str(text),
                WarningPart::Number {
                    value,
                    varies: false,
                } => wording.push_str(value),
                WarningPart::Number { varies: true, .. } => wording.push('N'),
            }
        }
        wording
    }
}

fn warning_parts(message: &str) -> Vec<WarningPart> {
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut number = String::new();
    for character in message.chars() {
        if character.is_ascii_digit() {
            if !text.is_empty() {
                parts.push(WarningPart::Text(std::mem::take(&mut text)));
            }
            number.push(character);
        } else {
            if !number.is_empty() {
                parts.push(WarningPart::Number {
                    value: std::mem::take(&mut number),
                    varies: false,
                });
            }
            text.push(character);
        }
    }
    if !number.is_empty() {
        parts.push(WarningPart::Number {
            value: number,
            varies: false,
        });
    }
    if !text.is_empty() {
        parts.push(WarningPart::Text(text));
    }
    parts
}

/// The vendor's closing line for a batch it ran to the end — `<n> succeeded, <m> failed`, plus any
/// further clause (`--stop-on-error` appends `, <k> skipped`) — as its two counts, read word by
/// word, so a per-file line or the exit status's own `error:` line cannot be mistaken for it.
fn summary_counts(line: &str) -> Option<(u64, u64)> {
    let words: Vec<&str> = line
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();
    match words.as_slice() {
        [succeeded, "succeeded", failed, "failed", ..] => {
            Some((succeeded.parse().ok()?, failed.parse().ok()?))
        }
        _ => None,
    }
}

fn is_summary(line: &str) -> bool {
    summary_counts(line).is_some()
}

/// Whether the vendor failed on any file: a `FAIL` line names one, and the closing summary counts
/// them. Either is enough — a report that says a file failed never reads as a whole success.
fn failed_some(output: &str) -> bool {
    output
        .lines()
        .any(|line| is_failure(line) || summary_counts(line).is_some_and(|(_, failed)| failed > 0))
}

fn is_failure(line: &str) -> bool {
    line.starts_with("FAIL ")
}

const WARNING_PREFIX: &str = "warning: ";

/// Whether a line is one of the vendor's per-file warnings, which it prints on stderr once per
/// file.
fn is_warning(line: &str) -> bool {
    line.starts_with(WARNING_PREFIX)
}

/// How many characters `lines` take with their line breaks.
fn lines_chars(lines: &[&str]) -> usize {
    lines.iter().map(|line| line.chars().count() + 1).sum()
}

/// Count the files in a folder. A batch writes into a folder that is new or empty, so this is what
/// it produced — the one fact its answer opens with — and the tool counts a batch that stopped
/// partway the same way.
pub(crate) async fn files_written(dir: &Path) -> FilesWritten {
    let Ok(mut entries) = tokio::fs::read_dir(dir).await else {
        return FilesWritten {
            count: 0,
            whole: false,
        };
    };
    let mut written = FilesWritten {
        count: 0,
        whole: true,
    };
    loop {
        match entries.next_entry().await {
            Ok(Some(entry)) => match entry.file_type().await {
                Ok(kind) if kind.is_file() => written.count += 1,
                Ok(_) => {}
                Err(_) => written.whole = false,
            },
            Ok(None) => return written,
            Err(_) => {
                written.whole = false;
                return written;
            }
        }
    }
}

/// A folder's file count, and whether it is the count or the floor a folder that could not be read
/// in full leaves: [`Self::written_into`] states both in one sentence, so a short read is never
/// passed off as the count.
pub(crate) struct FilesWritten {
    pub(crate) count: usize,
    pub(crate) whole: bool,
}

impl FilesWritten {
    /// What an answer says a batch wrote into `dir`: the count, the floor it could reach when the
    /// folder could not be read in full, or its unreadability when not one file could be counted.
    pub(crate) fn written_into(&self, dir: &Path) -> String {
        let dir = dir.display();
        match (self.whole, self.count) {
            (true, 0) => format!("no file was written into {dir}"),
            (true, count) => format!("{count} file(s) written to {dir}"),
            (false, 0) => format!("the files in {dir} could not be counted"),
            (false, count) => format!(
                "at least {count} file(s) written to {dir} (the folder could not be read in full)"
            ),
        }
    }
}

/// How many whole lines of `lines` fit in `budget` characters, counting from the start.
fn lines_within<'a>(lines: impl Iterator<Item = &'a str>, budget: usize) -> usize {
    let mut used = 0;
    let mut count = 0;
    for line in lines {
        used += line.chars().count() + 1;
        if used > budget {
            break;
        }
        count += 1;
    }
    count
}

/// Run the vendor with `argv` and answer the whole outcome. Only a run the product itself ended is
/// a failure here: the program could not be started, or the memory watchdog stopped it.
async fn run(argv: &[String]) -> anyhow::Result<ProgramOutcome> {
    let what = argv.first().map_or("", String::as_str);
    let (_held, cwd, program) = install::hold_for_run().await.map_err(anyhow::Error::msg)?;
    let outcome = run_internal_program_outcome(&cwd, &program, argv, &[], None).await;
    if outcome.stopped() {
        return Err(anyhow::Error::msg(failure(what, &outcome)));
    }
    Ok(outcome)
}

/// Run the vendor with `argv` and answer its output. Every entry point that must succeed goes
/// through here, so the containment, the working directory and the shape of a failure are one
/// decision.
async fn drive(argv: &[String]) -> anyhow::Result<String> {
    let what = argv.first().map_or("", String::as_str);
    let outcome = run(argv).await?;
    if !outcome.success {
        return Err(anyhow::Error::msg(failure(what, &outcome)));
    }
    Ok(outcome.output)
}

/// Whether a format names TIFF: the one output format whose layers the vendor drops unless asked.
fn is_tiff(format: &str) -> bool {
    format.eq_ignore_ascii_case("tif") || format.eq_ignore_ascii_case("tiff")
}

/// The vendor's own soft gate on a large PSD/PSB import: passing it keeps the product's memory
/// watchdog the only cap on how big an input may be.
const APPROVE_HIGH_MEMORY: &str = "--approve-high-memory";

/// The export flags shared by `convert`, `run` and `batch`, in the vendor's order. `tiff_output`
/// keeps the layers of a TIFF destination even when the caller did not ask for `tiff_layers`: the
/// vendor flattens a TIFF without it.
fn export_args(options: &ExportOptions, tiff_output: bool) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(format) = &options.format {
        args.push("--format".to_string());
        args.push(format.clone());
    }
    if let Some(quality) = options.quality {
        args.push("--quality".to_string());
        args.push(quality.to_string());
    }
    if let Some(metadata) = &options.metadata {
        args.push("--metadata".to_string());
        args.push(metadata.clone());
    }
    if options.tiff_layers || tiff_output {
        args.push("--tiff-layers".to_string());
    }
    if let Some(compression) = &options.tiff_compression {
        args.push("--tiff-compression".to_string());
        args.push(compression.clone());
    }
    if let Some(transparency) = &options.tiff_transparency {
        args.push("--tiff-transparency".to_string());
        args.push(transparency.clone());
    }
    if options.tiff_pyramid {
        args.push("--tiff-pyramid".to_string());
    }
    if let Some(bits) = options.tga_bits {
        args.push("--tga-bits".to_string());
        args.push(bits.to_string());
    }
    if let Some(bits) = options.dpx_bits {
        args.push("--dpx-bits".to_string());
        args.push(bits.to_string());
    }
    if let Some(compression) = &options.dds_compression {
        args.push("--dds-compression".to_string());
        args.push(compression.clone());
    }
    if options.dds_mipmaps {
        args.push("--dds-mipmaps".to_string());
    }
    if let Some(format) = &options.jpeg_format {
        args.push("--jpeg-format".to_string());
        args.push(format.clone());
    }
    if options.pcraft_full_composite {
        args.push("--pcraft-full-composite".to_string());
    }
    if options.no_maximize_compatibility {
        args.push("--no-maximize-compatibility".to_string());
    }
    match options.gpu {
        Some(true) => args.push("--gpu".to_string()),
        Some(false) => args.push("--no-gpu".to_string()),
        None => {}
    }
    args
}

/// The argv of one chain over one document, or over a canvas created from nothing: the vendor's
/// `run`, the document — or `--new` and the canvas — one `--cmd` per step with its `--params` when
/// it has any, then the destination. With no steps and a document it is the vendor's `convert`; a
/// canvas has no file to open, so it always goes through `run`. Every path is absolute: the vendor
/// resolves a relative one against its working directory, the install root.
///
/// `convert` carries the PDF import flags; `run` has none, and `run_chain` imports a PDF first when
/// the caller gave both steps and PDF options. A TIFF destination carries `--tiff-layers` on both
/// paths.
fn chain_args(
    input: Option<&Path>,
    canvas: Option<&serde_json::Value>,
    chain: &[Step],
    output: &Path,
    export: &ExportOptions,
    pdf: &PdfImport,
) -> Vec<String> {
    let output_arg = path_arg(output);
    let output_tiff =
        crate::util::extension_of(output).is_some_and(|extension| is_tiff(&extension));
    if let (Some(input), None) = (input, canvas)
        && chain.is_empty()
    {
        let mut args = vec!["convert".to_string(), path_arg(input), output_arg];
        push_pdf_args(&mut args, pdf);
        args.extend(export_args(export, output_tiff));
        args.push(APPROVE_HIGH_MEMORY.to_string());
        return args;
    }
    let mut args = match (input, canvas) {
        (Some(input), None) => vec!["run".to_string(), path_arg(input)],
        (_, Some(canvas)) => vec!["run".to_string(), "--new".to_string(), canvas.to_string()],
        (None, None) => vec!["run".to_string()],
    };
    for step in chain {
        args.push("--cmd".to_string());
        args.push(step.command.clone());
        if let Some(params) = &step.params {
            args.push("--params".to_string());
            args.push(params.to_string());
        }
    }
    args.push("--out".to_string());
    args.push(output_arg);
    let effective_tiff = export.format.as_deref().map_or(output_tiff, is_tiff);
    args.extend(export_args(export, effective_tiff));
    args.push(APPROVE_HIGH_MEMORY.to_string());
    args
}

/// The argv of one `info`. `--compact` prints the document as one line instead of a pretty tree: a
/// layered document's tree runs past what one answer can hold. `--detail` adds text and paragraph
/// runs, anti-aliasing and full layer-effect settings.
fn inspect_args(input: &Path, detail: bool) -> Vec<String> {
    let mut args = vec!["info".to_string(), path_arg(input), "--compact".to_string()];
    if detail {
        args.push("--detail".to_string());
    }
    args.push(APPROVE_HIGH_MEMORY.to_string());
    args
}

/// The argv of one `commands`: narrowed by the vendor's own `--filter` when the caller has one, and
/// asking for JSON only then, because that is what adds each match's parameter documentation.
fn listing_args(filter: Option<&str>) -> Vec<String> {
    let mut args = vec!["commands".to_string()];
    if let Some(filter) = filter {
        args.push("--filter".to_string());
        args.push(filter.to_string());
        args.push("--json".to_string());
    }
    args
}

/// The argv of one `batch`: the actions file, the optional action name, the two folders, the
/// optional batch controls, and the export flags — with `--tiff-layers` whenever the output is
/// TIFF, because the vendor flattens a TIFF without it. The vendor's `--in-place` is never among
/// them.
fn batch_args(
    actions: &Path,
    action: Option<&str>,
    input: &Path,
    output: &Path,
    options: &BatchOptions,
) -> Vec<String> {
    let mut args = vec![
        "batch".to_string(),
        "--actions".to_string(),
        path_arg(actions),
    ];
    if let Some(action) = action {
        args.push("--action".to_string());
        args.push(action.to_string());
    }
    args.push("--in".to_string());
    args.push(path_arg(input));
    args.push("--out".to_string());
    args.push(path_arg(output));
    if options.recursive {
        args.push("--recursive".to_string());
    }
    if let Some(naming) = &options.naming {
        args.push("--naming".to_string());
        args.push(naming.clone());
    }
    if let Some(start_serial) = options.start_serial {
        args.push("--start-serial".to_string());
        args.push(start_serial.to_string());
    }
    if options.stop_on_error {
        args.push("--stop-on-error".to_string());
    }
    if let Some(error_log) = &options.error_log {
        args.push("--error-log".to_string());
        args.push(path_arg(error_log));
    }
    let tiff_output = options.export.format.as_deref().is_some_and(is_tiff);
    args.extend(export_args(&options.export, tiff_output));
    args.push(APPROVE_HIGH_MEMORY.to_string());
    args
}

/// A path as the vendor's argument parser takes it.
fn path_arg(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// The recipe `batch` reads: the chain as the vendor's step list, one object per step, with
/// `params` present only where the step has any. The file sits in the product's pinned temp root
/// and its directory is removed when the call ends.
fn recipe_file(chain: &[Step]) -> anyhow::Result<(tempfile::TempDir, PathBuf)> {
    use anyhow::Context as _;

    let dir = tempfile::Builder::new()
        .prefix("photocraft-")
        .tempdir_in(crate::temp::shell_tmpdir())
        .context("the batch recipe's temporary directory could not be created")?;
    let path = dir.path().join("recipe.json");
    std::fs::write(&path, recipe_json(chain)).context("the batch recipe could not be written")?;
    Ok((dir, path))
}

fn recipe_json(chain: &[Step]) -> String {
    let steps: Vec<serde_json::Value> = chain
        .iter()
        .map(|step| match &step.params {
            Some(params) => serde_json::json!({"command": step.command, "params": params}),
            None => serde_json::json!({"command": step.command}),
        })
        .collect();
    serde_json::Value::Array(steps).to_string()
}

/// What a capped listing says about reaching the rest.
const NARROWER: &str = "a narrower filter shows the rest";

/// A narrowed registry answer past [`MAX_ANSWER_CHARS`]: the vendor's JSON, one object per matching
/// command, cut to the rows that fit with a note saying how many were left out, so the answer stays
/// a JSON array that parses. The JSON is found inside the answer, since a warning the engine wrote
/// beside it is not part of it; an answer with no JSON array is cut on line boundaries.
fn capped_rows(text: &str) -> String {
    let Some(rows) = registry_rows(text) else {
        return capped_listing(text);
    };
    let room = MAX_ANSWER_CHARS.saturating_sub(NOTE_ROOM_CHARS);
    let total = rows.len();
    let mut kept: Vec<String> = Vec::new();
    let mut used = 2; // the enclosing brackets
    for row in &rows {
        let row = row.to_string();
        let row_chars = row.chars().count();
        let separator = if kept.is_empty() { 0 } else { 2 }; // ",\n" between commands
        if used + separator + row_chars > room {
            break;
        }
        used += separator + row_chars;
        kept.push(row);
    }
    if kept.is_empty() && !rows.is_empty() {
        return format!(
            "[]\n… all {total} matching command(s) not shown: each one's own documentation is longer \
             than a whole answer"
        );
    }
    let answer = format!("[{}]", kept.join(",\n"));
    if kept.len() == total {
        return answer;
    }
    let left_out = total - kept.len();
    format!("{answer}\n… {left_out} of {total} matching commands not shown; {NARROWER}")
}

/// The commands in a narrowed answer: the JSON array the vendor printed.
fn registry_rows(text: &str) -> Option<Vec<serde_json::Value>> {
    match first_json(text).0 {
        Some(serde_json::Value::Array(rows)) => Some(rows),
        _ => None,
    }
}

/// The unfiltered registry answer cut on line boundaries: the vendor prints one command per line.
fn capped_listing(text: &str) -> String {
    capped_lines(text, MAX_ANSWER_CHARS, "command", NARROWER)
}

/// An answer cut on whole lines: the lines from the start that fit `budget` less the room the note
/// needs, then one line saying what was withheld — `remedy`, when there is a way to reach the rest.
/// A line that does not fit on its own is dropped whole rather than cut inside, `noun` being what
/// one line is, and an answer never opens with blank lines.
///
/// The cut is character-bounded, so the product's own tool-output truncation never re-cuts it.
pub(crate) fn capped_lines(text: &str, budget: usize, noun: &str, remedy: &str) -> String {
    let text = text.trim_start();
    if text.is_empty() {
        return String::new();
    }
    let room = budget.saturating_sub(NOTE_ROOM_CHARS);
    let total = text.lines().count();
    let mut kept = String::new();
    let mut kept_chars = 0usize;
    let mut kept_lines = 0;
    for line in text.split_inclusive('\n') {
        let line_chars = line.chars().count();
        if kept_chars + line_chars > room {
            break;
        }
        kept.push_str(line);
        kept_chars += line_chars;
        kept_lines += 1;
    }
    let withheld = total - kept_lines;
    let note = if withheld == 0 {
        String::new()
    } else {
        let plural = if withheld == 1 { "" } else { "s" };
        if remedy.is_empty() {
            format!("… {withheld} further {noun}{plural} not shown")
        } else {
            format!("… {withheld} further {noun}{plural} not shown; {remedy}")
        }
    };
    match (kept_lines, note.is_empty()) {
        (0, _) => note,
        (_, true) => kept.trim_end().to_string(),
        (_, false) => format!("{}\n{note}", kept.trim_end()),
    }
}

/// What a failed run tells a model: what was attempted, how the run ended, and the vendor's own
/// words, bounded to its first lines and its last — a fatal error is the last thing it says. A run
/// the product stopped is named as such, never as an io error.
fn failure(what: &str, outcome: &ProgramOutcome) -> String {
    let detail = match outcome.stop {
        Some(Stop::Spawn) => "the program could not be started on this machine".to_string(),
        Some(Stop::Memory) => format!(
            "the product's memory watchdog stopped it: {}",
            outcome.stop_reason()
        ),
        Some(Stop::Timeout) | None => outcome.detail.trim().to_string(),
    };
    let detail = if detail.is_empty() {
        "no reason was reported".to_string()
    } else {
        detail
    };
    let output =
        crate::util::truncate_sandwich(outcome.output.trim(), MAX_FAILURE_CHARS, "vendor output");
    if output.is_empty() {
        return format!("photocraft {what} failed ({detail})");
    }
    format!("photocraft {what} failed ({detail}): {output}")
        .trim_end()
        .to_string()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn step(command: &str, params: Option<serde_json::Value>) -> Step {
        Step {
            command: command.to_string(),
            params,
        }
    }

    fn outcome(detail: &str, output: &str, stop: Option<Stop>) -> ProgramOutcome {
        ProgramOutcome {
            success: false,
            detail: detail.to_string(),
            output: output.to_string(),
            has_output: !output.is_empty(),
            stop,
        }
    }

    /// A count an answer states as exact, for the fixtures that never read a folder.
    fn counted(count: usize) -> FilesWritten {
        FilesWritten { count, whole: true }
    }

    #[test]
    fn a_chain_runs_its_steps_in_order_before_the_output() {
        let input = Some(Path::new("/work/plate.psd"));
        let output = Path::new("/work/out.png");
        let export = ExportOptions::default();
        let pdf = PdfImport::default();
        assert_eq!(
            chain_args(input, None, &[], output, &export, &pdf),
            [
                "convert",
                "/work/plate.psd",
                "/work/out.png",
                "--approve-high-memory"
            ]
        );
        assert_eq!(
            chain_args(
                input,
                None,
                &[step("autocrop", None)],
                output,
                &export,
                &pdf
            ),
            [
                "run",
                "/work/plate.psd",
                "--cmd",
                "autocrop",
                "--out",
                "/work/out.png",
                "--approve-high-memory"
            ]
        );
        assert_eq!(
            chain_args(
                input,
                None,
                &[
                    step("resize", Some(json!({"width": 800}))),
                    step("sharpen", None),
                ],
                output,
                &export,
                &pdf
            ),
            [
                "run",
                "/work/plate.psd",
                "--cmd",
                "resize",
                "--params",
                "{\"width\":800}",
                "--cmd",
                "sharpen",
                "--out",
                "/work/out.png",
                "--approve-high-memory"
            ]
        );
    }

    #[test]
    fn export_options_become_their_vendor_flags_in_order() {
        let options = ExportOptions {
            format: Some("tiff".to_string()),
            quality: Some(82),
            metadata: Some("scrub".to_string()),
            tiff_layers: true,
            tiff_compression: Some("lzw".to_string()),
            tiff_transparency: Some("off".to_string()),
            tiff_pyramid: true,
            tga_bits: Some(32),
            dpx_bits: Some(12),
            dds_compression: Some("bc3".to_string()),
            dds_mipmaps: true,
            jpeg_format: Some("progressive".to_string()),
            pcraft_full_composite: true,
            no_maximize_compatibility: true,
            gpu: Some(true),
        };
        assert_eq!(
            export_args(&options, false),
            [
                "--format",
                "tiff",
                "--quality",
                "82",
                "--metadata",
                "scrub",
                "--tiff-layers",
                "--tiff-compression",
                "lzw",
                "--tiff-transparency",
                "off",
                "--tiff-pyramid",
                "--tga-bits",
                "32",
                "--dpx-bits",
                "12",
                "--dds-compression",
                "bc3",
                "--dds-mipmaps",
                "--jpeg-format",
                "progressive",
                "--pcraft-full-composite",
                "--no-maximize-compatibility",
                "--gpu",
            ]
        );
        let plain = ExportOptions {
            gpu: Some(false),
            ..ExportOptions::default()
        };
        assert_eq!(export_args(&plain, false), ["--no-gpu"]);
        // A TIFF destination keeps its layers even when the caller did not ask.
        assert_eq!(export_args(&plain, true), ["--tiff-layers", "--no-gpu"]);
    }

    #[test]
    fn pdf_flags_ride_on_convert_and_a_chained_run_imports_first() {
        let input = Some(Path::new("/work/scan.pdf"));
        let output = Path::new("/work/out.png");
        let pdf = PdfImport {
            dpi: Some(150),
            pages: Some("2-7".to_string()),
        };
        assert_eq!(
            chain_args(input, None, &[], output, &ExportOptions::default(), &pdf),
            [
                "convert",
                "/work/scan.pdf",
                "/work/out.png",
                "--pdf-dpi",
                "150",
                "--pdf-pages",
                "2-7",
                "--approve-high-memory"
            ]
        );
        assert_eq!(
            pdf_import_args(
                Path::new("/work/scan.pdf"),
                Path::new("/tmp/photocraft-x/import.pcraft"),
                &pdf
            ),
            [
                "convert",
                "/work/scan.pdf",
                "/tmp/photocraft-x/import.pcraft",
                "--pdf-dpi",
                "150",
                "--pdf-pages",
                "2-7",
                "--approve-high-memory"
            ]
        );
        let chain = [step("autocrop", None)];
        assert!(needs_pdf_preconvert(input, &chain, &pdf));
        assert!(!needs_pdf_preconvert(input, &[], &pdf));
        assert!(!needs_pdf_preconvert(
            Some(Path::new("/work/plate.psd")),
            &chain,
            &pdf
        ));
        assert!(!needs_pdf_preconvert(input, &chain, &PdfImport::default()));
    }

    #[test]
    fn a_run_chain_takes_its_tiff_layers_from_the_effective_format() {
        let output = Path::new("/work/out.png");
        let export = ExportOptions {
            format: Some("tiff".to_string()),
            ..ExportOptions::default()
        };
        let args = chain_args(
            None,
            Some(&json!({"width": 800, "height": 600})),
            &[step("autocrop", None)],
            output,
            &export,
            &PdfImport::default(),
        );
        assert_eq!(
            args,
            [
                "run",
                "--new",
                "{\"width\":800,\"height\":600}",
                "--cmd",
                "autocrop",
                "--out",
                "/work/out.png",
                "--format",
                "tiff",
                "--tiff-layers",
                "--approve-high-memory"
            ]
        );
    }

    #[test]
    fn a_batch_carries_every_control_and_export_option_in_order() {
        let options = BatchOptions {
            export: ExportOptions {
                format: Some("tif".to_string()),
                quality: Some(70),
                metadata: Some("none".to_string()),
                tiff_compression: Some("zip".to_string()),
                gpu: Some(false),
                ..ExportOptions::default()
            },
            recursive: true,
            naming: Some("{name}_{serial}.{ext}".to_string()),
            start_serial: Some(5),
            stop_on_error: true,
            error_log: Some(PathBuf::from("/work/errors.txt")),
        };
        assert_eq!(
            batch_args(
                Path::new("/work/actions.json"),
                Some("Portrait"),
                Path::new("/work/in"),
                Path::new("/work/out"),
                &options
            ),
            [
                "batch",
                "--actions",
                "/work/actions.json",
                "--action",
                "Portrait",
                "--in",
                "/work/in",
                "--out",
                "/work/out",
                "--recursive",
                "--naming",
                "{name}_{serial}.{ext}",
                "--start-serial",
                "5",
                "--stop-on-error",
                "--error-log",
                "/work/errors.txt",
                "--format",
                "tif",
                "--quality",
                "70",
                "--metadata",
                "none",
                "--tiff-layers",
                "--tiff-compression",
                "zip",
                "--no-gpu",
                "--approve-high-memory"
            ]
        );
    }

    #[test]
    fn inspect_asks_for_detail_only_when_it_was_requested() {
        let input = Path::new("/work/plate.psd");
        assert_eq!(
            inspect_args(input, false),
            [
                "info",
                "/work/plate.psd",
                "--compact",
                "--approve-high-memory"
            ]
        );
        assert_eq!(
            inspect_args(input, true),
            [
                "info",
                "/work/plate.psd",
                "--compact",
                "--detail",
                "--approve-high-memory"
            ]
        );
    }

    #[test]
    fn an_inspection_the_capture_cut_in_the_middle_says_so_and_keeps_the_format() {
        let text = format!(
            "{{\"width\":4096,\"mode\":\"Rgb\",\"layers\":[{{\"name\":\"Layer 0\"}},\n{}\n{{\"name\":\"Layer 900\"}}]}}",
            crate::util::TRUNCATED_MIDDLE
        );
        let answer = inspection_answer(&text, Path::new("/work/plate.psd"));
        assert_eq!(
            answer,
            "… the inspection was too large to capture whole; format: psd (from the file name)"
        );
        assert!(!answer.contains('{'), "no fragment: {answer}");
        assert!(!answer.starts_with('\n'), "no blank first line");
        assert_eq!(crate::util::truncate_tool_output(&answer), answer);
    }

    #[test]
    fn a_layered_inspection_leaves_a_later_array_its_own_count() {
        let warnings: Vec<serde_json::Value> = (0..300)
            .map(|index| json!(format!("layer {index} has no colour profile — café")))
            .collect();
        let layers: Vec<serde_json::Value> = (0..400)
            .map(|index| {
                json!({
                    "name": format!("Layer {index}"),
                    "kind": "pixel",
                    "visible": true,
                    "bounds": {"x": 0, "y": 0, "width": 3000, "height": 2000},
                })
            })
            .collect();
        let document = json!({
            "file": "/work/plate.psd",
            "width": 3000,
            "height": 2000,
            "mode": "Rgb",
            "depth": 8,
            "layers": layers,
            "warnings": warnings,
        })
        .to_string();
        let answer = inspection_answer(&document, Path::new("/work/plate.psd"));
        assert!(
            answer.chars().count() <= MAX_ANSWER_CHARS,
            "{} characters",
            answer.chars().count()
        );
        let document: serde_json::Value =
            serde_json::from_str(&answer).expect("still one whole JSON document");
        assert_eq!(document["mode"], "Rgb", "{answer}");
        for name in ["layers", "warnings"] {
            let kept = document[name]
                .as_array()
                .unwrap_or_else(|| panic!("{name}: {}", document[name]));
            assert!(
                kept.last().is_some_and(serde_json::Value::is_string),
                "{name} keeps its count of the rest: {answer}"
            );
        }
    }

    #[test]
    fn a_narrowed_answer_drops_whole_commands_and_says_how_many_it_left_out() {
        let rows: Vec<serde_json::Value> = (0..500)
            .map(|index| json!({"id": format!("image.command{index}"), "params": "é".repeat(40)}))
            .collect();
        let text = serde_json::to_string_pretty(&rows).expect("the answer serializes");
        assert!(
            text.chars().count() > MAX_ANSWER_CHARS,
            "the fixture must not fit"
        );
        let capped = capped_rows(&text);
        let body = capped
            .lines()
            .take_while(|line| !line.starts_with('…'))
            .collect::<Vec<_>>()
            .join("\n");
        let parsed: Vec<serde_json::Value> =
            serde_json::from_str(&body).expect("the kept commands are a JSON array");
        assert!(!parsed.is_empty(), "the answer carries what fits");
        assert!(parsed.len() < rows.len());
        assert_eq!(
            parsed,
            rows[..parsed.len()].to_vec(),
            "leading commands only"
        );
        let note = capped
            .lines()
            .last()
            .expect("the cap says what it left out");
        assert!(
            note.contains(&format!(
                "{} of 500 matching commands not shown",
                rows.len() - parsed.len()
            )),
            "{note}"
        );
        assert!(note.contains("a narrower filter shows the rest"), "{note}");
        assert!(
            capped.chars().count() <= MAX_ANSWER_CHARS,
            "{} characters",
            capped.chars().count()
        );
        assert_eq!(crate::util::truncate_tool_output(&capped), capped);
    }

    #[test]
    fn a_batch_that_ran_to_its_summary_is_an_answer_and_one_that_stopped_is_a_failure() {
        let ran = ProgramOutcome {
            success: false,
            detail: "exit status 1".to_string(),
            output: "ok    /in/a.png -> /out/a.png\n1 succeeded, 1 failed\nFAIL  /in/b.png: unreadable header".to_string(),
            has_output: true,
            stop: None,
        };
        let report = batch_outcome(&ran, &counted(1), Path::new("/out"))
            .expect("the run reached its summary");
        let answer = &report.answer;
        assert_eq!(answer.lines().next(), Some("1 file(s) written to /out"));
        assert!(
            answer.contains("FAIL  /in/b.png: unreadable header"),
            "{answer}"
        );
        assert!(
            answer.lines().any(|line| line == "1 succeeded, 1 failed"),
            "{answer}"
        );
        assert!(report.partial, "{answer}");

        let stopped = ProgramOutcome {
            success: false,
            detail: "exit status 1".to_string(),
            output: "ok    /in/a.png -> /out/a.png\nerror: the disk is full".to_string(),
            has_output: true,
            stop: None,
        };
        let error = batch_outcome(&stopped, &counted(1), Path::new("/out"))
            .expect_err("no summary, no report");
        assert!(
            error.starts_with("photocraft batch failed (exit status 1)"),
            "{error}"
        );
        assert!(error.contains("the disk is full"), "{error}");

        let clean = ProgramOutcome {
            success: true,
            detail: "exit status 0".to_string(),
            output: "ok    /in/a.png -> /out/a.png".to_string(),
            has_output: true,
            stop: None,
        };
        let report = batch_outcome(&clean, &counted(1), Path::new("/out"))
            .expect("a clean run is an answer");
        assert_eq!(
            report.answer.lines().next(),
            Some("1 file(s) written to /out")
        );
        assert!(!report.partial, "a clean run is no shortfall");
    }

    #[test]
    fn a_count_the_folder_could_not_be_read_for_is_stated_as_the_floor_it_is() {
        let short = FilesWritten {
            count: 12,
            whole: false,
        };
        let report = "ok    /work/in/a.png -> /work/out/a.png\n1 succeeded, 0 failed";
        let answer = batch_answer(report, &short, Path::new("/work/out"));
        assert_eq!(
            answer.lines().next(),
            Some("at least 12 file(s) written to /work/out (the folder could not be read in full)")
        );
        let unread = batch_answer(
            report,
            &FilesWritten {
                count: 0,
                whole: false,
            },
            Path::new("/work/out"),
        );
        assert_eq!(
            unread.lines().next(),
            Some("the files in /work/out could not be counted")
        );
        assert_eq!(
            counted(12).written_into(Path::new("/work/out")),
            "12 file(s) written to /work/out"
        );
        assert_eq!(
            counted(0).written_into(Path::new("/work/out")),
            "no file was written into /work/out"
        );
    }

    #[test]
    fn a_wall_of_output_is_bounded_before_it_reaches_a_model() {
        let message = failure(
            "batch",
            &outcome(
                "exit status 1",
                &format!(
                    "{}broken.png: unreadable\n",
                    "noise line — ü\n".repeat(1000)
                ),
                None,
            ),
        );
        assert!(
            message.chars().count() <= MAX_FAILURE_CHARS + 256,
            "{}",
            message.chars().count()
        );
        assert!(message.ends_with("broken.png: unreadable"), "{message}");
        assert!(
            message.contains("characters omitted"),
            "the cut says so: {message}"
        );
    }
}
