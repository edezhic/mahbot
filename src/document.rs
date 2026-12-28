//! Document reading: what a file is, and the text and pictures a reading of it yields.
//!
//! The reading is the document engine's ([`document_engine::reading`]); this module owns what the
//! engine leaves to its caller: [`Wanted`], the range in the document's own unit ([`UnitRange`]),
//! the picture cap ([`MAX_READ_PICTURES`]), the sentences printed around an answer, and the
//! head-only gate ([`needs_extraction`]). [`convert_document_file`] is the bounded entry point.
//!
//! A reading answers with one text whose unit blocks sit under `Page 1:`, `Sheet "Totals":` and the
//! like; [`split_text`] takes it apart and the range selects. A `pictures` reading draws the
//! selected units and `both` adds them; an unstated reading draws no page.
//!
//! # Invariants
//!
//! - **CPU-bound.** The only I/O is the document and its artifacts; concurrency is
//!   [`DOCUMENT_CONVERSIONS`], and every reading runs on a blocking thread.
//! - **No panics of its own**: every fallible step degrades to a skipped artifact, a note, or
//!   [`DocOutcome::Unreadable`].
//! - **Content-first detection**: the classifier decides what a file is, the name only what the
//!   content cannot.
//! - **`out_dir` is created on demand** and is the only place artifacts are written; no artifact
//!   name carries a path a file supplies.
//! - **A picture the answer does not deliver is removed.**
//!
//! Not the place to produce or edit a document (the `edit` tool's document half); that half borrows
//! [`render_page_image`], [`page_count`], [`slide_of`], [`pdf_date_format`] and [`formula_input`].

use document_engine::reading::{ImageArtifact, Kind, Reading, RenderError};
use document_engine::render::{Faces, Rendered, RenderedPage};
use document_engine::vocabulary::{Family, ppt_marks, ppt_slide_labels, vocabulary};
use document_engine::{FormulaInput, Moment};
use image::RgbaImage;
use image::codecs::jpeg::JpegEncoder;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

pub(crate) const INLINE_TEXT_MAX_CHARS: usize = 5000;

pub(crate) const PDF_MAGIC: &[u8] = b"%PDF-";
const ZIP_MAGIC: &[u8] = b"PK\x03\x04";
/// CFB/OLE container magic — what a legacy `.doc`/`.xls`/`.ppt` and a genuinely encrypted OOXML
/// package are both wrapped in.
pub(crate) const CFB_MAGIC: &[u8] = &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Bound on concurrent heavy document work: each holds a whole document, so a burst would multiply
/// peak memory.
pub(crate) static DOCUMENT_CONVERSIONS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(2);

// Both callers wrap these bodies in their own `[<source>: ...]` prefix, so the sentence cannot
// drift.

/// Most pictures one read attaches: each stays in the conversation and is re-sent later, so a scan
/// must not flood it.
pub(crate) const MAX_READ_PICTURES: usize = 6;

/// The note when a reading produced no page text but delivered images — only when all were
/// delivered.
pub(crate) const NO_TEXT_LAYER_NOTE: &str =
    "no text could be extracted — the content was provided as images";

/// The note when a reading produced no page text and no image.
pub(crate) const NO_TEXT_NOTE: &str = "no text could be extracted";

/// The no-text sentence for a reading whose pictures were — or were not — all delivered.
#[must_use]
pub(crate) fn no_text_note(images_complete: bool) -> &'static str {
    if images_complete {
        NO_TEXT_LAYER_NOTE
    } else {
        NO_TEXT_NOTE
    }
}

/// The pictures of one reading a delivery attaches — the first [`MAX_READ_PICTURES`] the
/// converter produced, in its own order — and how many it produced beyond them.
#[must_use]
pub(crate) fn attachable_pictures(images: &[PathBuf]) -> (&[PathBuf], usize) {
    let (attached, left_out) = images.split_at(images.len().min(MAX_READ_PICTURES));
    (attached, left_out.len())
}

/// The note reporting the pictures the cap left out, counting only pictures the reading could
/// produce.
#[must_use]
pub(crate) fn left_out_pictures_note(delivered: usize, total: usize, cap: usize) -> String {
    format!("{delivered} of {total} pictures delivered; the {cap}-picture limit left the rest out")
}

/// Body of the note pointing at the file `path` holding extracted text too long to inline.
#[must_use]
pub(crate) fn spilled_text_note(chars: usize, path: &Path) -> String {
    spilled_text_sentence(chars, &format!("to {}", path.display()))
}
/// The same note naming only the sidecar's file name, for the chat bubble: no head path crosses
/// the surface.
#[must_use]
pub(crate) fn spilled_text_display_note(chars: usize, path: &Path) -> String {
    spilled_text_sentence(
        chars,
        &format!(
            "as {}",
            crate::util::file_name_or_path(&path.to_string_lossy())
        ),
    )
}
fn spilled_text_sentence(chars: usize, location: &str) -> String {
    format!(
        "the extracted text is too long to inline ({chars} characters); the full text was saved {location} — read that file."
    )
}

/// The note a stated range that selects nothing gets: the document's own count of its unit.
#[must_use]
pub(crate) fn nothing_in_range_note(subject: &str, count: usize, noun: &str) -> String {
    format!(
        "nothing in the range: this {subject} has {count} {}",
        count_noun(noun, count)
    )
}

/// The note a stated range earns when it selected something: which units, and a workbook's sheet
/// names.
#[must_use]
pub(crate) fn range_note(units: Units, count: usize, noun: &str, names: &[String]) -> String {
    let noun = count_noun(noun, units.len);
    let first = units.first + 1;
    let last = units.first + units.len;
    let spanned = if units.len == 1 {
        format!("{noun} {first} of {count}")
    } else {
        format!("{noun} {first}-{last} of {count}")
    };
    if names.is_empty() {
        return spanned;
    }
    format!(
        "{spanned}: {}",
        names
            .iter()
            .map(|name| format!("\"{name}\""))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// `noun` in the number `count` calls for: callers pass the plural (`pages`, `sheets`, `slides`),
/// and a count of one takes its singular.
fn count_noun(noun: &str, count: usize) -> &str {
    if count == 1 {
        noun.strip_suffix('s').unwrap_or(noun)
    } else {
        noun
    }
}

const NO_UNIT_REASON: &str =
    "cannot be paged yet — this document has no page, sheet or slide a range could select";

/// The reason a reading gives a file whose bytes could not be read at all.
fn unreadable_reason() -> &'static str {
    vocabulary().marks.get("reason_could_not_be_read")
}

/// The reason it gives a document whose pages could not be parsed.
fn unparsable_reason() -> &'static str {
    vocabulary().marks.get("reason_could_not_be_parsed")
}

fn password_reason() -> &'static str {
    vocabulary().marks.get("reason_password_protected")
}

/// The reason for a document the engine reads but does not draw: the legacy binary formats.
fn legacy_refusal() -> &'static str {
    vocabulary().marks.get("render_legacy")
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Wanted {
    #[default]
    Default,
    /// Text only.
    Words,
    /// Pictures only.
    Pictures,
    Both,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UnitRange {
    pub start: Option<u64>,
    pub limit: Option<u64>,
}

impl UnitRange {
    /// Whether the caller named a range at all: a range nothing stated is the whole document.
    pub(crate) fn is_stated(&self) -> bool {
        self.start.is_some() || self.limit.is_some()
    }

    /// The units `count` offer that this range selects; a `0` start is the first unit, and a start
    /// past the last selects nothing.
    pub(crate) fn resolve(&self, count: usize) -> Units {
        let count = u64::try_from(count).unwrap_or(u64::MAX);
        let first = self.start.unwrap_or(0).max(1) - 1;
        if first >= count {
            return Units {
                first: usize::try_from(count).unwrap_or(usize::MAX),
                len: 0,
            };
        }
        let remaining = count - first;
        let len = self.limit.unwrap_or(remaining).min(remaining);
        Units {
            first: usize::try_from(first).unwrap_or(usize::MAX),
            len: usize::try_from(len).unwrap_or(usize::MAX),
        }
    }
}

/// The units `count` offer that a [`UnitRange`] selects: `first` is 0-based, `len` may be 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Units {
    pub first: usize,
    pub len: usize,
}

impl Units {
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The selected units' 0-based positions, in order.
    pub(crate) fn indices(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.len
    }

    pub(crate) fn covers(&self, unit: usize) -> bool {
        unit.checked_sub(1)
            .is_some_and(|index| self.indices().contains(&index))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Request {
    pub wanted: Wanted,
    pub range: UnitRange,
    pub picture_cap: Option<usize>,
}

#[derive(Debug)]
pub(crate) enum DocOutcome {
    /// Text was extracted. `images` are files written into `out_dir`; `notes` are non-fatal and
    /// user-facing.
    Text {
        text: String,
        images: Vec<PathBuf>,
        pictures_total: usize,
        notes: Vec<String>,
        /// What the reading found and did not show, in the engine's own words, so one loss is never
        /// worded two ways.
        unshown: Vec<String>,
        /// Every page failed: the text was lost, not absent, so a caller must not report a document
        /// with no text.
        all_page_text_lost: bool,
        /// Whether the text is the document's own content, not only its description. Read this,
        /// never `text.is_empty()`.
        page_text: bool,
        /// Whether the request asked for text and selected something: an empty `text` then is a
        /// reading that found none.
        text_asked: bool,
    },
    /// A pictures request that must name a range: the document can be drawn and holds `units` of
    /// them.
    NeedsRange { units: usize },
    /// The caller's own mistake: this document has no unit a range could select (Word, legacy
    /// .xls/.ppt).
    Refused { reason: String },
    /// A recognized format whose bytes could not be read; `reason` is user-facing and short.
    Unreadable { reason: String },
    /// A format this project does not convert.
    Unsupported,
}

impl DocOutcome {
    /// An answer that is one note and nothing else.
    pub(crate) fn note(note: String) -> Self {
        Self::Text {
            text: String::new(),
            images: Vec::new(),
            pictures_total: 0,
            notes: vec![note],
            unshown: Vec::new(),
            all_page_text_lost: false,
            page_text: false,
            text_asked: false,
        }
    }
}

/// Whether `head` opens a ZIP container; a head of magic alone cannot say what the package holds.
#[must_use]
pub(crate) fn is_zip_container(head: &[u8]) -> bool {
    head.starts_with(ZIP_MAGIC)
}

fn named_package(path: &Path) -> Option<Family> {
    let extension = crate::util::extension_of(path)?;
    Family::ALL
        .into_iter()
        .find(|family| *family != Family::Pdf && family.extensions().contains(&extension.as_str()))
}

/// Whether a document's leading bytes mark a container a reading converts, so an archive, picture
/// or program keeps the ordinary read. A CFB is always handed over, a ZIP only when its name claims
/// a package.
#[must_use]
pub(crate) fn needs_extraction(head: &[u8], file_name: &str) -> bool {
    if head.starts_with(PDF_MAGIC) || head.starts_with(CFB_MAGIC) {
        return true;
    }
    head.starts_with(ZIP_MAGIC) && named_package(Path::new(file_name)).is_some()
}

fn has_units(kind: Kind) -> bool {
    matches!(kind, Kind::Pdf | Kind::Xlsx | Kind::Pptx)
}

fn drawable(kind: Kind) -> bool {
    matches!(kind, Kind::Pdf | Kind::Docx | Kind::Xlsx | Kind::Pptx)
}

fn unit_words(kind: Kind) -> (&'static str, &'static str) {
    match kind {
        Kind::Xlsx => ("workbook", "sheets"),
        Kind::Pptx => ("presentation", "slides"),
        _ => ("document", "pages"),
    }
}

/// The moment and seed a workbook's formulas are evaluated with: the product's clock, and a seed
/// derived from the document so one file reads the same way twice.
pub(crate) fn formula_input() -> FormulaInput {
    let now = chrono::Local::now();
    FormulaInput {
        moment: Some(Moment {
            unix_seconds: now.timestamp(),
            zone_offset_minutes: now.offset().local_minus_utc() / 60,
        }),
        seed: None,
    }
}

/// Convert the document at `path` into text and pictures for `request`, writing artifacts into
/// `out_dir`: the bounded entry point, on a blocking thread, under the daemon-wide semaphore.
pub(crate) async fn convert_document_file(
    path: &Path,
    file_name: &str,
    out_dir: &Path,
    request: &Request,
) -> DocOutcome {
    let _permit = DOCUMENT_CONVERSIONS.acquire().await;
    let name = file_name.to_string();
    let path = path.to_path_buf();
    let out_dir = out_dir.to_path_buf();
    let request = *request;
    match tokio::task::spawn_blocking(move || convert_document(&path, &name, &out_dir, &request))
        .await
    {
        Ok(outcome) => outcome,
        Err(e) => {
            tracing::warn!(error = %e, "Document conversion failed");
            DocOutcome::Unreadable {
                reason: unreadable_reason().to_string(),
            }
        }
    }
}

/// Run a whole-file parse off the async executor and under the document bound, so a panic degrades
/// to `None`.
pub(crate) async fn run_document_parse<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let _permit = DOCUMENT_CONVERSIONS.acquire().await;
    tokio::task::spawn_blocking(f).await.ok()
}

#[must_use]
fn convert_document(path: &Path, file_name: &str, out_dir: &Path, request: &Request) -> DocOutcome {
    let kind = match document_engine::reading::detect(path, file_name) {
        Ok(kind) => kind,
        Err(error) => {
            tracing::warn!(path = %path.display(), error = %error, "document: the engine could not classify the file");
            return DocOutcome::Unreadable {
                reason: unreadable_reason().to_string(),
            };
        }
    };
    match kind {
        Kind::Encrypted => {
            return DocOutcome::Unreadable {
                reason: password_reason().to_string(),
            };
        }
        // A container whose directory a decoder failed on: the reading says the file could not be
        // read.
        Kind::Unreadable => {
            return DocOutcome::Unreadable {
                reason: unreadable_reason().to_string(),
            };
        }
        Kind::Unsupported => return DocOutcome::Unsupported,
        _ => {}
    }
    // Word and the pre-OOXML families print no unit a range could select, so the range is the
    // caller's mistake.
    if request.range.is_stated() && !has_units(kind) {
        return DocOutcome::Refused {
            reason: NO_UNIT_REASON.to_string(),
        };
    }
    // A pictures request on a family the engine does not draw is refused before the reading.
    if request.wanted == Wanted::Pictures && !drawable(kind) {
        return DocOutcome::note(legacy_refusal().to_string());
    }
    // A PDF's units are its pages and only the engine's page list states the count; it is a
    // whole-file parse of its own, so it is taken only when the answer turns on it.
    let pages = match kind {
        Kind::Pdf
            if request.range.is_stated()
                || matches!(request.wanted, Wanted::Pictures | Wanted::Both) =>
        {
            match pdf_page_count(path) {
                Ok(pages) => Some(pages),
                Err(reason) => return DocOutcome::Unreadable { reason },
            }
        }
        _ => None,
    };
    // Pictures of a multi-page document must be asked for by page: the whole of a scan is not one
    // answer.
    if let Some(pages) = pages
        && request.wanted == Wanted::Pictures
        && !request.range.is_stated()
        && pages > 1
    {
        return DocOutcome::NeedsRange { units: pages };
    }
    ensure_out_dir(out_dir);
    read_document(path, file_name, out_dir, kind, request, pages)
}

/// How many pages the PDF at `path` holds, or the reason the engine cannot say.
fn pdf_page_count(path: &Path) -> Result<usize, String> {
    match page_count(path) {
        Ok(pages) => Ok(pages),
        Err(RenderError::PasswordProtected) => Err(password_reason().to_string()),
        Err(RenderError::Io) => Err(unreadable_reason().to_string()),
        Err(_) => Err(unparsable_reason().to_string()),
    }
}

#[expect(clippy::too_many_lines)] // one reading's answer, from the engine's to the caller's
fn read_document(
    path: &Path,
    file_name: &str,
    out_dir: &Path,
    kind: Kind,
    request: &Request,
    pages: Option<usize>,
) -> DocOutcome {
    let reading = document_engine::reading::read_with(path, file_name, out_dir, &formula_input());
    let (text, artifacts, read_notes, unshown, all_page_text_lost, page_text) = match reading {
        Reading::Text {
            text,
            images,
            notes,
            unshown,
            all_page_text_lost,
            page_text,
            ..
        } => (text, images, notes, unshown, all_page_text_lost, page_text),
        Reading::Unreadable { reason } => return DocOutcome::Unreadable { reason },
        Reading::Unsupported => return DocOutcome::Unsupported,
    };
    let split = split_text(kind, &text);
    // A PDF's page count is the engine's, and it is the one the answer states: a line of the
    // document that looks like a page header must not invent a page.
    let count = pages.unwrap_or(split.count);
    let split = split.within(count);
    let units = request.range.resolve(count);
    let (subject, noun) = unit_words(kind);
    let mut notes = read_notes;
    // A stated range that selected nothing is the whole answer, except that a PDF's description is
    // not a page.
    let missed = request.range.is_stated() && units.is_empty();
    if missed && kind != Kind::Pdf {
        // Nothing is delivered, so nothing the reading wrote may stay behind.
        discard(&artifacts, out_dir, &[]);
        return DocOutcome::note(nothing_in_range_note(subject, count, noun));
    }
    // `both` with nothing stated is a PDF's own answer: the pages without text are already drawn.
    let wanted = if kind == Kind::Pdf
        && request.wanted == Wanted::Both
        && !request.range.is_stated()
        && count > 1
    {
        Wanted::Default
    } else {
        request.wanted
    };
    // Text was asked for unless the request was pictures only, or its range selected nothing.
    let text_asked = wanted != Wanted::Pictures && !missed;
    // A `both` reading of a family this engine cannot draw says so.
    if wanted == Wanted::Both && !drawable(kind) && text_asked {
        notes.push(legacy_refusal().to_string());
    }
    // The embedded pictures of a package cover the whole document; a PDF's artifacts are numbered
    // by page, so only a stated range narrows them.
    let embedded: Vec<PathBuf> = if matches!(wanted, Wanted::Words | Wanted::Pictures) {
        Vec::new()
    } else {
        artifacts
            .iter()
            .filter(|artifact| {
                kind != Kind::Pdf
                    || !request.range.is_stated()
                    || artifact_page(&artifact.name).is_none_or(|page| units.covers(page))
            })
            .map(|artifact| out_dir.join(&artifact.name))
            .collect()
    };
    if request.range.is_stated() && matches!(kind, Kind::Xlsx | Kind::Pptx) && !embedded.is_empty()
    {
        notes.push(format!(
            "the embedded pictures cover the whole document, not only the selected {noun}"
        ));
    }
    // The names this answer delivers, so a drawn page never takes one: a package's media part keeps
    // its name and the page steps aside.
    let mut taken: HashSet<PathBuf> = embedded
        .iter()
        .filter(|path| {
            kind != Kind::Pdf
                || !path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(is_page_raster)
        })
        .cloned()
        .collect();
    let drawn = if drawable(kind) && matches!(wanted, Wanted::Pictures | Wanted::Both) {
        drawn_pages(
            path, file_name, out_dir, kind, units, &mut taken, &mut notes,
        )
    } else {
        Vec::new()
    };
    // A PDF's page rasters come first, then the pictures those pages embed; a package's own media
    // comes first and its pages after them.
    let mut images = if kind == Kind::Pdf {
        let mut ordered = drawn.clone();
        ordered.extend(embedded.into_iter().filter(|image| !drawn.contains(image)));
        ordered
    } else {
        let mut ordered = embedded;
        ordered.extend(drawn);
        ordered
    };
    let pictures_total = apply_cap(&mut images, request.picture_cap, &mut notes);
    discard(&artifacts, out_dir, &images);
    // A stated range says which units the reading covers, after the pictures it could not deliver.
    if missed {
        notes.push(nothing_in_range_note(subject, count, noun));
    } else if request.range.is_stated() {
        let names = if kind == Kind::Xlsx {
            selected_sheets(&split, units)
        } else {
            Vec::new()
        };
        notes.push(range_note(units, count, noun, &names));
    }
    DocOutcome::Text {
        text: if wanted == Wanted::Pictures {
            String::new()
        } else {
            split.select(units)
        },
        images,
        pictures_total,
        notes,
        unshown,
        all_page_text_lost: if wanted == Wanted::Pictures {
            false
        } else {
            all_page_text_lost
        },
        page_text: wanted != Wanted::Pictures
            && if has_units(kind) {
                unit_text_selected(&split, units)
            } else {
                page_text
            },
        text_asked,
    }
}

/// Draw the pages `units` selects into `out_dir`, under the name a reading gives a page's own
/// raster. A page the renderer could not produce is a note, never a failure.
///
/// A PDF is drawn one call each: the engine's whole-document render holds every page under one byte
/// budget, so a long document would pay for pages the range does not select. Other families have no
/// per-page call and are drawn whole.
fn drawn_pages(
    path: &Path,
    file_name: &str,
    out_dir: &Path,
    kind: Kind,
    units: Units,
    taken: &mut HashSet<PathBuf>,
    notes: &mut Vec<String>,
) -> Vec<PathBuf> {
    if kind == Kind::Pdf {
        return drawn_pdf_pages(path, out_dir, units, taken, notes);
    }
    let rendered =
        document_engine::render::render_with(path, file_name, Faces::system(), &formula_input());
    let (pages, document_notes, unshown) = match rendered {
        Rendered::Pages {
            pages,
            notes,
            unshown,
            ..
        } => (pages, notes, unshown),
        Rendered::Refused(failure) => {
            notes.push(failure.reason);
            return Vec::new();
        }
    };
    notes.extend(document_notes);
    notes.extend(unshown);
    let sheets = sheet_order(&pages);
    let mut images = Vec::new();
    for page in &pages {
        if !selected_page(kind, page, &sheets, units) {
            continue;
        }
        // The engine names a page it could not draw in that page's own `unshown`.
        notes.extend(page.unshown.iter().cloned());
        let Some(picture) = page.picture.as_ref() else {
            continue;
        };
        match write_page_picture(
            out_dir,
            page.number,
            picture.width,
            picture.height,
            &picture.rgba,
            taken,
        ) {
            Some(path) => images.push(path),
            None => notes.push(format!("page {} could not be written", page.number)),
        }
    }
    images
}

fn selected_page(kind: Kind, page: &RenderedPage, sheets: &[String], units: Units) -> bool {
    match kind {
        Kind::Pdf => units.covers(page.number),
        Kind::Pptx => page
            .source
            .as_deref()
            .and_then(slide_of)
            .is_none_or(|slide| units.covers(slide)),
        Kind::Xlsx => page
            .source
            .as_deref()
            .and_then(sheet_of)
            .is_none_or(|name| {
                sheets
                    .iter()
                    .position(|sheet| sheet == name)
                    .is_some_and(|at| units.covers(at + 1))
            }),
        _ => true,
    }
}

/// The order a workbook's sheets are drawn in, from the pages: a page's source names its sheet.
fn sheet_order(pages: &[RenderedPage]) -> Vec<String> {
    let mut sheets: Vec<String> = Vec::new();
    for page in pages {
        if let Some(name) = page.source.as_deref().and_then(sheet_of)
            && !sheets.iter().any(|seen| seen == name)
        {
            sheets.push(name.to_owned());
        }
    }
    sheets
}

fn sheet_of(source: &str) -> Option<&str> {
    let template = vocabulary().marks.get("render_sheet_source");
    let prefix = template
        .split_once('{')
        .map_or(template, |(prefix, _)| prefix);
    let rest = source.strip_prefix(prefix)?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

pub(crate) fn slide_of(source: &str) -> Option<usize> {
    let template = vocabulary().marks.get("render_slide_source");
    let (prefix, suffix) = template.split_once("{n}")?;
    source
        .strip_prefix(prefix)?
        .strip_suffix(suffix)?
        .parse()
        .ok()
}

/// Write one drawn page into `out_dir` as `page_<n>.jpg` — the name a reading gives a page's own
/// raster — and return its path, or `None` when no name is free or the write failed. The name it
/// took is added to `taken`.
fn write_page_picture(
    out_dir: &Path,
    number: usize,
    width: u32,
    height: u32,
    rgba: &[u8],
    taken: &mut HashSet<PathBuf>,
) -> Option<PathBuf> {
    let image = RgbaImage::from_raw(width, height, rgba.to_vec())?;
    let path = page_picture_path(out_dir, number, taken)?;
    let written = std::fs::File::create(&path).is_ok_and(|file| {
        JpegEncoder::new_with_quality(file, vocabulary().reading.raster_jpeg_quality)
            .encode_image(&image)
            .is_ok()
    });
    if !written {
        // A picture the answer does not deliver is not left on disk.
        let _ = std::fs::remove_file(&path);
        return None;
    }
    taken.insert(path.clone());
    Some(path)
}

fn is_page_raster(name: &str) -> bool {
    name.strip_prefix("page_")
        .and_then(|rest| rest.strip_suffix(".jpg"))
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
}

/// The name a drawn page's raster takes, or the first free spelling when a delivered picture holds
/// it: two pictures never share a name.
fn page_picture_path(out_dir: &Path, number: usize, taken: &HashSet<PathBuf>) -> Option<PathBuf> {
    let name = format!("page_{number}.jpg");
    let preferred = out_dir.join(&name);
    if !taken.contains(&preferred) {
        return Some(preferred);
    }
    (2..=crate::util::MAX_NAME_SUFFIXES)
        .map(|suffix| out_dir.join(crate::util::suffixed_name(&name, suffix)))
        .find(|path| !taken.contains(path))
}

/// A PDF's selected pages, each drawn by the engine's per-page call. Each call parses the file
/// again — the price of staying inside [`DOCUMENT_CONVERSIONS`] instead of holding a whole drawn
/// document.
fn drawn_pdf_pages(
    path: &Path,
    out_dir: &Path,
    units: Units,
    taken: &mut HashSet<PathBuf>,
    notes: &mut Vec<String>,
) -> Vec<PathBuf> {
    let reading = vocabulary().reading;
    let mut images = Vec::new();
    for index in units.indices() {
        let page = index + 1;
        let Ok(number) = u32::try_from(page) else {
            notes.push(format!("page {page} could not be drawn"));
            continue;
        };
        match render_page_image(
            path,
            number,
            reading.raster_long_side_px,
            reading.raster_max_scale,
        ) {
            Ok(image) => match write_page_picture(
                out_dir,
                page,
                image.width(),
                image.height(),
                image.as_raw(),
                taken,
            ) {
                Some(path) => images.push(path),
                None => notes.push(format!("page {page} could not be written")),
            },
            Err(_) => notes.push(format!("page {page} could not be drawn")),
        }
    }
    images
}

/// Hold the pictures to `cap`; the rest are what the document holds and this answer could not
/// deliver.
fn apply_cap(images: &mut Vec<PathBuf>, cap: Option<usize>, notes: &mut Vec<String>) -> usize {
    let total = images.len();
    let Some(cap) = cap else {
        return total;
    };
    if total <= cap {
        return total;
    }
    // A picture the answer does not deliver is not left on disk.
    for path in images.drain(cap..) {
        let _ = std::fs::remove_file(path);
    }
    notes.push(left_out_pictures_note(images.len(), total, cap));
    total
}

/// Remove every picture the reading wrote that the answer does not deliver.
fn discard(artifacts: &[ImageArtifact], out_dir: &Path, kept: &[PathBuf]) {
    for artifact in artifacts {
        let path = out_dir.join(&artifact.name);
        if !kept.contains(&path) {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// The page an artifact name states, for a page raster (`page_3.jpg`) and an embedded picture
/// (`page_3_img_0.jpg`).
fn artifact_page(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("page_")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether the text holds a selected unit's own content, not only the blocks about the document
/// itself.
fn unit_text_selected(split: &Split<'_>, units: Units) -> bool {
    split
        .blocks
        .iter()
        .any(|block| block.unit.is_some_and(|unit| units.covers(unit)))
}

/// Create `out_dir` when missing. A failure is logged here and surfaces as an artifact-write one.
fn ensure_out_dir(out_dir: &Path) {
    if let Err(e) = std::fs::create_dir_all(out_dir) {
        tracing::warn!(path = %out_dir.display(), error = %e, "document: failed to create extraction output dir");
    }
}

enum Header {
    /// A block of the unit the line numbers: a page, a slide, or a slide's notes and comments.
    Numbered(usize),
    /// A sheet's block; a workbook's units are numbered in the order its reading prints them.
    Sheet,
    /// A block about the document itself, which every range keeps.
    Kept,
}

/// One block: the header line that opens it, the lines under it, and its unit (`None` = about the
/// document).
struct Block<'a> {
    unit: Option<usize>,
    lines: Vec<&'a str>,
}

impl Block<'_> {
    /// The block as printed: its lines without the separating blank line, which the join states.
    fn text(&self) -> String {
        let mut lines = self.lines.as_slice();
        while let Some((last, rest)) = lines.split_last() {
            if !last.trim().is_empty() {
                break;
            }
            lines = rest;
        }
        lines.join("\n")
    }
}

struct Split<'a> {
    blocks: Vec<Block<'a>>,
    count: usize,
}

impl Split<'_> {
    /// The text a range selects: every document-level block, and the unit blocks the range covers.
    fn select(&self, units: Units) -> String {
        self.blocks
            .iter()
            .filter(|block| block.unit.is_none_or(|unit| units.covers(unit)))
            .map(Block::text)
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// The same split held to the document's units: text under a header-looking line of a page
    /// folds into that page rather than opening a page the document lacks.
    fn within(mut self, count: usize) -> Self {
        if count >= 1 && count < self.count {
            for block in &mut self.blocks {
                if let Some(unit) = block.unit.as_mut()
                    && *unit > count
                {
                    *unit = count;
                }
            }
            self.count = count;
        }
        self
    }
}

/// Take a reading's text apart at the headers its family prints: one block per unit and per
/// document-level block.
fn split_text(kind: Kind, text: &str) -> Split<'_> {
    let mut blocks: Vec<Block<'_>> = Vec::new();
    let mut open: Option<Block<'_>> = None;
    let mut sheets = 0usize;
    for line in text.lines() {
        if let Some(header) = header_of(kind, line) {
            blocks.extend(open.take());
            let unit = match header {
                Header::Numbered(unit) => Some(unit),
                Header::Sheet => {
                    sheets += 1;
                    Some(sheets)
                }
                Header::Kept => None,
            };
            open = Some(Block {
                unit,
                lines: vec![line],
            });
            continue;
        }
        open.get_or_insert_with(|| Block {
            unit: None,
            lines: Vec::new(),
        })
        .lines
        .push(line);
    }
    blocks.extend(open);
    Split {
        count: blocks
            .iter()
            .filter_map(|block| block.unit)
            .max()
            .unwrap_or_default(),
        blocks,
    }
}

/// What a line opens, if it is a header of `kind`'s family or a block about the document itself.
fn header_of(kind: Kind, line: &str) -> Option<Header> {
    match kind {
        Kind::Pdf => {
            numbered_header(line, vocabulary().marks.get("block_page")).map(Header::Numbered)
        }
        Kind::Pptx => slide_number(line).map(Header::Numbered),
        Kind::Xlsx => sheet_header(line).then_some(Header::Sheet),
        _ => None,
    }
    .or_else(|| document_header(line))
}

/// The number a line states through `template` (`Slide {n}:`): its text must surround a plain
/// number.
fn numbered_header(line: &str, template: &str) -> Option<usize> {
    let (prefix, suffix) = template.split_once("{n}")?;
    line.strip_prefix(prefix)?
        .strip_suffix(suffix)?
        .parse()
        .ok()
}

/// The slide a line opens: `Slide 3:`, a hidden or text-free slide's marked spellings, and its
/// notes.
fn slide_number(line: &str) -> Option<usize> {
    let labels = ppt_slide_labels();
    let marks = ppt_marks();
    // A mark sits on the header line itself, and a hidden slide that holds nothing carries both.
    let mut line = line;
    while let Some(stripped) = [marks.hidden_slide.as_str(), marks.no_text.as_str()]
        .iter()
        .find_map(|mark| line.strip_suffix(&format!(" {mark}")))
    {
        line = stripped;
    }
    [&labels.slide, &labels.notes, &labels.comments]
        .into_iter()
        .find_map(|template| numbered_header(line, template))
}

/// Whether a line opens a sheet's block: `Sheet "Totals":`, or a hidden or valueless sheet's
/// spelling.
fn sheet_header(line: &str) -> bool {
    let marks = &vocabulary().marks;
    ["xlsx_sheet", "xlsx_sheet_hidden", "xlsx_sheet_very_hidden"]
        .iter()
        .filter_map(|key| {
            marks
                .get(key)
                .split_once("{name}")
                .map(|(prefix, _)| prefix)
        })
        .any(|prefix| line.starts_with(prefix))
}

/// The names of the sheets a range selects, in the workbook's own order.
fn selected_sheets(split: &Split<'_>, units: Units) -> Vec<String> {
    split
        .blocks
        .iter()
        .filter(|block| block.unit.is_some_and(|unit| units.covers(unit)))
        .filter_map(|block| block.lines.first().and_then(|header| sheet_name(header)))
        .map(str::to_owned)
        .collect()
}

fn sheet_name(header: &str) -> Option<&str> {
    let start = header.find('"')? + 1;
    let end = header.rfind('"')?;
    (end > start).then(|| &header[start..end])
}

/// What a document-level header opens, if the line is one: the blocks about the document itself,
/// which every range keeps.
fn document_header(line: &str) -> Option<Header> {
    const KEPT: [&str; 5] = [
        "block_description",
        "block_annotations",
        "block_form_fields",
        "block_defined_names",
        "pptx_layouts_header",
    ];
    let marks = &vocabulary().marks;
    KEPT.iter()
        .any(|key| line == marks.get(key))
        .then_some(Header::Kept)
}

/// One PDF page as the pixels of its picture: its visible area on white, scaled so the long side is
/// at most `long_side` and never blown up past `max_scale`.
pub(crate) fn render_page_image(
    path: &Path,
    page: u32,
    long_side: u32,
    max_scale: f32,
) -> Result<RgbaImage, RenderError> {
    let picture = document_engine::reading::render_page(path, page, long_side, max_scale)?;
    RgbaImage::from_raw(picture.width, picture.height, picture.rgba).ok_or(RenderError::NoPixels)
}

/// A PDF's page count from the engine's page list — where a caller that must name a page learns it.
pub(crate) fn page_count(path: &Path) -> Result<usize, RenderError> {
    match document_engine::reading::render_page(path, u32::MAX, 1, 1.0) {
        Err(RenderError::NoSuchPage { pages }) => Ok(pages),
        Err(other) => Err(other),
        // A page `u32::MAX` the engine produced is a document this seam cannot count; refusing is
        // honest.
        Ok(_) => Err(RenderError::Internal),
    }
}

pub(crate) fn pdf_date_format() -> &'static str {
    vocabulary().rules["pdf_date_format"]
        .as_str()
        .expect("the engine's vocabulary states the pdf_date_format a metadata date accepts")
}

/// Builders shared by this module's tests, the read tool's and the attachment tests, so every side
/// converts the same fixtures.
#[cfg(test)]
pub(crate) mod test_fixtures {
    /// A Word package's body: two paragraphs and nothing else.
    pub(crate) const DOCX_BODY: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>First paragraph</w:t></w:r></w:p><w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p></w:body></w:document>"#;

    pub(crate) fn zip_fixture(entries: &[(&str, &[u8])]) -> Vec<u8> {
        crate::util::test::zip_bytes(entries)
    }

    pub(crate) fn assemble_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
        assemble_pdf_with_trailer(objects, "")
    }

    /// [`assemble_pdf`] with `trailer_extra` in the trailer — the one hook a fixture has for
    /// `/Info`, which lives there rather than in the catalog.
    pub(crate) fn assemble_pdf_with_trailer(objects: &[Vec<u8>], trailer_extra: &str) -> Vec<u8> {
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (index, object) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
            pdf.extend_from_slice(object);
            pdf.extend_from_slice(b"\nendobj\n");
        }
        let start_xref = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        pdf.extend_from_slice(b"0000000000 65535 f \n");
        for offset in offsets {
            pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R{trailer_extra} >>\nstartxref\n{start_xref}\n\
                 %%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        pdf
    }

    /// A multi-page PDF: one font, and for every entry a page dictionary carrying `entries` plus
    /// its own content stream.
    pub(crate) fn multi_page_pdf(pages: &[(&str, &[u8])]) -> Vec<u8> {
        let kids: Vec<String> = (0..pages.len())
            .map(|slot| format!("{} 0 R", 4 + 2 * slot))
            .collect();
        let mut objects: Vec<Vec<u8>> = vec![
            b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
            format!(
                "<< /Type /Pages /Kids [{}] /Count {} >>",
                kids.join(" "),
                pages.len()
            )
            .into_bytes(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ];
        for (slot, (entries, content)) in pages.iter().enumerate() {
            objects.push(
                format!(
                    "<< /Type /Page /Parent 2 0 R {entries} /Resources \
                     << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                    5 + 2 * slot
                )
                .into_bytes(),
            );
            objects.push(
                format!(
                    "<< /Length {} >>\nstream\n{}\nendstream",
                    content.len(),
                    String::from_utf8_lossy(content)
                )
                .into_bytes(),
            );
        }
        assemble_pdf(&objects)
    }

    pub(crate) const SMALL_PAGE: &str = "/MediaBox [0 0 122 158]";

    /// [`SMALL_PAGE`] for a page the text reader must fail on: no `/MediaBox` is what makes it
    /// fail.
    pub(crate) const SMALL_PAGE_WITHOUT_MEDIA_BOX: &str = "/CropBox [0 0 122 158]";

    /// One page's text that ends where the reader gives up: it fails on an operand it cannot show.
    pub(crate) const PAGE_THAT_FAILS_MIDWAY: &[u8] =
        b"BT /F1 24 Tf 12 100 Td (Kept page text long enough) Tj ET BT /F1 24 Tf 12 40 Td 42 Tj ET";

    /// A two-page PDF whose every page yields text and then fails part-way: no text is lost.
    pub(crate) fn pdf_with_all_pages_failing_midway() -> Vec<u8> {
        let page = (SMALL_PAGE, PAGE_THAT_FAILS_MIDWAY);
        multi_page_pdf(&[page, page])
    }

    // The legacy fixtures are CFB containers built in code, so no binary file is committed. The
    // root entry declares no stream, so every stream reads from regular sectors.

    const END_OF_CHAIN: u32 = 0xFFFF_FFFE;
    const FAT_SECT: u32 = 0xFFFF_FFFD;
    const FREE_SECT: u32 = 0xFFFF_FFFF;
    const NO_ENTRY: u32 = 0xFFFF_FFFF;

    /// Assemble a minimal v3 CFB from root-level streams, chained through the FAT; directory count
    /// 0, one FAT sector.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the hand-built fixtures' stream offsets and counts fit the CFB fields by construction"
    )]
    pub(crate) fn cfb(streams: &[(&str, &[u8])]) -> Vec<u8> {
        let dir_sectors = (streams.len() + 1).div_ceil(4) as u32;
        let fat_sector = dir_sectors;
        let mut starts = Vec::new();
        let mut runs = Vec::new();
        let mut next = fat_sector + 1;
        for (_, data) in streams {
            let sectors = data.len().div_ceil(512).max(1) as u32;
            starts.push(next);
            runs.push(sectors);
            next += sectors;
        }
        let total_sectors = next as usize;
        assert!(total_sectors <= 128, "one FAT sector covers 128 sectors");

        let mut file = vec![0u8; 512 * (1 + total_sectors)];
        file[0..8].copy_from_slice(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]);
        file[0x18..0x1A].copy_from_slice(&0x003Eu16.to_le_bytes());
        file[0x1A..0x1C].copy_from_slice(&3u16.to_le_bytes());
        file[0x1C..0x1E].copy_from_slice(&0xFFFEu16.to_le_bytes());
        file[0x1E..0x20].copy_from_slice(&9u16.to_le_bytes());
        file[0x20..0x22].copy_from_slice(&6u16.to_le_bytes());
        file[0x2C..0x30].copy_from_slice(&1u32.to_le_bytes()); // one FAT sector
        file[0x30..0x34].copy_from_slice(&0u32.to_le_bytes()); // directory at sector 0
        file[0x38..0x3C].copy_from_slice(&4096u32.to_le_bytes());
        file[0x3C..0x40].copy_from_slice(&END_OF_CHAIN.to_le_bytes());
        file[0x44..0x48].copy_from_slice(&END_OF_CHAIN.to_le_bytes());
        file[0x4C..0x50].copy_from_slice(&fat_sector.to_le_bytes()); // DIFAT[0] = FAT sector
        for i in 1..109 {
            let off = 0x4C + i * 4;
            file[off..off + 4].copy_from_slice(&FREE_SECT.to_le_bytes());
        }

        let dir = 512;
        let root_child = if streams.is_empty() { NO_ENTRY } else { 1 };
        write_entry(
            &mut file[dir..dir + 128],
            "Root Entry",
            5,
            root_child,
            END_OF_CHAIN,
            0,
        );
        for (index, (name, data)) in streams.iter().enumerate() {
            let right = if index + 1 < streams.len() {
                (index as u32) + 2
            } else {
                NO_ENTRY
            };
            let at = dir + (index + 1) * 128;
            write_entry(
                &mut file[at..at + 128],
                name,
                2,
                NO_ENTRY,
                starts[index],
                data.len() as u32,
            );
            file[at + 0x48..at + 0x4C].copy_from_slice(&right.to_le_bytes());
            let offset = 512 * (starts[index] as usize + 1);
            file[offset..offset + data.len()].copy_from_slice(data);
        }

        let fat = 512 * (fat_sector as usize + 1);
        let mut entries = vec![FREE_SECT; 128];
        for k in 0..dir_sectors {
            entries[k as usize] = if k + 1 == dir_sectors {
                END_OF_CHAIN
            } else {
                k + 1
            };
        }
        entries[fat_sector as usize] = FAT_SECT;
        for (index, &start) in starts.iter().enumerate() {
            for k in 0..runs[index] {
                entries[(start + k) as usize] = if k + 1 == runs[index] {
                    END_OF_CHAIN
                } else {
                    start + k + 1
                };
            }
        }
        for (index, value) in entries.iter().enumerate() {
            file[fat + index * 4..fat + index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        file
    }

    #[expect(clippy::cast_possible_truncation)]
    fn write_entry(buf: &mut [u8], name: &str, kind: u8, child: u32, start: u32, size: u32) {
        for (i, unit) in name.encode_utf16().enumerate() {
            buf[i * 2..i * 2 + 2].copy_from_slice(&unit.to_le_bytes());
        }
        let name_size = ((name.encode_utf16().count() + 1) * 2) as u16;
        buf[0x40..0x42].copy_from_slice(&name_size.to_le_bytes());
        buf[0x42] = kind;
        buf[0x43] = 1;
        buf[0x44..0x48].copy_from_slice(&NO_ENTRY.to_le_bytes());
        buf[0x48..0x4C].copy_from_slice(&NO_ENTRY.to_le_bytes());
        buf[0x4C..0x50].copy_from_slice(&child.to_le_bytes());
        buf[0x74..0x78].copy_from_slice(&start.to_le_bytes());
        buf[0x78..0x7C].copy_from_slice(&size.to_le_bytes());
    }

    const DOC_TEXT_FC: u32 = 0x400;

    fn doc_fib(ccp: &[u32; 8], fc_clx: u32, lcb_clx: u32, encrypted: bool) -> Vec<u8> {
        let mut fib = vec![0u8; 1024];
        fib[0..2].copy_from_slice(&0xA5ECu16.to_le_bytes());
        fib[2..4].copy_from_slice(&0x00C1u16.to_le_bytes());
        let flags = (1u16 << 9) | (u16::from(encrypted) << 8);
        fib[0x0A..0x0C].copy_from_slice(&flags.to_le_bytes());
        for (index, length) in ccp.iter().enumerate() {
            let at = 0x4C + index * 4;
            fib[at..at + 4].copy_from_slice(&length.to_le_bytes());
        }
        fib[0x01A2..0x01A6].copy_from_slice(&fc_clx.to_le_bytes());
        fib[0x01A6..0x01AA].copy_from_slice(&lcb_clx.to_le_bytes());
        fib
    }

    /// A CLX whose Pcdt holds one Unicode piece per `(fc, char_count)` in order, the CP ranges
    /// running consecutively from 0.
    #[expect(clippy::cast_possible_truncation)]
    fn doc_clx(pieces: &[(u32, u32)]) -> Vec<u8> {
        let mut cps = Vec::new();
        let mut pcds = Vec::new();
        let mut cp = 0u32;
        for (fc, char_count) in pieces {
            cps.extend_from_slice(&cp.to_le_bytes());
            pcds.extend_from_slice(&0u16.to_le_bytes()); // PCD unused
            pcds.extend_from_slice(&fc.to_le_bytes()); // Unicode: fc used directly
            pcds.extend_from_slice(&0u16.to_le_bytes()); // prm
            cp += char_count;
        }
        cps.extend_from_slice(&cp.to_le_bytes());
        cps.extend_from_slice(&pcds);
        let mut clx = vec![0x02u8]; // Pcdt
        clx.extend_from_slice(&(cps.len() as u32).to_le_bytes());
        clx.extend_from_slice(&cps);
        clx
    }

    /// A `.doc` whose main text is `body`, encrypted or not: the `(WordDocument, 1Table)` streams
    /// of a Word 97 file with one Unicode piece at [`DOC_TEXT_FC`].
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the fixture's piece offsets fit the FIB's 32-bit fields by construction"
    )]
    pub(crate) fn doc_fixture(body: &str, encrypted: bool) -> Vec<u8> {
        let mut word = vec![0u8; DOC_TEXT_FC as usize];
        let mut ccp = [0u32; 8];
        let body_len = body.encode_utf16().count() as u32;
        word.extend(body.encode_utf16().flat_map(u16::to_le_bytes));
        ccp[0] = body_len;
        let clx = doc_clx(&[(DOC_TEXT_FC, body_len)]);
        word[..1024].copy_from_slice(&doc_fib(&ccp, 0, clx.len() as u32, encrypted));
        cfb(&[("WordDocument", &word), ("1Table", &clx)])
    }
}

#[cfg(test)]
mod tests {
    use super::test_fixtures::*;
    use super::*;

    fn converted(name: &str, bytes: &[u8], request: &Request) -> (DocOutcome, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write the fixture");
        let outcome = convert_document(&path, name, dir.path(), request);
        (outcome, dir)
    }

    #[test]
    fn a_workbook_range_keeps_its_defined_names() {
        let text = "Sheet \"Totals\":\n  A1: 1\n\nSheet \"Notes\":\n  A1: 2\n\nDefined names:\n  Rate: Totals!$A$1";
        let split = split_text(Kind::Xlsx, text);
        assert_eq!(split.count, 2);
        assert_eq!(
            split.select(Units { first: 1, len: 1 }),
            "Sheet \"Notes\":\n  A1: 2\n\nDefined names:\n  Rate: Totals!$A$1"
        );
        assert_eq!(
            selected_sheets(&split, Units { first: 1, len: 1 }),
            vec!["Notes".to_string()]
        );
    }

    /// A Word document has no unit a range could select, so a stated range is the caller's mistake.
    #[test]
    fn a_word_document_refuses_a_range_and_is_drawn_for_pictures() {
        let (outcome, _dir) = converted(
            "report.docx",
            &zip_fixture(&[("word/document.xml", DOCX_BODY)]),
            &Request {
                range: UnitRange {
                    start: Some(1),
                    limit: None,
                },
                ..Request::default()
            },
        );
        assert!(
            matches!(outcome, DocOutcome::Refused { ref reason } if reason == NO_UNIT_REASON),
            "a range over a Word document is refused: {outcome:?}"
        );

        let (outcome, dir) = converted(
            "report.docx",
            &zip_fixture(&[("word/document.xml", DOCX_BODY)]),
            &Request {
                wanted: Wanted::Pictures,
                ..Request::default()
            },
        );
        let DocOutcome::Text {
            text,
            images,
            page_text,
            text_asked,
            ..
        } = outcome
        else {
            panic!("a pictures reading is a text outcome");
        };
        assert_eq!(text, "", "a pictures reading returns no text");
        assert!(!page_text && !text_asked);
        assert_eq!(
            images,
            vec![dir.path().join("page_1.jpg")],
            "a Word document's page is drawn as a picture"
        );
        assert!(images[0].is_file(), "the picture is on disk");
    }

    /// A package's picture and the page it is drawn on never share a name, so neither overwrites
    /// the other.
    #[test]
    fn a_packages_picture_and_a_drawn_page_never_share_a_name() {
        let picture = {
            let image = image::RgbImage::from_pixel(4, 4, image::Rgb([10, 20, 30]));
            let mut out = Vec::new();
            JpegEncoder::new_with_quality(&mut out, 80)
                .encode_image(&image)
                .expect("test JPEG must encode");
            out
        };
        let package = zip_fixture(&[
            ("word/document.xml", DOCX_BODY),
            ("word/media/page_1.jpg", picture.as_slice()),
        ]);
        let (outcome, dir) = converted(
            "report.docx",
            &package,
            &Request {
                wanted: Wanted::Both,
                ..Request::default()
            },
        );
        let DocOutcome::Text { images, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(
            images,
            vec![
                dir.path().join("page_1.jpg"),
                dir.path().join("page_1_2.jpg")
            ],
            "the package's picture keeps its name and the page takes the next free one"
        );
        assert_eq!(
            std::fs::read(&images[0]).expect("the package's picture"),
            picture,
            "the package's picture is delivered unoverwritten"
        );

        // A pictures-only reading delivers none of the package's media, so the page takes the plain
        // name.
        let (outcome, dir) = converted(
            "report.docx",
            &package,
            &Request {
                wanted: Wanted::Pictures,
                ..Request::default()
            },
        );
        let DocOutcome::Text { images, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(images, vec![dir.path().join("page_1.jpg")]);
    }

    /// A PDF's page count is the engine's, never the blocks its text opens: a header-looking line
    /// invents no page.
    #[test]
    fn a_line_of_a_pdfs_text_that_looks_like_a_page_header_invents_no_page() {
        let bytes = multi_page_pdf(&[
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (First page text long enough) Tj ET",
            ),
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Page 7:) Tj ET BT /F1 24 Tf 12 60 Td (Second page \
                  text) Tj ET",
            ),
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Third page text long enough) Tj ET",
            ),
        ]);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("report.pdf");
        std::fs::write(&path, &bytes).expect("write the fixture");
        // The page's own line stands where a page header stands, so the text opens a block for a
        // page that does not exist.
        let Reading::Text { text, .. } =
            document_engine::reading::read_with(&path, "report.pdf", dir.path(), &formula_input())
        else {
            panic!("the fixture reads");
        };
        assert!(
            text.lines().any(|line| line == "Page 7:"),
            "the page's own line is printed at column 0: {text}"
        );
        let outcome = convert_document(&path, "report.pdf", dir.path(), &Request::default());
        let DocOutcome::Text { text, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert!(
            text.contains("Second page text"),
            "the text under the page's own header-like line is still read: {text}"
        );

        let outcome = convert_document(
            &path,
            "report.pdf",
            dir.path(),
            &Request {
                range: UnitRange {
                    start: Some(1),
                    limit: Some(2),
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text { notes, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(
            notes,
            ["pages 1-2 of 3"],
            "the document has three pages, whatever its text prints"
        );

        let outcome = convert_document(
            &path,
            "report.pdf",
            dir.path(),
            &Request {
                range: UnitRange {
                    start: Some(4),
                    limit: None,
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text { notes, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(
            notes,
            ["nothing in the range: this document has 3 pages"],
            "a page past the end is refused with the document's own count"
        );
    }

    /// A pictures reading of a multi-page PDF must name its pages; a stated range draws exactly the
    /// pages it selects.
    #[test]
    fn a_ranged_pdf_reading_keeps_only_the_selected_pages() {
        let bytes = multi_page_pdf(&[
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Page one text long enough) Tj ET",
            ),
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Page two text long enough) Tj ET",
            ),
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Page three text long enough) Tj ET",
            ),
        ]);
        let (outcome, _dir) = converted(
            "report.pdf",
            &bytes,
            &Request {
                wanted: Wanted::Pictures,
                ..Request::default()
            },
        );
        assert!(
            matches!(outcome, DocOutcome::NeedsRange { units: 3 }),
            "a three-page scan must be asked for by page: {outcome:?}"
        );

        let (outcome, dir) = converted(
            "report.pdf",
            &bytes,
            &Request {
                wanted: Wanted::Pictures,
                range: UnitRange {
                    start: Some(2),
                    limit: Some(2),
                },
                picture_cap: Some(1),
            },
        );
        let DocOutcome::Text {
            text,
            images,
            pictures_total,
            notes,
            page_text,
            ..
        } = outcome
        else {
            panic!("a pictures reading is a text outcome");
        };
        assert_eq!(text, "", "a pictures reading returns no text");
        assert!(!page_text);
        assert_eq!(
            images,
            vec![dir.path().join("page_2.jpg")],
            "only the first page the cap allows is delivered"
        );
        assert_eq!(pictures_total, 2, "the range selected two pages");
        assert_eq!(
            notes,
            [
                "1 of 2 pictures delivered; the 1-picture limit left the rest out",
                "pages 2-3 of 3"
            ]
        );
        assert!(
            !dir.path().join("page_3.jpg").exists(),
            "a picture the cap held back is not left on disk"
        );
    }

    /// A hidden, empty slide keeps its number: the count is the deck's own and its line opens its
    /// own block.
    #[test]
    fn a_hidden_slide_with_no_text_keeps_its_number() {
        let slide = |show: &str, body: &str| {
            format!(
                r#"<p:sld {show}xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>"#
            )
            .into_bytes()
        };
        let paragraph = "<p:sp><p:txBody><a:p><a:r><a:t>Hidden</a:t></a:r></a:p></p:txBody></p:sp>";
        let bytes = zip_fixture(&[
            (
                "ppt/presentation.xml",
                br#"<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId r:id="rId1"/><p:sldId r:id="rId2"/><p:sldId r:id="rId3"/></p:sldIdLst></p:presentation>"#,
            ),
            (
                "ppt/_rels/presentation.xml.rels",
                br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="slides/slide1.xml"/><Relationship Id="rId2" Target="slides/slide2.xml"/><Relationship Id="rId3" Target="slides/slide3.xml"/></Relationships>"#,
            ),
            ("ppt/slides/slide1.xml", slide(r#"show="0" "#, paragraph).as_slice()),
            ("ppt/slides/slide2.xml", slide("", paragraph).as_slice()),
            ("ppt/slides/slide3.xml", slide(r#"show="0" "#, "").as_slice()),
        ]);

        let (outcome, _dir) = converted("deck.pptx", &bytes, &Request::default());
        let DocOutcome::Text { text, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert!(
            text.contains("Slide 3: (hidden slide) (no text)"),
            "the marked header opens its own block: {text}"
        );
        assert_eq!(
            split_text(Kind::Pptx, &text).count,
            3,
            "a hidden slide that holds nothing is still a slide: {text}"
        );

        let (outcome, _dir) = converted(
            "deck.pptx",
            &bytes,
            &Request {
                range: UnitRange {
                    start: Some(3),
                    limit: Some(1),
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text { text, notes, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert!(text.contains("Slide 3: (hidden slide) (no text)"), "{text}");
        assert_eq!(notes, ["slide 3 of 3"]);

        let (outcome, _dir) = converted(
            "deck.pptx",
            &bytes,
            &Request {
                range: UnitRange {
                    start: Some(9),
                    limit: None,
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text { notes, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(
            notes,
            ["nothing in the range: this presentation has 3 slides"],
            "a miss names the count the hidden slide is part of"
        );
    }

    /// A range that selects nothing delivers nothing, so the pictures the reading wrote are
    /// removed.
    #[test]
    fn a_range_miss_leaves_no_picture_behind() {
        let picture = crate::util::test::solid_png(4, 4);
        let bytes = zip_fixture(&[
            (
                "xl/workbook.xml",
                br#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Totals" sheetId="1" r:id="rId1"/></sheets></workbook>"#,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>"#,
            ),
            (
                "xl/worksheets/sheet1.xml",
                br#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Only sheet</t></is></c></row></sheetData></worksheet>"#,
            ),
            ("xl/media/picture.png", picture.as_slice()),
        ]);

        let (outcome, _dir) = converted("ledger.xlsx", &bytes, &Request::default());
        let DocOutcome::Text { images, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert!(
            images.iter().any(|image| image.ends_with("picture.png")),
            "the fixture's own picture is delivered by a reading that covers it: {images:?}"
        );

        let (outcome, dir) = converted(
            "ledger.xlsx",
            &bytes,
            &Request {
                range: UnitRange {
                    start: Some(9),
                    limit: None,
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text { images, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert!(images.is_empty());
        assert_eq!(
            std::fs::read_dir(dir.path())
                .expect("the artifact directory")
                .count(),
            1,
            "a miss leaves nothing but the document itself"
        );
    }
}
