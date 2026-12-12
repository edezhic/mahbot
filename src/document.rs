//! Document reading: what a file is, and the text and pictures a reading of it yields, in the words
//! the product's own answer prints.
//!
//! The reading itself is the document engine's ([`document_engine::reading`]); this module is the
//! product's adapter over it and owns everything the engine leaves to its caller: what to return
//! ([`Wanted`]), the range in the document's own unit ([`UnitRange`]), how many pictures a
//! conversation can take ([`MAX_READ_PICTURES`]), every sentence printed around an answer
//! ([`range_note`] and its kin), and the head-only gate that decides whether a file is converted at
//! all ([`needs_extraction`]). [`convert_document_file`] is the bounded async entry point every
//! caller goes through: the inbound attachment flow ([`crate::channels::enrichment`]), the read tool
//! and the `mahbot read` command line.
//!
//! # The engine reads a document whole; the product selects
//!
//! A reading answers with one text: its unit blocks under the header the family prints — `Page 1:`,
//! `Sheet "Totals":`, `Slide 1:` — with the blocks about the document itself beside them (a PDF's
//! `Description:`, a workbook's `Defined names:`). [`split_text`] takes that text apart at those
//! headers and numbers its units; the request's range then selects which of them the answer keeps,
//! and [`range_note`] states which it did.
//!
//! A `pictures` reading draws the units the range selects, and a `both` reading adds them to the
//! document's own pictures — a Word document's pages, a workbook's sheets and a deck's slides
//! included, so the six-picture limit and the delivery that applies it serve every family alike. An
//! unstated reading returns the document's own answer and draws no page, because a document with
//! text is not a document of pictures.
//!
//! # Invariants
//!
//! - **Synchronous and CPU-bound.** The only I/O is reading the document and writing — or removing —
//!   the artifacts beside it; scheduling and how many readings or producing calls run at once are
//!   this module's one global ([`DOCUMENT_CONVERSIONS`]). Every one runs on a blocking thread, so a
//!   slow rasterization never stalls an async task.
//! - **No panics of its own**, for any input including empty or truncated bytes: the engine
//!   contains its own, and every fallible step here degrades to a skipped artifact, a note, or
//!   [`DocOutcome::Unreadable`].
//! - **Content-first detection.** The engine's classifier decides what a file is, and the name
//!   decides only what the content cannot, so a renamed file is read for what it is. The gate that
//!   decides whether a file is converted at all has only its head to read, so it asks the magic and
//!   then the name ([`needs_extraction`]).
//! - **`out_dir` is created on demand** and is the only place artifacts are written. No artifact
//!   name carries a path a file supplies.
//! - **A picture the answer does not deliver is not left on disk**: a words-only reading keeps none,
//!   and a range or a cap keeps only what it delivers.
//!
//! Not the place to produce or edit a document (the `document` tool's own half) or to decide what a
//! tool's arguments mean. The producing and rendering halves borrow this module's shared pieces:
//! [`render_page_image`] and [`page_count`] for a PDF page, [`slide_of`] for a deck page's own
//! number, [`pdf_date_format`] for the spelling a metadata date accepts, and [`formula_input`] for
//! the moment a workbook's formulas are computed under.

use document_engine::reading::{ImageArtifact, Kind, Reading, RenderError};
use document_engine::render::{Faces, Rendered, RenderedPage};
use document_engine::vocabulary::{Family, ppt_marks, ppt_slide_labels, vocabulary};
use document_engine::{FormulaInput, Moment};
use image::RgbaImage;
use image::codecs::jpeg::JpegEncoder;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Maximum extracted-text length (Unicode chars) inlined into the message.
pub(crate) const INLINE_TEXT_MAX_CHARS: usize = 5000;

pub(crate) const PDF_MAGIC: &[u8] = b"%PDF-";
/// Magic bytes of a ZIP local file header — OOXML packages and plain archives alike.
const ZIP_MAGIC: &[u8] = b"PK\x03\x04";
/// CFB/OLE container magic — what a legacy `.doc`/`.xls`/`.ppt` and a genuinely
/// encrypted OOXML package are both wrapped in.
pub(crate) const CFB_MAGIC: &[u8] = &[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

/// Bound on concurrent heavy document work — a reading, the parse a container's bytes need to name
/// their family, and a producing call: each holds a whole document, and a burst would otherwise
/// multiply peak memory.
pub(crate) static DOCUMENT_CONVERSIONS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(2);

// The inbound attachment path and the read tool each wrap these bodies in their own
// `[<source>: ...]` prefix (a file name and a path respectively), so the sentence a model
// reads for the same situation cannot drift between them.

/// Most pictures one read attaches to the conversation. Every attached picture stays in it
/// and is sent again on later turns, so a many-page scan must not flood it; the reading
/// reports the pictures it left out. The command line writes files to a folder rather than
/// pictures into a conversation and is not bound by this.
pub(crate) const MAX_READ_PICTURES: usize = 6;

/// Body of the note shown when a reading produced no page text but delivered images of it —
/// true only when it delivered all of them, never when [`MAX_READ_PICTURES`] left some out.
pub(crate) const NO_TEXT_LAYER_NOTE: &str =
    "no text could be extracted — the content was provided as images";

/// Body of the note shown when a reading produced no page text and no image: the text it
/// did return is only the document's own description or form list.
pub(crate) const NO_TEXT_NOTE: &str = "no text could be extracted";

/// The no-text sentence for a reading whose pictures were — or were not — all delivered:
/// [`NO_TEXT_LAYER_NOTE`] is a completeness claim [`MAX_READ_PICTURES`] can falsify.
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

/// Body of the note reporting the pictures a reading's cap left out: how many of the document's
/// own pictures it delivered, and that the `cap`-picture limit held the rest back. `total` counts
/// only pictures the reading could produce, so a page it could not draw is never claimed as one.
/// Deliberately not the wording of a reading's `unshown` report, whose lines are content the
/// reading itself could not show.
#[must_use]
pub(crate) fn left_out_pictures_note(delivered: usize, total: usize, cap: usize) -> String {
    format!("{delivered} of {total} pictures delivered; the {cap}-picture limit left the rest out")
}

/// Body of the note pointing at the file `path` holding extracted text too long to inline.
#[must_use]
pub(crate) fn spilled_text_note(chars: usize, path: &Path) -> String {
    format!(
        "the extracted text is too long to inline ({chars} characters); the full text was saved to {} — read that file.",
        path.display()
    )
}

/// Body of the note a stated range that selects nothing gets: the document's own count of its
/// unit — `this workbook has 2 sheets` — so the caller can name a range inside it.
#[must_use]
pub(crate) fn nothing_in_range_note(subject: &str, count: usize, noun: &str) -> String {
    format!(
        "nothing in the range: this {subject} has {count} {}",
        count_noun(noun, count)
    )
}

/// Body of the note a stated range earns when it selected something: which of the document's own
/// units the reading covers, and — for a workbook — their names, since a sheet is the one unit the
/// reader prints under a name.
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

/// Reason given a stated range on a document whose kind prints no unit a range could select.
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

/// The reason it gives an encrypted document.
fn password_reason() -> &'static str {
    vocabulary().marks.get("reason_password_protected")
}

/// The reason the engine states for a document it reads but does not draw: the legacy binary
/// formats, whose pages its renderer declines.
fn legacy_refusal() -> &'static str {
    vocabulary().marks.get("render_legacy")
}

/// What a reading was asked to return.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Wanted {
    /// The kind's own default answer.
    #[default]
    Default,
    /// Text only.
    Words,
    /// Pictures only.
    Pictures,
    /// Text and pictures.
    Both,
}

/// A reading's range in the document's own unit — a 1-based first unit and how many. Neither
/// stated is the whole document.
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

    /// The units `count` offer that this range selects. A `0` start is the first unit, and a
    /// start past the last selects nothing rather than being pulled back onto it.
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
    /// Whether the range selected no unit at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The selected units' 0-based positions, in order.
    pub(crate) fn indices(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.len
    }

    /// Whether the 1-based `unit` is one this selection covers.
    pub(crate) fn covers(&self, unit: usize) -> bool {
        unit.checked_sub(1)
            .is_some_and(|index| self.indices().contains(&index))
    }
}

/// One reading's request: what to return, over which range, and how many pictures the caller can
/// take (`None` = no cap).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Request {
    pub wanted: Wanted,
    pub range: UnitRange,
    pub picture_cap: Option<usize>,
}

#[derive(Debug)]
pub(crate) enum DocOutcome {
    /// Text was extracted. `text` may be empty when the document has no text layer; `images`
    /// are files written into `out_dir`; `notes` are non-fatal, already user-facing; `unshown`
    /// is the report of the content the reading found and did not show.
    Text {
        text: String,
        images: Vec<PathBuf>,
        /// Pictures a complete reading of the same request could deliver: the ones delivered plus
        /// the ones the picture cap held back. A picture the reader could not produce is not
        /// counted here — `unshown` reports it.
        pictures_total: usize,
        notes: Vec<String>,
        /// What the reading found and did not show, as the engine states it: one line per kind,
        /// in the kinds' own order rather than the order a reading met them. The lines are the
        /// engine's own, so a reading's report and the sentences a caller prints around it cannot
        /// word one loss two ways.
        unshown: Vec<String>,
        /// The reader failed on every page it was asked for, producing no text at all: the
        /// document's text was lost, not absent, so a caller must not report it as one that has
        /// no text. A page whose text survived — even partially — clears this.
        all_page_text_lost: bool,
        /// Whether the text the reading returned is the document's own content rather than only
        /// its description or form list. A caller reporting the absence of page text reads this
        /// flag, never `text.is_empty()`.
        page_text: bool,
        /// Whether the request asked for text AND selected something to read: an empty `text` then
        /// is a reading that found none, and a caller says so. A pictures-only reading, or one
        /// whose range selected nothing, was not asking for text and has nothing to report.
        text_asked: bool,
    },
    /// A pictures request that must name a range: the document can be drawn and holds `units` of
    /// them.
    NeedsRange { units: usize },
    /// The caller's own mistake: this document has no unit a range could select (Word, legacy
    /// .xls/.ppt).
    Refused { reason: String },
    /// A recognized format whose bytes could not be read (corrupt, or
    /// encrypted/password-protected). `reason` is user-facing and short.
    Unreadable { reason: String },
    /// A format this project does not convert.
    Unsupported,
}

impl DocOutcome {
    /// An answer that is one note and nothing else: a stated range that selected none of the
    /// document's units, or a pictures request on a family the engine cannot draw.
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

// Both callers answer a file by its CONTENT: the name is only what the user called it, and the
// formats that share a container (a CFB, a ZIP) can be told apart no other way. The engine
// classifies a whole file; the two gates below have only a head or already hold the bytes, so the
// container test is this module's own and mirrors the engine's classifier rule for rule.

/// Whether `head` opens a ZIP container — an OOXML package or a plain archive. A head of magic
/// alone cannot tell those apart, so this answers only "a ZIP": what the package holds is the
/// reading's to say.
#[must_use]
pub(crate) fn is_zip_container(head: &[u8]) -> bool {
    head.starts_with(ZIP_MAGIC)
}

/// The OOXML package family a name claims, if any.
fn named_package(path: &Path) -> Option<Family> {
    let extension = crate::util::extension_of(path)?;
    Family::ALL
        .into_iter()
        .find(|family| *family != Family::Pdf && family.extensions().contains(&extension.as_str()))
}

/// Whether a document's leading bytes mark one of the containers a reading converts, so that a
/// plain archive, a picture or a program keeps the ordinary read.
///
/// Every answer here is magic-local, because this gate has only a head to read: a CFB is always
/// handed over — a legacy file or an encrypted package, which the reading tells apart — and a ZIP
/// only when its name claims a package, since nothing past the head says which it is.
#[must_use]
pub(crate) fn needs_extraction(head: &[u8], file_name: &str) -> bool {
    if head.starts_with(PDF_MAGIC) || head.starts_with(CFB_MAGIC) {
        return true;
    }
    head.starts_with(ZIP_MAGIC) && named_package(Path::new(file_name)).is_some()
}

/// Whether a kind prints a unit a range could select — a page, a sheet, a slide. Word, the pre-OOXML
/// families and plain text print none.
fn has_units(kind: Kind) -> bool {
    matches!(kind, Kind::Pdf | Kind::Xlsx | Kind::Pptx)
}

/// Whether the engine draws a kind's pages.
fn drawable(kind: Kind) -> bool {
    matches!(kind, Kind::Pdf | Kind::Docx | Kind::Xlsx | Kind::Pptx)
}

/// The unit a family's range is stated in, and the word its count is printed with.
fn unit_words(kind: Kind) -> (&'static str, &'static str) {
    match kind {
        Kind::Xlsx => ("workbook", "sheets"),
        Kind::Pptx => ("presentation", "slides"),
        _ => ("document", "pages"),
    }
}

/// The moment and the seed a workbook's formulas are evaluated with: the product's own clock, read
/// in the zone the machine states. The seed is left to the engine, which derives one from the
/// document's own formulas, so one file reads the same way twice.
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

/// Convert the document at `path`, named `file_name`, into text and pictures for `request`,
/// writing its artifacts into `out_dir`. The single bounded entry point shared by the inbound
/// attachment path and the read tool. The reading runs on a blocking thread and its panic is
/// contained at that boundary. The semaphore is daemon-wide: peak concurrency stays at two, the
/// accepted trade-off.
pub(crate) async fn convert_document_file(
    path: &Path,
    file_name: &str,
    out_dir: &Path,
    request: &Request,
) -> DocOutcome {
    // Held across the whole reading, covering the document's bytes and its rasters.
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

/// Run a whole-file document parse off the async executor and under the document bound: a
/// third-party reader's panic degrades to `None` instead of unwinding the caller's turn, and
/// a burst of callers cannot multiply peak memory.
pub(crate) async fn run_document_parse<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
) -> Option<T> {
    let _permit = DOCUMENT_CONVERSIONS.acquire().await;
    tokio::task::spawn_blocking(f).await.ok()
}

/// Convert the document at `path` for `request`: the gates a request is refused by, then the
/// reading itself. Synchronous and CPU-bound — callers run it on a blocking thread.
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
        // A container whose own directory a decoder failed on: the engine's reading says the file
        // could not be read, rather than claiming the engine does not know the format.
        Kind::Unreadable => {
            return DocOutcome::Unreadable {
                reason: unreadable_reason().to_string(),
            };
        }
        Kind::Unsupported => return DocOutcome::Unsupported,
        _ => {}
    }
    // Word and the pre-OOXML families print no unit a range could select, so a range they are
    // given is the caller's mistake and is said before the reading it would cost.
    if request.range.is_stated() && !has_units(kind) {
        return DocOutcome::Refused {
            reason: NO_UNIT_REASON.to_string(),
        };
    }
    // A pictures request on a family the engine does not draw is the reason it cannot be, said
    // before the reading; the two kinds whose own verdict — a password, an unsupported format —
    // is what the caller needs first never reach here.
    if request.wanted == Wanted::Pictures && !drawable(kind) {
        return DocOutcome::note(legacy_refusal().to_string());
    }
    // A PDF's units are its pages, and only the engine's own page list states how many there are:
    // the text a reading prints numbers the pages that produced text, which is not the count. The
    // count is a whole-file parse of its own, so it is taken only when the answer turns on it: a
    // stated range, which is resolved and refused against it, or a pictures or both reading, whose
    // drawing rules depend on how many pages there are.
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
    // Pictures of a document that holds more than one page must be asked for by page: the whole
    // of a scan is not one answer, and the caller is told how many pages it could ask for.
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

/// How many pages the PDF at `path` holds, or the reason the engine cannot say. The count is the
/// engine's own: a request for a page past the last is refused with it.
fn pdf_page_count(path: &Path) -> Result<usize, String> {
    match page_count(path) {
        Ok(pages) => Ok(pages),
        Err(RenderError::PasswordProtected) => Err(password_reason().to_string()),
        Err(RenderError::Io) => Err(unreadable_reason().to_string()),
        Err(_) => Err(unparsable_reason().to_string()),
    }
}

/// One reading's answer: the engine's reading, the range applied to it, and the pictures the
/// request wanted drawn beside it. `pages` is a PDF's own page count, and `None` for every family
/// whose units the reading prints.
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
    // A PDF's own page count is the engine's, and it is the one the answer states: the reading
    // copies a page's text verbatim, so a line of the document that looks like a page header opens a
    // block of its own, and a count taken from those blocks would let a line of text invent a page.
    // The blocks are held to that count, so the text under such a line stays the text of the page it
    // stands on; every other family states no count but the one its reading prints.
    let count = pages.unwrap_or(split.count);
    let split = split.within(count);
    let units = request.range.resolve(count);
    let (subject, noun) = unit_words(kind);
    let mut notes = read_notes;
    // A stated range that selected nothing is the range miss and the whole answer — except that a
    // PDF's own description is not a page, so the blocks about the document itself stay.
    let missed = request.range.is_stated() && units.is_empty();
    if missed && kind != Kind::Pdf {
        // Nothing is delivered, so nothing the reading wrote may stay behind.
        discard(&artifacts, out_dir, &[]);
        return DocOutcome::note(nothing_in_range_note(subject, count, noun));
    }
    // `both` with nothing stated is a PDF's own answer: the pages that carry no text are already
    // drawn, and drawing every other one as well is not what the document defaults to.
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
    // The embedded pictures of a package carry no sheet or slide association, so they always cover
    // the whole document. A PDF's artifacts are numbered by the page they belong to, so only a
    // stated range narrows them. A request that asked for pictures alone returns the pages and
    // none of the document's own pictures.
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
    // The names this answer delivers, so a drawn page never takes one: a package's media part is
    // delivered under the name its part carries, and the page steps aside from it. A PDF's page
    // rasters are left out — drawing a page lands on its own raster's name on purpose, because that
    // raster is the picture the page holds, delivered once.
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
    // A PDF's page pictures come first, as they always have: the rasters of the selected pages, then
    // the pictures those pages embed. A package's own media comes first and its pages after them.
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
    // A stated range says which units the reading covers, after the pictures it could not deliver:
    // a miss names the document's own count, which is what lets the caller name a range inside it.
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

/// Draw the pages `units` selects, writing each into `out_dir` under the name a reading gives a
/// page's own raster — one no other picture of this answer holds. A page the renderer could not
/// produce is a note the engine states, never a failure of the reading.
///
/// A PDF's pages are drawn one call each, as they always were: the engine's whole-document render
/// draws every page it can and holds them under one byte budget, so a long document would pay for
/// pages the range does not select and a late page could come back unpictured. A Word document, a
/// workbook or a deck has no per-page call, so it is drawn whole and the selection taken from it.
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
        // The engine names a page it could not draw — or that the render's byte budget stopped — in
        // the page's own `unshown`; only a page it drew can fail to be written here.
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

/// Whether a drawn page is one the selection covers: a deck's and a workbook's pages are their
/// slides and sheets, a PDF's are its pages, and a Word document's pages are units of their own.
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

/// The order a workbook's sheets are drawn in, from the pages themselves: a page's source names
/// its sheet, so the first page of a sheet not yet seen starts a new one.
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

/// The sheet a drawn page's source names: `sheet "Totals", page 1`.
fn sheet_of(source: &str) -> Option<&str> {
    let template = vocabulary().marks.get("render_sheet_source");
    let prefix = template
        .split_once('{')
        .map_or(template, |(prefix, _)| prefix);
    let rest = source.strip_prefix(prefix)?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// The slide a drawn page's source names: `slide 3`.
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
/// raster — and return the path it landed at, or `None` when no name is free or the encoder or the
/// write failed. The name it took is added to `taken`.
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

/// Whether a name is a page's own raster — `page_<n>.jpg`, the name a reading gives a page it draws
/// whole.
fn is_page_raster(name: &str) -> bool {
    name.strip_prefix("page_")
        .and_then(|rest| rest.strip_suffix(".jpg"))
        .is_some_and(|digits| !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()))
}

/// The name a drawn page's raster takes: `page_<n>.jpg`, or — when a picture this answer delivers
/// already holds that name, which a package's media part can — the first free spelling
/// [`crate::util::suffixed_name`] gives it. Two pictures of one answer never share a name, and
/// neither overwrites the other. A file already at the name is the engine's own artifact for that
/// page, which the raster replaces: every reading is given a directory of its own.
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

/// A PDF's selected pages, each drawn by the engine's own per-page call at the size a reading's
/// page pictures have always been. A page the renderer could not produce is named in the notes and
/// the rest of the selection still arrives. Each call parses the file again — the engine exposes no
/// open document to draw from — so a selection of N pages costs N parses, the price of staying
/// inside [`DOCUMENT_CONVERSIONS`]' bound instead of holding a whole drawn document.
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

/// Hold the pictures to `cap`: the ones past it are the ones the document holds and this answer
/// could not deliver, and the note says how many there were. Returns the count a complete reading
/// of the same request would deliver.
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

/// Remove every picture the reading wrote that the answer does not deliver, so a request that
/// discards its pictures — a words-only reading, or a range that keeps some pages — leaves nothing
/// behind on disk.
fn discard(artifacts: &[ImageArtifact], out_dir: &Path, kept: &[PathBuf]) {
    for artifact in artifacts {
        let path = out_dir.join(&artifact.name);
        if !kept.contains(&path) {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// The page an artifact name states, for a PDF's page raster (`page_3.jpg`) and a page's embedded
/// picture (`page_3_img_0.jpg`): the reading numbers both by the page they belong to.
fn artifact_page(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("page_")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// Whether the text a reading returns holds a selected unit's own content, rather than only the
/// blocks about the document itself — a PDF's description, a workbook's defined names.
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

/// What a line at column 0 opens, in the family's own terms.
enum Header {
    /// A block of the unit whose 1-based number the line states: a page, a slide, or one of a
    /// slide's own notes and comments blocks.
    Numbered(usize),
    /// A sheet's block: a workbook's units are numbered in the order its reading prints them.
    Sheet,
    /// A block about the document itself, which every range keeps.
    Kept,
}

/// One block of a reading's text: the header line that opens it, the lines under it, and which unit
/// of the document it belongs to — `None` for a block about the document itself.
struct Block<'a> {
    unit: Option<usize>,
    lines: Vec<&'a str>,
}

impl Block<'_> {
    /// The block as the answer prints it: its lines without the blank line that separates it from
    /// the next block, which the join states instead.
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

/// A reading's text taken apart at the headers its family prints, and how many units it numbers.
struct Split<'a> {
    blocks: Vec<Block<'a>>,
    count: usize,
}

impl Split<'_> {
    /// The text a range selects: every block about the document itself, and the unit blocks whose
    /// unit the range covers.
    fn select(&self, units: Units) -> String {
        self.blocks
            .iter()
            .filter(|block| block.unit.is_none_or(|unit| units.covers(unit)))
            .map(Block::text)
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// The same split held to the units the document has. A line of a page's own text that looks
    /// like a page header opens a block beyond the last page, and the text under it is still the
    /// text of the page it stands on: it is folded into the last unit rather than dropped, and the
    /// count becomes the document's own.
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

/// Take a reading's text apart at the headers its family prints: one block per unit, and one for
/// each block about the document itself.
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

/// The number a line states through `template` (`Slide {n}:`): the template's own text before and
/// after `{n}` must surround a plain number.
fn numbered_header(line: &str, template: &str) -> Option<usize> {
    let (prefix, suffix) = template.split_once("{n}")?;
    line.strip_prefix(prefix)?
        .strip_suffix(suffix)?
        .parse()
        .ok()
}

/// The slide a line opens: `Slide 3:`, the marked spellings a hidden slide and a slide with no text
/// print, and the notes and comments blocks that follow it.
fn slide_number(line: &str) -> Option<usize> {
    let labels = ppt_slide_labels();
    let marks = ppt_marks();
    // A unit that holds nothing carries the mark after its header, on the same line — and a hidden
    // slide that holds nothing carries both, so every mark the line ends with is stripped.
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

/// Whether a line opens a sheet's block: `Sheet "Totals":`, or the marked spellings a hidden sheet
/// and a sheet with no valued cell print.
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

/// The name a sheet's header states, between the quotes the vocabulary's templates put around it.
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
/// at most `long_side` pixels and never blown up past `max_scale`. The `document` tool's `render`
/// action draws one page with it; the cap and the encoding each caller brings are their own.
pub(crate) fn render_page_image(
    path: &Path,
    page: u32,
    long_side: u32,
    max_scale: f32,
) -> Result<RgbaImage, RenderError> {
    let picture = document_engine::reading::render_page(path, page, long_side, max_scale)?;
    RgbaImage::from_raw(picture.width, picture.height, picture.rgba).ok_or(RenderError::NoPixels)
}

/// A PDF's page count, from the engine's own page list: the one place a caller that must name a page
/// learns how many there are.
pub(crate) fn page_count(path: &Path) -> Result<usize, RenderError> {
    match document_engine::reading::render_page(path, u32::MAX, 1, 1.0) {
        Err(RenderError::NoSuchPage { pages }) => Ok(pages),
        Err(other) => Err(other),
        // A page `u32::MAX` that the engine produced is a document this seam cannot count; refusing
        // it is honest rather than reporting a count of one.
        Ok(_) => Err(RenderError::Internal),
    }
}

/// The spellings a PDF metadata date accepts, as the engine's vocabulary states them.
pub(crate) fn pdf_date_format() -> &'static str {
    vocabulary().rules["pdf_date_format"]
        .as_str()
        .expect("the engine's vocabulary states the pdf_date_format a metadata date accepts")
}

/// Builders shared by this module's tests, the read tool's document tests and the
/// inbound-attachment tests, so every side converts the very same fixtures.
#[cfg(test)]
pub(crate) mod test_fixtures {
    /// A Word package's body: two paragraphs and nothing else.
    pub(crate) const DOCX_BODY: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>First paragraph</w:t></w:r></w:p><w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p></w:body></w:document>"#;

    /// A ZIP package of `entries`.
    pub(crate) fn zip_fixture(entries: &[(&str, &[u8])]) -> Vec<u8> {
        crate::util::test::zip_bytes(entries)
    }

    /// Assemble numbered objects into a PDF with a valid xref table, computing offsets as it goes.
    pub(crate) fn assemble_pdf(objects: &[Vec<u8>]) -> Vec<u8> {
        assemble_pdf_with_trailer(objects, "")
    }

    /// [`assemble_pdf`] with `trailer_extra` written into the trailer — the one hook a fixture
    /// has for `/Info`, which lives there rather than in the catalog.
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

    /// Page entries for a fixture page that is drawn but whose pixels no assertion reads: at
    /// 122x158 pt the raster is a fraction of a letter page's pixels and of its JPEG encode.
    pub(crate) const SMALL_PAGE: &str = "/MediaBox [0 0 122 158]";

    /// [`SMALL_PAGE`] for a page the text reader must fail on: leaving the `/MediaBox` out is what
    /// makes it fail, and the `/CropBox` bounds the render the same way.
    pub(crate) const SMALL_PAGE_WITHOUT_MEDIA_BOX: &str = "/CropBox [0 0 122 158]";

    /// One page's text that ends where the reader gives up: it fails on an operand it cannot
    /// show, keeping what it showed before.
    pub(crate) const PAGE_THAT_FAILS_MIDWAY: &[u8] =
        b"BT /F1 24 Tf 12 100 Td (Kept page text long enough) Tj ET BT /F1 24 Tf 12 40 Td 42 Tj ET";

    /// A two-page PDF whose every page yields text and then fails the reader part-way: no page
    /// reads to the end, yet no text is lost.
    pub(crate) fn pdf_with_all_pages_failing_midway() -> Vec<u8> {
        let page = (SMALL_PAGE, PAGE_THAT_FAILS_MIDWAY);
        multi_page_pdf(&[page, page])
    }

    /// A PDF under construction, assembled by [`assemble_pdf`] (which numbers objects from 1).
    /// Object 1 is reserved for the catalog [`build`](PdfFixture::build) writes last, because the
    /// trailer's `/Root` must point at it while its entries are only known once the objects they
    /// name exist. A fixture neither validates PDF syntax nor references: it only refuses a body
    /// set twice or left missing.
    pub(crate) struct PdfFixture {
        /// One slot per object, index 0 holding object 1; `None` is reserved
        /// but not yet written.
        bodies: Vec<Option<Vec<u8>>>,
    }

    impl PdfFixture {
        #[must_use]
        pub(crate) fn new() -> Self {
            // Slot 0 is object 1, the catalog, which `build` writes.
            Self { bodies: vec![None] }
        }

        /// Reserve the next object number and return its `"{n} 0 R"` reference.
        pub(crate) fn reserve(&mut self) -> String {
            self.bodies.push(None);
            format!("{} 0 R", self.bodies.len())
        }

        /// Write `body` as the body of the object `reference` names (not already written).
        pub(crate) fn set(&mut self, reference: &str, body: String) {
            let number = reference
                .split(' ')
                .next()
                .and_then(|number| number.parse::<usize>().ok())
                .filter(|number| (2..=self.bodies.len()).contains(number))
                .unwrap_or_else(|| panic!("PDF fixture reference {reference} was never reserved"));
            let slot = &mut self.bodies[number - 1];
            assert!(
                slot.is_none(),
                "PDF fixture object {number} already has a body"
            );
            *slot = Some(body.into_bytes());
        }

        /// Reserve, write and return a reference — [`reserve`](Self::reserve) + [`set`](Self::set).
        pub(crate) fn push(&mut self, body: String) -> String {
            let reference = self.reserve();
            self.set(&reference, body);
            reference
        }

        /// Write the catalog as object 1 with `entries` (beside `/Type /Catalog`) and build.
        pub(crate) fn build(self, entries: &str) -> Vec<u8> {
            self.build_with_trailer(entries, "")
        }

        /// [`build`](Self::build) with `trailer_extra` written into the trailer.
        pub(crate) fn build_with_trailer(mut self, entries: &str, trailer_extra: &str) -> Vec<u8> {
            assert!(
                self.bodies[0].is_none(),
                "PDF fixture object 1 is the catalog"
            );
            self.bodies[0] = Some(format!("<< /Type /Catalog {entries} >>").into_bytes());
            let objects = self
                .bodies
                .into_iter()
                .map(|body| body.unwrap_or_else(|| panic!("PDF fixture object body missing")))
                .collect::<Vec<_>>();
            assemble_pdf_with_trailer(&objects, trailer_extra)
        }
    }

    /// A one-page PDF on `fixture` — whose already-pushed objects `page_entries` and
    /// `catalog_extra` can name — with a Helvetica font resource, `content` as the content
    /// stream, and the entries merged. The `/MediaBox` is the caller's: a page that must fail
    /// the reader leaves it out.
    pub(crate) fn one_page_pdf(
        mut fixture: PdfFixture,
        content: &[u8],
        page_entries: &str,
        catalog_extra: &str,
    ) -> Vec<u8> {
        let font =
            fixture.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string());
        let contents = fixture.push(format!(
            "<< /Length {} >>\nstream\n{}\nendstream",
            content.len(),
            String::from_utf8_lossy(content)
        ));
        let page = fixture.reserve();
        let pages = fixture.push(format!("<< /Type /Pages /Kids [{page}] /Count 1 >>"));
        fixture.set(
            &page,
            format!(
                "<< /Type /Page /Parent {pages} /Resources << /Font << /F1 {font} >> >> \
                 /Contents {contents}{page_entries} >>"
            ),
        );
        fixture.build(&format!("/Pages {pages}{catalog_extra}"))
    }

    /// A PDF literal string holding `text`: hex-encoded UTF-16BE with a BOM, the shape every
    /// non-ASCII annotation and form value in the tests takes.
    pub(crate) fn pdf_text_string(text: &str) -> String {
        let mut bytes = vec![0xFE, 0xFF];
        for unit in text.encode_utf16() {
            bytes.extend_from_slice(&unit.to_be_bytes());
        }
        format!("<{}>", crate::util::hex_string(&bytes))
    }

    // The legacy files are CFB (compound file) containers. A v3 CFB is a 512-byte header, as
    // many 512-byte directory sectors as the entries need, a FAT sector and then the streams' own
    // sectors; these fixtures are built in code so no binary file is committed.
    //
    // The mini-stream path is avoided structurally: the root entry declares no stream of its own
    // (`start = END_OF_CHAIN`, `size = 0`), so the reader reads every stream from its regular
    // sectors — which is why a stream below the 4096-byte cutoff is still read whole.

    const END_OF_CHAIN: u32 = 0xFFFF_FFFE;
    const FAT_SECT: u32 = 0xFFFF_FFFD;
    const FREE_SECT: u32 = 0xFFFF_FFFF;
    const NO_ENTRY: u32 = 0xFFFF_FFFF;

    /// Assemble a minimal v3 CFB from root-level streams, however many directory entries it takes,
    /// chained through the FAT like every other chain. The header's directory count stays 0 (a v3
    /// reader derives the span from the chain) and its FAT-sector count stays 1.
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

    /// A Word 97 FIB ([MS-DOC] §2.5.1): `wIdent` 0xA5EC, the 1Table flag, the `ccp*` lengths and
    /// the CLX pointer, with `fEncrypted` for the encrypted fixture.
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

    /// Write `bytes` into a fresh directory as `name` and convert it there: the outcome, and the
    /// directory its artifacts landed in.
    fn converted(name: &str, bytes: &[u8], request: &Request) -> (DocOutcome, tempfile::TempDir) {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write the fixture");
        let outcome = convert_document(&path, name, dir.path(), request);
        (outcome, dir)
    }

    /// A two-sheet workbook, so a range has a second sheet to select.
    fn two_sheet_workbook() -> Vec<u8> {
        let workbook = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Totals" sheetId="1" r:id="rId1"/><sheet name="Notes" sheetId="2" r:id="rId2"/></sheets></workbook>"#;
        let rels = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/></Relationships>"#;
        let sheet = |cell: &str, text: &str| {
            format!(
                r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="{cell}" t="inlineStr"><is><t>{text}</t></is></c></row></sheetData></worksheet>"#
            )
            .into_bytes()
        };
        let first = sheet("A1", "First sheet value");
        let second = sheet("A1", "Second sheet value");
        zip_fixture(&[
            ("xl/workbook.xml", workbook.as_slice()),
            ("xl/_rels/workbook.xml.rels", rels.as_slice()),
            ("xl/worksheets/sheet1.xml", first.as_slice()),
            ("xl/worksheets/sheet2.xml", second.as_slice()),
        ])
    }

    /// A range resolves against the document's own count: a start past the last selects nothing
    /// rather than being pulled back onto it, and a `0` start is the first unit.
    #[test]
    fn a_unit_range_resolves_against_the_documents_own_count() {
        let cases: &[(Option<u64>, Option<u64>, usize, Units)] = &[
            (None, None, 5, Units { first: 0, len: 5 }),
            (Some(0), None, 5, Units { first: 0, len: 5 }),
            (Some(2), Some(2), 5, Units { first: 1, len: 2 }),
            (Some(5), None, 5, Units { first: 4, len: 1 }),
            (Some(6), None, 5, Units { first: 5, len: 0 }),
            (Some(1), Some(0), 5, Units { first: 0, len: 0 }),
            (Some(1), None, 0, Units { first: 0, len: 0 }),
        ];
        for (start, limit, count, expected) in cases {
            let range = UnitRange {
                start: *start,
                limit: *limit,
            };
            assert_eq!(
                range.resolve(*count),
                *expected,
                "{start:?}/{limit:?} of {count}"
            );
            assert_eq!(
                range.is_stated(),
                start.is_some() || limit.is_some(),
                "whether the caller stated a range"
            );
        }
        assert_eq!(
            Units { first: 1, len: 2 }.indices().collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(!Units { first: 1, len: 2 }.is_empty());
        assert!(Units { first: 1, len: 0 }.is_empty());
    }

    /// The gate that decides whether a file is converted has only a head to read: a PDF and a CFB
    /// are documents whatever their name, and a ZIP is one only when the name says so.
    #[test]
    fn only_a_documents_own_head_is_converted() {
        for name in ["notes.txt", "archive.zip", "picture.png"] {
            assert!(!needs_extraction(b"plain text", name), "{name}");
            assert!(!needs_extraction(ZIP_MAGIC, name), "{name}");
        }
        for name in ["report.docx", "ledger.xlsx", "deck.pptx"] {
            assert!(needs_extraction(ZIP_MAGIC, name), "{name}");
        }
        assert!(needs_extraction(CFB_MAGIC, "notes.txt"));
        assert!(needs_extraction(b"%PDF-1.7", "notes.txt"));
        assert!(is_zip_container(ZIP_MAGIC));
        assert!(!is_zip_container(b"%PDF-1.7"));
    }

    /// The two range sentences: what the selection covers, and what a miss names.
    #[test]
    fn the_notes_word_a_range_and_a_miss() {
        assert_eq!(
            range_note(Units { first: 1, len: 2 }, 4, "pages", &[]),
            "pages 2-3 of 4"
        );
        assert_eq!(
            range_note(Units { first: 2, len: 1 }, 3, "slides", &[]),
            "slide 3 of 3"
        );
        assert_eq!(
            range_note(
                Units { first: 1, len: 1 },
                2,
                "sheets",
                &["Notes".to_string()]
            ),
            "sheet 2 of 2: \"Notes\""
        );
        assert_eq!(
            nothing_in_range_note("document", 4, "pages"),
            "nothing in the range: this document has 4 pages"
        );
        assert_eq!(
            nothing_in_range_note("workbook", 1, "sheets"),
            "nothing in the range: this workbook has 1 sheet"
        );
        assert_eq!(
            left_out_pictures_note(6, 7, 6),
            "6 of 7 pictures delivered; the 6-picture limit left the rest out"
        );
    }

    /// A reading's text is taken apart at the headers its family prints: a PDF's pages are its
    /// units, and the description before them and the marks after them belong to no unit, so every
    /// range keeps them.
    #[test]
    fn split_text_numbers_a_pdf_and_keeps_the_documents_own_blocks() {
        let text = "Description:\n  producer: mahbot\n\nPage 1:\nFirst page\n\nPage 2:\nSecond page\n\nAnnotations:\n  note (A) on page 1:\n    hi";
        let split = split_text(Kind::Pdf, text);
        assert_eq!(split.count, 2);
        assert_eq!(
            split.select(Units { first: 0, len: 2 }),
            text,
            "the whole document is every block, in the reading's own order"
        );
        assert_eq!(
            split.select(Units { first: 1, len: 1 }),
            "Description:\n  producer: mahbot\n\nPage 2:\nSecond page\n\nAnnotations:\n  note (A) on page 1:\n    hi",
            "the description and the marks outlive the range; the pages do not"
        );
    }

    /// A deck's layout listing is a block about the document, each slide names its own layout, and
    /// a slide's notes belong to their slide — so a range over the second slide takes its notes and
    /// leaves the first's.
    #[test]
    fn a_deck_names_its_layouts_and_notes_follow_their_slide() {
        let text = "Layouts:\n  1. DEFAULT\n\nSlide 1:\n  (layout 1) DEFAULT\n  (title) One\n\nSlide 2:\n  (layout 1) DEFAULT\n  (title) Two\n\nSlide 2 notes:\n  Keep it short";
        let split = split_text(Kind::Pptx, text);
        assert_eq!(split.count, 2, "the slides are the units");
        assert_eq!(
            split.select(Units { first: 0, len: 2 }),
            "Layouts:\n  1. DEFAULT\n\nSlide 1:\n  (layout 1) DEFAULT\n  (title) One\n\nSlide 2:\n  (layout 1) DEFAULT\n  (title) Two\n\nSlide 2 notes:\n  Keep it short"
        );
        assert_eq!(
            split.select(Units { first: 1, len: 1 }),
            "Layouts:\n  1. DEFAULT\n\nSlide 2:\n  (layout 1) DEFAULT\n  (title) Two\n\nSlide 2 notes:\n  Keep it short"
        );
    }

    /// A workbook's defined names are workbook-level: they follow every sheet and a narrowed range
    /// keeps them. Its sheets are numbered in the order the reading prints them.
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

    /// A Word document has no unit a range could select, so a stated range is the caller's own
    /// mistake — and its pictures request draws the pages the engine renders.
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

    /// The document's own answer of a Word document is its text and the pictures its package
    /// embeds, and it draws no page: an Office document always has text.
    #[test]
    fn an_unstated_word_reading_draws_no_page() {
        let (outcome, dir) = converted(
            "report.docx",
            &zip_fixture(&[("word/document.xml", DOCX_BODY)]),
            &Request::default(),
        );
        let DocOutcome::Text {
            text,
            images,
            page_text,
            text_asked,
            ..
        } = outcome
        else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(text, "First paragraph\nSecond paragraph");
        assert!(page_text && text_asked);
        assert!(images.is_empty(), "no page is drawn: {images:?}");
        assert_eq!(
            std::fs::read_dir(dir.path())
                .expect("the artifact directory")
                .count(),
            1,
            "nothing but the document itself is left in the artifact directory"
        );
    }

    /// A `both` reading of a Word document returns its text, the package's embedded pictures and
    /// the pages it was drawn on, in that order.
    #[test]
    fn a_both_reading_of_a_word_document_returns_its_embedded_pictures_and_its_pages() {
        let picture = crate::util::test::solid_png(4, 4);
        let package = zip_fixture(&[
            ("word/document.xml", DOCX_BODY),
            ("word/media/picture.png", picture.as_slice()),
        ]);
        let (outcome, dir) = converted(
            "report.docx",
            &package,
            &Request {
                wanted: Wanted::Both,
                ..Request::default()
            },
        );
        let DocOutcome::Text { text, images, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert!(text.contains("First paragraph"), "{text}");
        assert_eq!(
            images,
            vec![
                dir.path().join("picture.png"),
                dir.path().join("page_1.jpg")
            ],
            "the package's own picture first, then the page it was drawn on"
        );
    }

    /// A package's picture and the page it is drawn on never share a name: a media part named like
    /// a page's raster is delivered under its own name and the page steps aside from it, so neither
    /// overwrites the other and no path is named twice.
    #[test]
    fn a_packages_picture_and_a_drawn_page_never_share_a_name() {
        let picture = crate::util::test::solid_png(4, 4);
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

        // A pictures-only reading delivers none of the package's own media, so the page takes the
        // plain name: a suffix with no picture beside it would name a collision nobody can see.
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

    /// A PDF's page count is the engine's, never the number of blocks its text happens to open: a
    /// page whose own text begins with a line that looks like a page header invents no page, so a
    /// range and a page past the end are both answered against the document's real count.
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
        // The page's own line stands where a page header stands, so the reading's text opens a
        // block for a seventh page this document does not have.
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

    /// A pictures reading of a multi-page PDF must name its pages, and a stated range draws exactly
    /// the pages it selects — keeping only the rasters of those pages on disk.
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

    /// A words-only reading of a PDF returns the selected pages' text, draws nothing and says which
    /// pages it covers — and leaves no picture behind.
    #[test]
    fn a_ranged_pdf_words_reading_returns_the_selected_text_and_draws_nothing() {
        let bytes = multi_page_pdf(&[
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Page one text long enough) Tj ET",
            ),
            (
                SMALL_PAGE,
                b"BT /F1 24 Tf 12 100 Td (Page two text long enough) Tj ET",
            ),
        ]);
        let (outcome, dir) = converted(
            "report.pdf",
            &bytes,
            &Request {
                wanted: Wanted::Words,
                range: UnitRange {
                    start: Some(2),
                    limit: Some(1),
                },
                picture_cap: Some(MAX_READ_PICTURES),
            },
        );
        let DocOutcome::Text {
            text,
            images,
            pictures_total,
            notes,
            ..
        } = outcome
        else {
            panic!("a words reading is a text outcome");
        };
        assert!(text.contains("Page two text long enough"), "{text}");
        assert!(
            !text.contains("Page one"),
            "the range excludes the first page"
        );
        assert!(images.is_empty() && pictures_total == 0);
        assert_eq!(notes, ["page 2 of 2"]);
        assert_eq!(
            std::fs::read_dir(dir.path())
                .expect("the artifact directory")
                .count(),
            1,
            "a words-only reading writes no picture it would discard"
        );
    }

    /// A range past the last page selects nothing, and the answer names the document's own count.
    #[test]
    fn a_range_past_the_last_page_selects_nothing() {
        let bytes = multi_page_pdf(&[(
            SMALL_PAGE,
            b"BT /F1 24 Tf 12 100 Td (Page one text long enough) Tj ET",
        )]);
        let (outcome, _dir) = converted(
            "report.pdf",
            &bytes,
            &Request {
                range: UnitRange {
                    start: Some(9),
                    limit: None,
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text {
            notes, text_asked, ..
        } = outcome
        else {
            panic!("a reading is a text outcome");
        };
        assert!(
            !text_asked,
            "a range that selected nothing asked for no text"
        );
        assert_eq!(notes, ["nothing in the range: this document has 1 page"]);
    }

    /// A workbook's range selects sheets by their position, and the note names the sheet it
    /// covered.
    #[test]
    fn a_ranged_workbook_reading_keeps_only_the_selected_sheet() {
        let (outcome, _dir) = converted(
            "ledger.xlsx",
            &two_sheet_workbook(),
            &Request {
                range: UnitRange {
                    start: Some(2),
                    limit: Some(1),
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text { text, notes, .. } = outcome else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(text, "Sheet \"Notes\":\n  A1: Second sheet value");
        assert_eq!(notes, ["sheet 2 of 2: \"Notes\""]);
    }

    /// A workbook a range misses is the range miss and nothing else.
    #[test]
    fn a_range_past_the_last_sheet_is_the_miss_alone() {
        let (outcome, _dir) = converted(
            "ledger.xlsx",
            &two_sheet_workbook(),
            &Request {
                range: UnitRange {
                    start: Some(9),
                    limit: None,
                },
                ..Request::default()
            },
        );
        let DocOutcome::Text {
            text,
            notes,
            images,
            ..
        } = outcome
        else {
            panic!("a reading is a text outcome");
        };
        assert_eq!(text, "", "a workbook's miss carries no text of its own");
        assert!(images.is_empty());
        assert_eq!(notes, ["nothing in the range: this workbook has 2 sheets"]);
    }

    /// A hidden slide that holds nothing keeps its number: the count is the deck's own, a range
    /// naming it selects it, and its line opens its own block rather than folding into the slide
    /// before it. The engine prints both marks on that line — `(hidden slide)` and `(no text)`.
    #[test]
    fn a_hidden_slide_with_no_text_keeps_its_number() {
        let slide = |show: &str, body: &str| {
            format!(
                r#"<p:sld {show}xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree>{body}</p:spTree></p:cSld></p:sld>"#
            )
            .into_bytes()
        };
        let paragraph =
            r#"<p:sp><p:txBody><a:p><a:r><a:t>Hidden</a:t></a:r></a:p></p:txBody></p:sp>"#;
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

    /// A range that selects nothing delivers nothing, so the pictures the reading wrote on the way
    /// are removed: the artifact directory holds only the document the caller handed over.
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

    /// A PDF whose bytes are not a document is reported unreadable rather than as a document with
    /// no pages, and an encrypted one is the password verdict.
    #[test]
    fn an_unreadable_document_is_named() {
        let (outcome, _dir) = converted("broken.pdf", b"%PDF-1.4\ngarbage", &Request::default());
        assert!(
            matches!(outcome, DocOutcome::Unreadable { ref reason } if reason == "could not be parsed"),
            "{outcome:?}"
        );
        let (outcome, _dir) = converted(
            "secret.doc",
            &doc_fixture("secret", true),
            &Request::default(),
        );
        assert!(
            matches!(outcome, DocOutcome::Unreadable { ref reason } if reason == "password-protected"),
            "{outcome:?}"
        );
    }
}
