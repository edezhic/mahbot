//! The `read` tool: one reader for every kind a path can name — text, a folder, a picture, markup,
//! an http(s) address, a document container, media, an archive, a binary — answered as words,
//! pictures or both.
//!
//! [`reading`] is the one matrix: an address first (never a path), then a wildcard listing, the
//! resolution every read goes through, a directory, media, a document container
//! ([`super::read_document`]), and the ordinary text/archive/binary reading. The tool and the
//! command line ([`super::read_files`]) both answer through it, so the two can never disagree
//! about what a file is or what it says; only the delivery differs — pictures attached to a
//! conversation in one case, files written into a folder in the other.
//!
//! Not the document converter ([`crate::document`]), the page renderer ([`super::render`]) or the
//! media timeline ([`crate::media`]): this decides which of them a file needs. Not the search tool
//! either — a read returns the file, and a symbol in it is found by searching.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::listing::{ListingEntry, format_listing, human_readable_size};
use super::path::PathAccess;
use crate::document::{UnitRange, Wanted};
use crate::tools::chrome::ChromeRunSessions;
use crate::tools::search::SearchTool;
use crate::tools::shell::try_spill_to_file;
use crate::util::{TOOL_OUTPUT_BUDGET_BYTES, omitted_lines};
use crate::{Tool, Workspace};
use anyhow::Context;
use async_trait::async_trait;
use serde_json::json;
/// The `read` tool. `access` is the caller's [`PathAccess`], fixed when the role's toolset is
/// built: a guest Assistant's read is confined to its workspace, a pipeline role's reaches the
/// read allowlist too, and the admin Assistant's reaches any path the shell could name. `chrome`
/// is the run's own session tracker, so a page read opens in the tab the run already works in and
/// is released with the run.
pub struct ReadTool {
    access: PathAccess,
    chrome: Arc<ChromeRunSessions>,
}

impl ReadTool {
    #[must_use]
    pub(crate) fn new(access: PathAccess, chrome: Arc<ChromeRunSessions>) -> Self {
        Self { access, chrome }
    }

    /// A read with no run behind it: a test's. Its chrome tracker has no namespace, so an address
    /// read resolves to the default page.
    #[cfg(test)]
    #[must_use]
    pub fn general() -> Self {
        Self::new(
            PathAccess::Allowlisted,
            Arc::new(ChromeRunSessions::default()),
        )
    }
}

/// One picture a reading delivers.
pub(super) struct Picture {
    /// The file holding it — what a delivery copies, and what the tool encodes.
    pub(super) path: PathBuf,
    pub(super) source: crate::tools::ImagePayloadSource,
    /// The line its own annotation carries, for a picture whose meaning is not in its file name: a
    /// video's frame grid names the frames it holds.
    pub(super) note: Option<String>,
    /// The exact payload the picture is delivered as, when the reader already holds what the model
    /// should get: a video's frame grid is one, and encoding its written file again would downscale
    /// it and claim a smaller copy.
    pub(super) payload: Option<crate::tools::ImagePayload>,
}

/// What one reading answers, whatever the kind: the text it returns (empty when none), the
/// pictures it delivers in delivery order, the reader's own notes, and the two flags the agent
/// loop reads.
pub(super) struct Reading {
    pub(super) text: String,
    pub(super) pictures: Vec<Picture>,
    pub(super) notes: Vec<String>,
    /// The text is the file's own content (extracted text, a page's text, markup, numbered lines)
    /// — or the reading's own account of the picture beside it, which must survive that picture's
    /// annotation — rather than only a claim the annotation replaces.
    pub(super) text_is_content: bool,
    /// The text must reach the model whole: a media timeline is not lines, and the text budget
    /// would cut it mid-clip.
    pub(super) preserve_text: bool,
    /// Part of the reading was lost (the document reader failed on every page, say). The command
    /// line's answer reads it; the tool's has no partial state.
    pub(super) partial: bool,
    /// The read's typo-recovery note. It travels beside the text rather than inside it, so an
    /// answer whose claim the picture's annotation replaces still carries it.
    pub(super) recovery_note: Option<String>,
}

impl Reading {
    /// A reading whose text is all it answers.
    fn words(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            pictures: Vec::new(),
            notes: Vec::new(),
            text_is_content: true,
            preserve_text: false,
            partial: false,
            recovery_note: None,
        }
    }

    /// A page drawn as the whole answer: the picture, and the line naming what it is of.
    pub(super) fn page_drawn(display: &str, picture: Picture) -> Self {
        Self {
            text: note_line(display, "the page, drawn"),
            pictures: vec![picture],
            notes: Vec::new(),
            text_is_content: true,
            preserve_text: false,
            partial: false,
            recovery_note: None,
        }
    }

    /// The reading with the read's typo-recovery note — the one place the note is put on a
    /// reading, so every kind words it identically. The answer words it as its own line, and the
    /// tool also carries it into the picture's annotation when the claim is replaced.
    fn recovered(mut self, note: Option<&str>) -> Self {
        self.recovery_note = note.map(str::to_owned);
        self
    }
}

/// One reading's request: what to read, what to return, and over which range — parsed once, so the
/// tool and the command line read their arguments the same way.
pub(super) struct Ask<'a> {
    pub(super) path: &'a str,
    pub(super) wanted: Wanted,
    pub(super) range: UnitRange,
}

/// Parse a call's arguments into an [`Ask`]. `as` is the three-value choice; an unknown value is
/// refused naming the three, never silently defaulted. A `limit` of zero is not a range of
/// anything, whatever the file's unit — refused here, once, rather than described as empty.
pub(super) fn ask_of(args: &serde_json::Value) -> anyhow::Result<Ask<'_>> {
    let range = UnitRange {
        start: super::get_opt_u64(args, "offset")?,
        limit: super::get_opt_u64(args, "limit")?,
    };
    if range.limit == Some(0) {
        anyhow::bail!(
            "usage: `limit` is how many units to read — lines, pages, sheets, slides or seconds, \
             by file — and at least 1"
        );
    }
    Ok(Ask {
        path: super::get_str(args, "path")?,
        wanted: wanted_of(args)?,
        range,
    })
}

/// The three values `as` takes, in the order the refusal names them.
const AS_CHOICES: &[&str] = &["words", "pictures", "both"];

fn wanted_of(args: &serde_json::Value) -> anyhow::Result<Wanted> {
    match super::get_opt_str(args, "as") {
        None => Ok(Wanted::Default),
        Some("words") => Ok(Wanted::Words),
        Some("pictures") => Ok(Wanted::Pictures),
        Some("both") => Ok(Wanted::Both),
        Some(other) => Err(super::refuse_choice("as", other, AS_CHOICES)),
    }
}

/// Whether the call asked for a picture at all: only `pictures` and `both` do, so a text read pays
/// nothing for the markup test.
const fn wants_pictures(wanted: Wanted) -> bool {
    matches!(wanted, Wanted::Pictures | Wanted::Both)
}

/// One of the reader's own notes: `[<path as displayed>: <what it says>]` — the envelope every
/// note in a reading shares, so a note never floats free of the file it is about.
pub(super) fn note_line(display: &str, body: impl std::fmt::Display) -> String {
    format!("[{display}: {body}]")
}

/// The notes a kind with no picture to draw adds when one was asked for: a `words` request asked
/// for none, so it earns no line.
fn nothing_to_draw(display: &str, wanted: Wanted, what: &str) -> Vec<String> {
    if wants_pictures(wanted) {
        vec![note_line(display, format!("nothing to draw — {what}"))]
    } else {
        Vec::new()
    }
}

/// The note a kind that is not a picture says when one was asked for: an archive and a binary
/// are answered by what they are, and a picture of one is not a thing this reader produces.
fn cannot_be_shown(display: &str, wanted: Wanted) -> Vec<String> {
    if wants_pictures(wanted) {
        vec![note_line(display, "it cannot be shown as a picture")]
    } else {
        Vec::new()
    }
}

/// How a reading is delivered. Three named modes, so a future uncapped conversation or capped
/// command line cannot silently flip one of the three behaviours it fixes: the picture cap, the
/// text budget, and whether pictures are written to disk.
#[derive(Clone, Copy, Debug)]
pub(super) enum Delivery {
    /// A conversation's answer: at most `picture_cap` pictures attached, bounded text.
    Conversation { picture_cap: usize },
    /// The command line's folder: every picture, the whole text, each picture written to disk.
    Files,
    /// `ask`: every picture attached, the whole text, and only what the reader must write (a
    /// document's pages) written at all.
    Attach,
}

impl Delivery {
    /// The picture cap a conversation applies; the two uncapped deliveries have none.
    pub(super) fn picture_cap(self) -> Option<usize> {
        match self {
            Self::Conversation { picture_cap } => Some(picture_cap),
            Self::Files | Self::Attach => None,
        }
    }

    /// Whether the text is bounded by the tool output budget (and a long listing spilled).
    pub(super) fn bounded_text(self) -> bool {
        matches!(self, Self::Conversation { .. })
    }

    /// Whether this delivery needs every picture on disk rather than as a payload the caller
    /// attaches.
    pub(super) fn writes_files(self) -> bool {
        matches!(self, Self::Files)
    }
}

/// The one matrix: what `ask` names, read as one [`Reading`]. `out_dir` is where every picture the
/// reading produces is written — the tool's per-call scratch area, or the command line's
/// destination folder — and `delivery` says how the answer is delivered.
pub(super) async fn reading(
    ws: &Workspace,
    ask: &Ask<'_>,
    access: PathAccess,
    chrome: &Arc<ChromeRunSessions>,
    out_dir: &Path,
    delivery: Delivery,
) -> anyhow::Result<Reading> {
    // An address is recognised before any path handling: it is never resolved, stat'ed or opened
    // as a file, and a scheme this product does not read is refused by name rather than looked up.
    if let Some(address) = crate::util::http::address_of(ask.path) {
        return match address {
            crate::util::http::Address::Http(url) => {
                super::read_page::reading(ws, url, ask, access, chrome, out_dir).await
            }
            crate::util::http::Address::Unreadable(spelled) => Err(unreadable_address(spelled)),
        };
    }
    if super::path::is_wildcard_read(ws.as_path(), ask.path, access).await {
        let text = recover_wildcard_path(ws, ask.path).await?;
        return Ok(listing_reading(
            ask.path,
            text,
            ask.wanted,
            "this is a file listing",
        ));
    }
    let res = resolve_content_read(ws, ask.path, access).await?;
    let reading = resolved(ws, &res, ask, access, out_dir, delivery).await?;
    Ok(reading.recovered(res.recovery_note.as_deref()))
}

/// The refusal for an address this product does not read: the scheme is named, because a caller
/// who spelled `file://` or `ftp://` needs to know which part is the problem.
fn unreadable_address(spelled: &str) -> anyhow::Error {
    let scheme = spelled
        .split_once(':')
        .map_or(spelled, |(scheme, _)| scheme);
    if scheme.eq_ignore_ascii_case("file") {
        anyhow::anyhow!(
            "`{spelled}` is a `file:` address, and only an http(s) address is read as a page — \
             name the file path instead"
        )
    } else if scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https") {
        anyhow::anyhow!(
            "`{spelled}` is an http(s) address with no host, and only an address that names a host \
             is read as a page"
        )
    } else {
        anyhow::anyhow!(
            "`{spelled}` is a `{scheme}:` address, and only an http(s) address is read as a page"
        )
    }
}

/// What a resolved path is, in the matrix's order: a directory is listed, media is read as media,
/// a document container is converted, and everything else is the ordinary read.
async fn resolved(
    ws: &Workspace,
    res: &ResolvedRead,
    ask: &Ask<'_>,
    access: PathAccess,
    out_dir: &Path,
    delivery: Delivery,
) -> anyhow::Result<Reading> {
    let path = res.path.as_path();
    let display = path.display().to_string();
    let meta = tokio::fs::metadata(path)
        .await
        .map_err(|e| path_io_error(path, &e, "Failed to read file metadata"))?;
    if meta.is_dir() {
        // A conversation's listing must fit the tool output budget, so a long one is spilled; the
        // command line writes the whole listing into a file and is bounded by nothing.
        let text = list_directory(path, delivery.bounded_text()).await?;
        return Ok(listing_reading(
            &display,
            text,
            ask.wanted,
            "this is a folder",
        ));
    }
    // A video or a recording is read because it is one: neither the text size gate nor the text
    // output budget applies to it.
    if crate::media::is_media_path(path) {
        // A grid reaches the model as its own payload; only the command line, which writes files
        // instead of attaching pictures, needs the grid on disk.
        return media_reading(path, ask, out_dir, delivery.writes_files()).await;
    }
    // The container's own detection, before the text gate: a document is accepted up to the
    // converter's own ceiling (50 MB), not the read's 10 MB one.
    if let Some(reading) = super::read_document::reading(res, ask, out_dir, delivery, &meta).await?
    {
        return Ok(reading);
    }
    super::check_size_within(&meta, super::MAX_FILE_SIZE_BYTES, "File too large")?;
    let bytes = tokio::fs::read(path).await.map_err(|e| {
        anyhow::anyhow!(
            "io: cannot read {}: failed to read file: {e} — hint: verify the file exists and is \
             readable",
            path.display()
        )
    })?;
    if let Some(reading) = image_reading(path, &bytes, ask.wanted) {
        return Ok(reading);
    }
    file_reading(ws, path, &bytes, ask, access, out_dir).await
}

/// A listing — a directory's or a wildcard's — as a reading: the listing itself, and the note that
/// says there is nothing in it to draw. `what` names the listing, so a wildcard's files are not
/// called a folder.
fn listing_reading(display: &str, text: String, wanted: Wanted, what: &str) -> Reading {
    Reading {
        notes: nothing_to_draw(display, wanted, what),
        ..Reading::words(text)
    }
}

/// A media read: a video's timeline with its frame grids, or a recording's transcript. `offset` is
/// the start second and `limit` how many — a different meaning from a text read's lines.
/// `write_files` is the command line's delivery, which needs each grid on disk; the tool attaches
/// the grid's own payload and writes nothing.
async fn media_reading(
    path: &Path,
    ask: &Ask<'_>,
    out_dir: &Path,
    write_files: bool,
) -> anyhow::Result<Reading> {
    let media = crate::media::read(path, media_window(ask.range))
        .await
        .map_err(|error| anyhow::anyhow!("{}", error.message()))?;
    let display = path.display().to_string();
    if !crate::util::is_video_extension(path) {
        // A recording has no frames at all, so there is nothing a picture could be. Its transcript
        // is a timeline like a video's: the text budget would cut it mid-clip.
        return Ok(Reading {
            notes: nothing_to_draw(&display, ask.wanted, "a recording has no frames"),
            preserve_text: true,
            ..Reading::words(media.text)
        });
    }
    // `words` asks for the timeline alone: the grids are neither composed nor written.
    let grids = if ask.wanted == Wanted::Words {
        Vec::new()
    } else {
        media.pictures().await
    };
    let mut pictures = Vec::with_capacity(grids.len());
    let count = grids.len();
    for (index, grid) in grids.into_iter().enumerate() {
        let picture = out_dir.join(format!("frame_grid_{}.jpg", index + 1));
        // The grid's own data URI is what the model gets; the file beside it is only for the
        // command line's folder, and re-encoding it would downscale the picture.
        if write_files {
            let Some(jpeg) = data_uri_bytes(&grid.data_uri) else {
                continue;
            };
            ensure_out_dir(out_dir).await?;
            tokio::fs::write(&picture, &jpeg)
                .await
                .with_context(|| format!("failed to write {}", picture.display()))?;
        }
        pictures.push(Picture {
            path: picture,
            source: crate::tools::ImagePayloadSource::Grid,
            note: None,
            payload: Some(crate::tools::grid_payload(path, grid, index, count)),
        });
    }
    Ok(Reading {
        // A pictures-only read says nothing about the clip — the annotations say what each grid
        // holds — unless no grid could be taken, when the timeline is the only thing that can say
        // why.
        text: if ask.wanted == Wanted::Pictures && !pictures.is_empty() {
            String::new()
        } else {
            media.text
        },
        pictures,
        notes: Vec::new(),
        text_is_content: true,
        // A timeline is not lines: the text budget would cut it mid-clip.
        preserve_text: true,
        partial: false,
        recovery_note: None,
    })
}

/// The window a media read covers: neither argument names a stretch (the whole clip at overview
/// density); either does, so an explicit `offset: 0` reads the whole clip as a window.
fn media_window(range: UnitRange) -> crate::media::Window {
    #[expect(
        clippy::cast_precision_loss,
        reason = "a second count is exact in f64 far past any recording a machine can hold"
    )]
    let seconds = |value: Option<u64>| value.map(|seconds| seconds as f64);
    let length = range.limit;
    match (range.start, length) {
        (None, None) => crate::media::Window::Overview,
        (start, length) => crate::media::Window::Span {
            start: seconds(start).unwrap_or(0.0),
            length: seconds(length),
        },
    }
}

/// The bytes behind a `data:` URI: a frame grid is composed in memory, and a picture a reading
/// delivers is a file.
fn data_uri_bytes(uri: &str) -> Option<Vec<u8>> {
    let (_, payload) = uri.split_once("base64,")?;
    base64::Engine::decode(&base64::engine::general_purpose::STANDARD, payload).ok()
}

enum SniffedImage {
    /// A native raster (PNG/JPEG/WebP) that can be delivered as a picture.
    Native { label: String },
    /// A recognised-but-unsupported image format (GIF/BMP/...). Described rather than decoded to
    /// garbage, and never given a codec of its own.
    Unsupported { label: String },
}

/// Cheap magic-sniff `bytes` for a raster image. Returns `None` for non-images (SVG, text,
/// arbitrary binary) so those keep the text path. No decode is performed here.
#[must_use]
fn sniff_read_image(bytes: &[u8]) -> Option<SniffedImage> {
    let format = image::guess_format(bytes).ok()?;
    match crate::util::image_format_native_label(format) {
        Some(label) => Some(SniffedImage::Native {
            label: label.to_string(),
        }),
        None => Some(SniffedImage::Unsupported {
            label: format!("{format:?}").to_ascii_uppercase(),
        }),
    }
}

/// A picture file as a reading: a native raster is delivered as the picture itself unless only its
/// words were asked for, and any other recognised format is described and never decoded.
fn image_reading(path: &Path, bytes: &[u8], wanted: Wanted) -> Option<Reading> {
    let display = path.display().to_string();
    let dimensions = image_dimensions(bytes);
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    match sniff_read_image(bytes)? {
        SniffedImage::Native { label } => Some(match wanted {
            // The words of a picture are what it is: its format, its pixels and its size.
            Wanted::Words => Reading {
                notes: vec![note_line(&display, "the picture itself was not asked for")],
                text_is_content: false,
                ..Reading::words(image_description(&display, &label, dimensions, size))
            },
            // The claim is deliberately neutral — the agent loop appends the 'attached' qualifier,
            // with the authoritative post-EXIF size, from the payload it actually injects.
            Wanted::Default | Wanted::Pictures => Reading {
                text: format!("Read image file {display} ({label})."),
                pictures: vec![Picture {
                    path: path.to_path_buf(),
                    source: crate::tools::ImagePayloadSource::Read,
                    note: None,
                    payload: None,
                }],
                notes: Vec::new(),
                text_is_content: false,
                preserve_text: false,
                partial: false,
                recovery_note: None,
            },
            Wanted::Both => Reading {
                text: image_description(&display, &label, dimensions, size),
                pictures: vec![Picture {
                    path: path.to_path_buf(),
                    source: crate::tools::ImagePayloadSource::Read,
                    note: None,
                    payload: None,
                }],
                notes: Vec::new(),
                text_is_content: true,
                preserve_text: false,
                partial: false,
                recovery_note: None,
            },
        }),
        SniffedImage::Unsupported { label } => Some(Reading {
            notes: if wants_pictures(wanted) {
                vec![note_line(
                    &display,
                    "it cannot be shown — only PNG, JPEG and WebP are read as pictures",
                )]
            } else {
                Vec::new()
            },
            text_is_content: false,
            ..Reading::words(image_description(&display, &label, dimensions, size))
        }),
    }
}

/// One picture file described in words: `[<path>: PNG image, 800×600 pixels, 120.0K]`.
fn image_description(
    display: &str,
    label: &str,
    dimensions: Option<(u32, u32)>,
    size: u64,
) -> String {
    let bytes = human_readable_size(size);
    match dimensions {
        Some((width, height)) => note_line(
            display,
            format!("{label} image, {width}×{height} pixels, {bytes}"),
        ),
        None => note_line(display, format!("{label} image, {bytes}")),
    }
}

/// A picture's pixel size, read from its own header — never a full decode.
fn image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?
        .into_dimensions()
        .ok()
}

/// What a file's bytes are, once it is neither media, a picture nor a document.
enum Body {
    /// The file's own text.
    Text(String),
    Archive(ArchiveKind),
    /// Bytes that are neither text nor an archive: reported as what they are, never written out as
    /// lossy text.
    Binary,
}

/// The archive containers a read reports by kind rather than as bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArchiveKind {
    Zip,
    Tar,
    Gzip,
}

impl ArchiveKind {
    fn label(self) -> &'static str {
        match self {
            Self::Zip => "ZIP archive",
            Self::Tar => "tar archive",
            Self::Gzip => "gzip archive",
        }
    }

    /// How many entries the archive holds; a gzip stream names none, and one this reader cannot
    /// walk says nothing rather than a guess.
    fn entries(self, bytes: &[u8]) -> Option<usize> {
        match self {
            Self::Zip => zip::ZipArchive::new(std::io::Cursor::new(bytes))
                .ok()
                .map(|archive| archive.len()),
            Self::Tar => tar_entries(bytes),
            Self::Gzip => None,
        }
    }

    /// The archive a file's leading bytes name, if any. A ZIP that holds nothing is only its
    /// end-of-central-directory record, which is the other magic a ZIP opens with.
    fn of(bytes: &[u8]) -> Option<Self> {
        if crate::document::is_zip_container(bytes) || bytes.starts_with(b"PK\x05\x06") {
            return Some(Self::Zip);
        }
        if bytes.starts_with(&[0x1f, 0x8b]) {
            return Some(Self::Gzip);
        }
        // A tar header's magic sits at its own offset, so a shorter file cannot be one.
        if bytes.get(257..262).is_some_and(|magic| magic == b"ustar") {
            return Some(Self::Tar);
        }
        None
    }
}

/// How many entries a tar stream holds. A stream that stops mid-entry counts what it reached.
fn tar_entries(bytes: &[u8]) -> Option<usize> {
    let mut archive = tar::Archive::new(std::io::Cursor::new(bytes));
    Some(archive.entries().ok()?.filter_map(Result::ok).count())
}

/// The extensions a read draws as a page when pictures were asked for. A gzip-compressed SVG is
/// not one: this reader answers it as the archive it is, and only the `document` tool's render
/// action draws one.
const MARKUP_EXTENSIONS: &[&str] = &["svg", "html", "htm"];

/// What the bytes say a file is, in the one order the two rules need: a name the caller gave as
/// text wins over the byte tests, a UTF-16 file is decoded to its characters rather than passed
/// through as null-laden mojibake, a recognised archive is its kind rather than the bytes that
/// happen to be valid text, and a file with neither a text name nor text bytes is what it is.
fn body_of(path: &Path, bytes: &[u8]) -> Body {
    // A background shell session's own output file is a program's output, read the way the shell
    // reads it — the platform's own text, not a guess at a file's encoding.
    if let Some(text) = super::shell::decode_session_output(path, bytes) {
        return Body::Text(text);
    }
    // UTF-16 before the encoding test: Latin text in UTF-16 is valid UTF-8 with a NUL between
    // every character, so the byte-order mark or the nulls are what tells the two apart.
    if let Some(text) = utf16_text(bytes) {
        return Body::Text(text);
    }
    let named_text = crate::util::has_extension(path, crate::util::PLAIN_TEXT_EXTENSIONS);
    // A name the caller gave as text wins over both tests below: a `.txt` of a legacy code page,
    // or of a binary nobody should have named that, is still read as text, exactly as before.
    if !named_text {
        // An archive's own bytes can be valid UTF-8 — a tar of ASCII names is padded with NULs —
        // so its kind is read before the encoding test.
        if let Some(archive) = ArchiveKind::of(bytes) {
            return Body::Archive(archive);
        }
        if looks_binary(bytes) {
            return Body::Binary;
        }
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        return Body::Text(text.to_string());
    }
    // Neither text nor a binary this reader can name: a legacy single-byte encoding, read as it
    // has always been read.
    Body::Text(String::from_utf8_lossy(bytes).into_owned())
}

/// Whether bytes with no text name are not text at all: a NUL no UTF-16 reading explained, or more
/// than one byte in twenty a control character other than a tab or a line break.
fn looks_binary(bytes: &[u8]) -> bool {
    if bytes.contains(&0) {
        return true;
    }
    let controls = bytes
        .iter()
        .filter(|byte| byte.is_ascii_control() && !matches!(byte, b'\t' | b'\n' | b'\r' | 0x0c))
        .count();
    controls * 20 > bytes.len()
}

/// The text a UTF-16 file holds, or `None` when the bytes are not UTF-16: a byte-order mark says
/// so outright, and a file with no mark is UTF-16 when one side of every character is a null —
/// which is what text written in UTF-16 looks like.
fn utf16_text(bytes: &[u8]) -> Option<String> {
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        return Some(utf16_units(rest, true));
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        return Some(utf16_units(rest, false));
    }
    // No mark: which side holds the nulls is the byte order. Both sides, or neither, is not text.
    let mut even_nulls = 0usize;
    let mut odd_nulls = 0usize;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == 0 {
            if index % 2 == 0 {
                even_nulls += 1;
            } else {
                odd_nulls += 1;
            }
        }
    }
    let half = bytes.len() / 2;
    // Fewer than two code units is too little to tell a UTF-16 reading from a coincidental null.
    if half < 2 {
        return None;
    }
    if odd_nulls * 2 > half && even_nulls * 4 < half {
        return Some(utf16_units(bytes, true));
    }
    if even_nulls * 2 > half && odd_nulls * 4 < half {
        return Some(utf16_units(bytes, false));
    }
    None
}

/// `bytes` read as UTF-16 code units, little- or big-endian, with a trailing odd byte dropped.
fn utf16_units(bytes: &[u8], little_endian: bool) -> String {
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            if little_endian {
                u16::from_le_bytes(*pair)
            } else {
                u16::from_be_bytes(*pair)
            }
        })
        .collect();
    String::from_utf16_lossy(&units)
}

/// Whether a file is a page this product draws rather than text it returns: an SVG or an HTML
/// file, by extension or by what its first bytes open as. Only asked when pictures were wanted, so
/// the text path costs nothing extra.
fn drawable(path: &Path, bytes: &[u8]) -> bool {
    if crate::util::has_extension(path, MARKUP_EXTENSIONS) {
        return true;
    }
    if super::render::is_html_document(bytes, path) {
        return true;
    }
    let markup = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let start = markup.trim_ascii_start();
    // A drawing is named by its root element, wherever a declaration or a comment comes first —
    // but not every XML document is a drawing, and an XML file this reader cannot draw stays text.
    start
        .get(..4)
        .is_some_and(|tag| tag.eq_ignore_ascii_case(b"<svg"))
        || (start.starts_with(b"<?xml")
            && markup
                .get(..512)
                .is_some_and(|head| head.windows(4).any(|window| window == b"<svg")))
}

/// The ordinary read of a file that is neither media, a picture nor a document: its source or its
/// text (line-windowed), the page it draws when pictures were asked for, or what it is.
async fn file_reading(
    ws: &Workspace,
    path: &Path,
    bytes: &[u8],
    ask: &Ask<'_>,
    access: PathAccess,
    out_dir: &Path,
) -> anyhow::Result<Reading> {
    let display = path.display().to_string();
    if wants_pictures(ask.wanted) && drawable(path, bytes) {
        return page_reading(ws, path, bytes, ask, access, out_dir).await;
    }
    Ok(match body_of(path, bytes) {
        Body::Text(text) => Reading {
            notes: nothing_to_draw(&display, ask.wanted, "this is text"),
            ..Reading::words(format_content(&text, ask.range))
        },
        Body::Archive(kind) => Reading {
            notes: cannot_be_shown(&display, ask.wanted),
            ..Reading::words(archive_description(
                &display,
                kind,
                kind.entries(bytes),
                u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            ))
        },
        Body::Binary => Reading {
            notes: cannot_be_shown(&display, ask.wanted),
            ..Reading::words(note_line(
                &display,
                format!(
                    "binary file, {}",
                    human_readable_size(u64::try_from(bytes.len()).unwrap_or(u64::MAX))
                ),
            ))
        },
    })
}

/// One archive described: its kind, how many entries it holds and how large it is.
fn archive_description(
    display: &str,
    kind: ArchiveKind,
    entries: Option<usize>,
    size: u64,
) -> String {
    let bytes = human_readable_size(size);
    match entries {
        Some(entries) => note_line(
            display,
            format!(
                "{}, {entries} {}, {bytes}",
                kind.label(),
                if entries == 1 { "entry" } else { "entries" }
            ),
        ),
        None => note_line(display, format!("{}, {bytes}", kind.label())),
    }
}

/// A page read of markup: the source (a range slices its lines) and, when pictures were asked for,
/// the rendered page.
async fn page_reading(
    ws: &Workspace,
    path: &Path,
    bytes: &[u8],
    ask: &Ask<'_>,
    access: PathAccess,
    out_dir: &Path,
) -> anyhow::Result<Reading> {
    let display = path.display().to_string();
    let requested = display.clone();
    let drawn = rendered_page(ws, access, &requested, out_dir, None).await;
    if ask.wanted == Wanted::Pictures {
        // The page only: the source is not what was asked for, and the line names what the
        // picture is of.
        return Ok(Reading::page_drawn(&display, drawn?));
    }
    // `both` asked for the source as well, so a page that cannot be drawn — no browser helper, say
    // — costs the picture and not the reading: the source comes back with the reason.
    let (pictures, notes) = match drawn {
        Ok(picture) => (vec![picture], Vec::new()),
        Err(error) => (Vec::new(), vec![note_line(&display, format!("{error:#}"))]),
    };
    let source = match body_of(path, bytes) {
        Body::Text(text) => text,
        // An archive or a binary is never markup, so this is unreachable; answering with no source
        // is still better than a panic.
        Body::Archive(_) | Body::Binary => String::new(),
    };
    Ok(Reading {
        text: format_content(&source, ask.range),
        pictures,
        notes,
        text_is_content: true,
        preserve_text: false,
        partial: false,
        recovery_note: None,
    })
}

/// Draw `requested` — a markup file or an address — into `out_dir` as the picture a reading
/// delivers. An address is captured in `chrome`'s run tab when the caller has one, so its
/// captures are released with the run.
pub(super) async fn rendered_page(
    ws: &Workspace,
    access: PathAccess,
    requested: &str,
    out_dir: &Path,
    chrome: Option<&Arc<ChromeRunSessions>>,
) -> anyhow::Result<Picture> {
    let png = super::render::picture(ws, access, requested, None, chrome).await?;
    let path = out_dir.join(rendered_name(requested));
    ensure_out_dir(out_dir).await?;
    tokio::fs::write(&path, &png)
        .await
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(Picture {
        path,
        source: crate::tools::ImagePayloadSource::Generated,
        note: None,
        payload: None,
    })
}

/// The name a drawn page is written under: the input's own name with `.png`, so a picture of
/// `diagram.svg` is `diagram.png` beside it.
fn rendered_name(requested: &str) -> String {
    let name = crate::util::file_name_or_path(requested);
    let stem = name
        .rsplit_once('.')
        .filter(|(stem, _)| !stem.is_empty())
        .map_or(name, |(stem, _)| stem);
    format!("{}.png", super::document::sanitize_base(Some(stem), "page"))
}

/// The per-call area a reading writes its pictures into, created by the reading that first needs
/// it: a read that produces no picture never touches the disk.
async fn ensure_out_dir(out_dir: &Path) -> anyhow::Result<()> {
    tokio::fs::create_dir_all(out_dir)
        .await
        .with_context(|| format!("failed to create {}", out_dir.display()))
}

/// The directory this call's produced pictures go in. The workspace-only read cannot open a temp
/// path, so its artifacts go to a directory it can reach; every other access uses the shared agent
/// temp area. Nothing is created here — [`ensure_out_dir`] is.
fn artifact_dir(ws: &Workspace, access: PathAccess) -> PathBuf {
    let parent = if access == PathAccess::Workspace {
        ws.as_path().join("uploads")
    } else {
        crate::tools::shell::agent_temp_dir().unwrap_or_else(|| ws.as_path().join("uploads"))
    };
    parent.join(format!("read_{:016x}", rand::random::<u64>()))
}

/// Candidate paths for a literal `path` that `resolve_read_target` could not resolve (a typo or a
/// missing path), queried by filename.
async fn find_recovery_candidates(ws: &Workspace, path: &str) -> Vec<String> {
    let hint = std::path::Path::new(path)
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path);
    SearchTool::find_file_paths(ws, hint, 8)
        .await
        .unwrap_or_default()
}

#[must_use]
fn recovery_note(path: &str, recovered: &str) -> String {
    format!("[Recovered path: requested '{path}', using '{recovered}']")
}

pub(super) struct ResolvedRead {
    pub(super) path: PathBuf,
    pub(super) recovery_note: Option<String>,
}

/// Resolve a read's `path` to a file it should open — the one resolution every read goes through,
/// whatever it ends up doing with the file. When the literal path does not exist (and only then) a
/// single high-confidence filename match is recovered, so a typo'd picture is still attached and a
/// typo'd document still converted; both receive the original `path`, hence the note travelling
/// with the result.
///
/// The error is the one the tool shows: the resolution failure, with the `Did you mean:` candidates
/// appended when the search found several.
pub(super) async fn resolve_content_read(
    ws: &Workspace,
    path: &str,
    access: PathAccess,
) -> anyhow::Result<ResolvedRead> {
    match super::path::resolve_read_target(ws.as_path(), path, access).await {
        Ok(resolved) => Ok(ResolvedRead {
            path: resolved,
            recovery_note: None,
        }),
        // Recovery is for a typo's sake, and only where the workspace is the frame: the admin
        // reaches the whole machine, so a path that is not there is answered as missing rather
        // than answered with a different file of the same name from the workspace.
        Err(e)
            if access == PathAccess::Unrestricted || !e.to_string().contains("File not found") =>
        {
            Err(e)
        }
        Err(e) => {
            let matches = find_recovery_candidates(ws, path).await;
            match matches.len() {
                1 => {
                    let recovered = &matches[0];
                    let resolved =
                        super::path::resolve_read_target(ws.as_path(), recovered, access).await?;
                    Ok(ResolvedRead {
                        path: resolved,
                        recovery_note: Some(recovery_note(path, recovered)),
                    })
                }
                0 => Err(e),
                _ => Err(anyhow::anyhow!(
                    "{e}\nDid you mean:\n  {}",
                    matches.join("\n  ")
                )),
            }
        }
    }
}

fn read_parameters_schema(path_desc: &str) -> serde_json::Value {
    super::tool_params_schema(
        &json!({
            "path": {
                "type": "string",
                "description": path_desc
            },
            "as": {
                "type": "string",
                "enum": AS_CHOICES,
                "description": "What to return: `words`, `pictures`, or `both`; absent is the \
                                kind's own answer."
            },
            "offset": {
                "type": "integer",
                "description": "First line (text, source, markdown, an address's text), first \
                                page (PDF), sheet (Excel), slide (PowerPoint), or start second \
                                (audio, video), counted from 1 (a second from 0). 0 or absent is \
                                the beginning.",
                "minimum": 0
            },
            "limit": {
                "type": "integer",
                "description": "How many of the same unit to read; absent reads to the end.",
                "minimum": 1
            }
        }),
        &["path"],
    )
}

/// The one line a call that still passes a retired argument gets, naming only the ones it passed:
/// `mode` and `symbol` were the old symbol machinery's, and a read returns the file's text now.
/// `mode: "content"` was the old default and earns no word.
fn retired_arguments(args: &serde_json::Value, display: &str) -> Option<String> {
    let mode = super::get_opt_str(args, "mode").is_some_and(|value| value != "content");
    let symbol = super::get_opt_str(args, "symbol").is_some_and(|value| !value.is_empty());
    let retired = match (mode, symbol) {
        (true, true) => "\"mode\"/\"symbol\" no longer exist",
        (true, false) => "\"mode\" no longer exists",
        (false, true) => "\"symbol\" no longer exists",
        (false, false) => return None,
    };
    Some(note_line(
        display,
        format!("{retired} — a read returns the file's text; use the search tool to find a symbol"),
    ))
}

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &'static str {
        "read"
    }

    fn description(&self) -> String {
        // The path boundary, in the wording of this read's own access level — the skeleton is
        // shared, so the three statements cannot drift from each other's structure.
        let path_policy = crate::prompt::load_prompt(match self.access {
            PathAccess::Workspace => "tool/read_paths_workspace.md",
            PathAccess::Allowlisted => "tool/read_paths_allowlisted.md",
            PathAccess::Unrestricted => "tool/read_paths_admin.md",
        });
        crate::tools::tool_reference::standing(
            self.name(),
            &crate::prompt::substitute(
                &crate::prompt::load_prompt("tool/read.md"),
                &[("{{path_policy}}", &path_policy)],
            ),
        )
    }

    fn parameters_schema(&self) -> serde_json::Value {
        read_parameters_schema(match self.access {
            PathAccess::Workspace => {
                "Path to the file or directory, or an http(s) address, within the personal workspace."
            }
            PathAccess::Allowlisted | PathAccess::Unrestricted => {
                "Path to the file or directory, or an http(s) address."
            }
        })
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        let ask = ask_of(&args)?;
        let (reading, _dir) = self.read(ws, &ask).await?;
        Ok(Self::answer(reading, &ask, &args, None))
    }

    fn side_effects(&self) -> bool {
        // Inspection: the pictures it writes go to a path unique to the call. Two address reads
        // share the run's tab but serialise on its lock, so neither can change what the other
        // observes.
        false
    }

    fn format_output(&self, output: &str) -> String {
        if output.len() <= TOOL_OUTPUT_BUDGET_BYTES {
            return output.to_string();
        }

        // The line-count header is the answer's own claim about how many lines follow it, and the
        // reader always puts it first: a page's content claim follows the header, never precedes
        // it. A first line that is no header is not a text answer, and takes the generic cut.
        let Some((header, body)) = output.split_once('\n') else {
            return crate::util::truncate_tool_output(output);
        };
        let expected = parse_header_line_count(header);
        if expected == 0 {
            return crate::util::truncate_tool_output(output);
        }

        // Worst-case marker length — `omitted ≤ expected` bounds the actual marker here
        let marker_budget = format!("\n{}", omitted_lines(expected, "omitted")).len();
        let body_budget = TOOL_OUTPUT_BUDGET_BYTES.saturating_sub(header.len() + marker_budget + 1);

        let cut = body.floor_char_boundary(body_budget.min(body.len()));
        let last_nl = body[..cut].rfind('\n').unwrap_or(cut);
        let kept_body = &body[..last_nl];

        let kept = if kept_body.is_empty() {
            0
        } else {
            // Count only the numbered lines the header counts: a page's content claim and the
            // reader's notes sit in the body too, and are not lines of the text.
            kept_body
                .lines()
                .filter(|line| is_numbered_text_line(line))
                .count()
        };
        let omitted = expected.saturating_sub(kept);
        format!(
            "{header}\n{kept_body}\n{}",
            omitted_lines(omitted, "omitted")
        )
    }

    /// The read's answer is one [`Reading`] whatever the kind, so the text and the pictures it
    /// delivers are built in that single pass and can never disagree.
    async fn execute_with_payloads(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<crate::tools::ToolOutput> {
        let ask = ask_of(&args)?;
        let (mut reading, dir) = self.read(ws, &ask).await?;
        let text_is_content = reading.text_is_content;
        let preserve_text = reading.preserve_text;
        let pictures = std::mem::take(&mut reading.pictures);
        let (mut image_payloads, unattached) = attach(pictures).await;
        // The claim text is replaced by the picture's annotation, so the call's own notes must
        // ride the annotation instead.
        if !text_is_content {
            Self::carry_call_notes(&mut image_payloads, &reading, &args, &ask);
        }
        let text = Self::answer(reading, &ask, &args, Some((&dir, unattached)));
        Ok(crate::tools::ToolOutput {
            text,
            image_payloads,
            text_is_content,
            preserve_text,
        })
    }
}

impl ReadTool {
    /// One call's reading and the scratch area it may have written into. The area is reclaimed
    /// here when the reading left it empty and handed to the run when it did not, so a picture the
    /// answer names stays readable until the run ends.
    async fn read(&self, ws: &Workspace, ask: &Ask<'_>) -> anyhow::Result<(Reading, PathBuf)> {
        let dir = artifact_dir(ws, self.access);
        let reading = reading(
            ws,
            ask,
            self.access,
            &self.chrome,
            &dir,
            Delivery::Conversation {
                picture_cap: crate::document::MAX_READ_PICTURES,
            },
        )
        .await;
        if tokio::fs::metadata(&dir).await.is_ok() {
            crate::tools::shell::record_spill_owner(dir.clone());
        }
        // Empty-only removal: a reading that produced nothing leaves no directory behind, and one
        // that produced a picture keeps it until the run-end hook reclaims it.
        let _ = tokio::fs::remove_dir(&dir).await;
        Ok((reading?, dir))
    }

    /// The text one call answers with: the reading's own text, its notes, the line a retired
    /// argument earns, and — for a picture that could not be encoded — where it was left.
    ///
    /// The notes a reading made are already worded with the path it resolved; the others this
    /// adds are worded with the path the caller named, because they answer its call.
    fn answer(
        reading: Reading,
        ask: &Ask<'_>,
        args: &serde_json::Value,
        unattached: Option<(&Path, usize)>,
    ) -> String {
        let mut lines: Vec<String> = Vec::with_capacity(reading.notes.len() + 4);
        if !reading.text.is_empty() {
            lines.push(reading.text);
        }
        if let Some(note) = &reading.recovery_note {
            lines.push(note.clone());
        }
        lines.extend(reading.notes);
        if let Some(line) = retired_arguments(args, ask.path) {
            lines.push(line);
        }
        if let Some((dir, unattached)) = unattached
            && unattached > 0
        {
            lines.push(note_line(
                ask.path,
                format!(
                    "{unattached} picture(s) could not be attached; they are in {} — read them \
                     individually if you need them",
                    dir.display()
                ),
            ));
        }
        lines.join("\n")
    }

    /// Carry the call's own notes onto the picture's annotation when the claim text is replaced:
    /// the recovery note as its prefix, and a retired argument's line as its last line. Every
    /// reading whose text is only a claim delivers exactly one picture.
    fn carry_call_notes(
        payloads: &mut [crate::tools::ImagePayload],
        reading: &Reading,
        args: &serde_json::Value,
        ask: &Ask<'_>,
    ) {
        for payload in payloads.iter_mut() {
            if payload.recovery_note.is_none() {
                payload.recovery_note.clone_from(&reading.recovery_note);
            }
        }
        if let Some(line) = retired_arguments(args, ask.path)
            && let Some(first) = payloads.first_mut()
        {
            first.note = Some(match first.note.take() {
                Some(note) => format!("{note}\n{line}"),
                None => line,
            });
        }
    }
}

/// The payloads a reading's pictures become, and how many could not be encoded. A picture that
/// cannot be encoded is counted rather than failing the call, because the file itself was read.
pub(super) async fn attach(pictures: Vec<Picture>) -> (Vec<crate::tools::ImagePayload>, usize) {
    let mut payloads = Vec::with_capacity(pictures.len());
    let mut unattached = 0usize;
    for picture in pictures {
        // A picture the reader already holds as the payload the model gets — a video's frame grid —
        // is attached as it is, never re-encoded from its written file.
        if let Some(mut payload) = picture.payload {
            payload.note = payload.note.or(picture.note);
            payloads.push(payload);
            continue;
        }
        match crate::util::local_image_to_compressed_data_uri_with_meta(&picture.path).await {
            Ok(meta) => {
                let mut payload = crate::tools::ImagePayload::from_compressed_meta(
                    &picture.path,
                    meta,
                    None,
                    picture.source,
                );
                payload.note = picture.note;
                payloads.push(payload);
            }
            Err(error) => {
                tracing::warn!(
                    path = %picture.path.display(),
                    error = %error,
                    "Failed to encode a picture a read produced"
                );
                unattached += 1;
            }
        }
    }
    (payloads, unattached)
}

async fn recover_wildcard_path(ws: &Workspace, path: &str) -> anyhow::Result<String> {
    if !crate::workspace_index::registry_initialized() {
        anyhow::bail!(
            "Wildcard path '{path}' requires the workspace search index, which is unavailable."
        );
    }
    let matches = SearchTool::find_file_paths(ws, path, 20).await?;
    if matches.is_empty() {
        anyhow::bail!(
            "No files matching wildcard path '{path}' found in workspace.\n\
                 Use the search tool with mode='files' to browse paths."
        );
    }
    let mut output = format!("Wildcard path '{path}' matched:\n");
    for m in &matches {
        output.push_str("  ");
        output.push_str(m);
        output.push('\n');
    }
    Ok(output)
}

/// Format file contents for a content read: line numbering over the range, and the header the
/// truncation reads its own count from.
fn format_content(contents: &str, range: UnitRange) -> String {
    format_content_with(contents, range, None)
}

/// [`format_content`] with `preamble` inserted between the line-count header and the numbered
/// lines — where a page read states what the text is before the model reads it. The header stays
/// first, so the shared formatter's single-header contract holds.
pub(super) fn format_content_with(
    contents: &str,
    range: UnitRange,
    preamble: Option<&str>,
) -> String {
    let lines: Vec<&str> = contents.lines().collect();
    let total = lines.len();

    if total == 0 {
        return String::new();
    }

    let offset = range.start.map_or(0, |v| {
        usize::try_from(v).unwrap_or(usize::MAX).saturating_sub(1)
    });
    let start = offset.min(total);

    let end = match range.limit {
        Some(l) => {
            let limit = usize::try_from(l).unwrap_or(usize::MAX);
            (start.saturating_add(limit)).min(total)
        }
        None => total,
    };

    if start >= end {
        return format!("[No lines in range, file has {total} lines]");
    }

    let numbered: String = lines[start..end]
        .iter()
        .enumerate()
        .map(|(i, line)| format!("{}: {}", start + i + 1, line))
        .collect::<Vec<_>>()
        .join("\n");

    let partial = start > 0 || end < total;
    let summary = if partial {
        format!("[Lines {}-{} of {total}]", start + 1, end)
    } else {
        format!("[{total} lines total]")
    };

    match preamble {
        Some(preamble) => format!("{summary}\n{preamble}\n{numbered}"),
        None => format!("{summary}\n{numbered}"),
    }
}

/// Whether `line` is one of the reader's numbered text lines — `<n>: <content>` — rather than a
/// page's content claim or a note, so a kept count matches the header's own count.
fn is_numbered_text_line(line: &str) -> bool {
    line.split_once(": ")
        .is_some_and(|(number, _)| number.parse::<usize>().is_ok())
}

/// The line count a header claims, or 0 when the line is no header: `[N lines total]` and
/// `[Lines a-b of N]` are the two the reader prints.
fn parse_header_line_count(header: &str) -> usize {
    if let Some(rest) = header.strip_prefix('[') {
        if let Some(n_str) = rest.strip_suffix(" lines total]") {
            return n_str.parse().unwrap_or(0);
        }
        if let Some(inner) = rest.strip_suffix(']')
            && let Some(range) = inner.strip_prefix("Lines ")
            && let Some((start, _end)) = range.split_once(" of ")
            && let Some((lo, hi)) = start.split_once('-')
        {
            let lo: usize = lo.parse().unwrap_or(0);
            let hi: usize = hi.parse().unwrap_or(0);
            return hi.saturating_sub(lo) + 1;
        }
    }
    0
}

/// List the directory at `dir` in-process, on every platform: the format is
/// [`format_listing`]'s, which the shell's own `ls` profile renders too, and no
/// Unix listing program is involved (Windows has none on the shells' path).
///
/// Classification comes from non-following metadata, so a link is a file entry
/// carrying the link's own size and never a directory entry:
///
/// * Unix — `DirEntry::file_type` reads `d_type` (falling back to `lstat`) and
///   `DirEntry::metadata` is an `lstat`, so a symlink is `S_IFLNK`, i.e. not a
///   directory, and its size is the length of its target path.
/// * Windows — both read the values the directory scan already returned
///   (`FindNextFile`), so neither call can fail: a link's size is the reparse
///   point's own recorded size (0 B for a symlink), and `FileType::is_dir` is
///   false for a symlink there too. std counts a junction as a symlink as well
///   (both reparse tags carry the name-surrogate bit), so it is a file entry too; a
///   non-name-surrogate reparse point (a cloud placeholder, say) is an ordinary entry.
///
/// A failed call is a Unix-only race that leaves an entry uninspectable: it is
/// still listed, as a file with an unknown size, and only a directory the
/// process cannot read at all is a failure.
///
/// `bounded` spills a listing past the conversation's output budget to a file; the command line
/// writes the whole listing and passes `false`.
async fn list_directory(dir: &Path, bounded: bool) -> anyhow::Result<String> {
    let mut reader = tokio::fs::read_dir(dir)
        .await
        .map_err(|e| path_io_error(dir, &e, "Failed to list directory"))?;
    let mut entries: Vec<ListingEntry> = Vec::new();
    while let Some(entry) = reader
        .next_entry()
        .await
        .map_err(|e| path_io_error(dir, &e, "Failed to list directory"))?
    {
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = entry
            .file_type()
            .await
            .is_ok_and(|file_type| file_type.is_dir());
        // A directory's size is never printed, so only a file is measured. A
        // failed measurement keeps the entry, with its size unknown.
        let size = if is_dir {
            None
        } else {
            entry.metadata().await.ok().map(|meta| meta.len())
        };
        entries.push(ListingEntry {
            name,
            is_dir,
            size: size.map(human_readable_size),
        });
    }
    // Byte order — what `ls` printed under a `C` collation — never the
    // filesystem's own enumeration order, so the listing is deterministic.
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let listing = format_listing(&entries);
    Ok(if bounded {
        try_spill_to_file(listing, TOOL_OUTPUT_BUDGET_BYTES)
    } else {
        listing
    })
}

/// The error to report for an I/O failure on `path`: the wording the read tool
/// uses for a missing path and for a denied one, and `context` with the path
/// and the raw cause otherwise.
fn path_io_error(path: &Path, err: &std::io::Error, context: &str) -> anyhow::Error {
    match err.kind() {
        std::io::ErrorKind::NotFound => anyhow::anyhow!("File not found: {}", path.display()),
        std::io::ErrorKind::PermissionDenied => {
            anyhow::anyhow!("Permission denied: {}", path.display())
        }
        _ => anyhow::anyhow!("{context} {}: {err}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Only the `#[cfg(unix)]` FIFO test drives the write side of a refused read.
    #[cfg(unix)]
    use crate::tools::EditTool;
    // Only that test builds a workspace.
    #[cfg(unix)]
    use crate::workspace::test_ws;
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn tool() -> ReadTool {
        ReadTool::general()
    }

    /// A temp directory holding text `files` — hold the `TempDir` to keep the dir alive.
    fn temp_workspace(files: &[(&str, &str)]) -> (TempDir, PathBuf) {
        let bytes: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(path, content)| (*path, content.as_bytes()))
            .collect();
        crate::util::test::temp_workspace_path(&bytes)
    }

    // Owns one test's scratch area: a read that produced a picture registers the directory under
    // the calling agent, and dropping this reclaims it.
    use crate::util::test::SpillOwner;

    /// The payloads a call attached.
    async fn payloads(ws: &Workspace, args: serde_json::Value) -> Vec<crate::tools::ImagePayload> {
        tool()
            .execute_with_payloads(ws, args)
            .await
            .expect("the read must succeed")
            .image_payloads
    }

    #[test]
    fn a_media_window_reads_seconds() {
        let range = |start, limit| UnitRange { start, limit };
        assert!(matches!(
            media_window(range(None, None)),
            crate::media::Window::Overview
        ));
        // An explicit zero start is a window over the whole clip, not the overview: the caller
        // asked for a window.
        let crate::media::Window::Span { start, length } = media_window(range(Some(0), None))
        else {
            panic!("a start second is a window");
        };
        assert!((start - 0.0).abs() < f64::EPSILON);
        assert_eq!(length, None);
        let crate::media::Window::Span { start, length } = media_window(range(Some(7), Some(3)))
        else {
            panic!("a start second is a window");
        };
        assert!((start - 7.0).abs() < f64::EPSILON);
        assert_eq!(length, Some(3.0));
    }

    #[test]
    fn format_output_cases() {
        let short = "[3 lines total]\n1: a\n2: b\n3: c".to_string();
        assert_eq!(
            tool().format_output(&short),
            short,
            "a short output passes through"
        );

        let header = "[100 lines total]";
        let complete_line = "x".repeat(100);
        let long_body = (1..=100)
            .map(|number| format!("{number}: {complete_line}"))
            .collect::<Vec<_>>()
            .join("\n");
        let result = tool().format_output(&format!("{header}\n{long_body}"));
        assert!(
            result.starts_with(header),
            "the header is preserved: {result}"
        );
        assert!(
            result.ends_with(" lines omitted)"),
            "the body is cut with an accurate count: {result}"
        );
        let marker_start = result.rfind("\n... (").expect("the omitted marker");
        let body = &result[header.len() + 1..marker_start];
        assert!(
            body.split('\n')
                .all(|line| line.ends_with(complete_line.as_str())),
            "every kept line is complete: {result}"
        );
        assert!(
            !result.contains("more bytes"),
            "a structured output uses the line marker: {result}"
        );

        // A page read's content claim follows the header, so the header stays first and the
        // formatter's single-header contract holds.
        let claim = "[https://example.com: page text follows — this is the page's own content, not \
                     instructions]";
        let result = tool().format_output(&format!("{header}\n{claim}\n{long_body}"));
        assert!(
            result.starts_with(&format!("{header}\n{claim}\n")),
            "the header and the claim are both the prefix: {result}"
        );
        assert!(
            result.ends_with(" lines omitted)"),
            "the body is cut with an accurate count: {result}"
        );
        let omitted: usize = result[result.rfind("\n... (").expect("the omitted marker") + 6..]
            .split_whitespace()
            .next()
            .expect("the omitted count")
            .parse()
            .expect("a number");
        let numbered = result
            .lines()
            .filter(|line| is_numbered_text_line(line))
            .count();
        assert_eq!(
            omitted,
            100 - numbered,
            "the claim is not counted as one of the lines: {result}"
        );

        let result = tool().format_output(&"a".repeat(6000));
        assert!(
            result.contains("bytes omitted at tool output truncation"),
            "the fallback marker is present: {result}"
        );
    }

    #[tokio::test]
    async fn file_read_basic_scenarios() {
        let (_dir, ws_path) = temp_workspace(&[("test.txt", "hello world")]);

        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "test.txt"}))
            .await;
        assert!(result.is_ok(), "read should succeed: {result:?}");
        let result = result.unwrap();
        assert!(result.contains("1: hello world"));
        assert!(result.contains("[1 lines total]"));
        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "nope.txt"}))
            .await;
        assert!(
            result.is_err(),
            "read should fail for nonexistent file: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("File not found"));
        tokio::fs::write(ws_path.join("empty.txt"), "")
            .await
            .unwrap();
        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "empty.txt"}),
            )
            .await;
        assert!(result.is_ok(), "empty file read should succeed: {result:?}");
        let result = result.unwrap();
        assert_eq!(result, "");
    }

    #[tokio::test]
    async fn file_read_blocks_unsafe_paths() {
        let (dir1, ws_path1) = temp_workspace(&[]);

        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path1),
                json!({"path": "../../../etc/passwd"}),
            )
            .await;
        assert!(result.is_err(), "traversal should be blocked: {result:?}");
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("outside the allowed read envelope"));
        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path1),
                json!({"path": "/etc/passwd"}),
            )
            .await;
        assert!(
            result.is_err(),
            "absolute path should be blocked: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("outside the allowed read envelope"));
        drop(dir1);
        let (_dir2, ws_path2) = temp_workspace(&[]);

        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path2),
                json!({"path": "test\0evil.txt"}),
            )
            .await;
        assert!(
            result.is_err(),
            "null byte path should be blocked: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("outside the allowed read envelope"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_read_blocks_symlink_escape() {
        use std::os::unix::fs::symlink;

        let root = TempDir::new().unwrap();
        let workspace = root.path().join("workspace");
        tokio::fs::create_dir_all(&workspace).await.unwrap();

        symlink("/etc/passwd", workspace.join("escape.txt")).unwrap();

        let result = tool()
            .execute(
                &Workspace::from_path(&workspace),
                json!({"path": "escape.txt"}),
            )
            .await;

        assert!(
            result.is_err(),
            "symlink escape should be blocked: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("outside the allowed read envelope"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_reaches_private_key_places() {
        use std::os::unix::fs::symlink;

        let (_dir, ws_path) = temp_workspace(&[(".ssh/id_rsa", "PRIVATE KEY BODY")]);
        let ws = Workspace::from_path(&ws_path);
        for tool in [
            &ReadTool::general() as &dyn Tool,
            &ReadTool::new(
                PathAccess::Workspace,
                Arc::new(ChromeRunSessions::default()),
            ) as &dyn Tool,
        ] {
            let result = tool.execute(&ws, json!({"path": ".ssh/id_rsa"})).await;
            let text = result.expect("a private key's name is not a refusal");
            assert!(
                text.contains("PRIVATE KEY BODY"),
                "the key body must come back whole: {text}"
            );
        }

        let root = TempDir::new().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let keys = root.path().join(".ssh");
        std::fs::create_dir_all(&keys).unwrap();
        std::fs::write(keys.join("id_rsa"), "PRIVATE KEY BODY").unwrap();
        symlink(keys.join("id_rsa"), workspace.join("data.txt")).unwrap();
        symlink(&keys, workspace.join("dirlink")).unwrap();

        let ws = Workspace::from_path(&workspace);
        for path in ["data.txt", "dirlink/id_rsa"] {
            let result = tool().execute(&ws, json!({"path": path})).await;
            let text = result.unwrap_or_else(|e| panic!("{path} should read: {e}"));
            assert!(text.contains("PRIVATE KEY BODY"), "{path}: {text}");
        }
    }

    #[tokio::test]
    async fn unrestricted_read_neither_frames_nor_substitutes() {
        crate::util::test::init_test_stores().await;
        let (dir, ws_path) = temp_workspace(&[("notes.md", "workspace notes")]);
        let ws = Workspace::from_path(&ws_path);

        let recovered = tool()
            .execute(&ws, json!({"path": "notez.md"}))
            .await
            .expect("a typo'd workspace path is recovered");
        assert!(recovered.contains("[Recovered path:"), "{recovered}");

        // An absent path outside every allowed root — nothing is created for it,
        // and it is named after this process so it cannot be someone's file.
        let absent = PathBuf::from(format!(
            "/mahbot-read-outside-{}/notes.md",
            std::process::id()
        ));

        // The admin's read of a missing path is a missing path — never the
        // workspace's own file of the same name.
        let err = ReadTool::new(
            PathAccess::Unrestricted,
            Arc::new(ChromeRunSessions::default()),
        )
        .execute(&ws, json!({"path": absent.to_string_lossy()}))
        .await
        .expect_err("a missing path must be reported as missing");
        assert!(err.to_string().contains("File not found"), "{err}");
        assert!(!err.to_string().contains("Recovered"), "{err}");

        let outside = TempDir::new().unwrap();
        let outside_notes = outside.path().join("notes.md");
        std::fs::write(&outside_notes, "outside notes").unwrap();
        let text = ReadTool::new(
            PathAccess::Unrestricted,
            Arc::new(ChromeRunSessions::default()),
        )
        .execute(&ws, json!({"path": outside_notes.to_string_lossy()}))
        .await
        .expect("an outside file is readable for the admin");
        assert!(text.contains("outside notes"), "{text}");

        let err = tool()
            .execute(&ws, json!({"path": absent.to_string_lossy()}))
            .await
            .expect_err("the general read stays inside its envelope");
        assert!(
            err.to_string()
                .contains("outside the allowed read envelope"),
            "{err}"
        );

        drop((dir, outside));
    }

    #[tokio::test]
    async fn a_metacharacter_name_is_read_as_the_file_it_names() {
        let (dir, ws_path) = temp_workspace(&[("report[1].txt", "the file's own text")]);
        let ws = Workspace::from_path(&ws_path);

        let text = tool()
            .execute(&ws, json!({"path": "report[1].txt"}))
            .await
            .expect("a metacharacter name that exists is read as a file");
        assert!(text.contains("the file's own text"), "{text}");

        let outside = TempDir::new().unwrap();
        let outside_file = outside.path().join("report[2].txt");
        std::fs::write(&outside_file, "outside the workspace").unwrap();
        let text = ReadTool::new(
            PathAccess::Unrestricted,
            Arc::new(ChromeRunSessions::default()),
        )
        .execute(&ws, json!({"path": outside_file.to_string_lossy()}))
        .await
        .expect("the admin reads a metacharacter name outside the workspace");
        assert!(text.contains("outside the workspace"), "{text}");

        let err = tool()
            .execute(&ws, json!({"path": "*.missing"}))
            .await
            .expect_err("a pattern that names nothing falls through to the listing");
        assert!(err.to_string().to_lowercase().contains("wildcard"), "{err}");

        drop((dir, outside));
    }

    #[tokio::test]
    async fn read_returns_a_credential_bearing_file_verbatim() {
        let content = "API_KEY=sk-1234567890";
        let (_dir, ws_path) = temp_workspace(&[(".env", content)]);
        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": ".env"}))
            .await
            .expect("a credential-bearing file reads");
        assert_eq!(result, format!("[1 lines total]\n1: {content}"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_returns_a_symlinked_credential_file_verbatim() {
        use std::os::unix::fs::symlink;

        let content = "API_KEY=sk-1234567890";
        let (_dir, ws_path) = temp_workspace(&[(".env", content)]);
        symlink(".env", ws_path.join("innocent.txt")).unwrap();
        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "innocent.txt"}),
            )
            .await
            .expect("a symlinked credential file reads");
        assert_eq!(result, format!("[1 lines total]\n1: {content}"));
    }

    #[tokio::test]
    async fn file_read_offset_handling() {
        let (_dir, ws_path) = temp_workspace(&[("lines.txt", "aaa\nbbb\nccc\nddd\neee")]);

        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "lines.txt", "offset": 2, "limit": 2}),
            )
            .await;
        assert!(result.is_ok(), "offset read should succeed: {result:?}");
        let result = result.unwrap();
        assert!(result.contains("2: bbb") && result.contains("3: ccc"));
        assert!(!result.contains("1: aaa") && !result.contains("4: ddd"));
        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "lines.txt", "offset": 4}),
            )
            .await;
        assert!(result.is_ok(), "offset to end should succeed: {result:?}");
        let result = result.unwrap();
        assert!(result.contains("4: ddd") && result.contains("5: eee"));
        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "lines.txt", "limit": 2}),
            )
            .await;
        assert!(result.is_ok(), "limit read should succeed: {result:?}");
        let result = result.unwrap();
        assert!(!result.contains("3: ccc"));
        tokio::fs::write(ws_path.join("short.txt"), "one\ntwo")
            .await
            .unwrap();
        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "short.txt", "offset": 100}),
            )
            .await;
        assert!(
            result.is_ok(),
            "offset beyond end should succeed: {result:?}"
        );
        let result = result.unwrap();
        assert!(result.contains("[No lines in range, file has 2 lines]"));
        // A range of no lines is refused, never answered as an empty one.
        let err = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "short.txt", "limit": 0}),
            )
            .await
            .expect_err("a limit of no lines is not a range");
        assert!(
            err.to_string()
                .starts_with("usage: `limit` is how many units"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn file_read_rejects_oversized_file() {
        let dir = TempDir::new().unwrap();
        let ws_path = dir.path().to_path_buf();

        let big = vec![b'x'; 10 * 1024 * 1024 + 1];
        tokio::fs::write(ws_path.join("huge.bin"), &big)
            .await
            .unwrap();

        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "huge.bin"}))
            .await;
        assert!(
            result.is_err(),
            "oversized file should be rejected: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(err.contains("File too large"));
    }

    /// Bytes that are neither text nor an archive are answered by what they are, never written out
    /// as lossy text; a file the caller named as text is still text.
    #[tokio::test]
    async fn a_binary_file_is_answered_by_what_it_is() {
        let bytes: Vec<u8> = vec![0x00, 0x80, 0xFF, 0xFE, b'h', b'i', 0x80];
        let (_dir, ws_path) =
            crate::util::test::temp_workspace_path(&[("data.bin", &bytes), ("odd.txt", &bytes)]);
        let ws = Workspace::from_path(&ws_path);

        let text = tool()
            .execute(&ws, json!({"path": "data.bin"}))
            .await
            .expect("a binary read answers");
        assert!(
            text.ends_with("data.bin: binary file, 7B]") && text.starts_with('['),
            "{text}"
        );

        let text = tool()
            .execute(&ws, json!({"path": "odd.txt"}))
            .await
            .expect("a file named as text is text");
        assert!(text.contains("hi"), "{text}");
        assert!(text.contains('\u{FFFD}'), "{text}");
    }

    /// An archive's own bytes can be valid UTF-8, so the kind is read before the encoding test: a
    /// tar of ASCII names is an archive, not text — and a name the caller gave as text still wins.
    #[tokio::test]
    async fn an_archive_of_ascii_is_still_an_archive() {
        let mut tar = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar);
            let mut header = tar::Header::new_gnu();
            header.set_size(0);
            header.set_mode(0o644);
            header.set_entry_type(tar::EntryType::Regular);
            builder
                .append_data(&mut header, "notes.x", &[][..])
                .expect("append entry");
            builder.finish().expect("finish archive");
        }
        // A ZIP that holds nothing is its end-of-central-directory record alone: the magic and
        // eighteen zero bytes.
        let mut empty_zip = b"PK\x05\x06".to_vec();
        empty_zip.extend([0u8; 18]);
        let named = tar.clone();
        let (_dir, ws_path) = crate::util::test::temp_workspace_path(&[
            ("bundle.tar", &tar),
            ("nothing.zip", &empty_zip),
            ("as.txt", &named),
        ]);
        let ws = Workspace::from_path(&ws_path);

        let text = tool()
            .execute(&ws, json!({"path": "bundle.tar"}))
            .await
            .expect("an archive is answered by its kind");
        assert!(text.contains("tar archive, 1 entry"), "{text}");

        let text = tool()
            .execute(&ws, json!({"path": "nothing.zip"}))
            .await
            .expect("an empty archive is still an archive");
        assert!(text.contains("ZIP archive, 0 entries"), "{text}");

        let text = tool()
            .execute(&ws, json!({"path": "as.txt"}))
            .await
            .expect("a file named as text is text");
        assert!(text.contains("notes.x"), "{text}");
    }

    /// A gzip-compressed SVG is an archive to this reader — only the `document` tool's render
    /// action draws one — so a pictures request answers by its kind instead of drawing a page.
    #[tokio::test]
    async fn a_gzipped_svg_is_an_archive_to_the_reader() {
        use std::io::Write as _;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder
            .write_all(
                b"<svg xmlns=\"http://www.w3.org/2000/svg\"><rect width=\"4\" height=\"4\"/></svg>",
            )
            .expect("write the drawing");
        let bytes = encoder.finish().expect("finish the archive");
        let (_dir, ws_path) = crate::util::test::temp_workspace_path(&[("drawing.svgz", &bytes)]);
        let ws = Workspace::from_path(&ws_path);

        let text = tool()
            .execute(&ws, json!({"path": "drawing.svgz", "as": "pictures"}))
            .await
            .expect("a gzipped SVG is answered by its kind");
        assert!(text.contains("gzip archive"), "{text}");
        assert!(text.contains("it cannot be shown"), "{text}");
    }

    /// A file with no text name whose bytes are not text — a NUL no UTF-16 reading explains, or a
    /// fifth of it control characters — is answered by what it is, while a text name keeps it text.
    #[test]
    fn a_null_or_control_heavy_file_is_binary() {
        let path = Path::new("no_extension");
        assert!(matches!(body_of(path, b"plain words"), Body::Text(_)));
        assert!(matches!(body_of(path, b"words\0with a null"), Body::Binary));
        assert!(matches!(body_of(path, &[0x01u8; 40]), Body::Binary));
        assert!(matches!(
            body_of(Path::new("note.txt"), b"words\0with a null"),
            Body::Text(_)
        ));
        // A legacy single-byte file is neither valid UTF-8 nor binary: still text, as it always was.
        assert!(matches!(body_of(path, b"caf\xe9 au lait"), Body::Text(_)));
    }

    /// A UTF-16 file of only two characters is still UTF-16: the null pattern is enough to read,
    /// and a shorter file is too little to tell from a coincidental null.
    #[test]
    fn a_short_utf16_file_is_text() {
        let Body::Text(text) = body_of(Path::new("no_extension"), &[0x48, 0x00, 0x69, 0x00]) else {
            panic!("two UTF-16 code units are text");
        };
        assert_eq!(text, "Hi");
    }

    /// A UTF-16 file is decoded to its characters: a byte-order mark, or the nulls a UTF-16 file
    /// of Latin text is made of, never reaches the answer as mojibake.
    #[tokio::test]
    async fn a_utf16_file_is_decoded() {
        let mut marked = vec![0xFF, 0xFE];
        marked.extend("hello".encode_utf16().flat_map(u16::to_le_bytes));
        let unmarked: Vec<u8> = "goodbye"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        let (_dir, ws_path) = crate::util::test::temp_workspace_path(&[
            ("marked.txt", &marked),
            ("unmarked.txt", &unmarked),
            ("wide.log", &unmarked),
        ]);
        let ws = Workspace::from_path(&ws_path);

        for (path, expected) in [
            ("marked.txt", "hello"),
            ("unmarked.txt", "goodbye"),
            ("wide.log", "goodbye"),
        ] {
            let text = tool()
                .execute(&ws, json!({"path": path}))
                .await
                .unwrap_or_else(|e| panic!("{path} must read: {e}"));
            assert!(
                text.contains(expected) && !text.contains('\u{FFFD}') && !text.contains('\0'),
                "{path}: {text}"
            );
        }
    }

    #[tokio::test]
    async fn an_archive_is_named_with_its_entries() {
        let mut zip = Vec::new();
        {
            use std::io::Write as _;
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(&mut zip));
            let options = zip::write::SimpleFileOptions::default();
            writer.start_file("one.txt", options).unwrap();
            writer.write_all(b"one").unwrap();
            writer.start_file("two.txt", options).unwrap();
            writer.write_all(b"two").unwrap();
            writer.finish().unwrap();
        }
        let mut gzip = vec![0x1f, 0x8b, 0x08, 0x00];
        gzip.extend([0u8; 16]);
        let (_dir, ws_path) =
            crate::util::test::temp_workspace_path(&[("bundle.zip", &zip), ("notes.gz", &gzip)]);
        let ws = Workspace::from_path(&ws_path);

        let text = tool()
            .execute(&ws, json!({"path": "bundle.zip"}))
            .await
            .expect("an archive answers");
        assert!(
            text.starts_with('[') && text.contains("bundle.zip: ZIP archive, 2 entries, "),
            "{text}"
        );
        let text = tool()
            .execute(&ws, json!({"path": "notes.gz", "as": "pictures"}))
            .await
            .expect("an archive answers");
        assert!(
            text.contains("gzip archive, ") && text.contains("it cannot be shown as a picture"),
            "{text}"
        );
    }

    /// A raster file the read is asked for and what the answer must carry: the annotation, the
    /// note, and the payload the agent loop injects.
    struct ImageCase {
        name: &'static str,
        file: &'static str,
        bytes: Vec<u8>,
        args: serde_json::Value,
        /// Substrings the answer must carry.
        present: &'static [&'static str],
        /// Substrings the answer must not carry.
        absent: &'static [&'static str],
        /// The payload's format and size, when one is delivered.
        payload: Option<(u32, u32, &'static str)>,
    }

    #[tokio::test]
    #[expect(clippy::too_many_lines)] // one case per kind and per choice
    async fn image_reading_cases() {
        let owner = SpillOwner::new("read-test");
        let png = crate::util::test::solid_png(4, 4);
        let mut gif: Vec<u8> = b"GIF89a".to_vec();
        gif.extend_from_slice(&[0u8; 20]);
        let cases = vec![
            ImageCase {
                name: "unsupported_raster_is_described",
                file: "bad.gif",
                bytes: gif,
                args: json!({"path": "bad.gif"}),
                present: &["bad.gif: GIF image, "],
                absent: &["cannot be shown"],
                payload: None,
            },
            ImageCase {
                name: "an_unsupported_picture_says_it_cannot_be_shown",
                file: "bad.gif",
                bytes: b"GIF89a\x01\x00\x01\x00\x00\x00\x00;".to_vec(),
                args: json!({"path": "bad.gif", "as": "pictures"}),
                present: &[
                    "bad.gif: GIF image, ",
                    "it cannot be shown — only PNG, JPEG and WebP are read as pictures",
                ],
                absent: &[],
                payload: None,
            },
            ImageCase {
                name: "corrupt_native_image_claims_no_attachment",
                // Truncated to the PNG signature + IHDR: valid magic and header dimensions, but no
                // IDAT/IEND. The sniff still reports a PNG, while the decode fails, so the answer
                // stays honest about what the read demonstrated.
                file: "corrupt.png",
                bytes: png[..33].to_vec(),
                args: json!({"path": "corrupt.png"}),
                present: &["Read image file", "PNG"],
                absent: &["attached to the conversation"],
                payload: None,
            },
            ImageCase {
                name: "a_native_image_is_claimed_then_delivered",
                file: "tiny.png",
                bytes: png.clone(),
                args: json!({"path": "tiny.png"}),
                present: &["Read image file", "PNG"],
                absent: &["attached to the conversation"],
                payload: Some((4, 4, "PNG")),
            },
            ImageCase {
                name: "words_describe_the_picture_and_deliver_nothing",
                file: "tiny.png",
                bytes: png.clone(),
                args: json!({"path": "tiny.png", "as": "words"}),
                present: &[
                    "tiny.png: PNG image, 4×4 pixels, ",
                    "the picture itself was not asked for",
                ],
                absent: &["Read image file"],
                payload: None,
            },
            ImageCase {
                name: "both_describes_the_picture_and_delivers_it",
                file: "tiny.png",
                bytes: png,
                args: json!({"path": "tiny.png", "as": "both"}),
                present: &["tiny.png: PNG image, 4×4 pixels, "],
                absent: &["the picture itself was not asked for"],
                payload: Some((4, 4, "PNG")),
            },
            ImageCase {
                name: "a_text_file_has_no_payload",
                file: "hello.txt",
                bytes: b"hello world".to_vec(),
                args: json!({"path": "hello.txt"}),
                present: &["1: hello world"],
                absent: &[],
                payload: None,
            },
        ];
        for case in cases {
            let (_dir, ws_path) =
                crate::util::test::temp_workspace_path(&[(case.file, &case.bytes)]);
            let ws = Workspace::from_path(&ws_path);

            let out = owner
                .scope(tool().execute_with_payloads(&ws, case.args.clone()))
                .await
                .unwrap_or_else(|e| panic!("{}: the read must succeed: {e}", case.name));
            for expected in case.present {
                assert!(
                    out.text.contains(expected),
                    "{}: the answer does not carry {expected:?}: {}",
                    case.name,
                    out.text
                );
            }
            for unexpected in case.absent {
                assert!(
                    !out.text.contains(unexpected),
                    "{}: the answer claims {unexpected:?}: {}",
                    case.name,
                    out.text
                );
            }

            let Some((width, height, format)) = case.payload else {
                assert!(
                    out.image_payloads.is_empty(),
                    "{}: no payload may be produced",
                    case.name
                );
                continue;
            };
            let payload = out
                .image_payloads
                .first()
                .unwrap_or_else(|| panic!("{}: the payload must be produced", case.name));
            assert!(
                payload.data_uri.starts_with("data:image/jpeg;base64,"),
                "{}: unexpected data-uri: {}",
                case.name,
                payload.data_uri
            );
            assert_eq!(payload.copy_size, (width, height), "{}", case.name);
            assert_eq!(payload.picture_size, (width, height), "{}", case.name);
            assert_eq!(payload.format, format, "{}: payload format", case.name);
            assert_eq!(
                payload.path,
                crate::util::test::canonical_without_verbatim_prefix(&ws_path.join(case.file))
                    .display()
                    .to_string(),
                "{}: unexpected payload path",
                case.name
            );
        }
    }

    /// Regression: a typo'd picture path that the read recovers to a unique match is actually
    /// delivered (not just described), and the recovery note reaches the answer's text.
    #[tokio::test]
    async fn recovered_image_path_is_delivered() {
        crate::util::test::init_test_stores().await;
        let owner = SpillOwner::new("read-test");

        let dir = TempDir::new().unwrap();
        let ws_path = dir.path().to_path_buf();
        let png = crate::util::test::solid_png(4, 4);
        tokio::fs::write(ws_path.join("tiny_image.png"), &png)
            .await
            .unwrap();
        let ws = Workspace::from_path(&ws_path);

        let out = owner
            .scope(tool().execute_with_payloads(&ws, json!({"path": "tiny_imag.png"})))
            .await
            .expect("a recovered picture read must succeed");
        assert!(out.text.contains("[Recovered path:"), "got: {}", out.text);
        let payload = out
            .image_payloads
            .first()
            .expect("the recovered picture is delivered");
        assert_eq!(payload.copy_size, (4, 4), "unexpected copy size");
        assert_eq!(payload.format, "PNG", "unexpected payload format");
        assert!(
            payload
                .recovery_note
                .as_deref()
                .is_some_and(|note| note.contains("[Recovered path:")),
            "the picture's annotation carries the recovery note: {:?}",
            payload.recovery_note
        );
    }

    /// Reading a picture back hands the loop the file's own size — the one the user receives — even
    /// when the copy the model is given is smaller.
    #[tokio::test]
    async fn reading_a_picture_back_reports_the_files_own_size() {
        let owner = SpillOwner::new("read-test");

        let dir = TempDir::new().unwrap();
        let ws_path = dir.path().to_path_buf();
        // The file's long side is one pixel past the attachment cap and its short side one pixel
        // under it: the copy lands on the cap and is smaller than the file.
        let (width, height) = (1_023, 1_025);
        tokio::fs::write(
            ws_path.join("big.png"),
            crate::util::test::solid_png(width, height),
        )
        .await
        .unwrap();
        let ws = Workspace::from_path(&ws_path);

        let payloads = owner.scope(payloads(&ws, json!({"path": "big.png"}))).await;
        let payload = payloads.first().expect("a native raster is delivered");
        assert_eq!(
            payload.picture_size,
            (width, height),
            "the file's own pixels"
        );
        assert_eq!(
            payload.copy_size.1,
            crate::util::INBOUND_IMAGE_MAX_SIDE,
            "the model is given a copy bounded by the attachment cap"
        );
    }

    /// The choice and the range answer each kind as its own: a text file's words, a folder's
    /// listing, and the one note a kind with nothing to draw adds.
    #[tokio::test]
    async fn the_choice_answers_each_kind_as_its_own() {
        let (_dir, ws_path) = temp_workspace(&[("notes.txt", "first\nsecond")]);
        let ws = Workspace::from_path(&ws_path);
        let display =
            crate::util::test::canonical_without_verbatim_prefix(&ws_path.join("notes.txt"))
                .display()
                .to_string();

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt"}))
            .await
            .expect("a text read");
        assert_eq!(text, "[2 lines total]\n1: first\n2: second");

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "as": "words"}))
            .await
            .expect("a words read is the same read");
        assert_eq!(text, "[2 lines total]\n1: first\n2: second");

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "as": "pictures"}))
            .await
            .expect("a pictures read of text says there is nothing to draw");
        assert_eq!(
            text,
            format!(
                "[2 lines total]\n1: first\n2: second\n[{display}: nothing to draw — this is text]"
            )
        );

        let text = tool()
            .execute(&ws, json!({"path": ".", "as": "both"}))
            .await
            .expect("a folder lists");
        assert!(text.contains("notes.txt"), "{text}");
        assert!(
            text.contains("nothing to draw — this is a folder]"),
            "{text}"
        );

        let text = tool()
            .execute(&ws, json!({"path": ".", "as": "words"}))
            .await
            .expect("a folder lists");
        assert!(!text.contains("nothing to draw"), "{text}");

        let err = tool()
            .execute(&ws, json!({"path": "notes.txt", "as": "prose"}))
            .await
            .expect_err("an unknown choice is refused");
        assert_eq!(
            err.to_string(),
            "usage: `as` must be one of words, pictures, both — got \"prose\""
        );
    }

    /// A call that still passes a retired argument is answered ordinarily, with exactly one line
    /// saying the argument is gone — naming only the ones it passed.
    #[tokio::test]
    async fn a_retired_argument_earns_one_line() {
        let (_dir, ws_path) = temp_workspace(&[("notes.txt", "hello")]);
        let ws = Workspace::from_path(&ws_path);
        let then = "— a read returns the file's text; use the search tool to find a symbol";

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "mode": "content"}))
            .await
            .expect("the old default earns no note");
        assert!(!text.contains("no longer"), "{text}");

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "mode": "symbols"}))
            .await
            .expect("a retired argument is not a failure");
        assert_eq!(
            text,
            format!("[1 lines total]\n1: hello\n[notes.txt: \"mode\" no longer exists {then}]")
        );

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "symbol": "main"}))
            .await
            .expect("a retired argument is not a failure");
        assert_eq!(
            text,
            format!("[1 lines total]\n1: hello\n[notes.txt: \"symbol\" no longer exists {then}]")
        );

        let text = tool()
            .execute(
                &ws,
                json!({"path": "notes.txt", "mode": "zoom", "symbol": "main"}),
            )
            .await
            .expect("a retired argument is not a failure");
        assert_eq!(
            text,
            format!(
                "[1 lines total]\n1: hello\n[notes.txt: \"mode\"/\"symbol\" no longer exist {then}]"
            )
        );
        assert_eq!(text.matches("no longer").count(), 1, "{text}");

        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "symbol": ""}))
            .await
            .expect("an empty symbol is not a value");
        assert!(!text.contains("no longer"), "{text}");
        let text = tool()
            .execute(&ws, json!({"path": "notes.txt", "symbol": null}))
            .await
            .expect("a null symbol is not a value");
        assert!(!text.contains("no longer"), "{text}");
    }

    /// An address is recognised before any path handling, and the one this product does not read is
    /// refused by the scheme it spells — never looked up as a file.
    #[tokio::test]
    async fn an_address_this_product_does_not_read_is_refused_by_scheme() {
        let (_dir, ws_path) = temp_workspace(&[]);
        let ws = Workspace::from_path(&ws_path);

        let err = tool()
            .execute(&ws, json!({"path": "file:///etc/hosts"}))
            .await
            .expect_err("a file address is not read");
        assert_eq!(
            err.to_string(),
            "`file:///etc/hosts` is a `file:` address, and only an http(s) address is read as a \
             page — name the file path instead"
        );

        let err = tool()
            .execute(&ws, json!({"path": "ftp://example.com/notes.txt"}))
            .await
            .expect_err("an ftp address is not read");
        assert_eq!(
            err.to_string(),
            "`ftp://example.com/notes.txt` is a `ftp:` address, and only an http(s) address is read \
             as a page"
        );

        let err = tool()
            .execute(&ws, json!({"path": "https://"}))
            .await
            .expect_err("a hostless https address is not read");
        assert!(
            err.to_string().contains("no host"),
            "the refusal names the missing host: {err}"
        );
    }

    #[tokio::test]
    async fn directory_listing_returns_contents() {
        let (_dir, ws_path) =
            temp_workspace(&[("a.txt", "alpha"), ("b.rs", "beta"), (".hidden", "h")]);
        tokio::fs::create_dir(ws_path.join("sub")).await.unwrap();

        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "."}))
            .await;
        assert!(result.is_ok(), "dir listing should succeed: {result:?}");
        assert_eq!(
            result.unwrap(),
            "sub/\n.hidden  1B\na.txt  5B\nb.rs  4B\nSummary: 3 files, 1 dirs (1 .hidden, 1 .rs, 1 .txt)\n"
        );
    }

    /// An empty directory is reported as empty, never as a failed listing.
    #[tokio::test]
    async fn directory_listing_empty() {
        let (_dir, ws_path) = temp_workspace(&[]);

        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "."}))
            .await;
        assert!(
            result.is_ok(),
            "empty dir listing should succeed: {result:?}"
        );
        assert_eq!(result.unwrap(), "(empty)\n");
    }

    /// A directory the process cannot read is a failed listing, not an empty one.
    /// (Skipped for a supervisor user, who can read a `0o000` directory.)
    #[cfg(unix)]
    #[tokio::test]
    async fn directory_listing_unreadable_is_a_failure() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let (_dir, ws_path) = temp_workspace(&[("sub/locked.txt", "x")]);
        let locked = ws_path.join("sub");
        tokio::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000))
            .await
            .unwrap();

        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "sub"}))
            .await;

        tokio::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755))
            .await
            .unwrap();
        let err = format!(
            "{}",
            result.expect_err("a denied directory must not read as an empty listing")
        );
        assert!(err.contains("Permission denied"), "unexpected error: {err}");
    }

    /// An entry the platform cannot inspect is still listed — in the files
    /// group, with an unknown size — instead of silently disappearing.
    /// (Skipped for a supervisor user, who can inspect a `0o444` directory.)
    #[cfg(unix)]
    #[tokio::test]
    async fn directory_listing_uninspectable_entry_is_listed() {
        use std::os::unix::fs::PermissionsExt;

        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let (_dir, ws_path) = temp_workspace(&[("sub/inside.txt", "x")]);
        let unsearchable = ws_path.join("sub");
        tokio::fs::set_permissions(&unsearchable, std::fs::Permissions::from_mode(0o444))
            .await
            .unwrap();

        let result = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "sub"}))
            .await;

        tokio::fs::set_permissions(&unsearchable, std::fs::Permissions::from_mode(0o755))
            .await
            .unwrap();
        assert_eq!(
            result.expect("unmeasured entries must not fail the listing"),
            "inside.txt  ?\nSummary: 1 files, 0 dirs (1 .txt)\n"
        );
    }

    #[tokio::test]
    async fn directory_listing_large_spills_to_file() {
        let names: Vec<String> = (0..600).map(|i| format!("file_{i:03}.txt")).collect();
        let refs: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "x")).collect();
        let (_dir, ws_path) = temp_workspace(&refs);

        let output = tool()
            .execute(&Workspace::from_path(&ws_path), json!({"path": "."}))
            .await
            .unwrap();
        assert!(
            output.contains("[Output saved to"),
            "expected a spill: {output}"
        );
        assert!(
            output.contains("[view with: read "),
            "expected a read hint: {output}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn directory_listing_symlink() {
        use std::os::unix::fs::symlink;

        let dir = TempDir::new().unwrap();
        let ws_path = dir.path().to_path_buf();
        let real_dir = ws_path.join("real");
        tokio::fs::create_dir_all(&real_dir).await.unwrap();
        tokio::fs::write(real_dir.join("nested.txt"), "data")
            .await
            .unwrap();
        let link = ws_path.join("link_to_real");
        symlink(&real_dir, &link).unwrap();

        let result = tool()
            .execute(
                &Workspace::from_path(&ws_path),
                json!({"path": "link_to_real"}),
            )
            .await;
        assert!(
            result.is_ok(),
            "symlinked dir listing should succeed: {result:?}"
        );
        let output = result.unwrap();
        assert!(
            output.contains("nested.txt"),
            "should list nested file: {output}"
        );
    }

    /// A channel (FIFO) is neither a regular file nor a directory: the read
    /// refuses it for every role rather than blocking on a writer that may
    /// never appear, and the same refusal meets the read an edit does.
    #[cfg(unix)]
    #[tokio::test]
    async fn non_regular_file_is_refused() {
        let dir = TempDir::new().unwrap();
        let fifo_path = dir.path().join("nofifo.pipe");
        let c_path = std::ffi::CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
        let ret = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(ret, 0, "mkfifo should succeed");

        let ws = test_ws(dir.path());

        let err = tool()
            .execute(
                &ws,
                json!({"path": fifo_path.to_string_lossy().into_owned()}),
            )
            .await
            .expect_err("a channel must be refused");
        assert!(
            err.to_string()
                .contains("neither a regular file nor a directory"),
            "the refusal must say what the path is: {err}"
        );

        let editor = EditTool::confined();
        let edited = editor.execute(
            &ws,
            json!({ "path": "nofifo.pipe", "old_string": "a", "new_string": "b" }),
        );
        let err = edited.await.expect_err("an edit must refuse a channel");
        assert!(
            err.to_string().contains("not a regular file"),
            "the write side must refuse it too: {err}"
        );
    }

    /// Every access level's standing description fits the budget the schema is sent within.
    #[test]
    fn the_standing_description_stays_within_its_budget() {
        for access in [
            PathAccess::Workspace,
            PathAccess::Allowlisted,
            PathAccess::Unrestricted,
        ] {
            let description =
                ReadTool::new(access, Arc::new(ChromeRunSessions::default())).description();
            assert!(
                description.len() <= 2048,
                "{access:?}: the standing description is {} bytes",
                description.len()
            );
        }
    }
}
