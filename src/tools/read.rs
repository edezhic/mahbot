//! The `read` tool: one reader for every kind a path can name — text, a folder, a picture, markup,
//! an http(s) address, a document container, media, an archive, a binary — as words, pictures or
//! both.
//!
//! [`reading`] is the one matrix: an address first (never a path), then a wildcard listing, the
//! resolution every read goes through, a directory, media, a document container, and the ordinary
//! reading. The tool and the command line both answer through it, so the two can never disagree
//! about what a file is or says; only the delivery differs.
//!
//! Not the document converter, the page renderer or the media timeline: this decides which of them
//! a file needs. Not the search tool either — a symbol in a file is found by searching.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::listing::{ListingEntry, format_listing, human_readable_size};
use super::path::PathAccess;
use super::string_property;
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
/// built: a guest Assistant is confined to its workspace, a pipeline role reaches the read
/// allowlist, the admin any path the shell could name. `chrome` is the run's own tracker, so a page
/// read uses its tab.
pub struct ReadTool {
    access: PathAccess,
    chrome: Arc<ChromeRunSessions>,
    /// A synthetic workspace bound at construction (the Manager's plans folder), overriding the
    /// call's workspace.
    bound: Option<Workspace>,
}

impl ReadTool {
    #[must_use]
    pub(crate) fn new(access: PathAccess, chrome: Arc<ChromeRunSessions>) -> Self {
        Self {
            access,
            chrome,
            bound: None,
        }
    }

    #[must_use]
    pub(crate) fn bound(mut self, ws: Workspace) -> Self {
        self.bound = Some(ws);
        self
    }

    #[cfg(test)]
    #[must_use]
    pub fn general() -> Self {
        Self::new(
            PathAccess::Allowlisted,
            Arc::new(ChromeRunSessions::default()),
        )
    }
}

pub(super) struct Picture {
    pub(super) path: PathBuf,
    pub(super) source: crate::tools::ImagePayloadSource,
    pub(super) note: Option<String>,
    /// A prebuilt payload (a video's frame grid): delivered as it is unless a conversion rebuilds
    /// it from the converted file — re-encoding an unconverted grid would downscale it.
    pub(super) payload: Option<crate::tools::ImagePayload>,
}

pub(super) struct Reading {
    pub(super) text: String,
    pub(super) pictures: Vec<Picture>,
    pub(super) notes: Vec<String>,
    /// The text is the file's own content (extracted text, a page's, markup, numbered lines) rather
    /// than a claim the picture's annotation replaces.
    pub(super) text_is_content: bool,
    /// The text must reach the model whole: a media timeline is not lines, and the budget would cut
    /// it mid-clip.
    pub(super) preserve_text: bool,
    /// Part of the reading was lost (the document reader failed on every page, say). Read by the
    /// command line's answer only.
    pub(super) partial: bool,
    /// The typo-recovery note, beside the text rather than inside it, so an answer whose claim the
    /// annotation replaces still carries it.
    pub(super) recovery_note: Option<String>,
}

impl Reading {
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

    fn recovered(mut self, note: Option<&str>) -> Self {
        self.recovery_note = note.map(str::to_owned);
        self
    }
}

pub(super) struct Ask<'a> {
    pub(super) path: &'a str,
    pub(super) wanted: Wanted,
    pub(super) range: UnitRange,
    /// The page to draw: a drawing ask, whatever `as` says.
    pub(super) page: Option<u64>,
    /// How a produced picture is written back: the format and the pixel size it is resized to.
    pub(super) format: Option<PictureFormat>,
    pub(super) size: Option<(u32, u32)>,
}

/// The picture format a drawing is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PictureFormat {
    Png,
    Jpeg,
    Webp,
}

impl PictureFormat {
    fn parse(value: &str) -> anyhow::Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "jpeg" | "jpg" => Ok(Self::Jpeg),
            "webp" => Ok(Self::Webp),
            other => {
                anyhow::bail!("usage: `format` must be one of png, jpeg, webp — got \"{other}\"")
            }
        }
    }

    const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Jpeg => "JPEG",
            Self::Webp => "WEBP",
        }
    }
}

impl Ask<'_> {
    fn asks_conversion(&self) -> bool {
        self.format.is_some() || self.size.is_some()
    }
}

/// Parse a call's arguments into an [`Ask`]. `as` is the three-value choice; an unknown value is
/// refused naming the three. A `limit` of zero is refused here, once.
pub(super) fn ask_of(args: &serde_json::Value) -> anyhow::Result<Ask<'_>> {
    let page = super::get_opt_u64(args, "page")?;
    let mut range = UnitRange {
        start: super::get_opt_u64(args, "offset")?,
        limit: super::get_opt_u64(args, "limit")?,
    };
    if range.limit == Some(0) {
        anyhow::bail!(
            "usage: `limit` is how many units to read — lines, pages, sheets, slides or seconds, \
             by file — and at least 1"
        );
    }
    // A page names a drawing: the one page is both the range and the ask.
    if let Some(page) = page {
        anyhow::ensure!(page >= 1, "usage: `page` is 1-based");
        range = UnitRange {
            start: Some(page),
            limit: Some(1),
        };
    }
    let format = super::get_opt_str(args, "format")
        .map(PictureFormat::parse)
        .transpose()?;
    let size = super::get_opt_str(args, "size")
        .map(parse_size)
        .transpose()?;
    Ok(Ask {
        path: super::get_str(args, "path")?,
        wanted: if page.is_some() {
            Wanted::Pictures
        } else {
            wanted_of(args)?
        },
        range,
        page,
        format,
        size,
    })
}

/// The largest edge a `size` may name, in pixels.
const MAX_SIZE_EDGE: u32 = 8192;

/// The largest picture a `size` may name, in pixels: 16 MP is still above a 300 dpi A4 page's
/// 8.7 MP.
const MAX_SIZE_PIXELS: u32 = 16 * 1024 * 1024;

/// The working set one conversion may reach. `resize_exact` holds the decoded source (four bytes a
/// pixel), its vertical pass in `f32` (sixteen bytes per source-width × target-height) and the
/// result (four bytes a target pixel) at once, so the cost is set by the source as much as by the
/// requested size: a 16 MP picture resized to 16 MP already peaks at ~400 MB. Past this the
/// conversion refuses before the source is decoded, instead of asking for the allocation.
const CONVERSION_BUDGET_BYTES: u64 = 512 * 1024 * 1024;
/// The bytes one conversion of `source` to `target` holds at its peak. `resize_exact` samples
/// vertically first, so its `f32` pass is `source.0` × `target.1`.
fn conversion_bytes(source: (u32, u32), target: (u32, u32)) -> u64 {
    let source_pixels = u64::from(source.0) * u64::from(source.1);
    let pass = u64::from(source.0) * u64::from(target.1);
    let target_pixels = u64::from(target.0) * u64::from(target.1);
    source_pixels * 4 + pass * 16 + target_pixels * 4
}

/// `WxH`, both positive and within the pixel budget.
fn parse_size(value: &str) -> anyhow::Result<(u32, u32)> {
    let (width, height) = value
        .split_once(['x', 'X'])
        .ok_or_else(|| anyhow::anyhow!("usage: `size` is `<width>x<height>`, e.g. 1200x800"))?;
    let width: u32 = width
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("usage: `size` width is not a whole number"))?;
    let height: u32 = height
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("usage: `size` height is not a whole number"))?;
    anyhow::ensure!(
        width > 0 && height > 0,
        "usage: `size` needs a positive width and height"
    );
    anyhow::ensure!(
        width <= MAX_SIZE_EDGE && height <= MAX_SIZE_EDGE,
        "usage: `size` is capped at {MAX_SIZE_EDGE} pixels in either dimension — {width}x{height} \
         is over it"
    );
    anyhow::ensure!(
        width.saturating_mul(height) <= MAX_SIZE_PIXELS,
        "usage: `size` is capped at {} megapixels in total — {width}x{height} is over it",
        MAX_SIZE_PIXELS / (1024 * 1024)
    );
    Ok((width, height))
}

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

/// Only `pictures` and `both` ask for one, so a text read pays nothing for the markup test.
const fn wants_pictures(wanted: Wanted) -> bool {
    matches!(wanted, Wanted::Pictures | Wanted::Both)
}

/// One of the reader's own notes: `[<path as displayed>: <what it says>]` — the envelope every note
/// shares.
pub(super) fn note_line(display: &str, body: impl std::fmt::Display) -> String {
    format!("[{display}: {body}]")
}

fn nothing_to_draw(display: &str, wanted: Wanted, what: &str) -> Vec<String> {
    if wants_pictures(wanted) {
        vec![note_line(display, format!("nothing to draw — {what}"))]
    } else {
        Vec::new()
    }
}

fn cannot_be_shown(display: &str, wanted: Wanted) -> Vec<String> {
    if wants_pictures(wanted) {
        vec![note_line(display, "it cannot be shown as a picture")]
    } else {
        Vec::new()
    }
}

/// How a reading is delivered: three named modes, so a caller cannot silently flip the picture cap,
/// the text budget or file writing.
#[derive(Clone, Copy, Debug)]
pub(super) enum Delivery {
    Conversation { picture_cap: usize },
    Files,
    Attach,
}

impl Delivery {
    pub(super) fn picture_cap(self) -> Option<usize> {
        match self {
            Self::Conversation { picture_cap } => Some(picture_cap),
            Self::Files | Self::Attach => None,
        }
    }

    pub(super) fn bounded_text(self) -> bool {
        matches!(self, Self::Conversation { .. })
    }

    pub(super) fn writes_files(self) -> bool {
        matches!(self, Self::Files)
    }
}

/// The one matrix: what `ask` names, read as one [`Reading`]. `out_dir` takes every picture the
/// reading produces — the tool's per-call scratch area or the command line's destination — and
/// `delivery` says how the answer is delivered.
pub(super) async fn reading(
    ws: &Workspace,
    ask: &Ask<'_>,
    access: PathAccess,
    chrome: &Arc<ChromeRunSessions>,
    out_dir: &Path,
    delivery: Delivery,
) -> anyhow::Result<Reading> {
    // An address is recognised before any path handling: it is never resolved or opened as a file,
    // and a scheme this product does not read is refused by name.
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

/// The refusal for an address this product does not read: the scheme is named, so a caller who
/// spelled `file://` knows which part is wrong.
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

/// The refusal a plans-bound read gives an address: never fetched, never a page.
fn plans_http_refusal(path: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "forbidden: cannot read {path}: addresses (http(s) included) are not readable through \
         this tool — its paths are confined to the plans folder"
    )
}

/// What a resolved path is, in the matrix's order: directory listed, media read as media, document
/// converted, else the ordinary read.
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
        // command line writes it whole.
        let text = list_directory(path, delivery.bounded_text()).await?;
        return Ok(listing_reading(
            &display,
            text,
            ask.wanted,
            "this is a folder",
        ));
    }
    // A video or a recording is read because it is one: neither the text size gate nor the output
    // budget applies.
    if crate::media::is_media_path(path) {
        return media_reading(path, ask, out_dir, delivery.writes_files()).await;
    }
    // The container's own detection, before the text gate: a document is accepted up to the
    // converter's 50 MB ceiling, not the read's 10 MB.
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

/// A listing — a directory's or a wildcard's — as a reading: the listing, and the note that there
/// is nothing in it to draw. `what` names it.
fn listing_reading(display: &str, text: String, wanted: Wanted, what: &str) -> Reading {
    Reading {
        notes: nothing_to_draw(display, wanted, what),
        ..Reading::words(text)
    }
}

/// A media read: a video's timeline with its frame grids, or a recording's transcript. `offset` is
/// the start second and `limit` how many — not lines. `write_files` is the command line's delivery.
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
        // A recording has no frames, so there is nothing a picture could be; its transcript is a
        // timeline the budget would cut mid-clip.
        return Ok(Reading {
            notes: nothing_to_draw(&display, ask.wanted, "a recording has no frames"),
            preserve_text: true,
            ..Reading::words(media.text)
        });
    }
    let grids = if ask.wanted == Wanted::Words {
        Vec::new()
    } else {
        media.pictures().await
    };
    let mut pictures = Vec::with_capacity(grids.len());
    let count = grids.len();
    let write_grids = write_files || ask.asks_conversion();
    for (index, grid) in grids.into_iter().enumerate() {
        let picture = out_dir.join(format!("frame_grid_{}.jpg", index + 1));
        // The grid's own data URI is what the model gets; the file is for the command line and
        // for a conversion the call asked for — re-encoding an unconverted grid would downscale
        // it.
        if write_grids {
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
        // A pictures-only read with grids drops the timeline — the annotations say what they hold.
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

/// The window a media read covers: neither argument means the whole clip at overview density;
/// either does, so `offset: 0` alone reads the whole clip.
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

fn data_uri_bytes(uri: &str) -> Option<Vec<u8>> {
    let (_, payload) = uri.split_once("base64,")?;
    base64::Engine::decode(&base64::engine::general_purpose::STANDARD, payload).ok()
}

enum SniffedImage {
    Native { label: String },
    Unsupported { label: String },
}

/// Cheap magic-sniff `bytes` for a raster image; `None` for non-images (SVG, text, binary), which
/// keep the text path. No decode.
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

/// A picture file as a reading: a native raster is delivered as the picture unless only words were
/// asked for; any other format is described, never decoded.
fn image_reading(path: &Path, bytes: &[u8], wanted: Wanted) -> Option<Reading> {
    let display = path.display().to_string();
    let dimensions = image_dimensions(bytes);
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    match sniff_read_image(bytes)? {
        SniffedImage::Native { label } => Some(match wanted {
            Wanted::Words => Reading {
                notes: vec![note_line(&display, "the picture itself was not asked for")],
                text_is_content: false,
                ..Reading::words(image_description(&display, &label, dimensions, size))
            },
            // The claim is deliberately neutral: the agent loop appends the 'attached' qualifier,
            // with the post-EXIF size, from the payload it injects.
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

/// A picture's pixel size from its header alone — never a full decode.
fn image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?
        .into_dimensions()
        .ok()
}

enum Body {
    Text(String),
    Archive(ArchiveKind),
    /// Bytes that are neither text nor an archive: reported as what they are, never written out as
    /// lossy text.
    Binary,
}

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

    /// How many entries it holds; `None` for a gzip stream and for one this reader cannot walk.
    fn entries(self, bytes: &[u8]) -> Option<usize> {
        match self {
            Self::Zip => zip::ZipArchive::new(std::io::Cursor::new(bytes))
                .ok()
                .map(|archive| archive.len()),
            Self::Tar => tar_entries(bytes),
            Self::Gzip => None,
        }
    }

    /// The archive its leading bytes name — an empty ZIP is only its end-of-directory record.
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

fn tar_entries(bytes: &[u8]) -> Option<usize> {
    let mut archive = tar::Archive::new(std::io::Cursor::new(bytes));
    Some(archive.entries().ok()?.filter_map(Result::ok).count())
}

/// Extensions drawn as a page when pictures were asked for; a gzipped SVG reads as its archive.
const MARKUP_EXTENSIONS: &[&str] = &["svg", "html", "htm"];

/// What the bytes say a file is, in the order the rules need: a text name the caller gave wins over
/// the byte tests, UTF-16 is decoded rather than passed as mojibake, a recognised archive is its
/// kind.
fn body_of(path: &Path, bytes: &[u8]) -> Body {
    // A background shell session's own output file is a program's output, read the way the shell
    // reads it — no guess at an encoding.
    if let Some(text) = super::shell::decode_session_output(path, bytes) {
        return Body::Text(text);
    }
    // UTF-16 before the encoding test: Latin text in UTF-16 is valid UTF-8 with a NUL between every
    // character, so the mark or the nulls tell them apart.
    if let Some(text) = utf16_text(bytes) {
        return Body::Text(text);
    }
    let named_text = crate::util::has_extension(path, crate::util::PLAIN_TEXT_EXTENSIONS);
    // A name the caller gave as text wins over both tests below: a `.txt` of a legacy code page is
    // still read as text.
    if !named_text {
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
    Body::Text(String::from_utf8_lossy(bytes).into_owned())
}

/// Whether bytes with no text name are not text: a NUL no UTF-16 reading explained, or more than
/// one byte in twenty a control character.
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

/// The text a UTF-16 file holds, or `None` when the bytes are not UTF-16: a byte-order mark says so
/// outright, otherwise one side of every character is a null.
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

/// Whether a file is a page this product draws: an SVG or HTML file, by extension or by its first
/// bytes. Only asked when pictures were wanted.
fn drawable(path: &Path, bytes: &[u8]) -> bool {
    if crate::util::has_extension(path, MARKUP_EXTENSIONS) {
        return true;
    }
    if super::render::is_html_document(bytes, path) {
        return true;
    }
    let markup = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let start = markup.trim_ascii_start();
    // A drawing is named by its root element, wherever a declaration or a comment comes first — but
    // not every XML document is a drawing.
    start
        .get(..4)
        .is_some_and(|tag| tag.eq_ignore_ascii_case(b"<svg"))
        || (start.starts_with(b"<?xml")
            && markup
                .get(..512)
                .is_some_and(|head| head.windows(4).any(|window| window == b"<svg")))
}

/// The ordinary read of a file that is neither media, a picture nor a document: its source or
/// windowed text, the page it draws, or what it is.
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
        return Ok(Reading::page_drawn(&display, drawn?));
    }
    // `both` asked for the source too, so a page that cannot be drawn — no browser helper, say —
    // costs the picture and not the reading.
    let (pictures, notes) = match drawn {
        Ok(picture) => (vec![picture], Vec::new()),
        Err(error) => (Vec::new(), vec![note_line(&display, format!("{error:#}"))]),
    };
    let source = match body_of(path, bytes) {
        Body::Text(text) => text,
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

/// Write one drawn page into `out_dir` as the picture a reading delivers: the renderer's PNG under
/// the call's own file name, `source` naming which part of the product drew it.
async fn page_picture(
    out_dir: &Path,
    name: String,
    bytes: &[u8],
    source: crate::tools::ImagePayloadSource,
) -> anyhow::Result<Picture> {
    ensure_out_dir(out_dir).await?;
    let path = out_dir.join(name);
    tokio::fs::write(&path, bytes)
        .await
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(Picture {
        path,
        source,
        note: None,
        payload: None,
    })
}

/// Draw `requested` — a markup file or an address — into `out_dir` as the picture a reading
/// delivers. An address is captured in `chrome`'s run tab.
pub(super) async fn rendered_page(
    ws: &Workspace,
    access: PathAccess,
    requested: &str,
    out_dir: &Path,
    chrome: Option<&Arc<ChromeRunSessions>>,
) -> anyhow::Result<Picture> {
    let png = super::render::picture(ws, access, requested, None, chrome).await?;
    page_picture(
        out_dir,
        rendered_name(requested),
        &png,
        crate::tools::ImagePayloadSource::Generated,
    )
    .await
}

fn rendered_name(requested: &str) -> String {
    let name = crate::util::file_name_or_path(requested);
    let stem = name
        .rsplit_once('.')
        .filter(|(stem, _)| !stem.is_empty())
        .map_or(name, |(stem, _)| stem);
    format!("{}.png", super::document::sanitize_base(Some(stem), "page"))
}

/// The per-call area a reading writes its pictures into, created by the reading that first needs
/// it: no picture, no disk.
async fn ensure_out_dir(out_dir: &Path) -> anyhow::Result<()> {
    tokio::fs::create_dir_all(out_dir)
        .await
        .with_context(|| format!("failed to create {}", out_dir.display()))
}

/// The directory this call's pictures go in: a workspace-only read cannot open a temp path, so its
/// artifacts go somewhere it can reach. Nothing is created here.
fn artifact_dir(ws: &Workspace, access: PathAccess) -> PathBuf {
    let parent = match access {
        PathAccess::Workspace => ws.as_path().join(crate::users::UPLOADS_DIR),
        // A plans read never writes scratch into the plans folder (or the project).
        PathAccess::Plans => {
            crate::tools::shell::agent_temp_dir().unwrap_or_else(std::env::temp_dir)
        }
        PathAccess::Allowlisted | PathAccess::Unrestricted => crate::tools::shell::agent_temp_dir()
            .unwrap_or_else(|| ws.as_path().join(crate::users::UPLOADS_DIR)),
    };
    parent.join(format!("read_{:016x}", rand::random::<u64>()))
}

/// Hand a call's scratch area to the run when it holds anything — a drawn page or a converted
/// picture stays readable until the run ends — and remove it when the call wrote nothing.
async fn keep_scratch(dir: PathBuf) -> PathBuf {
    if tokio::fs::metadata(&dir).await.is_ok() {
        crate::tools::shell::record_spill_owner(dir.clone());
    }
    let _ = tokio::fs::remove_dir(&dir).await;
    dir
}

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

/// Resolve a read's `path` to a file it should open — the one resolution every read goes through.
/// When the literal path does not exist (and only then) a single high-confidence filename match is
/// recovered, so a typo'd picture is still attached; the result keeps the original `path`.
///
/// The error is the one the tool shows: the failure, with the `Did you mean:` candidates appended
/// when the search found several.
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
        // reaches the whole machine, so a path that is not there is missing, not a same-named
        // workspace file.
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
            "path": string_property(path_desc),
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
            },
            "page": {
                "type": "integer",
                "description": "Draw this page of a document or a PDF and return it as a picture; a deck's slides are its pages.",
                "minimum": 1
            },
            "format": {
                "type": "string",
                "enum": ["png", "jpeg", "webp"],
                "description": "The format a produced picture is written in (default: png)."
            },
            "size": string_property(
                "Resize a produced picture to `<width>x<height>`: at most 8192 in either dimension \
                 and 16 megapixels in total, written into the call's scratch area, never beside \
                 the picture read."
            )
        }),
        &["path"],
    )
}

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &'static str {
        "read"
    }

    fn description(&self) -> String {
        // The path boundary, in the wording of this read's own access level — one skeleton, so the
        // statements cannot drift.
        let path_policy = crate::prompt::load_prompt(match self.access {
            PathAccess::Workspace => "tool/read_paths_workspace.md",
            PathAccess::Plans => "tool/read_paths_plans.md",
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
            PathAccess::Plans => "Path to the file or directory within the plans folder.",
            PathAccess::Allowlisted | PathAccess::Unrestricted => {
                "Path to the file or directory, or an http(s) address."
            }
        })
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> anyhow::Result<String> {
        let ws = self.bound.as_ref().unwrap_or(ws);
        let ask = ask_of(&args)?;
        let (reading, _dir) = self.read(ws, &ask).await?;
        Ok(Self::answer(reading, &ask, None))
    }

    fn format_output(&self, output: &str) -> String {
        if output.len() <= TOOL_OUTPUT_BUDGET_BYTES {
            return output.to_string();
        }

        // The line-count header is the answer's own claim about how many lines follow, and the
        // reader always puts it first. A first line that is no header is not a text answer and
        // takes the generic cut.
        let Some((header, body)) = output.split_once('\n') else {
            return crate::util::truncate_tool_output(output);
        };
        let expected = parse_header_line_count(header);
        if expected == 0 {
            return crate::util::truncate_tool_output(output);
        }

        let marker_budget = format!("\n{}", omitted_lines(expected, "omitted")).len();
        let body_budget = TOOL_OUTPUT_BUDGET_BYTES.saturating_sub(header.len() + marker_budget + 1);

        let cut = body.floor_char_boundary(body_budget.min(body.len()));
        let last_nl = body[..cut].rfind('\n').unwrap_or(cut);
        let kept_body = &body[..last_nl];

        let kept = if kept_body.is_empty() {
            0
        } else {
            // Count only the numbered lines the header counts: a page's content claim and the
            // reader's notes sit in the body too.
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

    /// The read's answer is one [`Reading`] whatever the kind, so its text and pictures are built
    /// in one pass and cannot disagree.
    async fn execute_with_payloads(
        &self,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<crate::tools::ToolOutput> {
        let ws = self.bound.as_ref().unwrap_or(ws);
        let ask = ask_of(&args)?;
        let (mut reading, dir) = self.read(ws, &ask).await?;
        let text_is_content = reading.text_is_content;
        let preserve_text = reading.preserve_text;
        let pictures = std::mem::take(&mut reading.pictures);
        let (mut image_payloads, unattached) = attach(pictures).await;
        // The claim text is replaced by the picture's annotation, so the call's own notes must ride
        // the annotation.
        if !text_is_content {
            Self::carry_call_notes(&mut image_payloads, &reading);
        }
        let text = Self::answer(reading, &ask, Some((&dir, unattached)));
        Ok(crate::tools::ToolOutput {
            text,
            image_payloads,
            text_is_content,
            preserve_text,
        })
    }
}

impl ReadTool {
    /// One call's reading and the scratch area it may have written into: reclaimed when empty,
    /// handed to the run when not, so a named picture stays readable until the run ends.
    async fn read(&self, ws: &Workspace, ask: &Ask<'_>) -> anyhow::Result<(Reading, PathBuf)> {
        if self.access == PathAccess::Plans {
            crate::plans::ensure_bound(ws).await?;
            if crate::util::http::address_of(ask.path).is_some() {
                return Err(plans_http_refusal(ask.path));
            }
        }
        let dir = artifact_dir(ws, self.access);
        // A page ask is a drawing: the renderer covers every family a page can be drawn from —
        // SVG, HTML, an address, a PDF and every Office package — and the page comes back the way
        // a picture does, written into the call's scratch area and nowhere near the project.
        let mut reading = if let Some(page) = ask.page {
            let drawn = drawn_page(ws, self.access, &self.chrome, ask.path, page, &dir).await?;
            Reading::page_drawn(ask.path, drawn)
        } else {
            reading(
                ws,
                ask,
                self.access,
                &self.chrome,
                &dir,
                Delivery::Conversation {
                    picture_cap: crate::document::MAX_READ_PICTURES,
                },
            )
            .await?
        };
        // A conversion lands in the same scratch area, so it is asked for before the area is
        // handed on: the run reclaims what it holds when it ends.
        apply_picture_options(&mut reading, ask, &dir).await?;
        Ok((reading, keep_scratch(dir).await))
    }

    /// The text one call answers with: the reading's own text, its notes, and where an
    /// unencodable picture was left. Notes are worded with the path they resolve — the reading's,
    /// or the one the caller named.
    fn answer(reading: Reading, ask: &Ask<'_>, unattached: Option<(&Path, usize)>) -> String {
        let mut lines: Vec<String> = Vec::with_capacity(reading.notes.len() + 4);
        if !reading.text.is_empty() {
            lines.push(reading.text);
        }
        if let Some(note) = &reading.recovery_note {
            lines.push(note.clone());
        }
        lines.extend(reading.notes);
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
    /// the recovery note.
    fn carry_call_notes(payloads: &mut [crate::tools::ImagePayload], reading: &Reading) {
        for payload in payloads.iter_mut() {
            if payload.recovery_note.is_none() {
                payload.recovery_note.clone_from(&reading.recovery_note);
            }
        }
    }
}

/// Draw one page of `requested` into `out_dir`, as the picture a reading delivers.
pub(super) async fn drawn_page(
    ws: &Workspace,
    access: PathAccess,
    chrome: &Arc<ChromeRunSessions>,
    requested: &str,
    page: u64,
    out_dir: &Path,
) -> anyhow::Result<Picture> {
    // An address is drawn as one page and the renderer refuses a page number for it; a file goes
    // through the renderer's own content classification, which takes the page for the families that
    // have pages and ignores it for the rest.
    let page = crate::util::http::address_of(requested)
        .is_none()
        .then_some(page);
    let bytes = super::render::picture(ws, access, requested, page, Some(chrome)).await?;
    page_picture(
        out_dir,
        format!("page_{}.png", page.unwrap_or(1)),
        &bytes,
        crate::tools::ImagePayloadSource::Read,
    )
    .await
}

/// Write each produced picture back in the format and size the call asked for, into `out_dir` —
/// the call's scratch area or the command line's folder — never over the picture that was read. A
/// video's frame grids are the reading's own files: a converted grid replaces its original (which
/// is removed once the converted copy exists) and keeps the annotation naming its frames. A
/// picture that cannot be converted keeps its own file and says so in its note: the reading is the
/// answer, not the encoding.
pub(super) async fn apply_picture_options(
    reading: &mut Reading,
    ask: &Ask<'_>,
    out_dir: &Path,
) -> anyhow::Result<()> {
    // A format is what a conversion is for; `size` alone writes PNG, the format's default.
    if !ask.asks_conversion() {
        return Ok(());
    }
    let format = ask.format.unwrap_or(PictureFormat::Png);
    for (index, picture) in reading.pictures.iter_mut().enumerate() {
        let source = picture.path.clone();
        let (converted, size) =
            match resize_picture(&source, ask.size, format, out_dir, index, picture.source).await {
                Ok(converted) => converted,
                Err(error) => {
                    picture.note = Some(conversion_failure(format, &error));
                    continue;
                }
            };
        if let Some(original) = picture.payload.take() {
            match converted_grid_payload(&converted, format, size, &original).await {
                Ok(payload) => picture.payload = Some(payload),
                Err(error) => {
                    let _ = tokio::fs::remove_file(&converted).await;
                    picture.payload = Some(original);
                    picture.note = Some(conversion_failure(format, &error));
                    continue;
                }
            }
        }
        if picture.source == crate::tools::ImagePayloadSource::Grid
            && source != converted
            && let Err(error) = tokio::fs::remove_file(&source).await
        {
            tracing::warn!(
                path = %source.display(),
                %error,
                "Could not remove a converted frame grid's original"
            );
        }
        picture.path = converted;
    }
    Ok(())
}

fn conversion_failure(format: PictureFormat, error: &anyhow::Error) -> String {
    format!(
        "The requested {} conversion could not be produced — {error:#} — so the picture was kept \
         in its own format.",
        format.extension()
    )
}

/// The payload a converted frame grid is delivered as: the converted file's own data URI, format
/// and pixels, keeping the annotation naming the frames it holds.
async fn converted_grid_payload(
    converted: &Path,
    format: PictureFormat,
    size: (u32, u32),
    original: &crate::tools::ImagePayload,
) -> anyhow::Result<crate::tools::ImagePayload> {
    let data_uri = crate::util::local_image_to_data_uri(converted).await?;
    Ok(crate::tools::ImagePayload {
        path: converted.display().to_string(),
        data_uri,
        picture_size: size,
        copy_size: size,
        format: format.label().to_string(),
        recovery_note: original.recovery_note.clone(),
        note: original.note.clone(),
        source: original.source,
    })
}

/// The name a conversion takes in `out_dir`: the source's own stem, numbered by the picture's
/// place in the reading past the first, so two pictures of one call never share a file. A frame
/// grid's stem is already unique per picture, and when the converted name would be the grid's own
/// name it gets a suffix so the reading's original is never written over.
fn converted_name(
    path: &Path,
    format: PictureFormat,
    index: usize,
    source: crate::tools::ImagePayloadSource,
) -> String {
    let stem =
        super::document::sanitize_base(path.file_stem().and_then(|stem| stem.to_str()), "picture");
    let name = match source {
        crate::tools::ImagePayloadSource::Grid => format!("{stem}.{}", format.extension()),
        _ => match index {
            0 => format!("{stem}.{}", format.extension()),
            index => format!("{stem}_{}.{}", index + 1, format.extension()),
        },
    };
    let source_name = path.file_name().and_then(|name| name.to_str());
    if source == crate::tools::ImagePayloadSource::Grid && source_name == Some(name.as_str()) {
        format!("{stem}_converted.{}", format.extension())
    } else {
        name
    }
}

/// Re-encode `path` in `format`, into `out_dir` under the source's own stem, resized to `size`
/// when the call named one; returns the converted path and its pixel size. A resize whose working
/// set would exceed [`CONVERSION_BUDGET_BYTES`] refuses before allocating it. The caller's picture
/// is never written: the converted copy is a file of its own and the caller's picture points at
/// it.
async fn resize_picture(
    path: &Path,
    size: Option<(u32, u32)>,
    format: PictureFormat,
    out_dir: &Path,
    index: usize,
    source: crate::tools::ImagePayloadSource,
) -> anyhow::Result<(PathBuf, (u32, u32))> {
    let source_path = path.to_path_buf();
    let written = out_dir.join(converted_name(path, format, index, source));
    ensure_out_dir(out_dir).await?;
    let target = written.clone();
    let dimensions = tokio::task::spawn_blocking(move || -> anyhow::Result<(u32, u32)> {
        // From the header, before the source is decoded: the decode is part of the working set the
        // budget bounds.
        if let Some(target) = size {
            let bytes = conversion_bytes(image::image_dimensions(&source_path)?, target);
            anyhow::ensure!(
                bytes <= CONVERSION_BUDGET_BYTES,
                "the conversion would hold {} MB at once, over the {} MB a conversion may use",
                bytes / (1024 * 1024),
                CONVERSION_BUDGET_BYTES / (1024 * 1024)
            );
        }
        let image = image::open(&source_path)?;
        let image = match size {
            Some((width, height)) => {
                image.resize_exact(width, height, image::imageops::FilterType::Lanczos3)
            }
            None => image,
        };
        let dimensions = image::GenericImageView::dimensions(&image);
        let encoding = match format {
            PictureFormat::Png => image::ImageFormat::Png,
            PictureFormat::Jpeg => image::ImageFormat::Jpeg,
            PictureFormat::Webp => image::ImageFormat::WebP,
        };
        image.save_with_format(&written, encoding)?;
        Ok(dimensions)
    })
    .await
    .map_err(|_| anyhow::anyhow!("the picture encoder failed"))??;
    Ok((target, dimensions))
}

/// The payloads a reading's pictures become, and how many could not be encoded — counted, not
/// failing the call: the file itself was read.
pub(super) async fn attach(pictures: Vec<Picture>) -> (Vec<crate::tools::ImagePayload>, usize) {
    let mut payloads = Vec::with_capacity(pictures.len());
    let mut unattached = 0usize;
    for picture in pictures {
        // A picture the reader already holds as the model's payload — a video's frame grid — is
        // attached as it is, never re-encoded; a conversion-failure note rides beside its frames
        // annotation instead of being dropped.
        if let Some(mut payload) = picture.payload {
            payload.note = match (payload.note.take(), picture.note) {
                (Some(frames), Some(failure)) => Some(format!("{frames}\n{failure}")),
                (frames, failure) => frames.or(failure),
            };
            payloads.push(payload);
            continue;
        }
        match crate::util::local_image_to_compressed_data_uri_with_meta(&picture.path).await {
            Ok(meta) => {
                let mut payload = crate::tools::ImagePayload::from_compressed_meta(
                    &picture.path,
                    meta,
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
                 Use the search tool with a path filter to browse paths."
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

fn format_content(contents: &str, range: UnitRange) -> String {
    format_content_with(contents, range, None)
}

/// [`format_content`] with `preamble` between the line-count header and the numbered lines — where
/// a page read says what the text is. The header stays first.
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

/// Whether `line` is one of the reader's numbered text lines — `<n>: <content>` — not a content
/// claim or a note, so a kept count matches the header's.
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

/// List the directory at `dir` in-process, on every platform: the format is [`format_listing`]'s,
/// which the shell's own `ls` profile renders too; no Unix listing program is involved.
///
/// Classification uses non-following metadata, so a link is a file entry with the link's own size,
/// never a directory entry: on Unix `file_type` reads `d_type` (falling back to `lstat`) and
/// `metadata` is an `lstat`, so a symlink is not a directory; on Windows both read values the scan
/// already returned, so neither can fail, and std counts a junction as a symlink too.
///
/// A failed call is a Unix-only race leaving an entry uninspectable: it is still listed, with an
/// unknown size. Only a directory the process cannot read at all is a failure.
///
/// `bounded` spills a listing past the conversation's output budget; the command line passes
/// `false`.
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
    // Byte order — what `ls` printed under a `C` collation — never the filesystem's enumeration
    // order, so the listing is deterministic.
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let listing = format_listing(&entries);
    Ok(if bounded {
        try_spill_to_file(listing, TOOL_OUTPUT_BUDGET_BYTES)
    } else {
        listing
    })
}

/// The error to report for an I/O failure on `path`: the wording used for a missing and a denied
/// path, else `context` with the path and the cause.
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
    #[cfg(unix)]
    use crate::tools::EditTool;
    #[cfg(unix)]
    use crate::workspace::test_ws;
    use std::path::PathBuf;
    use tempfile::TempDir;

    /// `resize_exact` samples vertically first, so the pass that costs is source-width ×
    /// target-height: the same two sizes are cheap one way round and over budget the other.
    #[test]
    fn a_conversion_is_priced_by_its_widest_pass() {
        assert!(
            conversion_bytes((8000, 2000), (2000, 8000)) > CONVERSION_BUDGET_BYTES,
            "a wide source resized to a tall picture is the allocation the budget exists to refuse"
        );
        assert!(
            conversion_bytes((2000, 8000), (8000, 2000)) < CONVERSION_BUDGET_BYTES,
            "the same two sizes the other way round fit"
        );
    }

    fn tool() -> ReadTool {
        ReadTool::general()
    }

    fn temp_workspace(files: &[(&str, &str)]) -> (TempDir, PathBuf) {
        let bytes: Vec<(&str, &[u8])> = files
            .iter()
            .map(|(path, content)| (*path, content.as_bytes()))
            .collect();
        crate::util::test::temp_workspace_path(&bytes)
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

        let absent = PathBuf::from(format!(
            "/mahbot-read-outside-{}/notes.md",
            std::process::id()
        ));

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
            json!({
                "action": "replace",
                "path": "nofifo.pipe",
                "old_string": "a",
                "new_string": "b"
            }),
        );
        let err = edited.await.expect_err("an edit must refuse a channel");
        assert!(
            err.to_string().contains("not a regular file"),
            "the write side must refuse it too: {err}"
        );
    }

    /// A page of every document family the engine writes is drawn through `read`, comes back the way
    /// a picture does, and leaves nothing in the project.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_page_of_every_document_family_is_drawn_as_a_picture() {
        let (_dir, ws_path) = temp_workspace(&[]);
        let ws = Workspace::from_path(&ws_path);
        let editor = EditTool::confined();
        let mut produced = Vec::new();
        for call in [
            json!({
                "action": "create", "path": "drawn.docx",
                "content": [{"type": "heading", "text": "Report", "level": 1},
                            {"type": "paragraph", "text": "Body text."}],
            }),
            json!({
                "action": "create", "path": "drawn-deck.pptx",
                "content": [{"type": "heading", "text": "One", "level": 1},
                            {"type": "paragraph", "text": "First slide."},
                            {"type": "heading", "text": "Two", "level": 1},
                            {"type": "paragraph", "text": "Second slide."}],
            }),
            json!({
                "action": "create", "path": "drawn-sheet.xlsx",
                "sheets": [{"name": "Data", "rows": [["Item", "Qty"], ["Bolts", 12]]}],
            }),
        ] {
            let text = editor
                .execute(&ws, call)
                .await
                .unwrap_or_else(|error| panic!("{error:#}"));
            let path = text
                .split("[FILE:")
                .nth(1)
                .and_then(|rest| rest.split(']').next())
                .expect("the create names the file it produced");
            produced.push(PathBuf::from(path));
        }
        for (path, page) in [
            (&produced[0], 1),
            (&produced[1], 1),
            (&produced[1], 2),
            (&produced[2], 1),
        ] {
            let output = tool()
                .execute_with_payloads(&ws, json!({"path": path.to_string_lossy(), "page": page}))
                .await
                .unwrap_or_else(|error| panic!("{} page {page}: {error:#}", path.display()));
            assert_eq!(
                output.image_payloads.len(),
                1,
                "{} page {page}: the page comes back the way a picture does",
                path.display()
            );
            assert!(
                !output.text.contains(".png"),
                "{} page {page}: the reply names no file: {}",
                path.display(),
                output.text
            );
        }
        // A drawing writes into the call's own scratch area: the project keeps the three documents
        // and nothing else.
        let kept = std::fs::read_dir(ws_path.join("generated"))
            .expect("the documents folder")
            .count();
        assert_eq!(kept, 3, "a drawing adds no file to the project");
        // A page no document has is refused with the count.
        let error = tool()
            .execute(
                &ws,
                json!({"path": produced[1].to_string_lossy(), "page": 9}),
            )
            .await
            .expect_err("a deck has no ninth slide");
        assert!(error.to_string().contains("no page 9"), "got: {error}");
    }

    /// A `format`/`size` conversion is the call's own artifact: the project's picture is left byte
    /// for byte as it was, and the converted copy is written into the call's scratch area — the
    /// workspace's `uploads/read_<hex>/` for a confined read, the temp area for a wider one.
    #[tokio::test]
    async fn a_picture_conversion_leaves_the_project_file_untouched() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(40, 30, image::Rgba([12, 34, 56, 255]))
            .write_to(&mut png, image::ImageFormat::Png)
            .expect("encode the fixture picture");
        let (_dir, ws_path) =
            crate::util::test::temp_workspace_path(&[("photo.png", png.get_ref().as_slice())]);
        let ws = Workspace::from_path(&ws_path);
        let source = ws_path.join("photo.png");
        let before = std::fs::read(&source).expect("the picture read");

        // A confined read writes its artifacts where it can reach them, under its own `uploads/`.
        let guest = ReadTool::new(
            PathAccess::Workspace,
            Arc::new(ChromeRunSessions::default()),
        );
        let output = guest
            .execute_with_payloads(
                &ws,
                json!({"path": "photo.png", "format": "jpeg", "size": "20x15"}),
            )
            .await
            .expect("the picture converts");
        assert_eq!(
            output.image_payloads.len(),
            1,
            "the converted picture is the one delivered"
        );
        let converted = PathBuf::from(&output.image_payloads[0].path);
        assert_ne!(converted, source, "the conversion is a file of its own");
        assert!(
            crate::util::is_within(&converted, &ws.as_path().join("uploads")),
            "the conversion lands in the call's scratch area: {}",
            converted.display()
        );
        assert_eq!(
            image::image_dimensions(&converted).expect("the converted picture"),
            (20, 15),
            "the size asked for is the size written"
        );

        // `size` alone writes PNG, the format's default, into the temp area this call owns.
        let output = tool()
            .execute_with_payloads(&ws, json!({"path": "photo.png", "size": "20x15"}))
            .await
            .expect("the picture resizes");
        let resized = PathBuf::from(&output.image_payloads[0].path);
        assert_ne!(resized, source, "the resize is a file of its own");
        assert!(
            !crate::util::is_within(&resized, &ws_path),
            "a conversion never lands in the project: {}",
            resized.display()
        );

        assert_eq!(
            std::fs::read(&source).expect("the picture is still there"),
            before,
            "the project's own picture is not written"
        );
        let beside: Vec<String> = std::fs::read_dir(&ws_path)
            .expect("the workspace")
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "photo.png" && name != "uploads")
            .collect();
        assert!(
            beside.is_empty(),
            "nothing is written beside the picture: {beside:?}"
        );
    }

    /// A synthetic video reading: two grids written where the reading put them, each with its own
    /// frames annotation in the payload.
    fn grid_reading(dir: &Path, count: usize) -> Reading {
        let mut pictures = Vec::with_capacity(count);
        for index in 0..count {
            let path = dir.join(format!("frame_grid_{}.jpg", index + 1));
            #[expect(clippy::cast_possible_truncation, reason = "two grid fixtures")]
            let color = image::Rgb([(index as u8) * 80, 10, 20]);
            let image = image::RgbImage::from_pixel(40, 30, color);
            let mut jpeg = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80)
                .encode_image(&image)
                .expect("encode a grid fixture");
            std::fs::write(&path, &jpeg).expect("write a grid fixture");
            pictures.push(Picture {
                path: path.clone(),
                source: crate::tools::ImagePayloadSource::Grid,
                note: None,
                payload: Some(crate::tools::ImagePayload {
                    path: path.display().to_string(),
                    data_uri: crate::util::jpeg_data_uri(&jpeg),
                    picture_size: (40, 30),
                    copy_size: (40, 30),
                    format: "JPEG".to_string(),
                    recovery_note: None,
                    note: Some(format!(
                        "picture {} of {count}: frames {}",
                        index + 1,
                        index * 4 + 1
                    )),
                    source: crate::tools::ImagePayloadSource::Grid,
                }),
            });
        }
        Reading {
            text: String::new(),
            pictures,
            notes: Vec::new(),
            text_is_content: true,
            preserve_text: true,
            partial: false,
            recovery_note: None,
        }
    }

    fn grid_ask(format: Option<PictureFormat>, size: Option<(u32, u32)>) -> Ask<'static> {
        Ask {
            path: "clip.mp4",
            wanted: Wanted::Default,
            range: UnitRange {
                start: None,
                limit: None,
            },
            page: None,
            format,
            size,
        }
    }

    /// A `format`/`size` ask applies to every frame grid: the converted grids carry the requested
    /// format and size, keep their frames annotation, and the reading's own grid files are gone.
    #[tokio::test]
    async fn a_frame_grid_conversion_applies_to_every_grid_and_removes_the_originals() {
        let dir = TempDir::new().expect("out dir");
        let mut reading = grid_reading(dir.path(), 2);
        let originals: Vec<PathBuf> = reading.pictures.iter().map(|p| p.path.clone()).collect();
        let ask = grid_ask(Some(PictureFormat::Png), Some((20, 15)));
        apply_picture_options(&mut reading, &ask, dir.path())
            .await
            .expect("the grids convert");
        for (index, picture) in reading.pictures.iter().enumerate() {
            assert_ne!(picture.path, originals[index]);
            assert!(!originals[index].exists(), "the original grid is removed");
            assert_eq!(
                image::image_dimensions(&picture.path).expect("the converted grid"),
                (20, 15)
            );
            assert_eq!(
                picture.path.extension().and_then(|ext| ext.to_str()),
                Some("png")
            );
            let payload = picture
                .payload
                .as_ref()
                .expect("the grid payload is rebuilt");
            assert_eq!(payload.picture_size, (20, 15));
            assert_eq!(payload.copy_size, (20, 15));
            assert_eq!(payload.format, "PNG");
            assert!(
                payload.data_uri.starts_with("data:image/png;base64,"),
                "the delivered picture is the converted format: {}",
                &payload.data_uri[..24.min(payload.data_uri.len())]
            );
            let expected = format!("picture {} of 2: frames {}", index + 1, index * 4 + 1);
            assert_eq!(payload.note.as_deref(), Some(expected.as_str()));
        }
    }

    /// A grid re-encoded in its own format lands in a file of its own, never written over the
    /// reading's grid; the original is removed only after the converted copy exists.
    #[tokio::test]
    async fn a_frame_grid_reencoded_in_its_own_format_does_not_overwrite_the_original() {
        let dir = TempDir::new().expect("out dir");
        let mut reading = grid_reading(dir.path(), 2);
        let originals: Vec<PathBuf> = reading.pictures.iter().map(|p| p.path.clone()).collect();
        let ask = grid_ask(Some(PictureFormat::Jpeg), None);
        apply_picture_options(&mut reading, &ask, dir.path())
            .await
            .expect("the grids re-encode");
        for (index, picture) in reading.pictures.iter().enumerate() {
            assert_ne!(
                picture.path, originals[index],
                "the reading's grid is never written over"
            );
            assert!(!originals[index].exists(), "the original grid is removed");
            assert!(picture.path.exists(), "the converted grid is delivered");
            let payload = picture
                .payload
                .as_ref()
                .expect("the grid payload is rebuilt");
            assert_eq!(payload.format, "JPEG");
            assert_eq!(payload.picture_size, (40, 30));
            let expected = format!("picture {} of 2: frames {}", index + 1, index * 4 + 1);
            assert_eq!(payload.note.as_deref(), Some(expected.as_str()));
        }
    }

    /// A conversion that cannot be performed keeps the original grid and its payload, and the
    /// failure reason reaches the annotation beside the frames note instead of being dropped.
    #[tokio::test]
    async fn a_failed_frame_grid_conversion_reports_beside_its_frames_annotation() {
        let dir = TempDir::new().expect("out dir");
        let mut reading = grid_reading(dir.path(), 1);
        std::fs::remove_file(&reading.pictures[0].path).expect("remove the grid fixture");
        let original_uri = reading.pictures[0]
            .payload
            .as_ref()
            .expect("the grid payload")
            .data_uri
            .clone();
        let ask = grid_ask(Some(PictureFormat::Png), None);
        apply_picture_options(&mut reading, &ask, dir.path())
            .await
            .expect("the reading survives a failed conversion");
        assert_eq!(
            reading.pictures[0]
                .payload
                .as_ref()
                .expect("payload")
                .data_uri,
            original_uri,
            "the original payload is kept"
        );
        let (payloads, unattached) = attach(reading.pictures).await;
        assert_eq!(unattached, 0);
        let payload = &payloads[0];
        assert_eq!(payload.data_uri, original_uri);
        assert_eq!(payload.format, "JPEG");
        let note = payload.note.as_deref().expect("a combined note");
        assert!(
            note.contains("picture 1 of 1: frames 1"),
            "the frames annotation survives: {note}"
        );
        assert!(
            note.contains("conversion could not be produced"),
            "the failure reason is reported: {note}"
        );
    }

    /// A `size` past the pixel budget is refused before any decode: a conversion holds whole
    /// buffers, so an unbounded ask would take the process with it.
    #[test]
    fn a_size_past_the_pixel_budget_is_refused_naming_the_cap() {
        let edge = parse_size("8193x10").expect_err("an edge past the cap is refused");
        assert!(edge.to_string().contains("8192"), "{edge}");
        assert!(edge.to_string().starts_with("usage:"), "{edge}");
        let pixels = parse_size("8000x8000").expect_err("a picture past the budget is refused");
        assert!(pixels.to_string().contains("16 megapixels"), "{pixels}");
        assert!(parse_size("0x10").is_err(), "a zero edge is refused");
        assert_eq!(
            parse_size("8192x2048").expect("within both caps"),
            (8192, 2048)
        );
    }
}
