//! The product's renderer: a file or a page in, an ordinary picture out. An SVG, a PDF page, a Word
//! document, a workbook or a deck, an HTML file or an http(s) address becomes a PNG, shared by the
//! `read` tool's pictures and its `page`. The drawing and every resource it refers to pass the same
//! read gate as an ordinary read, and a drawing reaches only its own folder and below — a reference
//! outside it is simply not drawn. Families come from the machine, the shipped font answering what
//! it cannot supply (see [`fonts`]); a document page uses the engine's faces, so it can differ
//! between machines. One page at a time: a PDF, a Word document, a workbook or a deck is rendered
//! one named page at a time. A single-page PDF with no `page` defaults to page 1; a missing page
//! on a multi-page PDF or an Office document, and any out-of-range page, is refused with the
//! count. Nothing interactive — form values, comments, links — reaches the picture.

use std::borrow::Cow;
use std::io::Cursor;
use std::io::Read as _;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use image::ImageFormat;
use resvg::tiny_skia;
use resvg::usvg;
use resvg::usvg::fontdb;
use tokio::sync::Semaphore;

use document_engine::reading::RenderError;
use document_engine::render::{Faces, Rendered, RenderedPage, render_with};
use document_engine::vocabulary::Family;

use super::path::PathAccess;
use crate::Workspace;

/// The general-text font the product ships (see `assets/render/NotoSans-LICENSE.txt`), answering a
/// drawing that names no family or one the machine cannot supply.
const TEXT_FONT: &[u8] = include_bytes!("../../assets/render/NotoSans-Regular.ttf");

/// The longest side the renderer fits a picture to, in pixels: a larger SVG, PDF page or HTML
/// capture is scaled down with its aspect ratio kept, a smaller one left alone (an Office page
/// keeps the engine's own size). 2048 bounds one render at 16 MB of pixels.
pub(super) const MAX_LONG_SIDE_PX: u32 = 2048;

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

/// The refusal for a page whose render produced no pixels.
const PAGE_NO_PIXELS: &str = "the page produced no pixels — hint: try a different page or file";

/// In-process SVG render permits: one render holds a whole picture's pixels. A PDF or Office page
/// takes [`crate::document::DOCUMENT_CONVERSIONS`] instead.
static RENDERS: Semaphore = Semaphore::const_new(2);

/// Browser-capture permits — one browser session each, so this bounds the tabs opened on the
/// owner's Chrome. Separate from [`RENDERS`], so a capture never delays a render.
static HTML_RENDERS: Semaphore = Semaphore::const_new(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderKind {
    Pdf,
    /// A Word document, workbook or deck the engine renders, or an old binary or encrypted package
    /// it refuses.
    Office,
    Svg,
    Html,
}

/// Draw `requested` into a PNG; an SVG, PDF page or HTML capture has its long side capped at
/// [`MAX_LONG_SIDE_PX`] and is never upscaled, while an Office page keeps the engine's own size.
/// `page` names a page of a PDF or Office document only.
pub(crate) async fn picture(
    ws: &Workspace,
    access: PathAccess,
    requested: &str,
    page: Option<u64>,
    chrome: Option<&std::sync::Arc<super::chrome::ChromeRunSessions>>,
) -> anyhow::Result<Vec<u8>> {
    // An address is never resolved as a file: the browser fetches it under the URL policy a
    // navigation obeys, and any other scheme — `file://` included — is refused.
    if let Some(url) = as_render_url(requested) {
        if page.is_some() {
            return Err(page_is_for_page_document(requested));
        }
        crate::util::http::validate_url(url)
            .map_err(|error| anyhow::anyhow!("cannot render {requested}: {error:#}"))?;
        let workspace = ws.as_path().to_string_lossy();
        let _permit = capture_permit().await;
        // A read's address picture opens in the run's own tab and is released with the run; a
        // capture with no caller session takes a session of its own and stops it.
        return match chrome {
            Some(chrome) => {
                let _tab = chrome.lock(super::chrome::DEFAULT_TAB).await;
                let session = super::chrome::ChromeTool::new(std::sync::Arc::clone(chrome))
                    .resolve_session(super::chrome::DEFAULT_TAB);
                chrome.track(&session);
                super::render_html::render_url_in_session(&session, url, requested, &workspace)
                    .await
            }
            None => super::render_html::render_url(url, requested, &workspace).await,
        };
    }
    if let Some(scheme) = non_http_address(requested) {
        anyhow::bail!(
            "cannot render {requested}: only an http(s) address is rendered as a page, and \
             this one uses {scheme}"
        );
    }
    // An http(s) spelling with no host is still an address, not a path: name the host.
    if starts_with_http_scheme(requested) {
        anyhow::bail!(
            "cannot render {requested}: it is an http(s) address with no host, and only an \
             address that names a host is rendered as a page"
        );
    }
    // The input goes through the read gate first, so a path the caller may not read is never
    // stat'ed — and that boundary holds every resource a drawing refers to.
    let drawing = super::path::resolve_read_target(ws.as_path(), requested, access).await?;
    let unreadable = |error: std::io::Error| {
        anyhow::anyhow!("cannot render {requested}: the file could not be read ({error})")
    };
    let meta = tokio::fs::metadata(&drawing).await.map_err(unreadable)?;
    if !meta.is_file() {
        anyhow::bail!(
            "cannot render {requested}: it is not a regular file — hint: name the file itself, \
             not a directory"
        );
    }
    super::check_size_within(
        &meta,
        super::MAX_FILE_SIZE_BYTES,
        "File is too large to render",
    )?;
    let data = tokio::fs::read(&drawing).await.map_err(unreadable)?;
    if data.is_empty() {
        anyhow::bail!(
            "cannot render {requested}: the file is empty — hint: write or fetch the file \
             before rendering it"
        );
    }

    let kind = classify(&data, &drawing);
    // Only a PDF or an Office document has pages; naming one elsewhere is refused, not ignored.
    if page.is_some() && !matches!(kind, RenderKind::Pdf | RenderKind::Office) {
        return Err(page_is_for_page_document(requested));
    }
    let name = requested.to_string();
    match kind {
        RenderKind::Pdf => {
            let render_name = name.clone();
            let drawing = drawing.clone();
            in_process_render(&crate::document::DOCUMENT_CONVERSIONS, &name, move || {
                render_pdf_page_png(&drawing, &render_name, page)
            })
            .await
        }
        RenderKind::Office => {
            let render_name = name.clone();
            in_process_render(&crate::document::DOCUMENT_CONVERSIONS, &name, move || {
                render_office_page_png(&drawing, &render_name, page)
            })
            .await
        }
        RenderKind::Svg => {
            let dir = drawing.parent().unwrap_or(&drawing).to_path_buf();
            let root = ws.as_path().to_path_buf();
            let render_name = name.clone();
            in_process_render(&RENDERS, &name, move || {
                render_png(&data, &dir, &root, access, &render_name)
            })
            .await
        }
        RenderKind::Html => html_picture(ws, &drawing, access, requested).await,
    }
}

/// Draw a local HTML page: the page server's root is the file's OWN folder, so a reference in a
/// parent folder is not read and simply does not render.
async fn html_picture(
    ws: &Workspace,
    drawing: &Path,
    access: PathAccess,
    requested: &str,
) -> anyhow::Result<Vec<u8>> {
    let Some(folder) = drawing.parent() else {
        anyhow::bail!(
            "cannot render {requested}: the page has no folder of its own to be served from"
        );
    };
    // Canonical and in the read gate's spelling, as `resolve_read_target` answered it.
    let root = tokio::fs::canonicalize(folder)
        .await
        .map(|root| crate::util::strip_verbatim_prefix(&root))
        .map_err(|error| {
            anyhow::anyhow!(
                "cannot render {requested}: the page's folder could not be read ({error})"
            )
        })?;
    let workspace = ws.as_path().to_string_lossy();
    let _permit = capture_permit().await;
    super::render_html::render_file(&root, drawing, access, requested, &workspace).await
}

async fn capture_permit() -> tokio::sync::SemaphorePermit<'static> {
    HTML_RENDERS
        .acquire()
        .await
        .expect("the browser-capture semaphore is never closed")
}

/// The refusal for naming a page where there is none to choose from.
fn page_is_for_page_document(name: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "cannot render {name}: naming a page is for a PDF or an Office document — only those have \
         pages"
    )
}

fn as_render_url(requested: &str) -> Option<&str> {
    let trimmed = requested.trim();
    let url = url::Url::parse(trimmed).ok()?;
    (matches!(url.scheme(), "http" | "https") && url.host().is_some()).then_some(trimmed)
}

/// Whether `requested` is spelled as an http(s) address, in any case.
fn starts_with_http_scheme(requested: &str) -> bool {
    let lower = requested.trim().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// The scheme of an address that is not http(s) — a `file://` included; a Windows drive prefix
/// carries no host, so a path stays a path.
fn non_http_address(requested: &str) -> Option<String> {
    let trimmed = requested.trim();
    if trimmed.to_ascii_lowercase().starts_with("file://") {
        return Some("file".to_string());
    }
    let url = url::Url::parse(trimmed).ok()?;
    (url.host().is_some() && !matches!(url.scheme(), "http" | "https"))
        .then(|| url.scheme().to_string())
}

fn classify(data: &[u8], path: &Path) -> RenderKind {
    if data.starts_with(crate::document::PDF_MAGIC) {
        RenderKind::Pdf
    } else if crate::document::is_zip_container(data)
        || data.starts_with(crate::document::CFB_MAGIC)
    {
        // A container: OOXML, an old binary document or an encrypted package — the engine says what
        // it holds and refuses the two it cannot draw.
        RenderKind::Office
    } else if data.starts_with(&GZIP_MAGIC) {
        RenderKind::Svg
    } else if is_html_document(data, path) {
        RenderKind::Html
    } else {
        RenderKind::Svg
    }
}

pub(crate) fn is_html_document(data: &[u8], path: &Path) -> bool {
    let markup = data.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(data);
    opens_as_html(markup) || crate::util::has_extension(path, &["html", "htm"])
}

/// Whether the markup opens as an HTML document, past comments, processing instructions and
/// declarations: an HTML doctype, or a first element of `<html`.
fn opens_as_html(markup: &[u8]) -> bool {
    let mut rest = markup;
    loop {
        rest = rest.trim_ascii_start();
        if let Some(after) = rest.strip_prefix(b"<!--") {
            let Some(end) = after.windows(3).position(|window| window == b"-->") else {
                return false;
            };
            rest = &after[end + 3..];
        } else if let Some(after) = rest.strip_prefix(b"<?") {
            let Some(end) = after.windows(2).position(|window| window == b"?>") else {
                return false;
            };
            rest = &after[end + 2..];
        } else if let Some(declaration) = rest.strip_prefix(b"<!") {
            let Some(end) = declaration.iter().position(|byte| *byte == b'>') else {
                return false;
            };
            let mut words = declaration[..end]
                .split(u8::is_ascii_whitespace)
                .filter(|word| !word.is_empty());
            if words
                .next()
                .is_some_and(|word| word.eq_ignore_ascii_case(b"doctype"))
                && words
                    .next()
                    .is_some_and(|word| word.eq_ignore_ascii_case(b"html"))
            {
                return true;
            }
            rest = &declaration[end + 1..];
        } else {
            break;
        }
    }
    rest.get(..5)
        .is_some_and(|tag| tag.eq_ignore_ascii_case(b"<html"))
        && rest
            .get(5)
            .is_some_and(|next| next.is_ascii_whitespace() || *next == b'>' || *next == b'/')
}

/// Run one in-process render under `pool`'s permit on a blocking thread, turning a panic into an
/// ordinary refusal.
async fn in_process_render(
    pool: &'static Semaphore,
    name: &str,
    render: impl FnOnce() -> anyhow::Result<Vec<u8>> + Send + 'static,
) -> anyhow::Result<Vec<u8>> {
    let _permit = pool
        .acquire()
        .await
        .expect("the render semaphore is never closed");
    match tokio::task::spawn_blocking(render).await {
        Ok(rendered) => rendered,
        Err(_died) => anyhow::bail!(
            "cannot render {name}: the renderer failed on this file — hint: try a different file"
        ),
    }
}

/// Encode an RGBA picture as a PNG, quoting the caller's `name` in a refusal.
fn encode_png(image: &image::RgbaImage, name: &str) -> anyhow::Result<Vec<u8>> {
    let mut png = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|error| {
            anyhow::anyhow!("cannot render {name}: the picture could not be encoded ({error})")
        })?;
    Ok(png)
}

/// Render one page of a PDF into a PNG. Synchronous, on a blocking thread (see [`picture`]); `name`
/// is the caller's spelling, quoted back in every refusal.
fn render_pdf_page_png(path: &Path, name: &str, page_arg: Option<u64>) -> anyhow::Result<Vec<u8>> {
    let count = match crate::document::page_count(path) {
        Ok(count) => count,
        Err(RenderError::PasswordProtected) => anyhow::bail!(
            "cannot render {name}: it is password-protected — the tool cannot open an encrypted PDF"
        ),
        Err(_) => anyhow::bail!(
            "cannot render {name}: its bytes do not form a PDF this renderer can read"
        ),
    };
    if count == 0 {
        anyhow::bail!("cannot render {name}: this PDF has no pages");
    }
    let page = match page_arg {
        // A page the platform cannot index is past any document's end, and is refused.
        Some(page) => usize::try_from(page).unwrap_or(usize::MAX),
        None => match count {
            1 => 1,
            count => anyhow::bail!(
                "cannot render {name}: this PDF has {count} pages — name the page to render with \
                 \"page\""
            ),
        },
    };
    if page == 0 || page > count {
        anyhow::bail!("cannot render {name}: no page {page}: this document has {count} page(s)");
    }
    let page = u32::try_from(page).unwrap_or(u32::MAX);
    // A page is never enlarged past its own size — the cap only brings a large one down.
    let image = match crate::document::render_page_image(path, page, MAX_LONG_SIDE_PX, 1.0) {
        Ok(image) => image,
        Err(RenderError::NoSuchPage { pages }) => {
            anyhow::bail!("cannot render {name}: no page {page}: this document has {pages} page(s)")
        }
        Err(_) => anyhow::bail!("cannot render {name}: {PAGE_NO_PIXELS}"),
    };
    encode_png(&image, name)
}

/// Render one page of a Word document, workbook or deck into a PNG: the engine draws the pages and
/// the named one's RGBA picture is encoded. Synchronous, on a blocking thread (see [`picture`]).
fn render_office_page_png(
    path: &Path,
    name: &str,
    page_arg: Option<u64>,
) -> anyhow::Result<Vec<u8>> {
    let file_name = crate::util::file_name_or_path(name);
    let (family, mut pages) = match render_with(
        path,
        file_name,
        Faces::system(),
        &crate::document::formula_input(),
    ) {
        Rendered::Pages { family, pages, .. } => (family, pages),
        Rendered::Refused(failure) => {
            anyhow::bail!("cannot render {name}: {}", failure.reason);
        }
    };
    if pages.is_empty() {
        anyhow::bail!("cannot render {name}: this document has no pages");
    }
    let page_number = match page_arg {
        Some(page) => usize::try_from(page).unwrap_or(usize::MAX),
        None => anyhow::bail!(
            "cannot render {name}: this document has {} page(s) — name the page to render with \
             \"page\"",
            pages.len()
        ),
    };
    let Some(index) = page_index(family, &pages, page_number) else {
        anyhow::bail!(
            "cannot render {name}: no page {page_number}: this document has {} page(s)",
            pages.len()
        );
    };
    let Some(picture) = pages[index].picture.take() else {
        anyhow::bail!("cannot render {name}: {PAGE_NO_PIXELS}");
    };
    let Some(image) = image::RgbaImage::from_raw(picture.width, picture.height, picture.rgba)
    else {
        anyhow::bail!(
            "cannot render {name}: the page's picture does not hold the pixels it states — hint: \
             try a different page or file"
        );
    };
    encode_png(&image, name)
}

/// The page a caller's `page` names: a deck's pages are its slides, so a hidden slide keeps its
/// number; every other family is numbered in the document.
fn page_index(family: Family, pages: &[RenderedPage], page: usize) -> Option<usize> {
    if family == Family::Pptx {
        // A deck's pages are its slides, and a page's source names its own: the template is parsed
        // in one place, `document::slide_of`.
        return pages.iter().position(|rendered| {
            rendered
                .source
                .as_deref()
                .and_then(crate::document::slide_of)
                == Some(page)
        });
    }
    pages.iter().position(|rendered| rendered.number == page)
}

/// Render one drawing into a PNG. Synchronous, on a blocking thread (see [`picture`]); `dir` is the
/// drawing's own directory, so a relative reference resolves beside it.
fn render_png(
    data: &[u8],
    dir: &Path,
    workspace_root: &Path,
    access: PathAccess,
    name: &str,
) -> anyhow::Result<Vec<u8>> {
    let markup = markup(data, name)?;
    let fonts = fonts();
    // A referenced file is loaded by the engine's own resolver, once `resolve_reference_target` has
    // put the caller's gate in front of it.
    let load_reference = usvg::ImageHrefResolver::default_string_resolver();
    // The drawing's own folder is the second fence: a reference in a parent folder is skipped,
    // exactly as for a page.
    let own_dir = dir.to_path_buf();

    let render_options = usvg::Options {
        resources_dir: Some(dir.to_path_buf()),
        // The engine's own font selection over the database `fonts` built: the machine's faces,
        // with the shipped font answering what they cannot.
        font_family: fonts.family.clone(),
        ..usvg::Options::default()
    };
    let resolvers = usvg::Resolvers {
        image_href: usvg::ImageHrefResolver {
            resolve_data: usvg::ImageHrefResolver::default_data_resolver(),
            resolve_string: Box::new(move |href, options, resolvers| {
                let candidate = super::path::normalize_path(&options.get_abs_path(Path::new(href)));
                // Both rules at once: the caller may read it, and it sits inside the drawing's
                // folder. Outside either it is simply not drawn, not a refusal.
                let approved =
                    super::path::resolve_reference_target(&candidate, workspace_root, access)
                        .filter(|resolved| crate::util::is_within(resolved, &own_dir));
                let Some(approved) = approved else {
                    tracing::debug!(
                        href = %href,
                        "render: a referenced resource is outside the drawing's folder or not \
                         readable, skipped"
                    );
                    return None;
                };
                load_reference(&approved.to_string_lossy(), options, resolvers)
            }),
        },
        font: &fonts.resolver,
    };
    let tree = usvg::Tree::from_data(&markup, &render_options, &resolvers)
        .map_err(|error| refusal(name, &error))?;
    let size = tree.size();
    let scale = render_scale(size);
    let (width, height) = (pixels(size.width() * scale), pixels(size.height() * scale));
    let Some(mut pixmap) = tiny_skia::Pixmap::new(width, height) else {
        anyhow::bail!(
            "cannot render {name}: a picture of {width}x{height} pixels cannot be produced"
        );
    };
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(scale, scale),
        &mut pixmap.as_mut(),
    );
    pixmap.encode_png().map_err(|error| {
        anyhow::anyhow!("cannot render {name}: the picture could not be encoded ({error})")
    })
}

/// The scale factor one drawing is rendered at: its own size, or the cap when larger, never more
/// than one.
#[expect(clippy::cast_precision_loss)] // the cap is 2048, exactly an f32
fn render_scale(size: usvg::Size) -> f32 {
    (MAX_LONG_SIDE_PX as f32 / size.width().max(size.height())).min(1.0)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)] // clamped into [1, MAX_LONG_SIDE_PX] first
fn pixels(value: f32) -> u32 {
    value.round().clamp(1.0, MAX_LONG_SIDE_PX as f32) as u32
}

/// The drawing's own markup, or the gzip stream it is wrapped in, unwrapped here rather than by the
/// engine, whose `svgz` path reads a stream into memory unbounded.
fn markup<'a>(data: &'a [u8], name: &str) -> anyhow::Result<Cow<'a, [u8]>> {
    if !data.starts_with(&GZIP_MAGIC) {
        return Ok(Cow::Borrowed(data));
    }
    let limit = super::MAX_FILE_SIZE_BYTES;
    let mut decoded = Vec::new();
    flate2::read::GzDecoder::new(data)
        .take(limit + 1)
        .read_to_end(&mut decoded)
        .map_err(|error| {
            anyhow::anyhow!(
                "cannot render {name}: the file is not a readable gzip-compressed SVG ({error})"
            )
        })?;
    if decoded.len() as u64 > limit {
        anyhow::bail!(
            "cannot render {name}: the file expands past the {limit} byte limit — hint: hand over \
             the uncompressed drawing, or a smaller one"
        );
    }
    Ok(Cow::Owned(decoded))
}

fn refusal(name: &str, error: &usvg::Error) -> anyhow::Error {
    let reason = match error {
        usvg::Error::NotAnUtf8Str => "it is not SVG text (its bytes are not UTF-8)",
        usvg::Error::ParsingFailed(_) => "it is not valid SVG markup",
        usvg::Error::InvalidSize => {
            "it declares a width or height that is zero or negative — give the drawing a positive \
             width and height"
        }
        usvg::Error::ElementsLimitReached => "it has more elements than the renderer accepts",
        usvg::Error::MalformedGZip => "its gzip stream is malformed",
        usvg::Error::SvgzFeatureNotEnabled => "its compressed form could not be unwrapped",
    };
    anyhow::anyhow!(
        "cannot render {name}: {reason} — hint: rendering reads SVG markup, a PDF, a Word document, \
         a workbook, a deck, and an HTML page"
    )
}

struct Fonts {
    resolver: usvg::FontdbResolver,
    family: String,
}

/// The process's font set, built once: walking the machine's font directories must not be repeated
/// per conversion.
fn fonts() -> &'static Fonts {
    static FONTS: OnceLock<Fonts> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        let bundled = db
            .load_font_source(fontdb::Source::Binary(Arc::new(TEXT_FONT.to_vec())))
            .first()
            .copied()
            .expect("the shipped font carries a face");
        let family = db
            .face(bundled)
            .and_then(|face| face.families.first().map(|(name, _)| name.clone()))
            .unwrap_or_default();
        // The engine ends every family list with its generic `serif`, so that generic is pointed at
        // the font the product ships.
        db.set_serif_family(family.clone());
        let db = Arc::new(db);
        Fonts {
            resolver: usvg::FontdbResolver::new(move || db),
            family,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbaImage;
    use tempfile::TempDir;

    const RED_HALF: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">
            <rect width="20" height="20" fill="#ff0000"/></svg>"##;

    fn workspace(files: &[(&str, &[u8])]) -> (TempDir, Workspace) {
        let dir = TempDir::new().unwrap();
        for (name, bytes) in files {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        let ws = Workspace::from_path(dir.path());
        (dir, ws)
    }

    async fn rendered_png(
        access: PathAccess,
        ws: &Workspace,
        name: &str,
        page: Option<u64>,
    ) -> Vec<u8> {
        picture(ws, access, name, page, None)
            .await
            .unwrap_or_else(|error| panic!("{name} renders: {error:#}"))
    }

    async fn rendered(access: PathAccess, ws: &Workspace, name: &str) -> RgbaImage {
        let bytes = rendered_png(access, ws, name, None).await;
        image::load_from_memory(&bytes).unwrap().to_rgba8()
    }

    fn pdf_with_pages(pages: &[(u32, u32)]) -> Vec<u8> {
        let entries: Vec<String> = pages
            .iter()
            .map(|(width, height)| format!("/MediaBox [0 0 {width} {height}]"))
            .collect();
        let contents: Vec<String> = pages
            .iter()
            .map(|(width, height)| format!("1 0 0 rg 0 0 {width} {height} re f"))
            .collect();
        let fixtures: Vec<(&str, &[u8])> = entries
            .iter()
            .zip(&contents)
            .map(|(entries, content)| (entries.as_str(), content.as_bytes()))
            .collect();
        crate::document::test_fixtures::multi_page_pdf(&fixtures)
    }

    fn red_png(path: &Path) {
        RgbaImage::from_pixel(20, 20, image::Rgba([255, 0, 0, 255]))
            .save(path)
            .unwrap();
    }

    #[tokio::test]
    async fn a_resource_outside_the_drawings_own_folder_is_not_drawn() {
        let outside = TempDir::new().unwrap();
        let outside_path = outside.path().join("outside.png");
        red_png(&outside_path);
        let drawing = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">
               <image href="sibling.png" width="20" height="20"/>
               <image href="{}" x="20" width="20" height="20"/></svg>"#,
            outside_path.display()
        );
        let (dir, ws) = workspace(&[("drawing.svg", drawing.as_bytes())]);
        red_png(&dir.path().join("sibling.png"));

        // Out of reach twice over: the caller's gate refuses it under `Workspace`, and the
        // drawing's folder refuses it even where the caller could read everything.
        for access in [PathAccess::Workspace, PathAccess::Unrestricted] {
            let picture = rendered(access, &ws, "drawing.svg").await;
            assert_eq!(
                picture.get_pixel(5, 5).0,
                [255, 0, 0, 255],
                "{access:?}: a sibling of the drawing resolves beside it"
            );
            assert_eq!(
                picture.get_pixel(25, 5).0[3],
                0,
                "{access:?}: a reference outside the drawing's own folder is not read"
            );
        }
    }

    #[tokio::test]
    async fn an_unusable_file_is_refused_with_a_reason_the_caller_can_act_on() {
        let oversized = vec![b'a'; 10 * 1024 * 1024 + 1];
        let (dir, ws) = workspace(&[
            ("empty.svg", b""),
            ("notes.txt", b"this is not markup at all"),
            ("huge.svg", oversized.as_slice()),
        ]);
        red_png(&dir.path().join("picture.png"));

        let refused = |error: anyhow::Error| format!("{error:#}");
        for (name, reason) in [
            ("empty.svg", "is empty"),
            ("notes.txt", "not valid SVG markup"),
            ("picture.png", "not SVG text"),
            ("huge.svg", "too large"),
            ("absent.svg", "File not found"),
        ] {
            let error = picture(&ws, PathAccess::Unrestricted, name, None, None)
                .await
                .expect_err("the file is unusable");
            let text = refused(error);
            assert!(text.contains(reason), "{name}: {text}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(html_capture)]
    async fn a_pdf_page_that_cannot_be_chosen_is_refused_with_the_count() {
        let two_pages = pdf_with_pages(&[(200, 100), (300, 150)]);
        let no_pages = pdf_with_pages(&[]);
        let (_dir, ws) = workspace(&[
            ("two.pdf", two_pages.as_slice()),
            ("none.pdf", no_pages.as_slice()),
            ("drawing.svg", RED_HALF.as_bytes()),
        ]);
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        let _stand_in = crate::tools::render_html::stand_in_for_capture(move |_| {
            counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(tiny_png())
        });

        let refused = |error: anyhow::Error| format!("{error:#}");
        for (path, page, reason) in [
            (
                "two.pdf",
                None,
                "this PDF has 2 pages — name the page to render",
            ),
            ("two.pdf", Some(5), "no page 5: this document has 2 page(s)"),
            ("none.pdf", Some(1), "this PDF has no pages"),
            ("drawing.svg", Some(1), "naming a page is for a PDF"),
            (
                "https://example.com/report",
                Some(1),
                "naming a page is for a PDF",
            ),
        ] {
            let error = picture(&ws, PathAccess::Unrestricted, path, page, None)
                .await
                .expect_err("the page cannot be chosen");
            let text = refused(error);
            assert!(text.contains(reason), "{text}");
        }
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "nothing was captured"
        );
    }

    fn tiny_png() -> Vec<u8> {
        let mut bytes = Vec::new();
        image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 20, 30, 255]))
            .write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
            .unwrap();
        bytes
    }

    #[tokio::test]
    #[serial_test::serial(html_capture)]
    async fn an_html_page_renders_through_the_browser() {
        let png = tiny_png();
        let expected = png.clone();
        let _stand_in = crate::tools::render_html::stand_in_for_capture(move |url| {
            let rest = url
                .strip_prefix("http://127.0.0.1:")
                .unwrap_or_else(|| panic!("the page URL names the loopback server: {url}"));
            let (port, rest) = rest
                .split_once('/')
                .unwrap_or_else(|| panic!("port then token: {url}"));
            assert!(port.parse::<u16>().is_ok(), "{url}");
            let (token, name) = rest
                .split_once('/')
                .unwrap_or_else(|| panic!("token then name: {url}"));
            assert_eq!(token.len(), 64, "the token is random hex: {url}");
            assert!(token.chars().all(|c| c.is_ascii_hexdigit()), "{url}");
            assert_eq!(
                name, "page.html",
                "the page server's root is the page's own folder, not the workspace: {url}"
            );
            Ok(expected.clone())
        });
        // The page sits in a folder of its own, so `page.html` rather than `site/page.html` proves
        // the root.
        let (dir, ws) = workspace(&[]);
        let site = dir.path().join("site");
        std::fs::create_dir_all(&site).unwrap();
        let path = site.join("page.html");
        std::fs::write(&path, b"<!DOCTYPE html><h1>hi</h1>").unwrap();

        let bytes =
            rendered_png(PathAccess::Unrestricted, &ws, &path.to_string_lossy(), None).await;
        assert_eq!(bytes, png, "the capture's bytes are the picture");
    }
}
