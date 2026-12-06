//! The product's renderer: a file or a page in, an ordinary picture out.
//!
//! An SVG is markup, a PDF is a container, and an HTML file or a web address is a page: the product
//! could only read them as text or as extracted pages. This draws them into a PNG, the product's
//! usual picture format, so the file is a picture like any other. Two callers share it — the `read`
//! tool's pictures and the `document` tool's `render` action — so it is a module rather than a tool
//! of its own, and neither the way pictures are shown nor the document pipeline changes.
//!
//! SVG, one page of a PDF, a local HTML file and an http(s) address are the inputs accepted today;
//! a further format is a further input rather than a new entry point.
//!
//! Four rules the implementation exists to hold:
//!
//! * **The caller's boundary.** The drawing, and every resource it refers to, are
//!   resolved through the same gate an ordinary read goes through — on both the
//!   spelling and the canonical target, at the caller's own size limit — so a
//!   conversion never reaches a file the caller could not have read itself, and a
//!   reference is never an unbounded read. A drawing also reaches only the files in
//!   its own folder and below, and a reference outside that is not a refusal: it is
//!   simply not drawn. An HTML page is held to the same two rules — its folder is the
//!   page server's root (see [`super::render_html`]).
//! * **The machine's fonts, the product's font as the answer.** The engine
//!   resolves the families a file names against the machine's own collection, and
//!   would answer a family it cannot find with a hardcoded serif (or drop the span
//!   entirely); the database it is handed answers an unresolved family — and text
//!   that names none — with the font the product ships, so text is drawn rather
//!   than lost (see [`fonts`]).
//! * **A bounded, contained render.** The picture's long side is capped; an
//!   in-process render runs on a blocking thread with a panic that becomes an
//!   ordinary refusal, a compressed input is unwrapped here (bounded by the limit
//!   any input obeys), and a browser capture is bounded by one budget.
//! * **One page of a PDF.** A PDF of several pages is rendered one named page at a
//!   time: the page's visible area (a crop honoured), a refusal that says how many
//!   pages there are when `page` is missing or past the end, and nothing
//!   interactive — form values, comments, links — in the picture.
//!
//! A browser capture never shares the in-process renders' permit pool, so it cannot delay one; the
//! capture's own rules live with it.

use std::borrow::Cow;
use std::io::Cursor;
use std::io::Read as _;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use hayro::hayro_syntax::{DecryptionError, LoadPdfError, Pdf};
use image::ImageFormat;
use resvg::tiny_skia;
use resvg::usvg;
use resvg::usvg::fontdb;
use tokio::sync::Semaphore;

use super::path::PathAccess;
use crate::Workspace;

/// The longest side of a produced picture, in pixels: a drawing or page larger than it is scaled
/// down to it with its aspect ratio kept, and one already smaller is left at its own size; an HTML
/// page is captured at the fixed viewport and then fitted down to it. 2048 is the same order as the
/// page rasters the document readers produce, and bounds one render at 16 MB of pixels.
pub(super) const MAX_LONG_SIDE_PX: u32 = 2048;

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];

const PDF_MAGIC: &[u8; 5] = b"%PDF-";

/// How many in-process renders may run at once, process-wide. The engine is synchronous and one
/// render holds a whole picture's worth of pixels for as long as it runs, so this bounds the work
/// the action can put on the machine at once. HTML renders take [`HTML_RENDERS`] instead: a browser
/// capture must never delay an in-process one.
static RENDERS: Semaphore = Semaphore::const_new(2);

/// How many browser captures may run at once, process-wide — one browser session each, so this
/// bounds the tabs the action can open on the owner's Chrome. A separate permit pool from
/// [`RENDERS`], so an HTML render never delays an in-process one.
static HTML_RENDERS: Semaphore = Semaphore::const_new(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderKind {
    Pdf,
    Svg,
    Html,
}

/// Draw what `requested` names — an SVG, one page of a PDF, an HTML file, or an http(s)
/// address — into a PNG at this action's own quality (long side capped at
/// [`MAX_LONG_SIDE_PX`], never upscaled). `page` names one page of a PDF, and nothing else.
pub(crate) async fn picture(
    ws: &Workspace,
    access: PathAccess,
    requested: &str,
    page: Option<u64>,
    chrome: Option<&std::sync::Arc<super::chrome::ChromeRunSessions>>,
) -> anyhow::Result<Vec<u8>> {
    // An address is never resolved as a file: the page it names is fetched by the product's own
    // browser, under the URL policy a navigation obeys. Any other address scheme is refused as
    // one — `file://` included — rather than looked up as a file path it cannot be.
    if let Some(url) = as_render_url(requested) {
        if page.is_some() {
            return Err(page_is_for_pdf(requested));
        }
        crate::util::http::validate_url(url)
            .map_err(|error| anyhow::anyhow!("cannot render {requested}: {error:#}"))?;
        let workspace = ws.as_path().to_string_lossy();
        let _permit = capture_permit().await;
        // A read's address picture opens in the run's own tab, so its captures accumulate and
        // are released with the run; the render action, with no run behind it, takes a session
        // of its own and stops it. The tab lock is held for the whole capture, so two reads
        // naming one page never interleave in that tab.
        return match chrome {
            Some(chrome) => {
                let _tab = chrome.lock(super::chrome::DEFAULT_TAB).await;
                let session = super::chrome::ChromeTool::new(std::sync::Arc::clone(chrome))
                    .resolve_session(super::chrome::DEFAULT_TAB);
                // The capture's tabs are the run's: register the session so the run-end release
                // sweeps it with everything else the run opened.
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
    // An http(s) spelling that names no host is still an address, not a file path: name the
    // missing host, as the reader does, rather than looking it up.
    if starts_with_http_scheme(requested) {
        anyhow::bail!(
            "cannot render {requested}: it is an http(s) address with no host, and only an \
             address that names a host is rendered as a page"
        );
    }
    // The input is resolved through the read gate before anything else, so a path the caller
    // may not read is never even stat'ed — and the boundary every resource a drawing refers to
    // is held to is this same one.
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
    // A page names one page of a PDF; any other file is a single picture with no pages to
    // choose from, so naming one there is refused rather than silently ignored.
    if page.is_some() && kind != RenderKind::Pdf {
        return Err(page_is_for_pdf(requested));
    }
    let name = requested.to_string();
    match kind {
        RenderKind::Pdf => {
            let render_name = name.clone();
            in_process_render(&name, move || {
                render_pdf_page_png(&data, &render_name, page)
            })
            .await
        }
        RenderKind::Svg => {
            let dir = drawing.parent().unwrap_or(&drawing).to_path_buf();
            let root = ws.as_path().to_path_buf();
            let render_name = name.clone();
            in_process_render(&name, move || {
                render_png(&data, &dir, &root, access, &render_name)
            })
            .await
        }
        RenderKind::Html => html_picture(ws, &drawing, access, requested).await,
    }
}

/// Draw a local HTML page through the product's browser: the page server's root is the file's
/// OWN folder, so the page reaches only the files inside it and below — a stylesheet or an image
/// in a parent folder is not read and simply does not render.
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
    // Both canonical and already reduced to the read gate's spelling, which is the spelling
    // `resolve_read_target` answered the document in.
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

/// One browser-capture permit, process-wide: a capture never takes one of the in-process renders'
/// permits and so never delays one.
async fn capture_permit() -> tokio::sync::SemaphorePermit<'static> {
    HTML_RENDERS
        .acquire()
        .await
        .expect("the browser-capture semaphore is never closed")
}

/// The one refusal for naming a page where there are none to choose from: only a PDF has pages, and
/// neither an address nor a single picture has any.
fn page_is_for_pdf(name: &str) -> anyhow::Error {
    anyhow::anyhow!("cannot render {name}: naming a page is for a PDF — only a PDF has pages")
}

fn as_render_url(requested: &str) -> Option<&str> {
    let trimmed = requested.trim();
    let url = url::Url::parse(trimmed).ok()?;
    (matches!(url.scheme(), "http" | "https") && url.host().is_some()).then_some(trimmed)
}

/// Whether `requested` is spelled as an http(s) address, whatever its case — the test a hostless
/// spelling is caught by before the path branch.
fn starts_with_http_scheme(requested: &str) -> bool {
    let lower = requested.trim().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// The scheme of an address that is not http(s) — a `file://` a caller may try, or any other scheme
/// that carries a host (a single-letter drive prefix does not, so a Windows path stays a path).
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
    if data.starts_with(PDF_MAGIC) {
        RenderKind::Pdf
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
    if opens_as_html(markup) {
        return true;
    }
    matches!(
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("html" | "htm")
    )
}

/// Whether the markup opens as an HTML document, past the comments, processing instructions and
/// declarations a page may put before its doctype or root element: an HTML doctype, or the first
/// element being `<html`.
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

/// Run one in-process render under the shared permit, on a blocking thread, turning a panic in the
/// engine into an ordinary refusal rather than the process's end.
async fn in_process_render(
    name: &str,
    render: impl FnOnce() -> anyhow::Result<Vec<u8>> + Send + 'static,
) -> anyhow::Result<Vec<u8>> {
    let _permit = RENDERS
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

/// Render one page of a PDF into a PNG picture: parse it, choose the page, size the render,
/// rasterize it, encode it. Synchronous, and run on a blocking thread (see
/// [`picture`]). `name` is the caller's own spelling of the input, which every refusal quotes
/// back, and `page_arg` is the page the call named, if any.
#[expect(clippy::cast_precision_loss)] // the cap is 2048, exactly an f32
fn render_pdf_page_png(data: &[u8], name: &str, page_arg: Option<u64>) -> anyhow::Result<Vec<u8>> {
    // The structure parse also settles encryption: hayro decrypts with the empty user password, so
    // an owner-password-only document opens, while one that needs a password is refused. A panic in
    // the parse is an unreadable-input refusal rather than the process's end.
    let pdf = match std::panic::catch_unwind(|| Pdf::new(data.to_vec())) {
        Ok(Ok(pdf)) => pdf,
        Ok(Err(LoadPdfError::Decryption(DecryptionError::PasswordProtected))) => anyhow::bail!(
            "cannot render {name}: it is password-protected — the tool cannot open an encrypted PDF"
        ),
        Ok(Err(_)) | Err(_) => {
            anyhow::bail!(
                "cannot render {name}: its bytes do not form a PDF this renderer can read"
            )
        }
    };
    let count = pdf.pages().len();
    if count == 0 {
        anyhow::bail!("cannot render {name}: this PDF has no pages");
    }
    let page_number = match page_arg {
        Some(page) => {
            // A page argument the platform cannot index is past any document's end, and is refused
            // the same way.
            let page = usize::try_from(page).unwrap_or(usize::MAX);
            if page == 0 || page > count {
                anyhow::bail!(
                    "cannot render {name}: no page {page}: this document has {count} page(s)"
                );
            }
            page
        }
        None => match count {
            1 => 1,
            count => anyhow::bail!(
                "cannot render {name}: this PDF has {count} pages — name the page to render with \
                 \"page\""
            ),
        },
    };
    // The number was checked against the length of this same page tree, so the lookup cannot miss.
    let page = pdf
        .pages()
        .get(page_number - 1)
        .expect("the page number was checked against this page tree");
    // A page is never enlarged past its own size — the cap only brings a large one down — and its
    // pixels come from the one page-to-pixels render the document readings share; the cap and the
    // PNG encoding are this module's own.
    let Some(image) = crate::document::render_page_image(page, MAX_LONG_SIDE_PX as f32, 1.0) else {
        anyhow::bail!(
            "cannot render {name}: the page produced no pixels — hint: try a different page or \
             file"
        );
    };
    let mut png = Vec::new();
    image
        .write_to(&mut Cursor::new(&mut png), ImageFormat::Png)
        .map_err(|error| {
            anyhow::anyhow!("cannot render {name}: the picture could not be encoded ({error})")
        })?;
    Ok(png)
}

/// Render one drawing into a PNG picture: parse it, size it, rasterize it, encode it. Synchronous,
/// and run on a blocking thread (see [`picture`]). `dir` is the drawing's own directory, so a
/// relative reference resolves beside it, and `name` is the caller's own spelling of the input,
/// which every refusal quotes back.
fn render_png(
    data: &[u8],
    dir: &Path,
    workspace_root: &Path,
    access: PathAccess,
    name: &str,
) -> anyhow::Result<Vec<u8>> {
    let markup = markup(data, name)?;
    let fonts = fonts();
    // A referenced file is loaded by the engine's own resolver — its format handling (raster
    // magics, nested SVG) is not restated here — once `resolve_reference_target` has put the
    // caller's own gate in front of it.
    let load_reference = usvg::ImageHrefResolver::default_string_resolver();
    // The drawing's own folder is the second fence, beside the caller's gate: a stylesheet or an
    // image in a parent folder is out of reach here exactly as it is for a page, so it is skipped
    // rather than drawn.
    let own_dir = dir.to_path_buf();

    let render_options = usvg::Options {
        resources_dir: Some(dir.to_path_buf()),
        // The engine's own font selection, on the database `fonts` built: the machine's faces, with
        // the shipped font answering what they cannot (and answering the text that names no family,
        // through the family below).
        font_family: fonts.family.clone(),
        fontdb: Arc::clone(&fonts.db),
        image_href_resolver: usvg::ImageHrefResolver {
            resolve_data: usvg::ImageHrefResolver::default_data_resolver(),
            resolve_string: Box::new(move |href, options| {
                let candidate = super::path::normalize_path(&options.get_abs_path(Path::new(href)));
                // Both rules at once: the caller may read it, and it sits inside the drawing's own
                // folder. A reference outside either is not a refusal — it is simply not drawn.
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
                load_reference(&approved.to_string_lossy(), options)
            }),
        },
        ..usvg::Options::default()
    };
    let tree =
        usvg::Tree::from_data(&markup, &render_options).map_err(|error| refusal(name, &error))?;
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

/// The scale factor one drawing is rendered at: its own size, or the cap when it is larger — and
/// never more than one, so a small drawing stays crisp.
#[expect(clippy::cast_precision_loss)] // the cap is 2048, exactly an f32
fn render_scale(size: usvg::Size) -> f32 {
    (MAX_LONG_SIDE_PX as f32 / size.width().max(size.height())).min(1.0)
}

/// One axis of the produced picture, in pixels: rounded, at least one, and never past the cap.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)] // clamped into [1, MAX_LONG_SIDE_PX] first
fn pixels(value: f32) -> u32 {
    value.round().clamp(1.0, MAX_LONG_SIDE_PX as f32) as u32
}

/// The drawing's own markup: the bytes as they are, or the gzip stream they are wrapped in,
/// unwrapped. The unwrapping is this module's own rather than the engine's, whose `svgz` feature is
/// deliberately not enabled: the engine's path reads a whole stream into memory with no bound,
/// while the file it was handed is already bounded — and stays bounded here, by that same limit.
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

/// Why the engine would not read a file, said the way the caller can act on it.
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
        "cannot render {name}: {reason} — hint: rendering reads SVG markup, a PDF, and an HTML \
         page"
    )
}

struct Fonts {
    db: Arc<fontdb::Database>,
    family: String,
}

/// The process's font set, built once: finding the machine's fonts walks its font directories and
/// maps every face, which a conversion must not repeat.
fn fonts() -> &'static Fonts {
    static FONTS: OnceLock<Fonts> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        let bundled = db
            .load_font_source(fontdb::Source::Binary(Arc::new(
                crate::docgen::TEXT_FONT_DATA.to_vec(),
            )))
            .first()
            .copied()
            .expect("the shipped font carries a face");
        let family = db
            .face(bundled)
            .and_then(|face| face.families.first().map(|(name, _)| name.clone()))
            .unwrap_or_default();
        // What answers a family the machine cannot supply: the engine's selector ends every family
        // list with its generic `serif`, and answers with what that names — the machine's own
        // serif, where the machine has one — so this environment's generic is pointed at the font
        // the product ships.
        db.set_serif_family(family.clone());
        Fonts {
            db: Arc::new(db),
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

    /// One drawing's rendered picture: the drawing, its own size, and the ink and transparency it
    /// must show at the given points.
    struct DrawingCase {
        name: &'static str,
        file: &'static str,
        svg: String,
        expected: (u32, u32),
        ink: Option<(u32, u32, [u8; 4])>,
        transparent: Option<(u32, u32)>,
    }

    #[tokio::test]
    async fn drawing_render_cases() {
        let sized = |side: &str| {
            format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="1000">
                   <rect width="{side}" height="1000" fill="#ff0000"/></svg>"##
            )
        };
        for case in [
            DrawingCase {
                name: "a drawing renders at its own size, keeping its transparency",
                file: "drawing.svg",
                svg: RED_HALF.to_string(),
                expected: (40, 20),
                ink: Some((5, 5, [255, 0, 0, 255])),
                transparent: Some((35, 5)),
            },
            DrawingCase {
                name: "a drawing past the cap is scaled down, its aspect ratio kept",
                file: "large.svg",
                svg: sized("4000"),
                expected: (2048, 512),
                ink: None,
                transparent: None,
            },
            DrawingCase {
                name: "a drawing inside the cap keeps its own size",
                file: "small.svg",
                svg: sized("1"),
                expected: (1, 1000),
                ink: None,
                transparent: None,
            },
        ] {
            let (_dir, ws) = workspace(&[(case.file, case.svg.as_bytes())]);
            let picture = rendered(PathAccess::Unrestricted, &ws, case.file).await;
            assert_eq!(picture.dimensions(), case.expected, "[{}]", case.name);
            if let Some((x, y, rgba)) = case.ink {
                assert_eq!(
                    picture.get_pixel(x, y).0,
                    rgba,
                    "[{}] the drawing's fill",
                    case.name
                );
            }
            if let Some((x, y)) = case.transparent {
                assert_eq!(
                    picture.get_pixel(x, y).0[3],
                    0,
                    "[{}] what the drawing leaves out stays transparent",
                    case.name
                );
            }
        }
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

        // The second reference is out of reach twice over: the caller's gate refuses it under
        // `Workspace`, and the drawing's own folder refuses it even where the caller could read
        // everything.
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
    async fn a_pdf_page_becomes_a_picture_of_the_page() {
        // One small landscape page and one tall page past the cap: the first keeps its own size and
        // aspect ratio, the second is scaled down with its long side capped and its portrait
        // orientation kept.
        let small = pdf_with_pages(&[(200, 100)]);
        let large = pdf_with_pages(&[(100, 4000)]);
        let (_dir, ws) = workspace(&[("small.pdf", &small), ("large.pdf", &large)]);

        let bytes = rendered_png(PathAccess::Unrestricted, &ws, "small.pdf", None).await;
        assert_eq!(
            &bytes[..8],
            &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
            "a PDF page becomes an ordinary PNG"
        );
        let picture = image::load_from_memory(&bytes).unwrap().to_rgba8();
        assert_eq!(
            picture.dimensions(),
            (200, 100),
            "a page inside the cap keeps its own size and landscape orientation"
        );

        let tall = rendered(PathAccess::Unrestricted, &ws, "large.pdf").await;
        assert_eq!(
            tall.height(),
            MAX_LONG_SIDE_PX,
            "a page past the cap is scaled down to its long side"
        );
        assert!(
            tall.width() < tall.height(),
            "the page's portrait orientation is kept"
        );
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
        // The page sits in a folder of its own, so its address being `page.html` rather than
        // `site/page.html` is what proves the root.
        let (dir, ws) = workspace(&[]);
        let site = dir.path().join("site");
        std::fs::create_dir_all(&site).unwrap();
        let path = site.join("page.html");
        std::fs::write(&path, b"<!DOCTYPE html><h1>hi</h1>").unwrap();

        let bytes =
            rendered_png(PathAccess::Unrestricted, &ws, &path.to_string_lossy(), None).await;
        assert_eq!(bytes, png, "the capture's bytes are the picture");
    }

    /// One address call: what it renders (the captured URL) or the refusal it must produce.
    struct AddressCase {
        name: &'static str,
        path: &'static str,
        captured_url: Option<&'static str>,
        refused: Option<&'static str>,
    }

    #[tokio::test]
    #[serial_test::serial(html_capture)]
    async fn address_render_cases() {
        for case in [
            AddressCase {
                name: "an address renders the url it names",
                path: " https://example.com/report ",
                captured_url: Some("https://example.com/report"),
                refused: None,
            },
            AddressCase {
                name: "a file address is never captured",
                path: "file:///etc/passwd",
                captured_url: None,
                refused: Some("only an http(s) address"),
            },
            AddressCase {
                name: "an ftp address is never captured",
                path: "ftp://example.com/file",
                captured_url: None,
                refused: Some("only an http(s) address"),
            },
            AddressCase {
                name: "a hostless https address names the missing host",
                path: "https://",
                captured_url: None,
                refused: Some("no host"),
            },
        ] {
            let png = tiny_png();
            let expected = png.clone();
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let counted = Arc::clone(&calls);
            let want = case.captured_url;
            let _stand_in = crate::tools::render_html::stand_in_for_capture(move |url| {
                counted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                assert_eq!(Some(url), want, "[{}] unexpected capture URL", case.name);
                Ok(expected.clone())
            });
            let (_dir, ws) = workspace(&[]);

            if let Some(reason) = case.refused {
                let error = picture(&ws, PathAccess::Unrestricted, case.path, None, None)
                    .await
                    .expect_err("only http(s) addresses are pages");
                assert!(
                    format!("{error:#}").contains(reason),
                    "[{}] {error:#}",
                    case.name
                );
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::Relaxed),
                    0,
                    "[{}] nothing was captured",
                    case.name
                );
            } else {
                let bytes = rendered_png(PathAccess::Unrestricted, &ws, case.path, None).await;
                assert_eq!(
                    bytes, png,
                    "[{}] the capture's bytes are the picture",
                    case.name
                );
            }
        }
    }
}
