//! Pre-processing for media markers in chat content. A body is split into the two blocks a bubble
//! draws — its attachments and its text — because iced's markdown parser drains every accumulated
//! inline span into an `Image` item's `alt`, so a picture drawn *inside* a paragraph swallows the
//! text beside it. Extracting at render time means stored history renders correctly too, and
//! picture syntax is escaped before `markdown::parse()` so no picture item is produced. Every
//! marker is judged by the one rule in [`crate::channels::marker_rule`]: a marker that cannot be
//! attached becomes its refusal notice in the text. `[KIND:path]` is defined by [`MediaMarkerKind`]
//! in `src/channels/contract.rs`, from which [`MEDIA_MARKER_RE`] is generated — the single source
//! of truth for every kind, in any casing. A file attachment is a label row whose click reaches
//! the surface's reveal callback; markdown links never trigger a reveal.

use iced::widget::{Column, image, markdown, text};
use iced::{ContentFit, Element, Length};
use std::borrow::Borrow;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use super::{selectable, theme, widgets};
use crate::channels::contract::media_target;
use crate::channels::marker_rule::{self, MarkerRule, ResolvedMarker};
use crate::channels::marker_scan::{self, ClassifiedMedia, MarkerReplacement, Resolved};
use crate::gui::markdown_breaks;
use crate::surface::{MediaKind, MediaRef, MediaSource, SurfaceOp};
use crate::util::{UnwrapPoison, file_name_or_path};

/// The `image` crate, aliased because `image` here is iced's widget module.
use ::image as image_crate;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MediaAttachment {
    /// The picture to draw, or `None` for a named file and for a picture whose payload is gone.
    pub image: Option<String>,
    /// How a plain-text rendition names it — `🖼️ image`, `🎵 song.mp3`, `🎬 Video: clip.mp4`.
    pub label: String,
    pub reveal: Option<String>,
}

pub(crate) struct Preprocessed {
    pub text: String,
    pub attachments: Vec<MediaAttachment>,
}

impl Preprocessed {
    /// The body as plain text: one line per attachment, then the text, in the order it is drawn.
    #[must_use]
    pub fn display_text(&self) -> String {
        let mut out = self
            .attachments
            .iter()
            .map(|attachment| attachment.label.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        if !self.text.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&self.text);
        }
        out
    }
}

/// Pre-process a content string into the text to parse and the attachments the text no longer
/// carries, in body order. `roots` anchor the marker targets; `admin` is the owning account's side
/// of the marker rule.
pub(crate) fn preprocess(content: &str, roots: &[PathBuf], admin: bool) -> Preprocessed {
    let scanned = marker_scan::scan(content, MarkerRule::new(admin, roots));
    let resolved = scanned
        .edits
        .into_iter()
        .map(|edit| {
            let replacement = match edit.replacement {
                MarkerReplacement::Text(text) => Resolved::Text(text),
                MarkerReplacement::Media(media) => Resolved::Media(attachment_from_media(media)),
            };
            (edit.range, replacement)
        })
        .collect();
    let (text, attachments) = marker_scan::apply_edits(&scanned.text, resolved);
    Preprocessed {
        text: marker_rule::unescape_markers(&text),
        attachments,
    }
}

/// Parse a chat body for display: extract its markers, escape the HTML-classified regions, turn
/// soft breaks into hard ones and parse what is left, returning the markdown items, the
/// attachments and the plain-text rendition the measurement uses. Both chat surfaces run exactly
/// this pipeline.
pub(crate) fn parse_body(
    content: &str,
    roots: &[PathBuf],
    admin: bool,
) -> (Vec<markdown::Item>, Vec<MediaAttachment>, String) {
    let rendered = preprocess(content, roots, admin);
    let display_text = rendered.display_text();
    (
        parse_markdown(&rendered.text),
        rendered.attachments,
        display_text,
    )
}

/// Parse chat markdown for display: escape HTML-classified regions and markdown picture syntax,
/// turn soft breaks into hard ones, and parse what is left. Picture syntax is escaped because not
/// every caller has run the media scan (an echo of a sent message carries the typed text), and
/// text the scan produced or joined is not re-scanned either, so escaping here keeps any picture
/// syntax from reaching the parser.
pub(crate) fn parse_markdown(text: &str) -> Vec<markdown::Item> {
    let pictures = escape_markdown_pictures(text);
    let escaped = markdown_breaks::escape_html_blocks(&pictures);
    let with_breaks = markdown_breaks::hard_breaks(&escaped);
    markdown::parse(&with_breaks).collect()
}

/// Escape the opening `[` of every markdown picture so it draws as literal text instead of an
/// image item; the displayed text is unchanged.
fn escape_markdown_pictures(text: &str) -> String {
    if !text.contains("![") {
        return text.to_string();
    }
    let pictures = crate::util::markdown::scan(text).pictures;
    if pictures.is_empty() {
        return text.to_string();
    }
    let mut out = text.to_string();
    for (range, _) in pictures.iter().rev() {
        let bracket = if out.as_bytes().get(range.start) == Some(&b'!') {
            range.start + 1
        } else {
            range.start
        };
        if out.as_bytes().get(bracket) == Some(&b'[') {
            out.insert(bracket, '\\');
        }
    }
    out
}

/// One classified marker as the desktop's attachment: a picture, a labelled file, or an audio/video
/// label. The head registers local files as media objects; this path renders them locally.
fn attachment_from_media(media: ClassifiedMedia) -> MediaAttachment {
    let kind = MediaKind::from_marker(media.kind());
    let name = media.name().to_string();
    match media {
        ClassifiedMedia::Inline { data_uri, .. } => picture_attachment(&data_uri, None),
        ClassifiedMedia::Remote { url, .. } => match kind {
            MediaKind::Image => picture_attachment(&url, Some(&name)),
            _ => MediaAttachment {
                image: None,
                label: kind.label_for(&name),
                reveal: None,
            },
        },
        ClassifiedMedia::Local { path, .. } => {
            let path = path.to_string_lossy().to_string();
            match kind {
                MediaKind::Image => picture_attachment(&path, Some(&name)),
                MediaKind::File => MediaAttachment {
                    image: None,
                    label: kind.label_for(&name),
                    reveal: Some(path),
                },
                _ => MediaAttachment {
                    image: None,
                    label: kind.label_for(&name),
                    reveal: None,
                },
            }
        }
    }
}

fn picture_attachment(image: &str, label_target: Option<&str>) -> MediaAttachment {
    let stripped = image.starts_with(crate::util::DATA_URI_OMITTED_PREFIX);
    MediaAttachment {
        image: (!stripped).then(|| image.to_string()),
        label: if media_target::is_inline_payload(image) {
            MediaKind::INLINE_IMAGE_LABEL.to_string()
        } else {
            MediaKind::Image.label_for(file_name_or_path(label_target.unwrap_or(image)))
        },
        reveal: None,
    }
}

/// Maximum longest side (px) of the rendered image the GUI keeps per image — a 16 MiB RGBA tile; a
/// larger valid raster is downscaled to it.
const MAX_IMAGE_LONGEST_SIDE_PX: u32 = 2048;

fn downscale_raster(width: u32, height: u32, rgba: Vec<u8>) -> Option<(u32, u32, Vec<u8>)> {
    if width <= MAX_IMAGE_LONGEST_SIDE_PX && height <= MAX_IMAGE_LONGEST_SIDE_PX {
        return Some((width, height, rgba));
    }
    // `thumbnail` keeps the aspect ratio and only shrinks when the image exceeds the box.
    let img = image_crate::DynamicImage::ImageRgba8(image_crate::RgbaImage::from_raw(
        width, height, rgba,
    )?);
    let resized = img
        .thumbnail(MAX_IMAGE_LONGEST_SIDE_PX, MAX_IMAGE_LONGEST_SIDE_PX)
        .into_rgba8();
    Some((resized.width(), resized.height(), resized.into_raw()))
}

/// Decode `bytes` as a native raster and downscale it to the display cap, or `None` on any failure.
/// The decode reuses the shared [`media_target::raster_decode_limits`] budget.
#[must_use]
fn render_raster(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let (width, height, rgba) =
        media_target::decode_raster_bytes(bytes, media_target::raster_decode_limits())?;
    downscale_raster(width, height, rgba)
}

/// Decode and validate the image in a `data:…` URI, or `None` on any failure. Vets the URI through
/// the declared-subtype==actual-bytes gate (a `data:image/png` holding JPEG bytes is rejected).
#[must_use]
fn decode_data_uri_image(uri: &str) -> Option<(u32, u32, Vec<u8>)> {
    let (width, height, rgba) =
        media_target::decode_native_data_uri(uri, media_target::raster_decode_limits())?;
    downscale_raster(width, height, rgba)
}

/// A bounded least-recently-used cache: `get` bumps recency, `insert` evicts the oldest at
/// capacity.
pub(super) struct BoundedLruCache<K, V> {
    entries: HashMap<K, V>,
    lru: VecDeque<K>,
    cap: usize,
}

impl<K, V> BoundedLruCache<K, V>
where
    K: Hash + Eq + Clone,
{
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru: VecDeque::new(),
            cap,
        }
    }

    pub(super) fn get<Q>(&mut self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hit = self.entries.get(key);
        if hit.is_some() {
            if let Some(pos) = self.lru.iter().position(|k| k.borrow() == key) {
                let key = self.lru.remove(pos).expect("position found by iteration");
                self.lru.push_back(key);
            }
        }
        hit
    }

    pub(super) fn insert(&mut self, key: K, value: V) {
        // Remove any existing occurrence so a re-insert moves the key to the most-recent position
        // exactly once.
        if let Some(pos) = self.lru.iter().position(|k| k == &key) {
            self.lru.remove(pos);
        }
        self.entries.insert(key.clone(), value);
        self.lru.push_back(key);
        while self.entries.len() > self.cap {
            let oldest = self
                .lru
                .pop_front()
                .expect("lru mirrors entries, so a front key always exists");
            self.entries.remove(&oldest);
        }
    }
}

/// Maximum decoded-image outcomes retained per cache (up to 16 MiB of RGBA each).
const MAX_CACHED_IMAGES: usize = 32;

#[derive(Debug)]
pub(super) enum CachedImage {
    /// Successfully decoded; the stable handle keeps the wgpu texture Id stable across frames.
    Decoded(image::Handle),
    Failed,
}

impl CachedImage {
    fn from_raster(raster: Option<(u32, u32, Vec<u8>)>) -> Self {
        match raster {
            Some((width, height, rgba)) => {
                Self::Decoded(image::Handle::from_rgba(width, height, rgba))
            }
            None => Self::Failed,
        }
    }

    fn handle(&self) -> Option<image::Handle> {
        match self {
            Self::Decoded(handle) => Some(handle.clone()),
            Self::Failed => None,
        }
    }
}

/// Process-lifetime cache of data-URI decode outcomes, keyed by the full data-URI string.
static DATA_URI_IMAGE_CACHE: LazyLock<Mutex<BoundedLruCache<String, CachedImage>>> =
    LazyLock::new(|| Mutex::new(BoundedLruCache::with_capacity(MAX_CACHED_IMAGES)));

/// Return the cached outcome for `key`, decoding and caching it on a miss. A cached
/// [`CachedImage::Failed`] is a hit that yields `None`; the decode runs with the lock released.
#[must_use]
pub(super) fn cached_image<K, Q>(
    cache: &Mutex<BoundedLruCache<K, CachedImage>>,
    key: &Q,
    decode: impl FnOnce() -> Option<(u32, u32, Vec<u8>)>,
) -> Option<image::Handle>
where
    K: Hash + Eq + Clone + Borrow<Q>,
    Q: Hash + Eq + ToOwned<Owned = K> + ?Sized,
{
    if let Some(cached) = cache.lock().unwrap_poison().get(key) {
        return cached.handle();
    }
    let outcome = CachedImage::from_raster(decode());
    let handle = outcome.handle();
    cache.lock().unwrap_poison().insert(key.to_owned(), outcome);
    handle
}

/// A stable, cached iced handle for the image in a `data:…` URI, or `None`; an over-cap payload is
/// refused before the cache is consulted.
#[must_use]
fn data_uri_image_handle(uri: &str) -> Option<image::Handle> {
    media_target::data_uri_base64_payload(uri)?;
    cached_image(&DATA_URI_IMAGE_CACHE, uri, || decode_data_uri_image(uri))
}

/// Process-lifetime cache of local-image decode outcomes, keyed by (canonical path, mtime).
static LOCAL_IMAGE_CACHE: LazyLock<Mutex<BoundedLruCache<(PathBuf, SystemTime), CachedImage>>> =
    LazyLock::new(|| Mutex::new(BoundedLruCache::with_capacity(MAX_CACHED_IMAGES)));

/// A stable, cached iced handle for a local image file, or `None` when it cannot be drawn.
#[must_use]
fn local_path_image_handle(path: &str) -> Option<image::Handle> {
    let p = Path::new(path);
    if !p.is_absolute() {
        return None;
    }
    let meta = std::fs::metadata(p).ok()?;
    // Shared 50 MiB cap: a huge file is refused from metadata alone, never opened.
    if !meta.is_file() || meta.len() > crate::util::INBOUND_IMAGE_MAX_INPUT_BYTES {
        return None;
    }
    let mtime = meta.modified().ok()?;
    let canonical = crate::util::canonical_or_self(p);
    cached_image(&LOCAL_IMAGE_CACHE, &(canonical.clone(), mtime), || {
        std::fs::read(&canonical)
            .ok()
            .and_then(|b| render_raster(&b))
    })
}

/// Reveal a marker's target in the platform file manager; only an existing readable regular file
/// under the shared marker rule — the account's own side and roots — is handed over.
pub(crate) fn reveal_file_marker(
    target: &str,
    roots: &[PathBuf],
    admin: bool,
) -> Result<(), String> {
    let rule = MarkerRule::strict(admin, roots);
    match marker_rule::resolve_marker(crate::channels::MediaMarkerKind::File, target, &rule) {
        ResolvedMarker::Local { path, .. } => crate::util::reveal_in_file_manager(&path),
        ResolvedMarker::Refused { reason, .. } => Err(format!(
            "Could not open \"{}\": {reason}",
            media_target::marker_name(target)
        )),
        _ => Err(format!(
            "Could not open \"{}\": it names no local file.",
            media_target::marker_name(target)
        )),
    }
}

/// Where one attachment's picture comes from: an inline payload, a local path, or a head media
/// object fetched by id.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PictureSource {
    DataUri(String),
    LocalPath(String),
    Head(HeadImageKey),
}

/// One attachment ready to draw, whichever surface produced it.
struct RenderAttachment {
    label: String,
    picture: Option<PictureSource>,
    reveal: Option<String>,
}

/// The drawn body of one message: its attachment group above its whole text, never interleaved.
#[expect(
    clippy::large_types_passed_by_value,
    reason = "mirrors `markdown::view`, which hands the settings over by value"
)]
pub(crate) fn body<'a, Message: 'a>(
    attachments: &'a [MediaAttachment],
    items: &'a [markdown::Item],
    settings: markdown::Settings,
    on_link_click: impl Fn(String) -> Message + Clone + 'a,
    on_reveal: impl Fn(String) -> Message + Clone + 'a,
    fallback: impl FnOnce() -> Element<'a, Message>,
) -> Element<'a, Message> {
    let rendered: Vec<RenderAttachment> = attachments
        .iter()
        .map(|attachment| RenderAttachment {
            label: attachment.label.clone(),
            picture: attachment.image.as_deref().map(|url| {
                if url.starts_with("data:") {
                    PictureSource::DataUri(url.to_string())
                } else {
                    PictureSource::LocalPath(url.to_string())
                }
            }),
            reveal: attachment.reveal.clone(),
        })
        .collect();
    render_body(
        &rendered,
        items,
        settings,
        on_link_click,
        on_reveal,
        fallback,
    )
}

#[expect(
    clippy::large_types_passed_by_value,
    reason = "mirrors `markdown::view`, which hands the settings over by value"
)]
fn render_body<'a, Message: 'a>(
    attachments: &[RenderAttachment],
    items: &'a [markdown::Item],
    settings: markdown::Settings,
    on_link_click: impl Fn(String) -> Message + Clone + 'a,
    on_reveal: impl Fn(String) -> Message + Clone + 'a,
    fallback: impl FnOnce() -> Element<'a, Message>,
) -> Element<'a, Message> {
    let text_size = f32::from(settings.text_size);
    let group = render_attachment_group(attachments, text_size, on_reveal);
    let text =
        (!items.is_empty()).then(|| selectable::markdown::view(items, settings).map(on_link_click));
    match (group, text) {
        (Some(group), Some(text)) => Column::with_children(vec![group, text])
            .spacing(theme::SPACE_6)
            .into(),
        (Some(group), None) => group,
        (None, Some(text)) => text,
        (None, None) => fallback(),
    }
}

/// The attachment group of a rendered body, in the order the content carried them.
fn render_attachment_group<'a, Message: 'a>(
    attachments: &[RenderAttachment],
    text_size: f32,
    on_reveal: impl Fn(String) -> Message + Clone + 'a,
) -> Option<Element<'a, Message>> {
    if attachments.is_empty() {
        return None;
    }
    let rows: Vec<Element<'a, Message>> = attachments
        .iter()
        .map(|attachment| match &attachment.picture {
            // A picture the content names: drawn from the cached bounded decode, or named by its
            // label — never a broken image.
            Some(source) => picture_row(source, &attachment.label, text_size),
            None => label_row(attachment, text_size, on_reveal.clone()),
        })
        .collect();
    Some(Column::with_children(rows).spacing(theme::SPACE_6).into())
}

fn picture_row<'a, Message: 'a>(
    source: &PictureSource,
    label: &str,
    text_size: f32,
) -> Element<'a, Message> {
    let handle = match source {
        PictureSource::DataUri(url) => data_uri_image_handle(url),
        PictureSource::LocalPath(path) => local_path_image_handle(path),
        PictureSource::Head(media_id) => head_image_handle(media_id),
    };
    match handle {
        Some(handle) => image::Image::new(handle)
            .width(Length::Fill)
            .content_fit(ContentFit::Contain)
            .into(),
        None => label_text(label, text_size),
    }
}

/// A named attachment's row: the same plain label as any other — no colour, no underline, no
/// chrome.
fn label_row<'a, Message: 'a>(
    attachment: &RenderAttachment,
    text_size: f32,
    on_reveal: impl Fn(String) -> Message + 'a,
) -> Element<'a, Message> {
    match &attachment.reveal {
        Some(target) => {
            let label = text::Span::new(attachment.label.clone()).link(target.clone());
            selectable::rich_text([label])
                .size(text_size)
                .on_link_click(on_reveal)
                .into()
        }
        None => label_text(&attachment.label, text_size),
    }
}

fn label_text<'a, Message: 'a>(label: &str, text_size: f32) -> Element<'a, Message> {
    widgets::selectable_text(label.to_string(), theme::TEXT_PRIMARY)
        .size(text_size)
        .into()
}

/// One head image's cache key: the media id plus the file's modification time, so an image
/// replaced at the same canonical path is fetched again.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct HeadImageKey {
    pub media_id: String,
    pub modified: u64,
}

/// Where a surface attachment's picture comes from: an inline `data:` URI or a head media object
/// fetched by id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImageSource {
    Inline(String),
    Head(HeadImageKey),
}

/// One media reference of a surface message, ready to draw: its reference, an optional picture
/// source, and a media id a file row reveals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SurfaceAttachment {
    pub media: MediaRef,
    pub image: Option<ImageSource>,
    pub reveal: Option<String>,
}

/// Build the attachments of one message part from the surface's media references.
pub(crate) fn attachments_from_refs(refs: &[MediaRef]) -> Vec<SurfaceAttachment> {
    refs.iter().map(surface_attachment).collect()
}

fn surface_attachment(media: &MediaRef) -> SurfaceAttachment {
    let (image, reveal) = match (media.kind, &media.source) {
        (MediaKind::Image, MediaSource::Inline { data_uri }) => {
            (Some(ImageSource::Inline(data_uri.clone())), None)
        }
        (MediaKind::Image, MediaSource::Head) if media.is_head() => (
            Some(ImageSource::Head(HeadImageKey {
                media_id: media.id.clone(),
                modified: media.modified,
            })),
            None,
        ),
        (MediaKind::File, MediaSource::Head) if media.is_head() => (None, Some(media.id.clone())),
        _ => (None, None),
    };
    SurfaceAttachment {
        media: media.clone(),
        image,
        reveal,
    }
}

/// Process-lifetime cache of head media images, keyed by media id and modification time.
static HEAD_IMAGE_CACHE: LazyLock<Mutex<BoundedLruCache<HeadImageKey, CachedImage>>> =
    LazyLock::new(|| Mutex::new(BoundedLruCache::with_capacity(MAX_CACHED_IMAGES)));

/// Whether `key`'s image outcome (decoded or failed) is already cached.
#[must_use]
pub(crate) fn head_image_cached(key: &HeadImageKey) -> bool {
    HEAD_IMAGE_CACHE.lock().unwrap_poison().get(key).is_some()
}

fn head_image_handle(key: &HeadImageKey) -> Option<image::Handle> {
    HEAD_IMAGE_CACHE
        .lock()
        .unwrap_poison()
        .get(key)
        .and_then(CachedImage::handle)
}

/// Insert a fetched image's decode outcome into the head cache.
pub(crate) fn cache_head_image(key: HeadImageKey, bytes: &[u8]) {
    let outcome = CachedImage::from_raster(render_raster(bytes));
    HEAD_IMAGE_CACHE.lock().unwrap_poison().insert(key, outcome);
}

/// Remember that a head media object is absent, so the placeholder is not re-fetched on every
/// event.
pub(crate) fn cache_missing_head_image(key: HeadImageKey) {
    HEAD_IMAGE_CACHE
        .lock()
        .unwrap_poison()
        .insert(key, CachedImage::Failed);
}

/// Fetch one head media object's bytes and cache its decoded picture. A missing object is cached
/// as failed; a transient failure is not, so the picture can load on a later attempt.
pub(crate) async fn fetch_image(key: HeadImageKey) -> Result<(), String> {
    let fetched = super::surface_client::request(SurfaceOp::MediaFetch {
        media_id: key.media_id.clone(),
    })
    .await
    .and_then(crate::surface::SurfaceResponse::into_media_fetch);
    match fetched {
        Ok(fetched) => {
            cache_head_image(key, &fetched.bytes);
            Ok(())
        }
        Err(message) => {
            if crate::surface::media::is_missing_media_error(&message) {
                cache_missing_head_image(key);
            }
            Err(message)
        }
    }
}

/// The drawn body of one surface message part: its attachment group above its whole text, never
/// interleaved.
#[expect(
    clippy::large_types_passed_by_value,
    reason = "mirrors `markdown::view`, which hands the settings over by value"
)]
pub(crate) fn surface_body<'a, Message: 'a>(
    attachments: &'a [SurfaceAttachment],
    items: &'a [markdown::Item],
    settings: markdown::Settings,
    on_link_click: impl Fn(String) -> Message + Clone + 'a,
    on_reveal: impl Fn(String) -> Message + Clone + 'a,
    fallback: impl FnOnce() -> Element<'a, Message>,
) -> Element<'a, Message> {
    let rendered: Vec<RenderAttachment> = attachments
        .iter()
        .map(|attachment| RenderAttachment {
            label: attachment.media.label(),
            picture: attachment.image.as_ref().map(|source| match source {
                ImageSource::Inline(data_uri) => PictureSource::DataUri(data_uri.clone()),
                ImageSource::Head(media_id) => PictureSource::Head(media_id.clone()),
            }),
            reveal: attachment.reveal.clone(),
        })
        .collect();
    render_body(
        &rendered,
        items,
        settings,
        on_link_click,
        on_reveal,
        fallback,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_follows_the_one_marker_rule_for_admin_and_guest() {
        let root_dir = tempfile::tempdir().unwrap();
        let outside_dir = tempfile::tempdir().unwrap();
        let inside = root_dir.path().join("ok.txt");
        let outside = outside_dir.path().join("secret.txt");
        std::fs::write(&inside, b"ok").unwrap();
        std::fs::write(&outside, b"secret").unwrap();
        let roots = vec![root_dir.path().to_path_buf()];

        let guest_text = format!("see [FILE:{}]", outside.display());
        let guest = preprocess(&guest_text, &roots, false);
        assert!(guest.attachments.is_empty());
        assert!(guest.text.contains("Could not send"), "{}", guest.text);
        let admin = preprocess(&guest_text, &roots, true);
        assert_eq!(admin.attachments.len(), 1);
        assert!(!admin.text.contains("Could not send"), "{}", admin.text);
        assert_eq!(
            preprocess(&format!("see [FILE:{}]", inside.display()), &roots, false)
                .attachments
                .len(),
            1
        );

        let fenced = format!("```\n[FILE:{}]\n```", inside.display());
        let scanned = preprocess(&fenced, &roots, true);
        assert!(scanned.attachments.is_empty());
        assert!(scanned.text.contains("[FILE:"), "{}", scanned.text);

        let escaped = preprocess("inert \\[FILE:/etc/hosts] stays", &[], true);
        assert!(escaped.attachments.is_empty());
        assert!(
            escaped.text.contains("\\[FILE:/etc/hosts]"),
            "{}",
            escaped.text
        );

        let peer = "look ![x](/etc/passwd) `[FILE:/etc/hosts]` [FILE:/etc/passwd]";
        let shown = preprocess(&marker_rule::defuse_markers(peer), &[], true);
        assert!(shown.attachments.is_empty());
        assert!(
            marker_rule::markers_in_text(&shown.text).is_empty(),
            "defused text stays inert after display decoding: {}",
            shown.text
        );
        assert_eq!(
            shown.text.replace('\u{2061}', ""),
            peer,
            "defused text displays as written"
        );
        let items = parse_markdown(&shown.text);
        assert!(
            !items
                .iter()
                .any(|item| matches!(item, markdown::Item::Image { .. })),
            "a defused picture never parses as an image item"
        );
    }

    #[test]
    fn parse_markdown_renders_picture_syntax_as_text() {
        for text in [
            "see ![x](/etc/passwd) here",
            "see ![](/etc/passwd) here",
            "see !\u{2061}[x](/etc/passwd) here",
        ] {
            let items = parse_markdown(text);
            assert!(
                !items
                    .iter()
                    .any(|item| matches!(item, markdown::Item::Image { .. })),
                "picture syntax must stay text: {text:?}"
            );
        }
    }

    #[test]
    fn reveal_file_marker_refuses_a_target_that_is_not_a_readable_file() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let roots = vec![root.to_path_buf()];

        let error = reveal_file_marker("generated/report.pdf", &roots, true).unwrap_err();
        assert!(error.contains("file not found"), "{error}");

        let error = reveal_file_marker("report.pdf", &[], true).unwrap_err();
        assert!(
            error.contains("the message's workspace is unknown"),
            "{error}"
        );

        std::fs::create_dir(root.join("folder")).unwrap();
        let error = reveal_file_marker("folder", &roots, true).unwrap_err();
        assert!(error.contains("it is a directory"), "{error}");
    }

    #[test]
    fn reveal_file_marker_follows_the_guest_confinement() {
        let inside = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, b"secret").unwrap();
        let roots = vec![inside.path().to_path_buf()];
        let error = reveal_file_marker(&secret.to_string_lossy(), &roots, false).unwrap_err();
        assert!(error.contains("outside your workspace"), "{error}");
    }

    #[test]
    fn data_uri_image_handle_caches_failures_and_skips_oversized() {
        let huge = "A".repeat(media_target::MAX_DATA_URI_ENCODED_BYTES + 1);
        // A decode failure is cached so a corrupt payload is not re-decoded every frame; an
        // over-cap payload is refused before the cache.
        let cases: &[(&str, String, bool)] = &[
            (
                "decode failure cached",
                "data:image/png;base64,%%%not-base64%%%".to_string(),
                true,
            ),
            (
                "oversized payload not cached",
                format!("data:image/png;base64,{huge}"),
                false,
            ),
        ];
        for (name, uri, failure) in cases {
            assert_eq!(data_uri_image_handle(uri), None, "case {name}: handle");
            let (cached, failed) = {
                let cache = DATA_URI_IMAGE_CACHE.lock().unwrap_poison();
                let failed = matches!(cache.entries.get(uri), Some(CachedImage::Failed));
                (cache.entries.contains_key(uri), failed)
            };
            if *failure {
                assert!(failed, "case {name}: failed decode must be cached");
            } else {
                assert!(!cached, "case {name}: over-cap payload must not be cached");
            }
            assert_eq!(
                data_uri_image_handle(uri),
                None,
                "case {name}: answer is stable"
            );
        }
    }

    /// A cached failure is a hit (no re-decode) and a decode runs without the lock.
    #[test]
    fn cached_image_hits_cached_failures_and_decodes_outside_the_lock() {
        let cache = Mutex::new(BoundedLruCache::with_capacity(MAX_CACHED_IMAGES));
        cache
            .lock()
            .unwrap_poison()
            .insert(String::from("bad"), CachedImage::Failed);
        let handle = cached_image(&cache, "bad", || {
            panic!("a cached failure must not be decoded again")
        });
        assert!(handle.is_none(), "a cached failure yields no handle");

        // `try_lock` fails rather than hanging if the decode still held the lock.
        let handle = cached_image(&cache, "raster", || {
            assert!(cache.try_lock().is_ok(), "decode must run unlocked");
            Some((1, 1, vec![0, 0, 0, 0]))
        });
        assert!(handle.is_some(), "the decoded handle is returned");
        let mut guard = cache.lock().unwrap_poison();
        assert!(matches!(guard.get("raster"), Some(CachedImage::Decoded(_))));
    }

    #[test]
    fn surface_refs_become_pictures_or_revealed_files() {
        let refs = vec![
            MediaRef {
                id: "m1".into(),
                kind: MediaKind::Image,
                name: "photo.png".into(),
                mime: Some("image/png".into()),
                size: 1,
                modified: 0,
                source: MediaSource::Head,
            },
            MediaRef {
                id: String::new(),
                kind: MediaKind::Image,
                name: "inline".into(),
                mime: None,
                size: 0,
                modified: 0,
                source: MediaSource::Inline {
                    data_uri: "data:image/png;base64,AAAA".into(),
                },
            },
            MediaRef {
                id: String::new(),
                kind: MediaKind::Image,
                name: "remote".into(),
                mime: None,
                size: 0,
                modified: 0,
                source: MediaSource::Remote {
                    url: "https://example.test/a.png".into(),
                },
            },
            MediaRef {
                id: "m2".into(),
                kind: MediaKind::File,
                name: "report.pdf".into(),
                mime: Some("application/pdf".into()),
                size: 2,
                modified: 0,
                source: MediaSource::Head,
            },
            MediaRef {
                id: "m3".into(),
                kind: MediaKind::Audio,
                name: "song.mp3".into(),
                mime: None,
                size: 3,
                modified: 0,
                source: MediaSource::Head,
            },
        ];
        let attachments = attachments_from_refs(&refs);
        assert_eq!(attachments.len(), 5);
        assert_eq!(
            attachments[0].image,
            Some(ImageSource::Head(HeadImageKey {
                media_id: "m1".into(),
                modified: 0,
            }))
        );
        assert_eq!(attachments[0].reveal, None);
        assert_eq!(
            attachments[1].image,
            Some(ImageSource::Inline("data:image/png;base64,AAAA".into()))
        );
        assert_eq!(attachments[2].image, None, "a remote picture stays a label");
        assert_eq!(attachments[3].image, None);
        assert_eq!(attachments[3].reveal.as_deref(), Some("m2"));
        assert_eq!(attachments[4].image, None);
        assert_eq!(attachments[4].reveal, None);
        assert_eq!(attachments[3].media.label(), "📄 report.pdf");
    }

    #[test]
    fn head_image_cache_remembers_decoded_and_failed_outcomes() {
        let key = |id: &str, modified: u64| HeadImageKey {
            media_id: id.to_string(),
            modified,
        };
        let decoded = key("test-head-decoded", 1);
        let png = crate::util::test::solid_png(4, 4);
        cache_head_image(decoded.clone(), &png);
        assert!(head_image_cached(&decoded));
        assert!(head_image_handle(&decoded).is_some());

        let failed = key("test-head-failed", 1);
        cache_head_image(failed.clone(), b"not an image");
        assert!(head_image_cached(&failed));
        assert!(head_image_handle(&failed).is_none());

        let missing = key("test-head-missing", 1);
        cache_missing_head_image(missing.clone());
        assert!(head_image_cached(&missing));
        assert!(head_image_handle(&missing).is_none());

        let replaced = key("test-head-decoded", 2);
        assert!(!head_image_cached(&replaced), "a replaced image refetches");
    }
}
