//! Pre-processing for media markers in chat content. A body is split into the two blocks a bubble
//! draws — its attachments and its text — because iced's markdown parser drains every accumulated
//! inline span into an `Image` item's `alt`, so a picture drawn *inside* a paragraph swallows the
//! text beside it. Extracting at render time means stored history renders correctly too, and the
//! text that reaches `markdown::parse()` never carries a picture. One rule decides what is an
//! attachment, for every message and kind: a marker becomes one if and only if its target is a
//! reference — a path, an address or an inline payload, as [`media_target::resolve_marker_target`]
//! (the authority a transport's delivery uses too) classifies it. An address counts in any scheme
//! casing, because [`referenced_target`] canonicalises it first. Prose that merely mentions the
//! syntax stays text. A reference stays one when its file is gone — the row draws and a click
//! behaves like any missing file — while a bare word is one only while a workspace file of that
//! name is. Only a reference that cannot be attached *as that kind* becomes a
//! [`media_target::marker_refusal`] notice. `[KIND:path]` is defined by [`MediaMarkerKind`] in
//! `src/channels/contract.rs`, from which [`MEDIA_MARKER_RE`] is generated — the single source of
//! truth for every kind, in any casing — so a new kind propagates here and to the other surfaces
//! without per-kind regexes. A file attachment is a label row, not a link: the click travels as a
//! `mahbot-file:` URI ([`file_link_target`] takes it apart, [`reveal_file_marker`] opens it).

use iced::widget::{Column, image, markdown, text};
use iced::{ContentFit, Element, Length};
use std::borrow::{Borrow, Cow};
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::SystemTime;

use super::{selectable, theme, widgets};
use crate::channels::contract::media_target::{self, MarkerTarget};
use crate::channels::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
use crate::gui::markdown_breaks;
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
/// carries, in body order. `workspace` is the root relative marker targets name a file in.
pub(crate) fn preprocess(content: &str, workspace: Option<&Path>) -> Preprocessed {
    // Order matters: the transcription annotations contain the words "Audio" and "Video".
    let s = replace_saved_annotations(&replace_transcription(content));
    if !MEDIA_MARKER_RE.is_match(&s) && !s.contains("![") {
        return Preprocessed {
            text: s,
            attachments: Vec::new(),
        };
    }
    let (code, mut edits) = scan(&s);
    edits.extend(marker_edits(&s, workspace, &code));
    edits.sort_by_key(|edit| edit.range.start);
    apply_edits(&s, edits)
}

/// Parse a chat body for display: extract its markers, escape the HTML-classified regions, turn
/// soft breaks into hard ones and parse what is left. Both chat surfaces run exactly this pipeline.
pub(crate) fn parse_body(
    content: &str,
    workspace: Option<&Path>,
) -> (Vec<markdown::Item>, Vec<MediaAttachment>) {
    let rendered = preprocess(content, workspace);
    let escaped = markdown_breaks::escape_html_blocks(&rendered.text);
    let with_breaks = markdown_breaks::hard_breaks(&escaped);
    (
        markdown::parse(&with_breaks).collect(),
        rendered.attachments,
    )
}

/// `[Audio transcription of …]` → 🔊, `[Video transcription of …]` → 🎬. Only rows persisted before
/// media understanding reached the timeline carry them, so they stay rendered rather than raw.
fn replace_transcription(s: &str) -> String {
    static RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\[(Audio|Video) transcription of [^\]]+\]:\s*")
            .expect("transcription regex must compile")
    });
    RE.replace_all(s, |caps: &regex::Captures| {
        match caps.get(1).map(|m| m.as_str()) {
            Some("Audio") => "🔊 ",
            _ => "🎬 ",
        }
    })
    .to_string()
}

/// The display form of one marker under the module's one rule.
fn render_marker(kind: MediaMarkerKind, target: &str, roots: &[PathBuf]) -> Option<Replacement> {
    let target = referenced_target(target)?;
    match media_target::resolve_marker_target(&target, roots) {
        MarkerTarget::NotAReference => None,
        MarkerTarget::Inline => Some(match kind {
            MediaMarkerKind::Image => {
                Replacement::Attachment(delivered_marker(kind, &target, None))
            }
            MediaMarkerKind::Audio | MediaMarkerKind::Video | MediaMarkerKind::File => {
                Replacement::Text(media_target::inline_marker_refusal(kind))
            }
        }),
        MarkerTarget::Remote => Some(match media_target::remote_marker(kind, &target) {
            media_target::RemoteMarker::Refused(reason) => {
                Replacement::Text(media_target::marker_refusal_for(&target, reason))
            }
            media_target::RemoteMarker::Deliverable => {
                Replacement::Attachment(delivered_marker(kind, &target, None))
            }
        }),
        MarkerTarget::Local(path) => {
            // The one repair delivery applies too, so a repaired marker shows the file it meant.
            let path = media_target::repaired_local_target(&path).unwrap_or(path);
            Some(Replacement::Attachment(delivered_marker(
                kind,
                &target,
                Some(&path.to_string_lossy()),
            )))
        }
    }
}

/// The target as this layer classifies it, or `None` when it names no reference: a scheme-written
/// target is the address it spells, never a path, and a malformed address names nothing.
fn referenced_target(target: &str) -> Option<Cow<'_, str>> {
    let target = target.trim();
    if target.is_empty() {
        return None;
    }
    let Some(scheme) = scheme_of(target) else {
        return Some(Cow::Borrowed(target));
    };
    let canonical = if scheme.chars().any(|c| c.is_ascii_uppercase()) {
        let rest = &target[scheme.len() + 3..];
        Cow::Owned(format!("{}://{rest}", scheme.to_ascii_lowercase()))
    } else {
        Cow::Borrowed(target)
    };
    media_target::is_valid_remote_url(&canonical).then_some(canonical)
}

/// The scheme `target` is written with, if it is RFC-valid, so a `data:` payload holding `://` is
/// not one.
fn scheme_of(target: &str) -> Option<&str> {
    let (scheme, _) = target.split_once("://")?;
    let mut chars = scheme.chars();
    (chars.next()?.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
    .then_some(scheme)
}

fn delivered_marker(
    kind: MediaMarkerKind,
    target: &str,
    resolved: Option<&str>,
) -> MediaAttachment {
    let resolved = resolved.unwrap_or(target);
    match kind {
        MediaMarkerKind::Image => picture_attachment(resolved, Some(target)),
        MediaMarkerKind::File => MediaAttachment {
            image: None,
            label: format!("📄 {}", file_name_or_path(target)),
            reveal: Some(resolved.to_string()),
        },
        MediaMarkerKind::Audio | MediaMarkerKind::Video => MediaAttachment {
            image: None,
            label: media_label(kind, target),
            reveal: None,
        },
    }
}

fn picture_attachment(image: &str, label_target: Option<&str>) -> MediaAttachment {
    let stripped = image.starts_with(crate::util::DATA_URI_OMITTED_PREFIX);
    MediaAttachment {
        image: (!stripped).then(|| image.to_string()),
        label: if media_target::is_inline_payload(image) {
            "🖼️ image".to_string()
        } else {
            format!("🖼️ {}", file_name_or_path(label_target.unwrap_or(image)))
        },
        reveal: None,
    }
}

/// The label a delivered `AUDIO`/`VIDEO` marker shows — no inline player, so the file is named.
fn media_label(kind: MediaMarkerKind, target: &str) -> String {
    match kind {
        MediaMarkerKind::Audio => format!("🎵 {}", file_name_or_path(target)),
        _ => format!("🎬 Video: {}", file_name_or_path(target)),
    }
}

/// Handle the `[Saved <kind>: path]` upload annotations from the channel enrichment layer — **not**
/// `[KIND:path]` markers. `[Saved image: path]` is stripped (the image renders from its
/// `[IMAGE:data:…]` marker) while the video and audio forms become the labels their own markers
/// show, since there is no separate renderer for them.
fn replace_saved_annotations(s: &str) -> String {
    // `\n*` eats the blank-line separator enrichment inserts before the trailing image annotation.
    static SAVED_IMAGE_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\n*\[Saved image: [^\]]*\]")
            .expect("saved image annotation regex must compile")
    });
    static SAVED_VIDEO_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\[Saved video: ([^\]]*)\]")
            .expect("saved video annotation regex must compile")
    });
    static SAVED_AUDIO_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"\[Saved audio: ([^\]]*)\]")
            .expect("saved audio annotation regex must compile")
    });

    let s = SAVED_IMAGE_RE.replace_all(s, "").to_string();
    let s = SAVED_VIDEO_RE
        .replace_all(&s, |caps: &regex::Captures| {
            let path = caps.get(1).map_or("", |m| m.as_str());
            format!("🎬 Video: {}", file_name_or_path(path))
        })
        .to_string();
    SAVED_AUDIO_RE
        .replace_all(&s, |caps: &regex::Captures| {
            let path = caps.get(1).map_or("", |m| m.as_str());
            format!("🎵 {}", file_name_or_path(path))
        })
        .to_string()
}

struct Edit {
    range: Range<usize>,
    replacement: Replacement,
}

enum Replacement {
    Text(String),
    Attachment(MediaAttachment),
}

/// The desktop's share of the one [`crate::util::markdown::scan`] pass: its code regions, where
/// marker syntax is source, and the edits its markdown pictures become — an `Image` item would
/// swallow the text collected before it.
fn scan(text: &str) -> (Vec<Range<usize>>, Vec<Edit>) {
    let markdown = crate::util::markdown::scan(text);
    let pictures = markdown
        .pictures
        .into_iter()
        .map(|(range, dest)| {
            let dest = dest.trim();
            // A picture with no destination can never draw, so its source goes without an
            // attachment.
            let replacement = if dest.is_empty() {
                Replacement::Text(String::new())
            } else {
                Replacement::Attachment(picture_attachment(dest, None))
            };
            Edit { range, replacement }
        })
        .collect();
    (markdown.code, pictures)
}

/// The edits the body's `[KIND:…]` markers become, in body order; a marker inside code is source.
fn marker_edits(text: &str, workspace: Option<&Path>, code: &[Range<usize>]) -> Vec<Edit> {
    let roots: Vec<PathBuf> = workspace.map(Path::to_path_buf).into_iter().collect();
    let mut edits = Vec::new();
    for caps in MEDIA_MARKER_RE.captures_iter(text) {
        let whole = caps.get_match();
        if code.iter().any(|range| range.contains(&whole.start())) {
            continue;
        }
        let (kind, target) = parse_media_marker(&caps);
        let Some(replacement) = render_marker(kind, target, &roots) else {
            continue;
        };
        edits.push(Edit {
            range: whole.range(),
            replacement,
        });
    }
    edits
}

/// Apply the edits, sorted by where they begin, and collect the attachments in walk order.
fn apply_edits(text: &str, edits: Vec<Edit>) -> Preprocessed {
    let mut out = String::with_capacity(text.len());
    let mut attachments = Vec::new();
    let mut cursor = 0usize;
    let mut edits = edits.into_iter().peekable();
    while let Some(edit) = edits.next() {
        if edit.range.start < cursor {
            continue;
        }
        match edit.replacement {
            Replacement::Text(replacement) => {
                out.push_str(&text[cursor..edit.range.start]);
                out.push_str(&replacement);
                cursor = edit.range.end;
            }
            Replacement::Attachment(attachment) => {
                let next_start = edits.peek().map(|next| next.range.start);
                let removal = removal_range(text, &edit.range, cursor, next_start);
                out.push_str(&text[cursor..removal.start]);
                cursor = join_after_removal(&mut out, text, removal.end);
                attachments.push(attachment);
            }
        }
    }
    out.push_str(&text[cursor..]);
    Preprocessed {
        text: out,
        attachments,
    }
}

/// The range an attachment's removal takes out: the picture, or — when the picture is all its line
/// holds, a bullet aside — the whole line including its newline. A line another edit already
/// rewrote (`cursor`) or is about to (`next_start`) keeps its own text.
fn removal_range(
    text: &str,
    range: &Range<usize>,
    cursor: usize,
    next_start: Option<usize>,
) -> Range<usize> {
    let line_start = text[..range.start]
        .rfind('\n')
        .map_or(0, |newline| newline + 1);
    let line_end = text[range.end..]
        .find('\n')
        .map_or(text.len(), |offset| range.end + offset);
    let line_shared = line_start < cursor || next_start.is_some_and(|start| start < line_end);
    let beside = format!(
        "{}{}",
        &text[line_start..range.start],
        &text[range.end..line_end]
    );
    let alone = !line_shared && (beside.trim().is_empty() || only_list_marker(&beside));
    if alone {
        line_start..(line_end + 1).min(text.len())
    } else {
        range.clone()
    }
}

/// Join the text around a removal: a blank line for a paragraph gap, one newline for a line break,
/// a space inside a sentence.
fn join_after_removal(out: &mut String, text: &str, cursor: usize) -> usize {
    let mut newlines = 0;
    let mut opened = false;
    while let Some(&byte) = out.as_bytes().last() {
        if !matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
            break;
        }
        newlines += usize::from(byte == b'\n');
        opened = true;
        out.pop();
    }
    let after = &text[cursor..];
    let run = after.len() - after.trim_start_matches([' ', '\t', '\r', '\n']).len();
    newlines += after[..run].matches('\n').count();
    let rest = &after[run..];
    match newlines {
        0 => {
            if (opened || run > 0) && !out.is_empty() && !rest.is_empty() {
                out.push(' ');
            }
        }
        1 => out.push('\n'),
        _ => out.push_str("\n\n"),
    }
    cursor + run
}

/// Whether a line is only a list marker (`-`, `*`, `+`, `1.`, `1)`) and whitespace.
fn only_list_marker(line: &str) -> bool {
    let trimmed = line.trim();
    if matches!(trimmed, "-" | "*" | "+") {
        return true;
    }
    trimmed.strip_suffix(['.', ')']).is_some_and(|digits| {
        !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
    })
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

const FILE_LINK_PREFIX: &str = "mahbot-file:";

pub(crate) fn file_link_target(uri: &str) -> Option<&str> {
    uri.strip_prefix(FILE_LINK_PREFIX)
}

fn file_link_uri(target: &str) -> String {
    format!("{FILE_LINK_PREFIX}{target}")
}

/// Resolve a hand-over's target: absolute as it is, relative against the conversation's workspace.
fn resolve_file_marker_target(target: &str, workspace: Option<&Path>) -> Result<PathBuf, String> {
    let raw = Path::new(target);
    if raw.is_absolute() {
        return Ok(raw.to_path_buf());
    }
    workspace
        .map(|root| root.join(raw))
        .ok_or_else(|| format!("Cannot open '{target}': the conversation's workspace is unknown."))
}

/// Reveal a marker's target in the platform file manager; only an existing regular file is handed
/// over.
pub(crate) fn reveal_file_marker(target: &str, workspace: Option<&Path>) -> Result<(), String> {
    let path = resolve_file_marker_target(target, workspace)?;
    if !path.exists() {
        return Err(format!("File not found: {}", path.display()));
    }
    if !path.is_file() {
        return Err(format!("Not a file: {}", path.display()));
    }
    super::reveal_in_file_manager(&path)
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
    fallback: impl FnOnce() -> Element<'a, Message>,
) -> Element<'a, Message> {
    let text_size = f32::from(settings.text_size);
    let group = attachment_group(attachments, text_size, on_link_click.clone());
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
fn attachment_group<'a, Message: 'a>(
    attachments: &'a [MediaAttachment],
    text_size: f32,
    on_link_click: impl Fn(String) -> Message + Clone + 'a,
) -> Option<Element<'a, Message>> {
    if attachments.is_empty() {
        return None;
    }
    let rows: Vec<Element<'a, Message>> = attachments
        .iter()
        .map(|attachment| match &attachment.image {
            // A picture the content names: drawn from the cached bounded decode, or named by its
            // label — never a broken image.
            Some(url) => picture_row(url, &attachment.label, text_size),
            None => label_row(attachment, text_size, on_link_click.clone()),
        })
        .collect();
    Some(Column::with_children(rows).spacing(theme::SPACE_6).into())
}

fn picture_row<'a, Message: 'a>(
    url: &'a str,
    label: &'a str,
    text_size: f32,
) -> Element<'a, Message> {
    let handle = if url.starts_with("data:") {
        data_uri_image_handle(url)
    } else {
        local_path_image_handle(url)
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
    attachment: &'a MediaAttachment,
    text_size: f32,
    on_link_click: impl Fn(String) -> Message + 'a,
) -> Element<'a, Message> {
    match &attachment.reveal {
        Some(target) => {
            let label = text::Span::new(attachment.label.as_str()).link(file_link_uri(target));
            selectable::rich_text([label])
                .size(text_size)
                .on_link_click(on_link_click)
                .into()
        }
        None => label_text(&attachment.label, text_size),
    }
}

fn label_text<'a, Message: 'a>(label: &'a str, text_size: f32) -> Element<'a, Message> {
    widgets::selectable_text(label, theme::TEXT_PRIMARY)
        .size(text_size)
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_marker_targets_resolve_against_the_workspace() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let relative = resolve_file_marker_target("generated/report.pdf", Some(root)).unwrap();
        let expected = root.join("generated/report.pdf");
        assert_eq!(
            relative, expected,
            "a relative target resolves against the workspace"
        );
        let absolute = root.join("elsewhere/report.pdf");
        let resolved = resolve_file_marker_target(&absolute.to_string_lossy(), Some(root));
        assert_eq!(
            resolved.unwrap(),
            absolute,
            "an absolute target is used as it is"
        );
        let error = resolve_file_marker_target("report.pdf", None).unwrap_err();
        let expected = "Cannot open 'report.pdf': the conversation's workspace is unknown.";
        assert_eq!(error, expected);
    }

    #[test]
    fn reveal_file_marker_refuses_a_target_that_is_not_a_file() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let missing = root.join("generated/report.pdf");
        let error = reveal_file_marker("generated/report.pdf", Some(root)).unwrap_err();
        let expected = format!("File not found: {}", missing.display());
        assert_eq!(
            error, expected,
            "a relative target must resolve against the workspace"
        );

        std::fs::create_dir(root.join("folder")).unwrap();
        let error = reveal_file_marker("folder", Some(root)).unwrap_err();
        let expected = format!("Not a file: {}", root.join("folder").display());
        assert_eq!(error, expected);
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
}
