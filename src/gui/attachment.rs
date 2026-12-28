//! Files the desktop chat composer attaches to a message.
//!
//! A picked, dropped or pasted file is held locally as a pending attachment until its bytes are
//! uploaded to the head as a media object; the message then carries only the [`MediaRef`]. The
//! preview stays a client-local detail.

use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use ::image as image_crate;
use iced::alignment::{Horizontal, Vertical};
use iced::widget::{container, image, row};
use iced::{Alignment, ContentFit, Element, Length};

use super::media_markers::{BoundedLruCache, CachedImage, cached_image};
use super::theme;
use crate::surface::{MediaKind, MediaRef, MediaUpload, SurfaceOp};

const CHIP_THUMB: f32 = 28.0;

const CHIP_NAME_MAX_CHARS: usize = 24;

const PREVIEW_HEIGHT: f32 = 72.0;

const PREVIEW_MIN_WIDTH: f32 = 48.0;
const PREVIEW_MAX_WIDTH: f32 = 160.0;

/// Pixels a preview is decoded at per tile pixel: twice the tile keeps it sharp.
const PREVIEW_SCALE: f32 = 2.0;

const PREVIEW_RADIUS: f32 = 4.0;

const MAX_CACHED_PREVIEWS: usize = 64;

#[derive(Debug)]
pub(crate) enum Refusal {
    /// Not a file the user offered — a folder, a device or a non-UTF-8 name.
    Ignored,
    TooLarge(String),
}

/// An attachment already uploaded to the head: its media reference and the local preview.
#[derive(Debug, Clone)]
pub struct Attachment {
    pub media: MediaRef,
    pub preview: Preview,
}

/// A client-local preview of an attachment; never crosses the surface.
#[derive(Debug, Clone)]
pub enum Preview {
    ImagePath(PathBuf),
    #[cfg(target_os = "macos")]
    ImageBytes(image::Handle),
    None,
}

/// A file the user offered, before its bytes reach the head as a media object.
#[derive(Debug, Clone)]
pub struct PendingAttachment {
    pub name: String,
    pub kind: MediaKind,
    source: PendingSource,
}

#[derive(Debug, Clone)]
enum PendingSource {
    File(PathBuf),
    #[cfg(target_os = "macos")]
    Bytes(Vec<u8>),
}

/// Turn dropped or copied paths into pending attachments, naming the ones the size cap turned away;
/// a folder, a device or a nameless path is skipped.
pub(crate) fn intake(
    paths: impl IntoIterator<Item = PathBuf>,
) -> (Vec<PendingAttachment>, Vec<String>) {
    let mut attachments = Vec::new();
    let mut refused = Vec::new();
    for path in paths {
        match PendingAttachment::from_path(&path) {
            Ok(attachment) => attachments.push(attachment),
            Err(Refusal::Ignored) => {}
            Err(Refusal::TooLarge(warning)) => refused.push(warning),
        }
    }
    (attachments, refused)
}

impl PendingAttachment {
    /// A pending attachment for a regular file; it can grow before the upload, so [`upload`]
    /// re-applies the cap.
    pub(crate) fn from_path(path: &Path) -> Result<Self, Refusal> {
        let (Some(metadata), Some(name)) = (
            path.metadata().ok().filter(std::fs::Metadata::is_file),
            path.file_name().and_then(std::ffi::OsStr::to_str),
        ) else {
            return Err(Refusal::Ignored);
        };
        if metadata.len() > crate::util::FILE_MAX_BYTES {
            return Err(Refusal::TooLarge(too_large(name)));
        }
        // The delivery picture set decides, as on the receive path: an image here must be one
        // there.
        let kind = if crate::util::has_extension(path, crate::util::DELIVERABLE_IMAGE_EXTENSIONS) {
            MediaKind::Image
        } else if crate::util::is_video_extension(path) {
            MediaKind::Video
        } else {
            MediaKind::File
        };
        Ok(Self {
            name: name.to_string(),
            kind,
            source: PendingSource::File(path.to_path_buf()),
        })
    }

    /// Encoded image bytes with no file behind them — a pasted image, which only the macOS
    /// pasteboard can hand over.
    #[cfg(target_os = "macos")]
    pub(crate) fn from_image_bytes(name: String, bytes: Vec<u8>) -> Result<Self, String> {
        if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > crate::util::FILE_MAX_BYTES {
            return Err(too_large("The copied image"));
        }
        Ok(Self {
            name,
            kind: MediaKind::Image,
            source: PendingSource::Bytes(bytes),
        })
    }
}

/// Read and upload every pending attachment to the head, returning the ready attachments and the
/// refusal messages for the ones that could not be read or uploaded.
pub(crate) async fn upload(pending: Vec<PendingAttachment>) -> (Vec<Attachment>, Vec<String>) {
    let mut ready = Vec::with_capacity(pending.len());
    let mut refused = Vec::new();
    for item in pending {
        match upload_one(item).await {
            Ok(attachment) => ready.push(attachment),
            Err(message) => refused.push(message),
        }
    }
    (ready, refused)
}

async fn upload_one(pending: PendingAttachment) -> Result<Attachment, String> {
    let PendingAttachment { name, kind, source } = pending;
    let bytes = match &source {
        PendingSource::File(path) => {
            let metadata = tokio::fs::metadata(path)
                .await
                .map_err(|error| format!("Could not read {name}: {error}"))?;
            if metadata.len() > crate::util::FILE_MAX_BYTES {
                return Err(too_large(&name));
            }
            tokio::fs::read(path)
                .await
                .map_err(|error| format!("Could not attach {name}: {error}"))?
        }
        #[cfg(target_os = "macos")]
        PendingSource::Bytes(bytes) => bytes.clone(),
    };
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > crate::util::FILE_MAX_BYTES {
        return Err(too_large(&name));
    }
    let preview = match (&source, kind) {
        (PendingSource::File(path), MediaKind::Image) => Preview::ImagePath(path.clone()),
        #[cfg(target_os = "macos")]
        (PendingSource::Bytes(bytes), MediaKind::Image) => {
            Preview::ImageBytes(image::Handle::from_bytes(bytes.clone()))
        }
        _ => Preview::None,
    };
    let media = super::surface_client::request(SurfaceOp::MediaUpload(MediaUpload {
        kind,
        name: name.clone(),
        mime: None,
        bytes,
    }))
    .await
    .map_err(|error| format!("Could not attach {name}: {error}"))?
    .into_media_upload()
    .map_err(|error| format!("Could not attach {name}: {error}"))?;
    Ok(Attachment { media, preview })
}

fn too_large(name: &str) -> String {
    format!(
        "{name} is too large to attach (maximum {} MB)",
        crate::util::FILE_MAX_BYTES / (1024 * 1024)
    )
}

static FILE_PREVIEWS: LazyLock<Mutex<BoundedLruCache<PathBuf, CachedImage>>> =
    LazyLock::new(|| Mutex::new(BoundedLruCache::with_capacity(MAX_CACHED_PREVIEWS)));

#[cfg(target_os = "macos")]
static PASTED_PREVIEWS: LazyLock<Mutex<BoundedLruCache<iced::advanced::image::Id, CachedImage>>> =
    LazyLock::new(|| Mutex::new(BoundedLruCache::with_capacity(MAX_CACHED_PREVIEWS)));

/// The tile-sized preview of a picture attachment, decoded and cached on first draw: iced's handle
/// and the width at [`PREVIEW_HEIGHT`]. `None` for a document or an undecodable picture, which
/// [`chip`] draws as a file; never touches [`Attachment::kind`].
#[expect(
    clippy::cast_precision_loss,
    reason = "a tile is a couple of hundred pixels wide"
)]
fn preview(attachment: &Attachment) -> Option<(image::Handle, f32)> {
    if attachment.media.kind != MediaKind::Image {
        return None;
    }
    let handle = match &attachment.preview {
        Preview::ImagePath(path) => {
            // It can move or grow before the send, so the cap is read again.
            let metadata = std::fs::metadata(path).ok()?;
            if !metadata.is_file() || metadata.len() > crate::util::FILE_MAX_BYTES {
                return None;
            }
            cached_image(&FILE_PREVIEWS, path.as_path(), || {
                std::fs::read(path).ok().and_then(|bytes| decode(&bytes))
            })
        }
        #[cfg(target_os = "macos")]
        Preview::ImageBytes(handle) => {
            let image::Handle::Bytes(_, bytes) = handle else {
                return None;
            };
            cached_image(&PASTED_PREVIEWS, &handle.id(), || decode(bytes))
        }
        Preview::None => return None,
    }?;
    let width = match &handle {
        image::Handle::Rgba { width, .. } => *width,
        _ => return None,
    };
    Some((handle, width as f32 / PREVIEW_SCALE))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a preview is a few hundred pixels, so its pixel counts fit and its proportions are screen magnitudes"
)]
fn decode(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let mut picture = crate::channels::contract::media_target::decode_raster_image(
        bytes,
        crate::channels::contract::media_target::raster_decode_limits(),
    )
    .ok()?;
    if let Some(orientation) = crate::util::exif_orientation(bytes) {
        picture.apply_orientation(orientation);
    }
    let aspect = picture.width() as f32 / picture.height().max(1) as f32;
    let logical_width = (PREVIEW_HEIGHT * aspect).clamp(PREVIEW_MIN_WIDTH, PREVIEW_MAX_WIDTH);
    let width = (logical_width * PREVIEW_SCALE).round() as u32;
    let height = (PREVIEW_HEIGHT * PREVIEW_SCALE) as u32;
    let filled = picture.resize_to_fill(width, height, image_crate::imageops::FilterType::Triangle);
    Some((width, height, filled.into_rgba8().into_raw()))
}

/// The composer chip for one attachment: a picture tile when it can be previewed, else the file
/// chip.
pub(crate) fn chip<'a, M: Clone + 'a>(attachment: &'a Attachment, remove: M) -> Element<'a, M> {
    let name = attachment.media.name.as_str();
    match preview(attachment) {
        Some((handle, width)) => picture_tile(handle, width, name, remove),
        None => file_chip(name, remove),
    }
}

fn picture_tile<'a, M: Clone + 'a>(
    handle: image::Handle,
    width: f32,
    name: &'a str,
    remove: M,
) -> Element<'a, M> {
    let picture = image(handle)
        .width(Length::Fixed(width))
        .height(Length::Fixed(PREVIEW_HEIGHT))
        .content_fit(ContentFit::Fill)
        .border_radius(PREVIEW_RADIUS);
    iced::widget::stack![
        super::widgets::tooltip_hint(picture, name),
        container(
            container(super::widgets::compact_x_button(
                theme::TEXT_PRIMARY,
                theme::composer_icon(theme::TEXT_12),
                [theme::PAD_1, theme::PAD_4],
                Some(remove),
                Some("remove attachment"),
            ))
            .padding(theme::PAD_1)
            .style(theme::scrim_style),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .align_x(Horizontal::Right)
        .align_y(Vertical::Top)
        .padding(theme::PAD_2),
    ]
    .into()
}

fn file_chip<'a, M: Clone + 'a>(name: &'a str, remove: M) -> Element<'a, M> {
    container(
        row![
            container(
                iced_fonts::lucide::file_text::<iced::Theme, iced::Renderer>()
                    .size(theme::composer_icon(theme::TEXT_16))
                    .color(theme::TEXT_SECONDARY),
            )
            .width(Length::Fixed(CHIP_THUMB))
            .height(Length::Fixed(CHIP_THUMB))
            .center_x(Length::Fixed(CHIP_THUMB))
            .center_y(Length::Fixed(CHIP_THUMB)),
            super::widgets::secondary_text(
                crate::util::truncate(name, CHIP_NAME_MAX_CHARS),
                theme::TEXT_12
            ),
            super::widgets::compact_x_button(
                theme::TEXT_SECONDARY,
                theme::composer_icon(theme::TEXT_12),
                [theme::PAD_1, theme::PAD_4],
                Some(remove),
                Some("remove attachment"),
            ),
        ]
        .spacing(theme::SPACE_6)
        .align_y(Alignment::Center),
    )
    .padding([theme::PAD_2, theme::PAD_6])
    .style(theme::elevated_card_style)
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_crate::ImageEncoder as _;

    /// The composer classifies by the delivery picture set: an attachment is a picture exactly when
    /// delivery delivers one.
    #[test]
    fn an_attachment_is_a_picture_exactly_when_delivery_delivers_one() {
        let dir = tempfile::tempdir().unwrap();
        let attach = |name: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, b"x").unwrap();
            PendingAttachment::from_path(&path).unwrap().kind
        };
        for ext in crate::util::DELIVERABLE_IMAGE_EXTENSIONS {
            assert_eq!(attach(&format!("photo.{ext}")), MediaKind::Image, "{ext}");
        }
        for ext in ["gif", "bmp", "heic", "heif"] {
            assert_eq!(attach(&format!("picture.{ext}")), MediaKind::File, "{ext}");
        }
    }

    #[test]
    fn a_preview_decodes_at_its_tile_size() {
        assert_eq!(
            decode(&png(300, 300)).map(|(w, h, _)| (w, h)),
            Some((144, 144))
        );
        assert_eq!(
            decode(&png(300, 100)).map(|(w, h, _)| (w, h)),
            Some((320, 144))
        );
        assert_eq!(
            decode(&png(100, 300)).map(|(w, h, _)| (w, h)),
            Some((96, 144))
        );
    }

    fn png(width: u32, height: u32) -> Vec<u8> {
        let pixels = vec![0x40; usize::try_from(width * height * 4).unwrap_or(0)];
        let mut png = Vec::new();
        image_crate::codecs::png::PngEncoder::new(&mut png)
            .write_image(
                &pixels,
                width,
                height,
                image_crate::ExtendedColorType::Rgba8,
            )
            .expect("an in-memory PNG encodes");
        png
    }
}
