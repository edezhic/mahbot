//! Clipboard attachments for the desktop chat composer: Iced's clipboard is text-only, so copied
//! files and images come through NSPasteboard on macOS; elsewhere the composer says so.

use super::attachment::PendingAttachment;

pub(crate) const UNSUPPORTED: &str = "Reading copied files or images from the clipboard is not available on this platform. Drag the file onto the chat instead.";

#[cfg(target_os = "macos")]
pub(crate) fn can_read() -> bool {
    // Main thread only: the one place this app touches AppKit.
    objc2::MainThreadMarker::new().is_some()
}

#[cfg(not(target_os = "macos"))]
pub(crate) const fn can_read() -> bool {
    false
}

#[cfg(target_os = "macos")]
pub(crate) fn read_files() -> (Vec<PendingAttachment>, Vec<String>) {
    if !can_read() {
        return (Vec::new(), Vec::new());
    }
    files(&objc2_app_kit::NSPasteboard::generalPasteboard())
}

#[cfg(not(target_os = "macos"))]
pub(crate) const fn read_files() -> (Vec<PendingAttachment>, Vec<String>) {
    (Vec::new(), Vec::new())
}

/// The clipboard's image as PNG, or the warning for one past the size cap.
#[cfg(target_os = "macos")]
pub(crate) fn read_image() -> Result<Option<PendingAttachment>, String> {
    if !can_read() {
        return Ok(None);
    }
    image(&objc2_app_kit::NSPasteboard::generalPasteboard())
}

#[cfg(not(target_os = "macos"))]
#[expect(clippy::unnecessary_wraps)] // one signature; only macOS refuses
pub(crate) const fn read_image() -> Result<Option<PendingAttachment>, String> {
    Ok(None)
}

#[cfg(target_os = "macos")]
fn files(pasteboard: &objc2_app_kit::NSPasteboard) -> (Vec<PendingAttachment>, Vec<String>) {
    use objc2::ClassType;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_app_kit::NSPasteboardURLReadingFileURLsOnlyKey;
    use objc2_foundation::{NSArray, NSDictionary, NSNumber, NSURL};

    let classes = NSArray::from_slice(&[NSURL::class()]);
    // SAFETY: an NSNumber is an AnyObject, carried here as the option's value.
    let only_files = unsafe { Retained::cast_unchecked::<AnyObject>(NSNumber::new_bool(true)) };
    // SAFETY: the framework defines this key before any pasteboard read.
    let only_file_urls_key = unsafe { NSPasteboardURLReadingFileURLsOnlyKey };
    let options = NSDictionary::from_retained_objects(&[only_file_urls_key], &[only_files]);
    // SAFETY: both arguments match the selector's contract and outlive it.
    let Some(objects) =
        (unsafe { pasteboard.readObjectsForClasses_options(&classes, Some(&options)) })
    else {
        return (Vec::new(), Vec::new());
    };
    let paths = objects.to_vec().into_iter().filter_map(|object| {
        let url = object.downcast_ref::<NSURL>()?;
        let path = url.path()?;
        Some(std::path::PathBuf::from(path.to_string()))
    });
    super::attachment::intake(paths)
}

/// The clipboard's image as PNG, whichever flavour the copier offered.
#[cfg(target_os = "macos")]
fn image(pasteboard: &objc2_app_kit::NSPasteboard) -> Result<Option<PendingAttachment>, String> {
    use objc2::AnyThread;
    use objc2_app_kit::{NSImage, NSPasteboardTypePNG, NSPasteboardTypeTIFF};

    // SAFETY: both type keys exist before any pasteboard read.
    let (png_type, tiff_type) = unsafe { (NSPasteboardTypePNG, NSPasteboardTypeTIFF) };
    let png = pasteboard
        .dataForType(png_type)
        .map(|data| data.to_vec())
        .or_else(|| {
            let tiff = pasteboard.dataForType(tiff_type)?;
            png_from_tiff(&tiff)
        })
        .or_else(|| {
            let image = NSImage::initWithPasteboard(NSImage::alloc(), pasteboard)?;
            let tiff = image.TIFFRepresentation()?;
            png_from_tiff(&tiff)
        });
    let Some(png) = png.filter(|png| !png.is_empty()) else {
        return Ok(None);
    };
    PendingAttachment::from_image_bytes(
        format!("clipboard-{}.png", crate::util::unix_millis()),
        png,
    )
    .map(Some)
}

#[cfg(target_os = "macos")]
fn png_from_tiff(data: &objc2_foundation::NSData) -> Option<Vec<u8>> {
    use objc2::AnyThread;
    use objc2_app_kit::{NSBitmapImageFileType, NSBitmapImageRep};
    use objc2_foundation::NSDictionary;

    let rep = NSBitmapImageRep::initWithData(NSBitmapImageRep::alloc(), data)?;
    let properties = NSDictionary::new();
    // SAFETY: an empty properties dictionary is the selector's "no options".
    let png =
        unsafe { rep.representationUsingType_properties(NSBitmapImageFileType::PNG, &properties) }?;
    Some(png.to_vec())
}
