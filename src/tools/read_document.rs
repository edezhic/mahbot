//! Document reads: what the shared converter ([`crate::document`]) extracts from, as the one
//! [`super::read::Reading`] every kind answers with — the extracted text, the pictures it wrote
//! into the call's scratch area, and the reader's own report of what it found and did not show.
//!
//! The reader's words are the converter's ([`crate::document`]); this module only decides that a
//! file is a container the converter takes, asks it the caller's question, and words the answer.
//! The delivery is not its own: the read tool attaches what a conversation can take, and the
//! command line writes every picture into a folder ([`super::read_files`]).
//!
//! The artifacts (a page raster, an embedded image, a spilled text body) are the reading's
//! pictures, written into the scratch area the caller named — [`super::read::rendered_page`] and
//! the reading matrix own where that is and when it is reclaimed.

use crate::document::{DocOutcome, Request};
use crate::reader_output::Unshown;
use std::path::Path;

use super::read::{Ask, Picture, Reading, note_line};

/// Bytes read from the head of the file for the format sniff: every arm of
/// [`crate::document::needs_extraction`] is magic-local, and a CFB container —
/// whose own directory lies further in — is extracted on its magic alone.
const HEAD_SNIFF_BYTES: usize = 16;

/// Answer for a document whose conversion could not start (the scratch area could not be made) —
/// the file itself is fine.
const NO_ARTIFACT_DIR_REASON: &str = "could not be converted";

/// The reader's one document decision: `Some(file_name)` when `path` is a regular file the shared
/// converter extracts from — the same content-first detection the inbound attachment path uses —
/// and `None` when the ordinary read applies. `Err` only for a document over the product's size
/// ceiling. `meta` is the stat the caller already took, so this opens nothing beyond the sniff.
async fn document_target(path: &Path, meta: &std::fs::Metadata) -> anyhow::Result<Option<String>> {
    // Only a regular file is converted: a directory keeps the ordinary listing
    // read, and a special file is never opened (the converter's read is unbounded).
    if !meta.is_file() {
        return Ok(None);
    }
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Ok(None);
    };
    let Some(head) = peek_head(path).await else {
        return Ok(None);
    };
    // Classified before the size check, so an oversized NON-document falls back
    // to the ordinary 10 MB message.
    if !crate::document::needs_extraction(&head, name) {
        return Ok(None);
    }
    // The conversion cap, not the read tool's own 10 MB text cap (both are
    // stated in the read prompts).
    crate::tools::check_size_within(
        meta,
        crate::util::FILE_MAX_BYTES,
        "File too large to convert",
    )?;
    Ok(Some(name.to_owned()))
}

/// The document this path is, as one reading — `None` when it is not a container the converter
/// takes (the ordinary read applies), and `Err` only for a container over the size ceiling or a
/// question the document cannot answer.
pub(super) async fn reading(
    res: &super::read::ResolvedRead,
    ask: &Ask<'_>,
    out_dir: &Path,
    delivery: super::read::Delivery,
    meta: &std::fs::Metadata,
) -> anyhow::Result<Option<Reading>> {
    let Some(name) = document_target(&res.path, meta).await? else {
        return Ok(None);
    };
    let display = res.path.display().to_string();
    // No scratch area, no conversion — a plain answer, not a failed call.
    if let Err(error) = tokio::fs::create_dir_all(out_dir).await {
        tracing::warn!(
            error = %error,
            "Failed to create a document artifact directory"
        );
        return Ok(Some(plain(&display, NO_ARTIFACT_DIR_REASON)));
    }
    let request = Request {
        wanted: ask.wanted,
        range: ask.range,
        picture_cap: delivery.picture_cap(),
    };
    // A conversation's answer must fit the tool output budget, so a text that would not is
    // spilled; the command line writes the whole text into a file and is bounded by nothing.
    let bounded = !delivery.writes_files();
    Ok(Some(
        match crate::document::convert_document_file(&res.path, &name, out_dir, &request).await {
            DocOutcome::Text {
                text,
                images,
                pictures_total,
                notes,
                unshown,
                all_page_text_lost,
                page_text,
                text_asked,
            } => {
                converted(
                    &display,
                    Converted {
                        text: text.trim().to_string(),
                        images,
                        pictures_total,
                        notes,
                        unshown,
                        all_page_text_lost,
                        page_text,
                        text_asked,
                    },
                    out_dir,
                    bounded,
                )
                .await
            }
            // A pictures request on a document that can be drawn needs the pages named: the
            // document's own count is what lets the caller name a range inside it.
            DocOutcome::NeedsRange { units } => {
                return Err(anyhow::anyhow!(
                    "pictures of this document need a page range: it has {units} pages — pass \
                     offset (the first page) and limit (how many)"
                ));
            }
            // The caller's own mistake: this document has no unit a range could select.
            DocOutcome::Refused { reason } => return Err(anyhow::anyhow!(reason)),
            // The reader's own short reason: a plain answer naming it, never a failed call.
            DocOutcome::Unreadable { reason } => plain(&display, &reason),
            // The container changed under the sniff, or names no document at all.
            DocOutcome::Unsupported => return Ok(None),
        },
    ))
}

/// A converted reading's parts — the [`DocOutcome::Text`] fields as one value.
struct Converted {
    text: String,
    images: Vec<std::path::PathBuf>,
    pictures_total: usize,
    notes: Vec<String>,
    unshown: Unshown,
    all_page_text_lost: bool,
    page_text: bool,
    text_asked: bool,
}

/// One converted document as a reading: its text block, its pictures and the reader's own notes.
/// The text is spilled when the whole answer would not fit the tool budget, so nothing the reader
/// extracted is lost to a truncation.
async fn converted(display: &str, reading: Converted, out_dir: &Path, bounded: bool) -> Reading {
    let pictures: Vec<Picture> = reading
        .images
        .iter()
        .map(|image| Picture {
            path: image.clone(),
            source: crate::tools::ImagePayloadSource::Generated,
            note: None,
            payload: None,
        })
        .collect();
    // "The content was provided as images" is only true when every picture the reading produced
    // is delivered; with some left out, the plain sentence plus the limit's own note say what
    // actually happened.
    let images_complete = !pictures.is_empty() && reading.pictures_total == pictures.len();

    let mut text_block = if reading.text.is_empty() {
        // The reader failed on every page it was asked for: the notes below name those pages, and
        // the "no text" sentences would report a reader failure as a document that has none. A
        // pictures-only reading, or one whose range selected nothing, was not asking for text and
        // has nothing to report either.
        if reading.all_page_text_lost || !reading.text_asked {
            String::new()
        } else {
            note_line(display, crate::document::no_text_note(images_complete))
        }
    } else {
        format!(
            "{}\n\n{}",
            note_line(display, "extracted text follows"),
            reading.text
        )
    };
    let mut notes: Vec<String> = reading
        .unshown
        .lines()
        .iter()
        .chain(&reading.notes)
        .map(|body| note_line(display, body))
        .collect();
    if !reading.page_text
        && !reading.all_page_text_lost
        && reading.text_asked
        && !reading.text.is_empty()
    {
        notes.push(note_line(
            display,
            crate::document::no_text_note(images_complete),
        ));
    }

    // The whole answer must fit the shared tool output budget, or `format_output` truncates it
    // mid-answer. The recovery note is a line of its own, added by the caller after this text, so
    // it is not part of the body measured here.
    let composed = text_block.len() + notes.iter().map(|note| note.len() + 1).sum::<usize>();
    if bounded && composed > crate::util::TOOL_OUTPUT_BUDGET_BYTES && !reading.text.is_empty() {
        text_block = spill_text(out_dir, display, &reading.text).await;
    }

    Reading {
        text: text_block,
        pictures,
        notes,
        text_is_content: true,
        preserve_text: false,
        partial: reading.all_page_text_lost,
        recovery_note: None,
    }
}

/// The plain answer naming `reason` for a document this reader cannot read: never a failed call,
/// and never its undecodable raw bytes reported as a success.
fn plain(display: &str, reason: &str) -> Reading {
    Reading {
        text: note_line(display, reason),
        pictures: Vec::new(),
        notes: Vec::new(),
        text_is_content: true,
        preserve_text: false,
        partial: false,
        recovery_note: None,
    }
}

/// Write the full extracted text into the call's scratch area and return the line pointing at it.
/// A write failure is reported in that line, not as a failed call.
async fn spill_text(dir: &Path, display: &str, text: &str) -> String {
    let path = dir.join(crate::tools::path::format_spill_filename());
    match tokio::fs::write(&path, text.as_bytes()).await {
        Ok(()) => note_line(
            display,
            crate::document::spilled_text_note(text.chars().count(), &path),
        ),
        Err(error) => {
            tracing::warn!(
                path = %path.display(),
                error = %error,
                "Failed to save the extracted document text"
            );
            note_line(display, "the extracted text could not be saved")
        }
    }
}

/// The leading bytes of `path` for the format sniff, read in a loop so a short
/// read cannot misclassify a document. `None` leaves the decision to the ordinary read.
async fn peek_head(path: &Path) -> Option<Vec<u8>> {
    use tokio::io::AsyncReadExt;
    let mut file = tokio::fs::File::open(path).await.ok()?;
    let mut head = [0u8; HEAD_SNIFF_BYTES];
    let mut filled = 0;
    while filled < HEAD_SNIFF_BYTES {
        match file.read(&mut head[filled..]).await {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => return None,
        }
    }
    Some(head[..filled].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tool;
    use crate::Workspace;
    use crate::document::test_fixtures::{SMALL_PAGE_WITHOUT_MEDIA_BOX, multi_page_pdf};
    use crate::legacy::test_fixtures::doc_fixture;
    use crate::ooxml::test_fixtures::{DOCX_BODY, zip_fixture};
    use crate::util::test::{docx_with_images, temp_workspace};

    // Owns one test's scratch areas: a conversion registers its artifact directory under a
    // unique agent id, and dropping this reclaims it.
    use crate::util::test::SpillOwner;

    /// Read one fixture the way an agent does: the whole matrix, not this module alone.
    async fn read(
        owner: &SpillOwner,
        ws: &Workspace,
        args: serde_json::Value,
    ) -> crate::tools::ToolOutput {
        owner
            .scope(crate::tools::ReadTool::general().execute_with_payloads(ws, args))
            .await
            .expect("the document reads")
    }

    /// A text-free Word package and what its reading must say: a document with neither text nor
    /// images says the plain sentence (never "could not be read" for a document that converted
    /// fine), and one whose pictures the limit cuts short never claims its content was provided
    /// as images.
    struct TextFreeCase {
        name: &'static str,
        file: &'static str,
        fixture: Vec<u8>,
        /// Substrings the answer must carry.
        present: &'static [&'static str],
        /// Substrings the answer must not carry.
        absent: &'static [&'static str],
        /// How many of the document's pictures the answer delivers.
        attached: usize,
    }

    /// A Word package with an empty body — no text, so only its media can produce anything.
    const EMPTY_DOCX_BODY: &[u8] = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body></w:body></w:document>"#;

    #[tokio::test]
    async fn text_free_docx_cases() {
        let owner = SpillOwner::new("read-document-test");
        let cases = vec![
            TextFreeCase {
                name: "no_text_and_no_images",
                file: "empty.docx",
                fixture: zip_fixture(&[("word/document.xml", EMPTY_DOCX_BODY)]),
                present: &["empty.docx: no text could be extracted]"],
                absent: &[],
                attached: 0,
            },
            TextFreeCase {
                name: "pictures_at_the_limit_are_all_delivered",
                file: "scanned.docx",
                fixture: docx_with_images(EMPTY_DOCX_BODY, 6),
                present: &[
                    "scanned.docx: no text could be extracted — the content was provided as images]",
                ],
                absent: &["left out by the"],
                attached: 6,
            },
            TextFreeCase {
                name: "pictures_over_the_limit_leave_the_no_text_claim_out",
                file: "long_scan.docx",
                fixture: docx_with_images(EMPTY_DOCX_BODY, 7),
                present: &[
                    "long_scan.docx: no text could be extracted]",
                    "6 of 7 pictures delivered; the 6-picture limit left the rest out]",
                ],
                absent: &[crate::document::NO_TEXT_LAYER_NOTE],
                attached: 6,
            },
        ];
        for case in cases {
            let (_dir, ws) = temp_workspace(&[(case.file, &case.fixture)]);
            let out = read(&owner, &ws, serde_json::json!({"path": case.file})).await;
            assert_eq!(
                out.image_payloads.len(),
                case.attached,
                "{}: the answer delivers {} picture(s): {}",
                case.name,
                case.attached,
                out.text
            );
            for expected in case.present {
                assert!(
                    out.text.contains(expected),
                    "{}: the answer does not say {expected:?}: {}",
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
        }
    }

    /// What a reading found in the file and did not show is named in the answer — the kinds the
    /// reader saw but never put in the text — and a reading that left nothing out says nothing
    /// about it.
    #[tokio::test]
    async fn the_answer_names_what_the_reading_did_not_show() {
        let owner = SpillOwner::new("read-document-test");
        let with_media = zip_fixture(&[
            ("word/document.xml", DOCX_BODY),
            ("word/media/clip.mp4", b"not a picture at all"),
            (
                "word/media/scan.tiff",
                b"a picture this pipeline does not convert",
            ),
            ("word/embeddings/oleObject1.bin", b"an object nothing reads"),
        ]);
        let (_dir, ws) = temp_workspace(&[("clip.docx", &with_media)]);

        let out = read(&owner, &ws, serde_json::json!({"path": "clip.docx"})).await;
        // The report leads the notes, one line per kind: the clip is a video, never "an image in
        // a format this pipeline cannot convert".
        assert!(
            out.text.contains("1 embedded video(s) not shown]"),
            "{:?}",
            out.text
        );
        assert!(
            out.text.contains("1 embedded object part(s) not shown]"),
            "{:?}",
            out.text
        );
        assert!(
            out.text
                .contains("skipped 1 embedded image(s) in a format this pipeline cannot convert]"),
            "the picture the pipeline cannot convert keeps its reason: {:?}",
            out.text
        );

        let plain = zip_fixture(&[("word/document.xml", DOCX_BODY)]);
        let (_dir, ws) = temp_workspace(&[("plain.docx", &plain)]);
        let out = read(&owner, &ws, serde_json::json!({"path": "plain.docx"})).await;
        assert!(
            !out.text.contains("not shown]"),
            "a reading with nothing left out reports nothing: {:?}",
            out.text
        );
    }

    /// A document whose bytes cannot be read is a plain answer, not a failed call — and never
    /// undecodable bytes reported as a success. Read through a typo'd path that the fuzzy matcher
    /// recovers, so the answer also has to carry the `[Recovered path: ...]` note every other
    /// recovered read has.
    #[tokio::test]
    async fn corrupt_pdf_is_reported_not_failed() {
        crate::util::test::init_test_stores().await;
        let owner = SpillOwner::new("read-document-test");
        let (_dir, ws) = temp_workspace(&[("broken.pdf", b"%PDF-1.4\ngarbage")]);

        let out = read(&owner, &ws, serde_json::json!({"path": "brokn.pdf"})).await;
        assert!(out.text.contains("[Recovered path: "), "{}", out.text);
        assert!(out.text.contains("could not be parsed"), "{}", out.text);
        assert!(out.image_payloads.is_empty(), "{}", out.text);
    }

    /// The read tool routes a document through this module and answers with the converted text —
    /// the conversion happens once, inside the execution.
    #[tokio::test]
    async fn read_tool_delivers_the_converted_document() {
        let owner = SpillOwner::new("read-document-test");
        let fixture = zip_fixture(&[("word/document.xml", DOCX_BODY)]);
        let (_dir, ws) = temp_workspace(&[("report.docx", &fixture)]);

        let out = read(&owner, &ws, serde_json::json!({"path": "report.docx"})).await;
        assert!(out.text.contains("extracted text follows"), "{}", out.text);
        assert!(
            out.text.contains("First paragraph\nSecond paragraph"),
            "{}",
            out.text
        );
        assert!(
            !out.text.lines().any(|line| line.starts_with("1: ")),
            "a document is converted, not line-numbered: {}",
            out.text
        );
        assert!(
            !out.text.contains("too long to inline"),
            "short text is inlined, never spilled: {}",
            out.text
        );
        assert!(
            out.image_payloads.is_empty(),
            "the fixture has no media entries"
        );
    }

    /// The restricted (workspace-only) variant cannot open temp paths, so its artifacts have to
    /// land in the caller's own workspace.
    #[tokio::test]
    async fn strict_read_keeps_artifacts_inside_the_workspace() {
        let owner = SpillOwner::new("read-document-test");
        let (dir, ws) = temp_workspace(&[(
            "scan.pdf",
            &multi_page_pdf(&[(
                SMALL_PAGE_WITHOUT_MEDIA_BOX,
                b"0.1 0.5 0.9 rg 0 0 122 158 re f",
            )]),
        )]);

        let out = owner
            .scope(
                crate::tools::ReadTool::new(
                    crate::tools::path::PathAccess::Workspace,
                    std::sync::Arc::new(crate::tools::chrome::ChromeRunSessions::default()),
                )
                .execute_with_payloads(&ws, serde_json::json!({"path": "scan.pdf"})),
            )
            .await
            .expect("a .pdf is a document");
        let image = out.image_payloads.first().expect("the page is delivered");
        let uploads = std::fs::canonicalize(dir.path())
            .expect("canonical workspace")
            .join("uploads");
        assert!(
            crate::util::is_within(Path::new(&image.path), &uploads),
            "a restricted read must place artifacts where it can open them: {}",
            image.path
        );
    }

    /// A long text next to a full set of pictures: the answer still has to fit the budget it is
    /// formatted against, so the text is spilled (whole) rather than truncated by the formatter
    /// with nothing to recover it.
    #[tokio::test]
    async fn long_text_with_many_images_is_spilled_not_truncated() {
        let filler = "lorem ipsum dolor sit amet ".repeat(1_200);
        let body = format!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>FIRST-MARKER</w:t></w:r></w:p><w:p><w:r><w:t>{filler}</w:t></w:r></w:p><w:p><w:r><w:t>LAST-MARKER</w:t></w:r></w:p></w:body></w:document>"#
        );
        let fixture = docx_with_images(body.as_bytes(), 6);
        let owner = SpillOwner::new("read-document-test");
        let (_dir, ws) = temp_workspace(&[("long.docx", &fixture)]);

        let out = read(&owner, &ws, serde_json::json!({"path": "long.docx"})).await;
        assert!(
            out.text.len() <= crate::util::TOOL_OUTPUT_BUDGET_BYTES,
            "the answer must fit the budget it is formatted against: {} bytes",
            out.text.len()
        );
        assert!(
            !out.text.contains("FIRST-MARKER"),
            "long extracted text is spilled, not inlined: {}",
            out.text
        );
        let spilled =
            std::fs::read_to_string(spilled_path(&out.text)).expect("read the spill file");
        assert!(
            spilled.contains("FIRST-MARKER") && spilled.contains("LAST-MARKER"),
            "the spill file holds the whole text, head to tail"
        );
        assert_eq!(
            out.image_payloads.len(),
            6,
            "spilling the text never costs the document's pictures: {}",
            out.text
        );
    }

    /// A page whose text could not be read is a PARTIAL reading: the reader's own words name the
    /// page it lost, and the page it still rendered is delivered.
    #[tokio::test]
    async fn a_reading_that_lost_its_text_is_partial() {
        let owner = SpillOwner::new("read-document-test");
        let (_dir, ws) = temp_workspace(&[(
            "broken.pdf",
            &multi_page_pdf(&[(
                SMALL_PAGE_WITHOUT_MEDIA_BOX,
                b"BT /F1 24 Tf 12 100 Td (Page text long enough) Tj ET",
            )]),
        )]);

        let out = read(&owner, &ws, serde_json::json!({"path": "broken.pdf"})).await;
        assert!(
            out.text
                .contains("broken.pdf: the text of page 1 could not be read (1 of 1 pages)"),
            "the reader's own wording: {}",
            out.text
        );
        assert!(
            !out.text.contains(crate::document::NO_TEXT_NOTE),
            "a reader failure is not a document without text: {}",
            out.text
        );
        assert!(
            !out.image_payloads.is_empty(),
            "the page it could render is still delivered: {}",
            out.text
        );
    }

    /// A password-protected document is the reader's own refusal, answered plainly — never the
    /// document's raw bytes.
    #[tokio::test]
    async fn a_protected_document_is_named() {
        let owner = SpillOwner::new("read-document-test");
        let (_dir, ws) = temp_workspace(&[("secret.doc", &doc_fixture("secret", &[], true))]);

        let out = read(&owner, &ws, serde_json::json!({"path": "secret.doc"})).await;
        assert!(out.text.contains("password-protected"), "{}", out.text);
        assert!(out.image_payloads.is_empty(), "{}", out.text);
    }

    /// A pictures request on a document that can be drawn must name the pages: the refusal carries
    /// the document's own count, and a stated range draws exactly those pages.
    #[tokio::test]
    async fn pictures_of_a_pdf_need_a_page_range() {
        let owner = SpillOwner::new("read-document-test");
        let fixture = multi_page_pdf(&[
            (
                SMALL_PAGE_WITHOUT_MEDIA_BOX,
                b"0.1 0.5 0.9 rg 0 0 122 158 re f",
            ),
            (
                SMALL_PAGE_WITHOUT_MEDIA_BOX,
                b"0.1 0.5 0.9 rg 0 0 122 158 re f",
            ),
        ]);
        let (_dir, ws) = temp_workspace(&[("two.pdf", &fixture)]);

        let err = owner
            .scope(crate::tools::ReadTool::general().execute(
                &ws,
                serde_json::json!({"path": "two.pdf", "as": "pictures"}),
            ))
            .await
            .expect_err("pictures of a two-page document need a range");
        assert_eq!(
            err.to_string(),
            "pictures of this document need a page range: it has 2 pages — pass offset (the first \
             page) and limit (how many)"
        );

        let out = owner
            .scope(crate::tools::ReadTool::general().execute_with_payloads(
                &ws,
                serde_json::json!({"path": "two.pdf", "as": "pictures", "offset": 1, "limit": 1}),
            ))
            .await
            .expect("a stated range draws the page it names");
        assert_eq!(out.image_payloads.len(), 1, "{}", out.text);
    }

    /// A pictures-only reading reports pictures and nothing about text: no "no text" sentence,
    /// and — for a document this engine cannot draw — the one line that says so, alone.
    #[tokio::test]
    async fn a_pictures_reading_reports_no_text_it_never_asked_for() {
        let owner = SpillOwner::new("read-document-test");
        let scan = multi_page_pdf(&[
            (
                SMALL_PAGE_WITHOUT_MEDIA_BOX,
                b"0.1 0.5 0.9 rg 0 0 122 158 re f",
            ),
            (
                SMALL_PAGE_WITHOUT_MEDIA_BOX,
                b"0.1 0.5 0.9 rg 0 0 122 158 re f",
            ),
        ]);
        let word = docx_with_images(EMPTY_DOCX_BODY, 1);
        let (_dir, ws) = temp_workspace(&[("scan.pdf", &scan), ("scan.docx", &word)]);

        let out = read(
            &owner,
            &ws,
            serde_json::json!({"path": "scan.pdf", "as": "pictures", "offset": 1, "limit": 1}),
        )
        .await;
        assert_eq!(out.image_payloads.len(), 1, "{}", out.text);
        assert!(
            !out.text.contains(crate::document::NO_TEXT_NOTE)
                && !out.text.contains(crate::document::NO_TEXT_LAYER_NOTE),
            "a pictures-only reading says nothing about text: {}",
            out.text
        );

        let out = read(
            &owner,
            &ws,
            serde_json::json!({"path": "scan.docx", "as": "pictures"}),
        )
        .await;
        assert!(out.image_payloads.is_empty(), "{}", out.text);
        assert_eq!(
            out.text.trim(),
            format!(
                "[{}: {}]",
                crate::util::test::canonical_without_verbatim_prefix(
                    &ws.as_path().join("scan.docx")
                )
                .display(),
                crate::document::CANNOT_BE_DRAWN
            ),
            "the one line says it cannot be drawn, and nothing else"
        );
    }

    /// The path a spilled-text line points at.
    fn spilled_path(text: &str) -> std::path::PathBuf {
        let start = text.find("saved to ").expect("a spill line") + "saved to ".len();
        let end = start + text[start..].find(" — read that file").expect("a pointer");
        std::path::PathBuf::from(&text[start..end])
    }
}
