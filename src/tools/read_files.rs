//! The command line's read: one reading, delivered to a folder of its own — and the same reading
//! for one `ask` turn, delivered to the conversation instead.
//!
//! The reading is the tool's own ([`super::read::reading`]) — the same detection, the same
//! conversion and the same words — with no picture cap, so the whole text and every picture the
//! range yields are written out. The text goes into `<folder>/<folder>.txt` when the choice asked
//! for it, every picture the reading produced is already in the folder, and a picture of a file
//! the caller read (a raster's own source) is copied in beside it. The answer lists what was
//! written, with the folder named once when the listing itself would not fit.
//!
//! [`TurnReader`] delivers the same reading into a conversation: one scratch area for a whole
//! `ask`, its pictures handed over as the payloads a user turn attaches, and the area removed
//! behind it.
//!
//! Not a second reader: nothing here decides what a file is or what it says.

use std::path::{Path, PathBuf};

use anyhow::Context;

use crate::Workspace;

/// Read `args`'s `path` the way the read tool does, for the command line.
///
/// `destination` is the caller's `--output-dir`, already resolved to an existing, writable
/// directory by the frontend ([`crate::cli::resolve_output_dir`]) and not judged again here. A
/// failure after the folder is made removes it; a killed process cannot clean up, so what it wrote
/// stays.
pub(crate) async fn write_for_command_line(
    ws: &Workspace,
    args: &serde_json::Value,
    destination: &Path,
) -> anyhow::Result<crate::tools::ToolAnswer> {
    let ask = super::read::ask_of(args)?;
    let fallback = crate::util::name_stem(crate::util::file_name_or_path(ask.path)).to_string();
    let base = super::document::sanitize_base(super::get_opt_str(args, "file_name"), &fallback);
    let base = if base.is_empty() {
        "read".to_string()
    } else {
        base
    };
    let folder = crate::util::create_unique_dir(destination, &base)
        .await
        .with_context(|| format!("failed to create a folder in {}", destination.display()))?;

    // The command line is the owner: the reading reaches any path, and an address is read through
    // the product's own browser in a session of this call's own — there is no run to share a tab
    // with, so the session is stopped below rather than handed to a run end.
    let chrome = crate::tools::chrome::ChromeRunSessions::ephemeral();
    let answer = write_reading(ws, &ask, &folder, &chrome).await;
    chrome.stop_sessions().await;
    if answer.is_err() {
        let _ = tokio::fs::remove_dir_all(&folder).await;
    }
    answer
}

/// Write one reading's whole delivery into `folder`, and answer what was written.
async fn write_reading(
    ws: &Workspace,
    ask: &super::read::Ask<'_>,
    folder: &Path,
    chrome: &std::sync::Arc<crate::tools::chrome::ChromeRunSessions>,
) -> anyhow::Result<crate::tools::ToolAnswer> {
    let reading = super::read::reading(
        ws,
        ask,
        crate::tools::path::PathAccess::Unrestricted,
        chrome,
        folder,
        super::read::Delivery::Files,
    )
    .await?;

    let mut produced: Vec<PathBuf> = Vec::new();
    if text_is_deliverable(&reading, ask.wanted) {
        let folder_name = folder
            .file_name()
            .expect("a created folder has a name")
            .to_string_lossy();
        let text_path = folder.join(format!("{folder_name}.txt"));
        tokio::fs::write(&text_path, reading.text.as_bytes())
            .await
            .with_context(|| format!("failed to write {}", text_path.display()))?;
        produced.push(text_path);
    }
    for picture in &reading.pictures {
        produced.push(delivered(folder, &picture.path).await?);
    }

    // The picture count is only interesting when pictures were written — a text-only reading's
    // answer is its file marker, not "wrote 0 pictures". The typo-recovery note is the tool's own
    // answer line, so the command line carries it too.
    let pictures = reading.pictures.len();
    let mut summary = Vec::new();
    if pictures > 0 {
        summary.push(match pictures {
            1 => "wrote 1 picture".to_string(),
            pictures => format!("wrote {pictures} pictures"),
        });
    }
    if let Some(note) = &reading.recovery_note {
        summary.push(note.clone());
    }
    summary.extend(reading.notes.iter().cloned());

    // Nothing was written: the folder goes away and the reader's own words are the whole answer.
    if produced.is_empty() {
        let _ = tokio::fs::remove_dir_all(folder).await;
        return Ok(answer(reading.partial, summary.join("\n")));
    }

    let markers: Vec<String> = produced
        .iter()
        .map(|path| crate::tools::document::file_marker(path))
        .collect();
    let full = summary
        .iter()
        .chain(&markers)
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    let text = if full.len() <= crate::util::TOOL_OUTPUT_BUDGET_BYTES {
        full
    } else {
        // The listing is replaced by the folder once; every file is still written, and the
        // picture count and the reader's own notes stay.
        summary.push(format!(
            "read {} files — they are all in {}",
            produced.len(),
            folder.display()
        ));
        summary.join("\n")
    };
    Ok(answer(reading.partial, text))
}

/// Whether a reading's text is a deliverable of its own: a file's text, a listing, a transcript,
/// a page — not the claim a picture beside it carries. A pictures-only reading's text is a claim
/// unless it delivered no picture at all (an image the product cannot decode), when the
/// description is all there is to write.
fn text_is_deliverable(reading: &super::read::Reading, wanted: crate::document::Wanted) -> bool {
    !reading.text.is_empty()
        && (reading.pictures.is_empty()
            || (reading.text_is_content && wanted != crate::document::Wanted::Pictures))
}

/// One picture where the delivery keeps it: a picture the reading produced is already in the
/// folder, and one that is the file the caller read — a raster's own source — is copied in under
/// its own name.
async fn delivered(folder: &Path, picture: &Path) -> anyhow::Result<PathBuf> {
    if crate::util::is_within(picture, folder) {
        return Ok(picture.to_path_buf());
    }
    let name = crate::util::file_name_or_path(&picture.to_string_lossy()).to_string();
    let target = folder.join(name);
    tokio::fs::copy(picture, &target)
        .await
        .with_context(|| format!("failed to copy {} into the folder", picture.display()))?;
    Ok(target)
}

/// A reading the reader failed on every page of is a PARTIAL read: what it could not read is named
/// in the notes, and the family's exit classes keep a partial operation in the failed class.
fn answer(partial: bool, text: String) -> crate::tools::ToolAnswer {
    if partial {
        crate::tools::ToolAnswer::partial(text)
    } else {
        crate::tools::ToolAnswer::done(text)
    }
}

/// One turn's file, read the way the command line's `read` reads it: the whole text and every
/// picture the reading yields — no per-document picture cap and no text budget, because the caller
/// named the file and gets its reading. The pictures are the payloads the model gets, so the caller
/// can attach them to a user turn.
pub(crate) struct TurnReading {
    pub(crate) text: String,
    pub(crate) pictures: Vec<crate::tools::ImagePayload>,
}

/// The scratch area and browser session one `ask` conversation reads its turn files through — one
/// of each for the whole conversation, and neither made until a turn actually names a file, so a
/// conversation of literal text touches nothing.
pub(crate) struct TurnReader {
    scratch: tokio::sync::OnceCell<PathBuf>,
    chrome: tokio::sync::OnceCell<std::sync::Arc<crate::tools::chrome::ChromeRunSessions>>,
}

impl TurnReader {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            scratch: tokio::sync::OnceCell::new(),
            chrome: tokio::sync::OnceCell::new(),
        }
    }

    /// Read one turn's file. Every `@` that is not a readable file is refused here — missing, a
    /// directory, a glob, a device — because a turn names a file and nothing else.
    pub(crate) async fn read(&self, ws: &Workspace, path: &Path) -> anyhow::Result<TurnReading> {
        let meta = tokio::fs::metadata(path).await.with_context(|| {
            format!(
                "{} could not be read as a file — a turn's `@` names a file, not a folder or a glob",
                path.display()
            )
        })?;
        if !meta.is_file() {
            anyhow::bail!(
                "{} is not a file — a turn's `@` names a file, not a folder, a device or a glob",
                path.display()
            );
        }
        let scratch = self
            .scratch
            .get_or_try_init(|| async {
                let root = crate::tools::shell::agent_temp_dir().unwrap_or_else(std::env::temp_dir);
                crate::util::create_unique_dir(&root, "ask")
                    .await
                    .with_context(|| {
                        format!("failed to create a scratch area in {}", root.display())
                    })
            })
            .await?;
        let chrome = self
            .chrome
            .get_or_init(|| async { crate::tools::chrome::ChromeRunSessions::ephemeral() })
            .await;
        let ask = super::read::Ask {
            path: path
                .to_str()
                .with_context(|| format!("{} is not a UTF-8 path", path.display()))?,
            wanted: crate::document::Wanted::Default,
            range: crate::document::UnitRange {
                start: None,
                limit: None,
            },
        };
        let reading = super::read::reading(
            ws,
            &ask,
            super::path::PathAccess::Unrestricted,
            chrome,
            scratch,
            super::read::Delivery::Attach,
        )
        .await?;
        if reading.partial {
            anyhow::bail!("{} could not be read whole", path.display());
        }
        let mut text = reading.text;
        for line in reading.notes.iter().chain(reading.recovery_note.iter()) {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(line);
        }
        let (pictures, unattached) = super::read::attach(reading.pictures).await;
        if unattached > 0 {
            anyhow::bail!(
                "{unattached} picture(s) of {} could not be encoded, so the turn cannot carry them",
                path.display()
            );
        }
        Ok(TurnReading { text, pictures })
    }

    /// Remove the scratch area and stop any browser session a reading opened, so nothing is left
    /// where the caller could see it.
    pub(crate) async fn close(self) {
        if let Some(chrome) = self.chrome.into_inner() {
            chrome.stop_sessions().await;
        }
        if let Some(scratch) = self.scratch.into_inner() {
            let _ = tokio::fs::remove_dir_all(scratch).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::test::{docx_with_images, temp_workspace};
    use tempfile::TempDir;

    async fn command_line_read(
        ws: &Workspace,
        destination: &Path,
        path: &str,
        file_name: Option<&str>,
    ) -> anyhow::Result<crate::tools::ToolAnswer> {
        let mut args = serde_json::json!({ "path": path });
        if let Some(file_name) = file_name {
            args["file_name"] = serde_json::Value::String(file_name.to_string());
        }
        write_for_command_line(ws, &args, destination).await
    }

    fn folder_names(folder: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(folder)
            .expect("the reading's folder")
            .map(|entry| {
                entry
                    .expect("a folder entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    fn files_with_extension(folder: &Path, extension: &str) -> Vec<String> {
        folder_names(folder)
            .into_iter()
            .filter(|name| {
                Path::new(name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
            })
            .collect()
    }

    /// A document the reader cannot read is delivered as the reader's own words: the folder holds
    /// that sentence and nothing else, never the document's raw bytes.
    #[tokio::test]
    async fn command_line_reading_writes_the_readers_words_for_a_document_it_cannot_read() {
        crate::util::test::init_test_stores().await;
        for (file, folder, fixture, message) in [
            (
                "broken.pdf",
                "broken",
                b"%PDF-1.4\ngarbage".to_vec(),
                "could not be parsed",
            ),
            (
                "secret.doc",
                "secret",
                crate::document::test_fixtures::doc_fixture("secret", true),
                "password-protected",
            ),
        ] {
            let (_dir, ws) = temp_workspace(&[(file, &fixture)]);
            let destination = TempDir::new().expect("destination");

            command_line_read(&ws, destination.path(), file, None)
                .await
                .expect("the reader's words are the answer");
            let written = std::fs::read_to_string(
                destination
                    .path()
                    .join(folder)
                    .join(format!("{folder}.txt")),
            )
            .expect("the reader's words are written");
            assert!(
                written.contains(message) && written.starts_with('['),
                "{file}: the file holds the reader's sentence, not the bytes: {written}"
            );
            assert_eq!(
                folder_names(&destination.path().join(folder)),
                [format!("{folder}.txt")],
                "{file}: nothing else is written"
            );
        }
    }

    /// The command line has no length limit: a long text and a hundred pictures are all written,
    /// and only the ANSWER is collapsed — to one folder line.
    #[tokio::test]
    async fn command_line_reading_is_uncapped() {
        crate::util::test::init_test_stores().await;
        let filler = "lorem ipsum dolor sit amet ".repeat(400);
        let body = format!(
            r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{filler}</w:t></w:r></w:p></w:body></w:document>"#
        );
        let fixture = docx_with_images(body.as_bytes(), 120);
        let (_dir, ws) = temp_workspace(&[("many.docx", &fixture)]);
        let destination = TempDir::new().expect("destination");

        let answer = command_line_read(&ws, destination.path(), "many.docx", None)
            .await
            .expect("a big document is read");
        assert!(!answer.partial);

        let folder = destination.path().join("many");
        let images = files_with_extension(&folder, "png").len();
        assert_eq!(images, 120, "every image is written, with no cap");
        let text = std::fs::read(folder.join("many.txt")).expect("the text is written");
        assert!(
            text.len() > crate::util::TOOL_OUTPUT_BUDGET_BYTES,
            "the whole text is written: {} bytes",
            text.len()
        );
        assert!(
            !answer.text.contains("saved to "),
            "the command line never spills: {}",
            answer.text
        );
        assert!(
            answer.text.contains("they are all in"),
            "the listing collapses to the folder: {}",
            answer.text
        );
        assert!(
            answer.text.contains("wrote 120 pictures"),
            "the collapsed listing keeps the picture count: {}",
            answer.text
        );
        assert!(
            answer.text.len() <= crate::util::TOOL_OUTPUT_BUDGET_BYTES,
            "the collapsed answer fits the shared budget: {} bytes",
            answer.text.len()
        );
    }

    /// The product's live store is refused by the read tool's own resolution, before anything is
    /// opened — and no folder is left behind.
    #[tokio::test]
    async fn command_line_reading_refuses_the_products_live_store_before_reading() {
        crate::util::test::init_test_stores().await;
        let (_dir, ws) = temp_workspace(&[]);
        let destination = TempDir::new().expect("destination");
        let store = crate::db::store_db_path(
            crate::util::test::test_root(),
            crate::db::CONSOLIDATED_DB_NAME,
        );

        let error = command_line_read(&ws, destination.path(), &store.to_string_lossy(), None)
            .await
            .err()
            .expect("the live store is refused");
        let message = format!("{error:#}");
        assert!(message.contains("live databases"), "{message}");
        assert_eq!(
            std::fs::read_dir(destination.path())
                .expect("the destination")
                .count(),
            0,
            "nothing was created"
        );
    }

    /// The command line writes the whole listing, never the conversation's spilled preview: a
    /// folder with more entries than the inline budget holds is one text file naming every entry.
    #[tokio::test]
    async fn a_folder_reading_writes_the_whole_listing() {
        crate::util::test::init_test_stores().await;
        let names: Vec<String> = (0..600).map(|i| format!("file_{i:03}.txt")).collect();
        let files: Vec<(&str, &[u8])> = names
            .iter()
            .map(|name| (name.as_str(), b"x".as_slice()))
            .collect();
        let (_dir, ws) = temp_workspace(&files);
        let destination = TempDir::new().expect("destination");

        let answer = command_line_read(&ws, destination.path(), ".", None)
            .await
            .expect("a folder is read");
        assert!(
            !answer.text.contains("[Output saved to"),
            "the command line writes no spill preview: {}",
            answer.text
        );
        let folders = folder_names(destination.path());
        assert_eq!(folders.len(), 1, "{folders:?}");
        let folder = destination.path().join(&folders[0]);
        let listing = files_with_extension(&folder, "txt");
        assert_eq!(listing.len(), 1, "{listing:?}");
        let text = std::fs::read_to_string(folder.join(&listing[0])).expect("the listing");
        assert!(
            text.contains("file_599.txt"),
            "every entry is written: {}",
            &text[text.len().saturating_sub(200)..]
        );
    }
}
