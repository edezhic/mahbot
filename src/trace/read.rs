//! Reading `trace.log`: finding event boundaries without loading the file.
//!
//! An event is a header plus exactly its `lines=<n>` continuation lines. A continuation starting
//! with a backslash is escaped, so forwarded output that looks like a header stays in its event. A
//! header where a continuation was expected means a cut-short block ([`Piece::Unreadable`]); a
//! final block cut short by a full disk is [`Piece::Tail`].

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read as _, Seek as _, SeekFrom};
use std::path::Path;

use super::{HEADER_PREFIX, unescape_field};

/// Longer than this is not a header.
const MAX_HEADER_LINE: usize = 8 * 1024;

/// Kept only up to this cap.
const MAX_BODY_LINE: usize = 256 * 1024;

/// An event declaring more lines is unreadable.
const MAX_DECLARED_LINES: usize = 1_000_000;

/// Body kept per row, in bytes, newline separators included.
const MAX_BODY_KEPT: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct Header {
    pub(crate) timestamp: String,
    pub(crate) kind: String,
    pub(crate) lines: usize,
    pub(crate) fields: HashMap<String, String>,
}

impl Header {
    #[must_use]
    pub(crate) fn field(&self, key: &str) -> Option<&str> {
        self.fields.get(key).map(String::as_str)
    }
}

#[derive(Debug)]
pub(crate) enum Piece {
    /// A complete event and the byte just past it.
    Event {
        header: Header,
        body: String,
        end: u64,
    },
    /// An unreadable block; `next` is where it resumed.
    Unreadable { start: u64, next: u64 },
    /// The last block is incomplete; the caller keeps its position.
    Tail,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Range {
    Tail(usize),
    Bytes { offset: u64, length: u64 },
}

pub(crate) struct Reader {
    file: BufReader<std::fs::File>,
    offset: u64,
    finished: bool,
    /// A torn block's header, handed back as the next piece.
    pushed: Option<(Vec<u8>, u64)>,
}

impl Reader {
    /// Test-only: open `path` at `position`, restarting from the beginning when past the end
    /// (rotated or truncated elsewhere). The product uses [`Self::with_file`].
    #[cfg(test)]
    pub(crate) fn open(path: &Path, position: u64) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let length = file.metadata()?.len();
        Self::with_file(file, position, length)
    }

    /// Read an already opened and measured file: one open and one stat.
    pub(crate) fn with_file(
        mut file: std::fs::File,
        position: u64,
        length: u64,
    ) -> std::io::Result<Self> {
        let offset = if position > length { 0 } else { position };
        file.seek(SeekFrom::Start(offset))?;
        Ok(Self {
            file: BufReader::with_capacity(64 * 1024, file),
            offset,
            finished: false,
            pushed: None,
        })
    }

    pub(crate) fn next_piece(&mut self) -> std::io::Result<Option<Piece>> {
        if self.finished {
            return Ok(None);
        }
        let (start, line) = if let Some((text, at)) = self.pushed.take() {
            (
                at,
                Line {
                    text,
                    complete: true,
                },
            )
        } else {
            let start = self.offset;
            let Some(line) = self.read_line(MAX_HEADER_LINE)? else {
                self.finished = true;
                return Ok(None);
            };
            (start, line)
        };
        if !line.complete {
            self.finished = true;
            return Ok(Some(Piece::Tail));
        }
        let Some(header) = parse_header(&line.text) else {
            return Ok(Some(Piece::Unreadable {
                start,
                next: self.offset,
            }));
        };
        let mut body = String::new();
        for _ in 0..header.lines {
            let line_start = self.offset;
            let Some(line) = self.read_line(MAX_BODY_LINE)? else {
                self.finished = true;
                return Ok(Some(Piece::Tail));
            };
            if !line.complete {
                self.finished = true;
                return Ok(Some(Piece::Tail));
            }
            // Strip the writer's backslash so header-like output stays in this event.
            let mut text = line.text;
            if let Some(rest) = text.strip_prefix(b"\\") {
                text = rest.to_vec();
            } else if text.starts_with(HEADER_PREFIX.as_bytes()) && parse_header(&text).is_some() {
                // A header here means the block was cut short: unreadable, and the header is handed
                // back rather than swallowed.
                self.pushed = Some((text, line_start));
                return Ok(Some(Piece::Unreadable {
                    start,
                    next: line_start,
                }));
            }
            if body.len() < MAX_BODY_KEPT {
                let separator = usize::from(!body.is_empty());
                let room = MAX_BODY_KEPT.saturating_sub(body.len() + separator);
                if room == 0 {
                    continue;
                }
                let text = String::from_utf8_lossy(&text);
                let taken = &text[..text.floor_char_boundary(room)];
                if separator == 1 {
                    body.push('\n');
                }
                body.push_str(taken);
            }
        }
        Ok(Some(Piece::Event {
            header,
            body,
            end: self.offset,
        }))
    }

    fn read_line(&mut self, cap: usize) -> std::io::Result<Option<Line>> {
        let mut text = Vec::new();
        let Some((complete, consumed)) = read_capped_line(&mut self.file, &mut text, cap)? else {
            return Ok(None);
        };
        self.offset += consumed;
        if complete {
            if text.last() == Some(&b'\n') {
                text.pop();
            }
            if text.last() == Some(&b'\r') {
                text.pop();
            }
        }
        Ok(Some(Line { text, complete }))
    }
}

/// Read one line into `line`, keeping at most `cap` bytes; report whether a newline ended it and
/// the bytes consumed.
pub(crate) fn read_capped_line(
    reader: &mut impl BufRead,
    line: &mut Vec<u8>,
    cap: usize,
) -> std::io::Result<Option<(bool, u64)>> {
    let mut consumed = 0_u64;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok((consumed > 0).then_some((false, consumed)));
        }
        let take = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |index| index + 1);
        let room = cap.saturating_sub(line.len());
        line.extend_from_slice(&available[..take.min(room)]);
        let ended = available[take - 1] == b'\n';
        reader.consume(take);
        consumed += take as u64;
        if ended {
            return Ok(Some((true, consumed)));
        }
    }
}

struct Line {
    text: Vec<u8>,
    complete: bool,
}

pub(crate) fn parse_header(line: &[u8]) -> Option<Header> {
    let text = std::str::from_utf8(line).ok()?;
    let rest = text.strip_prefix(HEADER_PREFIX)?;
    let mut parts = rest.split(' ');
    let timestamp = parts.next()?.to_string();
    let kind = parts.next()?.to_string();
    if timestamp.is_empty() || kind.is_empty() {
        return None;
    }
    let mut fields = HashMap::new();
    let mut lines = None;
    for part in parts {
        let (key, value) = part.split_once('=')?;
        if key == "lines" {
            lines = Some(value.parse::<usize>().ok()?);
        } else {
            fields.insert(key.to_string(), unescape_field(value));
        }
    }
    let lines = lines?;
    if lines > MAX_DECLARED_LINES {
        return None;
    }
    Some(Header {
        timestamp,
        kind,
        lines,
        fields,
    })
}

/// The most one command-line read returns, in MiB: the window a tail reads and the largest byte
/// range served — the unbounded file is never loaded whole.
pub(crate) const MAX_READ_MIB: u64 = 8;

/// [`MAX_READ_MIB`] in bytes.
const MAX_READ_BYTES: u64 = MAX_READ_MIB << 20;

/// The last `lines` lines of `path`, read backwards so a tail never reads from the file's start. At
/// most [`MAX_READ_BYTES`], whatever the line count.
pub(crate) fn tail(path: &Path, lines: usize) -> std::io::Result<Vec<u8>> {
    tail_window(path, lines, MAX_READ_BYTES)
}

/// [`tail`] with a named window.
fn tail_window(path: &Path, lines: usize, window: u64) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    let length = file.metadata()?.len();
    if lines == 0 || length == 0 {
        return Ok(Vec::new());
    }
    // Nothing before the floor can be in the returned tail.
    let floor = length.saturating_sub(window);
    let mut cut = floor;
    let mut seen = 0_usize;
    let mut end = length;
    // A trailing newline ends the last line, it is not a boundary.
    let mut trailing = true;
    'outer: while end > floor {
        let size = (end - floor).min(64 * 1024);
        let start = end - size;
        file.seek(SeekFrom::Start(start))?;
        let mut chunk = vec![0_u8; usize::try_from(size).unwrap_or(64 * 1024)];
        file.read_exact(&mut chunk)?;
        for index in (0..chunk.len()).rev() {
            if chunk[index] != b'\n' {
                continue;
            }
            let absolute = start + index as u64;
            if trailing && absolute + 1 == length {
                trailing = false;
                continue;
            }
            trailing = false;
            seen += 1;
            if seen == lines {
                cut = absolute + 1;
                break 'outer;
            }
        }
        end = start;
    }
    let mut out = Vec::new();
    file.seek(SeekFrom::Start(cut))?;
    // Bounded by the window: the service may be appending while this reads.
    file.take(window).read_to_end(&mut out)?;
    Ok(out)
}

/// `length` bytes from `offset`, at most [`MAX_READ_MIB`] MiB: a larger range is refused rather
/// than allocated, and the product's own scans go through [`window`].
pub(crate) fn bytes(path: &Path, offset: u64, length: u64) -> std::io::Result<Vec<u8>> {
    if length > MAX_READ_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("a byte range is at most {MAX_READ_MIB} MiB"),
        ));
    }
    window(path, offset, length)
}

/// `length` bytes from `offset`, bounded only by the caller: no command-line ceiling may refuse the
/// product's own window.
pub(crate) fn window(path: &Path, offset: u64, length: u64) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    let total = file.metadata()?.len();
    if offset >= total {
        return Ok(Vec::new());
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::new();
    file.take(length.min(total - offset))
        .read_to_end(&mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace::{Event, record};
    use std::io::Write as _;

    fn write(root: &Path) -> std::path::PathBuf {
        assert!(record(root, Event::new("note").body("first\nsecond")));
        assert!(record(
            root,
            Event::new("panic").field("pid", "9").body("boom")
        ));
        crate::trace::path(root)
    }

    #[test]
    fn every_complete_event_is_found_and_its_range_is_exact() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        let mut reader = Reader::open(&path, 0).unwrap();
        let mut kinds = Vec::new();
        let mut ends = Vec::new();
        while let Some(piece) = reader.next_piece().unwrap() {
            if let Piece::Event { header, body, end } = piece {
                kinds.push(header.kind.clone());
                ends.push(end);
                if header.kind == "panic" {
                    assert_eq!(body, "boom");
                    assert_eq!(header.field("pid"), Some("9"));
                }
            }
        }
        assert_eq!(kinds, ["note", "panic"]);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(ends.last().copied(), Some(bytes.len() as u64));
    }

    fn body_of(root: &Path, event: Event) -> String {
        assert!(record(root, event));
        let mut reader = Reader::open(&crate::trace::path(root), 0).unwrap();
        match reader.next_piece().unwrap() {
            Some(Piece::Event { body, .. }) => body,
            other => panic!("expected an event: {other:?}"),
        }
    }

    #[test]
    fn the_kept_body_is_capped_in_bytes_not_chars() {
        let tmp = tempfile::TempDir::new().unwrap();
        // 64K two-byte chars: 128 KiB of text, but only 64K chars.
        let body = body_of(
            tmp.path(),
            Event::new("note").body("é".repeat(MAX_BODY_KEPT)),
        );
        assert_eq!(body.len(), MAX_BODY_KEPT);
    }

    #[test]
    fn separators_count_toward_the_body_cap() {
        let tmp = tempfile::TempDir::new().unwrap();
        let body = body_of(
            tmp.path(),
            Event::new("note").body(vec!["0123456789"; 10_000].join("\n")),
        );
        assert!(body.len() <= MAX_BODY_KEPT);
        assert!(body.len() > MAX_BODY_KEPT - 16);

        let tmp = tempfile::TempDir::new().unwrap();
        // Blank lines after one content line must not accumulate past the cap.
        let blank = format!("x{}", "\n".repeat(100_000));
        let body = body_of(tmp.path(), Event::new("note").body(blank));
        assert_eq!(body.len(), MAX_BODY_KEPT - 1);
    }

    #[test]
    fn a_block_cut_short_at_the_end_is_a_tail_not_an_event() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        // A header promising two lines, only one arriving.
        file.write_all(
            b"[mahbot-trace v1] 2026-01-01T00:00:00+00:00 panic lines=2 pid=1\nonly one\n",
        )
        .unwrap();
        drop(file);
        let mut reader = Reader::open(&path, 0).unwrap();
        let mut saw_tail = false;
        while let Some(piece) = reader.next_piece().unwrap() {
            if let Piece::Tail = piece {
                saw_tail = true;
            }
        }
        assert!(saw_tail, "the cut block is left for the next pass");
    }

    #[test]
    fn a_torn_block_followed_by_an_event_is_unreadable_and_the_event_survives() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = crate::trace::path(tmp.path());
        let mut bytes =
            b"[mahbot-trace v1] 2026-01-01T00:00:00+00:00 panic lines=2 pid=1\ntorn\n".to_vec();
        bytes.extend_from_slice(&Event::new("note").body("after").render());
        std::fs::write(&path, bytes).unwrap();
        let mut reader = Reader::open(&path, 0).unwrap();
        assert!(matches!(
            reader.next_piece().unwrap(),
            Some(Piece::Unreadable { .. })
        ));
        match reader.next_piece().unwrap() {
            Some(Piece::Event { header, body, .. }) => {
                assert_eq!(header.kind, "note");
                assert_eq!(body, "after");
            }
            other => panic!("the event after the torn block must survive: {other:?}"),
        }
    }

    #[test]
    fn a_range_above_the_ceiling_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        // An oversized range never becomes an allocation.
        let error = bytes(&path, 0, MAX_READ_BYTES + 1).expect_err("above the ceiling");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("8 MiB"), "{error}");
        // The product's own scans may ask for the same size.
        assert!(window(&path, 0, MAX_READ_BYTES + 1).is_ok());
    }

    #[test]
    fn a_tail_of_an_unbounded_file_is_the_last_window() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = crate::trace::path(tmp.path());
        let window = 512_u64;
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        // Two windows of lines: the tail must stop at the second window's start.
        let line = "x".repeat(31) + "\n";
        for _ in 0..(window * 2 / 32) {
            file.write_all(line.as_bytes()).unwrap();
        }
        drop(file);
        let last = tail_window(&path, usize::MAX, window).unwrap();
        assert_eq!(
            u64::try_from(last.len()).unwrap(),
            window,
            "a tail of the whole file is the last window, not the whole file"
        );
        assert!(last.ends_with(b"\n"), "the window ends where the file does");
    }
}
