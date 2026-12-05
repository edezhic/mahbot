//! Reading `trace.log`: finding event boundaries without loading the file.
//!
//! The durable shape is the header's `lines=<n>`: an event is the header line and exactly that
//! many continuation lines. A reader therefore never guesses where a block ends. A continuation
//! line that begins with a backslash is escaped (the writer prefixes one backslash to a line that
//! begins with a backslash or with the tag), so forwarded output that looks like a header stays
//! part of its event. Any other header line where a continuation was expected means the block was
//! cut short and a later event follows: it is reported as [`Piece::Unreadable`] and stepped over. A
//! final block cut short by a full disk is [`Piece::Tail`] and is left for the next pass.
//!
//! Everything here streams: one line is held at a time, and what a read returns is bounded by its
//! window, whatever the file's size.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read as _, Seek as _, SeekFrom};
use std::path::Path;

use super::{HEADER_PREFIX, unescape_field};

/// A header line longer than this is not a header.
const MAX_HEADER_LINE: usize = 8 * 1024;

/// A continuation line longer than this is kept only up to the cap (the rest is skipped).
const MAX_BODY_LINE: usize = 256 * 1024;

/// An event declaring more lines than this is treated as unreadable rather than trusted.
const MAX_DECLARED_LINES: usize = 1_000_000;

/// How much of a body is kept for a delivered row.
const MAX_BODY_KEPT: usize = 64 * 1024;

/// A parsed header.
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

/// One piece of the file, as the reader finds it.
#[derive(Debug)]
pub(crate) enum Piece {
    /// A complete event: its header, its body and the byte just past it.
    Event {
        header: Header,
        body: String,
        end: u64,
    },
    /// A line or a block that is not a readable event. `next` is where the reader continued.
    Unreadable { start: u64, next: u64 },
    /// The last block in the file is incomplete. The caller leaves its position where it was.
    Tail,
}

/// The byte range a command-line read asks for.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Range {
    /// The last `lines` lines.
    Tail(usize),
    /// `length` bytes from `offset`.
    Bytes { offset: u64, length: u64 },
}

/// A streaming reader over one file from one position.
pub(crate) struct Reader {
    file: BufReader<std::fs::File>,
    offset: u64,
    finished: bool,
    /// A header line read as the last line of a torn block, handed back as the next piece's start.
    pushed: Option<(Vec<u8>, u64)>,
}

impl Reader {
    /// Open `path` at `position`. A position past the end means the file was rotated or truncated
    /// outside the product: reading starts again from the beginning. A test opens by path; the
    /// product hands over a file it has already read the head from ([`Self::with_file`]).
    #[cfg(test)]
    pub(crate) fn open(path: &Path, position: u64) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let length = file.metadata()?.len();
        Self::with_file(file, position, length)
    }

    /// Read a file the caller already opened and measured: a delivery tick checks the file's head
    /// and then reads it, and one open and one stat serve both.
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

    /// The next complete piece, or `None` when nothing complete remains.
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
        let mut kept = 0;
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
            // A continuation line that begins with a backslash is escaped: strip the one the writer
            // added and keep the rest as the body line, so forwarded output that looks like a
            // header stays part of this event.
            let mut text = line.text;
            if let Some(rest) = text.strip_prefix(b"\\") {
                text = rest.to_vec();
            } else if text.starts_with(HEADER_PREFIX.as_bytes()) && parse_header(&text).is_some() {
                // A complete event header where a continuation line was expected means the block
                // was cut short and a later event follows: the torn block is unreadable, and the
                // header is handed back rather than swallowed as a body line.
                self.pushed = Some((text, line_start));
                return Ok(Some(Piece::Unreadable {
                    start,
                    next: line_start,
                }));
            }
            if kept < MAX_BODY_KEPT {
                let room = MAX_BODY_KEPT - kept;
                let text = String::from_utf8_lossy(&text);
                let taken: String = text.chars().take(room).collect();
                kept += taken.len();
                if !body.is_empty() {
                    body.push('\n');
                }
                body.push_str(&taken);
            }
        }
        Ok(Some(Piece::Event {
            header,
            body,
            end: self.offset,
        }))
    }

    /// Read one line, keeping at most `cap` bytes. `None` at end of file with nothing read.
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

/// Read one line into `line`, keeping at most `cap` bytes of it, and say whether a newline ended it
/// and how many bytes were consumed. `None` at the end of the input with nothing read: the one
/// framing loop both this reader and the old-panic-file import use.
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

/// The most one command-line read returns, in mebibytes: the file is unbounded by design, so a read
/// names the part it wants — a tail is the last window of this size, and a longer byte range is
/// refused rather than served. Spelled once, in the unit the owner's documentation uses, and the
/// command's own help reads it from here.
pub(crate) const MAX_READ_MIB: u64 = 8;

/// [`MAX_READ_MIB`] in bytes.
const MAX_READ_BYTES: u64 = MAX_READ_MIB << 20;

/// The last `lines` lines of `path`, read backwards so a bounded tail never reads the file from its
/// start. A tail is at most [`MAX_READ_BYTES`]: a file that fits the window and has fewer lines than
/// asked for is returned whole, and a larger one returns the window, so asking for more lines than
/// the window holds still never loads the file whole.
pub(crate) fn tail(path: &Path, lines: usize) -> std::io::Result<Vec<u8>> {
    tail_window(path, lines, MAX_READ_BYTES)
}

/// [`tail`] with the window named: a tail is at most `window` bytes, read backwards from the end.
fn tail_window(path: &Path, lines: usize, window: u64) -> std::io::Result<Vec<u8>> {
    let mut file = std::fs::File::open(path)?;
    let length = file.metadata()?.len();
    if lines == 0 || length == 0 {
        return Ok(Vec::new());
    }
    // The scan stops here: nothing before it can be part of a tail this command returns.
    let floor = length.saturating_sub(window);
    let mut cut = floor;
    let mut seen = 0_usize;
    let mut end = length;
    // A file that ends with a newline has its final line already terminated: that newline is not
    // a boundary between two lines.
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
    // Bounded by the window, not by the file: the service may be appending while this reads.
    file.take(window).read_to_end(&mut out)?;
    Ok(out)
}

/// `length` bytes from `offset`, at most [`MAX_READ_MIB`] MiB: a range larger than that is refused
/// rather than turned into an allocation the size of the file. This ceiling is the command's, and
/// [`window`] is what the product's own scans use so that no internal window can ever meet it.
pub(crate) fn bytes(path: &Path, offset: u64, length: u64) -> std::io::Result<Vec<u8>> {
    if length > MAX_READ_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("a byte range is at most {MAX_READ_MIB} MiB"),
        ));
    }
    window(path, offset, length)
}

/// `length` bytes from `offset`, bounded only by the caller: the product's own scans name their own
/// window and are not a command-line range, so no ceiling of the command's can refuse them.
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

    #[test]
    fn a_block_cut_short_at_the_end_is_a_tail_not_an_event() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        // A header promising two lines but only one arriving.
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
    fn a_line_that_is_not_a_header_is_stepped_over() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        file.write_all(b"garbage from an older format\n").unwrap();
        file.write_all(&Event::new("marker").body("after").render())
            .unwrap();
        drop(file);
        let mut reader = Reader::open(&path, 0).unwrap();
        let mut unreadable = 0;
        let mut after = 0;
        while let Some(piece) = reader.next_piece().unwrap() {
            match piece {
                Piece::Unreadable { .. } => unreadable += 1,
                Piece::Event { header, .. } if header.kind == "marker" => after += 1,
                _ => {}
            }
        }
        assert_eq!(unreadable, 1);
        assert_eq!(after, 1, "delivery continues past the unreadable line");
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
    fn a_position_past_the_end_restarts_from_the_beginning() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        let mut reader = Reader::open(&path, u64::MAX).unwrap();
        assert!(matches!(
            reader.next_piece().unwrap(),
            Some(Piece::Event { .. })
        ));
    }

    #[test]
    fn the_tail_holds_the_last_lines_whatever_the_file_size() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = crate::trace::path(tmp.path());
        let mut file = std::fs::File::create(&path).unwrap();
        for index in 0..10_000 {
            writeln!(file, "line {index}").unwrap();
        }
        drop(file);
        let last = tail(&path, 3).unwrap();
        assert_eq!(
            String::from_utf8(last).unwrap(),
            "line 9997\nline 9998\nline 9999\n"
        );
        let all = tail(&path, 100_000).unwrap();
        assert!(all.starts_with(b"line 0\n"));
    }

    #[test]
    fn a_byte_range_is_exact() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        let all = std::fs::read(&path).unwrap();
        let part = bytes(&path, 2, 5).unwrap();
        assert_eq!(part, all[2..7]);
    }

    #[test]
    fn a_range_above_the_ceiling_is_refused() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = write(tmp.path());
        // The one rule, and the one wording the command line prints: a range above the ceiling
        // never becomes an allocation the file's size.
        let error = bytes(&path, 0, MAX_READ_BYTES + 1).expect_err("above the ceiling");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("8 MiB"), "{error}");
        // The product's own scans are not a command-line range: the same size is theirs to ask for.
        assert!(window(&path, 0, MAX_READ_BYTES + 1).is_ok());
    }

    #[test]
    fn a_tail_of_an_unbounded_file_is_the_last_window() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = crate::trace::path(tmp.path());
        let window = 512_u64;
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        // Two windows' worth of lines, so the tail has to stop at the second one's start.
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
