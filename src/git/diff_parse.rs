//! Git diff parsing — unified diff output into structured data, with untracked content assembled
//! into synthetic entries. The subprocess wrappers live in [`crate::git::commands`].

use tracing::warn;

use crate::util::unquote_c_style;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffFileStatus {
    Modified,
    Added,
    Deleted,
    Renamed,
    Untracked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffContent {
    Parseable,
    Binary,
    TooLarge(u64),
}

#[derive(Debug, Clone)]
pub struct DiffFile {
    pub path: String,
    pub old_path: Option<String>,
    pub hunks: Vec<DiffHunk>,
    pub status: DiffFileStatus,
    pub content: DiffContent,
}

impl DiffFile {
    /// A new [`DiffFile`]; defaults `old_path: None` and `content: Parseable`.
    #[must_use]
    pub fn new(path: String, hunks: Vec<DiffHunk>, status: DiffFileStatus) -> Self {
        Self {
            path,
            old_path: None,
            hunks,
            status,
            content: DiffContent::Parseable,
        }
    }

    #[must_use]
    pub const fn placeholder(path: String, content: DiffContent) -> Self {
        Self {
            path,
            old_path: None,
            hunks: Vec::new(),
            status: DiffFileStatus::Untracked,
            content,
        }
    }
    #[must_use]
    pub(crate) fn has_parseable_content(&self) -> bool {
        matches!(self.content, DiffContent::Parseable)
    }
}

#[derive(Debug, Clone)]
pub struct DiffHunk {
    /// The hunk header line, e.g. "@@ -10,7 +10,9 @@ fn main() {
    pub header: String,
    pub lines: Vec<DiffLine>,
}

#[derive(Debug, Clone)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub old_line_number: Option<usize>,
    pub new_line_number: Option<usize>,
    /// The code content (without the leading +/-/space prefix).
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffLineKind {
    Added,
    Removed,
    Context,
}

impl DiffLineKind {
    /// The leading character used in unified diff format: '+', '-', or ' '.
    #[must_use]
    pub const fn prefix(self) -> char {
        match self {
            Self::Added => '+',
            Self::Removed => '-',
            Self::Context => ' ',
        }
    }
}

#[derive(Default)]
struct DiffParser {
    files: Vec<DiffFile>,
    current_file: Option<DiffFile>,
    current_hunk: Option<DiffHunk>,
    old_counter: usize,
    new_counter: usize,
}

impl DiffParser {
    fn flush_hunk(&mut self) {
        if let Some(hunk) = self.current_hunk.take()
            && let Some(f) = &mut self.current_file
        {
            f.hunks.push(hunk);
        }
    }

    fn flush(&mut self) {
        self.flush_hunk();
        if let Some(file) = self.current_file.take() {
            self.files.push(file);
        }
    }

    /// `diff --git`: flush the previous file, reset counters, create a new entry.
    fn handle_diff_git_header(&mut self, line: &str) {
        self.flush();
        self.old_counter = 0;
        self.new_counter = 0;

        if let Some(path) = parse_diff_git_line(line) {
            self.current_file = Some(DiffFile::new(path, Vec::new(), DiffFileStatus::Modified));
        }
    }

    /// `rename from`: set `Renamed`; a malformed C-style escape leaves it `Modified`.
    fn handle_rename_from(&mut self, raw: &str) {
        let Some(f) = self.current_file.as_mut() else {
            return;
        };
        let Some(old_path) = unquote_c_style(raw) else {
            warn!(
                raw = %raw,
                "rename from: malformed C-style escape, dropping rename info"
            );
            return;
        };
        f.status = DiffFileStatus::Renamed;
        f.old_path = Some(old_path);
    }

    /// `@@ -old,count +new,count @@`: flush the previous hunk and start one with fresh counters.
    fn handle_hunk_header(&mut self, line: &str) {
        self.flush_hunk();
        let (old_start, new_start) = parse_hunk_header(line);
        self.old_counter = old_start;
        self.new_counter = new_start;
        self.current_hunk = Some(DiffHunk {
            header: line.to_string(),
            lines: Vec::new(),
        });
    }

    /// Classify as Added/Removed/Context and track line numbers.
    fn handle_diff_content_line(&mut self, line: &str) {
        let Some(hunk) = self.current_hunk.as_mut() else {
            return;
        };

        let line_kind = match line.as_bytes().first() {
            Some(b'+') => DiffLineKind::Added,
            Some(b'-') => DiffLineKind::Removed,
            Some(b' ') => DiffLineKind::Context,
            _ => return,
        };

        let content = line[1..].trim_end_matches('\r');
        let (old_num, new_num) = match line_kind {
            DiffLineKind::Added => {
                let n = Some(self.new_counter);
                self.new_counter += 1;
                (None, n)
            }
            DiffLineKind::Removed => {
                let n = Some(self.old_counter);
                self.old_counter += 1;
                (n, None)
            }
            DiffLineKind::Context => {
                let o = Some(self.old_counter);
                let n = Some(self.new_counter);
                self.old_counter += 1;
                self.new_counter += 1;
                (o, n)
            }
        };

        hunk.lines.push(DiffLine {
            kind: line_kind,
            old_line_number: old_num,
            new_line_number: new_num,
            content: content.to_string(),
        });
    }

    fn process_line(&mut self, line: &str) {
        if line.starts_with("diff --git ") {
            self.handle_diff_git_header(line);
        } else if line.starts_with("index ")
            || line.starts_with("new file mode ")
            || line.starts_with("deleted file mode ")
            || line.starts_with("old mode ")
            || line.starts_with("new mode ")
            || line.starts_with("rename to ")
            || line.starts_with("\\ ")
        // e.g. "\ No newline at end of file"
        {
            // Safe to skip: `diff --git` captured the b-path and `rename from` set the status.
        } else if self.current_hunk.is_none()
            && (line.starts_with("--- ") || line.starts_with("+++ "))
        {
            if let Some(ref mut f) = self.current_file {
                if line.starts_with("--- /dev/null") {
                    f.status = DiffFileStatus::Added;
                } else if line.starts_with("+++ /dev/null") {
                    f.status = DiffFileStatus::Deleted;
                }
            }
        } else if let Some(raw) = line.strip_prefix("rename from ") {
            self.handle_rename_from(raw);
        } else if line.starts_with("Binary files ") {
            if let Some(ref mut f) = self.current_file {
                f.content = DiffContent::Binary;
            }
        } else if line.starts_with("@@") {
            self.handle_hunk_header(line);
        } else {
            self.handle_diff_content_line(line);
        }
    }
}

/// Parse unified diff output (from `git diff HEAD` or `git show -m`).
///
/// Relies on every file section starting with `diff --git`, and on `current_hunk` being cleared
/// only by `diff --git` or `@@`: `--- `/`+++ ` lines are file headers only while no hunk is open,
/// so removed lines whose content starts with `-- ` and added lines starting with `++ ` stay
/// hunk content.
#[must_use]
pub fn parse_git_diff(diff_output: &str) -> Vec<DiffFile> {
    let mut parser = DiffParser::default();
    for line in diff_output.lines() {
        parser.process_line(line);
    }
    parser.flush();
    parser.files
}

/// A [`DiffFile`] for an untracked file (all lines added).
#[must_use]
pub fn make_untracked_diff_file(path: &str, content: &str) -> DiffFile {
    let lines: Vec<DiffLine> = content
        .lines()
        .enumerate()
        .map(|(idx, line)| DiffLine {
            kind: DiffLineKind::Added,
            old_line_number: None,
            new_line_number: Some(idx + 1),
            content: line.trim_end_matches('\r').to_string(),
        })
        .collect();

    let hunk = DiffHunk {
        header: format!("@@ -0,0 +1,{} @@ new file", lines.len()),
        lines,
    };

    DiffFile::new(path.to_string(), vec![hunk], DiffFileStatus::Untracked)
}

/// Parse the `b/` path from a `diff --git a/… b/…` line.
///
/// `core.quotepath` (on by default) C-quotes paths with trigger characters (`"`, `\`, control
/// chars, bytes ≥0x80); spaces do not. Either side may be quoted on its own, and a quoted side
/// carries the `b/` prefix INSIDE the quotes, so a naive `find(" b/")` fails.
///
/// `None` when the line is malformed, an escape is invalid, or the `b/` prefix is missing.
/// Deliberately not handled: `---`/`+++` (only `/dev/null` matters), `rename to` (the b-path is
/// authoritative), and combined diffs, which `git show -m` never produces.
fn parse_diff_git_line(line: &str) -> Option<String> {
    let rest = line.strip_prefix("diff --git ")?;
    let b_part = find_b_part(rest)?;
    extract_b_path(b_part)
}

/// Locate the b-part: splitting on the first space is unreliable, so search for ` b/` or ` "b/`.
fn find_b_part(rest: &str) -> Option<&str> {
    let bytes = rest.as_bytes();

    if bytes.first() == Some(&b'"') {
        // Quoted a-part: scan for the closing unescaped quote, then skip whitespace.
        let mut i: usize = 1;
        while i < bytes.len() {
            if bytes[i] == b'\\' {
                // Single-char or octal escapes: a 2-byte skip suffices, because the remaining
                // octal digits cannot match `\` or `"`.
                i += 2;
            } else if bytes[i] == b'"' {
                i += 1; // skip closing quote
                break;
            } else {
                i += 1;
            }
        }
        while i < bytes.len() && bytes[i] == b' ' {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        Some(&rest[i..])
    } else {
        // Unquoted a-part, whose path may hold spaces; try the quoted separator first.
        if let Some(idx) = rest.find(" \"b/") {
            Some(&rest[idx + 1..])
        } else {
            rest.find(" b/").map(|idx| &rest[idx + 1..])
        }
    }
}

/// Extract the unescaped path from the b-part token.
fn extract_b_path(b_part: &str) -> Option<String> {
    let path = unquote_c_style(b_part)?;
    Some(path.strip_prefix("b/")?.to_string())
}

/// Parse a range token like `-10,7` or `+10` from a hunk header; `None` when malformed.
fn parse_range_token(part: &str, prefix: char) -> Option<usize> {
    let remainder = part.strip_prefix(prefix)?;
    remainder.split(',').next()?.parse::<usize>().ok()
}

/// `@@ -old_start,old_count +new_start,new_count @@ [context]`, as `(old_start, new_start)`,
/// defaulting to `1` for malformed or missing ranges. Trailing context — a Rust `->`, an `a + b` —
/// follows the closing `@@`, where the parser stops.
fn parse_hunk_header(header: &str) -> (usize, usize) {
    let after_open = header.trim_start_matches('@');

    let mut old_start = 1;
    let mut new_start = 1;

    for part in after_open.split_whitespace() {
        // Stop at the closing `@@`: remaining tokens are context.
        if part.starts_with('@') {
            break;
        }

        if let Some(n) = parse_range_token(part, '-') {
            old_start = n;
        } else if let Some(n) = parse_range_token(part, '+') {
            new_start = n;
        }
    }

    (old_start, new_start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_diff_git_line() {
        let cases: &[(&str, Option<&str>)] = &[
            (
                "diff --git a/src/main.rs b/src/main.rs",
                Some("src/main.rs"),
            ),
            (
                r#"diff --git "a/file\"name.rs" "b/file\"name.rs""#,
                Some("file\"name.rs"),
            ),
            (
                r#"diff --git "a/path\\with\\backslash.rs" "b/path\\with\\backslash.rs""#,
                Some("path\\with\\backslash.rs"),
            ),
            (
                r#"diff --git "a/file\tname.rs" "b/file\tname.rs""#,
                Some("file\tname.rs"),
            ),
            (
                r#"diff --git "a/file\t\"quote\"\\n.rs" "b/file\t\"quote\"\\n.rs""#,
                Some("file\t\"quote\"\\n.rs"),
            ),
            (
                r#"diff --git "a/file\"x.rs" b/normal.rs"#,
                Some("normal.rs"),
            ),
            (
                r#"diff --git a/normal.rs "b/file\"x.rs""#,
                Some("file\"x.rs"),
            ),
            // Multi-byte octal escape (`\377`): the 2-byte skip handles a 4-byte one.
            (
                r#"diff --git "a/file\377name.rs" "b/file\377name.rs""#,
                Some("file\u{FFFD}name.rs"), // 0xFF → replacement character
            ),
        ];
        for (i, (input, expected)) in cases.iter().enumerate() {
            let result = parse_diff_git_line(input);
            assert_eq!(
                result.as_deref(),
                *expected,
                "case {i}: parse_diff_git_line({input:?})"
            );
        }
    }

    #[test]
    fn test_rename_from_cases() {
        // Cases: (name, diff, expected_old_path, expected_path).
        let cases: &[(&str, &str, Option<&str>, &str)] = &[
            (
                "unquoted",
                r"diff --git a/old.rs b/new.rs
similarity index 100%
rename from old.rs
rename to new.rs
",
                Some("old.rs"),
                "new.rs",
            ),
            (
                "quoted_with_escapes",
                r#"diff --git "a/old\"name.rs" "b/new\"name.rs"
similarity index 100%
rename from "old\"name.rs"
rename to "new\"name.rs"
"#,
                Some("old\"name.rs"),
                "new\"name.rs",
            ),
            (
                "quoted_tab_in_name",
                r#"diff --git "a/old\tname.rs" "b/new\tname.rs"
similarity index 100%
rename from "old\tname.rs"
rename to "new\tname.rs"
"#,
                Some("old\tname.rs"),
                "new\tname.rs",
            ),
            (
                "no_trigger_chars",
                r"diff --git a/old name.rs b/new name.rs
similarity index 100%
rename from old name.rs
rename to new name.rs
",
                Some("old name.rs"),
                "new name.rs",
            ),
        ];
        for (i, (name, diff, expected_old_path, expected_path)) in cases.iter().enumerate() {
            let output = parse_git_diff(diff);
            assert_eq!(output.len(), 1, "case {i} ({name})");
            assert_eq!(
                output[0].status,
                DiffFileStatus::Renamed,
                "case {i} ({name})"
            );
            assert_eq!(
                output[0].old_path.as_deref(),
                *expected_old_path,
                "case {i} ({name}): old_path mismatch"
            );
            assert_eq!(
                output[0].path, *expected_path,
                "case {i} ({name}): path mismatch"
            );
        }
    }

    #[test]
    fn test_rename_from_malformed_c_style_escape() {
        // A malformed escape makes `unquote_c_style` return None, so the status stays `Modified`.
        let diff = r#"diff --git "a/old.rs" "b/new.rs"
similarity index 100%
rename from "old\xname.rs"
rename to "new.rs"
"#;
        let output = parse_git_diff(diff);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].status, DiffFileStatus::Modified);
        assert_eq!(output[0].old_path, None);
        assert_eq!(output[0].path, "new.rs");
    }

    #[test]
    fn test_no_newline_annotation_skipped_and_counters_correct() {
        // A `\ No newline at end of file` annotation must NOT increment line counters.
        let diff = r"diff --git a/foo.rs b/foo.rs
index abc123..def456 100644
--- a/foo.rs
+++ b/foo.rs
@@ -1,3 +1,3 @@
 line1
 line2
 line3
\ No newline at end of file
@@ -10,2 +10,2 @@
 other1
 other2
";
        let output = parse_git_diff(diff);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].hunks.len(), 2);
        // First hunk: 3 context lines, no annotation line counted.
        assert_eq!(output[0].hunks[0].lines.len(), 3);
        assert_eq!(output[0].hunks[0].lines[0].old_line_number, Some(1));
        assert_eq!(output[0].hunks[0].lines[2].old_line_number, Some(3));
        // Second hunk: line numbers must pick up at 10, not 11.
        assert_eq!(output[0].hunks[1].lines.len(), 2);
        assert_eq!(output[0].hunks[1].lines[0].old_line_number, Some(10));
        assert_eq!(output[0].hunks[1].lines[1].old_line_number, Some(11));
    }

    #[test]
    fn test_hunk_content_lines_starting_with_triple_dash_or_plus() {
        let diff = r"diff --git a/foo.rs b/foo.rs
--- a/foo.rs
+++ b/foo.rs
@@ -1,4 +1,4 @@
 keep
--- comment
+++ flag
 keep2
";
        let output = parse_git_diff(diff);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].status, DiffFileStatus::Modified);
        let lines = &output[0].hunks[0].lines;
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].kind, DiffLineKind::Context);
        assert_eq!(lines[0].old_line_number, Some(1));
        assert_eq!(lines[0].new_line_number, Some(1));
        assert_eq!(lines[1].kind, DiffLineKind::Removed);
        assert_eq!(lines[1].content, "-- comment");
        assert_eq!(lines[1].old_line_number, Some(2));
        assert_eq!(lines[1].new_line_number, None);
        assert_eq!(lines[2].kind, DiffLineKind::Added);
        assert_eq!(lines[2].content, "++ flag");
        assert_eq!(lines[2].old_line_number, None);
        assert_eq!(lines[2].new_line_number, Some(2));
        assert_eq!(lines[3].kind, DiffLineKind::Context);
        assert_eq!(lines[3].old_line_number, Some(3));
        assert_eq!(lines[3].new_line_number, Some(3));
    }

    #[test]
    fn test_removed_dev_null_content_line_stays_modified() {
        let diff = r"diff --git a/foo.rs b/foo.rs
--- a/foo.rs
+++ b/foo.rs
@@ -1,3 +1,2 @@
 keep
--- /dev/null
 keep2
";
        let output = parse_git_diff(diff);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].status, DiffFileStatus::Modified);
        let lines = &output[0].hunks[0].lines;
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[1].kind, DiffLineKind::Removed);
        assert_eq!(lines[1].content, "-- /dev/null");
        assert_eq!(lines[1].old_line_number, Some(2));
        assert_eq!(lines[2].old_line_number, Some(3));
        assert_eq!(lines[2].new_line_number, Some(2));
    }

    #[test]
    fn test_headers_after_hunk_still_set_added_and_deleted() {
        let diff = r"diff --git a/gone.rs b/gone.rs
--- a/gone.rs
+++ b/gone.rs
@@ -1 +1 @@
-old
+new
diff --git a/added.rs b/added.rs
--- /dev/null
+++ b/added.rs
@@ -0,0 +1 @@
+hello
diff --git a/deleted.rs b/deleted.rs
--- a/deleted.rs
+++ /dev/null
@@ -1 +0,0 @@
-bye
";
        let output = parse_git_diff(diff);
        assert_eq!(output.len(), 3);
        assert_eq!(output[0].status, DiffFileStatus::Modified);
        assert_eq!(output[1].status, DiffFileStatus::Added);
        assert_eq!(output[1].path, "added.rs");
        assert_eq!(output[1].hunks[0].lines[0].new_line_number, Some(1));
        assert_eq!(output[2].status, DiffFileStatus::Deleted);
        assert_eq!(output[2].path, "deleted.rs");
        assert_eq!(output[2].hunks[0].lines[0].old_line_number, Some(1));
    }
}
