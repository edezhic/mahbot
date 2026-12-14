//! The `edit` tool: replaces a string in an existing file, or creates one when no `old_string`
//! anchor is given, within the caller's path access.

use super::path::PathAccess;
use crate::{Tool, Workspace};
use anyhow::Result;
use async_trait::async_trait;
use serde_json::json;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

/// Edit a file by replacing a string match with new content.
///
/// Write mode (`old_string` omitted or empty) creates the file with `new_string` and refuses to
/// overwrite. Edit mode replaces `old_string` in an existing file: `\r\n` and `\n` are
/// interchangeable when matching, and the written text takes the ending of the file around the
/// match, so an edit introduces none the file did not have. Matching is semi-insensitive to
/// whitespace outside string literals for code files (.rs, .js, .ts, .c, .go, …). `old_string` must
/// match exactly once unless `multiple` is set; an empty `new_string` deletes.
///
/// Where the write may land is `access`, fixed with the role's toolset: a pipeline role and a guest
/// Assistant write inside their workspace, the admin Assistant anywhere the shell could.
pub struct EditTool {
    access: PathAccess,
}

impl EditTool {
    #[must_use]
    pub(crate) const fn new(access: PathAccess) -> Self {
        Self { access }
    }

    #[must_use]
    pub fn confined() -> Self {
        Self::new(PathAccess::Workspace)
    }
}

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "edit"
    }

    /// The shared prompt skeleton with this write's path policy in, so the two cannot drift.
    fn description(&self) -> String {
        let path_policy = crate::prompt::load_prompt(match self.access {
            PathAccess::Unrestricted => "tool/edit_paths_admin.md",
            PathAccess::Workspace | PathAccess::Allowlisted => "tool/edit_paths_workspace.md",
        });
        crate::tools::tool_reference::standing(
            self.name(),
            &crate::prompt::substitute(
                &crate::prompt::load_prompt("tool/edit.md"),
                &[("{{path_policy}}", &path_policy)],
            ),
        )
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &json!({
                "path": {
                    "type": "string",
                    "description": "Path to the file."
                },
                "old_string": {
                    "type": "string",
                    "description": "Omit or leave empty to create; otherwise the text to replace."
                },
                "new_string": {
                    "type": "string",
                    "description": "Content when creating, or the replacement text (empty deletes)."
                },
                "multiple": {
                    "type": "boolean",
                    "description": "Replace every occurrence of `old_string` (default: false).",
                    "default": false
                }
            }),
            &["path", "new_string"],
        )
    }

    async fn execute(&self, ws: &Workspace, args: serde_json::Value) -> Result<String> {
        let path = super::get_str(&args, "path")?.to_string();
        let new_string = super::get_str(&args, "new_string")?;
        let old_string = super::get_opt_str(&args, "old_string");

        match old_string {
            None | Some("") => self.execute_write(ws, &path, new_string).await,
            Some(old) => {
                let multiple = super::get_bool(&args, "multiple", false)?;
                self.execute_edit(ws, &path, old, new_string, multiple)
                    .await
            }
        }
    }
}

/// Build the canonical `not-found` tool error for a failed `old_string` match; `detail` carries the
/// optional variant clause.
fn not_found_error(path: &str, detail: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "not-found: cannot edit {path}: old_string not found in file{detail} \
         — hint: re-read the file and copy old_string exactly from its current contents"
    )
}

impl EditTool {
    async fn execute_write(&self, ws: &Workspace, path: &str, new_string: &str) -> Result<String> {
        let resolved_target =
            super::path::resolve_write_target(ws.as_path(), path, true, self.access).await?;

        if tokio::fs::try_exists(&resolved_target)
            .await
            .map_err(|e| anyhow::anyhow!("Cannot verify whether {path} exists: {e}"))?
        {
            anyhow::bail!(
                "File already exists: {path}. Use `old_string` to edit it instead of overwriting."
            );
        }

        tokio::fs::write(&resolved_target, new_string)
            .await
            .map_err(|e| anyhow::anyhow!("io: cannot write {path}: failed to write file: {e} — hint: check that the parent directory exists and is writable"))?;
        update_search_index_after_write(ws, &resolved_target);
        Ok(format!("Written {} bytes to {path}", new_string.len()))
    }

    async fn execute_edit(
        &self,
        ws: &Workspace,
        path: &str,
        old_string: &str,
        new_string: &str,
        multiple: bool,
    ) -> Result<String> {
        // No-op guard: reject edits where old and new are identical, by raw bytes, before touching
        // the file. A whitespace-normalization edit whose bytes do differ is wrongly rejected here,
        // but letting literal no-ops pass as "replaced 1 occurrence" is worse. An edit that only
        // turns out to be a no-op once a match is found is caught below, after the splice.
        if old_string == new_string {
            anyhow::bail!("old_string equals new_string — no change needed");
        }

        let resolved_target =
            super::path::resolve_write_target(ws.as_path(), path, false, self.access).await?;

        let use_ws_matching = is_ws_insensitive_extension(path);

        match tokio::fs::metadata(&resolved_target).await {
            Ok(meta) => {
                super::check_size_within(&meta, super::MAX_FILE_SIZE_BYTES, "File too large")?;
            }
            Err(e) => anyhow::bail!("Cannot access file {path}: {e}"),
        }

        let content = match tokio::fs::read_to_string(&resolved_target).await {
            Ok(c) => c,
            Err(e) => {
                anyhow::bail!(
                    "io: cannot edit {path}: failed to read file: {e} — hint: verify the file exists and contains valid UTF-8 text"
                );
            }
        };

        let plan = plan_edits(
            path,
            &content,
            old_string,
            new_string,
            multiple,
            use_ws_matching,
        )?;
        let edits = &plan.edits;

        let mut new_content = String::with_capacity(content.len());
        let mut cursor = 0;
        for edit in edits {
            new_content.push_str(&content[cursor..edit.span.start]);
            new_content.push_str(&edit.replacement);
            cursor = edit.span.end;
        }
        new_content.push_str(&content[cursor..]);

        if new_content == content && !plan.whitespace_fallback {
            anyhow::bail!(
                "old_string equals new_string once line endings are accounted for — no change needed"
            );
        }

        tokio::fs::write(&resolved_target, &new_content)
            .await
            .map_err(|e| anyhow::anyhow!("io: cannot edit {path}: failed to write file: {e} — hint: check disk space and file permissions"))?;
        update_search_index_after_write(ws, &resolved_target);
        Ok(format!(
            "Edited {path}: replaced {} occurrence{} ({} bytes)",
            edits.len(),
            if edits.len() == 1 { "" } else { "s" },
            new_content.len()
        ))
    }
}

/// One planned replacement: the byte span of a match in the raw content, and the text to write
/// there, its endings already adapted to the file.
struct Edit {
    span: std::ops::Range<usize>,
    replacement: String,
}

impl Edit {
    /// Plan a replacement of `span` by `new_string`: the text takes the ending of the line the span
    /// starts on, else the file's prevailing ending, else the one it was spelled with.
    fn new(
        content: &str,
        span: std::ops::Range<usize>,
        new_string: &str,
        prevailing: Option<LineEnding>,
    ) -> Self {
        let replacement = match local_ending(content, span.start).or(prevailing) {
            Some(ending) => {
                let adapted = ending.apply(new_string);
                // A lone `\r` — content, not an ending — can sit right before the span, the real
                // endings kept whole by `resolve`. It already supplies the carriage return of the
                // break the written text opens with, so that break must not bring its own.
                if adapted.starts_with("\r\n") && content[..span.start].ends_with('\r') {
                    adapted[1..].to_string()
                } else {
                    adapted
                }
            }
            None => new_string.to_string(),
        };
        Self { span, replacement }
    }
}

struct Plan {
    edits: Vec<Edit>,
    /// Set when the match came from the whitespace-tolerant fallback: its span can over-extend and
    /// already hold the written text, so an identical splice there is not a line-ending no-op.
    whitespace_fallback: bool,
}

/// Plan the replacements for an edit: an exact match, then one differing in line endings only (for
/// every file type), then the whitespace-tolerant fallback, restricted to the code types that have
/// it and to single mode. `multiple` replaces every match; otherwise a count other than one is an
/// error — not found, or ambiguous.
fn plan_edits(
    path: &str,
    content: &str,
    old_string: &str,
    new_string: &str,
    multiple: bool,
    use_ws_matching: bool,
) -> Result<Plan> {
    let exact = exact_spans(content, old_string);
    if !exact.is_empty() {
        return Ok(Plan {
            edits: resolve(exact, content, new_string, multiple)?,
            whitespace_fallback: false,
        });
    }

    let by_ending = line_ending_spans(content, old_string);
    if !by_ending.is_empty() {
        return Ok(Plan {
            edits: resolve(by_ending, content, new_string, multiple)?,
            whitespace_fallback: false,
        });
    }

    if !multiple && use_ws_matching {
        return match find_ws_insensitive(content, old_string)? {
            Some(span) => Ok(Plan {
                edits: resolve(vec![span], content, new_string, multiple)?,
                whitespace_fallback: true,
            }),
            None => Err(not_found_error(
                path,
                " (whitespace-insensitive matching tried)",
            )),
        };
    }

    if multiple {
        if use_ws_matching && find_ws_insensitive(content, old_string).is_ok_and(|s| s.is_some()) {
            return Err(not_found_error(
                path,
                " (whitespace differs; try without multiple=true)",
            ));
        }
        return Err(not_found_error(path, " (multiple=true mode)"));
    }
    Err(not_found_error(
        path,
        " (exact match required apart from line endings)",
    ))
}

fn resolve(
    spans: Vec<std::ops::Range<usize>>,
    content: &str,
    new_string: &str,
    multiple: bool,
) -> Result<Vec<Edit>> {
    let spans = if multiple {
        spans
    } else {
        match spans.as_slice() {
            [span] => vec![span.clone()],
            spans => anyhow::bail!(
                "old_string matches {} times; must match exactly once (or pass multiple=true to replace all)",
                spans.len()
            ),
        }
    };

    // A span starting on the `\n` of a `\r\n` covers the break the caller's text spells, so the
    // pair's `\r` belongs to it too; widening the start over it keeps the pair from splitting into
    // a stray carriage return. The previous span's end bounds the widening.
    let mut previous_end = 0;
    let spans: Vec<_> = spans
        .into_iter()
        .map(|span| {
            let widened = span.start > previous_end
                && content[..span.start].ends_with('\r')
                && content[span.start..].starts_with('\n');
            previous_end = span.end;
            let start = if widened { span.start - 1 } else { span.start };
            start..span.end
        })
        .collect();

    let prevailing = prevailing_ending(content);
    Ok(spans
        .into_iter()
        .map(|span| Edit::new(content, span, new_string, prevailing))
        .collect())
}

fn exact_spans(content: &str, old_string: &str) -> Vec<std::ops::Range<usize>> {
    content
        .match_indices(old_string)
        .map(|(start, matched)| start..start + matched.len())
        .collect()
}

/// Byte spans of `old_string` when line endings are its only difference: both sides are reduced to
/// `\n` first, so an anchor that omits the carriage returns matches the file's `\r\n` bytes and one
/// spelled with them matches content that has none. A lone `\r` is content on both sides. Matches
/// do not overlap, as in an exact search.
fn line_ending_spans(content: &str, old_string: &str) -> Vec<std::ops::Range<usize>> {
    if !content.contains("\r\n") && !old_string.contains("\r\n") {
        return Vec::new();
    }
    let view = LfView::new(content);
    let needle = LfView::new(old_string).text;
    view.text
        .match_indices(&needle)
        .map(|(start, matched)| view.raw_span(start, start + matched.len()))
        .collect()
}

#[derive(Clone, Copy, Debug)]
enum LineEnding {
    Lf,
    CrLf,
}

impl LineEnding {
    fn apply(self, text: &str) -> String {
        let lf_only = text.replace("\r\n", "\n");
        match self {
            Self::Lf => lf_only,
            Self::CrLf => lf_only.replace('\n', "\r\n"),
        }
    }
}

fn ending_of(content: &str, newline: usize) -> LineEnding {
    if newline > 0 && content.as_bytes()[newline - 1] == b'\r' {
        LineEnding::CrLf
    } else {
        LineEnding::Lf
    }
}

/// The ending of the line that `at` lies on: that of the file's first `\n` at or after `at`. `None`
/// over a final line the file left unterminated.
fn local_ending(content: &str, at: usize) -> Option<LineEnding> {
    content[at..]
        .find('\n')
        .map(|offset| ending_of(content, at + offset))
}

/// The ending most of the file's lines use; a tie goes to the first one seen.
fn prevailing_ending(content: &str) -> Option<LineEnding> {
    let bytes = content.as_bytes();
    let (mut crlf, mut lf) = (0usize, 0usize);
    let mut first = None;
    for (i, byte) in bytes.iter().enumerate() {
        if *byte != b'\n' {
            continue;
        }
        let ending = ending_of(content, i);
        first.get_or_insert(ending);
        match ending {
            LineEnding::CrLf => crlf += 1,
            LineEnding::Lf => lf += 1,
        }
    }
    match crlf.cmp(&lf) {
        std::cmp::Ordering::Greater => Some(LineEnding::CrLf),
        std::cmp::Ordering::Less => Some(LineEnding::Lf),
        std::cmp::Ordering::Equal => first,
    }
}

/// The content with `\r\n` reduced to `\n` (a lone `\r` survives), plus the offsets where the
/// carriage returns sat, so a match maps back onto the raw content.
struct LfView {
    text: String,
    removed_cr: Vec<usize>,
}

impl LfView {
    fn new(content: &str) -> Self {
        let mut text = String::with_capacity(content.len());
        let mut removed_cr = Vec::new();
        let mut chars = content.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                removed_cr.push(text.len());
                continue;
            }
            text.push(ch);
        }
        Self { text, removed_cr }
    }

    /// The raw span of a match at `[start, end)` in [`LfView::text`]: one starting at, or covering,
    /// the `\n` of a `\r\n` maps onto the whole ending, so a replacement never splits a pair.
    fn raw_span(&self, start: usize, end: usize) -> std::ops::Range<usize> {
        let removed_before = |at: usize| self.removed_cr.partition_point(|&cr| cr < at);
        start + removed_before(start)..end + removed_before(end)
    }
}

/// Synchronously update the search engine's file index after a write, mirroring the background
/// watcher without its latency (fsevents/inotify may take hundreds of milliseconds), so an agent
/// that searches right after an edit does not read stale results. A workspace with no initialised
/// search engine, or an index at capacity, is logged and not failed: the watcher's full rescan
/// follows.
fn update_search_index_after_write(ws: &Workspace, file_path: &std::path::Path) {
    // The index maps the workspace tree, so a write outside it — the admin Assistant's — cannot be
    // held. The edited path arrives with its parent canonicalized, so the root is compared in that
    // form: kept as configured (`/tmp/…` beside `/private/tmp/…`, the sandbox `HOME`) it would read
    // every in-workspace write as an outside one.
    let ws_root =
        std::fs::canonicalize(ws.as_path()).unwrap_or_else(|_| ws.as_path().to_path_buf());
    if !crate::util::is_within(file_path, &ws_root) {
        return;
    }
    let Some(entry) = crate::workspace_index::get_engine_by_name(&ws.name) else {
        return;
    };

    // parking_lot's RwLock is non-poisoning, so write() cannot fail. Held for microseconds; the
    // stat and binary-detection read inside are acceptable.
    if let Ok(mut guard) = entry.picker.write()
        && let Some(ref mut picker) = *guard
        && picker.handle_create_or_modify(file_path).is_none()
    {
        tracing::warn!(
            workspace = ws.name,
            path = %file_path.display(),
            "Search index capacity exhausted after file write — \
             background rescan needed"
        );
    }
}

const WS_INSENSITIVE_EXTENSIONS: &[&str] = &[
    "rs", "js", "jsx", "ts", "tsx", "c", "h", "cpp", "hpp", "cc", "cxx", "java", "kt", "kts", "go",
    "swift", "dart", "cs", "zig", "scala",
];

fn is_ws_insensitive_extension(path: &str) -> bool {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    WS_INSENSITIVE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

#[derive(Debug, Clone)]
struct Segment {
    norm_range: std::ops::Range<usize>,
    orig_range: std::ops::Range<usize>,
}

/// Collapse consecutive ASCII whitespace outside string literals to single spaces, returning the
/// normalized string and the segments mapping it back to the original.
fn normalize_ws(s: &str) -> (String, Vec<Segment>) {
    let mut normalized = String::new();
    let mut segments = Vec::new();
    let mut chars = s.char_indices().peekable();

    while let Some((i, ch)) = chars.next() {
        let norm_start = normalized.len();
        let orig_start = i;
        let mut orig_end = i;

        match ch {
            '"' | '\'' | '`' => {
                normalized.push(ch);
                while let Some((j, next_ch)) = chars.next() {
                    normalized.push(next_ch);
                    orig_end = j.saturating_add(next_ch.len_utf8());
                    if next_ch == '\\' {
                        if let Some((k, esc_ch)) = chars.next() {
                            normalized.push(esc_ch);
                            orig_end = k.saturating_add(esc_ch.len_utf8());
                        }
                    } else if next_ch == ch {
                        break;
                    }
                }
            }
            _ if ch.is_ascii_whitespace() => {
                orig_end = i.saturating_add(ch.len_utf8());
                normalized.push(' ');
                while let Some(&(j, next_ch)) = chars.peek() {
                    if next_ch.is_ascii_whitespace() {
                        chars.next();
                        orig_end = j.saturating_add(next_ch.len_utf8());
                    } else {
                        break;
                    }
                }
            }
            _ => {
                normalized.push(ch);
                orig_end = i.saturating_add(ch.len_utf8());
                while let Some(&(j, next_ch)) = chars.peek() {
                    if next_ch.is_ascii_whitespace()
                        || next_ch == '"'
                        || next_ch == '\''
                        || next_ch == '`'
                    {
                        break;
                    }
                    normalized.push(next_ch);
                    chars.next();
                    orig_end = j.saturating_add(next_ch.len_utf8());
                }
            }
        }

        let norm_end = normalized.len();
        if norm_end > norm_start {
            segments.push(Segment {
                norm_range: norm_start..norm_end,
                orig_range: orig_start..orig_end,
            });
        }
    }

    (normalized, segments)
}

fn segment_at(pos: usize, segments: &[Segment]) -> Result<&Segment> {
    segments
        .iter()
        .find(|seg| pos < seg.norm_range.end && pos >= seg.norm_range.start)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "segment_at: position {pos} not found in {len} segments",
                len = segments.len()
            )
        })
}

/// Map a span of normalized byte positions back to original ones. Collapsing a whitespace run is
/// lossy, so a position inside one maps to the run's boundary — its start for `norm_start`, its end
/// for `norm_end` — and the result may cover more than necessary. Replacing a little too much is
/// safer than too little: a consumer must expect a superset when whitespace was normalized.
fn map_norm_span(
    norm_start: usize,
    norm_end: usize,
    segments: &[Segment],
) -> Result<std::ops::Range<usize>> {
    let seg = segment_at(norm_start, segments)?;
    let orig_start = if seg.orig_range.len() == seg.norm_range.len() {
        seg.orig_range
            .start
            .saturating_add(norm_start.saturating_sub(seg.norm_range.start))
    } else {
        seg.orig_range.start
    };

    let end_seg = segment_at(norm_end.saturating_sub(1), segments)?;
    let orig_end = if end_seg.orig_range.len() == end_seg.norm_range.len() {
        end_seg
            .orig_range
            .start
            .saturating_add(norm_end.saturating_sub(end_seg.norm_range.start))
    } else {
        end_seg.orig_range.end
    };

    Ok(orig_start..orig_end)
}

/// Find `old_string` in `content` with consecutive whitespace outside string literals collapsed to
/// single spaces: both sides are normalized once, then a second normalized occurrence counts as
/// ambiguous.
///
/// - `Ok(Some(range))` — a single unambiguous match.
/// - `Ok(None)` — not found after normalization.
/// - `Err(..)` — ambiguous, or a normalization bug in `map_norm_span`.
fn find_ws_insensitive(content: &str, old_string: &str) -> Result<Option<std::ops::Range<usize>>> {
    if old_string.is_empty() || content.is_empty() {
        return Ok(None);
    }

    let (norm_content, segments) = normalize_ws(content);
    let (norm_old, _) = normalize_ws(old_string);

    let Some(norm_pos) = norm_content.find(&norm_old) else {
        return Ok(None);
    };
    let norm_end = norm_pos + norm_old.len();

    // Check for ambiguity: a second occurrence after the first char of norm_old. A char boundary
    // instead of raw `+1` avoids panicking on multi-byte chars.
    let first_char_len = norm_old.chars().next().unwrap().len_utf8();
    let search_start = norm_pos + first_char_len;
    if norm_content[search_start..].find(&norm_old).is_some() {
        anyhow::bail!(
            "old_string matches multiple times after whitespace normalization; \
             provide more surrounding context to disambiguate"
        );
    }

    Ok(Some(map_norm_span(norm_pos, norm_end, &segments)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workspace::test_ws;
    use tempfile::TempDir;

    /// A temp workspace for an edit test, holding `files`; [`TempDir`] cleans it up even if the
    /// closure panics.
    async fn with_temp_workspace<F, Fut>(files: &[(&str, &str)], test: F)
    where
        F: FnOnce(PathBuf) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let dir = TempDir::new().unwrap();
        for (filename, content) in files {
            let full_path = dir.path().join(filename);
            tokio::fs::create_dir_all(
                full_path
                    .parent()
                    .expect("TempDir-joined path always has a parent"),
            )
            .await
            .unwrap();
            tokio::fs::write(&full_path, content).await.unwrap();
        }
        let path = dir.path().to_path_buf();
        test(path).await;
    }

    /// Cases for whitespace-insensitive ambiguity: `expected_ambiguous` means the normalized
    /// `old_string` appears more than once.
    #[test]
    fn ws_match_is_ambiguous() {
        let cases: &[(&str, &str, &str, bool)] = &[
            ("repeated_pattern", "a  b  a  b  a  b", "a b", true),
            (
                "two_lines_normalize_same",
                "let  x  =  1;\nlet  x  =  1;",
                "let x = 1;",
                true,
            ),
            ("overlapping_repeated_tokens", "a a a", "a a", true),
            ("multibyte_2byte_latin", "ñ b ñ b", "ñ b", true),
            ("multibyte_3byte_cjk", "字 符 字 符", "字 符", true),
            ("multibyte_4byte_emoji", "🚀 b 🚀 b", "🚀 b", true),
            ("single_match", "fn  foo()  {}", "fn foo() {}", false),
            (
                "two_functions_one_matches",
                "fn  foo()  {}\nfn  bar()  {}",
                "fn bar() {}",
                false,
            ),
            (
                "appears_once_after_normalization",
                "let  x  =  5;\nlet  y  =  10;\n    x  +  y",
                "let x = 5;",
                false,
            ),
            ("empty_old_string", "anything", "", false),
            ("not_found", "fn foo() {}", "fn bar() {}", false),
            (
                "multibyte_2byte_latin_single",
                "fn  ñ  foo()  {}",
                "fn ñ foo()",
                false,
            ),
            (
                "multibyte_3byte_cjk_single",
                "let  字  =  1;",
                "let 字 = 1;",
                false,
            ),
            (
                "multibyte_4byte_emoji_single",
                "let  🚀  =  1;",
                "let 🚀 = 1;",
                false,
            ),
        ];
        for &(name, content, old, expected_ambiguous) in cases {
            let result = find_ws_insensitive(content, old);
            if expected_ambiguous {
                assert!(
                    result.is_err(),
                    "case: {name} — expected ambiguous error, content={content:?} old={old:?} got {result:?}"
                );
                let err = format!("{}", result.unwrap_err());
                assert!(
                    err.contains("multiple times after whitespace normalization"),
                    "case: {name} — error should mention ambiguity, got: {err}"
                );
            } else {
                assert!(
                    result.is_ok(),
                    "case: {name} — expected no ambiguity error, content={content:?} old={old:?} got {result:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn edit_write_mode_creates_parent_dirs() {
        let dir = TempDir::new().unwrap();

        let result = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({"path": "a/b/c/deep.txt", "new_string": "deep"}),
            )
            .await;
        assert!(result.is_ok(), "write with parent dirs: {result:?}");
        let content = tokio::fs::read_to_string(dir.path().join("a/b/c/deep.txt"))
            .await
            .unwrap();
        assert_eq!(content, "deep");

        for (name, old_string) in [
            ("an omitted old_string", None),
            ("an empty old_string", Some("")),
        ] {
            let dir = TempDir::new().unwrap();
            let mut args = json!({"path": "out.txt", "new_string": "written!"});
            if let Some(old) = old_string {
                args["old_string"] = json!(old);
            }
            let result = EditTool::confined()
                .execute(&test_ws(dir.path()), args)
                .await;
            assert!(result.is_ok(), "{name} should write: {result:?}");
            assert!(
                result.unwrap().contains("8 bytes"),
                "{name} should report the written size"
            );
            assert_eq!(
                tokio::fs::read_to_string(dir.path().join("out.txt"))
                    .await
                    .unwrap(),
                "written!",
                "{name}"
            );
        }
    }

    /// The memory's render ceiling is not a write ceiling: a memory larger than what reaches the
    /// assistant is still written whole, and only the render cuts it.
    #[tokio::test]
    async fn a_memory_past_its_render_ceiling_is_still_writable() {
        let dir = TempDir::new().unwrap();
        let memory = "a".repeat(crate::prompt::MAX_MEMORY_FILE_CHARS + 1);

        let result = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({"path": "MEMORY.md", "new_string": memory}),
            )
            .await;
        assert!(
            result.is_ok(),
            "a memory past the render ceiling is still writable: {result:?}"
        );
        assert_eq!(
            tokio::fs::read_to_string(dir.path().join("MEMORY.md"))
                .await
                .unwrap(),
            memory
        );
    }

    #[tokio::test]
    async fn file_edit_blocks_dangerous_paths() {
        with_temp_workspace(&[], |dir| async move {
            let result = EditTool::confined()
                .execute(
                    &test_ws(&dir),
                    json!({"path": "../../etc/passwd", "old_string": "root", "new_string": "x"}),
                )
                .await;
            assert!(result.is_err(), "traversal should be blocked: {result:?}");
            let err = format!("{}", result.unwrap_err());
            assert!(
                err.contains("forbidden: cannot write to ../../etc/passwd"),
                "canonical forbidden shape: {err}"
            );
            let result = EditTool::confined()
                .execute(
                    &test_ws(&dir),
                    json!({"path": "/etc/passwd", "old_string": "root", "new_string": "x"}),
                )
                .await;
            assert!(
                result.is_err(),
                "absolute path should be blocked: {result:?}"
            );
            let err = format!("{}", result.unwrap_err());
            assert!(
                err.contains("forbidden: cannot write to /etc/passwd"),
                "canonical forbidden shape: {err}"
            );
        })
        .await;
    }

    #[tokio::test]
    async fn file_edit_normalizes_relative_path() {
        with_temp_workspace(
            &[("workspace/nested/target.txt", "hello world")],
            |root| async move {
                let workspace = root.join("workspace");
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&workspace), json!({"path": "nested/target.txt", "old_string": "world", "new_string": "mahbot"}),
                    )
                    .await;

                assert!(result.is_ok(), "relative path edit: {result:?}");
                let content = tokio::fs::read_to_string(workspace.join("nested/target.txt")).await.unwrap();
                assert_eq!(content, "hello mahbot");

                let workspace = tokio::fs::canonicalize(&workspace).await.unwrap();
                let absolute_edit = workspace.join("nested/target.txt");
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&workspace),
                        json!({
                            "path": absolute_edit.to_string_lossy().to_string(),
                            "old_string": "mahbot",
                            "new_string": "absolute",
                        }),
                    )
                    .await;
                assert!(
                    result.is_ok(),
                    "editing via an absolute workspace path: {result:?}"
                );
                assert_eq!(
                    tokio::fs::read_to_string(&absolute_edit).await.unwrap(),
                    "hello absolute"
                );

                let absolute_write = workspace.join("written.txt");
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&workspace),
                        json!({
                            "path": absolute_write.to_string_lossy().to_string(),
                            "new_string": "written",
                        }),
                    )
                    .await;
                assert!(
                    result.is_ok(),
                    "writing via an absolute workspace path: {result:?}"
                );
                assert_eq!(
                    tokio::fs::read_to_string(&absolute_write).await.unwrap(),
                    "written"
                );
            },
        )
        .await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_edit_blocks_symlink_target_file() {
        use std::os::unix::fs::symlink;

        let root = TempDir::new().unwrap();
        let workspace = root.path().join("workspace");
        let outside = root.path().join("outside");

        tokio::fs::create_dir_all(&workspace).await.unwrap();
        tokio::fs::create_dir_all(&outside).await.unwrap();

        tokio::fs::write(outside.join("target.txt"), "original")
            .await
            .unwrap();
        symlink(outside.join("target.txt"), workspace.join("linked.txt")).unwrap();

        let result = EditTool::confined()
            .execute(
                &test_ws(&workspace),
                json!({
                    "path": "linked.txt",
                    "old_string": "original",
                    "new_string": "hacked"
                }),
            )
            .await;

        assert!(
            result.is_err(),
            "editing through symlink must be blocked: {result:?}"
        );
        let err = format!("{}", result.unwrap_err());
        assert!(
            err.contains("symlink"),
            "error should mention symlink, got: {err}"
        );

        let content = tokio::fs::read_to_string(outside.join("target.txt"))
            .await
            .unwrap();
        assert_eq!(content, "original", "original file must not be modified");
    }

    #[tokio::test]
    async fn ws_ambiguous_rejects_multiple_matches() {
        with_temp_workspace(
            &[("lib.rs", "let  x  =  1;\nlet  x  =  1;\nlet  y  =  2;\n")],
            |dir| async move {
                let result = EditTool::confined()
                    .execute(
                        &test_ws(&dir),
                        json!({
                            "path": "lib.rs",
                            "old_string": "let x = 1;",  // exact match not found, WS fallback
                            "new_string": "let x = 42;"
                        }),
                    )
                    .await;
                assert!(result.is_err(), "WS-ambiguous edit should fail: {result:?}");
                let err = format!("{}", result.unwrap_err());
                assert!(
                    err.contains("multiple times after whitespace normalization"),
                    "Error should mention whitespace normalization ambiguity, got: {err}"
                );
                assert!(
                    err.contains("surrounding context"),
                    "Error should suggest adding surrounding context, got: {err}"
                );
                let content = tokio::fs::read_to_string(dir.join("lib.rs")).await.unwrap();
                assert_eq!(content, "let  x  =  1;\nlet  x  =  1;\nlet  y  =  2;\n");
            },
        )
        .await;
    }

    /// The raw bytes of `name` in `dir`. Every reading surface hides a CRLF's carriage return, so a
    /// line-ending claim can only be checked on bytes.
    async fn file_bytes(dir: &Path, name: &str) -> Vec<u8> {
        tokio::fs::read(dir.join(name))
            .await
            .expect("read file bytes")
    }

    /// In a code file the whitespace fallback still fires for a spacing difference, and the text it
    /// writes takes the file's ending.
    #[tokio::test]
    async fn whitespace_fallback_in_a_crlf_code_file_keeps_the_ending() {
        let dir = TempDir::new().unwrap();
        tokio::fs::write(
            dir.path().join("lib.rs"),
            b"let  x  =  1;\r\nlet  y  =  2;\r\n",
        )
        .await
        .unwrap();

        let result = EditTool::confined()
            .execute(
                &test_ws(dir.path()),
                json!({
                    "path": "lib.rs",
                    "old_string": "let x = 1;\nlet y = 2;", // spacing and endings differ
                    "new_string": "let x = 42;\nlet y = 2;",
                }),
            )
            .await;
        assert!(result.is_ok(), "whitespace fallback: {result:?}");
        assert_eq!(
            file_bytes(dir.path(), "lib.rs").await,
            b"let x = 42;\r\nlet y = 2;\r\n".as_slice()
        );
    }
}
