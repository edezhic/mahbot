//! Workspace search in exactly two modes: `fuzzy` over the shared `fff-search` index — file names
//! and file contents in one answer — and `exact` over the working tree with a regular expression
//! that may span lines. Both honour the same filters and cap; neither ranks, scores nor pages.

use crate::Tool;
use crate::workspace_index;
use async_trait::async_trait;
use fff_search::file_picker::FuzzySearchOptions;
use fff_search::grep::{GrepMode, GrepSearchOptions};
use fff_search::parse_grep_query;
use grep_searcher::{Searcher, Sink, SinkContext, SinkContextKind, SinkMatch};
use ignore::WalkBuilder;
use serde_json::json;
use std::fmt::Write;
use std::path::{Path, PathBuf};

const DEFAULT_MAX_RESULTS: usize = 50;
const MAX_RESULTS_LIMIT: usize = 500;
/// Matches collected before the display cap applies: enough to say how much a cut answer skipped.
const COLLECT_CAP: usize = 5_000;

/// Valid parameter keys, for unknown-parameter detection.
const KNOWN_KEYS: &[&str] = &[
    "mode",
    "query",
    "case_sensitive",
    "max_results",
    "context_lines",
    "path",
    "ext",
];

/// The two modes; anything else is a usage error rather than a silent fallback.
#[derive(Debug)]
enum Mode {
    Fuzzy,
    Exact,
}

impl Mode {
    fn parse(raw: Option<&str>) -> anyhow::Result<Self> {
        match raw.unwrap_or("fuzzy") {
            "fuzzy" => Ok(Self::Fuzzy),
            "exact" => Ok(Self::Exact),
            other => anyhow::bail!(
                "usage: unknown mode '{other}'. Allowed values: 'fuzzy' (default), 'exact'."
            ),
        }
    }
}

/// The `path` filter as a relative prefix without surrounding slashes: `src/` becomes `src`.
fn path_filter(args: &serde_json::Value) -> Option<String> {
    let raw = super::get_opt_str(args, "path")?.trim().trim_matches('/');
    let raw = raw.strip_prefix("./").unwrap_or(raw);
    (!raw.is_empty()).then(|| raw.to_string())
}

/// The `ext` filter with the dots and asterisks agents copy from docs stripped: `*.rs` becomes `rs`.
fn ext_filter(args: &serde_json::Value) -> Option<String> {
    let raw = super::get_opt_str(args, "ext")?
        .trim()
        .trim_start_matches(['.', '*']);
    (!raw.is_empty()).then(|| raw.to_string())
}

/// The fuzzy-mode query: the `"query"` text plus the `path`/`ext` filters spelled as the inline
/// constraints `fff-search` understands, so one engine call sees all three.
fn resolve_query(args: &serde_json::Value) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(query) = super::get_opt_str(args, "query").filter(|q| !q.is_empty()) {
        parts.push(query.to_string());
    }
    if let Some(path) = path_filter(args) {
        parts.push(format!("{path}/"));
    }
    if let Some(ext) = ext_filter(args) {
        parts.push(format!("*.{ext}"));
    }
    (!parts.is_empty()).then(|| parts.join(" "))
}

/// A workspace's search engine, ensuring its background scan finished.
async fn resolve_workspace_engine(
    ws: &crate::Workspace,
) -> anyhow::Result<std::sync::Arc<workspace_index::SearchEngineEntry>> {
    workspace_index::resolve_engine(&ws.name, &ws.path, "")
        .await
        .map_err(|e| anyhow::anyhow!(e))
}

/// How an answer names the searched root: the workspace, or a plans folder's workspace.
fn scope_name(ws: &crate::Workspace) -> String {
    ws.name.strip_prefix("plans:").map_or_else(
        || format!("workspace '{}'", ws.name),
        |name| format!("the plans folder of '{name}'"),
    )
}

/// One content match as the answer renders it: the matched lines and their surrounding context.
struct Hit {
    before: Vec<(u64, String)>,
    lines: Vec<(u64, String)>,
    after: Vec<(u64, String)>,
}

/// A file with the matches found in it.
struct FileHits {
    path: String,
    hits: Vec<Hit>,
}

/// File-name matches of one fuzzy search.
struct NameMatches {
    paths: Vec<String>,
    /// Matches before the cap, so a cut answer can say how much it skipped.
    total_matched: usize,
    /// Files in the index, for a zero-result answer.
    total_files: usize,
}

/// Collects one file's matches; `cap` is the room left in the whole collection.
struct ExactSink {
    hits: Vec<Hit>,
    pending_before: Vec<(u64, String)>,
    cap: usize,
}

impl Sink for ExactSink {
    type Error = std::io::Error;

    fn matched(
        &mut self,
        _searcher: &Searcher,
        mat: &SinkMatch<'_>,
    ) -> Result<bool, std::io::Error> {
        let start = mat.line_number().unwrap_or(1);
        let lines = sink_lines(mat.bytes())
            .into_iter()
            .enumerate()
            .map(|(i, text)| (start + i as u64, text))
            .collect();
        self.hits.push(Hit {
            before: std::mem::take(&mut self.pending_before),
            lines,
            after: Vec::new(),
        });
        Ok(self.hits.len() < self.cap)
    }

    fn context(
        &mut self,
        _searcher: &Searcher,
        ctx: &SinkContext<'_>,
    ) -> Result<bool, std::io::Error> {
        let line = ctx.line_number().unwrap_or(0);
        let Some(text) = sink_lines(ctx.bytes()).into_iter().next() else {
            return Ok(true);
        };
        match ctx.kind() {
            SinkContextKind::Before => self.pending_before.push((line, text)),
            // After-context arrives once its match was sinked, so it belongs to the last hit.
            SinkContextKind::After | SinkContextKind::Other => {
                if let Some(hit) = self.hits.last_mut() {
                    hit.after.push((line, text));
                }
            }
        }
        Ok(true)
    }
}

/// Workspace search: `fuzzy` matches names and contents tolerantly, `exact` matches contents with a
/// regular expression. A plans-bound instance searches only the synthetic workspace rooted at the
/// Manager's plans folder.
#[derive(Default)]
pub struct SearchTool {
    bound: Option<crate::Workspace>,
}

impl SearchTool {
    #[must_use]
    pub(crate) fn plans(ws: crate::Workspace) -> Self {
        Self { bound: Some(ws) }
    }
    /// Fuzzy file-name search: relative paths and the counts a cut answer needs.
    fn fuzzy_file_search(
        entry: &workspace_index::SearchEngineEntry,
        query: &str,
        limit: usize,
    ) -> NameMatches {
        let fff_query = parse_grep_query(query);
        let options = FuzzySearchOptions {
            max_threads: 4,
            pagination: fff_search::PaginationArgs { offset: 0, limit },
            ..Default::default()
        };
        let guard = entry.picker.read().unwrap();
        let picker = guard.as_ref().unwrap();
        let result = picker.fuzzy_search(&fff_query, None, options);
        let paths = result
            .items
            .iter()
            .map(|file| file.relative_path(picker))
            .collect();
        NameMatches {
            paths,
            total_matched: result.total_matched,
            total_files: result.total_files,
        }
    }

    /// Workspace file search for other tools, e.g. read path recovery.
    pub(crate) async fn find_file_paths(
        ws: &crate::Workspace,
        query: &str,
        max_results: usize,
    ) -> anyhow::Result<Vec<String>> {
        if !crate::workspace_index::registry_initialized() {
            return Ok(vec![]);
        }
        let entry = resolve_workspace_engine(ws).await?;
        Ok(Self::fuzzy_file_search(&entry, query, max_results).paths)
    }

    /// Fuzzy content matches, grouped per file as the answer renders them.
    fn fuzzy_contents(
        entry: &workspace_index::SearchEngineEntry,
        query: &str,
        case_sensitive: bool,
        context_lines: usize,
    ) -> Vec<FileHits> {
        let fff_query = parse_grep_query(query);
        let options = GrepSearchOptions {
            mode: GrepMode::Fuzzy,
            smart_case: !case_sensitive,
            // The explicit case mode overrides `smart_case`, so this stays `None`.
            casing: None,
            max_file_size: super::MAX_FILE_SIZE_BYTES,
            max_matches_per_file: 100,
            file_offset: 0,
            page_limit: COLLECT_CAP,
            time_budget_ms: 10_000, // 10 seconds
            // The budget stays dormant until something matches.
            enforce_time_budget: false,
            before_context: context_lines,
            after_context: context_lines,
            classify_definitions: false,
            trim_whitespace: true,
            abort_signal: None,
        };

        let guard = entry.picker.read().unwrap();
        let picker = guard.as_ref().unwrap();
        let result = picker.grep(&fff_query, &options);

        let mut files: Vec<FileHits> = Vec::new();
        for matched in &result.matches {
            let path = result.files[matched.file_index].relative_path(picker);
            if files.last().is_none_or(|file| file.path != path) {
                files.push(FileHits {
                    path,
                    hits: Vec::new(),
                });
            }
            let before_count = matched.context_before.len() as u64;
            let before = matched
                .context_before
                .iter()
                .enumerate()
                .map(|(i, text)| {
                    let line = matched.line_number.saturating_sub(before_count - i as u64);
                    (line, text.clone())
                })
                .collect();
            let after = matched
                .context_after
                .iter()
                .enumerate()
                .map(|(i, text)| (matched.line_number + (i + 1) as u64, text.clone()))
                .collect();
            let file = files.last_mut().expect("a file group was just pushed");
            file.hits.push(Hit {
                before,
                lines: vec![(matched.line_number, matched.line_content.clone())],
                after,
            });
        }
        files
    }

    /// Fuzzy mode: names and contents of one query in one answer.
    async fn fuzzy(
        ws: &crate::Workspace,
        query: &str,
        max_results: usize,
        case_sensitive: bool,
        context_lines: usize,
    ) -> anyhow::Result<String> {
        let entry = resolve_workspace_engine(ws).await?;
        let names = Self::fuzzy_file_search(&entry, query, COLLECT_CAP);
        let mut contents = Self::fuzzy_contents(&entry, query, case_sensitive, context_lines);
        let content_total: usize = contents.iter().map(|file| file.hits.len()).sum();

        if names.total_matched == 0 && content_total == 0 {
            let mut output = format!("No matches for '{query}' in {}.\n", scope_name(ws));
            output.push_str("── diagnostics ──\n");
            let _ = writeln!(output, "  files_indexed: {}", names.total_files);
            output.push_str(
                "  ℹ fuzzy tolerates typos over names and contents; try a broader query, \
                 the 'exact' mode, or drop the path/ext filters\n",
            );
            return Ok(output);
        }

        let total = names.total_matched + content_total;
        // Both halves stay visible: names never take the whole cap when contents matched too.
        let name_room = if content_total == 0 {
            max_results
        } else {
            max_results.div_ceil(2)
        };
        let mut shown_names = names.paths;
        shown_names.truncate(name_room);
        let shown_contents = cap_hits(&mut contents, max_results - shown_names.len());
        let shown = shown_names.len() + shown_contents;

        let mut output = render_fuzzy(&shown_names, &contents);
        let _ = write!(output, "\nTotal: {total} results");
        output.push_str(&cut_line(
            shown,
            total,
            content_total >= COLLECT_CAP,
            "results",
        ));
        Ok(output)
    }

    /// Exact mode: a regular expression over file contents, spanning lines where it says so.
    async fn exact(
        ws: &crate::Workspace,
        pattern: &str,
        max_results: usize,
        case_sensitive: bool,
        context_lines: usize,
        path_prefix: Option<String>,
        ext: Option<String>,
    ) -> anyhow::Result<String> {
        let root = PathBuf::from(&ws.path);
        let pattern_owned = pattern.to_string();
        let (mut files, files_searched) = tokio::task::spawn_blocking(move || {
            exact_search(
                &root,
                &pattern_owned,
                case_sensitive,
                context_lines,
                path_prefix.as_deref(),
                ext.as_deref(),
            )
        })
        .await
        .map_err(|e| anyhow::anyhow!("search task failed: {e}"))??;

        let total: usize = files.iter().map(|file| file.hits.len()).sum();
        if total == 0 {
            let mut output = format!("No matches for '{pattern}' in {}.\n", scope_name(ws));
            output.push_str("── diagnostics ──\n");
            let _ = writeln!(output, "  files_searched: {files_searched}");
            output.push_str(
                "  ℹ 'exact' matches a regular expression against file contents; \
                 a plain literal is a valid pattern\n",
            );
            return Ok(output);
        }

        let files_count = files.len();
        let shown = cap_hits(&mut files, max_results);
        let mut output = render_hits(&files);
        let _ = write!(output, "\nTotal: {total} matches in {files_count} files");
        output.push_str(&cut_line(shown, total, total >= COLLECT_CAP, "matches"));
        Ok(output)
    }
}

/// Walk the workspace and run the multiline regex over every file, keeping up to [`COLLECT_CAP`]
/// matches; returns them with the number of files actually searched.
fn exact_search(
    root: &Path,
    pattern: &str,
    case_sensitive: bool,
    context_lines: usize,
    path_prefix: Option<&str>,
    ext: Option<&str>,
) -> anyhow::Result<(Vec<FileHits>, usize)> {
    if !root.is_dir() {
        anyhow::bail!("workspace directory does not exist: {}", root.display());
    }

    let matcher = build_exact_matcher(pattern, case_sensitive)?;
    let mut searcher = grep_searcher::SearcherBuilder::new()
        // A binary is not text to search: a NUL byte ends the file, as the fuzzy half already does.
        .binary_detection(grep_searcher::BinaryDetection::quit(b'\x00'))
        // The whole file is one haystack, so a pattern may match across line boundaries.
        .multi_line(true)
        .line_number(true)
        .before_context(context_lines)
        .after_context(context_lines)
        .build();

    let mut walk = WalkBuilder::new(root);
    // The index skips a file this large too; a multiline match reads the whole file.
    walk.max_filesize(Some(super::MAX_FILE_SIZE_BYTES));
    if let Some(prefix) = path_prefix {
        let walk_root = root.to_path_buf();
        let walk_prefix = prefix.to_string();
        walk.filter_entry(move |entry| under_prefix(&walk_root, entry.path(), &walk_prefix));
    }

    let mut found = Vec::new();
    let mut total = 0;
    let mut files_searched = 0;
    for entry in walk.build().flatten() {
        if total >= COLLECT_CAP {
            break;
        }
        if !entry.file_type().is_some_and(|kind| kind.is_file()) {
            continue;
        }
        // `filter_entry` prunes directories only: a walk with `max_filesize` never asks it about
        // files, so the filter is applied to them here.
        if let Some(prefix) = path_prefix
            && !under_prefix(root, entry.path(), prefix)
        {
            continue;
        }
        if let Some(ext) = ext
            && !entry
                .path()
                .extension()
                .is_some_and(|found| found.eq_ignore_ascii_case(ext))
        {
            continue;
        }

        let mut sink = ExactSink {
            hits: Vec::new(),
            pending_before: Vec::new(),
            cap: COLLECT_CAP - total,
        };
        // An unreadable file (permissions, a race with a rename) is skipped, not fatal.
        if searcher
            .search_path(&matcher, entry.path(), &mut sink)
            .is_err()
        {
            continue;
        }
        files_searched += 1;
        if sink.hits.is_empty() {
            continue;
        }
        total += sink.hits.len();
        found.push(FileHits {
            path: relative_display(root, entry.path()),
            hits: sink.hits,
        });
    }
    Ok((found, files_searched))
}

/// Compile the exact-mode pattern: `^`/`$` anchor lines, and a `.` crosses lines only under `(?s)`.
fn build_exact_matcher(
    pattern: &str,
    case_sensitive: bool,
) -> anyhow::Result<grep_regex::RegexMatcher> {
    let mut builder = grep_regex::RegexMatcherBuilder::new();
    builder
        .multi_line(true)
        .case_smart(!case_sensitive)
        .unicode(true);
    builder.build(pattern).map_err(|e| {
        anyhow::anyhow!(
            "usage: '{pattern}' is not a valid regular expression: {e}. \
             A plain literal is a valid pattern."
        )
    })
}

/// Whether a walk entry may hold the `path` filter: the prefix itself, something under it, or a
/// directory the prefix lies under.
fn under_prefix(root: &Path, path: &Path, prefix: &str) -> bool {
    let relative = relative_display(root, path);
    if relative.is_empty() {
        return true;
    }
    let inside = relative == prefix
        || relative
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'));
    let ancestor = prefix
        .strip_prefix(&relative)
        .is_some_and(|rest| rest.starts_with('/'));
    inside || ancestor
}

/// A workspace-relative path with forward slashes, as every answer spells it.
fn relative_display(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// The lines of a searcher buffer without terminators; lossy, so a non-UTF-8 line still shows.
fn sink_lines(bytes: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(bytes);
    let text = text.strip_suffix('\n').unwrap_or(&text);
    text.split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
        .collect()
}

/// Keep at most `limit` hits across `files`, dropping files left empty; returns how many stayed.
fn cap_hits(files: &mut Vec<FileHits>, limit: usize) -> usize {
    let mut room = limit;
    let mut kept = 0;
    for file in files.iter_mut() {
        file.hits.truncate(room);
        if file.hits.is_empty() {
            break;
        }
        room -= file.hits.len();
        kept += 1;
        if room == 0 {
            break;
        }
    }
    files.truncate(kept);
    limit - room
}

/// The line saying how much a cut answer carries; empty when nothing was cut.
fn cut_line(shown: usize, total: usize, more: bool, noun: &str) -> String {
    if shown >= total {
        return String::new();
    }
    let plus = if more { "+" } else { "" };
    format!("\nshowing {shown} of {total}{plus} {noun}")
}

/// The fuzzy answer: file-name matches, then content matches.
fn render_fuzzy(names: &[String], contents: &[FileHits]) -> String {
    let mut output = String::new();
    if !names.is_empty() {
        output.push_str("── file names ──\n");
        for name in names {
            let _ = writeln!(output, "{name}");
        }
    }
    if !contents.is_empty() {
        if !names.is_empty() {
            output.push('\n');
        }
        output.push_str("── contents ──\n");
        output.push_str(&render_hits(contents));
    }
    output
}

/// Content matches as `path:line:text`, context as `path-line-text`, files separated by a blank line.
fn render_hits(files: &[FileHits]) -> String {
    let mut output = String::new();
    for (i, file) in files.iter().enumerate() {
        if i > 0 {
            output.push('\n');
        }
        for hit in &file.hits {
            for (line, text) in &hit.before {
                let _ = writeln!(output, "{}-{line}-{text}", file.path);
            }
            for (line, text) in &hit.lines {
                let _ = writeln!(output, "{}:{line}:{text}", file.path);
            }
            for (line, text) in &hit.after {
                let _ = writeln!(output, "{}-{line}-{text}", file.path);
            }
        }
    }
    output
}

/// The one missing-query error, naming the parameter and the filters that can stand alone.
fn missing_query() -> anyhow::Error {
    anyhow::anyhow!(
        "usage: missing required field 'query'. \
         For 'fuzzy' it may be omitted when 'path'/'ext' alone are enough, \
         e.g. {{\"query\": \"my_search\", \"path\": \"src\", \"ext\": \"rs\"}}."
    )
}

#[async_trait]
impl Tool for SearchTool {
    fn name(&self) -> &'static str {
        "search"
    }

    fn description(&self) -> String {
        let scope = if self.bound.is_some() {
            crate::prompt::load_prompt("tool/search_scope_plans.md")
        } else {
            crate::prompt::load_prompt("tool/search_scope_workspace.md")
        };
        crate::tools::tool_reference::standing(
            self.name(),
            &crate::prompt::substitute(
                &crate::prompt::load_prompt("tool/search.md"),
                &[("{{search_scope}}", scope.trim())],
            ),
        )
    }

    fn parameters_schema(&self) -> serde_json::Value {
        super::tool_params_schema(
            &json!({
                "mode": {
                    "type": "string",
                    "enum": ["fuzzy", "exact"],
                    "description": "'fuzzy' (default) matches file names and contents tolerantly; 'exact' matches contents with a regular expression that may span lines."
                },
                "query": {
                    "type": "string",
                    "description": "What to look for. 'fuzzy': text, misspellings tolerated, may carry inline `*.rs`/`src/` constraints. 'exact': a regular expression, a plain literal included."
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Default true; false is smart-case: insensitive while the pattern is all lowercase."
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results (default 50, max 500). A cut answer says how many it showed."
                },
                "context_lines": {
                    "type": "integer",
                    "description": "Context lines before and after each content match (default 0)."
                },
                "path": {
                    "type": "string",
                    "description": "Path filter: a relative path prefix, e.g. `src/tools`."
                },
                "ext": {
                    "type": "string",
                    "description": "File extension filter, e.g. `rs` or `.rs`."
                }
            }),
            &["query"],
        )
    }

    async fn execute(
        &self,
        ws: &crate::Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<String> {
        let ws = self.bound.as_ref().unwrap_or(ws);
        if self.bound.is_some() {
            crate::plans::ensure_bound(ws).await?;
        }
        // Personal workspaces have no `workspaces` row and may lack a git repo, though a repo
        // ensures dot-prefixed content is indexed.
        if crate::users::is_personal_workspace(&ws.name)
            && let Some(user) = crate::users::personal_user_name(&ws.name)
            && let Err(e) = crate::users::ensure_personal_workspace(user).await
        {
            crate::users::store()
                .report_personal_workspace_failure(user, &e)
                .await;
        }

        let mode = Mode::parse(super::get_opt_str(&args, "mode"))?;
        let case_sensitive = super::get_bool(&args, "case_sensitive", true)?;
        let context_lines = super::get_usize(&args, "context_lines", 0)?;
        let max_results =
            super::get_usize(&args, "max_results", DEFAULT_MAX_RESULTS)?.min(MAX_RESULTS_LIMIT);
        if max_results == 0 {
            anyhow::bail!(
                "usage: max_results must be at least 1 (got 0). \
                 Use the default ({DEFAULT_MAX_RESULTS}) or a positive value."
            );
        }

        // Schema keys valid in args; any other top-level key is an agent mistake.
        let unknown_keys: Vec<&str> = args
            .as_object()
            .map(|obj| {
                obj.keys()
                    .filter_map(|k| {
                        if KNOWN_KEYS.contains(&k.as_str()) {
                            None
                        } else {
                            Some(k.as_str())
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let unknown_param_warning = if unknown_keys.is_empty() {
            None
        } else {
            let keys = unknown_keys.join(", ");
            Some(format!(
                "\n── note ──\n  Unrecognized parameter(s): {keys}. \
                 These were ignored. Valid parameters: {}.",
                KNOWN_KEYS.join(", ")
            ))
        };

        let mut output = match mode {
            Mode::Fuzzy => {
                let query = resolve_query(&args).ok_or_else(missing_query)?;
                Self::fuzzy(ws, &query, max_results, case_sensitive, context_lines).await?
            }
            Mode::Exact => {
                let pattern = super::get_opt_str(&args, "query")
                    .filter(|q| !q.is_empty())
                    .ok_or_else(missing_query)?;
                Self::exact(
                    ws,
                    pattern,
                    max_results,
                    case_sensitive,
                    context_lines,
                    path_filter(&args),
                    ext_filter(&args),
                )
                .await?
            }
        };

        // Append the unknown-parameter warning after the main output.
        if let Some(warning) = unknown_param_warning {
            output.push_str(&warning);
        }

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct ResolveCase {
        name: &'static str,
        input: serde_json::Value,
        expected: Option<&'static str>,
    }

    fn assert_resolve(input: &serde_json::Value, expected: Option<&str>, name: &str) {
        let result = resolve_query(input);
        assert_eq!(result.as_deref(), expected, "case '{name}' failed");
    }

    #[test]
    fn mode_parse_cases() {
        assert!(matches!(Mode::parse(None), Ok(Mode::Fuzzy)));
        assert!(matches!(Mode::parse(Some("fuzzy")), Ok(Mode::Fuzzy)));
        assert!(matches!(Mode::parse(Some("exact")), Ok(Mode::Exact)));
        let err = Mode::parse(Some("grep")).unwrap_err().to_string();
        assert!(err.starts_with("usage: "), "got: {err}");
        assert!(err.contains("'fuzzy'"), "got: {err}");
    }

    #[test]
    fn resolve_query_cases() {
        let cases = [
            ResolveCase {
                name: "path gets trailing slash",
                input: json!({"path": "src"}),
                expected: Some("src/"),
            },
            ResolveCase {
                name: "path with trailing slash deduplicated",
                input: json!({"path": "src/"}),
                expected: Some("src/"),
            },
            ResolveCase {
                name: "leading ./ stripped from path",
                input: json!({"path": "./src"}),
                expected: Some("src/"),
            },
            ResolveCase {
                name: "empty path returns None",
                input: json!({"path": ""}),
                expected: None,
            },
            ResolveCase {
                name: "root path returns None",
                input: json!({"path": "/"}),
                expected: None,
            },
            ResolveCase {
                name: "ext gets glob prefix",
                input: json!({"ext": "rs"}),
                expected: Some("*.rs"),
            },
            ResolveCase {
                name: "leading dot stripped from ext",
                input: json!({"ext": ".rs"}),
                expected: Some("*.rs"),
            },
            ResolveCase {
                name: "leading asterisk stripped from ext",
                input: json!({"ext": "*.rs"}),
                expected: Some("*.rs"),
            },
            ResolveCase {
                name: "multiple leading asterisks stripped from ext",
                input: json!({"ext": "**.rs"}),
                expected: Some("*.rs"),
            },
            ResolveCase {
                name: "empty ext returns None",
                input: json!({"ext": ""}),
                expected: None,
            },
            ResolveCase {
                name: "query with path constraint",
                input: json!({"query": "foo", "path": "src"}),
                expected: Some("foo src/"),
            },
            ResolveCase {
                name: "query with ext constraint",
                input: json!({"query": "foo", "ext": "rs"}),
                expected: Some("foo *.rs"),
            },
            ResolveCase {
                name: "query with path and ext constraints",
                input: json!({"query": "foo", "path": "src", "ext": "rs"}),
                expected: Some("foo src/ *.rs"),
            },
            ResolveCase {
                name: "path and ext without explicit query",
                input: json!({"path": "src", "ext": "rs"}),
                expected: Some("src/ *.rs"),
            },
            ResolveCase {
                name: "no query components returns None",
                input: json!({}),
                expected: None,
            },
            ResolveCase {
                name: "explicit empty query string returns None",
                input: json!({"query": ""}),
                expected: None,
            },
            ResolveCase {
                name: "empty query with path returns path constraint only",
                input: json!({"query": "", "path": "src"}),
                expected: Some("src/"),
            },
            ResolveCase {
                name: "empty query with ext returns ext constraint only",
                input: json!({"query": "", "ext": "rs"}),
                expected: Some("*.rs"),
            },
            ResolveCase {
                name: "non-string query returns None",
                input: json!({"query": 42}),
                expected: None,
            },
            ResolveCase {
                name: "non-string path silently skipped, query still resolves",
                input: json!({"query": "foo", "path": 42}),
                expected: Some("foo"),
            },
            ResolveCase {
                name: "non-string ext silently skipped, query still resolves",
                input: json!({"query": "foo", "ext": true}),
                expected: Some("foo"),
            },
        ];
        for c in &cases {
            assert_resolve(&c.input, c.expected, c.name);
        }
    }

    #[test]
    fn sink_lines_cases() {
        assert_eq!(sink_lines(b"one\ntwo\n"), vec!["one", "two"]);
        assert_eq!(sink_lines(b"one\ntwo"), vec!["one", "two"]);
        assert_eq!(sink_lines(b"one\r\ntwo\r\n"), vec!["one", "two"]);
        assert_eq!(sink_lines(b"only"), vec!["only"]);
    }

    #[test]
    fn under_prefix_cases() {
        let root = Path::new("/ws");
        assert!(under_prefix(root, Path::new("/ws"), "src/tools"));
        assert!(under_prefix(root, Path::new("/ws/src"), "src/tools"));
        assert!(under_prefix(root, Path::new("/ws/src/tools"), "src/tools"));
        assert!(under_prefix(
            root,
            Path::new("/ws/src/tools/x.rs"),
            "src/tools"
        ));
        assert!(!under_prefix(root, Path::new("/ws/docs"), "src/tools"));
        assert!(!under_prefix(
            root,
            Path::new("/ws/src/tools.rs"),
            "src/tools"
        ));
        assert!(!under_prefix(root, Path::new("/ws/src/tool"), "src/tools"));
    }

    fn hit(line: u64) -> Hit {
        Hit {
            before: Vec::new(),
            lines: vec![(line, format!("line {line}"))],
            after: Vec::new(),
        }
    }

    fn file(path: &str, lines: &[u64]) -> FileHits {
        FileHits {
            path: path.to_string(),
            hits: lines.iter().copied().map(hit).collect(),
        }
    }

    #[test]
    fn cap_hits_keeps_the_limit_and_drops_emptied_files() {
        let mut files = vec![file("a.rs", &[1, 2, 3]), file("b.rs", &[4, 5, 6])];
        assert_eq!(cap_hits(&mut files, 4), 4);
        assert_eq!(files.len(), 2);
        assert_eq!(files[0].hits.len(), 3);
        assert_eq!(files[1].hits.len(), 1);

        let mut files = vec![file("a.rs", &[1, 2, 3]), file("b.rs", &[4, 5, 6])];
        assert_eq!(cap_hits(&mut files, 3), 3);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path, "a.rs");

        let mut files = vec![file("a.rs", &[1])];
        assert_eq!(cap_hits(&mut files, 50), 1);
        assert_eq!(files[0].hits.len(), 1);
    }

    #[test]
    fn cut_line_cases() {
        assert_eq!(cut_line(10, 10, false, "matches"), "");
        assert_eq!(
            cut_line(50, 213, false, "matches"),
            "\nshowing 50 of 213 matches"
        );
        assert_eq!(
            cut_line(50, 5000, true, "matches"),
            "\nshowing 50 of 5000+ matches"
        );
    }

    #[test]
    fn render_hits_uses_the_path_line_text_shape() {
        let mut with_context = hit(2);
        with_context.before = vec![(1, "before".to_string())];
        with_context.after = vec![(3, "after".to_string())];
        let files = vec![
            FileHits {
                path: "src/a.rs".to_string(),
                hits: vec![with_context],
            },
            file("src/b.rs", &[9]),
        ];
        assert_eq!(
            render_hits(&files),
            concat!(
                "src/a.rs-1-before\n",
                "src/a.rs:2:line 2\n",
                "src/a.rs-3-after\n",
                "\n",
                "src/b.rs:9:line 9\n",
            )
        );
    }

    #[test]
    fn exact_search_spans_lines_and_numbers_them() {
        let (_dir, root) = crate::util::test::temp_workspace_path(&[
            ("a.rs", b"fn one() {\n    let x = 1;\n}\n"),
            ("nested/b.rs", b"alpha\nbeta\n"),
            ("notes.txt", b"alpha\nbeta\n"),
        ]);

        let (files, searched) = exact_search(&root, "alpha\\s+beta", true, 0, None, None).unwrap();
        assert_eq!(searched, 3);
        let mut paths: Vec<&str> = files.iter().map(|file| file.path.as_str()).collect();
        paths.sort_unstable();
        assert_eq!(paths, vec!["nested/b.rs", "notes.txt"]);
        // A match across the line break reports both lines with their own numbers.
        let nested = files
            .iter()
            .find(|file| file.path == "nested/b.rs")
            .unwrap();
        assert_eq!(
            nested.hits[0].lines,
            vec![(1, "alpha".to_string()), (2, "beta".to_string())]
        );
    }

    #[test]
    fn exact_search_reports_context_and_honours_the_filters() {
        let (_dir, root) = crate::util::test::temp_workspace_path(&[
            ("a.rs", b"one\ntwo\nthree\n"),
            ("nested/b.rs", b"one\ntwo\nthree\n"),
        ]);

        let (files, _) = exact_search(&root, "two", true, 1, None, None).unwrap();
        assert_eq!(files.len(), 2);
        let hit = &files[0].hits[0];
        assert_eq!(hit.lines, vec![(2, "two".to_string())]);
        assert_eq!(hit.before, vec![(1, "one".to_string())]);
        assert_eq!(hit.after, vec![(3, "three".to_string())]);

        let (files, _) = exact_search(&root, "two", true, 0, Some("nested"), None).unwrap();
        assert_eq!(
            files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["nested/b.rs"]
        );

        let (files, _) = exact_search(&root, "two", true, 0, None, Some("rs")).unwrap();
        assert_eq!(files.len(), 2);
        let (files, _) = exact_search(&root, "two", true, 0, None, Some("txt")).unwrap();
        assert!(files.is_empty());
    }

    #[test]
    fn an_invalid_pattern_is_a_usage_error() {
        let err = build_exact_matcher("foo(", true).unwrap_err().to_string();
        assert!(err.starts_with("usage: "), "got: {err}");
        assert!(build_exact_matcher("foo", true).is_ok());
    }

    #[test]
    fn render_fuzzy_labels_the_two_sections() {
        let names = vec!["src/a.rs".to_string()];
        let contents = vec![file("src/b.rs", &[9])];
        assert_eq!(
            render_fuzzy(&names, &contents),
            concat!(
                "── file names ──\n",
                "src/a.rs\n",
                "\n",
                "── contents ──\n",
                "src/b.rs:9:line 9\n",
            )
        );
        assert_eq!(render_fuzzy(&names, &[]), "── file names ──\nsrc/a.rs\n");
        assert_eq!(
            render_fuzzy(&[], &contents),
            "── contents ──\nsrc/b.rs:9:line 9\n"
        );
    }

    /// A compaction dump under `compactions/` is ordinary searchable material in both modes, in
    /// a git workspace and outside one, with no search exception.
    #[tokio::test]
    async fn compaction_dumps_are_found_in_both_modes_and_worktrees() {
        crate::workspace_index::init_global();
        for (suffix, git) in [("nongit", false), ("git", true)] {
            let dir = tempfile::TempDir::new().unwrap();
            let root = dir.path();
            if git {
                crate::util::test::init_git_repo(root);
            }
            let dumps = root.join(crate::users::COMPACTIONS_DIR);
            std::fs::create_dir_all(&dumps).unwrap();
            std::fs::write(
                dumps.join("compaction-agent-000-1.md"),
                "=== user ===\nunmistakable compaction dump marker\n",
            )
            .unwrap();
            let name = format!("compaction_search_{suffix}_{}", std::process::id());
            let path = root.to_string_lossy().into_owned();
            let ws = crate::workspace::test_ws_named(&path, &name);
            let entry = resolve_workspace_engine(&ws).await.expect("engine ready");
            let picker = entry.picker.clone();
            tokio::task::spawn_blocking(move || {
                assert!(
                    picker.wait_for_indexing_complete(std::time::Duration::from_secs(30)),
                    "the index should finish building"
                );
            })
            .await
            .unwrap();

            let fuzzy = SearchTool::fuzzy(&ws, "unmistakable", 20, false, 0)
                .await
                .expect("fuzzy search");
            assert!(
                fuzzy.contains("compactions/compaction-agent-000-1.md"),
                "{suffix} fuzzy: {fuzzy}"
            );
            let exact = SearchTool::exact(
                &ws,
                "unmistakable compaction dump marker",
                20,
                false,
                0,
                None,
                None,
            )
            .await
            .expect("exact search");
            assert!(
                exact.contains("compactions/compaction-agent-000-1.md"),
                "{suffix} exact: {exact}"
            );
            crate::workspace_index::remove_engine(&name);
        }
    }

    #[tokio::test]
    async fn plans_bound_search_finds_plan_files_and_never_names_the_internal_key() {
        crate::util::test::init_test_stores().await;
        let dir = tempfile::TempDir::new().unwrap();
        let name = format!("plans_search_{}", crate::generate_id());
        let ws = crate::workspace::test_ws_named(&dir.path().to_string_lossy(), &name);
        let root = crate::plans::ensure(&name).await.unwrap();
        std::fs::write(root.join("draft_plan.md"), "unmistakable plan marker\n").unwrap();
        let plans_ws = crate::plans::workspace(&ws).expect("plans workspace");
        let entry = resolve_workspace_engine(&plans_ws)
            .await
            .expect("plans engine ready");
        let picker = entry.picker.clone();
        tokio::task::spawn_blocking(move || {
            assert!(
                picker.wait_for_indexing_complete(std::time::Duration::from_secs(30)),
                "the plans index should finish building"
            );
        })
        .await
        .unwrap();

        let fuzzy = SearchTool::fuzzy(&plans_ws, "unmistakable", 20, false, 0)
            .await
            .expect("fuzzy search");
        assert!(fuzzy.contains("draft_plan.md"), "{fuzzy}");
        let exact = SearchTool::exact(
            &plans_ws,
            "unmistakable plan marker",
            20,
            false,
            0,
            None,
            None,
        )
        .await
        .expect("exact search");
        assert!(exact.contains("draft_plan.md"), "{exact}");
        let none = SearchTool::exact(
            &plans_ws,
            "absent_marker_never_present",
            20,
            false,
            0,
            None,
            None,
        )
        .await
        .expect("exact no-match");
        assert!(none.contains("the plans folder of"), "{none}");
        assert!(!none.contains("plans:"), "{none}");
        crate::plans::remove(&name).await.unwrap();
    }
}
