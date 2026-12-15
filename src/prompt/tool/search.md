Search the workspace files. `mode` is `fuzzy` (default) or `exact`, and nothing else.

`fuzzy` tolerates misspellings and partial words, and answers over file names and file contents alike in one pass. `exact` takes a regular expression — a plain literal is a valid pattern — matches it against file contents, and can span lines: `^`/`$` anchor lines and `(?s)` lets `.` cross them.

Narrow with `path` (a relative prefix, e.g. `src/tools`) and `ext` (e.g. `rs`); a fuzzy query may also carry inline `*.rs`/`src/` constraints. `case_sensitive` defaults to true, false is smart-case. `context_lines` adds surrounding lines to content matches, and `max_results` caps the answer at 50 by default, 500 at most.

There is no ranking, score, paging or cursor: results arrive in no promised order, and an answer the cap cut says how many of the matches it showed.
