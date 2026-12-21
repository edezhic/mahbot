# search — reference

{{search_scope}}## Arguments

- `mode` — `fuzzy` (default) or `exact`. These two only; any other value is a usage error.
- `query` — what to look for. `fuzzy`: text, with misspellings and partial words tolerated; may carry inline `*.rs`/`src/` constraints. `exact`: a regular expression, a plain literal included. In `fuzzy` it may be omitted when `path`/`ext` alone say enough.
- `path` — a path filter: a relative prefix, e.g. `src/tools`. In `fuzzy` it is added to the query as the `src/tools/` constraint.
- `ext` — a file-extension filter; `rs`, `.rs` and `*.rs` all mean the same.
- `case_sensitive` — default true; false is smart-case, insensitive while the pattern is all lowercase.
- `context_lines` — lines of context before and after each content match, default 0.
- `max_results` — maximum results, default 50, max 500.

## Modes

- `fuzzy` searches file names and file contents in one answer: a `── file names ──` section lists matching paths, a `── contents ──` section lists the `path:line:text` matches. Typos, partial names and unsure spelling are fine.
- `exact` searches file contents with a regular expression and can span lines: `foo\s+bar` matches across a line break, `^`/`$` anchor lines, and `(?s)` makes `.` cross them. Lookaround (`(?=…)`, `(?!…)`, `(?<=…)`, `(?<!…)`) is refused; reformulate without it. An invalid pattern is a usage error, not a silent literal match.

## Results

- Content matches are `path:line:text`; context lines are `path-line-text`; files are separated by a blank line.
- There is no ranking and no score: the order results come back in is not promised.
- There is no paging and no cursor — no `offset`, no `next_file_offset`. Narrow the query instead.
- An answer cut by `max_results` ends with `showing 50 of 213 matches` (or `results` in `fuzzy` mode), so a short answer never hides how much it left out.
- A zero-result answer prints a `── diagnostics ──` block naming the cause and the fix.
- An unknown parameter is reported in a `── note ──` block with the valid names.
