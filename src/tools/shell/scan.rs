//! Frozen shell text-scanning helpers shared by out-of-scope consumers (grep engine, output
//! segmentation, the plan runner's redirects) and the read-only guard's keep-set predicates. They
//! are frozen: the AST-based guard uses them only on words rebuilt from the syntax tree.

use super::track_char_context;

pub(super) fn strip_outer_quotes(word: &str) -> Option<(&str, bool)> {
    let bytes = word.as_bytes();
    if word.len() >= 2
        && matches!(bytes[0], b'\'' | b'"')
        && matches!(bytes[word.len() - 1], b'\'' | b'"')
    {
        let open = bytes[0];
        let close = bytes[word.len() - 1];
        if open != close {
            return None; // mixed quotes: `'..."`
        }
        let inner = &word[1..word.len() - 1];
        if inner.contains(open as char) {
            return None; // unbalanced inside: `"a"b"`
        }
        return Some((inner, open == b'\''));
    }
    if word.contains(['\'', '"']) {
        return None;
    }
    Some((word, false))
}

pub(super) fn strip_quoted_word(word: &str) -> &str {
    strip_outer_quotes(word).map_or(word, |(c, _)| c)
}

/// The null device in the spellings cmd.exe accepts, case-insensitively: `nul`, `nul:`, `nul.txt` —
/// any `:…` suffix and `.…` extension dropped, quoted or bare. A separator cmd does not interpret
/// makes it an ordinary path: cmd quotes only with `"`, so a single-quoted `nul` is not a spelling
/// cmd delivers.
pub(super) fn is_null_device(target: &str) -> bool {
    let Some((word, single)) = strip_outer_quotes(target) else {
        return false;
    };
    if single || word.is_empty() || word.contains(['\\', '/']) {
        return false;
    }
    let name = word.split(':').next().unwrap_or_default();
    let name = name.split('.').next().unwrap_or_default();
    name.eq_ignore_ascii_case("nul")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CdScan<'a> {
    Target(&'a str, usize),
    Bare,
    BadOption,
}

/// Skip `cd` option flags (`-P`/`-L`/`--`) and return the quote-stripped target plus the index
/// after it. Option detection uses the raw word; `-` alone is `$OLDPWD`. Call sites fail closed on
/// `Bare` and `BadOption`.
pub(super) fn cd_target_after_options<'a>(words: &[&'a str], start: usize) -> CdScan<'a> {
    let mut i = start;
    let mut options_ended = false;
    loop {
        let Some(w) = words.get(i) else {
            return CdScan::Bare;
        };
        if !options_ended && w.starts_with('-') && *w != "-" {
            if *w == "--" {
                options_ended = true;
            } else if !w[1..].bytes().all(|b| matches!(b, b'P' | b'L')) {
                return CdScan::BadOption;
            }
            i += 1;
            continue;
        }
        return CdScan::Target(strip_quoted_word(w), i + 1);
    }
}

fn skip_to_next_line(i: &mut usize, chars: &[(usize, char)]) {
    while *i < chars.len() && chars[*i].1 != '\n' {
        *i += 1;
    }
    if *i < chars.len() {
        *i += 1;
    }
}

/// True when `<<` at `i` (outside quotes) starts a heredoc whose body must be stripped, bare or
/// fd-prefixed. `<<<` is a herestring: read as a heredoc it would swallow everything after it,
/// including a real redirect (a live-reproduced bypass).
fn is_heredoc_start(chars: &[(usize, char)], i: usize) -> bool {
    let bare = chars[i].1 == '<' && chars.get(i + 1).is_some_and(|(_, c)| *c == '<');
    let fd_prefixed = chars[i].1.is_ascii_digit()
        && chars.get(i + 1).is_some_and(|(_, c)| *c == '<')
        && chars.get(i + 2).is_some_and(|(_, c)| *c == '<');
    if !bare && !fd_prefixed {
        return false;
    }
    let herestring_start = if fd_prefixed { i + 3 } else { i + 2 };
    chars.get(herestring_start).is_none_or(|(_, c)| *c != '<')
}

/// True when `<<<` at `i` starts a herestring, bare or fd-prefixed: no body, but its operator must
/// be skipped so its second `<` is not read as a heredoc.
fn is_herestring_start(chars: &[(usize, char)], i: usize) -> bool {
    let bare = chars[i].1 == '<'
        && chars.get(i + 1).is_some_and(|(_, c)| *c == '<')
        && chars.get(i + 2).is_some_and(|(_, c)| *c == '<');
    let fd_prefixed = chars[i].1.is_ascii_digit()
        && chars.get(i + 1).is_some_and(|(_, c)| *c == '<')
        && chars.get(i + 2).is_some_and(|(_, c)| *c == '<')
        && chars.get(i + 3).is_some_and(|(_, c)| *c == '<');
    bare || fd_prefixed
}

/// True when the line at `line_start` is the terminator for `delimiter`. `<<-` strips ALL leading
/// tabs (bash strips every one); a regular heredoc allows none. The delimiter must end the line or
/// be followed by CR.
fn heredoc_terminator_matches(
    command: &str,
    line_start: usize,
    delimiter: &str,
    strip_tabs: bool,
) -> bool {
    let rest = &command[line_start..];
    let candidate = if strip_tabs {
        rest.trim_start_matches('\t')
    } else {
        rest
    };
    match candidate.strip_prefix(delimiter) {
        Some(after) => after.is_empty() || after.starts_with('\r') || after.starts_with('\n'),
        None => false,
    }
}

/// Remove heredoc bodies so redirect operators inside them are not scanned.
///
/// # Security invariant
///
/// `<<` outside quotes must be told from `<<` inside them: a quoted `<<` read as a heredoc removes
/// everything after it from the scan string, so a later redirect scan misses the redirect — a
/// false-negative bypass. Two regions stay scanned, or a write command could hide: the tail of the
/// delimiter line (`cat <<EOF > workspace_file`) and the lines after the terminator.
///
/// The marker becomes a space so the string stays well-formed. Command substitutions inside
/// UNQUOTED bodies are emitted as spans, since bash runs `$(touch x)` in `cat <<EOF\n$(touch
/// x)\nEOF`; a quoted delimiter (`<<'EOF'`) is literal, so nothing is emitted for it. Multiple
/// heredocs on one line are tracked and consumed in declaration order.
///
/// Known limitation: a body containing the delimiter within quotes ends early.
pub(super) fn strip_heredoc_bodies(command: &str) -> String {
    let chars: Vec<(usize, char)> = command.char_indices().collect();
    let mut out = String::with_capacity(command.len());
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = 0;

    // Pending heredocs declared on the current line, in order: (delimiter, strip-tabs,
    // body-expands). The last is true for an unquoted delimiter, whose body bash expands.
    let mut queue: Vec<(String, bool, bool)> = Vec::new();
    let mut skipping_body = false;

    while i < chars.len() {
        if !queue.is_empty() && skipping_body {
            let line_start = chars[i].0;
            if heredoc_terminator_matches(command, line_start, &queue[0].0, queue[0].1) {
                // Skip to the terminator's line ending so the newline is emitted and the line after
                // it stays scanned. The terminator may be preceded by tabs under `<<-` and its
                // delimiter may contain metacharacters, so it need not start at `line_start`.
                let line_end = command[line_start..]
                    .find('\n')
                    .map_or(command.len(), |off| line_start + off);
                i = chars
                    .iter()
                    .position(|(byte, _)| *byte >= line_end)
                    .unwrap_or(chars.len());
                queue.remove(0);
                if queue.is_empty() {
                    skipping_body = false;
                }
                continue;
            }
            if queue[0].2 {
                let line_end = command[line_start..]
                    .find('\n')
                    .map_or(command.len(), |off| line_start + off);
                if emit_body_substitutions(&command[line_start..line_end], &mut out)
                    && line_end < command.len()
                {
                    out.push('\n');
                }
            }
            skip_to_next_line(&mut i, &chars);
            continue;
        }

        // After a marker the rest of the line stays scanned (a redirect there is a real write
        // target) and may declare more heredocs; once the line ends, bodies are skipped.
        if !queue.is_empty() && chars[i].1 == '\n' {
            out.push('\n');
            i += 1;
            skipping_body = true;
            continue;
        }

        if !track_char_context(chars[i].1, &mut in_single, &mut in_double, &mut escaped) {
            out.push(chars[i].1);
            i += 1;
            continue;
        }
        if is_herestring_start(&chars, i) {
            i = emit_herestring(&chars, i, &mut out);
            continue;
        }
        if is_heredoc_start(&chars, i) {
            match consume_heredoc_marker(command, &chars, i, &mut out, &mut queue) {
                Some(next) => i = next,
                None => break, // dangling `<<` at end of input
            }
            continue;
        }
        out.push(chars[i].1);
        i += 1;
    }

    out
}

/// Consume a heredoc marker at `i` (bare `<<` or fd-prefixed), parse its delimiter and push it onto
/// `queue`, replacing the marker with a space so the line's tail stays scannable. `None` for a
/// dangling `<<`. The one place the marker grammar lives.
fn consume_heredoc_marker(
    command: &str,
    chars: &[(usize, char)],
    mut i: usize,
    out: &mut String,
    queue: &mut Vec<(String, bool, bool)>,
) -> Option<usize> {
    out.push(' ');
    if chars[i].1.is_ascii_digit() {
        i += 1; // fd-prefixed heredoc (`3<<EOF`)
    }
    i += 2;
    while i < chars.len() && chars[i].1.is_whitespace() {
        i += 1;
    }
    let mut strip_tabs = false;
    if i < chars.len() && chars[i].1 == '-' {
        strip_tabs = true;
        i += 1;
    }
    while i < chars.len() && chars[i].1.is_whitespace() {
        i += 1;
    }
    if i >= chars.len() {
        return None; // dangling `<<` at end of input — nothing to strip
    }
    let (delimiter, delim_end, quoted) = parse_heredoc_delimiter(command, chars[i].0);
    queue.push((delimiter, strip_tabs, !quoted));
    Some(
        chars
            .iter()
            .position(|(byte, _)| *byte >= delim_end)
            .unwrap_or(chars.len()),
    )
}

fn emit_herestring(chars: &[(usize, char)], i: usize, out: &mut String) -> usize {
    let skip = if chars[i].1.is_ascii_digit() { 4 } else { 3 };
    for c in &chars[i..i + skip] {
        out.push(c.1);
    }
    i + skip
}

/// Emit command-substitution spans from an unquoted heredoc body line, so they stay scanned: bash
/// runs `$(touch x)` in `cat <<EOF\n$(touch x)\nEOF`, so stripping the body would hide the
/// mutation. A quoted delimiter makes it literal, and a backslash escape (`\$`, `` \` ``, `\\`)
/// prevents expansion. `true` when a span was emitted.
fn emit_body_substitutions(line: &str, out: &mut String) -> bool {
    let mut emitted = false;
    let mut j = 0;
    while j < line.len() {
        let c = line[j..].chars().next().expect("j < line.len()");
        if c == '\\' {
            j += c.len_utf8();
            if j < line.len() {
                j += line[j..].chars().next().expect("j < line.len()").len_utf8();
            }
            continue;
        }
        if let Some((_, next)) = substitution_span(line, j) {
            out.push_str(&line[j..next]);
            j = next;
            emitted = true;
            continue;
        }
        j += c.len_utf8();
    }
    emitted
}

/// Parse a heredoc delimiter at `start`: `(delimiter, end_byte, was_quoted)`. A quoted delimiter
/// makes the body literal — no expansion.
fn parse_heredoc_delimiter(command: &str, start: usize) -> (String, usize, bool) {
    let rest = &command[start..];
    if let Some(rest) = rest.strip_prefix('\'') {
        if let Some(end) = rest.find('\'') {
            let delim = &rest[..end];
            return (delim.to_string(), start + 1 + end + 1, true);
        }
    } else if let Some(rest) = rest.strip_prefix('"')
        && let Some(end) = rest.find('"')
    {
        let delim = &rest[..end];
        return (delim.to_string(), start + 1 + end + 1, true);
    }
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, '<' | '>' | '&' | ';' | '|' | '(' | ')'))
        .unwrap_or(rest.len());
    (rest[..end].to_string(), start + end, false)
}

/// The byte after the close paren bringing `initial_depth` to 0, quote- and escape-aware: every
/// unquoted paren nests, so `$(( (a) * (b) ))` and `$( (echo hi) )` close correctly. `None` when
/// unterminated (fail-closed).
fn find_paren_close(s: &str, from: usize, initial_depth: usize) -> Option<usize> {
    let mut depth = initial_depth;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = from;
    while i < s.len() {
        let c = s[i..].chars().next().expect("i < s.len()");
        if !track_char_context(c, &mut in_single, &mut in_double, &mut escaped) {
            i += c.len_utf8();
            continue;
        }
        if c == '(' {
            depth += 1;
        } else if c == ')' {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
        i += c.len_utf8();
    }
    None
}

fn find_substitution_end(s: &str, start: usize) -> (&str, usize) {
    match find_paren_close(s, start, 1) {
        Some(end) => (&s[start..end - 1], end),
        None => (&s[start..], s.len()),
    }
}

/// The content and the index after the closing backtick, handling `\`` escapes. Unterminated
/// backticks return the rest as content (validated anyway).
fn find_backtick_end(s: &str, start: usize) -> (&str, usize) {
    let mut i = start;
    while i < s.len() {
        let c = s[i..].chars().next().expect("i < s.len()");
        if c == '\\' {
            i += c.len_utf8();
            if i < s.len() {
                i += s[i..].chars().next().expect("i < s.len()").len_utf8();
            }
            continue;
        }
        if c == '`' {
            return (&s[start..i], i + 1);
        }
        i += c.len_utf8();
    }
    (&s[start..], s.len())
}

/// The matching `}` for a `${...}` whose `{` is at `i + 1`. Bash closes at the first `}` outside a
/// nested span (verified: `${x:-{a} rm f}` ends after `{a`), and the check is quote-gated:
/// `${x:-"a}b"}` closes at the final `}`. Unterminated expansions return the rest.
fn find_parameter_end(s: &str, i: usize) -> (&str, usize) {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut k = i + 2;
    while k < s.len() {
        let c = s[k..].chars().next().expect("k < s.len()");
        if !escaped
            && !in_single
            && let Some((_, next)) = any_substitution_span(s, k, in_double)
        {
            k = next;
            continue;
        }
        if !track_char_context(c, &mut in_single, &mut in_double, &mut escaped) {
            k += c.len_utf8();
            continue;
        }
        if c == '}' {
            return (&s[i + 2..k], k + 1);
        }
        k += c.len_utf8();
    }
    (&s[i + 2..], s.len())
}

/// The span of a substitution whose introducer is at `i` (`$(`, backtick, `${`): `(content,
/// index_after_close)`, content starting after the introducer.
pub(super) fn substitution_span(s: &str, i: usize) -> Option<(&str, usize)> {
    let b = s.as_bytes();
    if b.get(i) == Some(&b'$') && b.get(i + 1) == Some(&b'(') {
        Some(find_substitution_end(s, i + 2))
    } else if b.get(i) == Some(&b'`') {
        Some(find_backtick_end(s, i + 1))
    } else if b.get(i) == Some(&b'$') && b.get(i + 1) == Some(&b'{') {
        Some(find_parameter_end(s, i))
    } else {
        None
    }
}

/// [`substitution_span`] plus unquoted `<(cmd)`/`>(cmd)`; `in_double` gates them, since bash keeps
/// a quoted one literal. Unterminated spans return the rest.
fn any_substitution_span(s: &str, i: usize, in_double: bool) -> Option<(&str, usize)> {
    if let Some(span) = substitution_span(s, i) {
        return Some(span);
    }
    let b = s.as_bytes();
    if !in_double
        && (b.get(i) == Some(&b'<') || b.get(i) == Some(&b'>'))
        && b.get(i + 1) == Some(&b'(')
    {
        let end = find_paren_close(s, i + 2, 1).unwrap_or(s.len());
        let content = if end == s.len() {
            &s[i + 2..]
        } else {
            &s[i + 2..end - 1]
        };
        return Some((content, end));
    }
    None
}

/// Walk `s` once with quote/escape context, calling `visit(span, content, end, in_double)` for
/// every `$(...)`, `` `...` ``, `${...}` and — unquoted only — `<(cmd)`/`>(cmd)`. `span` includes
/// the introducer and closing delimiter (or the rest when unterminated), `content` excludes them,
/// `in_double` is the state at the span start (quoted expansions concatenate, unquoted
/// field-split). Escaped and single-quoted introducers are literal; `false` from `visit` stops.
/// This is the shared span-syntax scan behind the guard's predicates, so the syntax cannot drift.
/// The word tokenizer and the bare-`$var` detector walk separately: they traverse for word
/// boundaries and unbraced `$` starts, not for spans.
pub(super) fn for_each_substitution(
    s: &str,
    mut visit: impl FnMut(&str, &str, usize, bool) -> bool,
) {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut i = 0;
    while i < s.len() {
        let c = s[i..].chars().next().expect("i < s.len()");
        // Detect substitution starts before the quote-state skip: they run inside double quotes
        // (`"$(...)"`) but are literal inside single quotes or after an escape backslash.
        if !escaped
            && !in_single
            && let Some((content, next)) = any_substitution_span(s, i, in_double)
        {
            if !visit(&s[i..next], content, next, in_double) {
                return;
            }
            i = next;
            continue;
        }
        if !track_char_context(c, &mut in_single, &mut in_double, &mut escaped) {
            i += c.len_utf8();
            continue;
        }
        i += c.len_utf8();
    }
}

/// True when `w` is digits then one `>` or `<` and nothing else (`2>`, `10>`); `2>/dev/null` and
/// `2>&1` do not match.
fn is_digit_suffix_redirect(w: &str, op: u8) -> bool {
    let bytes = w.as_bytes();
    if bytes.len() < 2 || !bytes[0].is_ascii_digit() || bytes[bytes.len() - 1] != op {
        return false;
    }
    bytes[..bytes.len() - 1].iter().all(u8::is_ascii_digit)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TokenKind {
    Regular,
    Redirect { needs_target: bool },
}

/// Classify a whitespace-split token as a redirect operator: [`TokenKind::Redirect`] with
/// `needs_target`, or [`TokenKind::Regular`]. Heredoc markers classify as self-contained; the guard
/// only sees stripped segments, so that is defensive.
///
/// # Ordering invariants
///
/// Exact-match checks for `>&` and `&>`/`&>>` MUST precede the pattern checks, or `>&` reads as a
/// self-contained token and `&>` as a regular word.
pub(super) fn classify_shell_token(w: &str) -> TokenKind {
    match w {
        ">" | ">&" | ">>" | ">|" | "<" | "<&" | "<>" | "&>" | "&>>" => {
            return TokenKind::Redirect { needs_target: true };
        }
        "2>&1" | "1>&2" => {
            return TokenKind::Redirect {
                needs_target: false,
            };
        }
        _ => {}
    }

    // A herestring has no body: it consumes the next word. Read as a heredoc, the caller would skip
    // everything after it and hide a real redirect.
    if w.starts_with("<<<")
        || (w.len() > 3 && w.as_bytes()[0].is_ascii_digit() && w.ends_with("<<<"))
    {
        return TokenKind::Redirect { needs_target: true };
    }

    if is_digit_suffix_redirect(w, b'>') || is_digit_suffix_redirect(w, b'<') {
        return TokenKind::Redirect { needs_target: true };
    }

    if w.starts_with('>') || w.starts_with('<') {
        return TokenKind::Redirect {
            needs_target: false,
        };
    }

    if w.len() > 1 && w.as_bytes()[0].is_ascii_digit() && (w.contains('>') || w.contains('<')) {
        return TokenKind::Redirect {
            needs_target: false,
        };
    }

    if w.contains("&>") {
        return TokenKind::Redirect {
            needs_target: false,
        };
    }

    TokenKind::Regular
}

/// Split a command into words, keeping substitution spans whole even when they contain whitespace
/// or operators — bash treats each as part of ONE word. Quoted whitespace is not a boundary.
pub(super) fn split_words_keeping_substitutions(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    while i < s.len() {
        let c = s[i..].chars().next().expect("i < len");
        if !escaped
            && !in_single
            && let Some((_, next)) = any_substitution_span(s, i, in_double)
        {
            i = next;
            continue;
        }
        if !track_char_context(c, &mut in_single, &mut in_double, &mut escaped) {
            i += c.len_utf8();
            continue;
        }
        if c.is_whitespace() {
            if start < i {
                out.push(&s[start..i]);
            }
            i += c.len_utf8();
            start = i;
            continue;
        }
        i += c.len_utf8();
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}
