//! Windows (`cmd.exe`) command model of the transparent grep interception.
//!
//! Compiled on every platform and driven by the runtime platform value
//! ([`crate::tools::shell::SHELL_PLATFORM`]): the parent reads a command string exactly as `cmd.exe
//! /C` would split, quote and dispatch it.
//!
//! `sh -c` and `cmd.exe /C` disagree on nearly every token: `&` separates commands for cmd and
//! backgrounds for sh; `;` separates for sh and is ordinary text for cmd; `^` escapes and `(...)`
//! groups for cmd; only `"` quotes, `""` being a literal quote inside a span, while `'` and `\` are
//! ordinary. No unix reading ever runs on a Windows string.
//!
//! The hand-off: cmd.exe caps its command line at 8191 UTF-16 code units and re-parses it, so a
//! served member passes its spec through a scratch file under the private temp root
//! ([`scratch_dir`]) named via [`SPEC_FILE_FLAG`], which the parent deletes when the call finishes.
//! The rewrite reaches cmd.exe as the `/C` argument in the extra quote pair it strips — `raw_arg`,
//! not `arg`. [`cmd_quote`] refuses a `%`, `!` or `"` in a path this process did not choose, which
//! cmd.exe rewrites even inside quotes. The narrower two-`%`-or-more reading
//! ([`has_percent_expansion`]) covers the agent's own search text, which rides the spec file.
//!
//! Everything the model cannot read is refused fail-closed, and `readonly/windows.rs` reads cmd.exe
//! with its own reader, so a rule change belongs in both places. [`fnmatch`] is pinned
//! differentially by `windows_fnmatch_parity`.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::tools::shell::scan::{self, CdScan};

use super::GrepWord;

pub(super) const SPEC_FILE_FLAG: &str = "--spec-file";

const SPEC_DIR: &str = "grep-engine";

/// True when the `&` at the cursor belongs to the redirect token before it (`2>&1`): a `&` directly
/// after `>` merges descriptors, so it never ends the member.
fn redirect_keeps_amp(before: &str) -> bool {
    before.ends_with('>')
}

/// Push the trimmed member of `current` onto `out`; `required` marks a member that must not be
/// empty.
fn flush(
    current: &mut String,
    out: &mut Vec<(String, String)>,
    conn: &str,
    required: bool,
) -> bool {
    let text = current.trim().to_string();
    current.clear();
    if text.is_empty() {
        return !required;
    }
    out.push((text, conn.to_string()));
    true
}

/// Split a command line the way `cmd.exe /C` does: on `&`, `&&`, `|`, `||`, returning `(segment,
/// following-connector)` pairs. `None` for a reading this model does not have: a `^`, a `(`/`)` or
/// a line break outside double quotes, an unbalanced `"`, or an empty member before a connector.
#[must_use]
pub(in crate::tools::shell) fn segment_command(command: &str) -> Option<Vec<(String, String)>> {
    let chars: Vec<char> = command.chars().collect();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut current = String::new();
    let mut in_double = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '"' {
            // `""` inside a quoted span is a literal quote, not a close+open.
            if in_double && chars.get(i + 1) == Some(&'"') {
                current.push_str("\"\"");
                i += 2;
                continue;
            }
            in_double = !in_double;
            current.push('"');
            i += 1;
            continue;
        }
        if in_double {
            current.push(c);
            i += 1;
            continue;
        }
        match c {
            // Unmodellable outside quotes (see the doc comment).
            '^' | '(' | ')' | '\n' => return None,
            '&' | '|' => {
                if c == '&' && redirect_keeps_amp(&current) {
                    current.push('&');
                    i += 1;
                    continue;
                }
                let doubled = chars.get(i + 1) == Some(&c);
                let conn = match (c, doubled) {
                    ('&', true) => "&&",
                    ('&', false) => "&",
                    ('|', true) => "||",
                    ('|', false) => "|",
                    _ => unreachable!("only `&` and `|` reach this arm"),
                };
                if !flush(&mut current, &mut out, conn, true) {
                    return None;
                }
                i += if doubled { 2 } else { 1 };
            }
            _ => {
                current.push(c);
                i += 1;
            }
        }
    }
    if in_double {
        return None;
    }
    flush(&mut current, &mut out, "", false);
    // A trailing connector leaves cmd.exe nothing after it: the unix segmenter's policy.
    if matches!(
        out.last().map(|(_, c)| c.as_str()),
        Some("&" | "&&" | "|" | "||")
    ) {
        return None;
    }
    Some(out)
}

/// True when a `;` appears outside double quotes: cmd.exe never splits a command on it.
#[must_use]
pub(super) fn unquoted_semicolon(command: &str) -> bool {
    let mut in_double = false;
    let mut chars = command.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_double && chars.peek() == Some(&'"') {
                chars.next();
                continue;
            }
            in_double = !in_double;
            continue;
        }
        if !in_double && c == ';' {
            return true;
        }
    }
    false
}

/// The delivered text of a word: the inner text of a balanced quote pair, `None` for an unbalanced
/// `"`.
fn strip_double_quotes(word: &str) -> Option<&str> {
    if let Some(inner) = word.strip_circumfix('"', '"') {
        return (!inner.contains('"')).then_some(inner);
    }
    (!word.contains('"')).then_some(word)
}

/// The key cmd.exe's own dispatch matches a verb word on: its delivered text, lower-cased, with a
/// trailing `.exe` folded away, so `GREP`, `Grep.EXE` and `grep` are one verb.
#[must_use]
pub(in crate::tools::shell) fn verb_key(word: &str) -> Option<String> {
    let word = strip_double_quotes(word)?;
    // Fold a `.exe` suffix in any case (`Grep.EXE`), one ASCII extension only.
    let bytes = word.as_bytes();
    let stem = if bytes.len() >= 4 && bytes[bytes.len() - 4..].eq_ignore_ascii_case(b".exe") {
        &word[..word.len() - 4]
    } else {
        word
    };
    Some(stem.to_ascii_lowercase())
}

/// The grep family a command word names, or `None`. cmd.exe dispatches case-insensitively through
/// `PATHEXT`, so only `.exe` is folded; a path-qualified word names a file, not a dispatch.
#[must_use]
pub(super) fn grep_verb(word: &str) -> Option<&'static str> {
    let key = verb_key(word)?;
    if key.is_empty() || key.contains(['\\', '/']) {
        return None;
    }
    match key.as_str() {
        "grep" => Some("grep"),
        "egrep" => Some("egrep"),
        "fgrep" => Some("fgrep"),
        _ => None,
    }
}

fn flush_token(raw: &mut String, value: &mut String, out: &mut Vec<GrepWord>) {
    if raw.is_empty() {
        return;
    }
    let (redirect, needs_target) = match scan::classify_shell_token(raw) {
        scan::TokenKind::Regular => (false, false),
        scan::TokenKind::Redirect { needs_target } => (true, needs_target),
    };
    out.push(GrepWord {
        value: std::mem::take(value),
        raw: std::mem::take(raw),
        redirect,
        needs_target,
    });
}

/// cmd.exe's word splitting for one member: whitespace-separated, `"`-quoting with `""` as a
/// literal quote, and — unlike `sh` — no escape character, so `\` is ordinary and `'` does not
/// quote. The value keeps `$` and backticks literal; `%…%` is the caller's to fail closed on.
#[must_use]
pub(in crate::tools::shell) fn tokenize(segment: &str) -> Option<Vec<GrepWord>> {
    let mut out = Vec::new();
    let mut raw = String::new();
    let mut value = String::new();
    let mut in_double = false;
    let mut chars = segment.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_double && chars.peek() == Some(&'"') {
                chars.next();
                raw.push_str("\"\"");
                value.push('"');
                continue;
            }
            in_double = !in_double;
            raw.push('"');
            continue;
        }
        if !in_double && c.is_whitespace() {
            flush_token(&mut raw, &mut value, &mut out);
            continue;
        }
        raw.push(c);
        value.push(c);
    }
    if in_double {
        return None;
    }
    flush_token(&mut raw, &mut value, &mut out);
    Some(out)
}

/// True when `raw` carries an unquoted redirect operator after its first character (`x>out.txt`).
#[must_use]
pub(super) fn has_glued_redirect(raw: &str) -> bool {
    let mut in_quotes = false;
    for (at, c) in raw.char_indices() {
        match c {
            '"' => in_quotes = !in_quotes,
            '<' | '>' if !in_quotes && at > 0 => return true,
            _ => {}
        }
    }
    false
}

/// Unquote one raw word the way cmd.exe delivers it; idempotent on [`tokenize`].
#[must_use]
pub(in crate::tools::shell) fn unquote_word(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut in_double = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_double && chars.peek() == Some(&'"') {
                chars.next();
                out.push('"');
                continue;
            }
            in_double = !in_double;
            continue;
        }
        out.push(c);
    }
    out
}

/// Quote one argument for a cmd.exe command line. Inside a quoted argument cmd.exe stops treating
/// `&`, `|`, `<`, `>`, `^`, `(`, `)`, `;` and `=` as syntax, which is what makes `C:\Program Files
/// (x86)\…` servable. What it rewrites even inside quotes — `%`, `!`, the quote itself and a line
/// terminator — is refused fail-closed.
pub(super) fn cmd_quote(text: &str) -> Result<String, String> {
    let forbidden = ['%', '!', '"', '\n', '\r'];
    if let Some(bad) = text.chars().find(|c| forbidden.contains(c)) {
        return Err(format!("argument contains `{bad}`"));
    }
    Ok(format!("\"{text}\""))
}

/// Allocate the scratch path one served member's spec is written to: `<scratch
/// dir>/<pid>-<n>.json`.
pub(super) fn spec_file_path() -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    scratch_dir().join(format!(
        "{}-{}.json",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ))
}

/// The directory [`spec_file_path`] allocates in: [`crate::temp::shell_tmpdir`], or the process
/// test root under `cfg(test)`.
fn scratch_dir() -> PathBuf {
    #[cfg(test)]
    {
        crate::util::test::test_root().join(SPEC_DIR)
    }
    #[cfg(not(test))]
    {
        PathBuf::from(crate::temp::shell_tmpdir()).join(SPEC_DIR)
    }
}

/// Write one engine spec to its scratch path, creating the scratch directory if needed.
/// `create_new` refuses to follow a planted symlink. A leftover file is removed first, though one
/// that cannot be removed at all does refuse the member; the error is a rendered location, never an
/// errno the caller matches on.
pub(super) fn write_spec_file(path: &Path, json: &str) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let _ = fs::remove_file(path);
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(json.as_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// True when `word` is an absolute Windows spelling: a drive root, a UNC server/share or a
/// separator-rooted path. A drive-RELATIVE spelling (`C:x`) is not absolute.
#[must_use]
pub(super) fn is_absolute_word(word: &str) -> bool {
    word.starts_with(['\\', '/']) || drive_anchor(word).is_some()
}

/// Join a display path with `\` unless the prefix already ends with a separator.
#[must_use]
pub(super) fn join_display(prefix: &str, name: &str) -> String {
    if prefix.is_empty() || prefix.ends_with(['\\', '/']) {
        format!("{prefix}{name}")
    } else {
        format!("{prefix}\\{name}")
    }
}

/// The display path of a walked entry: the operand's own spelling with the entry's relative suffix.
#[must_use]
pub(super) fn traversal_display(root_display: &str, rel: &str) -> String {
    let root = root_display.trim_end_matches(['\\', '/']);
    let root = if root.is_empty() {
        root_display.get(..1).unwrap_or("")
    } else {
        root
    };
    join_display(root, rel)
}

/// The `\\server\share\` anchor of a UNC pattern, or `None` when it names no server/share.
fn unc_anchor(pattern: &str) -> Option<&str> {
    let rest = pattern
        .strip_prefix("\\\\")
        .or_else(|| pattern.strip_prefix("//"))?;
    let mut parts = rest.splitn(3, ['\\', '/']);
    let server = parts.next().filter(|s| !s.is_empty())?;
    let share = parts.next().filter(|s| !s.is_empty())?;
    parts.next()?; // no component path below the anchor
    // The anchor ends after the separator following the share.
    let len = server.len() + share.len() + 4;
    Some(&pattern[..len])
}

/// The `:` of a leading drive spelling — the one place the drive-letter test lives.
fn drive_colon(word: &str) -> Option<usize> {
    let bytes = word.as_bytes();
    (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':').then_some(1)
}

/// The `C:\`/`C:/` anchor of a drive-rooted pattern; `None` for a drive-RELATIVE spelling.
fn drive_anchor(pattern: &str) -> Option<&str> {
    let colon = drive_colon(pattern)?;
    if !matches!(pattern.as_bytes().get(colon + 1), Some(b'\\' | b'/')) {
        return None;
    }
    Some(&pattern[..colon + 2])
}

/// True for a drive-relative spelling (`C:foo`), which names the cwd of ANOTHER drive.
#[must_use]
pub(in crate::tools::shell) fn is_drive_relative(word: &str) -> bool {
    drive_colon(word).is_some() && drive_anchor(word).is_none()
}

/// Split a glob pattern into its walk-root prefix and the components below it. The prefix keeps the
/// anchor Windows resolves first — a drive, a UNC server/share or a rooted separator.
#[must_use]
pub(super) fn split_components(pattern: &str) -> Option<(String, Vec<String>)> {
    // A drive-relative spelling names the cwd of ANOTHER drive: no root to walk.
    if is_drive_relative(pattern) {
        return None;
    }
    let (prefix, rest) = if pattern.starts_with("\\\\") || pattern.starts_with("//") {
        // A `\\`/`//`-leading spelling is UNC: without a readable anchor, a rooted separator
        // resolves elsewhere.
        let anchor = unc_anchor(pattern)?;
        (anchor.to_string(), &pattern[anchor.len()..])
    } else if pattern.starts_with(['\\', '/']) {
        (pattern[..1].to_string(), &pattern[1..])
    } else if let Some(anchor) = drive_anchor(pattern) {
        (anchor.to_string(), &pattern[anchor.len()..])
    } else {
        (String::new(), pattern)
    };
    let comps: Vec<String> = rest
        .split(['\\', '/'])
        .filter(|c| !c.is_empty())
        .map(str::to_string)
        .collect();
    if comps.is_empty() {
        return None;
    }
    Some((prefix, comps))
}

/// True when the token carries a glob metacharacter (`*`, `?`, `[`) outside double quotes.
#[must_use]
pub(super) fn has_unquoted_glob(tok: &str) -> bool {
    let mut in_double = false;
    let mut chars = tok.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            if in_double && chars.peek() == Some(&'"') {
                chars.next();
                continue;
            }
            in_double = !in_double;
            continue;
        }
        if !in_double && matches!(c, '*' | '?' | '[') {
            return true;
        }
    }
    false
}

/// True when the word holds two or more `%` characters — the per-word approximation of cmd.exe's
/// `%…%` pairing, so `100%%` is refused too. A `cd` target stays verbatim in the rewrite and is
/// refused on the same over-refusing approximation. A lone `%` and every `!` are ordinary:
/// `cmd /C` runs with `/V:OFF`.
#[must_use]
pub(in crate::tools::shell) fn has_percent_expansion(word: &str) -> bool {
    word.matches('%').count() >= 2
}

/// Windows identity of two paths: case, separator spelling, verbatim prefix and a trailing
/// separator are insignificant, so byte equality is deliberately not the test — `cmd.exe` never
/// spells a path the way `fs::canonicalize` does.
#[must_use]
pub(in crate::tools::shell) fn same_spelling(a: &Path, b: &Path) -> bool {
    spelling_key(a) == spelling_key(b)
}

/// [`same_spelling`]'s comparison form: verbatim prefix stripped, `/` folded to `\`, separators
/// trimmed.
fn spelling_key(p: &Path) -> String {
    let stripped = crate::util::strip_verbatim_prefix(p);
    let folded = stripped.to_string_lossy().replace('/', "\\");
    let trimmed = folded.trim_end_matches('\\');
    if trimmed.is_empty() || trimmed.ends_with(':') {
        folded.to_lowercase()
    } else {
        trimmed.to_lowercase()
    }
}

/// Scan a `cd` member's words under cmd.exe's grammar: `/d` only right after the verb; a bare `cd`
/// is [`CdScan::Bare`]; `-`, `~` and `~/x` are ordinary names; any other switch-shaped word is
/// [`CdScan::BadOption`].
#[must_use]
pub(super) fn cd_scan<'a>(words: &[&'a str]) -> CdScan<'a> {
    let mut i = usize::from(words.first().is_some_and(|w| w.eq_ignore_ascii_case("/d")));
    let Some(word) = words.get(i) else {
        return CdScan::Bare;
    };
    if word.starts_with('/') || word.contains('\'') {
        return CdScan::BadOption;
    }
    let Some(target) = strip_double_quotes(word) else {
        // An interior or unbalanced `"` is a spelling cmd reads differently.
        return CdScan::BadOption;
    };
    if target.is_empty() {
        return CdScan::BadOption;
    }
    i += 1;
    CdScan::Target(target, i)
}

/// POSIX `fnmatch` without pathname semantics: `*` (any run), `?`, bracket expressions and `\`
/// escaping.
#[must_use]
pub(super) fn fnmatch(pattern: &str, name: &str, period: bool) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    matches_from(&p, 0, &n, 0, period)
}

/// The bracket expression at `p[i] == '['`: whether `c` is in the class and the index past the `]`.
fn bracket_match(p: &[char], i: usize, c: char) -> Option<(bool, usize)> {
    let mut j = i + 1;
    let negated = matches!(p.get(j), Some('!' | '^'));
    if negated {
        j += 1;
    }
    let mut matched = false;
    // A `]` directly after the (optional) negation is a member, not the close.
    if p.get(j) == Some(&']') {
        matched = c == ']';
        j += 1;
    }
    loop {
        let start = *p.get(j)?;
        if start == ']' {
            return Some((matched != negated, j + 1));
        }
        // `\` escapes the next character (FNM_NOESCAPE is not set).
        let (start, next) = if start == '\\' {
            (*p.get(j + 1)?, j + 2)
        } else {
            (start, j + 1)
        };
        // A range is `x-y` with the `-` neither first nor last.
        if p.get(next) == Some(&'-') && p.get(next + 1).is_some_and(|&end| end != ']') {
            let end = p[next + 1];
            if start > end {
                return None;
            }
            if (start..=end).contains(&c) {
                matched = true;
            }
            j = next + 2;
            continue;
        }
        if start == c {
            matched = true;
        }
        j = next;
    }
}

fn matches_from(p: &[char], mut pi: usize, n: &[char], mut ni: usize, period: bool) -> bool {
    // FNM_PERIOD: a leading dot is matched only by a literal dot, never by a wildcard or class.
    if period && ni == 0 && n.first() == Some(&'.') {
        let literal_dot =
            p.get(pi) == Some(&'.') || (p.get(pi) == Some(&'\\') && p.get(pi + 1) == Some(&'.'));
        if !literal_dot {
            return false;
        }
    }
    loop {
        let Some(&c) = p.get(pi) else {
            return ni == n.len();
        };
        match c {
            '*' => {
                while p.get(pi) == Some(&'*') {
                    pi += 1;
                }
                if pi == p.len() {
                    // A trailing `*` matches any remaining run (leading-dot ruled out on entry).
                    return true;
                }
                let mut k = ni;
                loop {
                    if matches_from(p, pi, n, k, period) {
                        return true;
                    }
                    if k == n.len() {
                        return false;
                    }
                    k += 1;
                }
            }
            '?' => {
                if ni == n.len() {
                    return false;
                }
                pi += 1;
                ni += 1;
            }
            '[' => {
                if ni == n.len() {
                    return false;
                }
                let Some((matched, next)) = bracket_match(p, pi, n[ni]) else {
                    return false;
                };
                if !matched {
                    return false;
                }
                pi = next;
                ni += 1;
            }
            '\\' => {
                // A trailing backslash stands for itself, matching the host implementations.
                let (literal, step) = match p.get(pi + 1) {
                    Some(&next) => (next, 2),
                    None => ('\\', 1),
                };
                if n.get(ni) != Some(&literal) {
                    return false;
                }
                pi += step;
                ni += 1;
            }
            literal => {
                if n.get(ni) != Some(&literal) {
                    return false;
                }
                pi += 1;
                ni += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_segments(command: &str, expected: &[(&str, &str)]) {
        let got = segment_command(command)
            .unwrap_or_else(|| panic!("{command:?}: expected a readable line"));
        let want: Vec<(String, String)> = expected
            .iter()
            .map(|(s, c)| ((*s).to_string(), (*c).to_string()))
            .collect();
        assert_eq!(got, want, "{command:?}");
    }

    #[test]
    fn connectors_split_like_cmd() {
        assert_segments("a & b", &[("a", "&"), ("b", "")]);
        assert_segments("a && b", &[("a", "&&"), ("b", "")]);
        assert_segments("a | b", &[("a", "|"), ("b", "")]);
        assert_segments("a || b", &[("a", "||"), ("b", "")]);
        assert_segments("echo a & grep x f", &[("echo a", "&"), ("grep x f", "")]);
        assert_segments("  a  &&  b  ", &[("a", "&&"), ("b", "")]);
        assert!(segment_command("a &").is_none());
        assert!(segment_command("a &&").is_none());
        assert!(segment_command("a |").is_none());
        assert!(segment_command("a ||").is_none());
        assert!(segment_command("&& a").is_none());
        assert!(segment_command("| a").is_none());
    }

    #[test]
    fn quoting_and_unreadable_shapes() {
        assert_segments("\"a & b\"", &[("\"a & b\"", "")]);
        assert_segments("echo \"x | y\"", &[("echo \"x | y\"", "")]);
        assert_segments("grep \"a\"\"&b\" f", &[("grep \"a\"\"&b\" f", "")]);
        assert_segments("a 2>&1 b", &[("a 2>&1 b", "")]);
        assert_segments("a >&2 b", &[("a >&2 b", "")]);
        assert_segments("a >& out b", &[("a >& out b", "")]);
        assert_segments("a;b", &[("a;b", "")]);
        assert_segments(
            "grep -n x a.txt; echo done",
            &[("grep -n x a.txt; echo done", "")],
        );
        assert!(segment_command("echo ^& grep x f").is_none());
        assert!(segment_command("(a) & b").is_none());
        assert_segments("echo \"a^b(c)\"", &[("echo \"a^b(c)\"", "")]);
        assert!(segment_command("\"a & b").is_none());
    }

    #[test]
    fn unquoted_semicolon_sees_only_outside_quotes() {
        assert!(unquoted_semicolon("grep x a; b"));
        assert!(!unquoted_semicolon("grep \"a;b\" f"));
        assert!(!unquoted_semicolon("echo a\"\"b"));
        assert!(unquoted_semicolon("echo \"a;b\" & c;d"));
    }

    #[test]
    fn tokenize_reads_cmd_words() {
        let words = tokenize("grep \"a b\" c").expect("balanced quotes");
        let got: Vec<(&str, &str)> = words
            .iter()
            .map(|w| (w.value.as_str(), w.raw.as_str()))
            .collect();
        assert_eq!(got, [("grep", "grep"), ("a b", "\"a b\""), ("c", "c")]);

        let words = tokenize("grep \"a\"\"b\" \"\"").expect("balanced quotes");
        let got: Vec<&str> = words.iter().map(|w| w.value.as_str()).collect();
        assert_eq!(got, ["grep", "a\"b", ""]);
        let words = tokenize("grep a\"\"b").expect("balanced quotes");
        assert_eq!(words[1].value, "ab");

        let words = tokenize("grep 'a\\b' ^$ f").expect("balanced quotes");
        let got: Vec<&str> = words.iter().map(|w| w.value.as_str()).collect();
        assert_eq!(got, ["grep", "'a\\b'", "^$", "f"]);

        let words = tokenize("grep \"a|b\" f").expect("balanced quotes");
        assert_eq!(words.len(), 3);
        assert_eq!(words[1].value, "a|b");
        assert!(!words[1].redirect);

        let redirects = [
            ("grep x f 2>&1", 3, false),
            ("grep x f > out.txt", 3, true),
            ("grep x < in.txt", 2, true),
        ];
        for (command, at, needs_target) in redirects {
            let words = tokenize(command).expect("balanced quotes");
            assert!(words[at].redirect, "{command}: word {at} is a redirect");
            assert_eq!(
                words[at].needs_target, needs_target,
                "{command}: target of word {at}"
            );
        }

        assert!(tokenize("grep \"a").is_none());
    }

    #[test]
    fn cmd_quote_refuses_only_what_cmd_rewrites_inside_quotes() {
        assert_eq!(cmd_quote(r"C:\ws\a b.txt").unwrap(), "\"C:\\ws\\a b.txt\"");
        assert_eq!(cmd_quote("x").unwrap(), "\"x\"");
        for safe in ["a&b", "a|b", "a<b", "a>b", "a(b", "a;b", "a^b", "a=b"] {
            assert_eq!(cmd_quote(safe).unwrap(), format!("\"{safe}\""));
        }
        for bad in ["%TEMP%", "a!b", "a\"b", "a\nb", "a\rb"] {
            assert!(cmd_quote(bad).is_err(), "{bad:?} must be refused");
        }
    }

    /// Which spellings this platform reads as which.
    #[test]
    fn path_and_word_spellings_are_read_as_windows_writes_them() {
        let absolute = [
            (r"C:\ws", true),
            ("C:/ws", true),
            (r"\\srv\share", true),
            ("//srv/share", true),
            (r"\ws", true),
            ("/ws", true),
            ("C:ws", false),
            (r"C:", false),
            (r"sub\ws", false),
            ("ws", false),
            ("", false),
        ];
        for (word, expected) in absolute {
            assert_eq!(is_absolute_word(word), expected, "absolute? {word:?}");
        }

        let globs = [
            ("*.txt", true),
            ("a?c", true),
            ("[ab]c", true),
            ("\"*.txt\"", false),
            ("plain.txt", false),
            ("\"a\"\"*\"", false),
            ("\"a\"\"b\"*", true),
        ];
        for (operand, expected) in globs {
            assert_eq!(has_unquoted_glob(operand), expected, "glob? {operand:?}");
        }

        let spellings = [
            (r"C:\ws", r"C:\WS\", true),
            (r"C:\ws", r"\\?\C:\ws", true),
            ("C:/ws/", r"C:\ws", true),
            (r"\\?\UNC\srv\share", r"\\SRV\Share", true),
            (r"C:\ws\a", r"C:\ws", false),
            (r"C:\", "C:", false),
            (r"C:\", "C:/", true),
        ];
        for (left, right, expected) in spellings {
            assert_eq!(
                same_spelling(Path::new(left), Path::new(right)),
                expected,
                "same? {left:?} {right:?}"
            );
        }
    }

    #[test]
    fn glob_patterns_split_and_join_by_their_anchor() {
        let rows: &[(&str, &str, &[&str])] = &[
            (r"C:\ws\*.txt", r"C:\", &["ws", "*.txt"]),
            ("C:/ws/*", "C:/", &["ws", "*"]),
            (r"\\srv\share\a\*", r"\\srv\share\", &["a", "*"]),
            ("//srv/share/*", "//srv/share/", &["*"]),
            (r"\sub\*", r"\", &["sub", "*"]),
            ("/sub/*", "/", &["sub", "*"]),
            (r"sub\*.txt", "", &["sub", "*.txt"]),
            ("sub/*.txt", "", &["sub", "*.txt"]),
            ("*.txt", "", &["*.txt"]),
        ];
        for (pattern, prefix, comps) in rows {
            let got = split_components(pattern).unwrap_or_else(|| panic!("{pattern}"));
            assert_eq!(got.0, *prefix, "prefix of {pattern}");
            let got_c: Vec<&str> = got.1.iter().map(String::as_str).collect();
            assert_eq!(got_c, *comps, "components of {pattern}");
        }
        for bad in [r"C:foo\*", r"\\srv\*", r"\\srv\share", "", r"C:\", r"\\"] {
            assert!(split_components(bad).is_none(), "{bad} has no walk root");
        }

        let (prefix, comps) = split_components(r"a\\b\*").expect("relative pattern");
        assert!(
            prefix.is_empty(),
            "a relative pattern keeps no prefix: {prefix}"
        );
        assert_eq!(comps, ["a", "b", "*"]);

        assert_eq!(join_display(r"C:\ws", "a.txt"), r"C:\ws\a.txt");
        assert_eq!(join_display(r"C:\", "ws"), r"C:\ws");
        assert_eq!(join_display("", "ws"), "ws");
        assert_eq!(join_display("/", "ws"), "/ws");
        for (pattern, prefix, comps) in rows {
            let mut built = (*prefix).to_string();
            for c in *comps {
                built = join_display(&built, c);
            }
            assert_eq!(
                built.replace('/', "\\"),
                pattern.replace('/', "\\"),
                "round trip of {pattern}"
            );
        }
    }
}
