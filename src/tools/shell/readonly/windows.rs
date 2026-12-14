//! Windows (`cmd.exe`) platform layer of the read-only shell guard, active only for
//! [`super::ShellPlatform::Windows`], where unix-shaped rules fail both ways: a word containing `\`
//! is unprovable there and a leading `/` is a path operand, not a switch. [`check_line`] runs once
//! per command string, [`check_segment`] per segment; `grep_engine/windows.rs` is the sibling
//! cmd.exe reader, so a cmd.exe rule change belongs in both.
//!
//! # Refused
//!
//! Every table ([`DENIED_VERBS`], [`TEMP_GATED_VERBS`], [`CWD_DESTINATION_VERBS`],
//! [`TEMP_GATED_DESTINATION_VERBS`] with [`COPY_DENIED_SWITCHES`], [`LIST_ONLY_VERBS`],
//! [`QUERY_VERBS`]), [`CLOCK_VERBS`] or a drive switch with an operand, a switch glued to its
//! operand by cmd's parameter delimiter, and the `set` forms [`check_set`] names. A string the bash
//! grammar cannot parse is refused by the shared parse first, so cmd-only shapes (`if exist x ( …
//! )`, `for %i in (…) do …`) never reach this layer: no cmd.exe parser is added.
//!
//! # Matching
//!
//! A path word is read only where cmd.exe and the bash parse agree on the operand; every modelled
//! disagreement is refused fail-closed:
//!
//! - whitespace — literal or from a `%VAR%`, since cmd expands before it tokenises — is one operand
//!   only when double-quoted; cmd quotes with `"` alone, so a single-quoted OPERAND is refused,
//!   while a VERB word is judged by the literal name the shared quote strip reads.
//! - an unquoted `,`/`=`/`;` delimits arguments for cmd.exe, whose separators and redirects are
//!   `&`/`|`/`<`/`>` — spellings the bash parse reads as one word only through a `\` escape.
//! - `*`/`?`/`~`, `^` (cmd's escape, hiding a character the layer must see) and `!` (delayed
//!   expansion is off here, but `setlocal enabledelayedexpansion` is not covered).
//! - every relative spelling: no relative OPERAND is provable, so the temp gate takes absolute
//!   paths.
//!
//! A `;`-split line is refused whole — cmd keeps one line and several internal commands split their
//! ARGUMENTS at the `;`. `#` is ordinary text to cmd (`echo hi # & del C:\ws\x.txt` is a comment
//! for bash, two commands for cmd), and a heredoc is refused outright since `<<` is two input
//! redirections. All three are properties of the LINE, decided once over the whole tree by
//! [`check_line`] in both modes, hence [`REFUSAL_FRAME`] rather than a mode. Line breaks are read
//! by the shell itself first: a break the platform reader and the execution would read differently
//! is refused — the one exception is a break with nothing after it, which runs as the line before.
//!
//! # Accepted limits (settled, not chased)
//!
//! Wrappers and interpreters (`cmd /c`, `powershell`, `start`, `forfiles`, `cscript`) are not
//! chased. A VERB spelled through cmd's escape (`d^el`), variable syntax (`%DEL%`) or a
//! trailing-dot name (`del.`) passes, while an OPERAND carrying those characters is refused. A
//! command on no table passes; its writers are the sharp edge (`certutil`, `sort`, `makecab`). cmd
//! resolves a relative operand against its own unmodelled directory, so temp writes name it
//! absolutely; a temp path carrying `~`, `!` or `^` is unprovable. The cd family writes nothing and
//! is allowed; a fused target (`cd..\..`) is refused. Only the temp variables are modelled: `set`
//! rebinding one is refused, any other `NAME=value` is untracked.
//!
//! `robocopy`/`xcopy` gate the destination only, `/MIR`/`/PURGE` deletions inside it included; a
//! copy with one path argument is refused. A switch-SHAPED argument carrying a path signal
//! (`/ws/b.txt`) is an operand. `ren`'s second operand is a bare name cmd anchors on the FIRST
//! operand's directory. A path-qualified known verb with forward slashes and no extension reaches
//! no Windows table: [`verb_key`] reads a separator-carrying word as a program only through a known
//! extension, so the shared dispatch judges the basename — deliberately, since that keeps
//! `/usr/bin/rm` a verb on unix. The shared tables match case-insensitively on Windows while unix
//! verdicts stay case-sensitive.

use std::borrow::Cow;
use std::path::PathBuf;

use tree_sitter::Node;

use super::super::{REFUSAL_FRAME, framed_refusal};
use super::scan;
use super::{CheckContext, ShellPlatform, rejection_message};

/// Verdict of the Windows layer for one command segment.
pub(super) enum WinVerdict {
    /// Modelled and permitted: the shared unix-shaped dispatch must not run for it.
    Allow,
    /// Refused, with the full rejection text (`rejection_message`).
    Refuse(String),
    /// Not a Windows-layer verb: fall through to the shared dispatch.
    Pass,
}

const VERB_EXTENSIONS: &[&str] = &["exe", "com", "bat", "cmd"];

/// System-level commands refused outright: no temp-scoped grant could make them safe.
#[rustfmt::skip] // one line per family, so each group stays unambiguous
const DENIED_VERBS: &[&str] = &[
    // volumes, partitions, disks, filesystem and boot configuration
    "format", "diskpart", "diskcomp", "diskcopy", "chkdsk", "chkntfs", "fsutil",
    "defrag", "convert", "bcdedit", "bootcfg", "mountvol", "subst", "wbadmin",
    "vssadmin", "label", "diskperf",
    // archive extraction to a destination the layer cannot model
    "expand",
    // system repair, event-log, power and security policy configuration
    "bcdboot", "wevtutil", "secedit", "powercfg", "sfc", "auditpol", "dism",
    "gpupdate", "verifier",
    // permissions, ownership, attributes
    "takeown", "setx",
    // processes and services
    "taskkill", "tskill", "net", "net1",
    // registry and file associations
    "regedit", "regedt32", "regini", "regsvr32", "assoc", "ftype",
    // scheduled tasks, service/package installation, session end
    "at", "instsrv", "logoff", "msiexec", "wusa",
    // network reconfiguration
    "netsh", "route",
];

/// File- and tree-scoped mutators: refused unless every path resolves under temp — the same single
/// grant the unix `rm`/`rmdir`/`mkdir` gate keeps.
const TEMP_GATED_VERBS: &[&str] = &[
    "del", "erase", "rd", "rmdir", "md", "mkdir", "move", "ren", "rename", "mklink", "replace",
];

/// Temp-gated verbs whose destination cmd.exe may omit, defaulting it to its own directory — the
/// unmodelled cwd, so a write whose destination is not proven stays refused. `ren`/`mklink` error
/// out without their second operand, so only these two qualify.
const CWD_DESTINATION_VERBS: &[&str] = &["move", "replace"];

/// Copy-shaped mutators: only the destination (the last path argument) must be under temp.
const TEMP_GATED_DESTINATION_VERBS: &[&str] = &["copy", "xcopy", "robocopy"];

/// Copy switches reaching beyond the destination (source tree, registry, log, times, monitor
/// modes); not family-closed.
const COPY_DENIED_SWITCHES: &[&str] = &[
    "move", "mov", "reg", "log", "unilog", "m", "mot", "mon", "timfix",
];

/// Attribute/ACL/encryption tools: a switch or operator mutates, and `attrib /s` cannot be told
/// from `attrib +r` — so either refuses.
const LIST_ONLY_VERBS: &[&str] = &["attrib", "icacls", "cacls", "cipher", "compact"];

/// Verbs whose read-only spelling is a named subcommand/switch: the FIRST argument must be one.
const QUERY_VERBS: &[(&str, &[&str])] = &[
    ("reg", &["query"]),
    ("sc", &["query", "queryex"]),
    ("schtasks", &["/query"]),
];

/// cmd's clock builtins: bare (or `/t`) they print, an operand sets the clock. Matched on the FIRST
/// word rather than `verb_idx`: the shared resolver reads a leading `time` as the bash reserved
/// word and lands on its operand (`time 12:00`), while cmd.exe runs its builtin on the whole line.
const CLOCK_VERBS: &[&str] = &["time", "date"];

/// cmd.exe's internal commands no other table covers: `cd`/`chdir`, `pushd`/`popd` (allowed
/// outright by [`check_segment`], whatever is glued to them) and `set`.
///
/// The cwd spellings are one family HERE because the guard only admits them; `grep_engine` reads
/// the same family by what each does — `resolve_cd` tracks `cd`/`chdir`/`pushd` and refuses `popd`
/// fail-closed, since the directory it returns to lives only in a stack that model does not keep. A
/// change to either side is checked against the other.
const INTERNAL_VERBS: &[&str] = &["cd", "chdir", "popd", "pushd", "set"];

/// Split cmd.exe's glued switch off a raw command word (`del/q`), or the mutator behind it would
/// never reach its table; only a head naming a table verb splits.
fn split_glued_switch(word: &str) -> (&str, Vec<&str>) {
    let bare = word.strip_prefix('@').unwrap_or(word);
    let Some((head, _)) = bare.split_once('/') else {
        return (word, Vec::new());
    };
    if !is_glue_splittable(head) {
        return (word, Vec::new());
    }
    let at = word.len() - bare.len() + head.len();
    (&word[..at], switch_cluster(&word[at..]))
}

/// The switch tokens of a glued cluster (`rd/s/q X` is `rd /s /q X`): left whole, its `/` reads as
/// a path signal.
fn switch_cluster(glue: &str) -> Vec<&str> {
    let mut switches = Vec::new();
    let mut start = 0;
    for (at, _) in glue.match_indices('/').skip(1) {
        switches.push(&glue[start..at]);
        start = at;
    }
    switches.push(&glue[start..]);
    switches
}

/// The flat verb tables the glue split consults. A table whose verbs may take a glued switch
/// belongs here, or its glued spellings silently miss the split ([`is_glue_splittable`]);
/// [`CWD_DESTINATION_VERBS`] is covered through [`TEMP_GATED_VERBS`], and [`QUERY_VERBS`] pairs a
/// verb with its spellings, so [`is_glue_splittable`] consults it separately.
const VERB_TABLES: &[&[&str]] = &[
    DENIED_VERBS,
    TEMP_GATED_VERBS,
    TEMP_GATED_DESTINATION_VERBS,
    LIST_ONLY_VERBS,
    CLOCK_VERBS,
    INTERNAL_VERBS,
];

/// True when a command word's leading text names a verb this layer acts on, so it may carry a glued
/// switch.
fn is_glue_splittable(head: &str) -> bool {
    let head = scan::strip_quoted_word(head);
    VERB_TABLES
        .iter()
        .any(|table| table.iter().any(|verb| verb.eq_ignore_ascii_case(head)))
        || QUERY_VERBS
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case(head))
}

/// The guard's verb key: glued switch split off, quotes stripped, `@` and directory prefix dropped,
/// known executable extension removed, lowercased (`FORMAT.COM` → `format`). `None` when the word
/// is not a plain command name, so the caller falls through to the shared dispatch. Deliberate
/// drift: the shared `command_word_basename`/`canonical_command` pair still profiles the output
/// from the unplatformed spelling.
pub(super) fn verb_key(word: &str) -> Option<String> {
    verb_key_of(split_glued_switch(word).0)
}

/// cmd.exe dispatches case-insensitively and ignores the extension, so `raw` is read through
/// [`verb_key`], else the lowercased `fallback`.
pub(super) fn dispatch_word(platform: ShellPlatform, raw: &str, fallback: String) -> String {
    if platform == ShellPlatform::Windows {
        verb_key(raw).unwrap_or_else(|| fallback.to_ascii_lowercase())
    } else {
        fallback
    }
}

/// [`verb_key`] for a word already stripped of any glued switch.
fn verb_key_of(word: &str) -> Option<String> {
    let w = scan::strip_quoted_word(word);
    let w = w.strip_prefix('@').unwrap_or(w);
    if w.is_empty()
        || w.contains([
            '@', '$', '`', '%', '!', '*', '?', '[', ']', '{', '}', ',', '~', '\'', '"',
        ])
    {
        return None;
    }
    let basename = w
        .rsplit(['\\', '/'])
        .next()
        .expect("rsplit always yields at least one segment");
    if basename.is_empty() || basename.chars().any(char::is_whitespace) {
        return None;
    }
    let (stem, has_extension) = match basename.rsplit_once('.') {
        Some((stem, ext))
            if !stem.is_empty() && VERB_EXTENSIONS.iter().any(|e| e.eq_ignore_ascii_case(ext)) =>
        {
            (stem, true)
        }
        _ => (basename, false),
    };
    // A separator-carrying word names a program only through a known executable extension
    // (`C:\Windows\System32\FORMAT.COM`): without one cmd.exe applies PATHEXT or fails.
    if !has_extension && stem.len() != w.len() {
        return None;
    }
    Some(stem.to_ascii_lowercase())
}

/// Split a folded path into its prefix (`c:` / `\\server\share` / `""`) and the rest.
fn split_prefix(path: &str) -> Option<(String, &str)> {
    if let Some(len) = drive_letter(path) {
        // A drive prefix is two ASCII bytes, so the slice is a char boundary.
        return Some((path[..len].to_ascii_lowercase(), &path[len..]));
    }
    if let Some(stripped) = path.strip_prefix(r"\\") {
        let mut parts = stripped.splitn(3, '\\');
        let server = parts.next().unwrap_or("");
        let share = parts.next().unwrap_or("");
        if server.is_empty() || share.is_empty() {
            return None;
        }
        let end = 2 + server.len() + 1 + share.len();
        return Some((path[..end].to_ascii_lowercase(), &path[end..]));
    }
    Some((String::new(), path))
}

fn drive_letter(path: &str) -> Option<usize> {
    let bytes = path.as_bytes();
    (bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic()).then_some(2)
}

/// Drive- or UNC-absolute (`c:\x`, `\\host\share\x`); a bare `c:x` is drive-*relative*.
fn is_absolute(folded: &str) -> bool {
    if folded.starts_with(r"\\") {
        return true;
    }
    drive_letter(folded).is_some_and(|len| folded.as_bytes().get(len) == Some(&b'\\'))
}

/// Comparison form: `/` folded to `\`, single separators, `.` dropped, `..` resolved lexically,
/// lowercased, prefix preserved.
fn normalize(path: &str) -> Option<String> {
    let folded = path.replace('/', "\\");
    let (prefix, rest) = split_prefix(&folded)?;
    let mut segments: Vec<String> = Vec::new();
    for segment in rest.split('\\') {
        match segment {
            "" | "." => {}
            ".." => {
                segments.pop()?;
            }
            segment => {
                // Win32 strips trailing dots and spaces off a component, so `C:\Temp\.. \x` reaches
                // outside temp while reading as a literal `.. ` segment — fail closed.
                if segment.ends_with(['.', ' ']) {
                    return None;
                }
                segments.push(segment.to_ascii_lowercase());
            }
        }
    }
    let mut out = prefix;
    for segment in &segments {
        out.push('\\');
        out.push_str(segment);
    }
    Some(out)
}

/// The inner text of a balanced `"` pair; cmd quotes with `"` alone.
fn strip_double_quotes(word: &str) -> Option<&str> {
    word.strip_circumfix('"', '"')
        .filter(|inner| !inner.contains('"'))
}

/// The text cmd.exe delivers for one word, or `None` when it carries a quote character cmd does not
/// interpret.
fn cmd_token(word: &str) -> Option<&str> {
    match strip_double_quotes(word) {
        Some(inner) => Some(inner),
        None if word.contains(['"', '\'']) => None,
        None => Some(word),
    }
}

/// The absolute, unfolded spelling of a path operand, or `None` when it cannot be proved.
fn resolve_raw(word: &str, ctx: &CheckContext) -> Option<String> {
    let raw = cmd_token(word)?;
    // `cmd_token` strips only a balanced pair, so a differing text means "cmd read one quoted
    // token".
    let quoted = raw != word;
    if raw.is_empty() {
        return None;
    }
    let expanded = expand_percent_vars(raw, ctx)?.replace('/', "\\");
    // A glob, cmd's `^` escape and `!` delayed expansion (off here, but `setlocal
    // enableddelayedexpansion` is not covered).
    if expanded.contains(['*', '?', '~', '^', '!']) {
        return None;
    }
    // cmd expands before it tokenises, so a delimiter from a `%VAR%` splits the operand; only the
    // double-quoted spelling is one operand for both.
    if !quoted
        && (expanded.chars().any(char::is_whitespace)
            || expanded.contains([',', '=', ';', '&', '|', '<', '>']))
    {
        return None;
    }
    is_absolute(&expanded).then_some(expanded)
}

/// [`resolve_raw`] folded to the comparison form of [`normalize`].
fn resolve(word: &str, ctx: &CheckContext) -> Option<String> {
    normalize(&resolve_raw(word, ctx)?)
}

/// True when `path` (normalized) is at or under an accepted temp root.
fn under_roots(path: &str, ctx: &CheckContext) -> bool {
    ctx.temp_roots.iter().any(|root| {
        let Some(root) = normalize(&root.to_string_lossy()) else {
            return false;
        };
        !root.is_empty()
            && (path == root
                || path
                    .strip_prefix(&root)
                    .is_some_and(|rest| rest.starts_with('\\')))
    })
}

/// Compare a `canonicalize` result against the temp roots, normalized (it returns the on-disk
/// case).
fn canonical_under_roots(canonical: &str, ctx: &CheckContext) -> bool {
    normalize(&strip_verbatim(canonical)).is_some_and(|path| under_roots(&path, ctx))
}

/// Reparse-point escape check: the canonical location of `path`, or of its nearest existing
/// ancestor, must still be under an accepted temp root.
fn resolves_inside_temp(path: &str, ctx: &CheckContext) -> bool {
    let mut probe = PathBuf::from(path);
    loop {
        if let Ok(canonical) = probe.canonicalize() {
            return canonical_under_roots(&canonical.to_string_lossy(), ctx);
        }
        match probe.parent() {
            // The empty-parent guard is load-bearing: off Windows
            // `Path::new(r"C:\Temp\x").parent()` is `""`, which canonicalizes to the host cwd.
            Some(parent) if !parent.as_os_str().is_empty() && parent != probe => {
                probe = parent.to_path_buf();
            }
            _ => return true,
        }
    }
}

/// True when the word provably names a location under an accepted temp root.
pub(super) fn under_temp(word: &str, ctx: &CheckContext) -> bool {
    let Some(path) = resolve(word, ctx) else {
        return false;
    };
    under_roots(&path, ctx) && resolves_inside_temp(&path, ctx)
}

/// Drop the verbatim prefix `canonicalize` adds (`\\?\`, `\\?\UNC\`).
fn strip_verbatim(canonical: &str) -> String {
    if let Some(rest) = canonical.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{rest}");
    }
    canonical
        .strip_prefix(r"\\?\")
        .unwrap_or(canonical)
        .to_string()
}

/// Expand cmd.exe's `%NAME%` references against the temp variables the shells are handed — the same
/// single source as the accepted roots, so the two cannot drift. An unbound name fails closed,
/// since cmd's own `%USERPROFILE%` resolves to a value this model cannot see; the interception
/// reads the same character coarser (`has_percent_expansion`), a deliberate superset.
fn expand_percent_vars(word: &str, ctx: &CheckContext) -> Option<String> {
    let mut out = String::with_capacity(word.len());
    let mut rest = word;
    while let Some(start) = rest.find('%') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('%') else {
            break; // no partner: the dangling `%` and the tail stay literal
        };
        out.push_str(&rest[..start]);
        let name = &after[..end];
        if is_var_name(name) {
            let value = &ctx
                .temp_vars
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))?
                .1;
            out.push_str(value);
        } else {
            let literal_end = start + 1 + end + 1;
            out.push_str(&rest[start..literal_end]);
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Some(out)
}

/// A `%NAME%` cmd.exe would resolve: non-empty ASCII letters, digits and underscores.
fn is_var_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The refusal for a whole-line divergence: the frame ([`REFUSAL_FRAME`]) names the rule, not a
/// mode, since BOTH modes decide these three.
fn refusal(cmd: &str, why: &str, suggestion: &str) -> String {
    framed_refusal(REFUSAL_FRAME, cmd, why, suggestion)
}

/// The whole-line Windows divergences — a comment, an unquoted `;` and a heredoc — checked once
/// over the whole tree, before the walk: each is a property of the LINE.
pub(super) fn check_line(root: Node, src: &str, platform: ShellPlatform) -> Result<(), String> {
    if platform != ShellPlatform::Windows {
        return Ok(());
    }
    // An explicit stack, not recursion: aborting on a deeply nested command is worse than
    // over-rejecting it.
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node.kind() {
            "comment" => {
                return Err(refusal(
                    src,
                    "cmd.exe has no comment syntax — `#` is an ordinary character, so what the \
                     shell parser drops as a comment is an argument or a separator to cmd.exe.",
                    "write only the commands you want to run, and quote a `#` you mean literally \
                     (`echo \"a#b\"`).",
                ));
            }
            "heredoc_redirect" => {
                return Err(refusal(
                    src,
                    "cmd.exe has no `<<` — it reads two input redirections, not a text block, so \
                     the body's later lines would run as commands this guard never read.",
                    "write the command in the plain spelling cmd.exe accepts.",
                ));
            }
            ";" => {
                return Err(refusal(
                    src,
                    "cmd.exe does not split a command on `;` — several of its internal commands \
                     take it as an argument delimiter, so what the shell parser reads as a second \
                     command would be an extra operand of the first.",
                    "write two commands with `&&` (or `&`), which both readers split on, and quote \
                     a `;` you mean literally (`echo \"a;b\"`).",
                ));
            }
            _ => {}
        }
        let mut cursor = node.walk();
        stack.extend(node.children(&mut cursor));
    }
    Ok(())
}

/// One command segment's Windows verdict. `words` are the bash-parsed words; `verb_idx` is where
/// the shared resolver landed — cmd.exe has no pre-verb prefixes, but the shared `time`-prefix
/// handling puts the index on the operand, which is what must be judged. `cmd` is the raw command
/// text rejection messages quote.
#[expect(clippy::too_many_lines)] // one branch per verb table, in refusal order
pub(super) fn check_segment(
    words: &[&str],
    verb_idx: usize,
    cmd: &str,
    ctx: &CheckContext,
) -> WinVerdict {
    // cmd also accepts switches glued to the command name (`del/q`), re-joined to the arguments
    // where every switch-consuming branch sees them.
    let first = words.first().copied().unwrap_or_default();
    let (first_word, first_glue) = split_glued_switch(first);
    let first_key = verb_key(first_word);
    if let Some(first) = first_key.as_deref()
        && CLOCK_VERBS.contains(&first)
    {
        let args = glued_args(&first_glue, words.get(1..).unwrap_or_default());
        let bare = args
            .iter()
            .all(|arg| cmd_token(arg).is_some_and(|token| token.eq_ignore_ascii_case("/t")));
        return if bare {
            WinVerdict::Allow
        } else {
            WinVerdict::Refuse(rejection_message(
                cmd,
                "`time`/`date` with an operand sets the machine clock.",
                "drop the operand — the bare form (or `/t`) only reports.",
            ))
        };
    }
    let (verb_word, glue, verb) = if verb_idx == 0 {
        (first_word, first_glue, first_key)
    } else {
        let Some(word) = words.get(verb_idx) else {
            return WinVerdict::Pass;
        };
        let (word, glue) = split_glued_switch(word);
        (word, glue, verb_key(word))
    };
    let Some(verb) = verb else {
        return WinVerdict::Pass;
    };
    // The cd family writes nothing and is allowed outright — and the layer must own the verdict, or
    // the shared dispatch would read `cd C:\ws` as an unknown word.
    if matches!(verb.as_str(), "cd" | "chdir" | "popd" | "pushd") {
        return WinVerdict::Allow;
    }
    let args = glued_args(&glue, words.get(verb_idx + 1..).unwrap_or_default());
    let args = args.as_ref();

    // A bare drive switch (`D:`) writes nothing. An operand after it is refused: cmd.exe takes
    // none, and reading the rest as one command would hide a mutator.
    if is_drive_switch(verb_word) {
        return if args.is_empty() {
            WinVerdict::Allow
        } else {
            WinVerdict::Refuse(rejection_message(
                cmd,
                "a drive switch (`D:`) takes no operand in read-only mode.",
                "put the drive switch on its own (`C:` then the command), or name a fully-qualified path.",
            ))
        };
    }

    // `set` is cmd's variable builtin: the layer's view of the temp variables must not drift from
    // the children's, so the shared unix assignment machinery must not see it either.
    if verb == "set" {
        return check_set(args, cmd, ctx);
    }

    if DENIED_VERBS.contains(&verb.as_str()) {
        return WinVerdict::Refuse(rejection_message(
            cmd,
            &format!(
                "`{verb}` is not allowed in read-only mode — it changes system, service, \
                 registry, volume or account state outside any workspace scope."
            ),
            "use a read-only inspection command; this operation has no temp-scoped grant on any platform.",
        ));
    }

    // cmd's parameter delimiter glued behind a switch (`del /f,C:\ws\x.txt`): cmd.exe hands the
    // text behind it to the verb, which this guard never reads.
    if is_glue_splittable(&verb) && args.iter().copied().any(glued_delimiter_switch) {
        return WinVerdict::Refuse(rejection_message(
            cmd,
            &format!(
                "`{verb}` with a switch glued to its operand by cmd.exe's parameter delimiter \
                 (`,` or `=`) is not allowed in read-only mode — cmd.exe hands the text behind the \
                 delimiter to the command as another argument, which this guard cannot read as a \
                 switch or as a path."
            ),
            "separate the switch from its operand with a space (or drop the operand).",
        ));
    }

    // Both tables hold the same single temp grant, so a verb added to the narrower one alone must
    // not reach the dispatch ungated.
    let needs_destination = CWD_DESTINATION_VERBS.contains(&verb.as_str());
    let temp_gated = TEMP_GATED_VERBS.contains(&verb.as_str()) || needs_destination;
    if temp_gated {
        let paths = path_args(args);
        // A segment with no path has nothing for the grant to cover — not the same as a path
        // outside temp.
        if paths.is_empty() {
            return WinVerdict::Refuse(rejection_message(
                cmd,
                &format!(
                    "`{verb}` names no path, and read-only mode proves writes only under the \
                     daemon's temp location."
                ),
                super::temp_path_or_alternatives_hint(ctx.platform),
            ));
        }
        if !all_paths_under_temp(&paths, ctx) {
            return WinVerdict::Refuse(rejection_message(
                cmd,
                &format!(
                    "`{verb}` is not allowed outside the temp directory — it deletes, moves \
                     or creates files outside the daemon's temp location."
                ),
                super::temp_path_or_alternatives_hint(ctx.platform),
            ));
        }
        if needs_destination && paths.len() < 2 {
            return WinVerdict::Refuse(rejection_message(
                cmd,
                &format!(
                    "`{verb}` without a destination writes into cmd.exe's own directory — a \
                     location read-only mode never proved is the accepted one."
                ),
                "name both the source and a destination under the daemon temp root the \
                 session's `%TMP%`/`%TEMP%` point at.",
            ));
        }
        return WinVerdict::Allow;
    }

    if TEMP_GATED_DESTINATION_VERBS.contains(&verb.as_str()) {
        if let Some(offending) = args.iter().copied().find(|tok| denied_copy_switch(tok)) {
            return WinVerdict::Refuse(rejection_message(
                cmd,
                &format!(
                    "`{verb} {offending}` is not allowed in read-only mode — that switch \
                     deletes the sources, writes the registry, or logs to an arbitrary file."
                ),
                "drop the switch; only a plain copy into a temp destination is permitted.",
            ));
        }
        let paths = path_args(args);
        return if destination_under_temp(&paths, ctx) {
            WinVerdict::Allow
        } else {
            // Its own temp route: "sources may be read from anywhere" is this family's own half of
            // the grant, which the shared `&'static str` selector cannot carry.
            WinVerdict::Refuse(rejection_message(
                cmd,
                &format!(
                    "`{verb}` is not allowed — only a destination under the daemon temp \
                     location is permitted."
                ),
                "name a destination under the daemon temp root the session's `%TMP%`/`%TEMP%` \
                 point at; sources may be read from anywhere.",
            ))
        };
    }

    if LIST_ONLY_VERBS.contains(&verb.as_str()) {
        return if args
            .iter()
            .any(|tok| is_switch(tok) || tok.starts_with(['+', '-']))
        {
            WinVerdict::Refuse(rejection_message(
                cmd,
                &format!(
                    "`{verb}` is not allowed in read-only mode — its read-only spelling cannot be \
                     told apart from a mutating one, so no switch or attribute operator is \
                     permitted."
                ),
                "drop the switch or attribute operator and run the bare form.",
            ))
        } else {
            WinVerdict::Allow
        };
    }

    if let Some((_, spellings)) = QUERY_VERBS.iter().find(|(name, _)| *name == verb) {
        // The slash is not part of the spelling: `schtasks /query` is `schtasks/query`.
        if args
            .first()
            .copied()
            .and_then(cmd_token)
            .is_some_and(|tok| {
                spellings.iter().any(|spelling| {
                    spelling
                        .trim_start_matches('/')
                        .eq_ignore_ascii_case(tok.trim_start_matches('/'))
                })
            })
        {
            return WinVerdict::Allow;
        }
        let listed = spellings
            .iter()
            .map(|spelling| format!("`{verb} {spelling}`"))
            .collect::<Vec<_>>()
            .join(", ");
        return WinVerdict::Refuse(rejection_message(
            cmd,
            &format!("`{verb}` is only permitted in its read-only inspection spelling — {listed}."),
            "use the inspection spelling; the mutating forms change system state outside any workspace scope.",
        ));
    }

    WinVerdict::Pass
}

/// `set` is cmd's variable builtin. The value is everything after the first space, so the words are
/// re-joined, and cmd strips the outer double quotes of `set "NAME=value"`. A binding is refused
/// when the name is not a plain environment name, and when it binds a temp variable or a `GIT_*`
/// name.
fn check_set(args: &[&str], cmd: &str, ctx: &CheckContext) -> WinVerdict {
    let joined = args.join(" ");
    let Some(joined) = cmd_token(&joined) else {
        return WinVerdict::Refuse(rejection_message(
            cmd,
            "`set` with a quote character cmd.exe does not interpret — the binding cannot be read.",
            "write a plain `set NAME=value` binding, quoting it with double quotes if it carries spaces.",
        ));
    };
    let (name, binding) = match joined.split_once('=') {
        Some((name, _)) => (name, true),
        None if joined.is_empty() => return WinVerdict::Allow,
        None => (joined, false),
    };
    if !is_var_name(name) {
        return WinVerdict::Refuse(rejection_message(
            cmd,
            &format!(
                "`set {joined}` — only a bare name or a `NAME=value` binding is modelled: a switch \
                 form evaluates or reads instead of binding, and cmd rewrites the line before it \
                 binds, so a name outside the plain charset proves nothing."
            ),
            "use a plain `set NAME=value` (letters, digits and underscores in the name), or a bare `set`.",
        ));
    }
    if !binding {
        return WinVerdict::Allow;
    }
    if ctx
        .temp_vars
        .iter()
        .any(|(temp_name, _)| temp_name.eq_ignore_ascii_case(name))
    {
        return WinVerdict::Refuse(rejection_message(
            cmd,
            &format!(
                "`set {name}=…` rebinds a temp variable the guard resolves — the value the \
                 shells are handed — so a rebinding cannot be followed."
            ),
            "leave the temp variables alone; name the location directly (a literal path under the \
             daemon temp root, or `%TMP%`/`%TEMP%`).",
        ));
    }
    // cmd's environment is case-insensitive, so the shared `GIT_*` rule applies to the folded name.
    if super::git_env_name_denied(&name.to_ascii_uppercase()) {
        return WinVerdict::Refuse(rejection_message(
            cmd,
            "`set` with a `GIT_*` variable is not allowed in read-only mode — git reads it as an exec vector.",
            "drop the binding; inspect the repository with `git status`/`git log`/`git ls-remote` instead.",
        ));
    }
    WinVerdict::Allow
}

/// A verb word's glued switches followed by the segment's arguments; borrowed when there is no
/// glue.
fn glued_args<'x, 'a>(glue: &'x [&'a str], rest: &'x [&'a str]) -> Cow<'x, [&'a str]> {
    if glue.is_empty() {
        return Cow::Borrowed(rest);
    }
    Cow::Owned(glue.iter().copied().chain(rest.iter().copied()).collect())
}

/// A cmd.exe switch or unix-style flag — never a path argument.
fn is_switch(tok: &str) -> bool {
    cmd_token(tok).is_some_and(|tok| tok.starts_with('/') || tok.starts_with('-'))
}

/// A bare drive switch (`D:`), which moves the process cwd to that drive's current directory.
fn is_drive_switch(word: &str) -> bool {
    cmd_token(word).is_some_and(|word| {
        word.len() == 2
            && word.ends_with(':')
            && word.starts_with(|c: char| c.is_ascii_alphabetic())
    })
}

/// A copy verb's switch from [`COPY_DENIED_SWITCHES`]: its name stops at the first `:` or `+`.
fn denied_copy_switch(token: &str) -> bool {
    let Some(tok) = cmd_token(token) else {
        return false;
    };
    let Some(name) = tok.strip_prefix(['/', '-']) else {
        return false;
    };
    let name = name.split([':', '+']).next().unwrap_or_default();
    COPY_DENIED_SWITCHES
        .iter()
        .any(|switch| name.eq_ignore_ascii_case(switch))
}

/// True when a switch-shaped token is really an operand: cmd.exe accepts `/` as a path separator,
/// so `/ws/b.txt` names a file. A token carrying a `:` is a switch with its argument (`/R:1`), and
/// one carrying no path signal is an ordinary switch (`/s`, `/-Y`).
fn switch_is_operand(tok: &str) -> bool {
    let Some(tok) = cmd_token(tok) else {
        return false;
    };
    let Some(rest) = tok.strip_prefix(['/', '-']) else {
        return false;
    };
    !rest.contains(':') && rest.contains(['.', '\\', '/'])
}

/// A switch-shaped token carrying cmd's parameter delimiter (`/f,C:\ws\x.txt`): neither a switch to
/// drop nor a path.
fn glued_delimiter_switch(tok: &str) -> bool {
    cmd_token(tok)
        .and_then(|tok| tok.strip_prefix(['/', '-']))
        .is_some_and(|rest| rest.contains([',', '=']))
}

/// Every non-switch word, plus a switch-shaped spelling carrying a path signal.
fn path_args<'a>(args: &[&'a str]) -> Vec<&'a str> {
    args.iter()
        .copied()
        .filter(|tok| !is_switch(tok) || switch_is_operand(tok))
        .collect()
}

/// Every path argument resolves under an accepted temp root; vacuously true with none.
fn all_paths_under_temp(paths: &[&str], ctx: &CheckContext) -> bool {
    paths.iter().copied().all(|path| under_temp(path, ctx))
}

/// The LAST path argument (a copy verb's destination) resolves under an accepted temp root.
fn destination_under_temp(paths: &[&str], ctx: &CheckContext) -> bool {
    paths.len() >= 2
        && paths
            .last()
            .copied()
            .is_some_and(|dest| under_temp(dest, ctx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::shell::readonly::{
        CheckContext, ShellPlatform, ValidationState, check_command, is_write_device,
    };
    use std::path::Path;

    /// The host's temp directory on a Windows host and a fabricated `C:\Temp` elsewhere.
    fn temp_root() -> String {
        if cfg!(windows) {
            let temp = std::env::temp_dir();
            let canonical = temp.canonicalize().unwrap_or(temp);
            strip_verbatim(&canonical.to_string_lossy())
        } else {
            r"C:\Temp".to_string()
        }
    }

    /// A Windows-platform context over the layer's lexical model: the platform is pinned while the
    /// temp root and its `%TMP%`/`%TEMP%` bindings come from the host. Every temp OPERAND below is
    /// double-quoted: cmd.exe hands an unquoted operand with whitespace to the program in pieces.
    fn win_ctx() -> CheckContext {
        let mut ctx = CheckContext::for_platform(Path::new(r"C:\ws"), ShellPlatform::Windows);
        ctx.temp_roots = vec![PathBuf::from(temp_root())];
        // Both names the Windows shells are handed (see `crate::temp`).
        ctx.temp_vars = vec![
            ("TMP".to_string(), temp_root()),
            ("TEMP".to_string(), temp_root()),
        ];
        ctx
    }

    fn ok(cmd: &str) {
        let ctx = win_ctx();
        assert!(
            check_command(cmd, &ctx).is_ok(),
            "expected ALLOW but got REJECT for: `{cmd}`"
        );
    }

    fn assert_rejected(cmd: &str) {
        let ctx = win_ctx();
        assert!(
            check_command(cmd, &ctx).is_err(),
            "expected REJECT but got ALLOW for: `{cmd}`"
        );
    }

    /// Every denied verb is refused by its bare, path-qualified and capitalized spellings.
    #[test]
    fn denied_verbs_are_refused_in_every_spelling() {
        for verb in DENIED_VERBS {
            assert_rejected(verb);
            assert_rejected(&format!("{verb} /?"));
            assert_rejected(&format!(
                r"C:\Windows\System32\{}.EXE",
                verb.to_ascii_uppercase()
            ));
        }
        assert_rejected(r"@del C:\ws\x.txt");
        assert_rejected(r"@format C:");
        assert_rejected(r"C:\Program Files\format.com C:");
        // A verb with a variable in its name matches no table — and the bash grammar errors on it,
        // so the shared parse refuses the line first.
        assert_rejected(r"del%X% C:\ws\x.txt");
    }

    #[test]
    fn file_mutators_need_every_path_under_temp() {
        let temp = temp_root();
        ok(&format!(r#"del "{temp}\scratch.txt""#));
        ok(r#"del "%TEMP%\scratch.txt""#);
        ok(r#"DEL "%TEMP%\scratch.txt""#);
        ok(r#"move "%TEMP%\a.txt" "%TEMP%\b.txt""#);
        ok(r#"md "%TEMP%\new""#);
        ok(r#"replace "%TEMP%\new.txt" "%TEMP%""#);
        // `/` is a path separator for cmd.exe, so a switch-shaped token carrying a path signal must
        // satisfy the gate.
        assert_rejected(r#"move "%TEMP%\a.txt" /ws/b.txt"#);
        assert_rejected(r#"del "%TEMP%\a.txt" /b.txt"#);
        ok(r#"move /-Y "%TEMP%\a.txt" "%TEMP%\b.txt""#);
        assert_rejected(r"del C:\ws\src\main.rs");
        assert_rejected(r"del %TEMP%\..\..\ws\main.rs");
        assert_rejected("del src\\main.rs"); // relative: cmd resolves it against a directory no model has
        assert_rejected(r#"del C:\ws\src\main.rs "%TEMP%\a.txt""#); // one outside is enough
        // Nothing to prove — refused for naming no path, not for the temp location.
        let err = check_command("del", &win_ctx()).unwrap_err();
        assert!(err.contains("names no path"), "{err}");
        assert_rejected(r#"erase "%TEMP%\a.txt" "%TEMP%d\b.txt""#);
        // `move`/`replace` with their destination omitted: cmd writes into its own directory.
        assert_rejected(r#"move "%TEMP%\junk.rs""#);
        assert_rejected(r#"move /y "%TEMP%\junk.rs""#);
        assert_rejected(r#"replace "%TEMP%\junk.txt""#);
        assert_rejected(r#"replace /A "%TEMP%\junk.txt""#);
        // `ren`'s usable spelling — a bare new name — is refused with its relative operand.
        assert_rejected(r#"ren "%TEMP%\a.txt" b.txt"#);
        // A single operand outside temp is refused for that write, not for the missing destination.
        let err = check_command(r"move C:\ws\x.txt", &win_ctx()).unwrap_err();
        assert!(
            err.contains("not allowed outside the temp directory"),
            "a single outside-temp operand should be refused as a workspace write: {err}"
        );
    }

    #[test]
    fn platform_rewritten_paths_fail_closed() {
        // Drive-relative: `<cwd on C>\Temp\scratch.txt` at runtime.
        assert_rejected(r"del c:Temp\scratch.txt");
        // Win32 strips a component's trailing space and dot, so this is `C:\Temp\..\x.txt`.
        assert_rejected(r"del %TEMP%\.. \x.txt");
        assert_rejected(r"del %TEMP%\..\x.txt.");
    }

    /// A single-quoted token is ordinary text for cmd, not a quoted argument.
    #[test]
    fn single_quoted_tokens_are_ordinary_text() {
        assert_rejected(r#"del "%TEMP%\a.txt" '/C:\ws\x'"#);
        assert_rejected(r#"del "%TEMP%\a.txt" '-y'"#);
        assert_rejected(r#"move "%TEMP%\a.txt" 'C:\ws\x'"#);
        assert_rejected(r"dir > '%TEMP%\listing.txt'");
        assert_rejected(r#"copy '%TEMP%\a.txt' "C:\ws\b.txt""#);
        // A single-quoted VERB word is judged under its literal name, so a destructive verb cannot
        // hide in quotes.
        assert_rejected(r"'del' C:\ws\x.txt");
        ok(r#"'del' "%TEMP%\x.txt""#);
    }

    /// Whitespace that only appears once a `%VAR%` is expanded: cmd expands before it tokenises.
    #[test]
    fn whitespace_after_expansion_fails_closed() {
        let mut ctx = win_ctx();
        let spaced = format!(r"{}\John Doe", temp_root());
        ctx.temp_roots = vec![PathBuf::from(&spaced)];
        ctx.temp_vars = vec![("TEMP".to_string(), spaced)];
        assert!(
            check_command(r"del %TEMP%\x.txt", &ctx).is_err(),
            "expanded whitespace must split the operand, not be read as one word"
        );
        // A root carrying a space must not cost the quoted spelling its temp grant; only the
        // lexical gate is asserted.
        let quoted = resolve(r#""%TEMP%\x.txt""#, &ctx).expect("the quoted spelling resolves");
        assert!(
            under_roots(&quoted, &ctx),
            "a quoted temp path must stay under a temp root that carries a space"
        );
    }

    /// cmd's caret escape and delayed (`!NAME!`) expansion are not modelled, and both hide
    /// characters the layer must judge.
    #[test]
    fn caret_escapes_and_delayed_expansion_fail_closed() {
        assert_rejected(r"del C:\ws\^..\..\ws\main.rs");
        assert_rejected(r"del %TEMP%\^..\..\ws\main.rs");
        assert_rejected(r"dir > C:\ws\^..\out.txt");
        assert_rejected(r"del ^C:\ws\f.txt");
        assert_rejected(r"del %TEMP%\sub\!A!\f.txt");
        assert_rejected(
            r"set DEST=C:\ws\src\main.rs && setlocal enabledelayedexpansion && del !DEST!",
        );
    }

    /// cmd's parameter delimiters: an unquoted `,`/`=` is a boundary, so `del a.txt,C:\ws\b.txt`
    /// deletes a workspace file the layer reads as one temp-scoped operand.
    #[test]
    fn parameter_delimiters_and_separators_fail_closed() {
        assert_rejected(r"copy %TEMP%\a.txt,C:\ws\b.txt");
        assert_rejected(r"del %TEMP%\a.txt,C:\ws\b.txt");
        assert_rejected(r"move %TEMP%\a.txt=C:\ws\b.txt");
        assert_rejected(r#"del /f,C:\ws\x.txt "%TEMP%\junk.txt""#);
        assert_rejected(r#"del /f=C:\ws\x.txt "%TEMP%\junk.txt""#);
        assert_rejected(r#"rd /s,C:\ws\dir "%TEMP%\junk""#);
        // The copy family's twin: a switch name stops at `:`/`+`, so `/move,` never reached the
        // list.
        assert_rejected(r#"xcopy /move,C:\ws\y C:\ws\x.txt "%TEMP%\junk.txt""#);
        assert_rejected(r#"robocopy /log=C:\ws\l C:\ws\x.txt "%TEMP%\junk.txt""#);
        // cmd's separators and redirects: the bash parse keeps them inside one word through a `\`
        // escape, where the line-level `;` rule cannot see them.
        assert_rejected(r"del %TEMP%\x\;C:\ws\y.txt");
        assert_rejected(r"del %TEMP%\a\&b.txt");
        assert_rejected(r"del %TEMP%\x\>C:\ws\out.txt");
        assert_rejected(r"del %TEMP%\x\|C:\ws\y.txt");
        assert_rejected(r"del %TEMP%\x\<C:\ws\y.txt");
        ok(r#"del "%TEMP%\a,b.txt""#);
        ok(r#"copy C:\ws\a.txt "%TEMP%\b,c.txt""#);
        ok(r#"del "%TEMP%\a&b.txt""#);
        ok(r#"del "%TEMP%\a;b.txt""#);
    }

    /// A `;` is bash's command separator but cmd.exe's ARGUMENT delimiter, so the fragment the
    /// parse reads as a second command is an extra operand of the first.
    #[test]
    fn semicolon_split_lines_are_refused() {
        assert_rejected(r"del %TEMP%\a;C:\ws\x.exe");
        assert_rejected(r"del %TEMP%\a;..\..\ws\x.exe");
        assert_rejected(r"dir C:\ws;");
        assert_rejected(r#"del "%TEMP%\a";cmd /c del C:\ws\x.exe"#);
        ok(r#"del "%TEMP%\a" && del "%TEMP%\b""#);
        // Over-rejection, accepted: an unquoted `;` anywhere in the line is refused.
        assert_rejected(r"echo a;b");
        ok(r#"echo "a;b""#);
        ok(r#"dir "C:\ws;a""#);
        // The refusal names the rule, not the mode, and its advice names both ways out.
        let err = check_command(r"echo a;b", &win_ctx()).unwrap_err();
        assert!(err.starts_with("Command not run: "), "{err}");
        assert!(err.contains("quote a `;` you mean literally"), "{err}");
    }

    /// cmd.exe has no comment syntax: `#` is an ordinary character, so the text the bash parse
    /// drops as a comment still reaches it.
    #[test]
    fn comment_lines_are_refused() {
        assert_rejected(r"echo hi # & del C:\ws\x.txt");
        assert_rejected(r"# & format C:");
        assert_rejected(r"dir C:\ws # list");
        ok(r#"echo "a # b""#);
        ok(r"echo a#b");
        let err = check_command(r"# & format C:", &win_ctx()).unwrap_err();
        assert!(err.starts_with("Command not run: "), "{err}");
        assert!(err.contains("quote a `#` you mean literally"), "{err}");
    }

    /// Every whole-line divergence is decided once, over the raw tree, so each holds in every
    /// position.
    #[test]
    fn line_divergences_are_refused_inside_every_construct() {
        for cmd in [
            "(dir C:\\ws # c\n)",
            "echo $(dir C:\\ws # c\n)",
            "{ dir C:\\ws # c\n}",
            "f() { dir C:\\ws # c\n }",
            "case x in a) dir C:\\ws ;; # c\n esac",
            "dir C:\\ws | # c\n more",
        ] {
            let err = check_command(cmd, &win_ctx()).unwrap_err();
            assert!(err.contains("no comment syntax"), "{cmd}: {err}");
        }
        // The same constructs carrying a `;`-split line: the fragment after it is an extra operand.
        for cmd in [
            "(del %TEMP%\\a;C:\\ws\\x.exe)",
            "echo $(del %TEMP%\\a;C:\\ws\\x.exe)",
            "{ del %TEMP%\\a;C:\\ws\\x.exe\n}",
            "f() { del %TEMP%\\a;C:\\ws\\x.exe\n }",
            "case x in a) del %TEMP%\\a;C:\\ws\\x.exe ;; esac",
            "del %TEMP%\\a;C:\\ws\\x.exe | more",
        ] {
            let err = check_command(cmd, &win_ctx()).unwrap_err();
            assert!(err.contains("argument delimiter"), "{cmd}: {err}");
        }
        for cmd in [
            "cat <<EOF\nx\nEOF",
            "(cat <<EOF\nx\nEOF\n)",
            "{ cat <<EOF\nx\nEOF\n}",
            "echo $(cat <<EOF\nx\nEOF\n)",
            "f() { cat <<EOF\nx\nEOF\n }",
            "case x in a) cat <<EOF\nx\nEOF\n ;; esac",
            "cat <<EOF\nx\nEOF | more",
        ] {
            let err = check_command(cmd, &win_ctx()).unwrap_err();
            assert!(err.contains("no `<<`"), "{cmd}: {err}");
        }
    }

    #[test]
    fn copy_shaped_verbs_gate_the_destination_only() {
        ok(r#"copy C:\ws\a.txt "%TEMP%\b.txt""#);
        ok(r#"xcopy C:\ws\src "%TEMP%\backup" /E"#);
        // A tree copy into temp from anywhere, `/MIR` deletions included.
        ok(r#"robocopy C:\ws "%TEMP%\mirror" /MIR"#);
        assert_rejected(r#"copy "%TEMP%\a.txt" C:\ws\b.txt"#);
        assert_rejected(r#"xcopy "%TEMP%\mirror" C:\ws\mirror /E"#);
        assert_rejected(r"robocopy C:\ws C:\ws\backup /MIR");
        // cmd's destination is optional and defaults to cmd's own directory, so a single path is
        // refused.
        assert_rejected(r#"copy "%TEMP%\report.txt""#);
        assert_rejected(r#"xcopy "%TEMP%\report.txt""#);
        assert_rejected(r"copy C:\ws\a.txt");
        assert_rejected("copy");
        // Switches that stop being a destination-only copy: source deletion, registry/log writes,
        // the archive attribute, and the monitor modes (`/MOT:`/`/MON:`).
        assert_rejected(r#"robocopy C:\ws "%TEMP%\x" /MOVE"#);
        assert_rejected(r#"robocopy C:\ws "%TEMP%\x" /MOV"#);
        assert_rejected(r#"robocopy C:\ws "%TEMP%\x" /LOG:C:\ws\run.log"#);
        assert_rejected(r#"robocopy C:\ws "%TEMP%\x" /REG"#);
        assert_rejected(r#"robocopy C:\ws "%TEMP%\x" /MOT:5"#);
        assert_rejected(r#"robocopy C:\ws "%TEMP%\x" /MON:3"#);
        assert_rejected(r#"xcopy C:\ws "%TEMP%\x" /M"#);
        ok(r#"xcopy C:\ws "%TEMP%\x" /A"#);
        ok(r#"robocopy C:\ws "%TEMP%\x" /E /R:1 /W:1"#);
    }

    /// Only the daemon temp variables are part of the model: rebinding one is refused, any other
    /// binding is allowed but not tracked.
    #[test]
    fn set_binds_only_what_the_model_can_follow() {
        ok("set");
        ok("set PATH");
        ok("set FOO=bar");
        ok(r#"set "FOO=bar baz""#);
        ok(r"set FOO=%TEMP%\x");
        // Rebinding one would make every later expansion name a path cmd no longer uses.
        assert_rejected(r"set TEMP=C:\ws");
        assert_rejected(r"set temp=C:\ws");
        assert_rejected(r#"set "TEMP=%TEMP%\x""#);
        assert_rejected(r"set TMP=C:\ws && del %TMP%\x.txt");
        assert_rejected(r"set FOO=%TEMP%\x && del %FOO%\x.txt");
        assert_rejected("set /a x=1");
        assert_rejected("set /p x=");
        assert_rejected("set =value");
        // A quote character cmd.exe does not interpret leaves the binding unreadable.
        assert_rejected(r"set TEMP='C:\ws'");
        assert_rejected(r#"set "TEMP='C:\ws'""#);
        // cmd's transform pass rewrites the line before the builtin binds, so a name carrying an
        // escape would set a differently spelled variable.
        assert_rejected(r"set TEMP^=C:\ws");
        assert_rejected(r"set TEMP =C:\ws");
        assert_rejected(r"set TEM%P%=C:\ws");
        // cmd's environment is case-insensitive, so the unix `GIT_*` rule applies to any casing;
        // `GIT_PAGER` is the documented carve-out.
        assert_rejected(r"set GIT_SSH_COMMAND=C:\ws\evil.exe && git ls-remote x");
        assert_rejected(r"set git_dir=C:\ws");
        ok("set GIT_PAGER=cat");
    }

    /// No relative path operand is provable: cmd resolves one against a directory the guard does
    /// not model, and the temp cleaner's workspace IS the private temp root.
    #[test]
    fn relative_operands_are_refused() {
        let ctx = win_ctx();
        assert_eq!(resolve_raw("x.txt", &ctx), None);
        assert!(!under_temp("x.txt", &ctx));
        // cmd's other relative spellings: root-relative and drive-relative.
        assert_eq!(resolve_raw(r"\x.txt", &ctx), None);
        assert_eq!(resolve_raw("c:x.txt", &ctx), None);
        assert!(!under_temp(r"\x.txt", &ctx));
        // The temp cleaner's session: the workspace IS the private temp root.
        let mut cleaner =
            CheckContext::for_platform(Path::new(&temp_root()), ShellPlatform::Windows);
        cleaner.temp_roots = vec![PathBuf::from(temp_root())];
        cleaner.temp_vars = vec![
            ("TMP".to_string(), temp_root()),
            ("TEMP".to_string(), temp_root()),
        ];
        assert!(
            check_command(r"del x.txt", &cleaner).is_err(),
            "a relative operand must be refused even when the workspace is a temp root"
        );
        assert!(
            check_command(r"cd ..\.. && del x.txt", &cleaner).is_err(),
            "the directory change must not make a relative operand provable"
        );
        assert!(
            check_command(&format!(r#"del "{}\x.txt""#, temp_root()), &cleaner).is_ok(),
            "the absolute spelling of the same write stays admitted"
        );
        assert_rejected(r"cd %TEMP% && del x.txt");
        assert_rejected(r"cd /d %TEMP% && del x.txt");
        assert_rejected(r"md %TEMP%\new && cd %TEMP%\new && del x.txt");
        assert_rejected(r"CD %TEMP% && del x.txt");
        assert_rejected(r"pushd %TEMP% && del x.txt");
        assert_rejected(r"cd %TEMP% && cd.. && del x.txt");
        assert_rejected(r"cd %TEMP% && dir > out.txt");
        assert_rejected(r"cd %TEMP% && copy x.txt C:\ws\y.txt");
        assert_rejected(r"cd %dir% && del x.txt");
        ok(r#"cd %TEMP% && del "%TEMP%\x.txt""#);
    }

    /// The layer owns the cd family outright: it writes nothing, and the shared dispatch would read
    /// a cmd path as an unknown word. A fused spelling (`cd..\..`) is refused.
    #[test]
    fn cd_family_is_owned_by_the_layer() {
        ok("cd");
        ok(r"cd C:\ws");
        ok("cd..");
        ok(r"cd /d %TEMP%");
        ok("cdrecord /dev/x"); // a longer name is not the builtin
        ok(r"CD C:\ws");
        ok("cd/d C:\\ws");
        ok(r"chdir C:\ws");
        ok("pushd C:\\ws");
        ok("popd");
        assert_rejected(r"cd..\..");
        assert_rejected(r"cd\Users");
        // A bare drive switch writes nothing; one carrying an operand is not a shape cmd.exe has.
        ok("C:");
        ok(r"C: && dir C:\ws");
        assert_rejected(r"D: del C:\ws\x.txt");
        assert_rejected(r#"D: del "%TEMP%\x.txt""#);
    }

    #[test]
    fn redirects_accept_the_platform_null_device_and_temp_paths() {
        let temp = temp_root();
        ok("dir > NUL");
        ok("dir > nul:");
        ok("dir > NUL.txt");
        ok(&format!(r#"dir > "{temp}\listing.txt""#));
        ok(r#"dir > "%TEMP%\listing.txt""#);
        ok("dir 2>&1");
        assert_rejected(r"dir > C:\ws\listing.txt");
        assert_rejected("dir > NULX");
        // cmd does not interpret single quotes: the target is an ordinary file in the cwd.
        assert_rejected("dir > 'NUL'");
        assert_rejected(r"dir > NUL\..\..\ws\x.txt");
        assert_rejected("dir > NUL.x\\foo");
        assert_rejected("dir > /dev/null");
    }

    #[test]
    fn unmodelled_verbs_fall_through_to_the_shared_dispatch() {
        // `forfiles` reports a tree's newest mtime for the sanitation temp-cleanup task, so
        // refusing it would break a documented read-only workflow.
        ok(r"forfiles /p %TEMP% /m * /d -7");
        ok(r"dir /b C:\ws");
        ok(r"where cargo.exe");
        ok(r"type C:\ws\Cargo.toml");
        ok(r"findstr /s /i TODO C:\ws\src\*.rs");
        // Interpreters stay unchased, as on unix — the shell itself included, with its own `/c`.
        ok(r"powershell -Command Get-ChildItem");
        ok(r"cmd /c del C:\ws\x.txt");
        // The shared tables are matched on the layer's verb key: `tar`/`curl`/`sed`/`dd` are
        // flag-gated, `shutdown` unconditional, in any casing and with or without `.exe`.
        assert_rejected(r"TAR -xf C:\ws\a.tar");
        assert_rejected(r"CURL -o C:\ws\f https://example.com");
        assert_rejected(r"SHUTDOWN /s");
        assert_rejected(r"tar.exe -xf C:\ws\a.tar");
        assert_rejected(r"Tar.EXE -xf C:\ws\a.tar");
        assert_rejected(r"sed.exe -i C:\ws\f");
        assert_rejected(r"dd.exe of=C:\ws\f");
        assert_rejected(r"shutdown.exe /s");
        ok(r"tar.exe -tf C:\ws\a.tar");
        assert_rejected(r"rm.exe C:\ws\x.txt");
        assert_rejected(r"C:\tools\rm.exe C:\ws\x.txt");
        ok(r#"rm.exe "%TEMP%\x.txt""#);
        // A quoted absolute executable path is a command word cmd.exe runs, so it is admitted.
        ok(r#""C:\Program Files\mahbot\mahbot.exe" --version"#);
    }

    /// The platform is a runtime value, so this host can pin both lanes: the Windows-only rules
    /// must not reach a unix verdict.
    #[test]
    fn unix_platform_verdicts_never_use_the_windows_rules() {
        let unix = CheckContext::for_platform(Path::new("/__ws__"), ShellPlatform::Unix);
        let state = ValidationState::new(&unix);
        assert!(!is_write_device("NUL", &state));
        assert!(!is_write_device("nul:", &state));
        assert!(check_command("echo hi > NUL", &unix).is_err());
        assert!(check_command("tar -xf a.tar", &unix).is_err());
        assert!(check_command("TAR -xf a.tar", &unix).is_ok());
        assert!(check_command("shutdown /s", &unix).is_err());
        assert!(check_command("SHUTDOWN /s", &unix).is_ok());
        assert!(check_command("shutdown.exe /s", &unix).is_ok());
        // A `;` separates commands for both readers on unix, so the Windows refusal must not reach
        // it.
        assert!(check_command("echo a; echo b", &unix).is_ok());
        // A comment executes nothing on unix, so only Windows refuses it.
        assert!(check_command("echo a # b", &unix).is_ok());
        // A heredoc is ordinary bash: only Windows refuses the `<<`.
        assert!(check_command("cat <<EOF\nbody\nEOF", &unix).is_ok());
    }
}
