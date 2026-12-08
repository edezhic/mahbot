//! Read-only shell command validation (tree-sitter AST walker).
//!
//! [`check_command`] validates shell commands against rules separating safe
//! inspection from workspace-mutating ones; [`check_line_divergences`] is the
//! one rule the unrestricted mode consults too.
//!
//! # Design
//!
//! One recursive walk over the tree-sitter bash parse tree. The walker is
//! **fail-closed**: any parse error, missing node, or unrecognized node kind
//! rejects the command, and the temp-write contract is enforced by validating
//! every output redirect and every temp-gated mutator path against the tracked
//! current directory and temp-variable bindings.
//!
//! A path a command acts on is judged by what it names ([`known_word`]): a literal is
//! known as itself, a variable the same command bound to one word that cannot be an
//! option is known as that word, and anything unset, inherited or computed is unknown.
//! The directory change, a partly quoted path, the print-mode `sed` operand and the
//! read-only git operand all read that one judgement.
//!
//! A `sed` spelling is judged by its script too: the `w`/`W`/`e` commands and the `w`/`e`
//! flags of `s` write a file or run a command ([`sed_script_commands_write`]), and a script
//! file (`-f`) is text the guard cannot read. The script is located wherever its flag sits —
//! GNU getopt permutes, so a `-e` after an operand still supplies it.
//!
//! The verb comes from the tree's `command_name` field; substitution-formed
//! verbs (`$(echo rm)`, backticks) are rejected except a variable bound earlier
//! in the same invocation to a literal (`BIN=git; "$BIN" status`), whose value
//! is re-validated through the full gate pipeline ([`resolve_var_command_word`]).
//! A help or version request is the one spelling classified as not-a-write
//! ([`is_help_or_version`]), and only for a verb the guard has no write rule for; a verb with a
//! row is judged on its words, whatever the token.
//! Known parser gaps (herestrings, extglob, unquoted `%(` in git --format, `<>`
//! redirects, multiple heredocs per line, escaped `$()` in unquoted heredoc
//! bodies, unterminated quotes/heredocs) over-reject fail-closed — denials hint
//! the plainer spellings. Retained text-scanning helpers live in
//! [`crate::tools::shell::scan`]; this module only uses word-level helpers on
//! words reconstructed from the syntax tree. The Windows (cmd.exe) layer is
//! [`windows`], an additive layer active only when [`ShellPlatform::Windows`]; a
//! spelling exempted for the unix verdicts stays refused there.
//!
//! # What the guard does not model: the environment the command runs in
//!
//! A verdict is about the command's *words*; an agent's commands run in the
//! owner's own environment ([`crate::shell_env`]), handed over unfiltered, so
//! `PATH` decides which program a bare name reaches (on Windows `PATHEXT` and
//! `ComSpec` likewise), and the loader preload variables (`LD_PRELOAD`/
//! `LD_LIBRARY_PATH`, `DYLD_INSERT_LIBRARIES`/`DYLD_LIBRARY_PATH` on macOS)
//! decide what code an approved program starts with. The guard reads none of
//! them; the temp-variable bindings and the home the commands see are the two
//! values the product pins itself.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use tree_sitter::{Node, Parser, Tree};

use super::scan::{self, CdScan};
// The platform whose shell runs the validated command string, read from the
// module tree's single source ([`crate::tools::shell::SHELL_PLATFORM`]) — the
// guard's own reading, like the engine's, is that one value.
use super::{BSD_MKTEMP, SHELL_PLATFORM, ShellPlatform};

mod windows;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellMode {
    Full,
    ReadOnly,
}

/// Commands rejected unconditionally (any invocation).
///
/// Script interpreters (bash, python, node) and container tools (docker,
/// kubectl) are deliberately NOT listed: they are general-purpose inspection
/// tools, and prefix stripping covers the wrapper patterns (sudo, eval, exec).
/// The trade-off accepts false negatives through indirection (`sh -c "rm -rf /"`,
/// `python3 -c "...system('rm -rf /')"`) to keep legitimate read-only usage.
/// The ownership and attribute family (`chmod`, `chown`, `chgrp`, `chattr`,
/// `chflags`, `chcon`, `setfacl`, `setfattr`, `xattr`) is listed as a whole: each
/// changes metadata of a path that may lie outside the temporary folder.
const MUTATING_COMMANDS: &[&str] = &[
    "shred",
    "mkfifo",
    "mknod",
    "ln",
    "install",
    "truncate",
    "fallocate",
    "split",
    "csplit",
    "patch",
    "scp",
    "sftp",
    "chmod",
    "chown",
    "chgrp",
    "chattr",
    "chflags",
    "chcon",
    "setfacl",
    "setfattr",
    "xattr",
    "rsync",
    "unzip",
    "vim",
    "vi",
    "nvim",
    "nano",
    "pico",
    "emacs",
    "ed",
    "code",
    "gedit",
    "sponge",
    "kill",
    "pkill",
    "killall",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "make",
    "cmake",
    "npm",
    "yarn",
    "pnpm",
    "pip",
    "pip3",
    "pipenv",
    "poetry",
    "brew",
    "port",
];

/// The help and version requests a verb that writes nothing answers by printing. A verb the
/// guard has a write rule for gets no such exemption — see [`is_help_or_version`].
const HELP_VERSION_TOKENS: &[&str] = &["--help", "--version", "-h", "-V"];

const GIT_SAFE_SUBCOMMANDS: &[&str] = &[
    "status",
    "log",
    "diff",
    "show",
    "blame",
    "annotate",
    "shortlog",
    "describe",
    "ls-files",
    "ls-tree",
    "rev-parse",
    "rev-list",
    "for-each-ref",
    "grep",
    "help",
    "version",
    "name-rev",
    "count-objects",
    "verify-pack",
    "verify-commit",
    "verify-tag",
    "check-attr",
    "check-ignore",
    "check-mailmap",
    "check-ref-format",
    "cat-file",
    "cherry",
    "diff-files",
    "diff-index",
    "diff-tree",
    "fmt-merge-msg",
    "fsck",
    "merge-base",
    "whatchanged",
    "reflog",
    "range-diff",
    "request-pull",
    "worktree list",
    "hash-object",
    "stripspace",
    "remote",
    "branch",
    "tag",
    "show-ref",
    "ls-remote",
    "notes",
];

/// Git subcommands that always write — rejected regardless of flags; the
/// tailored suggestions double as denial-message education for the rest.
const GIT_ALWAYS_MUTATE: &[(&str, &str, &str)] = &[
    (
        "mktag",
        "`git mktag` is not allowed — it always writes a tag object to the object database.",
        "use `git verify-tag` or `git cat-file` to inspect existing tag objects.",
    ),
    (
        "mktree",
        "`git mktree` is not allowed — it always writes a tree object to the object database.",
        "use `git ls-tree` to inspect existing tree objects.",
    ),
    (
        "merge-file",
        "`git merge-file` is not allowed — it mutates files or writes to the object database.",
        "use `git diff` to compare files, or `diff`/`diff3` for three-way comparisons.",
    ),
    (
        "merge-tree",
        "`git merge-tree` is not allowed — it writes tree objects in its default mode.",
        "use `git merge-base` to find the merge base, or `git diff-tree` to inspect trees.",
    ),
    // push/clean mutate even with dry-run-shaped values (`git push -o --dry-run` is a real push).
    (
        "push",
        "`git push` is not allowed — it writes to a remote repository.",
        "inspect remote state with `git ls-remote`, `git remote show`, or `git status`.",
    ),
    (
        "clean",
        "`git clean` is not allowed — it deletes untracked files.",
        "inspect untracked files with `git status` or `git ls-files --others`.",
    ),
];

/// `git branch`/`git tag` list-mode triggers and verify flags: a bare positional
/// after one is a pattern, without one it is a ref being created or deleted —
/// reject. Long options match by exact name or unambiguous abbreviation,
/// mirroring git; ambiguous or unknown ones fail closed (create-active).
const GIT_REF_SHORT_LIST: &[char] = &['l'];
/// Tag list shorts: `-l`, and `-n` (optional count — `git tag -n 1` lists, `1` is a pattern).
const GIT_TAG_SHORT_LIST: &[char] = &['l', 'n'];

/// `git remote` mutation verbs — positionals name the remote; always reject.
const GIT_REMOTE_MUTATIONS: &[&str] = &[
    "add",
    "remove",
    "rm",
    "rename",
    "set-url",
    "set-head",
    "set-branches",
    "update",
    "prune",
];

pub(super) struct CheckContext {
    pub(crate) workspace_root: std::path::PathBuf,
    pub(crate) temp_roots: Vec<std::path::PathBuf>,
    pub(crate) temp_vars: Vec<(String, String)>,
    pub(crate) platform: ShellPlatform,
    /// Whether the host's `mktemp` is BSD's — see [`BSD_MKTEMP`]. A value, like `platform`.
    pub(crate) bsd_mktemp: bool,
}

impl CheckContext {
    /// Context for a session rooted at `workspace_root` with the standard OS temp
    /// roots and the shell's temp bindings, from the shell environment's source.
    pub(super) fn for_workspace(workspace_root: &Path) -> Self {
        Self::for_platform(workspace_root, SHELL_PLATFORM)
    }

    /// [`Self::for_workspace`] with an explicit platform, so both platforms'
    /// verdicts are drivable from any host's test lane: a value, never a `cfg`.
    /// The `mktemp` flavour is a separate axis — macOS and Linux are both unix — seeded from
    /// [`BSD_MKTEMP`] and driven in tests through `bsd_mktemp`.
    pub(super) fn for_platform(workspace_root: &Path, platform: ShellPlatform) -> Self {
        Self {
            workspace_root: workspace_root.to_path_buf(),
            temp_roots: crate::tools::path::allowed_temp_roots(),
            temp_vars: crate::temp::shell_temp_vars(),
            platform,
            bsd_mktemp: BSD_MKTEMP,
        }
    }
}

/// A `mktemp` anchor: the synthetic path one level below the directory the call landed in,
/// and whether that call made a directory. A word naming it outright carries it as its
/// origin, which a literal spelling of the same text does not.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TempOrigin {
    anchor: String,
    dir: bool,
}

/// What a command determined a variable's value to be — the one judgement behind
/// every path and operand rule (see [`known_word`]). A `$…` reference contributes the same
/// value, so [`apply_reference`] reads this type too.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BoundValue {
    /// Exactly one word, fully expanded at assignment time. A `-`-leading value is
    /// kept as written so a flag-position rule can judge it.
    Word(String),
    /// One word the command computed from another binding (`F="$X/snap"`): as known as the
    /// word it came from where a path is judged, but never the literal a command word must
    /// be (see [`resolve_var_command_word`]).
    Derived(String),
    /// Every iteration of a loop header bound to a literal (`for f in a b`).
    Words(Vec<String>),
    /// A fresh name a `mktemp` call made, or a loop word over temp paths: unknown, but
    /// provably one level below the directory the anchor sits in.
    Temp(TempOrigin),
    /// An empty binding (`X=`, `unset X`).
    Empty,
    /// An unbound `$RANDOM`: one segment the command does not determine, accepted only
    /// inside a temp prefix.
    Opaque,
    /// Not the command's to determine: computed, inherited, or several words.
    Unknown,
}

/// Mutable state for one command string: the tracked cwd and temp bindings.
struct ValidationState<'a> {
    ctx: &'a CheckContext,
    /// Tracked cwd. `None` = fail-closed: relative paths reject (any non-absolute `cd` resets).
    cwd: Option<std::path::PathBuf>,
    /// `cd`/`pushd`/`popd` verbs (incl. eval-body cds) executed so far in the
    /// current-shell context. Construct parsers compare a part's count against the
    /// construct start: a leak into the parent shell resets outer tracking.
    cd_count: u64,
    /// Tracked bindings: the session temp variables plus any variable the command
    /// bound to a known word (`F=/tmp/x`, `c=HEAD`) or a `mktemp` anchor.
    vars: std::collections::HashMap<String, BoundValue>,
    /// Directories provably created by an approved `mkdir` earlier in this chain
    /// (normalized): a later `cd` into one tracks even if it did not yet exist.
    created_dirs: std::collections::HashSet<std::path::PathBuf>,
    /// How much of [`MAX_WALK_DEPTH`] this call stack has used: the parse trees it is inside
    /// plus [`EVAL_LEVEL_COST`] per `eval` body re-parsed.
    walk_depth: usize,
}

impl<'a> ValidationState<'a> {
    /// Initial state: CWD = the workspace root; temp vars from the context's snapshot.
    fn new(ctx: &'a CheckContext) -> ValidationState<'a> {
        let mut vars = std::collections::HashMap::new();
        for (name, value) in &ctx.temp_vars {
            vars.insert(name.clone(), BoundValue::Word(value.clone()));
        }
        ValidationState {
            ctx,
            cwd: Some(ctx.workspace_root.clone()),
            cd_count: 0,
            vars,
            created_dirs: std::collections::HashSet::new(),
            walk_depth: 0,
        }
    }

    /// Snapshot of the tracking state, for command substitutions and construct
    /// parts (a subshell or conditional boundary): their `cd`/export must not leak.
    fn snapshot(&self) -> ValidationState<'a> {
        ValidationState {
            ctx: self.ctx,
            cwd: self.cwd.clone(),
            cd_count: self.cd_count,
            vars: self.vars.clone(),
            created_dirs: self.created_dirs.clone(),
            walk_depth: self.walk_depth,
        }
    }
}

/// Validate a shell command for read-only execution: one parse and walk over the
/// tree, `Ok(())` when every command, redirect and substitution is safe, else the
/// rejection message. Scoped to the session in `ctx` (workspace root, temp
/// variables, platform) — never to the daemon's own environment (see the module
/// header for what the command's environment is *not* modelled).
pub(super) fn check_command(command_str: &str, ctx: &CheckContext) -> Result<(), String> {
    let trimmed = command_str.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut state = ValidationState::new(ctx);
    parse_and_walk(trimmed, &mut state)
}

/// The whole-line Windows divergences ([`windows::check_line`]) as their own
/// entry: the unrestricted mode has no walk to reach them, so both modes refuse
/// the same lines with the same wording. A text the bash grammar cannot parse
/// passes — the shapes that fail the parse are this platform's own.
pub(super) fn check_line_divergences(
    command_str: &str,
    platform: ShellPlatform,
) -> Result<(), String> {
    if platform != ShellPlatform::Windows {
        return Ok(());
    }
    // Trimmed exactly as [`check_command`] trims, so both modes judge the same text.
    let trimmed = command_str.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let Ok(Some(tree)) = parse_bash(trimmed) else {
        return Ok(());
    };
    let root = tree.root_node();
    if root.has_error() {
        return Ok(());
    }
    windows::check_line(root, trimmed, platform)
}

/// The parser gaps the guard over-rejects on both platforms: every command is
/// read as bash, so a shape only cmd.exe accepts fails the same parse.
const PARSE_GAP_EXAMPLES: &str = "herestrings, `<>` redirects, unquoted `%(` in git --format";

/// The deepest nesting the recursive walk descends into, counted across `eval` re-parses: a
/// parse-tree level and an `eval` level come out of this one budget, so a chain of bodies
/// cannot multiply the bound the way two separate bounds did. The walker recurses once per
/// level, so a deeper command would overflow the stack and take the whole call down; it is
/// refused instead. No command an agent writes nests this far. The unrestricted mode has no
/// recursive walk — cmd.exe's line scan is iterative — so it needs no such bound.
const MAX_WALK_DEPTH: usize = 256;

/// What one `eval` level costs from [`MAX_WALK_DEPTH`]: it re-enters the whole walk in this
/// call stack, so a chain of bodies is bounded far below the tree bound.
const EVAL_LEVEL_COST: usize = 16;

/// The depth of `root`, counted with an explicit stack so the count itself cannot overflow. A
/// tree already past [`MAX_WALK_DEPTH`] returns at once: the caller only needs to know it is
/// over budget.
fn tree_depth(root: Node) -> usize {
    let mut stack = vec![(root, 1_usize)];
    let mut deepest = 0;
    while let Some((node, depth)) = stack.pop() {
        if depth > MAX_WALK_DEPTH {
            return depth;
        }
        deepest = deepest.max(depth);
        let mut cursor = node.walk();
        stack.extend(node.children(&mut cursor).map(|child| (child, depth + 1)));
    }
    deepest
}

/// The refusal for a command that nests deeper than [`MAX_WALK_DEPTH`].
fn too_deep_error(cmd: &str) -> String {
    format!(
        "⚠️ Read-only mode: the command nests too deeply to validate — rejected fail-closed.\n\
         Command: `{cmd}`\n\
         Suggestion: split it into several commands."
    )
}

/// The rewrite worth asking for, per platform: cmd.exe runs none of the bash
/// spellings the unix arm names, so one shared hint would name the other's syntax.
fn parse_error_hint(platform: ShellPlatform) -> String {
    match platform {
        ShellPlatform::Unix => format!(
            "If this command is a known bash construct ({PARSE_GAP_EXAMPLES}), rewrite it in a \
             plainer form (e.g. use `$()` not backticks, quote format strings, use a quoted heredoc \
             delimiter)."
        ),
        ShellPlatform::Windows => format!(
            "If this command is a shape cmd.exe accepts but this guard's parser cannot read \
             (`if exist x ( … )`, `for %i in (…) do …`), or a bash construct it does not read \
             ({PARSE_GAP_EXAMPLES}), rewrite it in the plain spelling cmd.exe accepts (quote \
             format strings; no `$()` or backtick substitution)."
        ),
    }
}

/// Fail-closed rejection for a command the grammar cannot parse. The head states
/// that the guard reads every command as bash; only the hint is platform-selected.
fn parse_error(cmd: &str, platform: ShellPlatform) -> String {
    format!(
        "⚠️ Read-only mode: the command could not be parsed as valid bash — rejected fail-closed.\n\
         Command: `{cmd}`\n{}",
        parse_error_hint(platform)
    )
}

#[derive(Clone, Copy, Default)]
struct WalkFlags {
    /// `!`-negation context: `time` is demoted to the external command.
    negated: bool,
    /// Condition/case-arm head: `time` demoted for the first unit only.
    time_external: bool,
}

/// Shared walker context: the raw source (for word text) and the state at the
/// start of the most recent command-ish unit here — the value a hoisted redirect
/// of an enclosing `redirected_statement` binds to (bash opens a redirect when
/// its owning command starts). Walkers descending into inner commands wrap their
/// traversal in [`LastStartGuard`] so inner starts cannot shift this value.
struct W<'a> {
    /// Owned source text — `eval` bodies are re-parsed, so it outlives the caller.
    src: String,
    last_start: ValidationState<'a>,
}

/// RAII restore of `w.last_start` to its value at guard creation: every walker
/// that walks a body of inner commands must wrap the traversal, or inner starts
/// silently reintroduce the redirect-state class of workspace writes.
struct LastStartGuard<'a, 'w> {
    w: &'w mut W<'a>,
    saved: ValidationState<'a>,
}

impl<'a, 'w> LastStartGuard<'a, 'w> {
    fn new(w: &'w mut W<'a>) -> Self {
        let saved = w.last_start.snapshot();
        LastStartGuard { w, saved }
    }

    fn w(&mut self) -> &mut W<'a> {
        self.w
    }
}

impl Drop for LastStartGuard<'_, '_> {
    fn drop(&mut self) {
        self.w.last_start = self.saved.snapshot();
    }
}

fn is_commandish(kind: &str) -> bool {
    matches!(
        kind,
        "command"
            | "list"
            | "do_group"
            | "redirected_statement"
            | "pipeline"
            | "negated_command"
            | "if_statement"
            | "while_statement"
            | "until_statement"
            | "for_statement"
            | "c_style_for_statement"
            | "case_statement"
            | "compound_statement"
            | "subshell"
            | "function_definition"
            | "test_command"
            | "declaration_command"
            | "unset_command"
            | "variable_assignment"
            | "variable_assignments"
            | "command_substitution"
            | "process_substitution"
    )
}

/// Node kinds whose children are inert text/expansion syntax — they never
/// execute commands themselves, so the walker only descends into them to find
/// nested `$(...)`/process substitutions (via [`walk_word_substitutions`]).
fn is_wordish(kind: &str) -> bool {
    matches!(
        kind,
        "word"
            | "string"
            | "raw_string"
            | "ansi_c_string"
            | "translated_string"
            | "concatenation"
            | "expansion"
            | "simple_expansion"
            | "special_variable_name"
            | "arithmetic_expansion"
            | "binary_expression"
            | "unary_expression"
            | "postfix_expression"
            | "parenthesized_expression"
            | "ternary_expression"
            | "subscript"
            | "array"
            | "number"
            | "extglob_pattern"
            | "regex"
            | "brace_expression"
            | "variable_name"
            | "string_content"
            | "test_operator"
            | "heredoc_content"
            | "heredoc_body"
            | "comment"
    )
}

/// Raw source text of a node (the walker never normalizes — downstream
/// predicates work on the exact source, quotes and escapes preserved).
fn node_text(node: Node, w: &W) -> String {
    node.utf8_text(w.src.as_bytes()).unwrap_or("").to_string()
}

/// Recursively validate every executed substitution inside a word-ish node:
/// `$(...)`/backtick and process-substitution bodies are validated as nested
/// commands (subshell semantics — state changes discarded); arithmetic and
/// parameter-expansion nodes are descended into so only their nested
/// `$(...)` bodies execute. String content is never treated as a command
/// (`bash -c "rm f"` stays allowed — documented script-content residual —
/// while `echo "$(rm f)"` rejects).
fn walk_word_substitutions<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
) -> Result<(), String> {
    // Fail-closed on parse errors (defensive: `parse_and_walk` already
    // rejects ERROR/MISSING trees, but sub-tree walks must never skip them).
    if node.is_error() || node.is_missing() {
        return Err(parse_error(&w.src, state.ctx.platform));
    }
    // The node itself may be a substitution (`echo $(touch f)` — the walker
    // descends into every word-ish child, and the substitution is one of them).
    match node.kind() {
        "command_substitution" => {
            // Only the backtick form is refused outright.
            if node_text(node, w).starts_with('`') {
                return Err(format!(
                    "⚠️ Read-only mode: backtick command substitution is not allowed — its content cannot be safely tracked.\n\
                     Command: `{}`\n\
                     Suggestion: {}",
                    w.src,
                    backtick_suggestion(state.ctx.platform)
                ));
            }
            let mut snap = state.snapshot();
            walk_substitution_body(node, w, &mut snap, flags)
        }
        "process_substitution" => {
            let mut snap = state.snapshot();
            walk_substitution_body(node, w, &mut snap, flags)
        }
        // command_name contains the verb word — its substitutions execute
        // (`if $(touch f); then ...` runs touch). herestring_redirect content
        // also executes (`cat <<< "$(touch f)"` runs touch). test_command
        // (`[[ ]]`) executes substitutions in its expressions.
        kind if is_wordish(kind)
            || kind == "variable_assignment"
            || kind == "command_name"
            || kind == "herestring_redirect"
            || kind == "test_command" =>
        {
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                walk_word_substitutions(child, w, state, flags)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Validate the inner commands of a `$(...)`/backtick/process-substitution
/// node (the node's children after the introducer, before the closer). The
/// body runs in a subshell against its own snapshot — it must not disturb
/// `w.last_start`, which the enclosing redirected_statement reads as the
/// state at its owning command's start.
fn walk_substitution_body<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    let inner: Vec<Node> = children
        .iter()
        .copied()
        .filter(|c| is_commandish(c.kind()))
        .collect();
    if inner.is_empty() {
        // Empty or pure-expansion body (`$( )`) — nothing executes.
        return Ok(());
    }
    walk_sequence_of(&inner, w, state, flags, &[])
}

/// Dispatch one node to its handler. The conservative default arm rejects —
/// any node kind the walker does not explicitly recognize fails closed (the
/// grammar may grow new shapes; over-rejection is accepted).
fn walk_node<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
    extras: Vec<String>,
) -> Result<(), String> {
    if node.is_error() || node.is_missing() {
        return Err(parse_error(&w.src, state.ctx.platform));
    }
    match node.kind() {
        "program" | "list" | "do_group" => {
            let mut cursor = node.walk();
            let children: Vec<Node> = node.children(&mut cursor).collect();
            walk_sequence_of(&children, w, state, flags, &extras)
        }
        "command" => walk_command(node, w, state, flags, extras),
        "redirected_statement" => walk_redirected(node, w, state, flags, extras),
        "pipeline" => walk_pipeline(node, w, state, flags, &extras),
        "negated_command" => {
            let inner = node
                .children(&mut node.walk())
                .find(|c| is_commandish(c.kind()))
                .expect("negated command has a command child");
            let f = WalkFlags {
                negated: true,
                ..flags
            };
            walk_node(inner, w, state, f, extras)
        }
        "if_statement" => walk_if(node, w, state, &extras),
        "while_statement" | "until_statement" => walk_while_until(node, w, state, &extras),
        "for_statement" => walk_for(node, w, state, &extras),
        "c_style_for_statement" => walk_c_style_for(node, w, state, &extras),
        "case_statement" => walk_case(node, w, state, &extras),
        "compound_statement" => walk_compound(node, w, state, &extras),
        "subshell" => walk_subshell(node, w, state, &extras),
        "function_definition" => walk_function(node, w, state, &extras),
        "test_command" => walk_word_substitutions(node, w, state, WalkFlags::default()),
        "variable_assignment" | "variable_assignments" => {
            walk_word_substitutions(node, w, state, WalkFlags::default())?;
            bind_assignments(node, w, state)
        }
        "declaration_command" => walk_declaration(node, w, state),
        "unset_command" => walk_unset(node, w, state),
        "command_substitution" | "process_substitution" => {
            let mut snap = state.snapshot();
            walk_substitution_body(node, w, &mut snap, flags)
        }
        kind if is_wordish(kind) => walk_word_substitutions(node, w, state, flags),
        "file_redirect" | "heredoc_redirect" | "herestring_redirect" => {
            validate_redirect(node, w, state)
        }
        _ => Err(unrecognized_node(node, w)),
    }
}

fn unrecognized_node(node: Node, w: &W) -> String {
    format!(
        "⚠️ Read-only mode: the command contains an unrecognized shell construct (`{}`) — rejected fail-closed.\n\
         Command: `{}`",
        node.kind(),
        w.src
    )
}

/// Walk a sequence of sibling nodes (a program, list, construct part, or
/// substitution body): commands execute in order with threaded state; `&`
/// restores the chain-start state (the whole chain ran in a background
/// child); stray `;;`-family terminators reject. `time_external` applies to
/// the first command-ish child only (condition/case-arm heads demote `time`).
/// `extras` (words swallowed into hoisted redirect nodes) append to the LAST
/// command's arguments.
fn walk_sequence_of<'a>(
    nodes: &[Node],
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
    extras: &[String],
) -> Result<(), String> {
    let mut chain_start = state.snapshot();
    let last_cmd = nodes.iter().rposition(|n| is_commandish(n.kind()));
    let mut first_cmd = true;
    for (i, child) in nodes.iter().enumerate() {
        let kind = child.kind();
        if !is_commandish(kind) {
            match kind {
                "&" => {
                    // The whole chain up to `&` ran in a background child —
                    // its state changes are discarded.
                    *state = chain_start.snapshot();
                    chain_start = state.snapshot();
                }
                ";;" | ";&" | ";;&" => {
                    return Err(format!(
                        "⚠️ Read-only mode: a stray `{kind}` terminator appears outside a case construct — rejected fail-closed (bash rejects it too).\n\
                         Command: `{}`",
                        w.src
                    ));
                }
                "ERROR" => return Err(parse_error(&w.src, state.ctx.platform)),
                _ => {} // `;` `&&` `||` `|` newlines and keywords — state threads
            }
            continue;
        }
        let child_flags = if first_cmd {
            first_cmd = false;
            flags
        } else {
            WalkFlags {
                time_external: false,
                ..flags
            }
        };
        w.last_start = state.snapshot();
        let child_extras = if Some(i) == last_cmd {
            extras.to_vec()
        } else {
            Vec::new()
        };
        walk_node(*child, w, state, child_flags, child_extras)?;
    }
    Ok(())
}

/// One command's words, reconstructed from the syntax tree with the
/// parser-split re-join: an unbraced expansion mid-word (`$SNAP/$RANDOM/f`)
/// parses as two nodes (the first ending in a bare `$`) — the adapter merges
/// them back into one word so path/flag predicates see the real token.
fn collect_command_words(cmd: Node, w: &W) -> (Vec<String>, Vec<String>) {
    let mut words: Vec<String> = Vec::new();
    let mut assignments: Vec<String> = Vec::new();
    let mut cursor = cmd.walk();
    for child in cmd.children(&mut cursor) {
        match child.kind() {
            "command_name" => {
                let mut c2 = child.walk();
                for inner in child.children(&mut c2) {
                    if is_wordish(inner.kind()) {
                        push_word(&mut words, node_text(inner, w));
                    }
                }
            }
            "command_substitution" => {
                // Standalone (unquoted) substitutions expand to argv words
                // (`sed $(echo -i) file`) — visible to the flag scans; the body is
                // validated separately (`walk_word_substitutions`).
                push_word(&mut words, node_text(child, w));
            }
            "variable_assignment" => {
                // Kept in the word list too — resolve_verb/apply_env_bindings expect
                // leading assignments at the front (`TMPDIR=/tmp time cd /tmp`).
                let text = node_text(child, w);
                assignments.push(text.clone());
                push_word(&mut words, text);
            }
            "$" => push_word(&mut words, "$".to_string()), // translated-string split `$"..."`
            kind if is_wordish(kind) => push_word(&mut words, node_text(child, w)),
            _ => {}
        }
    }
    (words, assignments)
}

/// Push a word, merging it into the previous one when that word ends with a
/// bare `$` (the parser's unbraced-expansion split).
fn push_word(words: &mut Vec<String>, word: String) {
    if let Some(prev) = words.last_mut()
        && prev.ends_with('$')
    {
        prev.push_str(&word);
    } else {
        words.push(word);
    }
}

fn walk_command<'a>(
    cmd: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
    mut extras: Vec<String>,
) -> Result<(), String> {
    w.last_start = state.snapshot();
    let (mut words, assignments) = collect_command_words(cmd, w);
    words.append(&mut extras);

    // Substitutions execute BEFORE this command's own env bindings. A `time`
    // operand may be a subshell (`time ( rm -rf ./x )`) — validated against a
    // snapshot; only `subshell` is dispatched here, not `is_commandish`.
    let mut cursor = cmd.walk();
    for child in cmd.children(&mut cursor) {
        if child.kind() == "subshell" {
            walk_node(child, w, state, WalkFlags::default(), Vec::new())?;
        } else {
            walk_word_substitutions(child, w, state, flags)?;
        }
    }
    for a in &assignments {
        check_git_env_binding(a)?;
    }
    let mut words_refs: Vec<&str> = words.iter().map(String::as_str).collect();
    check_words(&mut words_refs, state, flags, &words)
}

/// The product's own executable, named as `Cargo.toml`'s package spells it, so a
/// rename moves the rule with the manifest. Compared against the dispatch
/// basename ([`windows::dispatch_word`] folds `MAHBOT.EXE`/`mahbot.exe` onto it).
const PRODUCT_BINARY: &str = env!("CARGO_PKG_NAME");

/// The product binary's subcommands that only read, each named in full — never by its
/// first word, so `mahbot config set` cannot ride in on `mahbot config reference`.
/// Case-sensitive: `mahbot DEBUG` names no entry point (see
/// [`check_product_segment`]). A help or version request is not listed: the CLI answers
/// the bare one on either platform and a family's on unix, so [`check_product_segment`]
/// judges it before the tables.
const PRODUCT_READ_ONLY: &[&[&str]] = &[
    // The documented read-only query surface ([`crate::db::debug`]): a
    // read-only store query or a schema dump.
    &["debug"],
    // The product's own record, read by tail or byte range — the only way the
    // Assistant can read an unbounded file the reading tool refuses.
    &["trace"],
    // How this shell's own grep serving rewrites a search: a refused rewrite
    // silently falls back to system `grep` on unix, errors on Windows.
    &["__grep-engine"],
    // The product's environment read spawns its child dumper — prints, changes nothing.
    &["__env-dump"],
];

/// The `config` and `workspace` families' print-only operations — a reference, the README, the
/// effective settings read one or all at a time, the account and grant and custom-role listings,
/// and the workspace profile read — and the job record read. Unix-only, so cmd.exe's verdict stays
/// where it was.
const PRODUCT_READ_ONLY_UNIX: &[&[&str]] = &[
    &["config", "reference"],
    &["config", "about"],
    &["config", "get"],
    &["config", "list"],
    &["config", "list-users"],
    &["config", "list-grants"],
    &["config", "list-custom-roles"],
    &["config", "profile"],
    &["workspace", "reference"],
    &["workspace", "list"],
    &["workspace", "show"],
    &["workspace", "board"],
    &["workspace", "ticket"],
    &["workspace", "profile"],
    &["jobs", "status"],
    &["jobs", "reference"],
];

/// The shell words after a segment's command word, quotes and substitutions kept — the
/// shared preamble of the mutator predicates. `None` when the segment has no
/// command word.
fn words_after_verb(segment: &str) -> Option<Vec<&str>> {
    let words = scan::split_words_keeping_substitutions(segment);
    let cmd_idx = super::find_first_command_word_index(&words)?;
    Some(words[cmd_idx + 1..].to_vec())
}

/// [`words_after_verb`] without the redirect operators and their targets: the operand
/// scan every mutator predicate shares.
fn words_without_redirects(segment: &str) -> Option<Vec<&str>> {
    let words = words_after_verb(segment)?;
    let mut kept = Vec::with_capacity(words.len());
    let mut skip_target = false;
    for word in words {
        if skip_target {
            skip_target = false;
            continue;
        }
        if let scan::TokenKind::Redirect { needs_target } = scan::classify_shell_token(word) {
            skip_target = needs_target;
            continue;
        }
        kept.push(word);
    }
    Some(kept)
}

/// The verdict for the product's own binary: only its read-only forms run.
///
/// Its other command lines start it, change it or drive it — a launch that finds one running brings
/// its window forward. The `config`/`workspace` families' writing operations carry the owner's
/// configuration and workspace authority, `send` dispatches the agents the owner's dispatch tool
/// reaches, and the producing families ([`crate::cli::producing_families`]) make files with the
/// owner's account — a read-only shell must not be a way around those roles' permissions. Each
/// allowed form is named in full ([`PRODUCT_READ_ONLY`], plus [`PRODUCT_READ_ONLY_UNIX`] where
/// cmd.exe keeps its refusal), so a writing sibling never rides in on a reading one. Two commands
/// have sentences of their own below: the `read` family, whose reading reaches any path, and `ask`,
/// which buys a model request.
/// `mahbot chrome …` is refused deliberately: the CLI drives the LIVE daemon, while the
/// chrome tool works in a per-run namespace. `mahbot audio …` too: `speak` writes a
/// file at a caller-named path, `transcribe` fetches a model.
fn check_product_segment(segment: &str, state: &ValidationState) -> Result<(), String> {
    let Some(words) = words_after_verb(segment) else {
        return Ok(());
    };
    let rest: Vec<String> = words.iter().map(|word| shell_word(word)).collect();
    // The bare binary's own request prints and exits whatever follows it — the CLI has
    // always answered `mahbot --version` on either platform.
    if rest
        .first()
        .is_some_and(|word| HELP_VERSION_TOKENS.contains(&word.as_str()))
    {
        return Ok(());
    }
    // A family's request is answered the same way — `mahbot config set --help` writes
    // nothing — but a help token the preceding flag would swallow as its value is not a
    // request (`--title --help` creates a document titled `--help`), so the word before it
    // must not be a flag, and a `--` ends the options. This is the product's rule (its last
    // word); an external verb's first argument is [`is_help_or_version`]'s. Unix-only, like
    // the families' read-only operations: cmd.exe keeps the refusal it had.
    let previous_is_flag = rest.len() >= 2 && rest[rest.len() - 2].starts_with('-');
    if state.ctx.platform == ShellPlatform::Unix
        && !previous_is_flag
        && !rest.iter().any(|word| word == "--")
        && rest
            .last()
            .is_some_and(|word| HELP_VERSION_TOKENS.contains(&word.as_str()))
    {
        return Ok(());
    }
    // Positional prefix match on the words right after the verb: scanning the list
    // would admit `mahbot foo debug`.
    let matches = |prefix: &&[&str]| {
        rest.len() >= prefix.len() && prefix.iter().zip(&rest).all(|(want, got)| want == got)
    };
    // The families' read-only operations are unix-only, so cmd.exe keeps its refusal.
    let platform_reads: &[&[&str]] = if state.ctx.platform == ShellPlatform::Unix {
        PRODUCT_READ_ONLY_UNIX
    } else {
        &[]
    };
    if PRODUCT_READ_ONLY.iter().any(matches) || platform_reads.iter().any(matches) {
        return Ok(());
    }
    // A reading is not a production: the reader reaches any path and any http(s) address with the
    // owner's own authority — exactly the boundary a role's read restrictions draw — so a
    // read-only shell must not be a way around them.
    if rest.first().map(String::as_str) == Some(crate::cli::READ_WORD) {
        return reject(
            segment,
            &format!(
                "`{PRODUCT_BINARY} {}` reads through the running product, whose own reader reaches \
                 any path and any http(s) address with the owner's own authority — the boundary a \
                 role's read restrictions draw, so a read-only shell must not be a way around it.",
                crate::cli::READ_WORD
            ),
            "read a file with the read tool, the stores' own data with `mahbot debug`, and the \
             product's record with `mahbot trace`.",
        );
    }
    // `ask` spends the owner's money and reaches the network: a read-only shell must not buy a
    // model request.
    if rest.first().map(String::as_str) == Some(crate::ask::OPERATION) {
        return reject(
            segment,
            &format!(
                "`{PRODUCT_BINARY} {}` spends money and reaches the network: it sends a \
                 conversation to the model provider on the owner's own account, so a read-only \
                 shell must not be a way to buy a model request.",
                crate::ask::OPERATION
            ),
            "do not send a model request from a read-only shell; leave it to the assistant.",
        );
    }
    let allowed = PRODUCT_READ_ONLY
        .iter()
        .chain(platform_reads.iter())
        .map(|prefix| format!("`{PRODUCT_BINARY} {}`", prefix.join(" ")))
        .collect::<Vec<_>>()
        .join(", ");
    let called = match rest.first() {
        Some(word) => format!("`{PRODUCT_BINARY} {word}`"),
        None => format!("`{PRODUCT_BINARY}`"),
    };
    let producing = crate::cli::producing_families();
    reject(
        segment,
        &format!(
            "{called} is the product's own binary, and not one of its read-only forms ({allowed}). \
             Its other command lines start the product, change it or drive it: a launch that \
             finds one already running brings its window forward, its `config`/`workspace` \
             families' writing operations carry the owner's own configuration and workspace \
             authority, its `send` family dispatches the agents its dispatch tool reaches, and \
             its {producing} families run the assistant's own tools for them, making files with \
             the owner's own account (a picture or a video paid for through his provider account, \
             a document written where the caller says) — \
             the same authority the roles holding those tools already have, so a read-only shell \
             must not be a way around them."
        ),
        "use `mahbot debug` or `mahbot trace` for read-only data, and leave anything that changes or drives the product to the assistant.",
    )
}

/// The ported segment validator: verb resolution (cd/eval/prefix routing), temp
/// bindings, and mutator/git/flag dispatch on the AST-reconstructed words.
#[expect(clippy::too_many_lines)] // security-critical command validator
fn check_words(
    words: &mut [&str],
    state: &mut ValidationState,
    flags: WalkFlags,
    originals: &[String],
) -> Result<(), String> {
    if words.is_empty() {
        return Ok(());
    }
    let negated = flags.negated || flags.time_external;
    // When the verb resolves to a variable bound to a literal earlier in this
    // invocation, the segment is rebuilt so dispatch sees the literal command.
    let mut verb_rewrite: Option<(usize, String)> = None;
    let (verb_idx, verb) = match resolve_verb(words, negated) {
        VerbResolution::Informational | VerbResolution::None => {
            apply_env_bindings(words, state, None)?;
            return Ok(());
        }
        VerbResolution::Verb {
            idx,
            class: VerbClass::Unprovable,
        } => {
            // A standalone `$(...)`/backtick at command position runs in a
            // subshell and was already validated by the walker.
            if is_bare_substitution_segment(words) {
                apply_env_bindings(words, state, None)?;
                return Ok(());
            }
            let Some(resolved) = resolve_unprovable_verb(words[idx], state) else {
                let cmd = originals.join(" ");
                return reject(
                    &cmd,
                    UNPROVABLE_VERB_WHY,
                    unprovable_verb_hint(state.ctx.platform),
                );
            };
            verb_rewrite = Some((idx, resolved.clone()));
            (idx, Cow::Owned(resolved))
        }
        VerbResolution::Verb {
            idx,
            class: VerbClass::Literal(v),
        } => (idx, Cow::Borrowed(v)),
    };
    // Windows (cmd.exe) layer: its verb spelling, `/switch` arguments, `%VAR%`
    // expansion and temp-path model differ, so it owns the verdict for the verbs
    // it models; the command text is built at first use. See [`windows`].
    let mut joined: Option<String> = None;
    if state.ctx.platform == ShellPlatform::Windows {
        let text = joined.get_or_insert_with(|| originals.join(" "));
        match windows::check_segment(words, verb_idx, text, state.ctx) {
            windows::WinVerdict::Allow => return Ok(()),
            windows::WinVerdict::Refuse(rejection) => return Err(rejection),
            windows::WinVerdict::Pass => {}
        }
    }
    // Matched on the resolved verb: cd/pushd/popd are builtins with no path form,
    // so a path-valued binding falls through to the basename checks (fail-closed).
    if matches!(verb.as_ref(), "cd" | "pushd" | "popd") {
        process_cd_words(words, verb_idx, &verb, state);
        return Ok(());
    }
    if verb == "eval" {
        handle_eval_body(&words[verb_idx + 1..], state)?;
        return Ok(());
    }
    // Reserved words at command position are stray terminators (bash rejects
    // them); `{`/`}` are brace-group openers whose group the grammar flattened
    // into a plain command — bash runs the body, so neither may fall through.
    if matches!(verb.as_ref(), "{" | "}") {
        let cmd = originals.join(" ");
        return reject(
            &cmd,
            "`{`/`}` at command position — a brace group (`{ ...; }`) here was flattened by the parser, or the brace is a stray terminator. Rejected fail-closed rather than validate its flattened words.",
            "remove the stray brace, or write the command without the brace group.",
        );
    }
    if matches!(
        verb.as_ref(),
        ")" | "fi" | "done" | "esac" | "then" | "do" | "elif" | "else" | ";;" | ";&" | ";;&"
    ) {
        let cmd = originals.join(" ");
        return reject(
            &cmd,
            &format!(
                "`{verb}` is a shell control keyword appearing outside its construct — rejected fail-closed (bash rejects it too)."
            ),
            "remove the stray keyword, or complete the construct it belongs to.",
        );
    }

    apply_env_bindings(words, state, Some((verb_idx, &verb)))?;

    let mut segment = if let Some((idx, value)) = &verb_rewrite {
        segment_with_word_replaced(words, *idx, value)
    } else {
        joined.unwrap_or_else(|| originals.join(" "))
    };

    let Some((cmd_idx, first_word, cmd_words)) = super::command_word_from_segment(&segment) else {
        return Ok(());
    };
    // A path-spelled verb dispatches on its basename (`'/usr/bin/git'` routes like
    // `git`), but a variable only resolves from the RAW word (`'$BIN'` is literal).
    let first_word = first_word.to_string();
    let verb_raw = cmd_words[cmd_idx].to_string();
    let first_word = match classify_verb_word(&first_word) {
        VerbClass::Literal(v) => v.to_string(),
        VerbClass::Unprovable => match resolve_unprovable_verb(&verb_raw, state) {
            Some(resolved) => {
                // `env HOME=/tmp/x "$BIN" ...`: site 1 saw a literal prefix. Rewrite
                // the variable word so the predicates see the literal verb, then
                // re-derive the basename; if the word cannot be found, reject.
                match words.iter().position(|w| *w == verb_raw) {
                    Some(idx) => {
                        segment = segment_with_word_replaced(words, idx, &resolved);
                        super::first_command_word(&segment).to_string()
                    }
                    None => {
                        return reject(
                            &segment,
                            UNPROVABLE_VERB_WHY,
                            unprovable_verb_hint(state.ctx.platform),
                        );
                    }
                }
            }
            None => {
                return reject(
                    &segment,
                    UNPROVABLE_VERB_WHY,
                    unprovable_verb_hint(state.ctx.platform),
                );
            }
        },
    };
    // cmd.exe dispatches case-insensitively and ignores the extension (`TAR`,
    // `GIT.EXE`), so its platform matches on the layer's verb key; unix stays exact.
    let first_word = windows::dispatch_word(state.ctx.platform, &verb_raw, first_word);

    // The product's own binary: only its read-only forms run (see
    // [`check_product_segment`]), judged on the folded dispatch basename, so a
    // path-spelled call is no way around the rule.
    if first_word == PRODUCT_BINARY {
        return check_product_segment(&segment, state);
    }

    for check in MUTATOR_CHECKS {
        if !check.verbs.contains(&first_word.as_str()) {
            continue;
        }
        if check
            .rejects
            .is_none_or(|reject| reject(&segment, first_word.as_str(), state))
        {
            let (education, fallback) = check.suggestions;
            let suggestion = if has_unresolved_var_path(&segment, state) {
                education(state.ctx.platform)
            } else {
                fallback(state.ctx.platform)
            };
            return reject(
                &segment,
                &check.rejection.replace("{verb}", first_word.as_str()),
                suggestion,
            );
        }
        if first_word == "mkdir" {
            record_mkdir_targets(&segment, state);
        }
        return Ok(());
    }

    if first_word == "git" {
        // cmd.exe dispatches `Git`/`GIT`/`GIT.EXE` to the same program while the
        // git dispatch matches case-sensitively — fold that word, located the way
        // the git dispatch locates it (prefixes and assignments skipped).
        if state.ctx.platform == ShellPlatform::Windows
            && let Some(idx) = super::find_first_command_word_index(words)
        {
            segment = segment_with_word_replaced(words, idx, "git");
        }
        // `git --version`/`--help` prints and exits. git is the one verb judged by a table of
        // subcommands rather than a write row, so its request is read here; a help token
        // further in the line is an operand. cmd.exe keeps every refusal it had.
        if state.ctx.platform == ShellPlatform::Unix
            && is_help_or_version(&words_after_verb(&segment).unwrap_or_default())
        {
            return Ok(());
        }
        return check_git_segment(&segment, state);
    }

    for check in FLAG_CHECKS {
        if first_word == check.verb && (check.predicate)(&segment, state) {
            return reject(
                &segment,
                (check.rejection)(&segment, state),
                check.suggestion,
            );
        }
    }

    Ok(())
}

/// A `redirected_statement` hoists its command's redirects above the maximal
/// list/pipeline suffix ending at that command. The body is walked first (source
/// order), then each redirect validates against `w.last_start` — the state at its
/// owning command's start (the body, the LAST list/pipeline member, or the
/// construct body). Words the parser swallowed into redirect nodes (`rm a > f c`)
/// append to the last command's arguments.
fn walk_redirected<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
    extras: Vec<String>,
) -> Result<(), String> {
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    let Some((body_idx, &body)) = children
        .iter()
        .enumerate()
        .find(|(_, c)| is_commandish(c.kind()))
    else {
        return Err(unrecognized_node(node, w));
    };
    let redirects = &children[body_idx + 1..];

    let mut extra = extras;
    for r in redirects {
        collect_redirect_extras(*r, w, &mut extra);
    }
    if !extra.is_empty() && !matches!(body.kind(), "command" | "list" | "pipeline") {
        // Compound-command bodies take no arguments — bash errors; fail closed.
        return Err(redirect_extras_on_construct(w));
    }

    w.last_start = state.snapshot();
    walk_body(body, w, state, flags, extra)?;

    let mut redirect_state = w.last_start.snapshot();
    // A `!`-negated body demotes a leading `time` to the external command (its
    // args never bind); condition/case-arm heads do the same — pass the flags.
    let owner_negated = flags.negated || flags.time_external || body.kind() == "negated_command";
    let (mut assignments, assignment_only) = owning_command(body).map_or_else(
        || (Vec::new(), false),
        |n| owning_command_assignments(n, w, owner_negated),
    );
    if assignment_only {
        // An assignment-only command applies its bindings to the current shell
        // before the heredoc body expands and before its redirect opens.
        for a in &assignments {
            bind_assignment_word(a, &mut redirect_state);
        }
        assignments = Vec::new();
    }
    for r in redirects {
        if r.kind() == "heredoc_redirect" {
            // Body substitutions expand after the owning command's assignments
            // apply but before it runs; `&&`/`||` tails run after it.
            validate_heredoc(*r, w, &mut redirect_state, &assignments, state)?;
        } else {
            validate_file_redirect(*r, w, &mut redirect_state)?;
        }
    }
    Ok(())
}

/// The command that owns a hoisted redirect: the body itself for a simple or
/// assignment-only command, or the last command of a list/pipeline. A `!` body
/// unwraps to its inner command. Construct bodies own theirs (see walk_redirected).
fn owning_command(body: Node) -> Option<Node> {
    match body.kind() {
        "command" | "variable_assignment" | "variable_assignments" => Some(body),
        "negated_command" => body
            .children(&mut body.walk())
            .find(|c| is_commandish(c.kind()))
            .and_then(owning_command),
        "list" | "pipeline" => body
            .children(&mut body.walk())
            .filter(|c| is_commandish(c.kind()))
            .last()
            .and_then(owning_command),
        _ => None,
    }
}

/// The env assignments of the redirect's owning command, and whether it is
/// assignment-only. Under a FORWARDING keyword-`time` assignments parse as plain
/// words yet bind before the heredoc body expands; quoted `"time"`, `! time` and
/// a nested `time time` are the external command, whose args never bind. After
/// `command`/`builtin` a `FOO=bar` word is the command NAME.
fn owning_command_assignments(owner: Node, w: &W, negated: bool) -> (Vec<String>, bool) {
    match owner.kind() {
        "variable_assignment" => (vec![node_text(owner, w)], true),
        "variable_assignments" => (
            owner
                .children(&mut owner.walk())
                .filter(|c| c.kind() == "variable_assignment")
                .map(|c| node_text(c, w))
                .collect(),
            true,
        ),
        "command" => {
            let (words, mut assignments) = collect_command_words(owner, w);
            let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let mut assignment_only = true;
            let mut i = 0;
            // Leading env assignments parse as variable_assignment nodes (already
            // collected); a FORWARDING keyword-`time` operand's assignments parse as
            // plain words yet bind before the body expands — collect them.
            while i < words.len() {
                let unquoted = scan::strip_outer_quotes(&words[i]).map_or("", |(c, _)| c);
                match unquoted {
                    "command" | "builtin" => {
                        assignment_only = false;
                        break;
                    }
                    "time" => {
                        let Some(past) = consume_time_prefix(&word_refs, i, negated) else {
                            assignment_only = false;
                            break;
                        };
                        // The timed operand is a full command list: a single `!`
                        // negation then env assignments — shared with resolve_verb.
                        let (after, head) = scan_time_operand_head(&word_refs, past);
                        assignments.extend(head.into_iter().map(String::from));
                        i = after;
                    }
                    _ => {
                        // A real verb word: the command is not assignment-only.
                        assignment_only = false;
                        break;
                    }
                }
            }
            (assignments, assignment_only)
        }
        _ => (Vec::new(), false),
    }
}

fn walk_body<'a>(
    body: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
    extras: Vec<String>,
) -> Result<(), String> {
    match body.kind() {
        "command" => walk_command(body, w, state, flags, extras),
        "list" => {
            let mut cursor = body.walk();
            let children: Vec<Node> = body.children(&mut cursor).collect();
            walk_sequence_of(&children, w, state, flags, &extras)
        }
        "pipeline" => walk_pipeline(body, w, state, flags, &extras),
        kind if is_commandish(kind) => walk_node(body, w, state, flags, extras),
        _ => Err(unrecognized_node(body, w)),
    }
}

/// Collect argument words the parser swallowed into a hoisted redirect node: a
/// `file_redirect`'s words after the target, and a `heredoc_redirect`'s same-line
/// marker words. Body-line words are NOT collected — the guard scans them.
fn collect_redirect_extras(node: Node, w: &W<'_>, out: &mut Vec<String>) {
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    match node.kind() {
        "file_redirect" => {
            let mut seen_target = false;
            for c in &children {
                if c.kind() == "file_descriptor" {
                    continue;
                }
                if is_wordish(c.kind()) {
                    if !seen_target {
                        seen_target = true;
                        continue;
                    }
                    out.push(node_text(*c, w));
                }
            }
        }
        "heredoc_redirect" => {
            let mut marker_end = 0usize;
            let mut after_start = false;
            for c in &children {
                if c.kind() == "heredoc_start" {
                    after_start = true;
                    marker_end = c.end_byte();
                    continue;
                }
                if !after_start || c.kind() == "heredoc_body" || c.kind() == "heredoc_end" {
                    continue;
                }
                if is_wordish(c.kind())
                    && !node_text(*c, w).starts_with('\n')
                    && !text_between_has_newline(&w.src, marker_end, c.start_byte())
                {
                    out.push(node_text(*c, w));
                }
            }
        }
        _ => {}
    }
}

fn text_between_has_newline(src: &str, from: usize, to: usize) -> bool {
    src.get(from..to).is_some_and(|s| s.contains('\n'))
}

fn validate_redirect<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    match node.kind() {
        "file_redirect" => validate_file_redirect(node, w, state),
        "heredoc_redirect" => {
            // Standalone heredoc (no owning command): body and tail run against
            // the current state; no assignment prefix applies.
            let mut snap = state.snapshot();
            validate_heredoc(node, w, state, &[], &mut snap)
        }
        "herestring_redirect" => Err(parse_error(&w.src, state.ctx.platform)),
        _ => Err(unrecognized_node(node, w)),
    }
}

/// Validate a `> file`-family redirect: output ops with a path target, `&>`,
/// `&>>` must hit the platform's null device or a path under a temp root;
/// fd-dups and input ops always pass; a missing target rejects. Substitutions
/// anywhere in the node execute and are validated first.
fn validate_file_redirect<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    for c in &children {
        walk_word_substitutions(*c, w, state, WalkFlags::default())?;
    }
    let mut op: Option<String> = None;
    let mut target: Option<Node> = None;
    let mut fd_dup_target = false;
    for c in &children {
        match c.kind() {
            "file_descriptor" => {}
            ">" | ">>" | ">|" | ">&" | "<" | "<&" | "&>" | "&>>" | "<>" => {
                op = Some(c.kind().to_string());
            }
            kind if is_wordish(kind) || kind == "number" => {
                if target.is_none() {
                    target = Some(*c);
                    fd_dup_target = c.kind() == "number";
                }
            }
            "ERROR" => return Err(parse_error(&w.src, state.ctx.platform)),
            _ => {}
        }
    }
    let Some(op) = op else {
        return Err(unrecognized_node(node, w));
    };
    let is_output = matches!(op.as_str(), ">" | ">>" | ">|" | ">&" | "&>" | "&>>");
    let is_dup = op == ">&" || op == "<&";
    if !is_output {
        return Ok(()); // input redirects (`<`, `<&`) are read-only
    }
    if is_dup && fd_dup_target {
        return Ok(()); // fd duplication (`2>&1`, `cat >&2`)
    }
    let Some(target) = target else {
        return Err(format!(
            "⚠️ Read-only mode: command contains a disallowed output redirect (bare redirect with no target).\n\
             Command: `{}`\n\
             Suggestion: write the redirect target explicitly, or drop the redirect.",
            w.src
        ));
    };
    let target_text = node_text(target, w);
    if is_write_device(&target_text, state) {
        return Ok(());
    }
    if writes_outside_temp(&target_text, state) {
        return Err(disallowed_redirect_err(&w.src, &target_text, state));
    }
    Ok(())
}

/// The spellings that name a place an output lands with nothing written to the
/// filesystem: unix `/dev/null`, `/dev/stdout`, `/dev/stderr` and the two output streams'
/// `/dev/fd/1`–`/dev/fd/2`; cmd.exe's `NUL` family (`/dev/null` is an ordinary path
/// there). Standard input is not one: reopening `/dev/stdin` for writing reopens what it
/// points at, which can be an ordinary file. A higher `/dev/fd/N` is another descriptor,
/// so it keeps the temp rule too.
///
/// Only a command that OPENS a path for output may name one. A command that removes,
/// renames or changes the mode of a path keeps the temp rule, so `rm /dev/null`,
/// `mv x /dev/null` and `touch /dev/null` stay refused.
fn is_write_device(target: &str, state: &ValidationState) -> bool {
    if state.ctx.platform == ShellPlatform::Windows {
        return scan::is_null_device(target);
    }
    match known_word(target, state) {
        Known::One(text) => {
            matches!(text.as_str(), "/dev/null" | "/dev/stdout" | "/dev/stderr")
                || text
                    .strip_prefix("/dev/fd/")
                    .is_some_and(|n| matches!(n, "1" | "2"))
        }
        _ => false,
    }
}

/// [`writes_outside_temp`] for a path a command OPENS for output on unix, where a write
/// device is accepted: the value writes nothing to the filesystem. A word that expands to
/// several fields is judged field by field, each on its own terms. Windows keeps every
/// verdict it has — `NUL` is a device only for a redirect there.
fn writes_outside_temp_or_device(word: &str, state: &ValidationState) -> bool {
    word_writes_outside(word, state, is_write_device)
}

/// True when an output flag's value names standard output: the `-` sentinel curl and
/// wget document for `-o`/`-O`. cmd.exe has no such sentinel.
fn is_stdout_sentinel(word: &str, state: &ValidationState) -> bool {
    state.ctx.platform == ShellPlatform::Unix
        && matches!(known_word(word, state), Known::One(text) if text == "-")
}

fn disallowed_redirect_err(cmd: &str, target: &str, state: &ValidationState) -> String {
    let (allowed, suggestion) = if state.ctx.platform == ShellPlatform::Windows {
        (
            "the NUL device, 2>&1, 1>&2, or paths under the daemon temp location (`%TMP%`/`%TEMP%`)",
            "pipe to `| more` or filter with `| findstr <pattern>` to limit output.",
        )
    } else {
        (
            "`/dev/null`, `/dev/stdout`, `/dev/stderr`, `/dev/fd/1`, `/dev/fd/2`, 2>&1, 1>&2, or paths under /tmp, /var/tmp, or the OS temporary folders",
            "pipe to a pager (e.g., `| less`) or use `| head` to limit output.",
        )
    };
    format!(
        "⚠️ Read-only mode: command contains a disallowed output redirect (`{target}`).\n\
         Command: `{cmd}`\n\
         Redirects are only allowed to {allowed}.\n\
         Suggestion: {suggestion}"
    )
}

/// Validate a heredoc redirect: the marker text must be a plain delimiter;
/// marker-line children execute and are validated (`cat <<EOF | rm f` rejects);
/// an unquoted body's substitutions execute and its raw text is minimal-scanned
/// for backticks/`$(`; quoted-delimiter bodies are literal. Bash expands the
/// body after the owning command's assignments but before it runs, so it
/// validates against `cmd_state` plus `assignments`; a `|` member forks
/// pre-command, `&&`/`||` tails run after it.
fn validate_heredoc<'a>(
    node: Node,
    w: &mut W<'a>,
    cmd_state: &mut ValidationState<'a>,
    assignments: &[String],
    tail_state: &mut ValidationState<'a>,
) -> Result<(), String> {
    let mut body_state = cmd_state.snapshot();
    for a in assignments {
        bind_assignment_word(a, &mut body_state);
    }
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    let mut unquoted = true;
    let mut body: Option<Node> = None;
    let mut marker_line_end = 0usize;
    let mut seen_start = false;
    let mut seen_body = false;

    for c in &children {
        match c.kind() {
            "<<" | "<<-" | "&&" | "||" => {}
            "heredoc_start" => {
                seen_start = true;
                marker_line_end = c.end_byte();
                let marker = node_text(*c, w);
                // The delimiter must be a single bare or quoted word; a glued
                // metacharacter (`cat <<EOF| rm f`) is rejected.
                let bare = marker.strip_prefix(['\'', '"']).unwrap_or(&marker);
                let bare = bare.strip_suffix(['\'', '"']).unwrap_or(bare);
                if bare.is_empty()
                    || bare.chars().any(|ch| {
                        ch.is_whitespace()
                            || matches!(ch, '|' | '>' | '<' | '&' | ';' | '(' | ')' | '`')
                    })
                {
                    return Err(format!(
                        "⚠️ Read-only mode: malformed heredoc delimiter `{marker}` — rejected fail-closed.\n\
                         Command: `{}`\n\
                         Suggestion: give the heredoc a plain word delimiter (e.g. `<<'EOF'`) and put commands after the terminator line.",
                        w.src
                    ));
                }
                unquoted = !marker.starts_with(['\'', '"']);
            }
            "heredoc_body" => {
                seen_body = true;
                body = Some(*c);
            }
            "heredoc_end" => break,
            "file_redirect" => {
                // A redirect on the marker line opens when the command starts —
                // pre-assignment (`TMPDIR=/etc cat <<EOF > "$TMPDIR/f"`).
                validate_file_redirect(*c, w, cmd_state)?;
            }
            "pipeline" => {
                // A `|`-glued member forks WITH the owning command — validate
                // against the pre-command state (`cd /tmp <<EOF | rm f`).
                let mut snap = cmd_state.snapshot();
                walk_node(*c, w, &mut snap, WalkFlags::default(), Vec::new())?;
            }
            kind if is_commandish(kind) => {
                walk_node(*c, w, tail_state, WalkFlags::default(), Vec::new())?;
            }
            kind if is_wordish(kind) => {
                // A word after the marker: same-line words are the owning command's
                // arguments (substitutions expand pre-assignment); body-line words
                // are parser glitches, walked against the body state when unquoted.
                let marker_line = !seen_body
                    && seen_start
                    && !node_text(*c, w).starts_with('\n')
                    && !text_between_has_newline(&w.src, marker_line_end, c.start_byte());
                if marker_line {
                    walk_word_substitutions(*c, w, cmd_state, WalkFlags::default())?;
                } else if unquoted {
                    walk_word_substitutions(*c, w, &mut body_state, WalkFlags::default())?;
                    minimal_body_scan(&node_text(*c, w))?;
                }
            }
            _ => walk_word_substitutions(*c, w, cmd_state, WalkFlags::default())?,
        }
    }

    if let Some(body_node) = body
        && unquoted
    {
        let mut bcur = body_node.walk();
        let bchildren: Vec<Node> = body_node.children(&mut bcur).collect();
        if bchildren.is_empty() {
            minimal_body_scan(&node_text(body_node, w))?;
        } else {
            for bc in &bchildren {
                match bc.kind() {
                    "command_substitution"
                    | "process_substitution"
                    | "expansion"
                    | "arithmetic_expansion" => {
                        let mut snap = body_state.snapshot();
                        walk_word_substitutions(*bc, w, &mut snap, WalkFlags::default())?;
                    }
                    "heredoc_content" => minimal_body_scan(&node_text(*bc, w))?,
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

/// Minimal scan of raw unquoted-heredoc-body text: backticks and unescaped `$(`
/// execute in bash yet are invisible to the parser — reject (fail-closed).
fn minimal_body_scan(text: &str) -> Result<(), String> {
    let mut i = 0;
    while i < text.len() {
        let c = text[i..].chars().next().expect("i < len");
        if c == '\\' {
            i += c.len_utf8();
            if i < text.len() {
                i += text[i..].chars().next().expect("i < len").len_utf8();
            }
            continue;
        }
        if c == '`' || (c == '$' && text[i + c.len_utf8()..].starts_with('(')) {
            return Err("⚠️ Read-only mode: command substitution inside an unquoted heredoc body is not allowed.\n\
                 Suggestion: quote the heredoc delimiter (e.g. `<<'EOF'`) to make the body literal, or remove the `$()`/backticks.".to_string());
        }
        i += c.len_utf8();
    }
    Ok(())
}

/// Merge a construct part's state into the outer state: a cd here runs in the
/// current shell, leaving the real CWD untrackable — reset fail-closed; and
/// bindings are uncertain (the branch may not execute) — forget them.
fn note_part_cd(part: &ValidationState, base: &mut ValidationState) {
    if part.cd_count != base.cd_count {
        base.cwd = None;
        base.cd_count = part.cd_count;
    }
    for (name, bound) in &part.vars {
        if base.vars.get(name) != Some(bound) {
            base.vars.insert(name.clone(), BoundValue::Unknown);
        }
    }
}

/// True when a list separator (`;` or newline) appears in the source gap between
/// the construct keyword (`after`) and the first command (`start`).
fn head_has_separator(src: &str, after: usize, start: usize) -> bool {
    src.get(after..start)
        .is_some_and(|s| s.contains(['\n', ';']))
}

/// Walk one construct part against a snapshot of the pre-construct state, then
/// merge via [`note_part_cd`]. `time_external` marks a condition/case-arm head.
fn walk_part<'a>(
    nodes: &[Node],
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    time_external: bool,
    head_end: usize,
) -> Result<(), String> {
    let mut part = state.snapshot();
    // The head demotion covers the FIRST unit only: a separator before the first
    // command consumes it (`if\n time cd /tmp` tracks; `if time cd /tmp` does
    // not). The parser drops newlines, so the source gap is read too.
    let demote = time_external
        && !nodes
            .iter()
            .take_while(|n| !is_commandish(n.kind()))
            .any(|n| n.kind() == ";")
        && !nodes
            .iter()
            .find(|n| is_commandish(n.kind()))
            .is_some_and(|c| head_has_separator(&w.src, head_end, c.start_byte()));
    walk_sequence_of(
        nodes,
        w,
        &mut part,
        WalkFlags {
            time_external: demote,
            ..WalkFlags::default()
        },
        &[],
    )?;
    note_part_cd(&part, state);
    Ok(())
}

fn split_children<'t>(
    node: Node<'t>,
    _w: &W<'_>,
    start: &str,
    mid: &str,
    end: &str,
) -> (Vec<Node<'t>>, Vec<Node<'t>>, Vec<Node<'t>>, bool) {
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    let mut first: Vec<Node> = Vec::new();
    let mut second: Vec<Node> = Vec::new();
    let mut third: Vec<Node> = Vec::new();
    let mut phase = 0u8;
    let mut closed = false;
    for c in &children {
        match c.kind() {
            k if k == start => phase = 1,
            k if k == mid => {
                phase = 2;
                closed = true;
            }
            k if k == end => {
                phase = 3;
                closed = true;
            }
            _ => match phase {
                1 => first.push(*c),
                2 => second.push(*c),
                _ => third.push(*c),
            },
        }
    }
    (first, second, third, closed)
}

fn walk_if<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let (cond, body, _rest, _) = split_children(node, w, "if", "then", "fi");
    walk_part(&cond, w, state, true, keyword_end(node, "if"))?;
    walk_part(&body, w, state, false, 0)?;
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "elif_clause" => {
                let (econd, ebody, _, _) = split_children(child, w, "elif", "then", "fi");
                walk_part(&econd, w, state, true, keyword_end(child, "elif"))?;
                walk_part(&ebody, w, state, false, 0)?;
            }
            "else_clause" => {
                // else_clause children: `else`, body commands — the body is the FIRST
                // field (unlike elif_clause, which has a condition before `then`).
                let (ebody, _, _, _) = split_children(child, w, "else", "then", "fi");
                walk_part(&ebody, w, state, false, 0)?;
            }
            _ => {}
        }
    }
    reject_redirect_extras(extras, w)
}

fn keyword_end(node: Node<'_>, kind: &str) -> usize {
    let mut cursor = node.walk();
    node.children(&mut cursor)
        .find(|c| c.kind() == kind)
        .map_or(0, |c| c.end_byte())
}

fn redirect_extras_on_construct(w: &W) -> String {
    format!(
        "⚠️ Read-only mode: a word follows a redirect on a compound command — rejected fail-closed (bash rejects it as a syntax error).\n\
         Command: `{}`",
        w.src
    )
}

fn reject_redirect_extras(extras: &[String], w: &W) -> Result<(), String> {
    if extras.is_empty() {
        Ok(())
    } else {
        Err(redirect_extras_on_construct(w))
    }
}

fn walk_while_until<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    // The grammar collapses `until` into `while_statement` — the keyword is probed.
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let (cond, _, _, _) = split_children(node, w, "while", "do", "done");
    if cond.is_empty() {
        let (cond, _, _, _) = split_children(node, w, "until", "do", "done");
        walk_part(&cond, w, state, true, keyword_end(node, "until"))?;
    } else {
        walk_part(&cond, w, state, true, keyword_end(node, "while"))?;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "do_group" {
            let mut part = state.snapshot();
            walk_node(child, w, &mut part, WalkFlags::default(), Vec::new())?;
            note_part_cd(&part, state);
        }
    }
    reject_redirect_extras(extras, w)
}

fn walk_for<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut header_words: Vec<String> = Vec::new();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "in" | "for" | "select" | ";" | "\n" | "variable_name" => {}
            kind if is_wordish(kind) => {
                header_words.push(node_text(child, w));
            }
            "do_group" => {
                let mut part = state.snapshot();
                if let Some(binding) = loop_var_binding(&header_words, state) {
                    let name = loop_var_name(node, w);
                    part.vars.insert(name, binding);
                }
                walk_node(child, w, &mut part, WalkFlags::default(), Vec::new())?;
                note_part_cd(&part, state);
            }
            _ => {
                walk_word_substitutions(child, w, state, WalkFlags::default())?;
            }
        }
    }
    reject_redirect_extras(extras, w)
}

fn loop_var_name(node: Node, w: &W) -> String {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "variable_name" {
            return node_text(child, w);
        }
    }
    String::new()
}

fn walk_c_style_for<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "do_group" => {
                let mut part = state.snapshot();
                walk_node(child, w, &mut part, WalkFlags::default(), Vec::new())?;
                note_part_cd(&part, state);
            }
            _ => walk_word_substitutions(child, w, state, WalkFlags::default())?,
        }
    }
    reject_redirect_extras(extras, w)
}

fn walk_case<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "case_item" => {
                let mut part = state.snapshot();
                walk_case_item(child, w, &mut part)?;
                note_part_cd(&part, state);
            }
            "case" | "in" | "esac" | ";" | "\n" => {}
            _ => walk_word_substitutions(child, w, state, WalkFlags::default())?,
        }
    }
    reject_redirect_extras(extras, w)
}

fn walk_case_item<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    let mut body: Vec<Node> = Vec::new();
    for c in &children {
        match c.kind() {
            ")" | ";;" | ";&" | ";;&" | "|" => {}
            kind if is_wordish(kind) => {
                walk_word_substitutions(*c, w, state, WalkFlags::default())?;
            }
            kind if is_commandish(kind) => body.push(*c),
            _ => {}
        }
    }
    if body.is_empty() {
        return Ok(());
    }
    // The arm-head `time` demotion is consumed by a separator after the `)`
    // (`case x in x) time cd /tmp;; esac` demotes; a newline tracks).
    let paren_end = children
        .iter()
        .find(|c| c.kind() == ")")
        .map_or(0, tree_sitter::Node::end_byte);
    let demote = !body
        .first()
        .is_some_and(|c| head_has_separator(&w.src, paren_end, c.start_byte()));
    let mut part = state.snapshot();
    walk_sequence_of(
        &body,
        w,
        &mut part,
        WalkFlags {
            time_external: demote,
            ..WalkFlags::default()
        },
        &[],
    )?;
    note_part_cd(&part, state);
    Ok(())
}

fn walk_compound<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    // `(( ... ))` arithmetic command — substitutions inside execute; nothing else does.
    if children.iter().any(|c| c.kind() == "((") {
        reject_redirect_extras(extras, w)?;
        for c in &children {
            walk_word_substitutions(*c, w, state, WalkFlags::default())?;
        }
        return Ok(());
    }
    // `{ ...; }` brace group — runs in the current shell: a cd inside leaks.
    let entry_count = state.cd_count;
    let body: Vec<Node> = children
        .iter()
        .copied()
        .filter(|c| is_commandish(c.kind()))
        .collect();
    walk_sequence_of(&body, w, state, WalkFlags::default(), extras)?;
    if state.cd_count != entry_count {
        state.cwd = None;
    }
    Ok(())
}

fn walk_subshell<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut snap = state.snapshot();
    let mut cursor = node.walk();
    let children: Vec<Node> = node.children(&mut cursor).collect();
    let body: Vec<Node> = children
        .iter()
        .copied()
        .filter(|c| is_commandish(c.kind()))
        .collect();
    walk_sequence_of(&body, w, &mut snap, WalkFlags::default(), extras)
}

fn walk_function<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    extras: &[String],
) -> Result<(), String> {
    reject_redirect_extras(extras, w)?;
    // A function body does not execute at definition time — validate it anyway.
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut snap = state.snapshot();
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if is_commandish(child.kind()) {
            walk_node(child, w, &mut snap, WalkFlags::default(), Vec::new())?;
        }
    }
    Ok(())
}

fn walk_pipeline<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
    extras: &[String],
) -> Result<(), String> {
    let mut g = LastStartGuard::new(w);
    let w = g.w();
    let mut cursor = node.walk();
    let members: Vec<Node> = node
        .children(&mut cursor)
        .filter(|c| is_commandish(c.kind()))
        .collect();
    let base = state.snapshot();
    for (i, m) in members.iter().enumerate() {
        let mflags = if i == 0 {
            flags
        } else {
            WalkFlags {
                time_external: false,
                ..flags
            }
        };
        let mextras = if i + 1 == members.len() {
            extras.to_vec()
        } else {
            Vec::new()
        };
        let mut mstate = base.snapshot();
        walk_node(*m, w, &mut mstate, mflags, mextras)?;
    }
    Ok(())
}

/// `declare`/`local`/`typeset`/`readonly`/`export` bind their assignments
/// (`export TMPDIR=/etc` re-binds it outside the temporary folder). Option words and bare names do not
/// change bindings; non-identifier words are skipped by bash and left unbound.
fn walk_declaration<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    // Two passes mirroring bash: ALL substitutions expand before ANY assignment
    // applies (`export MYTMP=/tmp x=$(echo $MYTMP)` expands with MYTMP unset).
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        walk_word_substitutions(child, w, state, WalkFlags::default())?;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        match child.kind() {
            "variable_assignment" => {
                let text = node_text(child, w);
                check_git_env_binding(&text)?;
                bind_assignment_word(&text, state);
            }
            "string" => {
                let text = node_text(child, w);
                if let Some((inner, _)) = scan::strip_outer_quotes(&text) {
                    check_git_env_binding(inner)?;
                    bind_assignment_word(inner, state);
                }
            }
            kind if is_wordish(kind) => {
                let text = node_text(child, w);
                check_git_env_binding(&text)?;
                bind_assignment_word(&text, state);
            }
            _ => {}
        }
    }
    Ok(())
}

/// `unset NAME` models an EMPTY binding (bash expands `$NAME` to ''), not a reset.
fn walk_unset<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        walk_word_substitutions(child, w, state, WalkFlags::default())?;
        match child.kind() {
            "variable_name" | "word" => {
                let text = node_text(child, w);
                let name = scan::strip_quoted_word(&text);
                if !name.starts_with('-') && !name.is_empty() {
                    state.vars.insert(name.to_string(), BoundValue::Empty);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn bind_assignments<'a>(
    node: Node,
    w: &W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    if node.kind() == "variable_assignment" {
        let text = node_text(node, w);
        check_git_env_binding(&text)?;
        bind_assignment_word(&text, state);
        return Ok(());
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if child.kind() == "variable_assignment" {
            let text = node_text(child, w);
            check_git_env_binding(&text)?;
            bind_assignment_word(&text, state);
        }
    }
    Ok(())
}

/// Synthetic anchor for a `mktemp` binding (`NAME=$(mktemp -d)`): the directory
/// the call lands in plus one level. Any `mktemp` result lives exactly one level
/// below that directory, so `..` chains over the anchor give the same verdict.
fn temp_anchor_path(landing: &Path) -> PathBuf {
    landing.join(TEMP_ANCHOR_SEGMENT)
}

const TEMP_ANCHOR_SEGMENT: &str = "__mahbot_temp__";

/// Placeholder segment for an unbound variable used as an opaque suffix after
/// a temp anchor. Must not contain `/` or `..`.
const OPAQUE_SEGMENT: &str = "__mahbot_opaque__";

fn is_under_temp_prefix(out: &str, state: &ValidationState) -> bool {
    let p = Path::new(out);
    p.is_absolute() && crate::tools::path::is_path_under_roots(p, &state.ctx.temp_roots)
}

/// The folder BSD's `mktemp` uses when the command line names none: a bare call lands in the
/// owner's per-user temp folder, which ignores `TMPDIR`. `None` when that place is not one the
/// guard accepts.
fn mktemp_landing_root(ctx: &CheckContext) -> Option<PathBuf> {
    let root = crate::temp::bare_mktemp_landing_root();
    ctx.temp_roots.contains(&root).then_some(root)
}

fn parse_var_ref(rest: &str) -> Option<(&str, usize)> {
    let after_dollar = rest.strip_prefix('$')?;
    if let Some(braced) = after_dollar.strip_prefix('{') {
        let end = braced.find('}')?;
        let name = &braced[..end];
        if name.is_empty()
            || name.contains([':', '-', '=', '?', '+', '/', '#', '%', '!', '@', '*', '['])
        {
            return None;
        }
        return Some((name, end + 3)); // $ { name }
    }
    let name = after_dollar
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect::<String>();
    if name.is_empty() {
        return None;
    }
    Some((&after_dollar[..name.len()], name.len() + 1))
}

/// `Some((name, span, empty_takes_default, default))` for a `${NAME:-DEFAULT}`/
/// `${NAME-DEFAULT}` reference. `:-` takes the default for an empty value too, which the
/// caller must not read as an empty expansion. The default's own text is judged only for
/// a variable the command binds (see [`reference`]); for an inherited one it can point
/// anywhere.
fn parse_default_ref(rest: &str) -> Option<(&str, usize, bool, &str)> {
    if !rest.starts_with("${") {
        return None;
    }
    let (content, next) = scan::substitution_span(rest, 0)?;
    let name_end = content.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))?;
    if name_end == 0 {
        return None;
    }
    let after = &content[name_end..];
    let (empty_takes_default, op_len) = if after.starts_with(":-") {
        (true, 2)
    } else if after.starts_with('-') && !after.starts_with("--") {
        (false, 1)
    } else {
        return None;
    };
    Some((
        &content[..name_end],
        next,
        empty_takes_default,
        &content[name_end + op_len..],
    ))
}

/// The contribution of a `${NAME:-DEFAULT}` default: its own text when it is a simple
/// literal, else unknown — a default carrying another expansion can point anywhere.
fn default_text(default: &str) -> BoundValue {
    if default.contains(['$', '`', '\\', '"', '\'', '}']) {
        BoundValue::Unknown
    } else {
        BoundValue::Word(default.to_string())
    }
}

/// The value the command determines for `$name`: the tracked cwd for `$PWD`, a
/// binding the command made, else unknown — the guard reads no environment, so an
/// inherited variable is never known.
fn bound_value(name: &str, state: &ValidationState) -> BoundValue {
    if name == "PWD" {
        return match state.vars.get(name) {
            // Explicit assignment wins: `PWD=/etc` must not be masked by the tracked CWD.
            Some(bound) => bound.clone(),
            None => match &state.cwd {
                Some(cwd) => BoundValue::Word(cwd.to_string_lossy().into_owned()),
                None => BoundValue::Unknown,
            },
        };
    }
    state.vars.get(name).cloned().unwrap_or(BoundValue::Unknown)
}

/// What a word names, as the command itself determines it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Known {
    /// Exactly one field.
    One(String),
    /// Several fields, any of which may be the word's value at run time: a loop
    /// variable bound to several literals, or an unquoted expansion carrying
    /// whitespace. Never one path.
    Many(Vec<String>),
    /// No field at all (an unquoted expansion of an empty value).
    Empty,
    /// Not the command's to determine.
    Unknown,
}

/// The `$…` reference at the start of `rest` (which begins with `$`) and what it
/// contributes. `None` when `rest` carries no reference — a lone `$` is literal text.
fn reference(rest: &str, state: &ValidationState) -> Option<(usize, BoundValue)> {
    // ANSI-C and translated quoting: the escapes can spell any character.
    if rest.starts_with("$'") || rest.starts_with("$\"") {
        return Some((rest.len(), BoundValue::Unknown));
    }
    // The special parameters carry values this judgement does not model (`set -- -i`
    // makes `$@` a flag).
    if let Some(next) = rest[1..].chars().next()
        && matches!(next, '@' | '*' | '?' | '!' | '#' | '0'..='9')
    {
        return Some((rest.len(), BoundValue::Unknown));
    }
    if let Some((name, span)) = parse_var_ref(rest) {
        return Some((span, referenced(name, bound_value(name, state))));
    }
    if let Some((name, span, empty_takes_default, default)) = parse_default_ref(rest) {
        let binding = bound_value(name, state);
        // The default is taken only for a binding the command made whose value is empty
        // under `:-`; an inherited variable's default can point anywhere, so it is unknown.
        let empty = matches!(&binding, BoundValue::Empty)
            || matches!(&binding, BoundValue::Word(text) if text.is_empty());
        let contributed = if empty && empty_takes_default {
            default_text(default)
        } else {
            referenced(name, binding)
        };
        return Some((span, contributed));
    }
    // `$(…)`, `$((…))`, `${NAME:+…}` — computed.
    scan::substitution_span(rest, 0)
        .is_some()
        .then_some((rest.len(), BoundValue::Unknown))
}

/// A binding as the reference to it contributes: an unbound `$RANDOM` is one opaque segment
/// rather than an unknown word.
fn referenced(name: &str, binding: BoundValue) -> BoundValue {
    match binding {
        BoundValue::Unknown if name == "RANDOM" => BoundValue::Opaque,
        binding => binding,
    }
}

/// The one judgement of what a path a command acts on names: a literal is known as
/// itself, a variable the same command bound to one word is known as that word, and
/// anything else — unset, inherited, computed, or several words — is unknown. The
/// directory change, the partly quoted path, the print-mode `sed` operand and the
/// read-only git operand all read this.
fn known_word(word: &str, state: &ValidationState) -> Known {
    known_word_origin(word, state).0
}

/// [`known_word`] plus where the word came from: the `mktemp` binding whose anchor it names
/// outright, when its whole value is that anchor reached through whole `.` segments and
/// slashes (`cd "$T/"`). A literal spelling of the anchor's text carries no origin, and two
/// bare `mktemp` calls share one anchor, so only the binding the word names is read.
fn known_word_origin(word: &str, state: &ValidationState) -> (Known, Option<TempOrigin>) {
    let word = word.trim();
    if word.is_empty() {
        return (Known::Empty, None);
    }
    let mut w = WordState {
        candidates: vec![vec![String::new()]],
        ..WordState::default()
    };
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < word.len() {
        let rest = &word[i..];
        let c = rest.chars().next().expect("i < len");
        if in_single {
            if c == '\'' {
                in_single = false;
            } else {
                w.push_char(c);
            }
            w.started = true;
            i += c.len_utf8();
            continue;
        }
        match c {
            '\\' => {
                // A word-final backslash cannot name a concrete path.
                let Some(next) = rest[1..].chars().next() else {
                    return (Known::Unknown, None);
                };
                // A backslash-newline is a line continuation: the shell removes both, so
                // the word continues with the next line's text — `"/tmp/..\<newline>/etc"`
                // names `/tmp/../etc`, whatever the quotes.
                if next == '\n' {
                    i += 2;
                    continue;
                }
                // Outside double quotes a backslash escapes any character; inside, only
                // these four lose it.
                if !in_double || matches!(next, '$' | '\\' | '`' | '"') {
                    w.push_char(next);
                } else {
                    w.push_char('\\');
                    w.push_char(next);
                }
                w.started = true;
                i += 1 + next.len_utf8();
            }
            // A single quote only opens quoting outside double quotes; inside them it is
            // ordinary text, and a `$` after it still expands.
            '\'' if !in_double => {
                in_single = true;
                w.started = true;
                i += 1;
            }
            '"' => {
                in_double = !in_double;
                w.started = true;
                i += 1;
            }
            '`' => return (Known::Unknown, None),
            '$' => {
                let Some((span, contributed)) = reference(rest, state) else {
                    w.push_char('$'); // a lone `$` is literal text
                    w.started = true;
                    i += 1;
                    continue;
                };
                if let Some(known) = apply_reference(&mut w, contributed, in_double, state) {
                    return (known, None);
                }
                i += span;
            }
            _ => {
                w.push_char(c);
                w.started = true;
                i += c.len_utf8();
            }
        }
    }
    // The tail after the first opaque suffix is unverifiable: a `..` there escapes.
    if let Some(start) = w.opaque_at
        && w.candidates[0][0][start..]
            .split('/')
            .any(|seg| seg == "..")
    {
        return (Known::Unknown, None);
    }
    let origin = temp_origin(&w);
    let mut fields: Vec<String> = w
        .candidates
        .iter()
        .flatten()
        .filter(|field| !field.is_empty())
        .cloned()
        .collect();
    let known = match fields.len() {
        // A quoted empty is a word; an unquoted empty expansion is no word at all.
        0 if w.started => Known::One(String::new()),
        0 => Known::Empty,
        1 => Known::One(fields.remove(0)),
        _ => Known::Many(fields),
    };
    (known, origin)
}

/// The `mktemp` binding origin of a finished word: the binding's anchor when the word's whole
/// value is that anchor, reached through whole `.` segments and slashes (`"$T/"`, `"$T/."`).
/// `"$T.."` names a different file, which the call never made, so a `cd` to it fails and the
/// folder stays unknown.
fn temp_origin(w: &WordState) -> Option<TempOrigin> {
    let origin = w.temp_origin.as_ref()?;
    let [fields] = &w.candidates[..] else {
        return None;
    };
    let [field] = &fields[..] else {
        return None;
    };
    let suffix = field.strip_prefix(origin.anchor.as_str())?;
    let mut segments = suffix.split('/');
    let reached = segments.next().is_some_and(str::is_empty)
        && segments.all(|segment| segment.is_empty() || segment == ".");
    reached.then(|| origin.clone())
}

/// The word being assembled: one candidate per expansion path, each a list of fields.
#[derive(Default)]
struct WordState {
    /// A loop variable over `a b` gives two candidates; an unquoted expansion's
    /// whitespace opens a new field in each, so the literal text on either side stays
    /// with the field it touches (`--$c=x` with `c="a b"` is `--a` and `b=x`).
    candidates: Vec<Vec<String>>,
    /// Quoting or literal text opened a field: `""` is a word, `$X` with `X=` is none.
    started: bool,
    /// Where the unbound `$RANDOM` segment begins in the one open field.
    opaque_at: Option<usize>,
    /// The `mktemp` anchor inserted as the one field's whole start: only text this records
    /// is a directory the command made.
    temp_origin: Option<TempOrigin>,
}

/// The most candidates one word may carry and the most fields one candidate may hold:
/// several expansions multiply and an unquoted one splits, so a word repeating a value would
/// otherwise build their product. Past this many the word is no path any reading accepts, and
/// it is judged unknown instead of being built.
const MAX_WORD_PARTS: usize = 64;

impl WordState {
    /// Append literal text to the open field of every candidate.
    fn push(&mut self, text: &str) {
        for candidate in &mut self.candidates {
            candidate
                .last_mut()
                .expect("a candidate has a field")
                .push_str(text);
        }
    }

    fn push_char(&mut self, c: char) {
        let mut buf = [0; 4];
        self.push(c.encode_utf8(&mut buf));
    }
}

/// Apply one `$…` reference to the word being assembled. `Some` is the word's final
/// verdict (an expansion that is not one known path).
fn apply_reference(
    w: &mut WordState,
    contributed: BoundValue,
    in_double: bool,
    state: &ValidationState,
) -> Option<Known> {
    match contributed {
        // Inside double quotes an expansion's whitespace is literal text.
        BoundValue::Word(text) | BoundValue::Derived(text) if in_double => w.push(&text),
        BoundValue::Word(text) | BoundValue::Derived(text) => {
            // An unquoted expansion splits on its own whitespace: the first field joins
            // the open one, the rest open new fields. An empty piece is a field boundary,
            // not nothing — `f="a "; git diff $f--output=x` runs `git diff a --output=x` —
            // so the split keeps them. The fields are bounded like the candidates, so a
            // word repeating a many-field value cannot build work quadratic in its length.
            let pieces: Vec<&str> = text.split(char::is_whitespace).collect();
            if w.candidates
                .iter()
                .any(|candidate| candidate.len().saturating_add(pieces.len()) > MAX_WORD_PARTS)
            {
                return Some(Known::Unknown);
            }
            for candidate in &mut w.candidates {
                let mut pieces = pieces.iter();
                if let Some(first) = pieces.next() {
                    candidate
                        .last_mut()
                        .expect("a candidate has a field")
                        .push_str(first);
                }
                candidate.extend(pieces.map(|piece| (*piece).to_string()));
            }
        }
        // The anchor is one path segment of text; its origin is kept only when it is the
        // word's whole start, so a spelling that merely ends with the same text has none.
        BoundValue::Temp(origin) => {
            let at_start = w.candidates.len() == 1
                && w.candidates[0].len() == 1
                && w.candidates[0][0].is_empty();
            w.push(&origin.anchor);
            if at_start {
                w.temp_origin = Some(origin);
            }
        }
        BoundValue::Words(words) => {
            if words.is_empty() || w.opaque_at.is_some() {
                return Some(Known::Unknown);
            }
            // A loop variable is one word per iteration: each candidate carries the
            // literal prefix and, later, the literal suffix.
            if w.candidates.len().saturating_mul(words.len()) > MAX_WORD_PARTS {
                return Some(Known::Unknown);
            }
            w.candidates = w
                .candidates
                .iter()
                .flat_map(|candidate| {
                    words.iter().map(move |word| {
                        let mut fields = candidate.clone();
                        fields
                            .last_mut()
                            .expect("a candidate has a field")
                            .push_str(word);
                        fields
                    })
                })
                .collect();
            w.started = true;
        }
        BoundValue::Empty => {}
        BoundValue::Opaque => {
            // A random segment can be neither `..` nor a path of its own: it stands only
            // as one segment of a word that is otherwise a single literal temp path.
            let [fields] = &mut w.candidates[..] else {
                return Some(Known::Unknown);
            };
            let [field] = &mut fields[..] else {
                return Some(Known::Unknown);
            };
            if !is_under_temp_prefix(field, state) {
                return Some(Known::Unknown);
            }
            let at = field.len();
            field.push_str(OPAQUE_SEGMENT);
            w.opaque_at = Some(at);
            w.started = true;
        }
        BoundValue::Unknown => return Some(Known::Unknown),
    }
    None
}

/// An unquoted expansion's text split on whitespace — bash's IFS field splitting.
fn fields_of(text: &str) -> Vec<String> {
    text.split(char::is_whitespace)
        .filter(|field| !field.is_empty())
        .map(str::to_string)
        .collect()
}

/// Resolve a path word (mutator argument, redirect target, or flag value) into an
/// absolute path: the word's one known value, resolved against the tracked cwd.
/// `None` when it is not exactly one known path — unknown or several values, a
/// tilde, a relative glob, or no tracked cwd.
fn resolve_path_word(word: &str, state: &ValidationState) -> Option<std::path::PathBuf> {
    let Known::One(text) = known_word(word, state) else {
        return None;
    };
    resolve_known_path(&text, state)
}

/// [`resolve_path_word`] on an already-expanded value.
fn resolve_known_path(text: &str, state: &ValidationState) -> Option<std::path::PathBuf> {
    if text.is_empty() || text.starts_with('~') {
        return None;
    }
    let p = Path::new(text);
    if p.is_absolute() {
        return Some(p.to_path_buf());
    }
    // Relative globs stay rejected — they could match workspace files.
    if crate::tools::path::contains_glob(text, false) {
        return None;
    }
    Some(state.cwd.as_ref()?.join(p))
}

/// True when a path word resolves outside every allowed temp root (or cannot be proven
/// under one) — the temp-write contract gate. On unix a word that expands to several
/// fields is judged field by field: an unquoted expansion is separate argv words, each of
/// which the command acts on, so all of them must stay inside. `accepted` is the caller's
/// per-field allowance on top of the temp rule (a write device, for a path the command
/// opens for output).
fn word_writes_outside(
    word: &str,
    state: &ValidationState,
    accepted: fn(&str, &ValidationState) -> bool,
) -> bool {
    if state.ctx.platform == ShellPlatform::Windows {
        // The cmd.exe path model: a drive-letter path is not a host `Path` on every host.
        return !windows::under_temp(word, state.ctx);
    }
    let outside = |text: &str| !accepted(text, state) && text_writes_outside_temp(text, state);
    match known_word(word, state) {
        Known::One(text) => outside(&text),
        Known::Many(fields) => fields.is_empty() || fields.iter().any(|field| outside(field)),
        Known::Empty | Known::Unknown => true,
    }
}

/// [`word_writes_outside`] with no allowance: the temp rule alone.
fn writes_outside_temp(word: &str, state: &ValidationState) -> bool {
    word_writes_outside(word, state, |_, _| false)
}

/// [`writes_outside_temp`] on one already-expanded value.
fn text_writes_outside_temp(text: &str, state: &ValidationState) -> bool {
    resolve_known_path(text, state).is_none_or(|path| !is_path_under_temp(&path, state.ctx))
}

fn is_path_under_temp(path: &std::path::Path, ctx: &CheckContext) -> bool {
    if !crate::tools::path::is_path_under_roots(path, &ctx.temp_roots) {
        return false;
    }
    // Canonicalize (walking up parents for not-yet-existing paths): a symlink
    // inside a temp root pointing outside it must not count as a temp path.
    let mut probe = path;
    loop {
        if let Ok(canon) = std::fs::canonicalize(probe) {
            return crate::tools::path::is_path_under_roots(&canon, &ctx.temp_roots);
        }
        let Some(parent) = probe.parent() else {
            return true;
        };
        if parent == probe {
            return true;
        }
        probe = parent;
    }
}

/// True when an environment variable name is a refused `GIT_*` binding: git reads
/// them as exec vectors (GIT_EXTERNAL_DIFF, GIT_SSH_COMMAND, GIT_CONFIG_*,
/// GIT_DIR, GIT_EXEC_PATH, GIT_TRACE*, GIT_ASKPASS), all invisible to the
/// subcommand allowlist. `GIT_PAGER` is the carved-out exception (git paginates
/// only on a TTY, and the shell tool captures through pipes). The Windows caller
/// folds the name first: cmd matches variable names case-insensitively.
fn git_env_name_denied(name: &str) -> bool {
    name.starts_with("GIT_") && name != "GIT_PAGER"
}

/// Reject `GIT_*` env bindings (quote-stripped) through [`git_env_name_denied`].
/// Also fires on non-git commands (`GIT_DIR=/tmp ls`): fail-closed trade-off
/// closing transitive git invocation. MahBot's git module sets `GIT_CONFIG_*` on
/// the spawned `Command` (not via the shell), so the layers don't conflict.
fn check_git_env_binding(word: &str) -> Result<(), String> {
    let w = scan::strip_quoted_word(word);
    if let Some((name, _)) = w.split_once('=')
        && git_env_name_denied(name)
    {
        return reject(
            word,
            &format!(
                "`{name}` environment bindings are not allowed — git env vars can execute programs (GIT_EXTERNAL_DIFF, GIT_SSH_COMMAND, ...)."
            ),
            "run git without GIT_* environment assignments.",
        );
    }
    Ok(())
}

fn apply_env_bindings(
    words: &[&str],
    state: &mut ValidationState,
    export_verb: Option<(usize, &str)>,
) -> Result<(), String> {
    let first_non_assign = words
        .iter()
        .position(|w| !super::is_env_assignment(w))
        .unwrap_or(words.len());
    for w in &words[..first_non_assign] {
        check_git_env_binding(w)?;
        bind_assignment_word(w, state);
    }
    if let Some((idx, v)) = export_verb
        && v == "export"
    {
        for w in &words[idx + 1..] {
            check_git_env_binding(w)?;
            bind_assignment_word(w, state);
        }
    }
    Ok(())
}

/// Bind a single `NAME=value` assignment word, stripping balanced quotes first so
/// `export "TMPDIR=/etc"` and `"TMPDIR"=/etc` bind by their unquoted name/value.
fn bind_assignment_word(w: &str, state: &mut ValidationState) {
    let Some((name, value)) = w.split_once('=') else {
        return;
    };
    apply_single_binding(name, value, state);
}

/// Bind a single `NAME=value` assignment to what the command itself made of the
/// value: one word, a `mktemp` anchor, or an empty binding. A value computed from another
/// expansion is a derived word — known where a path is judged, never a command word — and
/// one that is several words or unprovable is unknown: the guard never guesses what a
/// variable holds.
fn apply_single_binding(name: &str, value: &str, state: &mut ValidationState) {
    let name = scan::strip_quoted_word(name);
    if name.is_empty() || name.starts_with('-') {
        return;
    }
    // A single-quoted value is literal text: no expansion, no substitution.
    let (clean, single_quoted) =
        scan::strip_outer_quotes(value).map_or((value, false), |(c, q)| (c, q));
    if !single_quoted && let Some(binding) = mktemp_binding(clean, state) {
        state.vars.insert(name.to_string(), binding);
        return;
    }
    let bound = if single_quoted {
        BoundValue::Word(clean.to_string())
    } else {
        match known_word_origin(value, state) {
            // A value that is a `mktemp` anchor outright keeps the provenance: `U="$T"` names
            // the directory the same call made.
            (Known::One(_), Some(origin)) => BoundValue::Temp(origin),
            (Known::One(word), None) if clean.contains(['$', '`']) => BoundValue::Derived(word),
            (Known::One(word), None) => BoundValue::Word(word),
            (Known::Empty, _) => BoundValue::Empty,
            (Known::Many(_) | Known::Unknown, _) => BoundValue::Unknown,
        }
    };
    state.vars.insert(name.to_string(), bound);
}

fn substitution_body(value: &str) -> Option<&str> {
    value
        .strip_circumfix("$(", ')')
        .or_else(|| value.strip_circumfix('`', '`'))
}

/// Detect a `NAME=$(mktemp …)` assignment and return its binding: a fresh name under
/// a temp root, unknown but provably one level below the directory the call lands in
/// — `-p DIR`, the template's own directory, or where a bare `mktemp` lands. `dir` records a
/// directory-creating call (`-d`). `None` when the call is not a provable `mktemp` under a temp
/// root — the variable then binds unknown.
///
/// The landing directory must provably exist (now, or via an earlier `mkdir`): mktemp
/// never creates it, so a missing one errors and binds empty — a false temp anchor. A
/// template counts only when it resolves under a temp root, both flavours make a name from it
/// (it ends in the random part, `XXXXXX`) and that name can exist.
fn mktemp_binding(value: &str, state: &ValidationState) -> Option<BoundValue> {
    let inner = substitution_body(value)?;
    let mut words = inner.split_whitespace();
    if words.next()? != "mktemp" {
        return None;
    }
    let args: Vec<&str> = words.collect();
    let call = parse_mktemp(&args)?;
    if let Some(template) = call.template {
        let template = scan::strip_quoted_word(template);
        if !template.ends_with("XXXXXX") || !template_name_fits(template) {
            return None;
        }
    }
    let MktempPlace::At(landing) = mktemp_place(&call, state) else {
        return None;
    };
    Some(BoundValue::Temp(TempOrigin {
        anchor: temp_anchor_path(&landing).to_string_lossy().into_owned(),
        dir: call.dir,
    }))
}

/// Whether the name a template makes can exist: a component past the filesystem's 255-byte
/// limit cannot be created, so the call fails and binds nothing.
fn template_name_fits(template: &str) -> bool {
    Path::new(template)
        .file_name()
        .is_some_and(|name| name.len() <= 255)
}

/// What a `mktemp` command line says: where it makes its name (`-p`), from what template,
/// whether the name is a directory (`-d`), and whether it creates anything at all (`-u`).
struct MktempCall<'a> {
    target_dir: Option<&'a str>,
    template: Option<&'a str>,
    dir: bool,
    creates: bool,
}

/// Parse a `mktemp` command line's arguments. `None` for an option the guard does not model:
/// the tables are an under-approximation of "harmless", so an unmodelled spelling refuses.
///
/// Where the name goes is read from `-p DIR` (attached as `-pDIR` too) and the positional
/// template alone. `-t` and every other `--…` word are refused: the guard models only the short
/// spellings below, and a name it cannot place must not be approved.
///
/// `-d`/`--directory` decides whether the name is a directory, `-q`/`--quiet` changes only what
/// is printed, and `-u`/`--dry-run` makes no name at all, so a binding built on it is unknown.
fn parse_mktemp<'a>(args: &[&'a str]) -> Option<MktempCall<'a>> {
    let mut call = MktempCall {
        target_dir: None,
        template: None,
        dir: false,
        creates: true,
    };
    let mut options_ended = false;
    let mut i = 0;
    while i < args.len() {
        let arg = args[i];
        if !options_ended {
            if arg == "--" {
                options_ended = true;
                i += 1;
                continue;
            }
            if arg == "-p" {
                call.target_dir = Some(*args.get(i + 1)?);
                i += 2;
                continue;
            }
            // `-pDIR` is one word to getopt on both flavours.
            if let Some(dir) = arg.strip_prefix("-p").filter(|rest| !rest.is_empty()) {
                call.target_dir = Some(dir);
                i += 1;
                continue;
            }
            match arg {
                "-d" | "--directory" => {
                    call.dir = true;
                    i += 1;
                    continue;
                }
                "-q" | "--quiet" => {
                    i += 1;
                    continue;
                }
                // `-u` prints the name without making it, so a binding built on it is unknown.
                "-u" | "--dry-run" => {
                    call.creates = false;
                    i += 1;
                    continue;
                }
                _ if arg.starts_with('-') => return None,
                _ => {}
            }
        }
        if call.template.is_some() {
            return None; // a second template is a usage error
        }
        call.template = Some(arg);
        i += 1;
    }
    Some(call)
}

/// Where a `mktemp` call makes its name.
enum MktempPlace {
    /// The name is made here, and the place is one the guard accepts.
    At(PathBuf),
    /// The call creates nothing: `-u`.
    Nothing,
    /// The place is outside the accepted temp roots, or cannot be proven inside.
    Unknown,
}

/// The place a `mktemp` call writes its name in: `-p DIR` (with the template under it), else
/// the template's own directory, else where a bare `mktemp` lands. The place is the created
/// name's parent, so a template that climbs out (`-p /tmp ../x.XXXXXX`) is outside temp; a
/// template that does not end in `XXXXXX` is created as written by the BSD `mktemp` (GNU
/// rejects it), so it is judged by where it names.
///
/// The two flavours disagree about an absolute template given with `-p` — GNU rejects it, BSD
/// joins it — so the call may make no name at all (leaving the variable empty): unprovable.
fn mktemp_place(call: &MktempCall, state: &ValidationState) -> MktempPlace {
    if !call.creates {
        return MktempPlace::Nothing;
    }
    let template = call.template.map(scan::strip_quoted_word);
    if call.target_dir.is_some() && template.is_some_and(|t| Path::new(t).is_absolute()) {
        return MktempPlace::Unknown;
    }
    let created = match (call.target_dir, template) {
        (Some(dir_word), template) => {
            let Some(dir) = temp_dir_under_temp(dir_word, state) else {
                return MktempPlace::Unknown;
            };
            match template {
                Some(t) => dir.join(t),
                None => return MktempPlace::At(dir),
            }
        }
        // A template names its own path.
        (None, Some(t)) => {
            let Some(created) = resolve_path_word(t, state) else {
                return MktempPlace::Unknown;
            };
            created
        }
        // The bare call makes a name from the flavour's own default template in the temp
        // folder.
        (None, None) => {
            let Some(root) = temp_name_root(state) else {
                return MktempPlace::Unknown;
            };
            return MktempPlace::At(root);
        }
    };
    created.parent().map_or(MktempPlace::Unknown, |parent| {
        temp_dir_path(parent, state).map_or(MktempPlace::Unknown, MktempPlace::At)
    })
}

/// The temp folder a bare `mktemp` makes its name in: BSD's uses the owner's per-user folder
/// whatever `TMPDIR` says, while GNU's reads the `TMPDIR` the command itself set.
fn temp_name_root(state: &ValidationState) -> Option<PathBuf> {
    if state.ctx.bsd_mktemp {
        mktemp_landing_root(state.ctx)
    } else {
        tmpdir_root(state)
    }
}

/// The `$TMPDIR` a `mktemp` call reads its name under: the value the command itself set, else
/// the session's own pinned value. `None` when the command sets one the guard cannot place —
/// a file, a `mktemp` name, several words — the name then lands where it cannot prove.
fn tmpdir_root(state: &ValidationState) -> Option<PathBuf> {
    match state.vars.get("TMPDIR") {
        Some(BoundValue::Word(text) | BoundValue::Derived(text)) => {
            temp_dir_path(Path::new(text), state)
        }
        Some(_) => None,
        None => temp_dir_path(Path::new(&crate::temp::shell_tmpdir()), state),
    }
}

/// True when a `mktemp` invocation writes its name outside the accepted temp roots: `-p DIR`
/// and a template that names a path write where they name, and only a bare call and a template
/// under a temp root land in one.
fn mktemp_rejects(segment: &str, _verb: &str, state: &ValidationState) -> bool {
    let Some(words) = words_without_redirects(segment) else {
        return true;
    };
    let Some(call) = parse_mktemp(&words) else {
        return true;
    };
    !matches!(
        mktemp_place(&call, state),
        MktempPlace::At(_) | MktempPlace::Nothing
    )
}

/// A directory a `mktemp` call creates its name in, when it is provably under a temp root
/// and reachable: `mktemp` never creates it, so a missing one errors and binds empty — a
/// false temp anchor.
fn temp_dir_path(raw: &Path, state: &ValidationState) -> Option<std::path::PathBuf> {
    let normalized = crate::tools::path::normalize_path(raw);
    (is_path_under_temp(&normalized, state.ctx) && path_exists_or_created(raw, &normalized, state))
        .then_some(normalized)
}

/// [`temp_dir_path`] for a word the command may have quoted or bound.
fn temp_dir_under_temp(word: &str, state: &ValidationState) -> Option<std::path::PathBuf> {
    temp_dir_path(&resolve_path_word(word, state)?, state)
}

/// A `cd`/`mktemp` target is provably reachable when the raw path resolves
/// through the filesystem (matching `chdir`/`stat`) or — for `..`-free paths —
/// was recorded by an earlier `mkdir`. A raw path with `..` must already exist.
fn path_exists_or_created(
    raw: &std::path::Path,
    normalized: &std::path::Path,
    state: &ValidationState,
) -> bool {
    raw.is_dir()
        || (!raw
            .components()
            .any(|c| c == std::path::Component::ParentDir)
            && state.created_dirs.contains(normalized))
}

/// Resolve the target of a `cd`/`pushd`/`popd` verb (eval bodies re-parse and
/// reach this through the normal walk). pushd/popd always reset fail-closed; only
/// `cd` tracks. A bare `cd`/`cd -P` or an invalid option resets fail-closed —
/// the cd errors at runtime, so tracking would approve a write in the real CWD.
fn process_cd_words(words: &[&str], cd_idx: usize, verb: &str, state: &mut ValidationState) {
    // Every executed cd/pushd/popd moves the real CWD in the current shell —
    // construct walkers compare this counter to detect the leak.
    state.cd_count += 1;
    if verb != "cd" {
        state.cwd = None;
        return;
    }
    let next = match scan::cd_target_after_options(words, cd_idx + 1) {
        CdScan::Target(_, next) => next,
        CdScan::Bare | CdScan::BadOption => {
            state.cwd = None;
            return;
        }
    };
    // A word after the target is an extra operand (`cd /tmp extra`). The
    // runtime shell ignores extras and executes the cd to the first target;
    // the guard cannot prove the target across shells — reset fail-closed.
    if words.get(next).is_some() {
        state.cwd = None;
        return;
    }
    // The tracked folder moves only when the change resolves to exactly one known
    // path; an empty, multi-field or unknown expansion leaves it unknown, because
    // the shell can land anywhere (an unquoted empty `cd` goes home). The raw word is
    // judged, not the scan's unquoted one: quoting decides whether an empty is a move.
    let Some((path, made_dir)) = cd_target(words[next - 1], state) else {
        state.cwd = None;
        return;
    };
    let normalized = crate::tools::path::normalize_path(&path);
    if !is_path_under_temp(&normalized, state.ctx) {
        // A target outside the accepted roots is tracked only when it exists: a
        // nonexistent one fails the `cd` and the real CWD stays where it was.
        state.cwd = path.is_dir().then_some(path);
        return;
    }
    // Under a temp root a failed `cd` leaves the real CWD one level shallower, where a
    // `..` chain escapes, so the target must exist or have been made by this command.
    state.cwd =
        (made_dir || path_exists_or_created(&path, &normalized, state)).then_some(normalized);
}

/// The `cd` target as the command determines it, and whether the command itself
/// created it as a directory (`mktemp -d`) — a temp anchor is unknown by name but
/// provably a directory the command made. A value that begins with `-` is not a target:
/// `cd` reads it as an option and lands in the home folder, whatever the folder is called.
fn cd_target(target: &str, state: &ValidationState) -> Option<(std::path::PathBuf, bool)> {
    let (known, origin) = known_word_origin(target, state);
    match known {
        // A quoted empty word is not a move: every shell stays where it is (`cd ""`),
        // unlike an unquoted empty expansion, which goes home.
        Known::One(text) if text.is_empty() => state.cwd.clone().map(|cwd| (cwd, false)),
        Known::One(text) if !text.starts_with('-') => {
            let path = resolve_known_path(&text, state)?;
            // The created name reached through a trailing slash or a `.` segment
            // (`cd "$T/"`) is the directory the `mktemp` call made.
            Some((path, origin.is_some_and(|origin| origin.dir)))
        }
        _ => None,
    }
}

/// An `eval` segment evaluates its body in the current shell: the body is
/// decoded (one layer of surrounding quotes) and re-parsed + walked as the
/// command text itself — a `cd` inside tracks (the real CWD moves), and a
/// mutator inside rejects. Unparseable bodies fail closed.
fn handle_eval_body(body_words: &[&str], state: &mut ValidationState) -> Result<(), String> {
    let joined = body_words.join(" ");
    let decoded = if let Some((content, _)) = scan::strip_outer_quotes(&joined) {
        content.to_string()
    } else {
        // Unquoted body: strip quotes so the re-parse sees the words
        // eval would split on.
        let mut s = String::with_capacity(joined.len());
        s.extend(joined.chars().filter(|c| !matches!(c, '\'' | '"')));
        s
    };
    if decoded.trim().is_empty() {
        return Ok(());
    }
    // Each `eval` level re-parses and walks its body in this same call stack, so it spends a
    // share of the walk's nesting budget: a chain of bodies cannot multiply the tree bound.
    if state.walk_depth + EVAL_LEVEL_COST > MAX_WALK_DEPTH {
        return Err(too_deep_error(&decoded));
    }
    state.walk_depth += EVAL_LEVEL_COST;
    let walked = parse_and_walk(&decoded, state);
    state.walk_depth -= EVAL_LEVEL_COST;
    walked
}

/// Parse `text` with the bash grammar the guard reads every command with: `Err`
/// when the parser cannot be created, `Ok(None)` when the parse yielded no tree.
/// [`parse_and_walk`] refuses both fail-closed; [`check_line_divergences`] leaves a
/// text it cannot read to the mode that can run it.
fn parse_bash(text: &str) -> Result<Option<Tree>, String> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_bash::LANGUAGE.into())
        .map_err(|_| "failed to initialize the bash parser".to_string())?;
    Ok(parser.parse(text, None))
}

/// Parse `text` with the bash grammar and walk it against `state` (used for
/// the top-level command and for re-parsed `eval` bodies).
fn parse_and_walk(text: &str, state: &mut ValidationState) -> Result<(), String> {
    let Some(tree) = parse_bash(text)? else {
        return Err("failed to parse the command".to_string());
    };
    let root = tree.root_node();
    if root.has_error() {
        return Err(parse_error(text, state.ctx.platform));
    }
    let depth = tree_depth(root);
    if state.walk_depth + depth > MAX_WALK_DEPTH {
        return Err(too_deep_error(text));
    }
    state.walk_depth += depth;
    let walked = walk_tree(root, text, state);
    state.walk_depth -= depth;
    walked
}

/// Walk one parsed tree — [`parse_and_walk`]'s body, which has charged the tree's depth to
/// the nesting budget.
fn walk_tree(root: Node, text: &str, state: &mut ValidationState) -> Result<(), String> {
    // The Windows whole-line divergences (a comment, an unquoted `;`, a heredoc)
    // are refused here, once for the whole command string and in every nesting
    // position: the layer decides them in this scan rather than in the walker
    // below, whose handlers are the unix-shaped ones. See [`windows::check_line`].
    windows::check_line(root, text, state.ctx.platform)?;
    let mut w = W {
        src: text.to_string(),
        last_start: state.snapshot(),
    };
    walk_node(root, &mut w, state, WalkFlags::default(), Vec::new())
}

/// Record temp directories created by an approved `mkdir` segment (normalized
/// paths) so a later `cd` in the same command chain can track them even though
/// they did not exist at validation time. With `-p`/`--parents` the ancestors
/// are recorded too — `mkdir -p` creates them along the way.
fn record_mkdir_targets(segment: &str, state: &mut ValidationState) {
    let parents = segment
        .split_whitespace()
        .any(|w| w == "-p" || w == "--parents");
    for arg in non_flag_path_args(segment) {
        let Some(resolved) = resolve_path_word(&arg, state) else {
            continue;
        };
        let dir = crate::tools::path::normalize_path(&resolved);
        if !is_path_under_temp(&dir, state.ctx) {
            continue;
        }
        if parents {
            // `-p` creates the whole chain, so every ancestor is provable.
            state.created_dirs.insert(dir.clone());
            let mut d = dir;
            while let Some(parent) = d.parent() {
                d = parent.to_path_buf();
                if !is_path_under_temp(&d, state.ctx) {
                    break;
                }
                state.created_dirs.insert(d.clone());
            }
        } else if dir.parent().is_some_and(|p| {
            // Without `-p`, mkdir fails when the parent is absent at runtime:
            // a target is only provably created when its immediate parent
            // exists at validation time or was created by `mkdir` earlier in
            // this chain.
            p.is_dir()
                || state
                    .created_dirs
                    .contains(&crate::tools::path::normalize_path(p))
        }) {
            state.created_dirs.insert(dir);
        }
    }
}

/// The for-loop variable's binding: a temp anchor when every header word is a temp path
/// by its own text (`for f in /tmp/*.db`), otherwise the literals when every field of every
/// iteration cannot be an option (`for f in a b`). Each value is bound field by field, because
/// an unquoted `$f` splits a value that carries whitespace at the use site; a quoted use of
/// such a value is refused with it. Anything else leaves the variable unbound.
fn loop_var_binding(words: &[String], state: &ValidationState) -> Option<BoundValue> {
    if words.is_empty() {
        return None;
    }
    if let Some(dir) = temp_loop_dir(words, state) {
        return Some(BoundValue::Temp(TempOrigin {
            anchor: temp_anchor_path(&dir).to_string_lossy().into_owned(),
            dir: false,
        }));
    }
    let mut literals = Vec::with_capacity(words.len());
    for word in words {
        // Every iteration is one field: an unquoted `$f` splits a literal that carries
        // whitespace, and any field that could be an option leaves the variable unbound.
        let fields = match known_word(word, state) {
            Known::One(text) => fields_of(&text),
            Known::Many(list) => list.iter().flat_map(|text| fields_of(text)).collect(),
            Known::Empty | Known::Unknown => return None,
        };
        if fields.is_empty() || fields.iter().any(|field| field.starts_with('-')) {
            return None;
        }
        literals.extend(fields);
    }
    Some(BoundValue::Words(literals))
}

/// The directory every loop word's matches sit in, when all of them are temp globs: a glob
/// leaves its last component partial, so the match is one segment under that component's
/// directory (a trailing `/` closes it). `None` for a glob-free word — its own value is the
/// path, so the loop binds literals instead — and for globs in different directories: one
/// anchor cannot stand for two depths, and a deeper one would let a `..` chain climb past
/// where the real path does.
fn temp_loop_dir(words: &[String], state: &ValidationState) -> Option<std::path::PathBuf> {
    let mut common: Option<std::path::PathBuf> = None;
    for word in words {
        let glob_at = word.find(['*', '?', '['])?;
        let prefix = &word[..glob_at];
        if prefix.is_empty() {
            return None;
        }
        // A relative word is a literal the loop binds, not a temp path by name:
        // `for f in a -i` makes `$f` an option on its second iteration.
        let Known::One(text) = known_word(prefix, state) else {
            return None;
        };
        if !Path::new(&text).is_absolute() {
            return None;
        }
        let path = crate::tools::path::normalize_path(&resolve_known_path(&text, state)?);
        if !is_path_under_temp(&path, state.ctx) {
            return None;
        }
        let dir = if prefix.ends_with('/') {
            path
        } else {
            path.parent()?.to_path_buf()
        };
        match &common {
            Some(existing) if *existing != dir => return None,
            _ => common = Some(dir),
        }
    }
    common
}

/// Classification of a command verb word: provably literal (with the literal text)
/// or unprovable (the raw word), which fails closed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum VerbClass<'a> {
    Literal(&'a str),
    Unprovable,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum VerbResolution<'a> {
    Verb {
        idx: usize,
        class: VerbClass<'a>,
    },
    /// A forwarding prefix with informational/invalid options (`command -v`): it never
    /// executes the command, so tracking stays where the real CWD is.
    Informational,
    None,
}

/// First effective command word: after env assignments and the forwarding prefixes
/// (`command`/`builtin`, plus `time` at the head), each prefix's option grammar
/// decides whether the command executes.
///
/// `command`: `-p` (repeatable, `-pp` too) forwards; `-v`/`-V` and invalid options
/// are informational; `--` forwards. `builtin`: `--` forwards. `time`: forwards only
/// as the unquoted first word of the full command, outside a `!` list and a
/// condition/case-arm head — every other spelling is the external command, whose
/// timed command runs in a child. The timed operand is a full command list (a
/// single `!` then env assignments); at most one unquoted `-p` follows, and any
/// further word is the timed command. Composed prefixes forward at each level; a
/// non-forwarding prefix (`env`/`sudo`/`nice`) is returned as the verb. Leading env
/// assignments are valid before the first prefix and after `time`, never after
/// `command`/`builtin` (there a `FOO=bar` word is the command NAME).
fn resolve_verb<'a>(words: &[&'a str], negated: bool) -> VerbResolution<'a> {
    let mut i = 0;
    // Leading env assignments are valid before the first prefix (`TMPDIR=/tmp cd
    // /tmp` runs the cd) and after `time`; after `command`/`builtin` a `FOO=bar`
    // word is the COMMAND NAME (`command FOO=bar cd /tmp` errors 127) — not skipped.
    while i < words.len() && super::is_env_assignment(words[i]) {
        i += 1;
    }
    loop {
        if i >= words.len() {
            return VerbResolution::None;
        }
        let w = words[i];
        let unquoted = scan::strip_outer_quotes(w).map_or("", |(c, _)| c);
        if !matches!(unquoted, "command" | "builtin" | "time") {
            return VerbResolution::Verb {
                idx: i,
                class: classify_verb_word(w),
            };
        }
        let opts = &words[i + 1..];
        let mut j = 0;
        let executes = match unquoted {
            "command" => loop {
                let Some(o) = opts.get(j) else {
                    return VerbResolution::Informational;
                };
                let oq = scan::strip_outer_quotes(o).map_or("", |(c, _)| c);
                if oq == "--" {
                    j += 1;
                    break true;
                }
                if oq.starts_with('-') && oq.len() > 1 && oq[1..].bytes().all(|b| b == b'p') {
                    j += 1;
                    continue;
                }
                if oq.starts_with('-') && oq.len() > 1 {
                    return VerbResolution::Informational;
                }
                break true;
            },
            "builtin" => {
                let Some(o) = opts.first() else {
                    return VerbResolution::Informational;
                };
                let oq = scan::strip_outer_quotes(o).map_or("", |(c, _)| c);
                if oq == "--" {
                    j = 1;
                    true
                } else if oq.starts_with('-') && oq.len() > 1 {
                    return VerbResolution::Informational;
                } else {
                    true
                }
            }
            _ => {
                // `time` is the reserved word only as the unquoted first word of the
                // FULL segment (`i == 0`), outside a `!`-negated list and a
                // condition/case-arm head; every other form is the external command.
                let Some(past) = consume_time_prefix(words, i, negated) else {
                    return VerbResolution::Verb {
                        idx: i,
                        class: classify_verb_word(w),
                    };
                };
                // `time` consumes at most one `-p`, matched on the RAW word: a quoted
                // `"-p"` is the timed command (`-p: command not found`), as is anything
                // after the option — so nothing executes.
                j = past - (i + 1);
                if opts.get(j).is_some_and(|o| {
                    let oq = scan::strip_outer_quotes(o).map_or("", |(c, _)| c);
                    oq.starts_with('-') && oq.len() > 1
                }) {
                    return VerbResolution::Informational;
                }
                true
            }
        };
        if !executes {
            return VerbResolution::Informational;
        }
        let idx = i + 1 + j;
        if idx >= words.len() {
            return VerbResolution::None;
        }
        // The forwarded verb may itself be a forwarding prefix — continue the loop.
        // Only `time` takes a full command list, so a leading `!` and env assignments
        // are valid again there; after `command`/`builtin` they are the command name.
        i = idx;
        if unquoted == "time" {
            let (after, _) = scan_time_operand_head(words, i);
            i = after;
        }
    }
}

/// Consume a forwarding keyword-`time` prefix at `words[i]`, returning the index
/// just past it (and its single optional unquoted `-p`), or `None` for the
/// external `time` command (quoted, after an assignment/`!`, nested `time time`).
fn consume_time_prefix(words: &[&str], i: usize, negated: bool) -> Option<usize> {
    if i != 0 || words.get(i) != Some(&"time") || negated {
        return None;
    }
    let mut j = i + 1;
    if words.get(j) == Some(&"-p") {
        j += 1;
    }
    Some(j)
}

/// Scan the head of a forwarding `time` operand (a full command list): a single
/// `!` negation, then env assignments (bash-verified: `time ! FOO=bar cmd` runs
/// cmd negated with FOO bound, and heredoc bodies see the bindings). Shared by
/// [`resolve_verb`] and heredoc-body binding so the post-`time` scans cannot
/// drift. Returns the index plus the assignments found.
fn scan_time_operand_head<'a>(words: &[&'a str], mut i: usize) -> (usize, Vec<&'a str>) {
    if words.get(i) == Some(&"!") {
        i += 1;
    }
    let mut assignments = Vec::new();
    while words.get(i).is_some_and(|w| super::is_env_assignment(w)) {
        assignments.push(words[i]);
        i += 1;
    }
    (i, assignments)
}

/// Classify a verb word as provably literal or unprovable.
///
/// A balanced-quoted word (`"cd"`, `'cd'`) is literal; inside single quotes
/// nothing expands, so `'/opt/Doe, John$/bin/mahbot'` IS that path. Anything else
/// with `$`, backslashes, brace-expansion metacharacters (`{touch,}` expands to
/// `touch`) or quote characters outside a balanced pair (`"c"d`, `c'd'`) cannot be
/// normalized without full word-expansion modeling — unprovable, fail-closed.
/// Shared with [`super::command_word_basename`]: dispatch and basename derivation
/// must agree on what a literal command name is.
pub(super) fn classify_verb_word(w: &str) -> VerbClass<'_> {
    // Unix-only: this arm widens the accept-set for a single-quoted command
    // word, which is the spelling the unix engine rewrite uses. On Windows the
    // rewrite's double-quoted absolute path is read by this module's own
    // [`resolve_unprovable_verb`] instead — it hands the word to the Windows
    // layer's verb key — so no counterpart arm belongs here.
    #[cfg(unix)]
    if let Some((content, true)) = scan::strip_outer_quotes(w) {
        return if content.is_empty() {
            VerbClass::Unprovable
        } else {
            VerbClass::Literal(content)
        };
    }
    if w.contains(['$', '\\', '{', '}', ',']) {
        return VerbClass::Unprovable;
    }
    if let Some((content, _)) = scan::strip_outer_quotes(w) {
        if content.is_empty() || content.contains(['\'', '"']) {
            return VerbClass::Unprovable;
        }
        return VerbClass::Literal(content);
    }
    if w.contains(['\'', '"']) {
        return VerbClass::Unprovable;
    }
    VerbClass::Literal(w)
}

/// Resolve a variable-formed command word (`"$BIN"`, `$BIN`, `${BIN}`) to a
/// provably literal command name. Only a binding whose value is a single plain
/// substitution-free word the command wrote out counts; a value it derived from another
/// expansion (`Y="$X"`), a substitution-derived one, and whitespace- or glob-bearing and
/// unknown bindings stay unprovable. This adds no capability beyond indirection over a
/// literal, which is accepted today.
fn resolve_var_command_word(word: &str, state: &ValidationState) -> Option<String> {
    // Strip one balanced outer quote pair; the remainder must be exactly one bare
    // variable reference. Single-quoted `'$BIN'` is literal text — it resolves not.
    let Some((content, false)) = scan::strip_outer_quotes(word) else {
        return None;
    };
    let BoundValue::Word(value) = state.vars.get(pure_var_name(content)?)? else {
        return None;
    };
    if value.is_empty()
        || value.contains(['$', '`', '\\', '\'', '"', '*', '?', '['])
        || value.chars().any(char::is_whitespace)
    {
        return None;
    }
    Some(value.clone())
}

/// Resolve a verb word the shared classifier calls unprovable: on Unix as a
/// variable bound earlier to a literal, on Windows as a cmd.exe command word
/// (`C:\Windows\System32\format.com` → `format`). `None` keeps the rejection. The
/// two never mix: cmd.exe cannot expand `$NAME` nor run an assignment.
fn resolve_unprovable_verb(word: &str, state: &ValidationState) -> Option<String> {
    if state.ctx.platform == ShellPlatform::Windows {
        // The Windows layer's verb key reads a path-qualified, extension-
        // qualified or quoted spelling the unix classifier calls unprovable.
        return windows::verb_key(word);
    }
    resolve_var_command_word(word, state)
}

/// True when the command's words are exactly one bare substitution span at
/// command position (a standalone `$(...)`/backtick — its content executes in
/// a subshell and was already validated by the walker).
fn is_bare_substitution_segment(words: &[&str]) -> bool {
    let Some(first) = words.first() else {
        return false;
    };
    if words.len() != 1 {
        return false;
    }
    let s = first.trim();
    scan::substitution_span(s, 0).is_some_and(|(_, next)| next == s.len() && !s.starts_with("${"))
}

/// The shared rejection text of the unprovable-verb sites in [`check_words`]
/// (AST verb resolution and the prefix-stripped text dispatch).
const UNPROVABLE_VERB_WHY: &str = "the command verb cannot be proven safe (concatenated quotes, escapes, or substitution-formed).";

/// The unprovable-verb suggestion, naming a verb of the session's own platform.
fn unprovable_verb_hint(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => {
            "write the command name literally (e.g. `cd`, `rm`) so it can be validated."
        }
        ShellPlatform::Windows => {
            "write the command name literally (e.g. `cd`, `dir`) so it can be validated."
        }
    }
}

/// The backtick-substitution suggestion, per platform: the `$()` spelling the
/// unix arm teaches is not one cmd.exe can run.
fn backtick_suggestion(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => "use `$()` instead of backticks, e.g. `echo \"$(ls)\"`.",
        ShellPlatform::Windows => {
            "drop the substitution — cmd.exe runs neither backticks nor `$()`."
        }
    }
}

/// Rebuild the segment text with the word at `idx` replaced by `value` — used
/// when a variable command word resolves to a literal, so every downstream
/// predicate sees the command exactly as if written literally.
fn segment_with_word_replaced(words: &[&str], idx: usize, value: &str) -> String {
    let mut parts: Vec<&str> = words.to_vec();
    parts[idx] = value;
    parts.join(" ")
}

fn rejection_message(cmd: &str, why: &str, suggestion: &str) -> String {
    super::framed_refusal("⚠️ Read-only mode: ", cmd, why, suggestion)
}

fn reject<T>(cmd: &str, why: &str, suggestion: &str) -> Result<T, String> {
    Err(rejection_message(cmd, why, suggestion))
}

/// Scratch-file mutators allowed when all explicit path args are under temp.
const SCRATCH_MUTATORS: &[&str] = &["tee", "touch", "mkdir"];

/// Temp-directory mutators allowed when all explicit path args are under temp.
const TEMP_MUTATORS: &[&str] = &[
    "cp", "mv", "rm", "rmdir", "unlink", "gzip", "gunzip", "bzip2", "xz", "zstd", "zip",
];

/// One suggestion text of a rejection row, selected against the session's
/// platform when the message is built: the rows are a `const` table dispatched
/// on both platforms, so a row whose advice names platform tools cannot bake one
/// platform's names in.
type Suggestion = fn(ShellPlatform) -> &'static str;

/// One temp-gated mutator dispatch row.
struct MutatorCheck {
    verbs: &'static [&'static str],
    /// Reject predicate: true when the invocation writes outside temp and must
    /// be rejected; `None` = always rejected (unconditional mutator).
    rejects: Option<fn(&str, &str, &ValidationState) -> bool>,
    /// Rejection reason template with a `{verb}` placeholder.
    rejection: &'static str,
    /// The suggestion pair: the first educates about the platform's temp-path spelling
    /// (shown when a `$` path failed to resolve), the second is the fallback for a literal
    /// path — temp route plus read-only alternatives where the row grants one.
    suggestions: (Suggestion, Suggestion),
}

/// A `tee` operand is a path the command OPENS for output, so a write device is
/// accepted; `touch` and `mkdir` change metadata or make a directory and keep the
/// temp rule.
fn scratch_rejects(segment: &str, verb: &str, state: &ValidationState) -> bool {
    let outside: fn(&str, &ValidationState) -> bool = if verb == "tee" {
        writes_outside_temp_or_device
    } else {
        writes_outside_temp
    };
    !scratch_paths_under_temp(segment, state, outside)
}

/// True when a temp mutator writes outside temp; `cp` only needs its
/// destination under temp (sources are read-only — copying from anywhere
/// into temp is allowed; copying into the workspace stays blocked).
fn temp_rejects(segment: &str, verb: &str, state: &ValidationState) -> bool {
    !temp_mutator_paths_under_temp(segment, verb, state)
}

/// True when the verb's first argument is a help or version request, which a command answers by
/// printing whatever follows it (`ls --help -a`). A help token further in the line may be an
/// operand — `curl -o --help URL` creates a file named `--help`.
///
/// Only the git dispatch reads this: every other verb with a write rule is judged on its words
/// alone, because the guard cannot know what a verb's option letters mean on every platform
/// (`mv -h` renames, `tar -h` follows a symlink, `unzip -V` extracts). The product's own binary
/// reads its *last* word as a request instead, so [`check_product_segment`] has its own rule and
/// neither replaces the other.
fn is_help_or_version(rest: &[&str]) -> bool {
    let Some(token) = rest.first() else {
        return false;
    };
    HELP_VERSION_TOKENS.contains(&shell_word(token).as_str())
}

/// Read-only inspection commands, in this platform's own spellings: the tables are
/// `const` and dispatched on both platforms, so the sender resolves them.
fn inspect_alternatives(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => {
            "use read-only alternatives to inspect files, e.g. `cat`, `head`, `tail`, `ls`, `file`, `stat`."
        }
        ShellPlatform::Windows => {
            "use read-only alternatives to inspect files, e.g. `type`, `dir`, `findstr`, `more`."
        }
    }
}

/// How to name a temp destination in this platform's own shell — same reason as
/// [`inspect_alternatives`].
fn temp_path_hint(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => {
            "name the temp location literally (a path under `/tmp`, `/var/tmp` or the OS temporary folders, or a directory bound with `NAME=$(mktemp -d)` and referenced as `$NAME`)."
        }
        ShellPlatform::Windows => {
            "name the temp location absolutely — its literal spelling, or `%TMP%`/`%TEMP%` (double-quoted when it carries a space)."
        }
    }
}

/// How to name the directory a `mktemp` call makes its name in. It is its own hint only on
/// Windows, where the generic one offers `%TMP%`/`%TEMP%` — a spelling the `mktemp` place
/// model reads as a literal path.
fn mktemp_hint(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => temp_path_hint(platform),
        ShellPlatform::Windows => {
            "name the daemon temp root as a literal absolute path with `-p DIR` — a `%TMP%`/`%TEMP%` operand is not read here."
        }
    }
}

/// The fallback for a refused write that had a temp grant to lose. It restates the
/// clauses of [`temp_path_hint`] and [`inspect_alternatives`] because a [`Suggestion`]
/// is a `&'static str` selector — composing would build a string per refusal.
fn temp_path_or_alternatives_hint(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => {
            "use a path under `/tmp`, `/var/tmp` or the OS temporary folders, or use read-only alternatives (`cat`, `head`, `tail`, `ls`, `file`, `stat`)."
        }
        ShellPlatform::Windows => {
            "use a path under the daemon temp root (its literal spelling, or `%TMP%`/`%TEMP%`), or use read-only alternatives (`type`, `dir`, `findstr`, `more`)."
        }
    }
}

/// Temp-gated mutator dispatch, iterated in order by [`check_words`]: scratch
/// mutators (tee/touch/mkdir), temp mutators (cp/mv/rm/…), `mktemp`, then the
/// unconditional mutators (always rejected).
const MUTATOR_CHECKS: &[MutatorCheck] = &[
    MutatorCheck {
        verbs: SCRATCH_MUTATORS,
        rejects: Some(scratch_rejects),
        rejection: "`{verb}` is not allowed outside temp directories — it modifies the workspace.",
        suggestions: (temp_path_hint, temp_path_or_alternatives_hint),
    },
    MutatorCheck {
        verbs: TEMP_MUTATORS,
        rejects: Some(temp_rejects),
        rejection: "`{verb}` is not allowed outside temp directories — it modifies files outside the temp location.",
        suggestions: (temp_path_hint, temp_path_or_alternatives_hint),
    },
    MutatorCheck {
        verbs: &["mktemp"],
        rejects: Some(mktemp_rejects),
        rejection: "`mktemp` is refused in this spelling — the guard models only a bare call, `-p DIR` and a positional template, and the name must land inside the temp folders.",
        suggestions: (mktemp_hint, mktemp_hint),
    },
    MutatorCheck {
        verbs: MUTATING_COMMANDS,
        rejects: None,
        rejection: "`{verb}` is not allowed — it modifies the workspace.",
        suggestions: (inspect_alternatives, inspect_alternatives),
    },
];

/// A flag-dependent command check: if the command's first word matches `verb`
/// and the `predicate` returns true, the command is rejected with the given message.
struct FlagCheck {
    verb: &'static str,
    predicate: fn(&str, &ValidationState) -> bool,
    /// The refusal. A row whose refusal has more than one reason computes which applies
    /// ([`sed_rejection`]); the rest state their one reason.
    rejection: fn(&str, &ValidationState) -> &'static str,
    /// Suggestion text. Fixed, unlike [`MutatorCheck::suggestions`]: a flag row
    /// names only the verb the agent itself invoked (plus the neutral `<temp>`
    /// placeholder), so it reads the same on both platforms.
    suggestion: &'static str,
}

/// Flag-dependent checks: reject commands that use mutation flags.
/// Each entry tests a specific verb + predicate combination.
const FLAG_CHECKS: &[FlagCheck] = &[
    FlagCheck {
        verb: "sed",
        predicate: has_sed_mutation,
        rejection: sed_rejection,
        suggestion: "use `sed` without in-place flags to output to stdout, e.g. `sed 's/a/b/' file`, or use `-i` with a path under the temp location; a script must only print (no `w`/`W`/`e`, and no script file given with `-f`).",
    },
    FlagCheck {
        verb: "awk",
        predicate: has_inplace,
        rejection: |_, _| "`awk -i inplace` is not allowed — it edits files in-place.",
        suggestion: "use `awk` without `-i inplace` to output to stdout, e.g. `awk '{print $1}' file`, or use `-i inplace` with a path under the temp location.",
    },
    FlagCheck {
        verb: "dd",
        predicate: has_dd_mutation,
        rejection: |_, _| "`dd of=...` is not allowed outside temp directories — it writes a file.",
        suggestion: "use `dd of=<temp>/...` to write a file under the temp location; to read the file back, use a read-only inspection command.",
    },
    FlagCheck {
        verb: "curl",
        predicate: has_curl_mutation,
        rejection: |_, _| "`curl` with output flags is not allowed outside temp directories.",
        suggestion: "use `curl` without output flags to display content in stdout, or use `curl -o <temp>/...` to save under the temp location.",
    },
    FlagCheck {
        verb: "tar",
        predicate: is_tar_mutating,
        rejection: |_, _| "`tar` is only allowed in list mode (`-t`/`--list`, including dash-less forms like `tar tzf`) — extraction/creation modifies files.",
        suggestion: "use `tar -tzf archive.tar.gz` (or `tar tzf` / `tar --list`) to list archive contents; extraction is not allowed, even into temp directories.",
    },
    FlagCheck {
        verb: "base64",
        predicate: has_base64_mutation,
        rejection: |_, _| "`base64` with output flags is not allowed outside temp directories.",
        suggestion: "use `base64` without output flags to print to stdout, or `base64 -o <temp>/...` to save under the temp location.",
    },
    FlagCheck {
        verb: "wget",
        predicate: has_wget_mutation,
        rejection: |_, _| "`wget` with output flags is not allowed outside temp directories.",
        suggestion: "use `wget -O <temp>/...` to save the download under the temp location — without an output flag `wget` always writes into the current directory.",
    },
];

/// Collect all non-flag path-like arguments from a command segment, so temp-gated
/// mutators see every real path argument. Skips shell flags and redirect tokens.
fn non_flag_path_args(segment: &str) -> Vec<String> {
    words_without_redirects(segment).map_or_else(Vec::new, |words| {
        words
            .into_iter()
            .filter(|word| !word.starts_with('-'))
            .map(str::to_string)
            .collect()
    })
}

/// True when a path argument contains a `$` variable that failed to resolve —
/// the selector between a [`MUTATOR_CHECKS`] row's temp-path education and its
/// read-only-alternatives fallback.
fn has_unresolved_var_path(segment: &str, state: &ValidationState) -> bool {
    non_flag_path_args(segment)
        .iter()
        .any(|p| p.contains('$') && resolve_path_word(p, state).is_none())
}

/// True when every path argument of a mutator stays inside a temp root, judged by
/// `outside` — the temp rule, or the same rule with a write device accepted for a path the
/// command opens for output.
fn scratch_paths_under_temp(
    segment: &str,
    state: &ValidationState,
    outside: fn(&str, &ValidationState) -> bool,
) -> bool {
    let paths = non_flag_path_args(segment);
    !paths.is_empty() && paths.iter().all(|path| !outside(path, state))
}

/// True when a temp mutator's path arguments all resolve under an allowed
/// temp root. `cp` is special-cased: only the destination must be under temp
/// (sources are read-only — copying from anywhere into temp is allowed;
/// copying into the workspace stays blocked).
fn temp_mutator_paths_under_temp(segment: &str, first_word: &str, state: &ValidationState) -> bool {
    if first_word == "cp" {
        return cp_destination_under_temp(segment, state);
    }
    scratch_paths_under_temp(segment, state, writes_outside_temp)
}

/// Identify the `cp` destination: the value of `-t`/`--target-directory` (and, on unix,
/// its GNU abbreviations and the attached `-tDIR`), or the last non-flag path argument.
/// With no identifiable destination the command is rejected.
fn cp_destination_under_temp(segment: &str, state: &ValidationState) -> bool {
    let Some(rest) = words_after_verb(segment) else {
        return false;
    };
    let unix = state.ctx.platform == ShellPlatform::Unix;
    for (i, word) in rest.iter().enumerate() {
        let Some(target) = cp_target_directory(word, unix) else {
            continue;
        };
        let dest = match target {
            TargetValue::Attached(value) => Some(value),
            TargetValue::Next => rest.get(i + 1).copied(),
        };
        return dest.is_some_and(|dest| !writes_outside_temp_or_device(dest, state));
    }
    let Some(dest) = rest.iter().rfind(|w| {
        !w.starts_with('-')
            && !matches!(
                scan::classify_shell_token(w),
                scan::TokenKind::Redirect { .. }
            )
    }) else {
        return false;
    };
    !writes_outside_temp_or_device(dest, state)
}

/// Where a `cp` destination flag takes its value: the next word, or attached to the flag.
enum TargetValue<'a> {
    Next,
    Attached(&'a str),
}

/// The `cp` destination flag: `-t`/`--target-directory` on both platforms, and (unix) the
/// GNU abbreviations of `--target-directory`, the attached `-tDIR`, and a short-option
/// cluster carrying `t` (`-vt DIR`) — the letters before it are flags. `S` requires a value
/// and `Z` takes an optional attached one, so text after either is that option's value, not a
/// `t`.
fn cp_target_directory(word: &str, unix: bool) -> Option<TargetValue<'_>> {
    if word == "-t" || word == "--target-directory" {
        return Some(TargetValue::Next);
    }
    if let Some(value) = word.strip_prefix("--target-directory=") {
        return Some(TargetValue::Attached(value));
    }
    if !unix {
        return None;
    }
    if let Some(letters) = word
        .strip_prefix('-')
        .filter(|letters| !letters.is_empty() && !letters.starts_with('-'))
    {
        for (at, letter) in letters.char_indices() {
            match letter {
                't' => {
                    let value = &letters[at + 1..];
                    return Some(if value.is_empty() {
                        TargetValue::Next
                    } else {
                        TargetValue::Attached(value)
                    });
                }
                'S' | 'Z' => return None,
                _ => {}
            }
        }
        return None;
    }
    let (name, attached) = word
        .split_once('=')
        .map_or((word, None), |(name, value)| (name, Some(value)));
    (name.len() >= 3 && "--target-directory".starts_with(name))
        .then(|| attached.map_or(TargetValue::Next, TargetValue::Attached))
}

fn word_has_substitution(w: &str) -> bool {
    let mut found = false;
    scan::for_each_substitution(w, |_, _, _, _| {
        found = true;
        false // stop scanning at the first hit
    });
    found
}

fn shell_word(word: &str) -> String {
    let word = word
        .strip_prefix('$')
        .filter(|rest| rest.starts_with(['\'', '"']))
        .unwrap_or(word);
    word.replace(['\'', '"', '\\'], "")
}

/// `$'...'`/`$"..."` tokens with backslash escapes are unprovable: escape semantics
/// are shell/version-dependent (`$'\x2di'` → `-i`), so they are flag candidates —
/// mirroring [`classify_verb_word`]'s verdict for `$`/`\`-words. Used by the sed/awk
/// in-place, clippy `--fix`, git `--output` and exec-vector gates. `${...}` and `$var`
/// are not: they appear in legit read-only scripts.
fn is_unprovable_flag_token(part: &str) -> bool {
    (part.starts_with("$'") || part.starts_with("$\"")) && part.contains('\\')
}

/// True when `w` contains a substitution span at a flag-delivering position: the
/// normalized word starts with `-` (a substitution may hide behind it —
/// `-$(echo o)`), or starts with `$`/backtick and holds any span (`$(...)`,
/// backtick, `${...}`, `<(cmd)`) — provable or not. Quoted flag values, whole-word
/// echoes and whole-word arithmetic over-reject; literal operands
/// (`file$(echo x)`) never match (their first expanded char is fixed). An UNQUOTED
/// mid-word span can also field-split a flag out of a literal-prefixed word
/// (`file$(echo 'a -o')` → `filea`, `-o`). Bare `$var` stays exempt (temp variables
/// must stay usable as flag values) and is handled at fixed-dictionary positions;
/// the `${var}` spelling is NOT exempt (`curl http://x/${port}/` rejects, `$port`
/// allows) — an accepted asymmetry. The curl/wget output gates have no bare-`$var`
/// arm, so `curl $port URL` with `port='-o /etc/passwd'` can field-split the flag
/// out — a pre-existing accepted residual. `p` must equal `shell_word(w)`
/// (debug-asserted).
fn substitution_could_form_flag(w: &str, p: &str) -> bool {
    debug_assert_eq!(p, shell_word(w));
    (word_has_substitution(w) && (p.starts_with('-') || p.starts_with(['$', '`'])))
        || unquoted_span_could_field_split_flag(w)
}

/// True when an UNQUOTED `$(...)`/backtick/`${...}` span in `w` could field-split
/// a standalone flag at runtime (`file$(echo 'a -o')` → `filea`, `-o`). Only
/// unquoted expansions word-split (quoted ones concatenate, process substitution
/// yields one `/dev/fd/N`), and a span provably echoing a single whitespace-free
/// field cannot create a boundary. Any unprovable span fails closed.
fn unquoted_span_could_field_split_flag(w: &str) -> bool {
    let mut splits = false;
    scan::for_each_substitution(w, |span, content, _, in_double| {
        if !in_double
            && !span.starts_with("$((") // arithmetic: numeric output, no split
            && !span.starts_with("<(") // process substitution: single /dev/fd/N path
            && !span.starts_with(">(")
            && !matches!(
                simple_echo_output(content),
                Some(out) if !out.contains(char::is_whitespace)
            )
        {
            splits = true;
            return false;
        }
        true
    });
    splits
}

enum WordPart {
    /// Fixed literal text (or a substitution body that provably echoes plain
    /// tokens — [`simple_echo_output`]).
    Lit(String),
    /// An unprovable expansion: its output can be ANY string, incl. empty.
    Any,
}

/// Decompose `w` into literal parts and substitution spans via the shared
/// substitution scan (no new quote tracking). A body that provably echoes
/// plain tokens is folded to its fixed output; everything else (commands,
/// `${...}`, nested/indirect bodies) is [`WordPart::Any`].
fn word_parts(w: &str) -> Vec<WordPart> {
    let mut parts: Vec<WordPart> = Vec::new();
    let mut pos = 0;
    scan::for_each_substitution(w, |span, content, end, _| {
        let start = end - span.len();
        if start > pos {
            parts.push(WordPart::Lit(w[pos..start].to_string()));
        }
        parts.push(match simple_echo_output(content) {
            Some(out) => WordPart::Lit(out),
            None => WordPart::Any,
        });
        pos = end;
        true
    });
    if pos < w.len() {
        parts.push(WordPart::Lit(w[pos..].to_string()));
    }
    parts
}

/// True when `c` is a safe echo-fold char: ASCII alphanumeric plus a fixed
/// punctuation set (no quotes, globs, `$`, backslash, redirection, ...).
fn is_safe_echo_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(c, '_' | '.' | '/' | '+' | ':' | '@' | '%' | '=' | ',' | '-')
}

#[derive(Clone, Copy)]
enum EchoDashes {
    /// Reject `-`-prefixed tokens (they could be `echo` flags like `-e` that
    /// alter output).
    Reject,
    /// Allow `-`-prefixed literal tokens (`echo -i`-style: a single provable
    /// flag value must fold).
    Allow,
}

/// Fold a substitution BODY to its provable output when it is an `echo` of
/// literal safe-char tokens (`$(echo foo bar)`); `None` when the output is
/// unprovable (any other command, quoted args, `$var`, nested spans, ...).
fn echo_token_fold(body: &str, dashes: EchoDashes) -> Option<String> {
    let body = body.trim();
    let (cmd, args) = body.split_once(char::is_whitespace)?;
    if cmd != "echo" {
        return None;
    }
    let toks: Vec<&str> = args.split_whitespace().collect();
    if toks.is_empty()
        || toks.iter().any(|t| match dashes {
            EchoDashes::Reject if t.starts_with('-') => true,
            _ => !t.chars().all(is_safe_echo_char),
        })
    {
        return None;
    }
    Some(toks.join(" "))
}

fn simple_echo_output(body: &str) -> Option<String> {
    echo_token_fold(body, EchoDashes::Reject)
}

/// True when a substitution word `w` could expand to a mutation token at a
/// fixed-token gate. ANY unprovable span (quoted or not) makes the output
/// arbitrary, and an unquoted expansion field-splits, so the token can appear as
/// its own argv word (`HEAD${x:- --output=...}`). When every span provably echoes
/// plain tokens ([`simple_echo_output`]) the folded whitespace-fields are still
/// checked, excluding ones starting with `benign_prefix` (`--output-indicator-*`).
/// ANSI-C escapes fail closed; bare `$var` is the callers' rule; substitution-free
/// words return false. The check runs on the RAW word (quote context intact).
fn word_could_form_token(w: &str, token: &str, benign_prefix: &str) -> bool {
    if !word_has_substitution(w) {
        return is_unprovable_flag_token(w);
    }
    let parts = word_parts(&shell_word(w));
    if parts.iter().any(|p| matches!(p, WordPart::Any)) {
        return true;
    }
    let mut full = String::new();
    for p in parts {
        if let WordPart::Lit(s) = p {
            full.push_str(&s);
        }
    }
    full.split_whitespace()
        .filter(|f| benign_prefix.is_empty() || !f.starts_with(benign_prefix))
        .any(|f| f.starts_with(token))
}

/// True when `w` contains a bare `$name` expansion (`$x`, `--$x`, `"$x"`,
/// `$1`/`$@`/`$?`/`$$`); its value is unprovable. `$` in single quotes or after a
/// backslash is literal; `'ex'$x` concatenates and matches. Used by the gates that
/// need a bare-var arm (git reflog/fsck flags, sed/awk in-place, hash-object `-w`,
/// dd `of=`, clippy `--fix`, git `--output`).
fn contains_bare_var(w: &str) -> bool {
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut it = w.chars().peekable();
    while let Some(c) = it.next() {
        let was_escaped = escaped;
        super::track_char_context(c, &mut in_single, &mut in_double, &mut escaped);
        if c == '$'
            && !in_single
            && !was_escaped
            && it.peek().is_some_and(|n| {
                n.is_ascii_alphanumeric()
                    || matches!(n, '_' | '@' | '#' | '?' | '$' | '!' | '-' | '*')
            })
        {
            return true;
        }
    }
    false
}

/// True when `w` could deliver a mutation flag at a fixed-dictionary flag position:
/// a substitution word that could form a flag ([`substitution_could_form_flag`]) or
/// a word-start bare `$var` whose arbitrary value starts the field (`$w` → `-w`).
/// Fail-closed: any such word counts as the flag. The bare-var arm fires on ANY
/// word starting with `$`/backtick — including read-only temp operands and
/// positional ref names — the accepted over-rejection of all three call sites. A
/// MID-word bare var that field-splits a flag (`--$w` with `w='x -w'`) escapes
/// while the `$(...)` spelling is caught — accepted residual.
fn unprovable_flag_word(w: &str, p: &str) -> bool {
    debug_assert_eq!(p, shell_word(w));
    substitution_could_form_flag(w, p) || (contains_bare_var(w) && p.starts_with(['$', '`']))
}

/// True when a substitution word could expand to `token` at a fixed-token gate
/// ([`word_could_form_token`]) or contains a bare `$var`, whose unquoted value can
/// field-split the token out (`--message-format=$fmt` → `--fix`). The shared
/// fail-closed tail of the awk/dd/clippy gates; gates needing a provable prefix or
/// an exemption keep their own combination.
fn word_could_form_token_or_bare_var(w: &str, token: &str) -> bool {
    word_could_form_token(w, token, "") || contains_bare_var(w)
}

/// True when `w` contains any expansion the fixed-dictionary gates fail closed on:
/// a substitution span ([`word_has_substitution`], folding included) or a bare
/// `$var` ([`contains_bare_var`]).
fn word_has_unprovable_expansion(w: &str) -> bool {
    word_has_substitution(w) || contains_bare_var(w)
}

/// True when any single-dash token in `command` contains a char from `mutation`,
/// combined-cluster aware (`-df`, `-wt`). `value_taking` chars consume the rest of
/// their token (`-tw` is `-t w`), so later chars are never misread. Long flags never
/// match; a word that could deliver a char via substitution or bare `$var` fails
/// closed ([`unprovable_flag_word`]).
fn has_cluster_char(command: &str, mutation: &[char], value_taking: &[char]) -> bool {
    scan::split_words_keeping_substitutions(command)
        .into_iter()
        .any(|w| {
            let p = shell_word(w);
            if unprovable_flag_word(w, &p) {
                return true; // unprovable: the word could deliver a mutation char
            }
            if !p.starts_with('-') || p.starts_with("--") {
                return false;
            }
            let b = p.as_bytes();
            let mut k = 1;
            while k < b.len() {
                let c = b[k] as char;
                if mutation.contains(&c) {
                    return true;
                }
                if value_taking.contains(&c) {
                    return false; // value-taking flag: rest of token is its value
                }
                k += 1;
            }
            false
        })
}

/// Is `w` a `sed` in-place flag candidate at the flag position?
///
/// This is the possibility model: a word counts when it could reach argv as
/// `-i`/`-I`/`--in-place` (or a cluster carrying `i`/`I`), whether or not the guard can
/// resolve its value. [`sed_verdict`] pairs it with [`sed_flag`]'s slot model.
///
/// Position-aware and fail-closed: a word the command itself determines is judged by its
/// value — [`SedFlag`] reports the flag it resolved and a print-mode operand (`$TMPDIR/x`,
/// `for f in a b … $f`) cannot be the flag — so only an unprovable word is judged here, by
/// what it could become (`sed -n "$(grep -n pat f),+25p" file` could be `-i` with that affix
/// as its backup suffix, so it stays refused).
fn sed_inplace_candidate(w: &str, state: &ValidationState) -> bool {
    // Unix only: cmd.exe expands no `$`, so a Windows spelling keeps the verdict it has.
    if state.ctx.platform == ShellPlatform::Unix && !matches!(known_word(w, state), Known::Unknown)
    {
        return false;
    }
    let p = shell_word(w);

    if p.starts_with('-') {
        // A substitution anywhere in a dash-word could hide `-i` (e.g. `-$(echo i)`).
        if word_has_substitution(w) {
            return true;
        }
        if p.starts_with("--i") {
            return true; // GNU long in-place abbreviations
        }
        if !p.starts_with("--") && p.contains(['i', 'I']) {
            return true; // -i, -i.bak, -I, clusters
        }
        return false; // literal flag provably not in-place (-n, -e, ...)
    }

    if is_unprovable_flag_token(w) {
        return true;
    }

    // Field-split capability: anything not wrapped entirely in balanced quotes
    // whose expansion could split a standalone flag into argv
    // (`sed s/a/b/ $f`, `sed $(grep x f),+25p f`, `sed file$(echo 'a -i') f`).
    let fully_quoted = scan::strip_outer_quotes(w).is_some_and(|(inner, _)| inner.len() < w.len());
    if !fully_quoted && (unquoted_span_could_field_split_flag(w) || contains_bare_var(w)) {
        return true;
    }

    // Whole-word substitution with a provable value: fold it and re-apply the
    // flag test (`sed "$(echo -i)" file` must reject; `sed "$(echo -n)" file`
    // may pass).
    if let Some(folded) = sed_whole_word_substitution_fold(w) {
        return literal_word_is_inplace_flag(&shell_word(&folded));
    }

    // Whole-word substitution with an unprovable value:
    //  - quoted with literal affixes: judged per case below — a leading bare var with
    //    an address-shaped affix, or a leading echo of literal text, keeps the word an
    //    operand;
    //  - quoted PURE expansion: position unprovable (it could BE `-i`) — reject;
    //  - unquoted: position unprovable — reject.
    if word_has_substitution(w) || contains_bare_var(w) {
        let Some((inner, single)) = scan::strip_outer_quotes(w) else {
            return true; // mixed/unbalanced quotes: unprovable
        };
        if single {
            return false; // literal `$` text — no expansion, provable operand
        }
        if !fully_quoted {
            return true; // unquoted expansion word: position unprovable
        }
        if pure_var_name(inner).is_some() {
            // Every binding the command made is resolved above; what is left is
            // unset or inherited, and its value could BE `-i`.
            return true;
        }
        if is_pure_special_var(inner) {
            return true; // `"$@"`/`"$*"`/`"$?"`… — value unprovable (`set -- -i`)
        }
        if scan::substitution_span(inner, 0).is_some_and(|(_, end)| end == inner.len()) {
            return true; // pure `"$(...)"`/backtick: value unprovable
        }
        // Literal affixes around a LEADING expansion: a leading substitution whose output
        // is provably one literal echo keeps the word an operand ([`sed_echo_fold`]); any
        // other producer's output is unprovable, so the word could be `-i` with a suffix
        // (`sed -n "$(grep -n pat f),+25p"` stays refused). For an unbound bare variable
        // only the affix shape decides: an address/range shape (digit, `,`, `/`, `+`,
        // `'`, `{`) keeps `"$D/src/lib.rs"` an operand. An expansion that does not lead
        // the word cannot make it dash-leading.
        if let Some((name, rest)) = leading_bare_var(inner) {
            // A variable the command bound to a value the judgement could not resolve
            // is unprovable, and it could deliver a dash-leading value.
            if state.vars.get(name) == Some(&BoundValue::Unknown) {
                return true;
            }
            return match scan::substitution_span(rest, 0) {
                Some(_) => true, // a substitution after the variable: output unprovable
                None => !sed_affix_starts_address(rest),
            };
        }
        if let Some((body, end)) = scan::substitution_span(inner, 0) {
            let rest = &inner[end..];
            return match sed_echo_fold(body) {
                // The fold is a literal field prefix (no path resolution), so
                // the plain flag test applies.
                Some(folded) => literal_word_is_inplace_flag(&format!("{folded}{rest}")),
                // Any other producer's output is unprovable.
                None => true,
            };
        }
        return false; // no leading expansion: the word cannot become dash-leading
    }

    false
}

/// `Some(NAME)` when `s` (quote-stripped) is exactly one variable reference —
/// `$NAME` or `${NAME}` with a valid name — else `None`.
fn pure_var_name(s: &str) -> Option<&str> {
    let rest = s.strip_prefix('$')?;
    let name = match rest.strip_prefix('{') {
        Some(braced) => braced.strip_suffix('}')?,
        None => rest,
    };
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then_some(name)
}

/// True when `s` (quote-stripped) is exactly one special parameter reference
/// (`$@`, `$*`, `$?`, `$$`, `$!`, `$#`, positional `$0`–`$10`) — its value is
/// not tracked by the binding layer, so it is unprovable.
fn is_pure_special_var(s: &str) -> bool {
    s.strip_prefix('$').is_some_and(|rest| {
        !rest.is_empty()
            && rest.len() <= 2
            && rest
                .chars()
                .all(|c| matches!(c, '@' | '*' | '?' | '$' | '!' | '#' | '0'..='9'))
    })
}

/// Split `s` into a leading bare variable reference (`$NAME`/`${NAME}`) and
/// the literal remainder, if it starts with one.
fn leading_bare_var(s: &str) -> Option<(&str, &str)> {
    let rest = s.strip_prefix('$')?;
    if let Some(braced) = rest.strip_prefix('{') {
        let end = braced.find('}')?;
        let name = &braced[..end];
        (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
            .then_some((name, &braced[end + 1..]))
    } else {
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        (!rest.is_empty() && end > 0).then_some((&rest[..end], &rest[end..]))
    }
}

fn literal_word_is_inplace_flag(value: &str) -> bool {
    if !value.starts_with('-') {
        return false;
    }
    value.starts_with("--i") || (!value.starts_with("--") && value.contains(['i', 'I']))
}

/// True when `s` (the literal affix after a leading expansion) shape-provably
/// starts a sed address/range — a first character that can never begin a
/// flag: digit, `,`, `/`, `+`, `'`, `{`. `$` is deliberately excluded: it is
/// both the last-line address and a variable-reference prefix (fail-closed).
fn sed_affix_starts_address(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_digit() || matches!(c, ',' | '/' | '+' | '\'' | '{'))
}

/// Fold a whole-word substitution to its provable output when the word is exactly
/// one span echoing literal tokens ([`sed_echo_fold`] tolerates `-i`-style tokens,
/// so a provable `-i` rejects and `echo -n` does not). `None` otherwise.
fn sed_whole_word_substitution_fold(w: &str) -> Option<String> {
    let inner = scan::strip_outer_quotes(w).map_or(w, |(c, _)| c);
    let (body, end) = scan::substitution_span(inner, 0)?;
    if end != inner.len() {
        return None; // not a whole-word substitution (trailing literal after close)
    }
    sed_echo_fold(body)
}

/// Fold one substitution BODY to its provable output when it is an `echo` of literal
/// safe-char tokens ([`EchoDashes::Allow`], so `-i`-style values fold). `None` = unprovable.
fn sed_echo_fold(body: &str) -> Option<String> {
    echo_token_fold(body, EchoDashes::Allow)
}

/// Why a `sed` spelling may write outside temp, or `None` when it may not — the one walk
/// the flag check and its refusal both read.
///
/// Two judgements read this one argv: [`SedFlag`] resolves what each word supplies and which
/// word carries the in-place flag, and [`sed_inplace_candidate`] adds the words the guard
/// cannot resolve, which could still reach argv as the flag. Neither replaces the other: a new
/// `sed` option changes the slot table, a new way of spelling an unprovable word the
/// possibility model.
///
/// The two sed flavours disagree about a bare `-i`: BSD takes the next word as the
/// backup suffix, GNU as the script. The guard assumes neither — it collects the file
/// operands under BOTH readings and refuses unless every one of them is under temp,
/// so a wrong guess about the machine's sed cannot let a write through.
fn sed_verdict(command: &str, state: &ValidationState) -> Option<&'static str> {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    let verb_idx = super::find_first_command_word_index(&parts)?;
    let parts = &parts[verb_idx + 1..];
    // An ambiguous long option could take a value or supply the script, so the word
    // after it cannot be placed: refuse the command.
    let Some(flags) = parts
        .iter()
        .map(|part| sed_flag(part, state))
        .collect::<Option<Vec<SedFlag>>>()
    else {
        return Some(SED_UNRESOLVED_WHY);
    };
    // The script's own commands are part of what the spelling does: `w`/`W` write a file
    // and `e` runs a command, whatever the operands are.
    if sed_script_writes(parts, &flags, state) {
        return Some(SED_SCRIPT_WHY);
    }
    // In-place flag position: a word [`SedFlag`] resolved as the flag, or one it cannot
    // resolve but which could reach argv as one ([`sed_inplace_candidate`]) — any
    // single-dash flag containing `i`/`I` (-i, -iSUFFIX, -I, clusters), or GNU
    // `--in-place[=SUFFIX]` at any unique abbreviation (`--i`). Over-rejection is
    // intentional: attached `-e`/`-f`/`-l` args containing `i` and operands named like
    // flags reject too.
    let i_pos = parts.iter().enumerate().position(|(i, part)| {
        flags[i].in_place != InPlace::None || sed_inplace_candidate(part, state)
    })?;
    // Both sed flavours are unix programs, so the slot accounting is a unix reading;
    // cmd.exe keeps the historical absolute-path collection, and no Windows verdict moves.
    let mut operands = if state.ctx.platform == ShellPlatform::Unix {
        let suffix_slots = usize::from(flags[i_pos].in_place != InPlace::Suffixed);
        let mut operands = sed_file_operands(parts, &flags, i_pos, 0);
        if suffix_slots > 0 {
            operands.extend(sed_file_operands(parts, &flags, i_pos, suffix_slots));
        }
        operands
    } else {
        sed_absolute_file_operands(parts, i_pos)
    };
    // An empty operand (`sed -i '' …`) is not a path either reading writes.
    operands.retain(|operand| !shell_word(operand).is_empty());
    // A flag the command carries is reported as one; a word that could expand to a flag
    // is not a flag the spelling has.
    let why = if shell_word(parts[i_pos]).starts_with('-') {
        SED_FLAG_WHY
    } else {
        SED_OPERAND_WHY
    };
    if operands.is_empty() {
        return Some(why); // in-place flag without a file operand → reject (conservative)
    }
    operands
        .iter()
        .any(|p| writes_outside_temp(p, state))
        .then_some(why)
}

fn has_sed_mutation(command: &str, state: &ValidationState) -> bool {
    sed_verdict(command, state).is_some()
}

const SED_SCRIPT_WHY: &str = "`sed` may not run a script that writes a file or runs a command (`w`/`W`/`e`, the `w`/`e` flags of `s`, or a script file given with `-f`).";
const SED_FLAG_WHY: &str = "`sed` may not edit files in-place outside temp directories — it carried an in-place flag (`-i`/`-I`/`--in-place`).";
const SED_OPERAND_WHY: &str = "`sed` may not edit files in-place outside temp directories — an operand could expand to an in-place flag (`-i`/`-I`/`--in-place`).";
const SED_UNRESOLVED_WHY: &str = "`sed` may not edit files in-place outside temp directories — an option it cannot resolve could be an in-place flag or take the script's place.";

/// True when a `sed` spelling's own script writes a file or runs a command: the `w`/`W`/`e`
/// commands and the `w`/`e` flags of `s` ([`sed_script_commands_write`]), and a script file
/// (`-f`), whose text the guard cannot read.
///
/// The whole word list is read: GNU getopt permutes, so a `-e`/`-f` after an operand still
/// supplies the script, and the operands before it are files.
fn sed_script_writes(parts: &[&str], flags: &[SedFlag], state: &ValidationState) -> bool {
    // An explicit script anywhere makes every operand a file.
    let explicit = flags.iter().any(SedFlag::supplies_script);
    // A bare `-i` takes the next word as its backup suffix on BSD and not on GNU, so a word
    // there may be a suffix (any text) or the script. Both readings are judged.
    let mut bare_inplace = false;
    let mut script_seen = false;
    let mut options_ended = false;
    let mut i = 0;
    while i < parts.len() {
        let word = shell_word(parts[i]);
        let flag = &flags[i];
        if !options_ended && word == "--" {
            options_ended = true;
            i += 1;
            continue;
        }
        if !options_ended && flag.option {
            match &flag.script {
                SedScript::File => return true,
                SedScript::Next => {
                    let Some(script) = parts.get(i + 1) else {
                        return true;
                    };
                    if sed_script_word_writes(script, state, Reading::Exact) {
                        return true;
                    }
                }
                SedScript::Attached(script) => {
                    if sed_script_word_writes(script, state, Reading::Exact) {
                        return true;
                    }
                }
                SedScript::None => {}
            }
            bare_inplace |= flag.in_place == InPlace::Bare;
            i += if flag.takes_next { 2 } else { 1 };
            continue;
        }
        // A non-flag word is the positional script — unless an explicit `-e`/`-f` supplies
        // the script, which leaves every operand a file.
        if explicit || script_seen {
            i += 1;
            continue;
        }
        // A word the command expands to an option is an option, not the script.
        if matches!(known_word(parts[i], state), Known::One(value) if value.starts_with('-')) {
            i += 1;
            continue;
        }
        script_seen = true;
        let reading = if bare_inplace {
            Reading::Lenient
        } else {
            Reading::Exact
        };
        if sed_script_word_writes(parts[i], state, reading) {
            return true;
        }
        // A bare `-i` may have taken this word as its backup suffix, leaving the next word
        // as the script.
        if bare_inplace
            && parts
                .get(i + 1)
                .is_some_and(|next| sed_script_word_writes(next, state, Reading::Lenient))
        {
            return true;
        }
        i += 1;
    }
    false
}

/// How strictly a word in a script position is read. A word that may be a backup suffix is
/// arbitrary text: only one that reads as a script carrying `w`/`W`/`e` refuses the command.
#[derive(Clone, Copy)]
enum Reading {
    Exact,
    Lenient,
}

/// True when the script `word` supplies writes a file or runs a command. A word the command
/// does not determine is the script under [`Reading::Exact`], so it may be a `w`/`e` script
/// this guard cannot read: it refuses. In a suffix position the word may be arbitrary
/// backup-suffix text instead, and the next word carries the script, so it is not read here.
fn sed_script_word_writes(word: &str, state: &ValidationState, reading: Reading) -> bool {
    match known_word(word, state) {
        Known::One(script) => sed_script_commands_write(&script, reading),
        Known::Many(fields) => fields
            .iter()
            .any(|field| sed_script_commands_write(field, reading)),
        Known::Unknown => {
            // A word the command does not determine, in the script position and unable to be
            // the in-place flag, is the script itself: it may be a `w`/`e` script the guard
            // cannot read, so it refuses. A word that could be the flag is judged by that
            // rule, and a word in a suffix position may be arbitrary suffix text instead.
            !matches!(reading, Reading::Lenient) && !sed_inplace_candidate(word, state)
        }
        Known::Empty => false,
    }
}

/// True when a `sed` script writes a file or runs a command: the `w`/`W`/`e` commands and
/// the `w`/`e` flags of `s`. A script this scanner cannot follow counts as one under
/// [`Reading::Exact`]: `sed` refuses a script it cannot parse, so an unreadable word in a
/// suffix position writes nothing.
fn sed_script_commands_write(script: &str, reading: Reading) -> bool {
    let lenient = matches!(reading, Reading::Lenient);
    let chars: Vec<char> = script.chars().collect();
    let mut i = 0;
    loop {
        i = skip_sed_space(&chars, i);
        match chars.get(i) {
            None => return false,
            Some(';' | '\n' | '{' | '}') => {
                i += 1;
                continue;
            }
            Some('#') => {
                while chars.get(i).is_some_and(|c| *c != '\n') {
                    i += 1;
                }
                continue;
            }
            Some(_) => {}
        }
        // One address, optionally a second after a comma, then `!`, then the command.
        let mut at = i;
        while let Some(after) = skip_sed_address(&chars, skip_sed_space(&chars, at)) {
            at = skip_sed_space(&chars, after);
            if chars.get(at) != Some(&',') {
                break;
            }
            at += 1;
        }
        if chars.get(at) == Some(&'!') {
            at += 1;
        }
        at = skip_sed_space(&chars, at);
        let Some(&command) = chars.get(at) else {
            return false;
        };
        i = at + 1;
        match command {
            'w' | 'W' | 'e' => return true,
            // `s/…/…/flags`: the `w` and `e` flags write and execute like the commands.
            's' | 'y' => {
                let Some(delimiter) = chars.get(i).copied() else {
                    return !lenient;
                };
                let Some(after) = skip_sed_delimited(&chars, i + 1, delimiter)
                    .and_then(|after| skip_sed_delimited(&chars, after, delimiter))
                else {
                    return !lenient;
                };
                i = after;
                while let Some(&flag) = chars.get(i) {
                    match flag {
                        'w' | 'e' => return true,
                        'g' | 'p' | 'i' | 'I' | 'm' | 'M' | '0'..='9' => i += 1,
                        _ => break,
                    }
                }
            }
            // The rest of the line is the command's own text, never a command.
            'a' | 'i' | 'c' => {
                while chars.get(i).is_some_and(|c| *c != '\n') {
                    i += 1;
                }
            }
            // A filename or label ends at the line or a `;`.
            'r' | 'R' | 'b' | 't' | 'T' | ':' | 'v' => {
                while chars.get(i).is_some_and(|c| !matches!(c, '\n' | ';')) {
                    i += 1;
                }
            }
            'q' | 'Q' | 'l' => {
                while chars.get(i).is_some_and(char::is_ascii_digit) {
                    i += 1;
                }
            }
            'p' | 'P' | 'd' | 'D' | 'g' | 'G' | 'h' | 'H' | 'x' | 'n' | 'N' | 'z' | 'F' | 'f'
            | '{' | '}' | '=' => {}
            // Not a command this scanner knows: `sed` rejects the script, so it writes
            // nothing — but a word in the script position proper is judged as one.
            _ => return !lenient,
        }
    }
}

/// The space a sed script allows around an address and before a command.
fn skip_sed_space(chars: &[char], mut i: usize) -> usize {
    while chars.get(i).is_some_and(|c| matches!(c, ' ' | '\t')) {
        i += 1;
    }
    i
}

/// The index after the delimiter-terminated run starting at `start` (`/re/`, `\%re%`).
/// `None` when it is unterminated.
fn skip_sed_delimited(chars: &[char], mut i: usize, delimiter: char) -> Option<usize> {
    while let Some(&c) = chars.get(i) {
        if c == '\\' {
            i += 2;
            continue;
        }
        i += 1;
        if c == delimiter {
            return Some(i);
        }
    }
    None
}

/// The index after a sed address at `i`, or `None` when the char there starts no address.
fn skip_sed_address(chars: &[char], mut i: usize) -> Option<usize> {
    match chars.get(i)? {
        '/' => skip_sed_delimited(chars, i + 1, '/'),
        '\\' => {
            let delimiter = *chars.get(i + 1)?;
            skip_sed_delimited(chars, i + 2, delimiter)
        }
        '0'..='9' => {
            while chars.get(i).is_some_and(char::is_ascii_digit) {
                i += 1;
            }
            // `first~step`.
            if chars.get(i) == Some(&'~') {
                i += 1;
                while chars.get(i).is_some_and(char::is_ascii_digit) {
                    i += 1;
                }
            }
            Some(i)
        }
        '$' => Some(i + 1),
        '+' | '~' => {
            i += 1;
            while chars.get(i).is_some_and(char::is_ascii_digit) {
                i += 1;
            }
            Some(i)
        }
        _ => None,
    }
}

/// The `sed` refusal names the rule it is about: a script that writes, a flag the spelling
/// carries, an option the guard cannot resolve, or an operand that could expand to a flag.
fn sed_rejection(command: &str, state: &ValidationState) -> &'static str {
    sed_verdict(command, state).unwrap_or(SED_FLAG_WHY)
}

/// The pre-slot operand collection cmd.exe keeps: skip flags and, before the first
/// absolute path, non-absolute tokens; afterwards every non-flag token is a file operand.
fn sed_absolute_file_operands<'a>(parts: &[&'a str], i_pos: usize) -> Vec<&'a str> {
    let mut operands = Vec::new();
    let mut seen_file_operand = false;
    for part in &parts[i_pos + 1..] {
        if part.starts_with('-') {
            continue;
        }
        if seen_file_operand {
            operands.push(*part);
            continue;
        }
        if Path::new(&shell_word(part)).is_absolute() || is_unprovable_flag_token(part) {
            seen_file_operand = true;
            operands.push(*part);
        }
    }
    operands
}

/// The words after the in-place flag that a sed reading writes, skipping flags and
/// their values: `extra_slots` is how many non-flag words that reading spends before
/// the first file (the BSD backup suffix), plus the positional script unless an
/// explicit `-e`/`-f` supplies it.
fn sed_file_operands<'a>(
    parts: &[&'a str],
    flags: &[SedFlag],
    i_pos: usize,
    extra_slots: usize,
) -> Vec<&'a str> {
    let explicit_script = flags.iter().any(SedFlag::supplies_script);
    let mut slots = extra_slots + usize::from(!explicit_script);
    let mut operands = Vec::new();
    let mut options_ended = false;
    let mut i = i_pos + 1;
    while i < parts.len() {
        let word = shell_word(parts[i]);
        if !options_ended && word == "--" {
            options_ended = true;
            i += 1;
            continue;
        }
        if !options_ended && flags[i].option {
            i += if flags[i].takes_next { 2 } else { 1 };
            continue;
        }
        if slots > 0 {
            slots -= 1;
        } else {
            operands.push(parts[i]);
        }
        i += 1;
    }
    operands
}

/// What one `sed` word supplies, read from the first letter that decides its cluster:
/// `e`/`f` supply the script, `l` takes a value, and `i`/`I` end the cluster with the
/// in-place flag's own backup suffix (`-ie` is in-place with suffix `e`, not `-i -e`).
#[derive(Default)]
struct SedFlag {
    /// The word reaches argv as an option — as written, or as the value the command binds
    /// it to (`F=-f; sed "$F" …`).
    option: bool,
    script: SedScript,
    /// The in-place flag the word carries, if any.
    in_place: InPlace,
    /// The word takes the following word as its value. Only a bare flag does: a value
    /// attached to it (`-l80`, `-e's/a/b/'`) is the flag's own, never the next word.
    takes_next: bool,
}

/// The in-place flag a `sed` word carries, and whether its backup suffix is attached.
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum InPlace {
    #[default]
    None,
    /// `-i`/`-I`/`--in-place` alone: BSD reads the next word as the backup suffix.
    Bare,
    /// The suffix is attached (`-i.bak`, `--in-place=.bak`), never the next word.
    Suffixed,
}

impl SedFlag {
    /// True when the word supplies a script, so the first operand is a file.
    fn supplies_script(&self) -> bool {
        !matches!(self.script, SedScript::None)
    }
}

/// The script a `sed` word supplies.
#[derive(Default)]
enum SedScript {
    /// The word supplies no script.
    #[default]
    None,
    /// The script is carried inside the word (`-e's/a/b/'`, `--expression=…`).
    Attached(String),
    /// The script is the following word (`-e`, `-f`).
    Next,
    /// The script lives in a file (`-f`, `--file`), whose text the guard cannot read.
    File,
}

/// The GNU `sed` long options: `(name, supplies the script, takes a value)`. The whole
/// set is listed because an abbreviation resolves only against a complete table —
/// `--exp` is `--expression`, and resolving against a partial list would read the
/// script's word as a file.
const SED_LONG_OPTIONS: &[(&str, bool, bool)] = &[
    ("--expression", true, true),
    ("--file", true, true),
    ("--in-place", false, false),
    ("--line-length", false, true),
    ("--quiet", false, false),
    ("--silent", false, false),
    ("--regexp-extended", false, false),
    ("--debug", false, false),
    ("--sandbox", false, false),
    ("--posix", false, false),
    ("--separate", false, false),
    ("--unbuffered", false, false),
    ("--null-data", false, false),
    ("--zero-terminated", false, false),
    ("--binary", false, false),
    ("--follow-symlinks", false, false),
    ("--copy", false, false),
    ("--help", false, false),
    ("--version", false, false),
];

/// The one option in `names` that `name` spells exactly or abbreviates uniquely. `None`
/// when no option matches or several do — an abbreviation is resolved only against a
/// complete table, and an unresolved one is never read as a known option.
fn resolve_long_name<'a>(name: &str, names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    if !name.starts_with("--") || name.len() < 3 {
        return None;
    }
    let mut found: Option<&str> = None;
    let mut ambiguous = false;
    for option in names {
        if option == name {
            return Some(option);
        }
        if option.starts_with(name) {
            if found.is_some() {
                ambiguous = true;
            } else {
                found = Some(option);
            }
        }
    }
    if ambiguous { None } else { found }
}

/// Resolve a long option against a complete `table` of `(name, first, second)`: an exact
/// name, or an abbreviation of exactly one name.
fn resolve_long_option<'a>(
    name: &str,
    table: &'a [(&'a str, bool, bool)],
) -> Option<(&'a str, bool, bool)> {
    let resolved = resolve_long_name(name, table.iter().map(|(option, _, _)| *option))?;
    table
        .iter()
        .find(|(option, _, _)| *option == resolved)
        .map(|(option, first, second)| (*option, *first, *second))
}

/// `None` for a `sed` long option the table cannot resolve (ambiguous or unknown) — the
/// caller refuses the command.
///
/// This is the slot model: which word reaches argv as an option and what it supplies
/// (`-e`'s script, `-f`'s file, `-l`'s value) for the operand accounting. Whether a word
/// could be the in-place flag at all — including one whose value the guard cannot resolve —
/// is [`sed_inplace_candidate`]'s judgement; [`sed_verdict`] says how the two divide the
/// work.
///
/// A word the command determines is read as the value it expands to (`F=-f; sed "$F" p` is
/// `sed -f p`, whose script is a file the guard cannot read). The option's name is read from
/// the quote-stripped word (`--'in-place'` is `--in-place`), while the text it carries is
/// read from the word as written: a script's backslashes are part of it (`-e's/a\/b/c/'`).
fn sed_flag(raw: &str, state: &ValidationState) -> Option<SedFlag> {
    let known = known_word(raw, state);
    // A word the command expands to several fields puts them in argv one by one, so one of
    // them can be the in-place flag: the slot model reads it as the flag.
    if let Known::Many(fields) = &known
        && fields
            .iter()
            .any(|field| literal_word_is_inplace_flag(field))
    {
        return Some(SedFlag {
            in_place: InPlace::Bare,
            ..SedFlag::default()
        });
    }
    let word = match known {
        Known::One(text) if text.starts_with('-') => text,
        _ => shell_word(raw),
    };
    if word == "--" {
        return Some(SedFlag::default());
    }
    if word.starts_with("--") {
        let (name, attached) = word
            .split_once('=')
            .map_or((word.as_str(), None), |(name, _)| (name, Some(())));
        // Ambiguous, or a name the complete table does not hold: refuse.
        let (resolved, supplies_script, takes_value) = resolve_long_option(name, SED_LONG_OPTIONS)?;
        let value = attached.map(|()| {
            if raw.starts_with("--") {
                raw.split_once('=').map_or("", |(_, value)| value)
            } else {
                word.split_once('=').map_or("", |(_, value)| value)
            }
        });
        let in_place = match (resolved == "--in-place", value.is_some()) {
            (true, true) => InPlace::Suffixed,
            (true, false) => InPlace::Bare,
            (false, _) => InPlace::None,
        };
        return Some(SedFlag {
            option: true,
            script: if !supplies_script {
                SedScript::None
            } else if resolved == "--file" {
                SedScript::File
            } else {
                value.map_or(SedScript::Next, |script| {
                    SedScript::Attached(script.to_string())
                })
            },
            in_place,
            takes_next: takes_value && value.is_none(),
        });
    }
    // `word` cannot start with `--` here: that spelling was resolved above.
    let Some(cluster) = word.strip_prefix('-') else {
        return Some(SedFlag::default());
    };
    if cluster.is_empty() {
        return Some(SedFlag::default()); // a lone `-` is a file operand
    }
    // The deciding letter is the first of `e`/`f`/`l`/`i`/`I`, read once from the word as
    // written so an attached value keeps its escapes. No quote or backslash is one of those
    // letters, so both readings of the word agree on which letter it is.
    let written = if raw.starts_with('-') {
        raw
    } else {
        word.as_str()
    };
    let Some(at) = written.find(['e', 'f', 'l', 'i', 'I']) else {
        return Some(SedFlag {
            option: true,
            ..SedFlag::default()
        });
    };
    let letter = written.as_bytes()[at];
    let rest = &written[at + 1..];
    let in_place = match (matches!(letter, b'i' | b'I'), rest.is_empty()) {
        (true, true) => InPlace::Bare,
        (true, false) => InPlace::Suffixed,
        (false, _) => InPlace::None,
    };
    Some(SedFlag {
        option: true,
        script: match letter {
            b'e' if rest.is_empty() => SedScript::Next,
            b'e' => SedScript::Attached(rest.to_string()),
            b'f' => SedScript::File,
            _ => SedScript::None,
        },
        in_place,
        takes_next: in_place == InPlace::None && rest.is_empty(),
    })
}

/// Check if `awk -i inplace` is present. The flag position must be literal `-i` or
/// a word that could deliver it; the operand must be provably `inplace` — a body
/// echoing something else (`awk -i $(echo otherlib) file`) and a bare `$var` whose
/// prefix cannot start the word (`lib$suffix`) stay allowed.
fn has_inplace(command: &str, _state: &ValidationState) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    parts.windows(2).any(|w| {
        let p0 = shell_word(w[0]);
        let p1 = shell_word(w[1]);
        // Operand: `inplace` literal or provably-folded; a bare `$var` whose
        // literal prefix cannot start the word could still expand to `inplace`
        // (`inpl$ace` → fail closed) while a pinned prefix (`lib$suffix` → the
        // first field is `lib`, never `inplace`) stays allowed.
        let bare_operand = contains_bare_var(w[1]) && {
            let prefix = &p1[..p1.find('$').unwrap_or(p1.len())];
            prefix.is_empty() || "inplace".starts_with(prefix)
        };
        (p0 == "-i" || word_could_form_token_or_bare_var(w[0], "-i"))
            && (p1 == "inplace" || word_could_form_token(w[1], "inplace", "") || bare_operand)
    })
}

/// Resolve the `of=` operand value of `w` when the whole word is provable:
/// normalized, provably-echoed spans folded ([`word_parts`]), bare `$var` left for
/// the temp resolver. `None` when unprovable — the caller then fails closed.
fn dd_of_value(w: &str) -> Option<String> {
    let p = shell_word(w);
    let mut out = String::new();
    for part in word_parts(&p) {
        match part {
            WordPart::Lit(s) => out.push_str(&s),
            WordPart::Any => return None,
        }
    }
    out.strip_prefix("of=").map(str::to_string)
}

/// Check if `dd of=...` writes outside temp. Every `of=` operand is evaluated — no
/// early return (GNU dd honors the last): `dd of=/tmp/x $(echo of=/etc/passwd)`
/// rejects. A literal or provably-echoed value is temp-gated; an unprovable value,
/// or any bare `$var` that could field-split an `of=` out (`if=$src`), fails closed.
/// `if=`/`bs=`/`obs=`/`oflag=` operands are not mutation-determining.
fn has_dd_mutation(command: &str, state: &ValidationState) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    for w in &parts {
        if let Some(val) = dd_of_value(w) {
            if writes_outside_temp_or_device(&val, state) {
                return true;
            }
        } else if word_could_form_token_or_bare_var(w, "of=") {
            return true;
        }
    }
    false
}

/// Curl short flags that take an attached or separate value: their attached values
/// consume the rest of the token, so `-do`/`-dO`/`-HContent-Type:o` are never
/// misread as output flags. `-o` itself is handled by [`has_output_mutation`].
const CURL_VALUE_TAKING: &[char] = &[
    'A', 'b', 'c', 'C', 'd', 'D', 'e', 'E', 'F', 'H', 'h', 'K', 'm', 'P', 'Q', 'r', 't', 'T', 'u',
    'U', 'w', 'x', 'X', 'y', 'Y', 'z',
];

/// Output-flag family for one tool: single-dash chars that unconditionally
/// write to CWD (`-O`), the temp-gated `-o` output char, value-taking chars,
/// long flags that unconditionally write to CWD, long flags naming an output
/// directory, and whether `-` as the value means standard output.
struct OutputFlagSpec {
    always_blocked_short: &'static [char],
    output_short: char,
    value_taking: &'static [char],
    always_blocked_long: &'static [&'static str],
    output_dir_long: &'static [&'static str],
    stdout_sentinel: bool,
}

const CURL_OUTPUT_FLAGS: OutputFlagSpec = OutputFlagSpec {
    always_blocked_short: &['O'],
    output_short: 'o',
    value_taking: CURL_VALUE_TAKING,
    always_blocked_long: &["--remote-name", "--remote-name-all"],
    output_dir_long: &["--output-dir"],
    stdout_sentinel: true,
};

const BASE64_OUTPUT_FLAGS: OutputFlagSpec = OutputFlagSpec {
    always_blocked_short: &[],
    output_short: 'o',
    value_taking: &['i', 'b'],
    always_blocked_long: &[],
    output_dir_long: &[],
    stdout_sentinel: false,
};

/// What a long output option does: names an output file, names the directory the output
/// is placed in, or always writes into the current directory.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputLong {
    File,
    Dir,
    AlwaysBlocked,
}

/// Resolve a long option against the gate's known output options: an exact name, or a
/// unique abbreviation of one. The whole set must be consulted — `--output` is an exact
/// name *and* a prefix of `--output-dir` — so an abbreviation is taken only when the set
/// yields exactly one candidate.
fn output_long_option(name: &str, spec: &OutputFlagSpec) -> Option<OutputLong> {
    let option = resolve_long_name(
        name,
        std::iter::once("--output")
            .chain(spec.output_dir_long.iter().copied())
            .chain(spec.always_blocked_long.iter().copied()),
    )?;
    if option == "--output" {
        Some(OutputLong::File)
    } else if spec.output_dir_long.contains(&option) {
        Some(OutputLong::Dir)
    } else {
        Some(OutputLong::AlwaysBlocked)
    }
}

/// True when an output flag's value writes outside temp: a write device
/// ([`is_write_device`]) and — where the tool documents it — the `-` stdout sentinel
/// write nothing to the filesystem.
fn output_value_writes_outside(
    value: &str,
    stdout_sentinel: bool,
    state: &ValidationState,
) -> bool {
    if state.ctx.platform == ShellPlatform::Unix
        && stdout_sentinel
        && is_stdout_sentinel(value, state)
    {
        return false;
    }
    writes_outside_temp_or_device(value, state)
}

/// Check if a curl/base64-style command has output flags that write outside temp.
/// Every output flag is evaluated — curl assigns one `-o` per URL, so a spelling that
/// names several output files writes all of them, and base64 keeps the last. `-O`/
/// `--remote-name*` always write to CWD; `-o`/`--output` are temp-gated, and
/// `--output-dir` is the directory curl prepends to them.
/// Long flags match after shell normalization, so quoted spellings are seen;
/// `$'...'` tokens with escapes are unprovable candidates. A substitution word that
/// could form an output flag is rejected UNCONDITIONALLY (contrast
/// [`has_sed_mutation`]).
fn has_output_mutation(command: &str, state: &ValidationState, spec: &OutputFlagSpec) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);

    // A substitution word could deliver an output flag (`-o`, `-O`,
    // `--output`) — its output is unprovable, so fail closed (see
    // [`substitution_could_form_flag`]).
    if parts
        .iter()
        .any(|w| substitution_could_form_flag(w, &shell_word(w)))
    {
        return true;
    }

    // `--output-dir` only places a file that `-o`/`--output` names; on its own it writes
    // nothing, so its targets are judged only once a file output flag is seen.
    let mut file_output = false;
    let mut dir_targets: Vec<String> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let w = shell_word(part);
        if !w.starts_with("--") {
            continue;
        }
        let (name, value) = w
            .split_once('=')
            .map_or((w.as_str(), None), |(name, value)| (name, Some(value)));
        let Some(kind) = output_long_option(name, spec) else {
            continue;
        };
        match kind {
            OutputLong::AlwaysBlocked => return true,
            OutputLong::Dir => {
                if let Some(target) = value
                    .map(str::to_string)
                    .or_else(|| parts.get(i + 1).map(|next| shell_word(next)))
                {
                    // The directory is a place the output file is opened under, so a write
                    // device there writes nothing either.
                    dir_targets.push(target);
                }
            }
            OutputLong::File => {
                file_output = true;
                let target = value
                    .map(str::to_string)
                    .or_else(|| parts.get(i + 1).map(|next| shell_word(next)));
                if target.is_some_and(|target| {
                    output_value_writes_outside(&target, spec.stdout_sentinel, state)
                }) {
                    return true;
                }
            }
        }
    }
    // ANSI-C `$'...'`/`$"..."` tokens with escapes are unprovable flag
    // candidates (`$'\x2do'` delivers `-o`) — same fail-closed contract as
    // the sed gate.
    if parts.iter().any(|p| is_unprovable_flag_token(p)) {
        return true;
    }

    // Single-dash forms, standalone or in a combined cluster (`-so`, `-sO`,
    // `-OJ`, `-LO`, `-so/tmp/x`, quoted `'-so'`).
    for (i, part) in parts.iter().enumerate() {
        let p = shell_word(part);
        if !p.starts_with('-') || p.starts_with("--") || p.len() < 2 {
            continue;
        }
        let b = p.as_bytes();
        let mut k = 1;
        while k < b.len() {
            let c = b[k] as char;
            if spec.always_blocked_short.contains(&c) {
                return true;
            }
            if c == spec.output_short {
                file_output = true;
                let path = if k + 1 < b.len() {
                    &p[k + 1..]
                } else {
                    parts.get(i + 1).copied().unwrap_or("")
                };
                if !path.is_empty()
                    && output_value_writes_outside(path, spec.stdout_sentinel, state)
                {
                    return true;
                }
                break; // -o value consumed (attached or next token)
            }
            if spec.value_taking.contains(&c) {
                break; // value-taking flag: rest of token is its value
            }
            k += 1;
        }
    }

    file_output
        && dir_targets
            .iter()
            .any(|target| output_value_writes_outside(target, false, state))
}

/// Check if curl has output flags that write outside temp (see
/// [`has_output_mutation`]). `-o <path>`/`--output <path>` is allowed when the
/// path is under temp; `-O`/`--remote-name`/`--remote-name-all` always write
/// to CWD and are blocked, standalone or in a cluster (`-sO`, `-OJ`, `-LO`).
fn has_curl_mutation(command: &str, state: &ValidationState) -> bool {
    has_output_mutation(command, state, &CURL_OUTPUT_FLAGS)
}

/// Check if `wget` output flags write outside temp: `-O`/`--output-document` and
/// `-P`/`--directory-prefix` are allowed under temp, and `-`/a write device writes
/// nothing. A later `-O` overrides an earlier one, so that spelling is judged by the
/// one that takes effect — but one that names both standard output and a file is
/// judged by the file. Without an output flag wget writes to CWD → blocked. A
/// substitution that could form a flag rejects unconditionally (same contract as
/// [`has_output_mutation`]).
fn has_wget_mutation(command: &str, state: &ValidationState) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);

    if parts
        .iter()
        .any(|w| substitution_could_form_flag(w, &shell_word(w)))
    {
        return true;
    }

    // A log file (`-o`/`--output-file`, `-a`/`--append-output`) is another place wget
    // opens for output; an attached short value (`-o/etc/log`, `-qo/etc/log`) counts too.
    // cmd.exe keeps the reading it had: a flag is a word of its own, and a long option is
    // matched by its exact name.
    let unix = state.ctx.platform == ShellPlatform::Unix;
    let mut logs: Vec<String> = wget_short_values(&parts, 'o', unix);
    logs.extend(wget_short_values(&parts, 'a', unix));
    let mut documents: Vec<String> = wget_short_values(&parts, 'O', unix);
    let mut dirs: Vec<String> = wget_short_values(&parts, 'P', unix);
    for (i, part) in parts.iter().enumerate() {
        let w = shell_word(part);
        let (name, attached) = w
            .split_once('=')
            .map_or((w.as_str(), None), |(name, value)| (name, Some(value)));
        let Some(kind) = wget_output_long(name, unix) else {
            continue;
        };
        let Some(target) = attached
            .map(str::to_string)
            .or_else(|| parts.get(i + 1).map(|next| (*next).to_string()))
        else {
            continue;
        };
        match kind {
            WgetOutput::Log => logs.push(target),
            WgetOutput::Document => documents.push(target),
            WgetOutput::Dir => dirs.push(target),
        }
    }
    if logs
        .iter()
        .any(|value| output_value_writes_outside(value, true, state))
    {
        return true;
    }

    // wget documents the same `-` stdout sentinel for `-O` that curl does. Which values
    // can take effect: unix keeps the last, unless it is standard output or a device —
    // then a file named anywhere still refuses. cmd.exe keeps its any-document verdict,
    // so no Windows refusal moves.
    if !documents.is_empty() {
        let judged: &[String] = if state.ctx.platform == ShellPlatform::Unix
            && !documents.last().is_some_and(|value| {
                is_write_device(value, state) || is_stdout_sentinel(value, state)
            }) {
            &documents[documents.len() - 1..]
        } else {
            &documents
        };
        return judged
            .iter()
            .any(|value| output_value_writes_outside(value, true, state));
    }
    if !dirs.is_empty() {
        return dirs.iter().any(|value| writes_outside_temp(value, state));
    }

    // No known output flag → wget would write to CWD with URL's filename
    true
}

/// What a `wget` long output option names.
#[derive(Clone, Copy)]
enum WgetOutput {
    /// A log file: another place wget opens for output.
    Log,
    /// The downloaded document.
    Document,
    /// The directory the document is placed in.
    Dir,
}

/// `wget`'s long output options, resolved by unique abbreviation against this table (on
/// unix — cmd.exe matches the exact name only). A word that is no output option is another
/// flag and is left to wget.
const WGET_OUTPUT_LONG: &[(&str, WgetOutput)] = &[
    ("--append-output", WgetOutput::Log),
    ("--directory-prefix", WgetOutput::Dir),
    ("--output-document", WgetOutput::Document),
    ("--output-file", WgetOutput::Log),
];

fn wget_output_long(name: &str, abbreviate: bool) -> Option<WgetOutput> {
    let resolved = if abbreviate {
        resolve_long_name(name, WGET_OUTPUT_LONG.iter().map(|(name, _)| *name))?
    } else {
        name
    };
    WGET_OUTPUT_LONG
        .iter()
        .find(|(known, _)| *known == resolved)
        .map(|(_, kind)| *kind)
}

/// The `wget` short flags whose value is the rest of the cluster (or the next word).
const WGET_VALUE_SHORT: &[char] = &[
    'e', 'i', 'l', 'o', 'O', 'P', 't', 'T', 'U', 'w', 'Y', 'A', 'R', 'D', 'I', 'X', 'B', 'Q',
];

/// Every value of a `wget` short flag `letter`, attached (`-O/tmp/a`) or as the next word
/// (`-O /tmp/a`), including inside a boolean cluster (`-qO/tmp/a`). A preceding
/// value-taking letter owns the rest of the cluster, so its text is not read as `letter`.
/// With `allow_attached` off (cmd.exe) the flag is a word of its own and its value is the
/// next word, so no spelling gains an allowance the platform did not have.
fn wget_short_values(parts: &[&str], letter: char, allow_attached: bool) -> Vec<String> {
    let mut values = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let word = shell_word(part);
        let Some(cluster) = word.strip_prefix('-').filter(|rest| !rest.starts_with('-')) else {
            continue;
        };
        if !allow_attached && (cluster.len() != letter.len_utf8() || !cluster.starts_with(letter)) {
            continue;
        }
        let mut found = None;
        for (at, c) in cluster.char_indices() {
            if c == letter {
                found = Some(at);
                break;
            }
            if WGET_VALUE_SHORT.contains(&c) {
                break; // the rest of the cluster is this flag's value
            }
        }
        let Some(at) = found else {
            continue;
        };
        let value = &cluster[at + letter.len_utf8()..];
        if value.is_empty() {
            if let Some(next) = parts.get(i + 1) {
                // The raw word: each platform's own reader strips its quoting.
                values.push((*next).to_string());
            }
        } else {
            values.push(value.to_string());
        }
    }
    values
}

/// Characters that are non-operation tar flags (format/output modifiers).
/// These can appear alongside the operation flag in combined forms (e.g.
/// `-tvf` combines `t` (list) with `v` (verbose) and `f` (file)).
const TAR_SAFE_CHARS: &[char] = &['v', 'f', 'z', 'j', 'J'];

/// Long options that execute programs or mutate archives/paths even in list mode
/// (`tar tzf f --use-compress-program=CMD`, `--delete`). The generic fall-through in
/// [`is_tar_list_only`] must never see these; matching covers GNU abbreviations down
/// to four characters, with prefixes exempted in the scan (`--checkpoint`).
const TAR_EXEC_LONG_OPTIONS: &[&str] = &[
    "--to-command",           // runs CMD per member (extract mode)
    "--use-compress-program", // external compressor runs CMD
    "--checkpoint-action",    // arbitrary actions, incl. exec
    "--checkpoint-exec",      // checkpoint exec spelling variant
    "--delete",               // rewrites the archive in place
    "--extract",
    "--get",
    "--create",
    "--append",
    "--update",
    "--concatenate",
    "--catenate",
    "--remove-files",
    "--unlink-first",
    "--info-script", // runs CMD at each volume change (-F)
    "--new-volume-script",
    "--rmt-command", // remote archive transport command
    "--rsh-command", // remote archive transport command
];

/// Benign long options that are prefixes of [`TAR_EXEC_LONG_OPTIONS`] entries
/// and must fall through to the generic handling instead.
const TAR_BENIGN_LONG_OPTIONS: &[&str] = &["--checkpoint"];

/// What one `tar` spelling names, parsed once for the read-only check.
#[derive(Default)]
struct TarSpelling {
    /// Operation letters, in order (`t`, `c`, `x`, …).
    operations: Vec<char>,
    /// The archive `-f`/`--file` points at. `-f` consumes its value even when it starts
    /// with a dash, so a list spelling is judged by what tar actually reads.
    archive: Option<String>,
    /// The archive was attached to the `f` in the same cluster (`-tf-`): list mode has
    /// never accepted that spelling, and keeps refusing it.
    archive_attached: bool,
    /// A long option runs a program or rewrites the archive: every reading refuses it.
    exec: bool,
    /// A short flag that consumes the next word (`-C`, `-T`, `-X`, `-b`, `-H`).
    value_short: bool,
}

/// Parse a `tar` command line: its operation letters, the archive it names, and whether a
/// program-running or value-taking flag appears. The list-only check reads this parse.
fn tar_spelling(command: &str, state: &ValidationState) -> Option<TarSpelling> {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    // Locate the tar verb: the first word whose shell-delivered form is `tar` or ends
    // with `/tar` — or, on cmd.exe, a spelling the Windows layer's verb key reads as
    // `tar` (`TAR.EXE`). A drive-letter spelling loses its backslashes in the bash
    // parse, so no verb is found and the check refuses fail-closed. `env`/`sudo`/
    // assignment prefixes may precede it.
    let verb_idx = parts.iter().position(|w| {
        let p = shell_word(w);
        p == "tar"
            || p.ends_with("/tar")
            || (state.ctx.platform == ShellPlatform::Windows
                && windows::verb_key(&p).is_some_and(|key| key == "tar"))
    })?;
    let mut spelling = TarSpelling::default();
    // The archive is only read by the unix list-mode check; cmd.exe keeps its
    // historical reading of `-f` (a format flag), so no Windows verdict moves.
    let unix = state.ctx.platform == ShellPlatform::Unix;
    let mut pending_file = false;
    let mut skip_value = false;
    let mut options_ended = false;
    for (i, part) in parts.iter().enumerate() {
        if i <= verb_idx {
            continue; // the verb and any prefix words before it
        }
        let p = shell_word(part);
        if skip_value {
            skip_value = false;
            continue;
        }
        if pending_file {
            spelling.archive = Some(p.clone());
            pending_file = false;
            continue;
        }
        if options_ended {
            continue; // a member name — nothing is written
        }
        if p == "--" {
            options_ended = true;
            continue;
        }
        let name = p.split('=').next().unwrap_or(&p);
        if name == "--create" {
            spelling.operations.push('c');
            continue;
        }
        if let Some(value) = p.strip_prefix("--file=") {
            if unix {
                spelling.archive = Some(value.to_string());
            }
            continue;
        }
        if p == "--file" || p == "-f" {
            pending_file = unix;
            continue;
        }
        if p == "--list" {
            spelling.operations.push('t');
            continue;
        }
        // Exec/mutating long options reject even alongside a list operation.
        if p.starts_with("--") {
            let exec = TAR_EXEC_LONG_OPTIONS.contains(&name)
                || (name.len() >= 4 && TAR_EXEC_LONG_OPTIONS.iter().any(|o| o.starts_with(name)));
            spelling.exec |= exec && !TAR_BENIGN_LONG_OPTIONS.contains(&name);
            continue;
        }
        // A dash cluster, or the BSD/GNU dash-less one right after the verb (`tar tzf f`).
        let cluster = if let Some(cluster) = p.strip_prefix('-') {
            Some(cluster)
        } else if i == verb_idx + 1 && !p.is_empty() && p.bytes().all(|b| b.is_ascii_lowercase()) {
            Some(p.as_str())
        } else {
            None
        };
        let Some(cluster) = cluster else {
            continue; // a member name or pattern — nothing is written
        };
        let mut chars = cluster.chars();
        while let Some(c) = chars.next() {
            match c {
                'f' if unix => {
                    let rest: String = chars.collect();
                    if rest.is_empty() {
                        pending_file = true;
                    } else {
                        spelling.archive = Some(rest);
                        spelling.archive_attached = true;
                    }
                    break;
                }
                'C' | 'T' | 'X' | 'b' | 'H' => {
                    spelling.value_short = true;
                    if chars.as_str().is_empty() {
                        skip_value = true;
                    }
                    break;
                }
                c if TAR_SAFE_CHARS.contains(&c) => {}
                c => spelling.operations.push(c),
            }
        }
    }
    Some(spelling)
}

/// Check if tar is using only `-t`/`--list` (list) mode, including BSD/GNU dash-less
/// clusters (`tar tzf f`). This is the **whitelist** for [`is_tar_mutating`]'s
/// negative detection: add new safe/list-only operations (e.g. `--diff`) here rather
/// than blacklist checks there.
fn is_tar_list_only(spelling: &TarSpelling) -> bool {
    !spelling.exec
        && !spelling.value_short
        && !spelling.archive_attached
        // A list whose `-f` value looks like an option (`tar -t -f -x`) is not a spelling
        // this rule introduced; leave its historical refusal in place.
        && !spelling
            .archive
            .as_deref()
            .is_some_and(|archive| archive.starts_with('-') && archive != "-")
        && !spelling.operations.is_empty()
        && spelling.operations.iter().all(|c| *c == 't')
}

/// Check if `tar` is in mutating mode (i.e., will extract/create a file).
///
/// # Negative detection strategy
///
/// Unlike the positive-detection [`FLAG_CHECKS`] entries, this returns `true` when
/// the command is *not* explicitly list-only: tar combines short flags into strings
/// (`-xvf`, `-czf`), so enumerating mutating flags is impractical, and the
/// `!is_tar_list_only()` fallback catches all of them.
fn is_tar_mutating(command: &str, state: &ValidationState) -> bool {
    let Some(spelling) = tar_spelling(command, state) else {
        return true;
    };
    !is_tar_list_only(&spelling)
}

/// Check if `base64` writes output outside temp (see [`has_output_mutation`]).
/// The decode gate is deliberately absent: `-o` writes a file in encode mode
/// too. `-i`/`-b` are value-taking on BSD/macOS (`-dio` is `-d -i 'o'`, not an
/// output flag); GNU base64 has no `-o`/`-i` at all, so no write happens there.
fn has_base64_mutation(command: &str, state: &ValidationState) -> bool {
    has_output_mutation(command, state, &BASE64_OUTPUT_FLAGS)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefLongKind {
    /// List-mode trigger — bare positionals become patterns.
    List,
    /// Value-taking option (`--sort`): consumes the next token; NOT a list
    /// trigger (git creates a ref when a bare word follows `--sort <key>`).
    Value,
}

/// Collapsed `git branch`/`git tag` long-option table: list-mode triggers plus the
/// value-taking `--format`/`--sort` and the tag verify flag; every other long option
/// is unknown (fail-closed — a bare word after it is a ref name). Unambiguous
/// abbreviations fire; an ambiguous one leaves no list/verify mode, so a following
/// bare word rejects — and where git itself errors, nothing executes.
const GIT_REF_LONG_OPTS: &[(&str, RefLongKind)] = &[
    ("--merged", RefLongKind::List),
    ("--no-merged", RefLongKind::List),
    ("--contains", RefLongKind::List),
    ("--no-contains", RefLongKind::List),
    ("--points-at", RefLongKind::List),
    ("--list", RefLongKind::List),
    ("--format", RefLongKind::Value),
    ("--verify", RefLongKind::List),
    ("--sort", RefLongKind::Value),
];

fn resolve_ref_long(kind: &str, sub: &str) -> Option<RefLongKind> {
    let base = kind.split('=').next().unwrap_or(kind);
    if base.len() < 3 {
        return None; // bare `--`/`-`-length tokens are never options
    }
    // `--verify` is tag-only; on branch it is an unknown option (create-active).
    let mut matches = GIT_REF_LONG_OPTS
        .iter()
        .filter(|(name, _)| name.starts_with(base) && !(sub == "branch" && *name == "--verify"));
    let first = matches.next()?;
    if matches.next().is_some() {
        return None; // ambiguous within the table — fail closed
    }
    Some(first.1)
}

/// Rejection for a git subcommand that mutates (mutation flags, unprovable
/// words, or ref-name positionals).
fn git_mutation_rejection(subcommand: &str) -> String {
    format!(
        "⚠️ Read-only mode: `git {subcommand}` is not allowed — it mutates.\n\
         Suggestion: inspect state with read-only git commands instead \
         (e.g. `git status`, `git log`, `git diff`, `git show`)."
    )
}

/// Check a `git branch`/`git tag` subcommand with the collapsed rule set: list/verify
/// mode, `--sort` value consumption, and the bare-name rule — a bare positional
/// outside list/verify mode is a ref being created or modified → reject.
fn check_git_ref_subcommand(subcommand: &str, sub: &str) -> Result<(), String> {
    let words = scan::split_words_keeping_substitutions(subcommand);
    let mut list = false;
    let mut verify = false;
    let mut saw_name = false;
    let mut consume_next = false;
    for raw in words.iter().skip(1) {
        let w = shell_word(raw);
        // A substitution/bare-`$var` word is unprovable (could deliver a
        // mutation flag or a ref name) — fail closed.
        if unprovable_flag_word(raw, &w) {
            return Err(git_mutation_rejection(subcommand));
        }
        // Name-less mutations: git writes config without a bare ref-name positional
        // (`-u<upstream>`, `--set-upstream-to=<x>`, `--unset-upstream`,
        // `--edit-description`) — the bare-name rule below cannot see them. Other
        // mutation flags need a ref name and are covered by that rule.
        if w.starts_with('-') && w.len() > 1 {
            let is_name_less_mutation = if w.starts_with("--") {
                matches_mutation_token(
                    &w,
                    &[
                        "--set-upstream-to",
                        "--unset-upstream",
                        "--edit-description",
                    ],
                )
            } else {
                w[1..].contains('u') // branch `-u<upstream>` (attached value)
            };
            if is_name_less_mutation {
                return Err(git_mutation_rejection(subcommand));
            }
        }
        if consume_next {
            consume_next = false;
            continue; // `--sort` value — never a ref name
        }
        if w == "--" || w == "--end-of-options" {
            saw_name = true; // post-separator tokens are positionals
            continue;
        }
        if let Some(kind) = resolve_ref_long(&w, sub) {
            match kind {
                RefLongKind::List => list = true,
                RefLongKind::Value => {
                    if !w.contains('=') {
                        consume_next = true;
                    }
                }
            }
        } else if w.starts_with('-') && !w.starts_with("--") && w.len() > 1 {
            // Short cluster: `l` → list; `v` (tag only) → verify. An unknown
            // short stops the scan — the rest of the token is its attached
            // value, which could contain `l`/`v` (`-F/file` must not set
            // list mode via the `l` in "/file").
            let b = w.as_bytes();
            let mut k = 1;
            while k < b.len() {
                let c = b[k] as char;
                let list_shorts = if sub == "tag" {
                    GIT_TAG_SHORT_LIST
                } else {
                    GIT_REF_SHORT_LIST
                };
                if list_shorts.contains(&c) {
                    list = true;
                } else if sub == "tag" && c == 'v' {
                    verify = true;
                } else {
                    break;
                }
                k += 1;
            }
        } else if !w.starts_with('-') {
            saw_name = true;
        }
        // Unknown/ambiguous long options (`--abbrev=10`, `--bogus`) are
        // skipped — git errors at runtime; only a FOLLOWING bare word is a
        // ref name (fail-closed, create-active).
    }
    if verify || list || !saw_name {
        return Ok(());
    }
    Err(format!(
        "⚠️ Read-only mode: `git {subcommand}` is not allowed — it names a {sub} ref, which creates or modifies it.\n\
         Suggestion: use `git {sub} --list` or `git {sub} --merged` to list existing {sub}es read-only."
    ))
}

/// For a matched git subcommand, check for mutation verbs: flag-based tokens across
/// all positions (used for `git remote`), and bare-word verbs (`add`, `prune`) only at
/// the first non-flag position — later bare words can be legit names.
fn check_git_subcommand_mutation(subcommand: &str, mutation_tokens: &[&str]) -> Result<(), String> {
    let words = scan::split_words_keeping_substitutions(subcommand);
    let (flag_tokens, bare_tokens): (Vec<&str>, Vec<&str>) = mutation_tokens
        .iter()
        .copied()
        .partition(|t| t.starts_with('-'));
    let short_chars: Vec<char> = flag_tokens
        .iter()
        .filter_map(|t| {
            let b = t.as_bytes();
            (b.len() == 2 && b[0] == b'-').then(|| b[1] as char)
        })
        .collect();
    for arg in words.iter().skip(1) {
        let a = shell_word(arg);
        if !a.starts_with('-') {
            continue;
        }
        let is_mutating = if a.starts_with("--") {
            matches_mutation_token(&a, &flag_tokens)
        } else {
            short_chars.iter().any(|c| a[1..].contains(*c))
        };
        if is_mutating {
            return Err(git_mutation_rejection(subcommand));
        }
    }
    if !bare_tokens.is_empty()
        && let Some(first_non_flag_arg) = words
            .iter()
            .skip(1)
            .find(|w| !shell_word(w).starts_with('-'))
    {
        let bare = shell_word(first_non_flag_arg);
        let is_mutating = word_has_substitution(first_non_flag_arg)
            || matches_mutation_token(&bare, &bare_tokens);
        if is_mutating {
            return Err(git_mutation_rejection(subcommand));
        }
    }
    Ok(())
}

fn matches_mutation_token(word: &str, tokens: &[&str]) -> bool {
    tokens.contains(&word)
        || tokens
            .iter()
            .any(|t| word.strip_prefix(t).is_some_and(|r| r.starts_with('=')))
}

/// Extract the full subcommand from a git command's words: skip leading env
/// assignments, the `git` word (reduced to its basename plus a residual quote strip),
/// global flags and their values. A mangled basename yields an empty subcommand,
/// which [`check_git_segment`] reads as "no git command" and returns early on.
fn extract_git_subcommand(segment: &str) -> String {
    let words = scan::split_words_keeping_substitutions(segment);
    let Some(git_idx) = super::find_first_command_word_index(&words) else {
        return String::new();
    };
    let git_word = scan::strip_quoted_word(super::command_word_basename(words[git_idx]));
    if git_word != "git" {
        return String::new();
    }
    let remaining = &words[git_idx + 1..];
    if let Some(sub_start) = super::find_first_non_flag_index(remaining, true) {
        remaining[sub_start..].join(" ")
    } else {
        String::new()
    }
}

/// Exec-flag blocks applied across the whole command: any token of length > 2 that is
/// a prefix of a blocked flag rejects (bare `--` is the path separator). Exact
/// exemptions: `--filter` shadows `--filters`; `--text` is benign on the diff family
/// and grep ([`GIT_TEXT_BENIGN_SUBCOMMANDS`]) and an exec vector elsewhere.
const GIT_EXEC_LONG_FLAGS: &[&str] = &[
    "--ext-diff",
    "--textconv",
    "--show-signature",
    "--filters",
    "--upload-pack",
    "--exec",
    "--receive-pack",
];

/// Subcommands where git resolves exact `--text` to the benign `-a/--text`
/// flag (diff family, grep, shortlog/rev-list which take diff options).
const GIT_TEXT_BENIGN_SUBCOMMANDS: &[&str] = &[
    "grep",
    "diff",
    "log",
    "show",
    "blame",
    "annotate",
    "diff-files",
    "diff-index",
    "diff-tree",
    "whatchanged",
    "shortlog",
    "rev-list",
    "range-diff",
    "stash",
];

fn check_git_exec_flags(trimmed: &str, base: &str, words: &[&str]) -> Result<(), String> {
    for w in words {
        if w.contains("$'") && w.contains('\\') {
            return reject(
                trimmed,
                "ANSI-C quoted git arguments with backslash escapes cannot be proven safe.",
                "write git flags and arguments literally.",
            );
        }
        let wq = shell_word(w);
        let opt = wq.split('=').next().unwrap_or(&wq);
        if opt.len() <= 2 {
            continue;
        }
        let text_benign = opt == "--text" && GIT_TEXT_BENIGN_SUBCOMMANDS.contains(&base);
        if opt != "--filter"
            && !text_benign
            && GIT_EXEC_LONG_FLAGS.iter().any(|f| f.starts_with(opt))
        {
            return reject(
                trimmed,
                &format!(
                    "`{opt}` is not allowed in read-only mode — it selects a git feature that executes external programs."
                ),
                "drop the flag; the corresponding git feature stays disabled without it.",
            );
        }
    }
    Ok(())
}

/// Subcommand-scoped exec flags. `-O`/`--open-files-in-pager` (grep only)
/// and the help viewers `-w/--web`, `-m/--man`, `-i/--info` exec external
/// programs. Long-option prefixes are blocked; short-flag matches are
/// case-sensitive.
fn check_git_scoped_flags(trimmed: &str, base: &str, words: &[&str]) -> Result<(), String> {
    for w in words {
        let wq = shell_word(w);
        let opt = wq.split('=').next().unwrap_or(&wq);
        let is_scoped = match base {
            "grep" => {
                (opt.len() > 2 && "--open-files-in-pager".starts_with(opt))
                    || (wq.starts_with('-') && !wq.starts_with("--") && wq[1..].contains('O'))
            }
            "help" => {
                (opt.len() > 2
                    && ["--web", "--man", "--info"]
                        .iter()
                        .any(|f| f.starts_with(opt)))
                    || (wq.starts_with('-')
                        && !wq.starts_with("--")
                        && wq[1..].contains(['w', 'm', 'i']))
            }
            _ => false,
        };
        if is_scoped {
            return reject(
                trimmed,
                &format!(
                    "`{wq}` on `git {base}` is not allowed in read-only mode — it runs an external program."
                ),
                "drop the flag.",
            );
        }
    }
    Ok(())
}

/// Reject `--output` on any git subcommand — it writes the command's output to a
/// file — and a variable operand that could expand into one. The unprovable-span
/// rejection doubles as the blanket substitution net. `--output-indicator-*` do not
/// write and are exempt — the literal prefix only, the fail-closed checks still run on
/// what follows. Runs before the read-form allowlist.
fn check_git_output_flag(
    trimmed: &str,
    subcommand: &str,
    state: &ValidationState,
) -> Result<(), String> {
    if subcommand.starts_with("config") {
        return Ok(());
    }
    let words = scan::split_words_keeping_substitutions(subcommand);
    let is_remote = words.first().is_some_and(|w| shell_word(w) == "remote");
    if words.iter().any(|w| {
        let p = shell_word(w);
        p == "--output" || p.starts_with("--output=")
    }) {
        return reject(
            trimmed,
            "`--output` is not allowed in read-only mode — it writes the git output to a file.",
            "drop the flag; to capture the output, redirect it to a file under the daemon temp root (`git diff > <temp>/out`).",
        );
    }
    // A variable operand is refused only when its value is unknown or could be an
    // option: `git log $c` with `c=HEAD` set by the same command names a revision,
    // while `git log --$c` with `c=output=/etc/x` becomes `--output=/etc/x`. The rule
    // also covers a substitution word, whose value is never the command's to determine.
    if !is_remote && let Some(word) = words.iter().find(|w| git_operand_could_be_option(w, state)) {
        return reject(
            trimmed,
            &format!(
                "the operand `{}` is an expansion whose value is unknown or could be an option — \
                 an output option such as `--output` would write a file.",
                shell_word(word)
            ),
            "name the revision literally, or set the variable to one word in the same command (`c=HEAD; git log $c`).",
        );
    }
    Ok(())
}

/// True when a git operand word is an expansion whose value is unknown, several, or a
/// `-`-leading word — the ways it could become an output option. A word the command itself
/// binds to one non-option word is as known as that word; a plain literal is what it is,
/// and a `$'…\…'` escape is unreadable.
fn git_operand_could_be_option(word: &str, state: &ValidationState) -> bool {
    if !contains_bare_var(word) && !word_has_substitution(word) {
        return is_unprovable_flag_token(word);
    }
    // Unix only: cmd.exe expands no `$`, so a Windows operand keeps the verdict it has.
    if state.ctx.platform != ShellPlatform::Unix {
        return true;
    }
    match known_word(word, state) {
        Known::One(text) => text.starts_with('-'),
        Known::Many(words) => words.iter().any(|text| text.starts_with('-')),
        Known::Empty => false,
        Known::Unknown => true,
    }
}

/// Reject git invocations that can execute programs via flag/config/env channels
/// invisible to the subcommand allowlist. Runs FIRST in [`check_git_segment`], before
/// the extension allowlist whose forms would bypass the scan. Fail-closed:
/// config-injecting globals (`-c`, `--config-env`, `--config-file`) and the
/// repo-redirect long globals (`--git-dir`, `--work-tree`) are rejected, so a hostile
/// repo config cannot be reached via redirect. The short `-C` redirect is ALLOWED (a
/// plain directory, not config) — its residual risk is accepted. Accepted residual: a
/// repo with pre-existing hostile config can still exec drivers from plain
/// `git diff`/`status` — trusted-workspace model, out of scope here.
fn check_git_exec_vectors(trimmed: &str) -> Result<(), String> {
    let words = scan::split_words_keeping_substitutions(trimmed);
    let Some(git_idx) = super::find_first_command_word_index(&words) else {
        return Ok(());
    };
    // Env bindings before `git` — catches `env`/`sudo`-wrapped forms that the
    // binding layer (which only sees current-shell segments) cannot.
    for w in &words[..git_idx] {
        if super::is_env_assignment(w) {
            check_git_env_binding(w)?;
        }
    }
    // Global-region flags between `git` and the subcommand. Position-sensitive:
    // `git log -c` / `git diff -c` (combined diff) live in the subcommand region and
    // stay allowed. `-c` injects config that executes programs (attached/clustered
    // forms included); `-C` redirects the repo and is now ALLOWED — a plain
    // directory, not config. Long globals redirect the repo or inject config.
    let sub_idx = super::find_first_non_flag_index(&words[git_idx + 1..], true)
        .map_or(words.len(), |i| git_idx + 1 + i);
    let base = words.get(sub_idx).copied().unwrap_or("");
    for w in &words[git_idx + 1..sub_idx] {
        let wq = shell_word(w);
        if wq.starts_with('-') && !wq.starts_with("--") && wq[1..].contains('c') {
            return reject(
                trimmed,
                "`-c` git global options are not allowed in read-only mode — they inject config that can execute programs.",
                "run git without global `-c` options (use `cd` to change directory).",
            );
        }
        // Long globals redirect the repo or inject config; GNU unambiguous
        // abbreviations (`--git-di=/evil`) resolve to the same options, so a
        // ≥6-char name that is a prefix of a protected option rejects too.
        let name = wq.split('=').next().unwrap_or(&wq);
        for opt in [
            "--git-dir",
            "--work-tree",
            "--config-env",
            "--config-file",
            "--exec-path",
        ] {
            if name == opt || (name.len() >= 6 && opt.starts_with(name)) {
                return reject(
                    trimmed,
                    &format!(
                        "`{opt}` is not allowed in read-only mode — it redirects the repository or injects config, enabling program execution."
                    ),
                    "run git against the workspace repository without repo-redirect or config-injection options.",
                );
            }
        }
    }
    check_git_exec_flags(trimmed, base, &words)?;
    check_git_scoped_flags(trimmed, base, &words)
}

/// Phase-3 read-only git allowlist rules: `stash show`, `config` read forms,
/// `rebase --show-current`, `submodule status`. `Some(result)` when `subcommand`
/// matches (the caller returns it), `None` to fall through to the general safe-list
/// match. Matching is exact: mutating siblings stay blocked.
fn check_git_read_only_extensions(trimmed: &str, subcommand: &str) -> Option<Result<(), String>> {
    if subcommand.starts_with("stash") {
        let words = scan::split_words_keeping_substitutions(subcommand);
        let stash_cmd = shell_word(words.get(1).copied().unwrap_or(""));
        if matches!(stash_cmd.as_str(), "show" | "list") {
            return Some(Ok(()));
        }
        return Some(reject(
            trimmed,
            "`git stash` is not allowed — it modifies the working tree.",
            "use `git stash list` to view stashes, or `git diff` to preview changes.",
        ));
    }
    if subcommand.starts_with("config") {
        let words = scan::split_words_keeping_substitutions(subcommand);
        let rest = &words[1..];
        if rest.iter().any(|w| {
            let w = shell_word(w);
            matches!(
                w.as_str(),
                "--list" | "-l" | "--get" | "--get-all" | "--get-regexp" | "--name-only"
            )
        }) {
            return Some(Ok(()));
        }
        if rest.iter().any(|w| word_has_substitution(w)) {
            return Some(reject(
                trimmed,
                "`git config` with a substitution cannot be proven read-only.",
                "write git config arguments literally.",
            ));
        }
        if rest.iter().any(|w| {
            let w = shell_word(w);
            matches!(
                w.as_str(),
                "--add"
                    | "--unset"
                    | "--unset-all"
                    | "--edit"
                    | "--remove-section"
                    | "--rename-section"
                    | "--replace-all"
            )
        }) || has_cluster_char(&rest.join(" "), &['e'], &['f'])
        {
            return Some(reject(
                trimmed,
                "`git config` write/edit forms are not allowed — they modify repository or global config.",
                "use `git config user.name` (key read), `git config --list`, or `git config --get <key>` to inspect configuration.",
            ));
        }
        match rest.iter().filter(|w| !w.starts_with('-')).count() {
            0 | 1 => Some(Ok(())),
            _ => Some(reject(
                trimmed,
                "`git config` with a value is not allowed — it writes configuration.",
                "use `git config user.name` (key read) or `git config --list` to inspect configuration.",
            )),
        }
    } else if subcommand.starts_with("rebase") {
        let words = scan::split_words_keeping_substitutions(subcommand);
        if words.len() >= 2 && shell_word(words[1]) == "--show-current" {
            return Some(Ok(()));
        }
        Some(reject(
            trimmed,
            "`git rebase` is not allowed — it rewrites branch history.",
            "use `git rebase --show-current` to see the in-progress rebase, or `git log` to inspect history.",
        ))
    } else if subcommand.starts_with("submodule") {
        let words = scan::split_words_keeping_substitutions(subcommand);
        match words.get(1) {
            None => Some(Ok(())),
            Some(sub) if shell_word(sub) == "status" => Some(Ok(())),
            Some(sub) => Some(reject(
                trimmed,
                &format!("`git submodule {sub}` is not allowed — it modifies submodules."),
                "use `git submodule status` to inspect submodule state.",
            )),
        }
    } else {
        None
    }
}

fn check_git_segment(segment: &str, state: &ValidationState) -> Result<(), String> {
    let trimmed = segment.trim();
    let subcommand = extract_git_subcommand(trimmed);

    // Exec-vector scan FIRST — before the extension allowlist and the
    // empty-subcommand early return (`git --git-dir=/tmp/evil` bare still
    // rejects the repo redirect).
    check_git_exec_vectors(trimmed)?;

    if subcommand.is_empty() || subcommand == "git" {
        return Ok(());
    }

    // `--output` file-write vector — before the extension allowlist (stash read forms bypass it).
    check_git_output_flag(trimmed, &subcommand, state)?;

    if let Some(result) = check_git_read_only_extensions(trimmed, &subcommand) {
        return result;
    }

    // git subcommands that always write — rejected regardless of flags
    // (prefix-matched). push/clean are unconditional rejects here.
    for &(prefix, why, suggestion) in GIT_ALWAYS_MUTATE {
        if subcommand.starts_with(prefix) {
            return reject(trimmed, why, suggestion);
        }
    }

    let matched_safe = GIT_SAFE_SUBCOMMANDS
        .iter()
        .copied()
        .find(|safe| subcommand == *safe || subcommand.starts_with(&format!("{safe} ")));

    if matched_safe.is_none() {
        return Err(format!(
            "⚠️ Read-only mode: the `git {subcommand}` subcommand is not allowed — it may mutate the repository.\n\
             Command: `{trimmed}`\n\
             Allowed git subcommands for read-only mode: status, log, diff, show, blame, branch, tag, remote,\n\
             stash list/show, notes list/show, show-ref, ls-remote, submodule status, config reads,\n\
             rebase --show-current, and other inspection-only commands. A variable operand is allowed when\n\
             the same command binds it to one word that cannot be an option (`c=HEAD; git log $c`).\n\
             Suggestion: use these for repository exploration."
        ));
    }

    // Additional mutation checks for branch/tag/remote/hash-object/reflog/fsck.
    match matched_safe {
        Some("branch") => check_git_ref_subcommand(&subcommand, "branch")?,
        Some("tag") => check_git_ref_subcommand(&subcommand, "tag")?,
        Some("remote") => {
            check_git_subcommand_mutation(&subcommand, GIT_REMOTE_MUTATIONS)?;
        }
        Some("notes") => check_git_notes(&subcommand, state)?,
        Some("hash-object") => {
            // git hash-object -w writes the object to the database; without -w it only
            // computes the hash. `-w` may appear anywhere, alone or clustered (`-wt`);
            // `-t` is value-taking, so `-tw` is `-t w`, not `-w`.
            if has_cluster_char(trimmed, &['w'], &['t']) {
                return reject(
                    trimmed,
                    "`git hash-object` with `-w` is not allowed — it writes objects to the object database.",
                    "use `git hash-object` without `-w` to compute the hash without storing the object.",
                );
            }
        }
        Some("reflog") => {
            // expire/delete mutate the reflog; show/list/exists are read-only.
            let words = scan::split_words_keeping_substitutions(&subcommand);
            if let Some(raw) = words.get(1) {
                let reflog_sub = shell_word(raw);
                if word_has_unprovable_expansion(raw)
                    || reflog_sub == "expire"
                    || reflog_sub == "delete"
                {
                    return reject(
                        trimmed,
                        &format!("`git reflog {raw}` is not allowed — it modifies the reflog."),
                        "use `git reflog show` or bare `git reflog` to view reflog entries.",
                    );
                }
            }
        }
        // `git fsck --lost-found` writes dangling objects into `.git/lost-found/`.
        Some("fsck")
            if scan::split_words_keeping_substitutions(&subcommand)
                .iter()
                .any(|raw| {
                    shell_word(raw).starts_with("--l") || word_has_unprovable_expansion(raw)
                }) =>
        {
            return reject(
                trimmed,
                "`git fsck --lost-found` is not allowed — it writes dangling objects to `.git/lost-found/`.",
                "drop the flag; dangling objects are still listed on stdout without `--lost-found`.",
            );
        }
        _ => {}
    }

    Ok(())
}

/// `git notes` reads in its `list`/`show` operations (bare `git notes` is `list`);
/// every other operation adds, edits or removes a note.
fn check_git_notes(subcommand: &str, state: &ValidationState) -> Result<(), String> {
    // The list/show allowance is a unix reading; cmd.exe keeps its refusal.
    if state.ctx.platform != ShellPlatform::Unix {
        return Err(git_mutation_rejection("notes"));
    }
    let words = scan::split_words_keeping_substitutions(subcommand);
    match words.get(1).map(|word| shell_word(word)) {
        None => Ok(()),
        Some(operation) if matches!(operation.as_str(), "list" | "show") => Ok(()),
        Some(operation) => Err(git_mutation_rejection(&format!("notes {operation}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::shell::{NON_DELEGATING_PREFIXES, SHELL_PREFIXES};

    /// Hermetic test context.
    ///
    /// The workspace root is a fixed absolute path that is NOT under any OS
    /// temp root (the "hermetic-test trap": a fixture workspace created under
    /// `tempfile::tempdir()` lies inside the allowed temp roots, making
    /// 'workspace write blocked' assertions impossible). Relative paths
    /// resolve against this root and are therefore rejected as workspace
    /// writes, matching production semantics where the workspace lives outside
    /// the OS temp dirs.
    ///
    /// Pinned to [`ShellPlatform::Unix`]: these are the unix verdicts, and the
    /// host platform must never decide what they assert. The roots and
    /// variables stay host-derived on purpose, so the battery targets the unix
    /// hosts it is written for — a Windows lane pins its own unix expectations
    /// instead of reading this fixture as host-independent.
    fn test_ctx() -> CheckContext {
        CheckContext {
            workspace_root: std::path::PathBuf::from("/__mahbot_readonly_test_ws__"),
            temp_roots: crate::tools::path::allowed_temp_roots(),
            // Match the session shell env — the same single source the
            // production context uses.
            temp_vars: crate::temp::shell_temp_vars(),
            platform: ShellPlatform::Unix,
            bsd_mktemp: BSD_MKTEMP,
        }
    }

    /// [`test_ctx`] with the `mktemp` flavour pinned, so a row can assert both flavours from
    /// any host.
    fn test_ctx_mktemp(bsd_mktemp: bool) -> CheckContext {
        CheckContext {
            bsd_mktemp,
            ..test_ctx()
        }
    }

    fn ok(cmd: &str) {
        let ctx = test_ctx();
        assert!(
            check_command(cmd, &ctx).is_ok(),
            "expected ALLOW but got REJECT for: `{cmd}`"
        );
    }

    fn assert_rejected(cmd: &str) {
        let ctx = test_ctx();
        assert!(
            check_command(cmd, &ctx).is_err(),
            "expected REJECT but got ALLOW for: `{cmd}`"
        );
    }

    fn run_cases(cases: &[(&str, bool)]) {
        for &(command, allowed) in cases {
            if allowed {
                ok(command);
            } else {
                assert_rejected(command);
            }
        }
    }

    fn run_cases_on(ctx: &CheckContext, cases: &[(&str, bool)]) {
        for &(command, allowed) in cases {
            assert_eq!(
                check_command(command, ctx).is_ok(),
                allowed,
                "expected {} for: `{command}`",
                if allowed { "ALLOW" } else { "REJECT" }
            );
        }
    }

    fn assert_all_rejected(items: &[&str], template: impl Fn(&str) -> String) {
        for &item in items {
            assert_rejected(&template(item));
        }
    }

    fn assert_all_allowed(items: &[&str], template: impl Fn(&str) -> String) {
        for &item in items {
            ok(&template(item));
        }
    }

    #[test]
    fn empty_whitespace_and_unknown() {
        let cases = [
            ("", true),
            ("   ", true),
            ("some_obscure_tool --flag", true),
        ];

        run_cases(&cases);
    }

    /// Tests that ALL entries in the production [`GIT_SAFE_SUBCOMMANDS`] constant
    /// are accepted. Iterates the constant directly to prevent coverage drift
    /// when entries are added or removed.
    #[test]
    fn all_git_safe_subcommands_allowed() {
        assert_all_allowed(GIT_SAFE_SUBCOMMANDS, |subcmd| format!("git {subcmd}"));
    }

    #[test]
    fn git_individual_commands() {
        let cases = [
            ("git commit -m test", false),
            ("git push", false),
            ("git stash", false),
            ("git stash list", true),
            ("git merge feature", false),
            ("git rebase main", false),
            ("git branch my-feature", false),
            ("git branch --force my-feature", false),
            ("git branch -f my-feature", false),
            ("git tag v1.0", false),
            ("git tag -f v1.0", false),
            ("git tag --force v1.0", false),
            ("git branch -u origin/main", false),
            ("git branch --set-upstream-to=origin/main", false),
            ("git branch --track feature", false),
            ("git branch --no-track feature", false),
            ("git branch -t", true), // git lists with no name — read-only
            ("git branch --unset-upstream", false),
            ("git tag -m msg v1.0", false),
            ("git tag --message msg v1.0", false),
            ("git tag -F file v1.0", false),
            ("git tag --file file v1.0", false),
            ("git tag -e v1.0", false),
            ("git tag --edit v1.0", false),
            ("git remote", true),
            ("git remote -v", true),
            ("git remote show origin", true),
            ("git remote get-url origin", true),
            ("git mktag <tag_object", false),
            ("git mktag", false),
            ("git mktree <tree_contents", false),
            ("git mktree", false),
            ("git merge-file a.txt b.txt c.txt", false),
            ("git merge-file -p a.txt b.txt c.txt", false),
            ("git merge-tree base branch1 branch2", false),
            ("git merge-tree --write-tree base branch1 branch2", false),
            ("git hash-object file.txt", true),
            ("git hash-object --stdin", true),
            ("git hash-object -w file.txt", false),
            ("git hash-object -w --stdin", false),
            ("git hash-object file.txt -w", false),
            ("git reflog", true),
            ("git reflog show", true),
            ("git reflog list", true),
            ("git reflog show HEAD", true),
            ("git reflog expire --all", false),
            ("git reflog delete HEAD@{0}", false),
            // fsck: --lost-found writes dangling objects into .git/lost-found/
            // (git abbreviates long options, so --lost/--l trigger it too;
            // quotes are stripped by shell_word);
            // --no-lost-found and the read-only flags stay allowed
            ("git fsck", true),
            ("git fsck --strict --full", true),
            ("git fsck --no-lost-found", true),
            ("git fsck --lost-found", false),
            ("git fsck \"--lost-found\"", false),
            ("git fsck --lost", false),
            ("git fsck --l", false),
            // --output file-write vector (diff/log family writes the file;
            // blame-class truncates the target to 0 bytes; dash values are
            // valid filenames)
            ("git diff --output=/tmp/x", false),
            ("git show --output /tmp/x", false),
            ("git log -p --output=/tmp/x", false),
            ("git blame --output=src/lib.rs", false),
            ("git diff-tree --output=/tmp/x", false),
            ("git diff --output -1", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn git_bare_flag() {
        let cases = [
            ("git --bare status", true),
            ("git --bare log --oneline", true),
            ("git --bare diff", true),
            ("git --bare push", false),
            ("git --bare commit -m test", false),
            ("git --bare reset --hard", false),
        ];

        run_cases(&cases);
    }

    /// Combined single-dash flag clusters: mutation chars inside a cluster
    /// (`git branch -df`, `-mv`, `git tag -am`, `git hash-object -wt blob`,
    /// `git config -e`) are detected, while read-only clusters (`-vv`, `-a`,
    /// `-n1`) and quoted spellings stay correctly classified.
    #[test]
    fn git_combined_short_flag_clusters() {
        let cases = [
            ("git branch -df feature", false),
            ("git branch -fd feature", false),
            ("git branch -Dd feature", false),
            ("git branch '-df' feature", false),
            ("git branch -v '-df' feature", false), // quoted cluster after a safe flag
            // branch: move/copy/force clusters
            ("git branch -mv old new", false),
            ("git branch -cv old new", false),
            ("git branch -fv main origin/main", false),
            ("git branch -uorigin/main", false),
            ("git tag -am 'msg' v1.0", false),
            ("git tag -afm 'msg' v1.0", false),
            ("git tag -fam 'msg' v1.0", false),
            ("git tag -ma v1.0", false),
            ("git tag -mprobe-msg v1.0", false),
            ("git tag -F/file v1.0", false),
            ("git tag '-am' 'msg' v1.0", false),
            ("git tag -n '-am' 'msg' v1.0", true), // git usage-errors — safe; mutation shorts aren't tracked in the collapsed table
            // hash-object: -w inside a cluster with the -t type flag
            ("git hash-object -wt blob a.txt", false),
            ("git hash-object -wtblob a.txt", false),
            ("git hash-object '-wt' blob a.txt", false),
            ("git hash-object -w -t blob a.txt", false),
            ("git config -e", false),
            ("git config '-e'", false),
            ("git config -f /tmp/cfg -e", false),
            // config: quoted long write forms (shell-stripped quotes deliver
            // --edit/--unset); quoted read forms stay allowed
            ("git config --'edit'", false),
            ("git config --'unset' key", false),
            ("git config --'list'", true),
            ("git branch -v", true),
            ("git branch -vv", true),
            ("git branch -a", true),
            ("git branch -r", true),
            ("git tag -n", true),
            ("git tag -n1", true),
            ("git hash-object -t blob a.txt", true),
            ("git hash-object --stdin", true),
            ("git config -l", true),
        ];

        run_cases(&cases);
    }

    /// Tests that ALL entries in the production [`MUTATING_COMMANDS`] constant
    /// are rejected. Iterates the constant directly to prevent coverage drift
    /// when entries are added or removed.
    #[test]
    fn all_mutating_commands_rejected() {
        // Use an absolute non-temp path to prevent accidental test drift
        // if items are later moved to TEMP_MUTATORS.
        assert_all_rejected(MUTATING_COMMANDS, |cmd| format!("{cmd} /etc/blocked_test"));
    }

    /// Tests that all git remote mutation verbs are rejected via
    /// [`check_git_subcommand_mutation`].
    #[test]
    fn git_remote_mutation_verbs_rejected() {
        assert_all_rejected(GIT_REMOTE_MUTATIONS, |verb| {
            format!("git remote {verb} origin")
        });
    }

    /// Tests that safe branch/tag listing commands are accepted (non-regression
    /// for the name-creation bypass fix — these must NOT be blocked).
    #[test]
    fn git_branch_tag_safe_listing() {
        let cases = [
            ("git branch", true),
            ("git branch --list", true),
            ("git branch --list feature", true),
            ("git branch -l", true),
            ("git branch -l feature", true),
            ("git branch --merged", true),
            ("git branch --merged main", true),
            ("git branch --no-merged", true),
            ("git branch --no-merged main", true),
            ("git branch -a", true),
            ("git branch -r", true),
            ("git branch -v", true),
            ("git branch -vv", true),
            ("git branch --sort=-committerdate", true),
            ("git branch --contains abc123", true),
            ("git branch --points-at abc123", true),
            ("git branch --format='%(refname)'", true),
            ("git branch --format %(refname)", false), // parser gap (unquoted `%(`) — fail-closed
            ("git branch --sort committerdate", true),
            ("git branch --format \"%(refname) %(objectname)\"", true),
            ("git branch --format=\"%(refname) %(objectname)\"", true),
            ("git tag --format \"%(refname) %(objectname)\"", true),
            ("git tag --format=\"%(refname) %(objectname)\"", true),
            ("git branch --abbrev=10", true),
            ("git branch --color=always", true),
            ("git branch --column=dense", true),
            ("git branch --mer main", true),
            ("git branch --con HEAD", true),
            ("git branch --no-contains HEAD", true),
            ("git branch --no-merged main", true),
            ("git branch feature --list", true),
            ("git branch --show-current", true),
            ("git tag", true),
            ("git tag --list", true),
            ("git tag -l", true),
            ("git tag -l v1*", true),
            ("git tag --contains abc123", true),
            ("git tag --merged main", true),
            ("git tag --points-at abc123", true),
            ("git tag -n", true),
            ("git tag -v v1.0", true), // verify mode: positionals are verify targets
            ("git tag --verify v1.0", true),
            ("git tag -n 1", true), // -n optional value NOT consumed → pattern
            ("git tag feature --list", true), // list after bare word → pattern
        ];

        run_cases(&cases);
    }

    /// Tests that every branch/tag name-creation and mutation vector from the
    /// git 2.50.1 tables is rejected: optional-value space forms, separators,
    /// unambiguous long abbreviations, consumed-token ordering, and negated
    /// flags that leave a bare ref name.
    #[test]
    fn git_branch_tag_creation_bypass_rejected() {
        let cases = [
            ("git branch --abbrev 10", false),
            ("git branch --color always", false),
            ("git branch --column dense", false),
            ("git branch -- foo", false),
            ("git branch --end-of-options foo", false),
            ("git tag --end-of-options foo", false),
            ("git branch --no-list foo", false),
            ("git branch --no-verbose foo", false),
            ("git branch --no-delete foo", false),
            ("git branch --no-move foo", false),
            ("git branch --no-force foo", false),
            ("git branch --no-points-at foo", false),
            ("git tag --no-annotate foo", false),
            ("git tag --no-force foo", false),
            ("git branch --forc foo", false),
            ("git branch --tr foo", false),
            ("git branch --uns foo", false),
            ("git branch --mov foo", false),
            ("git branch --del foo", false),
            ("git branch --edit-d foo", false),
            ("git tag --mes foo", false),
            ("git branch --mes foo", false),
            ("git branch --bogus foo", false),
            ("git branch --sort --merged foo", false),
            ("git branch --sort --list foo", false),
            ("git branch --format %(refname) foo", false),
            ("git tag --sort --list foo", false),
            (
                "git branch --format \"%(refname) %(objectname)\" foo",
                false,
            ),
            ("git tag --format \"%(refname) %(objectname)\" foo", false),
            ("git branch --merged -d", true), // git errors at runtime — safe
            ("git branch --sort -d foo", false),
            ("git branch -a foo", false),
            ("git branch -r foo", false),
            ("git tag -i foo", false),
            ("git tag --column foo", false),
            ("git tag --sort=key foo", false),
        ];

        run_cases(&cases);
    }

    /// Tests that mutation flags in later argument positions are correctly caught,
    /// and that bare-word remote verbs in position 2+ after a safe sub-subcommand
    /// are correctly allowed (no false positives).
    #[test]
    fn git_mutation_in_later_position() {
        let cases = [
            ("git branch --sort=-committerdate -d", true), // git errors at runtime — safe
            // branch: mutation flag --delete in position 2 (after a safe flag)
            ("git branch --sort=-committerdate --delete feature", false),
            ("git tag -l v1.* --delete", true), // git errors (list + delete conflict) — safe
            // tag: mutation flag -d in position 2
            ("git tag -l v1.* -d", true), // git errors (list + delete conflict) — safe
            // remote: bare-word "add" in position 2 after safe sub-subcommand
            // should be ALLOWED (it's a remote name, not a mutation verb)
            ("git remote show add", true),
            // remote: bare-word verb "update" after a flag should be REJECTED
            // (first non-flag argument)
            ("git remote -v update", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn flag_dependent_tests() {
        let cases = [
            ("sed 's/a/b/' file", true),
            ("sed -i 's/a/b/' file", false),
            ("sed -i.bak 's/a/b/' file", false),
            ("awk '{print $1}' file", true),
            ("awk -i inplace '{print $1}' file", false),
            ("dd if=/dev/zero bs=1 count=10", true),
            ("dd if=/dev/zero of=file bs=1 count=10", false),
            ("curl https://example.com", true),
            ("curl -o file https://example.com", false),
            ("curl -O https://example.com/file", false),
            // curl combined short-flag clusters
            ("curl -so out URL", false),
            ("curl -sO URL", false),
            ("curl -OJ URL", false),
            ("curl -LO URL", false),
            ("curl '-so' out URL", false),
            ("curl -so/tmp/x URL", true),
            ("curl -do out URL", true), // -d consumes 'o' (data), not output
            ("curl -HContent-Type:o URL", true), // -H value contains 'o'
            ("curl -ho URL", true),     // -h help subject 'o', not output
            ("curl $'\\x2do' /etc/passwd URL", false), // unprovable → -o delivered
            // curl: every output flag evaluated — -O/--remote-name* write to
            // CWD even after a temp-gated -o/--output (no early return), and a
            // later outside-temp flag rejects even when curl would first-wins
            // (fail-closed over-rejection)
            ("curl -O --output /tmp/x URL", false),
            ("curl -o out --output /tmp/x URL", false),
            ("curl -o /tmp/x --output out URL", false),
            ("curl -o /tmp/x --output /tmp/y URL", true),
            ("curl --output=/tmp/x URL", true),
            ("curl --output=out URL", false),
            ("curl --'output' out URL", false), // quoted long form
            ("curl --remote-name-all URL", false), // per-URL CWD writes
            ("tar -tf archive.tar.gz", true),
            ("tar -xzf archive.tar.gz", false),
            ("tar -czf archive.tar.gz dir/", false),
            ("tar --list -f archive.tar.gz", true),
            ("tar tzf archive.tar.gz", true),
            ("tar tvf archive.tar.gz", true),
            ("tar tf archive.tar.gz", true),
            ("tar t archive.tar", true),
            ("tar xzf archive.tar.gz", false),
            ("tar czf archive.tar.gz dir/", false),
            ("tar xf archive.tar", false),
            ("tar x archive.tar", false),
            ("tar czf", false),
            ("tar --list -x archive.tar.gz", false),
            // exec/mutating long options reject even in list mode, including
            // GNU unambiguous abbreviations down to four characters
            ("tar tzf archive.tar.gz --use-compress-program=cmd", false),
            ("tar -tzf archive.tar.gz --use=cmd", false),
            ("tar --list --delete archive.tar", false),
            ("tar --list --to-command=cmd archive.tar", false),
            ("tar --list --checkpoint-action=exec=cmd archive.tar", false),
            ("tar tzf f --info-script=cmd", false),
            ("tar tzf f --rsh-command=cmd", false),
            ("tar --list archive.tar", true),
            ("tar tzf archive.tar.gz --exclude='*.log'", true), // benign long option
            ("tar -tzf archive.tar.gz --checkpoint=10", true),  // benign progress option
            // all-safe dash-less cluster stays rejected: not provably list
            ("tar f archive.tar", false),
            ("sudo tar tzf archive.tar.gz", true),
            ("base64 -d file.txt", true),
            ("base64 -d -o out.bin file.txt", false),
            ("base64 --decode --output out.bin file.txt", false),
            ("base64 -do out", false),
            ("base64 '-do' out", false),
            ("base64 -do/tmp/x", true),
            ("base64 -o out file", false), // encode-mode output write
            ("base64 -dio out", true),     // -i consumes 'o' (input file) on BSD
            ("base64 $'\\x2do' /etc/passwd", false), // unprovable → -o delivered
            // base64: last output flag wins — any outside-temp write rejects
            // (also covers the --output= form)
            ("base64 --output /tmp/x -o out file", false),
            ("base64 -o out --output /tmp/x file", false), // fail-closed over-rejection
            ("base64 -o /tmp/x --output /tmp/y file", true),
            ("base64 --output=/tmp/x file", true),
            ("base64 --output=out file", false),
        ];

        run_cases(&cases);
    }

    /// Sed print-mode operands must not be mistaken for the in-place flag
    /// position, while substitutions that could deliver `-i` still reject.
    #[test]
    fn sed_print_mode_regressions() {
        let cases = [
            ("sed -n '1,25p' \"$D/src/lib.rs\"", true),
            // pure quoted expansions occupy the whole word — position
            // unprovable unless the bound value proves otherwise
            ("sed \"$(echo -i)\" 's/a/b/' file", false),
            ("sed \"$(printf '%s' -i)\" 's/a/b/' file", false),
            ("sed -e \"$(grep x file)\" file", false),
            ("sed \"$X\" 's/a/b/' file", false),       // unbound
            ("sed 's/a/b/' \"$f\"", false),            // unbound operand
            ("X=-i; sed \"$X\" 's/a/b/' file", false), // bound to the flag
            ("X=-n; sed \"$X\" file", true),           // bound, provably not -i
            ("F=file.txt; sed 's/a/b/' \"$F\"", true), // bound literal operand
            // the bound value LEADS an affixed word — a flag-leading value
            // makes the combined word the in-place flag
            ("D=-i; sed -n '1,25p' \"$D/src/lib.rs\"", false),
            ("D=/tmp/x; sed -n '1,25p' \"$D/src/lib.rs\"", true),
            ("sed \"$(echo -i)foo\" file", false),
            // a dash-led literal affix becomes the flag when the leading
            // expansion yields empty (or an untracked value)
            ("D=$(echo -i); sed -n '1,25p' \"$D/src/lib.rs\"", false),
            ("sed \"$(echo)-i\" file", false),
            ("sed \"$D-i\" file", false),
            ("D=$(mktemp -d); sed -n '1,25p' \"$D/src/lib.rs\"", true),
            ("D=-i; sed -n '1,25p' \"${D}/src/lib.rs\"", false),
            // a substitution leading the word is tolerated only when it is a
            // provable literal echo; any other producer's output is unprovable,
            // and with a literal affix it could be `-i` plus that suffix
            ("sed \"$(printf '%s' -i)foo\" file", false),
            ("sed \"$D$(echo -i)/src\" file", false),
            ("sed -n \"$(grep -n pat file),+25p\" file", false),
            ("sed -n \"$(rg -n pat file),+25p\"", false),
            ("sed -n \"$(grep -n \"$pat\" file),+25p\"", false),
            ("sed -n \"$(grep pat file),+25p\"", false),
            ("X=; sed -n '1,25p' \"$X$(grep -n pat file),+25p\"", false),
            ("sed \"$(grep -n pat file)-i\" 's/a/b/' notes.txt", false),
            ("X=; sed \"$X$(grep -n nomatch f)-i\" 's/a/b/' f", false),
            ("sed \"$(grep -n pat file)$(echo -i)\" 's/a/b/' f", false),
            ("X=; sed \"$X$(echo -i)foo\" 's/l/L/' t.txt", false),
            ("X=; sed \"$X$(echo -i)/src\" 's/l/L/' t.txt", false),
            // an empty-bound var behaves like unbound: a literal address
            // affix stays an operand
            ("X=; sed -n '1,25p' \"$X/src/lib.rs\"", true),
            ("set -- -i; sed \"$@\" 's/a/b/' file", false),
            ("X=$(echo -i); sed \"$X\" 's/a/b/' file", false),
            ("X=-i; Y=\"$X\"; sed \"$Y\" 's/a/b/' file", false),
            ("sed $(echo '-i') file", false),
            ("sed $(grep -n pat file) file", false),
            ("sed \"-$(echo i)\" file", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn chained_commands() {
        let cases = [
            ("cargo check && cargo test", true),
            ("cargo check && rm file", false),
            ("git status && cargo fmt", true),
            ("git log --oneline | head -20", true),
            ("cargo check; rm file", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn redirect_tests() {
        let cases = [
            ("echo hello > file.txt", false),
            ("echo hello > /dev/null", true),
            ("echo hello > /tmp/output.txt", true),
            ("cmd 2>&1", true),
            ("echo \"hello > world\"", true),
            ("echo hello >> /tmp/log", true),
            ("echo hello >| /tmp/force", true),
            ("cargo build > /dev/null 2>&1", true),
            ("echo hello > /var/tmp/output.txt", true),
            ("echo hello >> /var/tmp/log", true),
            ("cmd > output.txt", false),
            ("cmd 1>&2", true),
            ("cmd 2> /tmp/errors.log", true),
            ("cmd 2> errors.log", false),
            ("cmd >&2", true), // fd-dup — approved allow
            ("echo \\> /tmp/file", true),
            ("echo \\>", true),
            ("echo \\\\\\> file", true),
            ("echo \"> /tmp/foo", false), // unterminated quote — parser error, fail-closed
            ("echo '> /tmp/foo", false),  // unterminated quote — parser error, fail-closed
        ];

        run_cases(&cases);
    }

    /// Parse errors and grammar-gap shapes fail closed (accepted over-
    /// rejections from the parser-gap list: herestrings with redirects,
    /// `<>`, multiple heredocs per line, unquoted `%(` in git --format,
    /// unterminated quotes/heredocs, malformed substitutions).
    #[test]
    fn parse_error_fail_closed() {
        let cases = [
            ("cat > /tmp/x <<< hi", false),
            ("cat <> f", false),
            ("cat <<A <<B\nx\nA\ny\nB", false),
            ("git branch --format %(refname)", false),
            ("echo \"unterminated", false),
            ("cat <<EOF > /tmp/out", false), // unterminated heredoc
            ("echo $(cmd 2>/dev/null} done", false), // malformed substitution
            ("cat <<", false),               // dangling heredoc marker
            ("echo hi ;;", false),           // stray terminator
        ];
        run_cases(&cases);
    }

    /// Heredoc marker-line tails execute and must be validated (the marker-
    /// line swallow family): `cat <<EOF | rm f` runs rm; `<<EOF > f` is a
    /// real redirect; `<<EOF && cmd` runs cmd. Glued metachars
    /// (`<<EOF| rm f`, `<<EOF>file`) reject via the marker-text guard.
    #[test]
    fn heredoc_marker_line_guard() {
        let cases = [
            ("cat <<EOF | rm f\nbody\nEOF", false),
            ("cat <<EOF && touch f\nbody\nEOF", false),
            ("cat <<EOF && echo hi\nbody\nEOF", true),
            ("cat <<EOF | grep x\nbody\nEOF", true),
            ("cat <<EOF > /tmp/out\nbody\nEOF", true),
            ("cat <<EOF > workspace_file\nbody\nEOF", false),
            ("cat <<EOF| rm f\nbody\nEOF", false),
            ("cat <<EOF>file\nbody\nEOF", false),
            ("cat <<EOF && cd /tmp && touch f\nbody\nEOF", true),
        ];
        run_cases(&cases);
    }

    /// Substitutions in declaration/unset children execute and must be
    /// validated — `unset $(rm -rf /)`, `export x=$(rm -rf /)`, quoted and
    /// array forms, and process substitutions all reject. Bash expands ALL
    /// substitutions before ANY assignment applies, so an earlier binding
    /// cannot mask a later substitution's unbound variable (`export MYTMP=/tmp
    /// x=$(touch $MYTMP/f)` expands `$MYTMP` unset → `touch /f`). Benign
    /// bindings stay allowed.
    #[test]
    fn declaration_unset_substitutions() {
        let cases = [
            ("unset $(rm -rf /)", false),
            ("unset `rm -rf /`", false),
            ("declare $(rm -rf /)", false),
            ("export x=$(rm -rf /)", false),
            ("declare \"x=$(rm -rf /)\"", false),
            ("declare -a arr=( $(rm -rf /) )", false),
            ("export x=<(rm -rf /)", false),
            ("X=$(rm -rf /)", false),
            // Binding-ordering: earlier bindings do not leak into later
            // substitution walks (bash expands with the pre-binding state).
            ("export MYTMP=/tmp x=$(touch $MYTMP/f)", false),
            ("export TMPDIR=/tmp x=$(touch $TMPDIR/f)", true),
            ("unset TMPDIR", true),
            ("export TMPDIR=/tmp", true),
            ("declare x=1", true),
            ("export A=1 B=2", true),
        ];
        run_cases(&cases);
    }

    /// Heredoc body/marker-line substitutions and the marker-line redirect
    /// expand BEFORE the owning command runs (bash: `cd /tmp <<EOF` +
    /// `$(pwd)` prints the pre-cd cwd), so they validate against the command's
    /// start state — a cd-owning heredoc cannot smuggle workspace writes via
    /// the post-cd cwd. The body also expands AFTER the command's VAR=value
    /// assignments apply (marker-line words/redirects see the pre-assignment
    /// value; an assignment-only owner applies them BEFORE both — bash feeds
    /// no command, so the bindings land in the current shell first). A
    /// `|`-glued member forks at pipeline start (pre-command cwd); the
    /// `&&`/`||` tail runs after the command (post-cd temp writes stay
    /// allowed). Construct-owning redirects — direct or as the last member of
    /// a list/pipeline body — open at the construct's start, before any inner
    /// command's cd.
    #[test]
    fn cd_owning_heredoc_state() {
        let cases = [
            // Body/marker-line substitutions and the marker-line redirect
            // expand before the owning command runs (pre-cd).
            ("cd /tmp <<EOF\n$(rm -rf .)\nEOF", false),
            ("cd /tmp <<EOF\n$(touch rel)\nEOF", false),
            ("cd /tmp <<EOF\n$(mkdir x)\nEOF", false),
            ("cd /tmp <<EOF\n$(rm -rf x)\nEOF", false),
            ("cd /tmp <<EOF\n$(echo hi > wsfile)\nEOF", false),
            ("cd /tmp <<EOF > rel\nbody\nEOF", false),
            // A `|`-glued member forks WITH the command at pipeline start —
            // `rm f` runs in the pre-cd (workspace) cwd.
            ("cd /tmp <<EOF | rm f\nbody\nEOF", false),
            ("cd /tmp <<EOF | touch /tmp/f\nbody\nEOF", true),
            // Body substitutions see the owning command's VAR=value
            // assignments (bash expands them after the assignment applies);
            // marker-line words/redirects see the pre-assignment value.
            ("TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            ("TMPDIR=/tmp/xyzzy cat <<EOF\n$(touch $TMPDIR/x)\nEOF", true),
            (
                "cd /tmp && TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            ("a | TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            (
                "TMPDIR=/tmp/xyzzy cat <<EOF > \"$TMPDIR/f\"\nbody\nEOF",
                true,
            ),
            // Construct-owning redirects open at the CONSTRUCT's start (pre-
            // internal-cd): `{ cd /tmp; cat; }` body expansions and `> f` run
            // in the workspace — also when the construct is the LAST member of
            // a list body (`true && { cd /tmp; cat; }` starts pre-internal-cd).
            ("{ cd /tmp; cat; } <<EOF\n$(rm -rf .)\nEOF", false),
            ("{ cd /tmp; } <<EOF\n$(rm -rf .)\nEOF", false),
            ("( cd /tmp; cat; ) <<EOF\n$(rm -rf .)\nEOF", false),
            ("{ cd /tmp; cat; } <<EOF > rel\nbody\nEOF", false),
            ("{ cd /tmp; cat; } > f", false),
            (
                "if true; then cd /tmp; touch f; fi <<EOF\n$(rm -rf .)\nEOF",
                false,
            ),
            (
                "for x in a; do cd /tmp; touch f; done <<EOF\n$(rm -rf .)\nEOF",
                false,
            ),
            ("true && { cd /tmp; cat; } <<EOF\n$(rm -rf .)\nEOF", false),
            ("true && ( cd /tmp; cat; ) <<EOF\n$(rm -rf .)\nEOF", false),
            (
                "true && if cd /tmp; then cat; fi <<EOF\n$(rm -rf .)\nEOF",
                false,
            ),
            ("true && { cd /tmp; cat; } > f", false),
            ("true && { cd /tmp; cat; } <<EOF > rel\nbody\nEOF", false),
            // Assignment-only owners apply their bindings BEFORE the body
            // expands and BEFORE the redirect opens (unlike command owners).
            ("TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            (
                "cd /tmp && TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            ("TMPDIR=/etc <<EOF > \"$TMPDIR/f\"\nbody\nEOF", false),
            ("TMPDIR=/tmp/xyzzy <<EOF > \"$TMPDIR/f\"\nbody\nEOF", true),
            ("TMPDIR=/tmp/xyzzy <<EOF\n$(touch $TMPDIR/x)\nEOF", true),
            ("A=1 B=2 <<EOF > /tmp/f\nbody\nEOF", true),
            // Substitution bodies run in subshells — their internal cds must
            // not shift the redirect state (`cat $(cd /tmp && cat) <<EOF`
            // still expands its body in the workspace).
            ("cat $(cd /tmp && cat) <<EOF\n$(rm -rf .)\nEOF", false),
            ("export x=$(cd /tmp && cat) <<EOF\n$(rm -rf .)\nEOF", false),
            ("cat $(cd /tmp && cat) <<EOF > rel\nbody\nEOF", false),
            ("echo $(cd /tmp && cat) > f", false),
            ("cat $(cd /tmp && cat) <<EOF\n$(echo hi)\nEOF", true),
            ("cd /tmp <<EOF && touch f\nbody\nEOF", true),
            ("{ cat; } <<EOF\n$(echo hi > /tmp/out)\nEOF", true),
            ("( cat; ) <<EOF\n$(echo hi)\nEOF", true),
            ("true && { cat; } <<EOF\n$(echo hi > /tmp/out)\nEOF", true),
            ("cat <<EOF\n$(echo hi > /tmp/out)\nEOF", true),
        ];
        run_cases(&cases);
    }

    /// `!`- and `time`-wrapped heredoc owners apply their VAR=value
    /// assignments before the body expands (bash-verified): `!` unwraps to
    /// the negated command, and `time`'s operand is a full command list whose
    /// assignments parse as plain words (`time TMPDIR=/etc cat`).
    #[test]
    fn negated_time_heredoc_owners() {
        let cases = [
            ("! TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            ("! TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            (
                "cd /tmp && ! TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            ("! TMPDIR=/etc <<EOF > \"$TMPDIR/f\"\nbody\nEOF", false),
            (
                "! TMPDIR=/etc time cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            ("time TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            ("time TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            (
                "time -p TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            (
                "time -p ! TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            (
                "time ! TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            ("time ! TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            // Assignment-only time owners open the marker-line redirect post-binding.
            ("time TMPDIR=/etc <<EOF > \"$TMPDIR/f\"\nbody\nEOF", false),
            // `! { ...; }` parses broken (negated_command swallows `! { cd
            // /tmp`; `cat` and `} <<EOF` become separate top-level commands)
            // — the rejection comes from the stray `}`/`{` reserved-word
            // checks, not construct-state binding; bash runs the body at the
            // construct's start (workspace).
            ("! { cd /tmp; cat; } <<EOF\n$(rm -rf .)\nEOF", false),
            (
                "! TMPDIR=/tmp/xyzzy cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                true,
            ),
            ("! TMPDIR=/tmp/xyzzy <<EOF\n$(touch $TMPDIR/x)\nEOF", true),
            (
                "time TMPDIR=/tmp/xyzzy cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                true,
            ),
            (
                "time ! TMPDIR=/tmp/xyzzy <<EOF\n$(touch $TMPDIR/x)\nEOF",
                true,
            ),
            (
                "TMPDIR=/tmp/xyzzy time cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                true,
            ),
        ];
        run_cases(&cases);
    }

    /// Substitutions in redirect nodes execute and must be validated:
    /// input-redirect targets (`cat < $(rm -rf /)`), words swallowed into a
    /// file_redirect after the target, and quoted/unquoted heredoc marker-line
    /// words. Substitution-formed targets stay fail-closed (`cat > $(mktemp
    /// -d)/f` — the guard cannot prove the substitution resolves under temp).
    #[test]
    fn redirect_substitution_gaps() {
        let cases = [
            ("cat < $(rm -rf /)", false),
            ("cat < \"$(rm -rf /)\"", false),
            ("cat < <(rm -rf /)", false),
            ("cat < `rm -rf /`", false),
            ("echo hi > /tmp/out $(rm -rf /)", false),
            ("cat <<EOF \"$(rm -rf /)\"\nbody\nEOF", false),
            ("cat <<EOF $(rm -rf /)\nbody\nEOF", false),
            ("cat > $(mktemp -d)/f", false),
            ("cat < /tmp/in", true),
        ];
        run_cases(&cases);
    }

    /// Arithmetic expansions recurse into embedded substitutions only:
    /// `$(( 1 + 2 ))` is inert, `$((1+$(rm f)))` rejects.
    #[test]
    fn arithmetic_expansion_guard() {
        let cases = [
            ("echo $((1+2))", true),
            ("echo $[1+2]", true),
            ("echo \"$((1+2))\"", true),
            ("echo $((1+$(touch f)))", false),
            ("(( 1 + 2 ))", true),
            ("for ((i=0; i>3; i++)); do echo hi; done", true),
        ];
        run_cases(&cases);
    }

    /// The source-span re-join adapter: unbraced expansions split by the
    /// parser re-join into one word for path resolution (safety requirement —
    /// without it unbound variables could make temp paths look literal).
    #[test]
    fn expansion_split_rejoin() {
        let cases = [
            ("cd /tmp && touch $SNAP/$RANDOM/f", false), // $SNAP unbound — fail closed
            ("SNAP=/tmp && touch $SNAP/$RANDOM/f", true),
            ("SNAP=/tmp && touch pre$SNAP/f", false),
            ("SNAP=/tmp && touch /tmp/$SNAP/f", true),
            ("SNAP=$(mktemp -d) && touch $SNAP/$RANDOM/f", true),
            ("touch ${TMPDIR}/x", true), // braced split re-join
            ("echo $SNAP/$RANDOM/f", true),
        ];
        run_cases(&cases);
    }

    /// Declaration/unset temp bindings: `export TMPDIR=/etc` poisons;
    /// `unset TMPDIR` models an EMPTY binding (bash expands to ''), so a
    /// chained write resolves against the CWD and rejects.
    #[test]
    fn declaration_unset_bindings() {
        let cases = [
            ("declare TMPDIR=/etc && touch $TMPDIR/f", false),
            ("local TMPDIR=/etc && touch $TMPDIR/f", false),
            ("typeset TMPDIR=/etc && touch $TMPDIR/f", false),
            ("readonly TMPDIR=/etc && touch $TMPDIR/f", false),
            ("export TMPDIR=/tmp && touch $TMPDIR/f", true),
            ("unset TMPDIR; touch $TMPDIR/f", false),
            ("unset TMPDIR; touch /tmp/f", true),
            ("unset -f TMPDIR; touch /tmp/f", true),
            (
                "export TMPDIR=/tmp && unset TMPDIR && touch $TMPDIR/f",
                false,
            ),
        ];
        run_cases(&cases);
    }

    #[test]
    fn mktemp_allowed() {
        let cases = [
            ("mktemp", true),
            ("mktemp -d", true),
            ("mktemp -d -p /tmp", true),
            ("mktemp /tmp/x.XXXXXX", true),
            ("mktemp --directory /tmp/x.XXXXXX", true),
            // `-u` creates nothing.
            ("mktemp -u /etc/x.XXXXXX", true),
            // The macOS `mktemp` creates a template without the `XXXXXX` random part as
            // written, so it is judged by where it names; GNU rejects the same spelling.
            ("mktemp -p /tmp plain", true),
            ("mktemp /tmp/mb_abc", true),
            ("mktemp /etc/passwd", false),
            ("mktemp -p /etc plain", false),
            // A name made where it is written: `-p DIR` and a template that names a path are
            // writes of their own.
            ("mktemp -p /etc x.XXXXXX", false),
            ("mktemp /etc/x.XXXXXX", false),
            ("mktemp x.XXXXXX", false),
            // The attached `-p` spelling is one word to getopt.
            ("mktemp -p/tmp x.XXXXXX", true),
            // An absolute template with `-p` is rejected by GNU and joined by BSD: the call
            // may create nothing, so it is unprovable.
            ("mktemp -d -p /tmp /tmp/tpl.XXXXXX", false),
            // An option the guard does not model refuses: `-t`, `--tmpdir` and every other
            // long spelling except the ones it reads (`--directory`, `--quiet`, `--dry-run`).
            ("mktemp -t mahbot.XXXXXX", false),
            ("mktemp -d -t x.XXXXXX", false),
            ("mktemp -t../x.XXXXXX", false),
            ("mktemp -d --tmpdir /tmp/tpl.XXXXXX", false),
            ("mktemp --tmpdir=/etc x.XXXXXX", false),
            ("mktemp --unknown x.XXXXXX", false),
            // Two templates name two names, one of them where the command line does not
            // place it.
            ("mktemp a.XXXXXX b.XXXXXX", false),
            ("mktemp -d ./x.XXXXXX -t p", false),
            // A verb that can write gets no help or version exemption.
            ("mktemp -V", false),
        ];

        run_cases(&cases);
    }

    /// Tests that ALL delegating shell prefixes (those that forward their
    /// arguments as a command) correctly dispatch commands for read-only
    /// validation. Excludes non-delegating builtins (`cd`, `pushd`, `popd`,
    /// `export`, `source`, `.`).
    ///
    /// Three command scenarios are tested for every prefix:
    /// - `rm file` — a mutating command that must be rejected.
    /// - `git push` — a mutating git subcommand that must be rejected
    ///   (ensuring no prefix masks the git command word).
    /// - `git status` — a safe git command that must be allowed.
    #[test]
    fn shell_prefixes_delegating() {
        let cases = [
            ("rm file", false),
            ("git push", false),
            ("git status", true),
        ];

        for prefix in SHELL_PREFIXES {
            if NON_DELEGATING_PREFIXES.contains(prefix) {
                continue;
            }
            for &(command, allowed) in &cases {
                let cmd = format!("{prefix} {command}");
                if allowed {
                    ok(&cmd);
                } else {
                    assert_rejected(&cmd);
                }
            }
        }
    }

    #[test]
    fn prefix_bypass_and_env() {
        let cases = [
            ("sudo -E rm file", false),
            ("sudo git status", true),
            ("sudo cargo check", true),
            ("sudo git push", false),
            ("env git push", false),
            ("GIT_DIR=/tmp sudo git push", false),
            ("sudo git stash list", true),
            ("cd", true),
            ("cd ..", true),
            ("FOO=bar rm file", false),
            ("VAR=val sudo rm -rf /", false),
            ("GIT_DIR=/tmp git status", false), // GIT_* env rejected (exec vector)
        ];

        run_cases(&cases);
    }
    /// Git exec vectors: flags/config/env channels that run programs are
    /// rejected, even on allowlisted subcommands. Includes the analyst-flagged
    /// gaps (repo redirect, --config-env/--config-file, export channel,
    /// env/sudo-wrapped forms) and documented fail-closed over-rejections.
    #[test]
    fn git_exec_vectors_rejected() {
        let cases = [
            ("GIT_DIR=/tmp git status", false),
            ("GIT_EXTERNAL_DIFF=/bin/echo git diff", false),
            ("GIT_SSH_COMMAND=/bin/echo git ls-remote origin", false),
            ("GIT_CONFIG_COUNT=1 git log", false),
            ("GIT_EXEC_PATH=/tmp/evil git request-pull", false),
            ("GIT_ASKPASS=/bin/echo git ls-remote origin", false),
            ("GIT_TRACE=/tmp/trace git status", false),
            ("export GIT_EXTERNAL_DIFF=/bin/echo && git diff", false),
            (
                "export GIT_SSH_COMMAND=/bin/echo; git ls-remote origin",
                false,
            ),
            ("env GIT_EXTERNAL_DIFF=/bin/echo git diff", false),
            ("sudo GIT_DIR=/tmp git status", false),
            ("GIT_PAGER=/bin/echo git log", true), // carve-out: no TTY → pager never spawns
            // -c/-C global options: position-sensitive (log/diff -c stay allowed).
            ("git -c diff.external=/bin/echo diff", false),
            ("git -c core.fsmonitor=/bin/echo status", false),
            ("git -c user.name=me log", false),
            ("git -cfoo=bar status", false), // attached form
            ("git -pc status", false),       // cluster
            ("git -c x diff", false),        // -c injects config even with a trivial value
            ("git -C /tmp/repo -c diff.external=/bin/echo diff", false), // -C repo redirect + -c config injection
            ("git -pC /tmp/repo diff", false), // cluster (still over-rejected at subcommand extraction)
            // repo-redirect / config-injection long globals.
            ("git --git-dir=/tmp/evil/.git diff", false),
            ("git --git-dir /tmp/evil status", false),
            ("git --work-tree=/tmp/evil status", false),
            ("git --config-env=core.fsmonitor=F status", false),
            ("git --config-file=/tmp/evil status", false),
            ("git --exec-path=/tmp/evil request-pull", false),
            ("git --exec-path=/x status", false),
            ("git --git-di=/tmp/evil status", false),
            ("git --work-tre=/tmp/evil status", false),
            ("git --config-en=core.fsmonitor=F status", false),
            ("git --exec-pa=/tmp/evil request-pull", false),
            ("git diff --ext-diff", false),
            ("git diff --no-index --ext-diff /tmp/a /tmp/b", false),
            ("git log -p --textconv", false),
            ("git log --show-signature", false),
            ("git cat-file --filters HEAD:src/lib.rs", false),
            ("git cat-file --text HEAD:a.txt", false), // abbrev of --textconv: execs the driver
            ("git ls-remote --upload-pack=/bin/echo origin", false),
            ("git ls-remote --upload-pack /bin/echo origin", false),
            ("git push --dry-run --exec=/bin/echo origin", false), // extension bypass
            ("git stash show --textconv", false),                  // extension bypass
            (
                "git push --dry-run --receive-pack=/bin/echo origin main",
                false,
            ),
            (
                "git push --dry-run --receive-pack /bin/echo origin main",
                false,
            ),
            ("git ls-remote --upload-p=/bin/echo origin", false),
            ("git ls-remote --upload-pa /bin/echo origin", false),
            ("git ls-remote --exe=/bin/echo origin", false),
            ("git push --dry-run --exe=/bin/echo origin", false),
            ("git push --dry-run --exe /bin/echo origin", false),
            (
                "git push --dry-run --receive-p=/bin/echo origin main",
                false,
            ),
            ("git grep --open-files-in-p=/bin/echo pattern", false),
            ("git grep --open-files-in-p /bin/echo pattern", false),
            ("git diff --ext-d", false),
            ("git log --textc", false),
            ("git log --show-signat", false),
            ("git cat-file --filt HEAD:src/lib.rs", false), // ambiguous in git, blocked anyway
            // grep -O / --open-files-in-pager.
            ("git grep -O /bin/echo pattern", false),
            ("git grep -O/bin/echo pattern", false),
            ("git grep -nO /bin/echo pattern", false),
            ("git grep -IO /bin/echo pattern", false),
            ("git grep --open-files-in-pager=/bin/echo pattern", false),
            ("git grep --open-files-in-pager pattern", false),
            ("git help --web", false),
            ("git help -w", false),
            ("git help -aw", false),
            ("git help -m git", false),
            ("git help -i git", false),
            ("git help --man git", false),
            ("git help --info git", false),
            ("git help --m git", false),
            ("/usr/bin/git push", false),
            ("git grep -e '--ext-diff' pattern", false), // literal pattern
            ("git grep -e '-Ofoo' pattern", false),      // literal pattern
            ("git log --format=$'%h\\t%s'", false),      // ANSI-C unprovable token
            ("git log -- --ext-diff", false),            // pathname named like a flag
        ];

        run_cases(&cases);
    }

    /// Positive controls for the exec-vector scan: ordinary read-only git and
    /// the legitimate spellings that must NOT be caught (position/subcommand
    /// scoping, the bare `--` path separator, the benign `--text` flag,
    /// --no-* disabling forms, GIT_PAGER carve-out).
    #[test]
    fn git_exec_vector_positives() {
        let cases = [
            ("git status", true),
            ("git log", true),
            ("git diff", true),
            ("git show HEAD", true),
            ("git blame src/lib.rs", true),
            ("git log -- src/lib.rs", true),
            ("git log --oneline -- path", true),
            ("git diff -- file", true),
            ("git show HEAD -- file", true),
            ("git grep -- pattern", true),
            ("git grep --text pattern", true),
            ("git diff --text", true),
            ("git log --text", true),
            ("git blame --text src/lib.rs", true),
            ("git log -c", true),
            ("git diff -c", true),
            ("git log --oneline -c", true),
            ("git diff -w", true),
            ("git log -w", true),
            ("git log -Oorderfile", true),
            ("git grep -o pattern", true),
            ("git grep -n pattern", true),
            ("git grep -I pattern", true),
            ("git grep -c pattern", true),
            ("git grep -C3 pattern", true),
            ("git grep --regexp=-Ofoo pattern", true), // long form spared
            // --no-* disabling forms stay allowed
            ("git diff --no-ext-diff", true),
            ("git diff --no-textconv", true),
            ("git log --no-show-signature", true),
            ("git log --filter=blob:none", true),
            ("git rev-list --filter=blob:none HEAD", true),
            ("git cat-file --filter blob:none HEAD", true),
            ("git help", true),
            ("git help -a", true),
            ("git help --all", true),
            ("git help -g", true),
            ("git help -c core.pager", true),
            ("git help --config", true),
            ("git ls-remote --heads origin", true),
            ("git -p log", true),
            ("git -P log", true),
            // -C repo redirect is now ALLOWED (its value is a plain directory,
            // not config); the hostile-repo-config residual is unchanged and
            // accepted, exactly as for a plain `git status` on a hostile repo.
            ("git -C /tmp/repo status", true),
            ("git -C/tmp/repo diff", true), // attached spelling — git itself errors on it, harmless
            ("git -C /tmp/c-word status", true), // the -C value is never scanned for -c
            ("git -C /tmp/repo log --oneline -5", true),
            ("env GIT_PAGER=cat git -C /tmp/repo status", true),
            ("GIT_PAGER=less git log", true),
            ("git log --format=$'%h'", true),
            ("git log --grep=--ext-diff", true),
        ];

        run_cases(&cases);
    }

    /// Path-spelled git invocations route to the git layer exactly like plain
    /// `git`: basename dispatch + basename-matched subcommand extraction, so
    /// mutating forms reject and read-only forms stay allowed. Per-spelling
    /// extraction output is pinned by `test_extract_git_subcommand`; this
    /// matrix pins the end-to-end routing per spelling shape.
    #[test]
    fn git_path_spelled_invocations() {
        let cases = [
            ("/usr/bin/git init", false),
            ("/usr/bin/git status", true),
            ("/usr/bin/git -C /tmp status", true), // -C repo redirect now allowed
            ("./git init", false),
            ("./git log", true),
            // quoted git spellings and quotes inside the final path component
            // are rejected fail-closed, by different layers: a fully quoted
            // bare word is unquoted and hits the git-layer subcommand rules,
            // while an interior quote in a bare path word is unprovable at the
            // verb gate (prefix-forwarded forms dispatch on the derived
            // basename — the rows below)
            ("'git' init", false),
            ("/usr/bin/'git' init", false),
            ("sudo /usr/bin/'git' reset --hard", false),
            ("env /usr/bin/'git' commit -m x", false),
            ("sudo /usr/bin/'git' status", true),
            ("sudo /usr/bin/git init", false),
            ("sudo /usr/bin/git status", true),
            ("env /usr/bin/git push", false),
            ("/usr/bin/git branch -df feature", false),
        ];

        run_cases(&cases);
    }

    /// A shell-quoted command word must dispatch on its basename exactly like
    /// the unquoted spelling. This is what lets a read-only role run the grep
    /// engine's self-generated rewrite, whose verb is always a quoted absolute
    /// executable path; the widening is exactly that equivalence, so a mutating
    /// verb stays gated whichever way its path is spelled, and a quote *inside*
    /// the path stays rejected fail-closed.
    #[cfg(unix)]
    #[test]
    fn quoted_absolute_verb_paths_dispatch_on_the_basename() {
        let cases = [
            ("'/opt/mahbot/bin/mahbot' --version", true),
            ("\"/opt/mahbot/bin/mahbot\" --version", true),
            // Install paths the engine's `shell_quote` must quote: a space, and
            // characters only single quotes make literal. These are the rows
            // read-only grep serving depends on.
            (
                "'/opt/mahbot dir/bin/mahbot' __grep-engine '{\"x\":1}'",
                true,
            ),
            ("'/Users/Doe, John$/bin,1/mahbot' --version", true),
            ("'/bin/ls' -la", true),
            ("'/usr/bin/git' log", true),
            ("'/usr/bin/git' reset --hard", false), // mutating git: still gated
            ("'/bin/rm' -rf /__mahbot_readonly_test_ws__", false), // workspace write: still gated
            ("'/bin/rm' -rf /tmp/x", true),         // same verdict as `/bin/rm -rf /tmp/x`
            // Quote inside the path component (including the `'\''` form the
            // shell writes for an apostrophe): rejected fail-closed, accepted
            // residual — the guard is not contorted for it.
            ("'/usr/bin/'git' status", false),
            (r"'/opt/it'\''s/mahbot' --version", false),
        ];

        run_cases(&cases);
    }

    /// The product's own binary is judged by its own rule: only its read-only forms
    /// run, each named in full, everything else — a bare launch, the chrome frontend,
    /// the writing operations of the configuration and workspace families, the
    /// producing and reading families, the OpenRouter provider benchmark — is
    /// refused. The words after the verb are matched positionally, so `mahbot foo
    /// debug` and `mahbot config set` are refusals too, and the comparison is
    /// case-sensitive on every platform (the binary's command table is too, so
    /// `mahbot DEBUG` names no entry point rather than querying). The path-spelled
    /// row is the spelling this shell's own grep rewrite carries, so it must keep working.
    #[cfg(unix)]
    #[test]
    fn product_binary_runs_only_its_read_only_forms() {
        let cases = [
            ("mahbot", false),
            ("mahbot paused", false),
            ("mahbot chrome status", false),
            ("mahbot config add-user --name bob", false),
            ("mahbot workspace pause", false),
            // The one-way send is refused with the changing families: it hands
            // work to the agents its dispatch tool reaches.
            ("mahbot send --message 'go do it'", false),
            (
                "mahbot send --addressee manager --place proj --message hi",
                false,
            ),
            ("mahbot bench-openrouter", false),
            // The speech command is refused with the rest: `speak` writes a file at
            // a path the caller names, and the whole family stays out of this mode.
            ("mahbot audio speak --text hi --output /tmp/x.wav", false),
            // The document/picture/video families are refused with them:
            // they run the assistant's own tools, making files with the owner's
            // account and putting them where the caller names.
            (
                "mahbot document create --format pdf --output-dir /tmp",
                false,
            ),
            ("mahbot document render --path /tmp/x.svg", false),
            // The reader is refused for its own reason: it reaches any path and any
            // address with the owner's own authority, so a read-only shell must not
            // be a way around a role's read restrictions.
            ("mahbot read --path /tmp/x.txt", false),
            // `ask` is refused for its own reason: it buys a model request.
            ("mahbot ask --turn user:hi", false),
            ("mahbot image gen --prompt a cat", false),
            ("mahbot video gen --prompt a cat", false),
            (
                "mahbot video gen --prompt restyle it --video-url /tmp/x.mp4",
                false,
            ),
            ("mahbot DEBUG", false), // no entry point by that word, not `debug`
            ("mahbot foo debug", false), // the verb's own next word is the one read
            ("mahbot -V", true),
            ("mahbot --help", true),
            ("mahbot debug", true),
            ("mahbot debug --db core \"SELECT 1\"", true),
            ("mahbot trace --tail 20", true),
            ("mahbot __grep-engine '{\"x\":1}'", true),
            ("mahbot __env-dump", true),
            (
                "'/opt/mahbot dir/bin/mahbot' __grep-engine '{\"x\":1}'",
                true,
            ),
        ];

        run_cases(&cases);
    }

    /// `ask` is refused for its own reason — it spends money and reaches the network — and its
    /// help is still the product's own free text.
    #[cfg(unix)]
    #[test]
    fn the_ask_command_is_refused_for_spending_money() {
        let ctx = test_ctx();
        let reason = check_command("mahbot ask --turn user:hi", &ctx)
            .expect_err("a model request is not read-only");
        assert!(
            reason.contains("spends money and reaches the network"),
            "{reason}"
        );
        assert!(reason.contains("`mahbot ask`"), "{reason}");
        ok("mahbot ask -h");
    }

    /// A variable bound earlier in the invocation to a literal can stand in as
    /// the command word (`BIN=git; "$BIN" status`); the resolved value flows
    /// through the full gate exactly as if the command word were written
    /// literally. Variable forms reach the guard at two sites — the verb
    /// resolution (site 1, plain `"$BIN" ...`) and the stripped first-command
    /// word (site 2, `env HOME=/tmp/x "$BIN" ...`). Substitution-derived,
    /// unbound, loop-variable, and whitespace/glob-bearing bindings all stay fail-closed.
    #[test]
    fn variable_command_word_bindings() {
        let cases = [
            ("BIN=cargo; \"$BIN\" --list", true),
            ("BIN=git; \"$BIN\" status", true),
            ("BIN=git; \"${BIN}\" status", true), // braced form
            ("BIN=git; ${BIN} status", true),     // unquoted form
            ("BIN=/bin/echo; \"$BIN\" hi", true),
            ("BIN=cargo; env HOME=/tmp/x \"$BIN\" --version", true), // site 2
            // export binds too
            ("export BIN=git; \"$BIN\" status", true),
            ("BIN=git; \"$BIN\" -C /tmp/repo status", true),
            ("BIN=rm; \"$BIN\" -rf /tmp/x", true),
            ("\"$BIN\" --list", false),                     // unbound
            ("BIN=$(which cargo); \"$BIN\" --list", false), // substitution-derived
            // A transitive binding is not a literal the guard runs: `Y="$X"` is as known as
            // `$X` where a path is judged, but a command word must be one the command wrote
            // out.
            ("X=rm; Y=\"$X\"; \"$Y\" --version", false),
            ("BIN=rm; \"$BIN\" -rf /__mahbot_readonly_test_ws__", false), // resolved mutator, non-temp
            ("BIN=touch; \"$BIN\" /__mahbot_readonly_test_ws__/x", false), // resolved scratch mutator
            ("BIN=git; \"$BIN\" -c diff.external=/bin/echo status", false), // resolved git still gated
            // site-2 (prefix-wrapped) stays gated too — the segment is rebuilt
            // so the git/mutator dispatcher sees the literal command name.
            ("BIN=git; env HOME=/tmp/x \"$BIN\" status", true),
            ("BIN=git; env HOME=/tmp/x \"$BIN\" commit -m x", false), // git mutation via env-wrapped var
            ("BIN=rm; env HOME=/tmp/x \"$BIN\" -rf /tmp/x", true),    // site-2 temp rm
            (
                "BIN=rm; env HOME=/tmp/x \"$BIN\" -rf /__mahbot_readonly_test_ws__",
                false,
            ),
            ("for f in a b; do \"$f\"; done", false), // loop vars are not bound
            // single quotes are literal text, so `'$BIN'` is not a variable
            // reference and stays rejected fail-closed — including when a word
            // spelled `$BIN` follows it: the raw spelling is the resolution
            // source, so a look-alike argument cannot be resolved by mistake
            ("BIN=git; '$BIN' status", false),
            ("BIN=git; '$BIN' $BIN status", false),
        ];

        run_cases(&cases);
    }

    #[test]
    #[expect(clippy::too_many_lines)] // data-driven test battery
    fn test_extract_git_subcommand() {
        struct Case {
            name: &'static str,
            input: &'static str,
            expected: &'static str,
        }

        let cases = [
            Case {
                name: "basic",
                input: "git status",
                expected: "status",
            },
            Case {
                name: "with global flag",
                input: "git -C /repo diff",
                expected: "diff",
            },
            Case {
                name: "with config",
                input: "git -c user.name=me log",
                expected: "log",
            },
            Case {
                name: "with git dir",
                input: "git --git-dir /repo status",
                expected: "status",
            },
            Case {
                name: "env assignment",
                input: "GIT_DIR=/tmp git status",
                expected: "status",
            },
            Case {
                name: "no git",
                input: "ls -la",
                expected: "",
            },
            Case {
                name: "git only",
                input: "git",
                expected: "",
            },
            Case {
                name: "full subcommand",
                input: "git branch -d feature",
                expected: "branch -d feature",
            },
            Case {
                name: "with double dash",
                input: "git -- diff",
                expected: "diff",
            },
            Case {
                name: "stash list",
                input: "git stash list",
                expected: "stash list",
            },
            Case {
                name: "stderr capture suffix skipped",
                input: "git --version 2>&1",
                expected: "",
            },
            Case {
                name: "stderr capture after subcommand",
                input: "git status 2>&1",
                expected: "status 2>&1",
            },
            Case {
                name: "multiple env",
                input: "CC=gcc CXX=g++ git status",
                expected: "status",
            },
            Case {
                name: "multiple flags",
                input: "git -C /repo --git-dir /other status",
                expected: "status",
            },
            Case {
                name: "with sudo skipped",
                input: "sudo git status",
                expected: "status",
            },
            Case {
                name: "absolute path",
                input: "/usr/bin/git status",
                expected: "status",
            },
            Case {
                name: "absolute path with global flag",
                input: "/opt/homebrew/bin/git -C /repo diff",
                expected: "diff",
            },
            Case {
                name: "prefixed absolute path",
                input: "sudo /usr/bin/git push",
                expected: "push",
            },
            Case {
                name: "relative path",
                input: "./git log",
                expected: "log",
            },
            Case {
                name: "quoted git",
                input: "'git' branch -d feature",
                expected: "branch -d feature",
            },
            Case {
                name: "quotes in final path component",
                input: "/usr/bin/'git' status",
                expected: "status",
            },
            Case {
                name: "prefixed quotes in final path component",
                input: "sudo /usr/bin/'git' push",
                expected: "push",
            },
            Case {
                name: "with env skipped",
                input: "env git status",
                expected: "status",
            },
            Case {
                name: "env and sudo",
                input: "GIT_DIR=/tmp sudo git status",
                expected: "status",
            },
            Case {
                name: "sudo push",
                input: "sudo git push",
                expected: "push",
            },
            Case {
                name: "flag with multiple args",
                input: "git branch --merged master",
                expected: "branch --merged master",
            },
        ];

        for case in &cases {
            assert_eq!(
                extract_git_subcommand(case.input),
                case.expected,
                "case: {}",
                case.name
            );
        }
    }

    #[test]
    #[expect(clippy::too_many_lines)] // data-driven test battery
    fn temp_scratch_tests() {
        let cases = [
            (
                "cat > /tmp/test_match.rs << 'EOF'\nfn test() { match x { \"a\" => 1, _ => 0 } }\nEOF",
                true,
            ),
            ("echo hello > /private/tmp/mahbot_test_out.txt", true),
            ("tee /tmp/scratch.log", true),
            ("touch /tmp/scratch.txt", true),
            ("mkdir -p /tmp/scratch_dir", true),
            ("tee output.log", false),
            ("rm /tmp/scratch.txt", true),
            ("cp /tmp/a /tmp/b", true),
            ("mv /tmp/a /tmp/b", true),
            ("cp /tmp/a /etc/passwd", false),
            ("mv /tmp/a /etc/passwd", false),
            ("rm /etc/passwd", false),
            ("rmdir /tmp/scratch_dir", true),
            ("gzip /tmp/file.txt", true),
            ("gunzip /tmp/file.txt.gz", true),
            ("bzip2 /tmp/file.txt", true),
            ("xz /tmp/file.txt", true),
            ("zstd /tmp/file.txt", true),
            ("zip /tmp/out.zip /tmp/file1 /tmp/file2", true),
            // cp: only the DESTINATION must be under temp (sources are
            // read-only — copying from anywhere into temp is allowed;
            // copying into the workspace stays blocked).
            ("cp /etc/passwd /tmp/out", true), // source outside temp, dest temp
            ("curl -o /tmp/file URL", true),
            ("curl --output /tmp/file URL", true),
            ("curl -o /etc/passwd URL", false),
            ("curl --output /etc/passwd URL", false),
            ("curl -O URL", false),
            ("curl --remote-name URL", false),
            ("curl -o /tmp/file -O URL", false), // -O always blocks
            ("wget -O /tmp/file URL", true),
            ("wget --output-document /tmp/file URL", true),
            ("wget -O /etc/passwd URL", false),
            ("wget --output-document /etc/passwd URL", false),
            ("wget -P /tmp/dir URL", true),
            ("wget --directory-prefix /tmp/dir URL", true),
            ("wget -P /etc/dir URL", false),
            ("wget URL", false),
            ("sed -i 's/a/b/' /tmp/file", true),
            ("sed -i.bak 's/a/b/' /tmp/file", true),
            ("sed -i 's/a/b/' /tmp/file1 /tmp/file2", true),
            ("sed -i 's/a/b/' /etc/passwd", false),
            ("sed -i 's/a/b/' /tmp/file /etc/passwd", false), // mixed
            ("sed -i '' /tmp/file", true),                    // empty backup ext
            // sed -i with -e flag
            ("sed -i -e 's/a/b/' /tmp/file", true),
            ("sed -i -e 's/a/b/' /etc/passwd", false),
            // A separate non-empty suffix reads as the script under GNU sed, so the
            // words after it could be file operands there — refused because the two
            // readings disagree and one of them is outside temp.
            ("sed -i .bak 's/a/b/' /tmp/file", false),
            ("sed -i .bak 's/a/b/' /etc/passwd", false),
            ("sed -ix 's/a/b/' /tmp/file", true),
            ("sed -ix 's/a/b/' /etc/passwd", false),
            ("sed -nix 's/a/b/' /etc/passwd", false),
            ("sed -I 's/a/b/' /tmp/file", true),
            ("sed -I 's/a/b/' /etc/passwd", false),
            ("sed -nIx 's/a/b/' /etc/passwd", false),
            ("sed --in-place 's/a/b/' /tmp/file", true),
            ("sed --in-place=bak 's/a/b/' /tmp/file", true),
            ("sed --in-place 's/a/b/' /etc/passwd", false),
            ("sed --in-place=bak 's/a/b/' /etc/passwd", false),
            ("sed --i 's/a/b/' /etc/passwd", false),
            ("sed '-i' 's/a/b/' /tmp/file", true),
            ("sed '-i' 's/a/b/' /etc/passwd", false),
            ("sed '-i'x 's/a/b/' /tmp/file", true), // concatenates to -ix
            ("sed '-i'x 's/a/b/' /etc/passwd", false),
            ("sed '-nix' 's/a/b/' /etc/passwd", false),
            ("sed --'in-place' 's/a/b/' /tmp/file", true), // → --in-place
            ("sed --'in-place' 's/a/b/' /etc/passwd", false),
            ("sed \\-ix 's/a/b/' /tmp/file", true),
            ("sed \\-ix 's/a/b/' /etc/passwd", false),
            ("sed \\--in-place 's/a/b/' /etc/passwd", false),
            ("sed $'-ix' 's/a/b/' /etc/passwd", false),
            ("sed $'\\x2di' 's/a/b/' /tmp/file", true), // → -i; temp still allowed
            ("sed $'\\x2di' 's/a/b/' /etc/passwd", false),
            ("sed $'\\055i' 's/a/b/' /etc/passwd", false), // octal escape
            ("sed $'\\x2dix' 's/a/b/' /etc/passwd", false), // → -ix
            ("sed $'\\u002di' 's/a/b/' /etc/passwd", false), // any escape → unprovable
            ("sed $'\\\\x2di' 's/a/b/' /etc/passwd", false), // literal backslash → over-rejected
            ("sed $\"\\x2di\" 's/a/b/' /etc/passwd", false), // locale quoting → over-rejected
            // $'...' operands with escapes count as operands (may be a path)
            ("sed -i 's/a/b/' $'\\x2fetc\\x2fpasswd' /tmp/file", false),
            ("sed -e's/x/i/' file", true), // an attached `-e` script, not an in-place flag
            ("sed -- -info.txt", false),   // operand literally named like a -i flag
            // Quote-wrapped operands (normalized for the absolute check)
            ("sed -i 's/a/b/' '/tmp/file'", true),
            ("sed -i 's/a/b/' '/etc/passwd' /tmp/file", false), // mixed
            ("dd if=/dev/zero of=/tmp/out bs=1024 count=1", true),
            ("dd of=/tmp/out", true),
            ("dd if=/dev/zero of=/etc/passwd bs=1024 count=1", false),
            ("dd of=/etc/passwd", false),
            ("base64 -d -o /tmp/out input.txt", true),
            ("base64 -d --output /tmp/out input.txt", true),
            ("base64 -d -o /etc/passwd input.txt", false),
            ("base64 -d --output /etc/passwd input.txt", false),
            ("base64 -d input.txt", true),
            ("base64 -o /tmp/out input.txt", true),
            // Multiple path arguments (security bypass).
            ("tee /tmp/scratch.log /tmp/out.txt", true),
            ("touch /tmp/a.txt /tmp/b.txt", true),
            ("tee /tmp/scratch.log /etc/passwd", false),
            ("touch /tmp/scratch.txt /etc/cron.d/evil", false),
            ("mkdir -p /tmp/dir /etc/cron.d", false),
            ("tee /tmp/scratch.log /etc/passwd > /dev/null", false),
            ("tee /tmp/scratch.log /tmp/out.txt > /dev/null", true),
            ("tee /tmp/scratch.log /etc/passwd 2>/dev/null", false),
            ("tee /tmp/scratch.log /tmp/out.txt 2>&1", true),
            ("tee /tmp/scratch.log << 'EOF'\nbody\nEOF", true),
            (
                "tee /tmp/scratch.log /tmp/out.txt << 'EOF'\nbody\nEOF",
                true,
            ),
            ("tee /tmp/scratch.log 1>/dev/null", true),
            ("tee /tmp/scratch.log &>/dev/null", true),
            ("tee /tmp/scratch.log &>>/dev/null", true),
            ("tee /tmp/scratch.log 1> /dev/null", true),
            ("tee /tmp/scratch.log 3> /dev/null", true),
            ("tee /tmp/scratch.log 3< /dev/null", true),
            ("tee /tmp/scratch.log 3<< 'EOF'\nbody\nEOF", true),
            ("tee /tmp/scratch.log 10> /dev/null", true),
            ("tee /tmp/scratch.log &> /dev/null", true),
            ("tee /tmp/scratch.log &>> /dev/null", true),
        ];

        run_cases(&cases);
    }

    /// Tests that ALL entries in [`TEMP_MUTATORS`] are allowed with temp paths
    /// and rejected with non-temp paths, preventing coverage drift.
    #[test]
    fn all_temp_mutators_allowed_with_temp_paths() {
        for &cmd in TEMP_MUTATORS {
            let args = match cmd {
                "cp" | "mv" => "/tmp/a /tmp/b",
                "zip" => "/tmp/out.zip /tmp/file1",
                _ => "/tmp/scratch.txt",
            };
            ok(&format!("{cmd} {args}"));
        }
    }

    /// Tests that ALL entries in [`TEMP_MUTATORS`] are rejected when used
    /// with a non-temp absolute path, preventing accidental test drift.
    #[test]
    fn all_temp_mutators_rejected_with_non_temp() {
        for &cmd in TEMP_MUTATORS {
            assert_rejected(&format!("{cmd} /etc/blocked_test"));
        }
    }

    /// Renders every [`MUTATOR_CHECKS`] rejection template so malformed
    /// `{verb}` placeholders fail in CI instead of at runtime, and sanity-
    /// checks the static git always-mutate rows.
    #[test]
    fn mutator_table_rows_render() {
        for check in MUTATOR_CHECKS {
            for &verb in check.verbs {
                let rendered = check.rejection.replace("{verb}", verb);
                assert!(
                    !rendered.contains('{'),
                    "unsubstituted placeholder in rejection: {rendered}"
                );
                assert!(
                    rendered.contains(verb),
                    "verb missing from rendered rejection: {rendered}"
                );
            }
        }
        for &(_, why, suggestion) in GIT_ALWAYS_MUTATE {
            assert!(!why.is_empty() && !suggestion.is_empty());
        }
        // `mktemp` reads no shell variable, so its hints must not offer the `%TMP%` spelling
        // as an alternative the place model would resolve.
        let mktemp_row = MUTATOR_CHECKS
            .iter()
            .find(|check| check.verbs.contains(&"mktemp"))
            .expect("mktemp row");
        let (education, fallback) = mktemp_row.suggestions;
        for platform in [ShellPlatform::Unix, ShellPlatform::Windows] {
            for hint in [education(platform), fallback(platform)] {
                assert!(
                    !hint.contains("or `%TMP%`"),
                    "mktemp hint offers an unexpanded spelling: {hint}"
                );
            }
        }
    }

    /// Every fixed heredoc pattern AND its mutating sibling (guard contract,
    /// phase 1.1).
    #[test]
    fn heredoc_acceptance() {
        let cases = [
            // Write command immediately after the terminator must NOT escape
            // scanning (live bypass: leaked_guard_test.txt).
            ("cat <<EOF\nbody\nEOF\ntouch workspace_file", false),
            ("cat <<EOF\nbody\nEOF\ntouch /tmp/scratch_file", true),
            // Write on the delimiter line must be scanned (live bypass).
            ("cat <<EOF > workspace_file", false),
            ("cat <<EOF > /tmp/out", false), // unterminated heredoc — parser error, fail-closed
            // Heredoc body containing mutator-shaped text is literal — allowed.
            ("cat <<EOF\nrm -rf /tmp\nEOF", true),
            ("cat <<EOF\ncat > workspace_file\nEOF", true),
            (
                "cat <<EOF1 <<EOF2 > /tmp/out\nbody1 > x\nEOF1\nbody2 > y\nEOF2",
                false, // multiple heredocs per line — parser error, fail-closed
            ),
            ("cat <<-EOF\n\tbody\n\tEOF", true),
            // <<- strips ALL leading tabs (bash semantics): a 2+-tab-indented
            // terminator still terminates, so a write on the line after it
            // must be scanned (QA round: the matcher stripped only one tab,
            // swallowing the write as body text).
            ("cat <<-EOF\n\tbody\n\t\tEOF", true),
            ("cat <<-EOF\n\tbody\n\t\tEOF\ntouch workspace_file", false),
            ("cat <<-EOF\n\tbody\n\t\t\tEOF\ntouch workspace_file", false),
            ("cat <<-EOF\n\tbody\n\t\tEOF\ntouch /tmp/scratch_file", true),
            ("cat <<EOF\r\nbody\r\nEOF\r\ntouch workspace_file", false),
            ("cat <<EOF\r\nbody\r\nEOF", true),
            ("cat <<EOF\nbody\nEOF", true),
            ("cat <<'EOF'\nbody\nEOF", true),
            // Heredoc with workspace write after, chained with && on the
            // line after the terminator.
            ("cat <<EOF\nbody\nEOF\n&& touch workspace_file", false),
            // Double-quoted `$()` in an unquoted heredoc body still expands
            // in bash (quote chars are literal in heredoc bodies) — blocked.
            ("cat <<EOF\n\"$(touch workspace_file)\"\nEOF", false),
            // Multi-tab <<- terminator with a substitution body and a write
            // after the terminator — all caught.
            (
                "cat <<-EOF\n\t$(touch workspace_file)\n\t\tEOF\ntouch /tmp/ok",
                false,
            ),
            // A command on the terminator line itself is NOT a terminator in
            // bash (unterminated heredoc — nothing executes), so it must not
            // be treated as a command.
            ("cat <<EOF\nbody\nEOF && touch workspace_file", false), // parser terminates at EOF; the tail is over-rejected (bash treats it as body)
            // fd-prefixed heredoc body not scanned as command text.
            ("tee /tmp/x 3<< 'EOF'\nbody\nEOF", true),
            // Real bash executes `$(...)`/backticks inside UNQUOTED heredoc
            // bodies, so those spans must remain scanned.
            ("cat <<EOF\n$(touch workspace_file)\nEOF", false),
            ("cat <<EOF\n$(echo hi > workspace_file)\nEOF", false),
            ("cat <<EOF\n`touch workspace_file`\nEOF", false),
            ("cat <<EOF\n$(touch /tmp/x)\nEOF", true),
            ("cat <<EOF\n$(echo hi > /tmp/out)\nEOF", true),
            ("cat <<EOF\n$(echo $(touch workspace_file))\nEOF", false),
            // Escaped `\$(` in an unquoted body is literal in bash — the
            // minimal body scan over-rejects it (accepted parser-gap class).
            ("cat <<EOF\n\\$(touch workspace_file)\nEOF", false),
            ("cat <<'EOF'\n$(touch workspace_file)\nEOF", true),
            ("cat <<\"EOF\"\n$(touch workspace_file)\nEOF", true),
            ("cat <<EOF\ntouch workspace_file\nEOF", true),
            // Multiple heredocs: a body substitution in the first body is
            // still scanned.
            ("cat <<A <<B\n$(touch workspace_file)\nA\nB", false),
            // Body substitution followed by a workspace write after the
            // terminator — both caught.
            ("cat <<EOF\n$(echo hi)\nEOF\ntouch workspace_file", false),
            // Body substitution under a temp cd — allowed (state at the
            // heredoc's position in the chain applies).
            ("cd /tmp && cat <<EOF\n$(touch rel)\nEOF", true), // Dangling `<<` markers (no delimiter): bash errors on these and
            // executes nothing — fail-closed parse errors in the new walker.
            ("cat <<", false),
            ("cat << ", false),
            ("cat <<-", false),
            ("cat <<- ", false),
            ("3<< ", false),
            ("3<<-", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn substitution_acceptance() {
        let cases = [
            ("echo $(cat /etc/passwd 2>/dev/null)", true),
            ("echo `cat /etc/passwd 2>/dev/null`", false), // backticks — fail-closed (use $())
            // Write inside a substitution — blocked.
            ("echo $(touch workspace_file)", false),
            ("echo `touch workspace_file`", false),
            ("echo $(echo hi > /tmp/out)", true),
            ("echo $(echo hi > out.txt)", false),
            ("echo $(echo hi > /etc/passwd)", false),
            ("echo $(echo $(rm -rf /tmp/x))", true),
            ("echo $(echo $(touch ws_file))", false),
            ("echo $(rm -rf /tmp/scratch_dir)", true),
            // Substitution that writes to workspace via a temp-qualified var is
            // rejected because the relative target resolves to the workspace.
            ("echo $(tee /tmp/ok > ws_out)", false),
        ];

        run_cases(&cases);
    }

    /// bash executes `$(...)`/backticks inside double quotes
    /// (`echo "$(touch f)"` runs `touch f`), so writes hidden in
    /// double-quoted substitutions must be rejected (QA round: the guard
    /// previously skipped all double-quoted content, leaving this spelling
    /// of the phase-1.3 bypass open). Literal quoted text (no substitution)
    /// and escaped/single-quoted `$(` stay allowed.
    #[test]
    fn double_quoted_substitution_acceptance() {
        let cases = [
            ("echo \"$(touch workspace_file)\"", false),
            ("echo \"$(echo hi > workspace_file)\"", false),
            ("echo \"`touch workspace_file`\"", false),
            ("echo \"$(rm -f workspace_file)\"", false),
            ("echo \"$(rm -f /tmp/scratch_file)\"", true),
            ("echo \"$(echo $(touch nested))\"", false),
            ("echo \"$(echo hi > $(echo workspace_file))\"", false),
            ("echo \"$(echo hi > /tmp/out)\"", true),
            ("echo \"$(touch /tmp/scratch)\"", true),
            ("echo \"$(echo hi)\"", true),
            ("echo \"$(ls 2>&1)\"", true),
            ("echo \"a > b\"", true),
            ("echo \"$(echo hi)\" > /tmp/out", true),
            ("echo \"$(echo hi)\" > workspace_file", false),
            ("echo \"abc\\$(touch workspace_file)\"", true),
            ("echo \"abc\\`touch workspace_file\\`\"", true),
            ("echo '$(touch workspace_file)'", true),
            ("echo \"`echo hi; echo hi2`\"", false), // backticks — fail-closed (use $())
            // Double-quoted substitution with an internal cd — state applies.
            ("echo \"$(cd /tmp; touch rel)\"", true),
            ("echo \"$(cd /etc; touch rel)\"", false),
            // Poisoned export in a prior segment applies to a double-quoted substitution.
            ("export TMPDIR=/etc\necho \"$(touch $TMPDIR/x)\"", false),
            (
                "export TMPDIR=/__mahbot_readonly_test_ws__\necho \"$(echo hi > $TMPDIR/out)\"",
                false,
            ),
            (
                "export TMPDIR=/etc\nexport TMPDIR=/tmp\necho \"$(touch $TMPDIR/x)\"",
                true,
            ),
            // Herestring content expands substitutions — a write in a
            // double-quoted herestring word must be caught.
            ("cat <<< \"$(touch workspace_file)\"", false),
            ("cat <<< \"$(echo hi)\"", true),
        ];

        run_cases(&cases);
    }

    /// Substitutions must be validated with the state at their segment's
    /// position — prior segments' `cd`/export bindings apply. Validating every
    /// substitution against the initial state would leave the poisoned-export
    /// bypass open and reject legit temp writes after a `cd`.
    #[test]
    fn substitution_state_acceptance() {
        let cases = [
            // Export-poisoning bypass: `export TMPDIR=/etc` in a prior segment
            // must poison expansions inside a later substitution (phase 1.3
            // "verifiably closed").
            ("export TMPDIR=/etc\necho $(touch $TMPDIR/x)", false),
            ("export TMPDIR=/etc\ncat $(echo hi > $TMPDIR/out)", false),
            (
                "export TMPDIR=/__mahbot_readonly_test_ws__\necho $(echo hi > $TMPDIR/out)",
                false,
            ),
            // Env-prefix binding in a prior segment poisons a later
            // substitution (env-prefix form).
            ("TMPDIR=/etc true\necho $(touch $TMPDIR/x)", false),
            (
                "export TMPDIR=/etc\nexport TMPDIR=/tmp\necho $(touch $TMPDIR/x)",
                true,
            ),
            // cd to temp + relative write inside a substitution — allowed
            // (false-positive fix: the upfront scan rejected this against the
            // workspace-root CWD).
            ("cd /tmp && echo $(touch rel)", true),
            ("cd /tmp && echo $(echo hi > out.txt)", true),
            // cd to a non-temp dir + relative write inside a substitution — blocked.
            ("cd /etc && echo $(touch rel)", false),
            // Substitution-internal `;` must not fragment the substitution:
            // a `cd` inside the subshell applies to the rest of the
            // substitution content.
            ("echo $(cd /tmp; touch rel)", true),
            ("echo $(cd /etc; touch rel)", false),
            // Export inside a substitution poisons only the substitution's
            // own environment (snapshot semantics), not the outer command.
            ("echo $(export TMPDIR=/etc; touch $TMPDIR/x)", false),
            (
                "echo $(export TMPDIR=/etc; echo hi)\ntouch $TMPDIR/outer",
                true,
            ),
            // Mutator inside a substitution after a temp cd stays blocked
            // when it targets the workspace (relative to the subshell CWD).
            ("cd /tmp && echo $(touch ws_file)", true),
            ("cd /tmp && echo $(touch rel) && touch ws_file", true),
            ("echo $(echo hi) && touch ws_file", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn redirect_delimiter_acceptance() {
        let cases = [
            ("echo $(cmd 2>/dev/null)", true),
            ("echo $(cmd 2>/dev/null) done", true),
            ("echo $(echo x > /etc/passwd)", false),
            ("echo $(echo x > /tmp/out)", true),
            ("echo $(echo x > out.txt)", false),
            ("echo $(cmd 2>/dev/null} done", false), // malformed substitution — parser error, fail-closed
        ];

        run_cases(&cases);
    }

    #[test]
    fn newline_separator_acceptance() {
        let cases = [
            ("touch /tmp/a\necho hi > /tmp/b\ncat /tmp/a", true),
            ("echo hi\ntouch workspace_file", false),
            ("touch workspace_file\necho hi", false),
            ("cat <<EOF\nrm -rf /tmp\nEOF\necho done", true),
            ("echo hello \\\nworld", true),
            ("touch /tmp/a \\\n/tmp/b", true),
            ("echo 'a\nb'", true),
        ];

        run_cases(&cases);
    }

    #[test]
    fn expansion_acceptance() {
        let cases = [
            ("touch $TMPDIR/out.txt", true),
            ("touch \"$TMPDIR/out.txt\"", true),
            ("touch ${TMPDIR}/out.txt", true),
            ("echo hi > $TMPDIR/out", true),
            ("echo hi > \"$TMPDIR/out\"", true),
            ("tee $TMPDIR/scratch.log", true),
            ("mkdir -p $TMPDIR/scratch_dir", true),
            ("rm $TMPDIR/scratch.txt", true),
            ("sed -i 's/a/b/' /tmp/file", true),
            ("dd of=$TMPDIR/out bs=1 count=1", true),
            ("curl -o $TMPDIR/file URL", true),
            ("touch $PWD/out.txt", false),
            ("echo hi > $PWD/out", false),
            ("touch $FOO/out.txt", false),
            ("touch $TMP/out.txt", false), // TMP unset in the session env
            // Tilde / $HOME — never under temp — blocked.
            ("touch ~/out.txt", false),
            ("touch $HOME/out.txt", false),
            ("touch '$TMPDIR/out.txt'", false),
            ("touch \"$TMPDIR/out.txt", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn export_poisoning_acceptance() {
        let cases = [
            ("export TMPDIR=/etc\necho hi > $TMPDIR/out", false),
            ("TMPDIR=/etc touch $TMPDIR/out", false),
            ("TMPDIR=/etc\ntouch $TMPDIR/out", false),
            (
                "export TMPDIR=/etc\nexport TMPDIR=/tmp\ntouch $TMPDIR/out",
                true,
            ),
            ("TMPDIR=/etc\nTMPDIR=/tmp touch $TMPDIR/out", true),
            ("export TMP=/tmp\ntouch $TMP/out", true),
            ("export\ntouch $TMPDIR/out", true),
            ("export TMP\ntouch $TMPDIR/out", true),
            ("export TMPDIR=\"/tmp\"\ntouch $TMPDIR/out", true),
        ];

        run_cases(&cases);
    }

    #[test]
    fn copy_move_acceptance() {
        let cases = [
            ("cp /etc/passwd /tmp/out", true),
            ("cp /tmp/a /tmp/b", true),
            ("cp -t /tmp/d s1 s2", true),
            ("cp --target-directory /tmp/d s1 s2", true),
            ("cp --target-directory=/tmp/d s1", true),
            ("cp /etc/passwd ws_file", false),
            ("cp /tmp/a /etc/passwd", false),
            ("cp -t /workspace/d s1", false),
            ("cp", false),
            // mv/rm: all args must be under temp (move from workspace to temp
            // deletes a source → blocked).
            ("mv /tmp/a /tmp/b", true),
            ("mv ws_file /tmp/out", false),
            ("rm /tmp/scratch.txt", true),
            ("rm ws_file", false),
        ];

        run_cases(&cases);
    }

    /// `cp`'s destination flag is recognised in every spelling, including the
    /// `--target-dir` abbreviation and an attached `-tDIR`.
    #[test]
    fn cp_target_directory_acceptance() {
        let cases = [
            ("cd /tmp && cp --target-dir=/etc/x src", false),
            ("cd /tmp && cp --target-dir=/tmp/d src", true),
            ("cd /tmp && cp --target-directory=/etc/x src", false),
            ("cd /tmp && cp -t/etc/x src", false),
            ("cd /tmp && cp -t/tmp/d src", true),
            ("cd /tmp && cp -t /etc/x src", false),
            ("cd /tmp && cp -t /tmp/d src", true),
            ("cd /tmp && cp --target=/etc/x src", false),
            ("cd /tmp && cp --target=/tmp/d src", true),
            ("cd /tmp && cp --target /etc/x src", false),
            ("cd /tmp && cp --target /tmp/d src", true),
            ("cd /tmp && cp --target-dir /etc/x src", false),
            // A short-option cluster carrying `t`: the letters before it are flags, while
            // `S`/`Z` take the rest of the word as their own value, which may be the `t`.
            ("cd /tmp && cp -vt /etc/x src", false),
            ("cd /tmp && cp -vt /tmp/d src", true),
            ("cd /tmp && cp -avt/tmp/d src", true),
            ("cd /tmp && cp -vt/etc/x src", false),
            ("cd /tmp && cp -St /etc/x src", true),
        ];

        run_cases(&cases);
    }

    #[test]
    fn cwd_tracking_acceptance() {
        let cases = [
            ("cd /tmp && touch f", true),
            ("cd /tmp && echo hi > out.txt", true),
            ("cd /tmp && tee scratch.log", true),
            ("cd /tmp && cd /etc && touch f", false),
            ("cd / && touch f", false),
            // Relative cd under a tracked temp cwd tracks iff the normalized
            // result stays under a temp root AND the directory exists or was
            // created by `mkdir` earlier in the chain (a nonexistent target
            // fails the `cd` at runtime, so tracking its deeper path would let
            // a `..` chained write escape the temp root).
            ("mkdir -p /tmp/src && cd /tmp && cd src && touch f", true),
            (
                "mkdir -p /tmp/a/b/c && cd /tmp && cd a/b/c && echo hi > out.txt",
                true,
            ),
            ("cd /tmp && cd .. && touch f", false),
            // A quoted empty word is not a move — every shell stays where it is — while an
            // unquoted empty expansion goes home.
            ("cd /tmp && cd \"\" && touch f", true),
            ("cd \"\" && touch f", false),
            ("X=; cd /tmp && cd \"$X\" && touch f", true),
            ("X=; cd $X && touch f", false),
            ("cd /tmp && cd ../etc && touch f", false),
            ("cd /tmp && cd ../../../etc && touch f", false),
            ("cd /tmp && cd /etc && cd src && touch f", false),
            // Nonexistent relative targets fail the `cd` at runtime — the
            // chained write lands one level shallower, where a `..` chain
            // escapes the temp root. Fail closed in every chaining spelling.
            ("cd /tmp && cd a/b/c && touch ../x", false),
            ("cd /tmp ; cd a/b/c ; touch ../x", false),
            ("cd /tmp\ncd a/b/c\ntouch ../x", false),
            (
                "mkdir -p /tmp/a/b/c && cd /tmp && cd a/b/c && touch ../x",
                true,
            ),
            ("cd .. && touch f", false),
            ("cd - && touch f", false),
            ("cd && touch f", false),
            // A directory change through a variable the product pins or the command
            // binds is as known as the path itself.
            ("cd $TMPDIR && touch f", true),
            ("cd \"$TMPDIR\" && touch f", true),
            ("cd ${TMPDIR:-/tmp} && touch f", true),
            ("cd ${UNBOUND_DIR:-/tmp} && touch f", false),
            // `:-` takes its default for an empty binding, and that default is judged by
            // its own text.
            ("X=; cd ${X:-/tmp} && touch f", true),
            ("X=; cd ${X:-/etc} && touch f", false),
            // A multi-field expansion is not one path: the folder becomes unknown.
            ("X=\"/tmp /etc\"; cd $X && touch f", false),
            ("T=$(mktemp -d) && cd \"$T\" && touch f", true),
            ("T=$(mktemp -d) && cd $T && touch f", true),
            ("T=$(mktemp -d) && cd ${T} && touch f", true),
            ("T=$(mktemp -d) && cd \"$T\" && touch ../x", true),
            // The created name reached through a trailing slash is the same directory.
            ("T=$(mktemp -d) && cd \"$T/\" && touch f", true),
            ("T=$(mktemp -d) && cd $T/ && touch f", true),
            ("T=$(mktemp -d) && cd \"$T/.\" && touch f", true),
            // Only whole `.` segments and slashes reach the created name: `"$T.."` is a
            // different file the call never made, so the `cd` fails and the folder is
            // unknown.
            ("T=$(mktemp -d) && cd \"$T..\" && touch f", false),
            ("T=$(mktemp -d) && cd \"$T.\" && touch f", false),
            ("T=$(mktemp -d) && cd \"$T/...\" && touch f", false),
            ("T=$(mktemp -d) && cd \"$T/../x\" && touch f", false),
            ("T=$(mktemp) && cd \"$T/\" && touch f", false), // a plain temp file is not a directory
            ("T=$(mktemp) && cd \"$T\" && touch f", false),  // a plain temp file is not a directory
            ("T=$(mktemp -d -p /tmp) && cd \"$T\" && touch f", true),
            // A template names its own directory, and `-p DIR` puts the name inside DIR.
            (
                "T=$(mktemp -d /tmp/tpl.XXXXXX) && cd \"$T\" && touch f",
                true,
            ),
            (
                "T=$(mktemp -d -p /tmp tpl.XXXXXX) && cd \"$T\" && touch f",
                true,
            ),
            // mktemp errors on a template without `XXXXXX` or a missing directory: the
            // variable binds empty and the write would escape.
            (
                "T=$(mktemp -d -p /tmp notatemplate) && cd \"$T\" && touch f",
                false,
            ),
            (
                "T=$(mktemp -d -p /tmp/nonexistent_x tpl.XXXXXX) && cd \"$T\" && touch f",
                false,
            ),
            (
                "mkdir -p /tmp/sub && T=$(mktemp -d -p /tmp/sub) && cd \"$T\" && touch ../x",
                true,
            ),
            ("T=$(mktemp -d -p /etc) && cd \"$T\" && touch f", false),
            ("D=/tmp && cd \"$D\" && touch f", true),
            ("D=sub && cd \"$D\" && touch f", false), // relative, not under temp
            ("cd ~ && touch f", false),
            ("cd /tmp && pushd /tmp && touch f", false),
            ("cd /tmp && popd && touch f", false),
            ("cd /nonexistent_dir_xyz_1059 && touch f", false),
            // cd to a nonexistent temp dir fails closed in every chaining
            // spelling: at runtime the cd fails and the write lands in the
            // real CWD (the workspace). The dir must exist at validation time
            // or have been created by `mkdir` earlier in the same chain.
            ("cd /tmp/nonexistent_x && touch f", false),
            ("cd /tmp/nonexistent_x ; touch f", false),
            ("cd /tmp/nonexistent_x\ntouch f", false),
            ("cd /tmp/nonexistent_x || touch f", false),
            ("mkdir -p /tmp/snap && cd /tmp/snap && touch f", true),
            ("mkdir -p /tmp/snap; cd /tmp/snap; touch f", true),
            ("mkdir -p /tmp/snap\ncd /tmp/snap\ntouch f", true),
            ("mkdir /tmp/snap; cd /tmp/snap; touch f", true),
            ("mkdir -p /tmp/a/b; cd /tmp/a; touch f", true),
            // Non-`-p` mkdir into a missing parent errors at runtime — the
            // target is not provably created, so the chained cd/write fails
            // closed in every spelling.
            (
                "mkdir /tmp/absent_parent_x/dir_y; cd /tmp/absent_parent_x/dir_y; touch f",
                false,
            ),
            (
                "mkdir /tmp/absent_parent_x/dir_y\ncd /tmp/absent_parent_x/dir_y\ntouch f",
                false,
            ),
            (
                "mkdir /tmp/absent_parent_x/dir_y || cd /tmp/absent_parent_x/dir_y || touch f",
                false,
            ),
            (
                "mkdir /tmp/absent_parent_x/dir_y; cd /tmp/absent_parent_x/dir_y; rm -rf x",
                false,
            ),
            (
                "mkdir /tmp/absent_parent_x/dir_y; cd /tmp/absent_parent_x/dir_y; tee out",
                false,
            ),
            // A non-`-p` target whose parent was created earlier in the chain
            // (transitively) is provable.
            (
                "mkdir -p /tmp/chain_a; mkdir /tmp/chain_a/chain_b; cd /tmp/chain_a/chain_b; touch f",
                true,
            ),
            // Relative cd targets are expanded before tracking: a target that
            // expands to a non-temp location fails closed.
            ("cd /tmp && cd $TMPDIR && touch f", true),
            ("cd /tmp && cd $HOME && touch f", false),
            ("cd /tmp && cd ~ && touch f", false),
            ("cd /tmp && cd - && touch f", false),
            ("cd /tmp && cd $OLDPWD && rm -rf x", false),
            ("cd /tmp && cd $OLDPWD && touch f", false),
            ("cd /tmp && cd $FOO && touch f", false),
            ("cd /tmp && touch $PWD/out", true),
            ("cd /tmp && touch $PWD/../../etc/passwd", false),
            // A nonexistent relative target must not be tracked: `$PWD` would then
            // resolve deeper than the real CWD (named so no stray dir occupies it).
            ("cd /tmp ; cd no_dir_1059 ; touch $PWD/../etc/passwd", false),
            (
                "mkdir -p /tmp/src && cd /tmp && cd src && touch $PWD/out",
                true,
            ),
            ("cd / && rm f", false),
            ("touch f", false),
            ("cd /tmp && touch *.log", false),
            ("cd /tmp && echo hi > ../etc/passwd", false),
            ("cp /tmp/a .", false),
            ("cd /tmp && cp /tmp/a .", true),
            ("cd /tmp && cd -P /tmp && touch f", true),
            ("cd /tmp && cd -L /tmp && echo hi > out.txt", true),
            ("cd /tmp && cd -L -- /tmp && touch f", true),
            ("mkdir -p /tmp/snap && cd -P /tmp/snap && touch f", true),
            ("cd /tmp && cd -P /tmp/nonexistent_x && touch f", false),
            // Prefixed cd forms (`command`/`builtin`/`time`/`eval`) run the cd
            // in the current shell — routed and tracked like a bare cd.
            ("cd /tmp && command cd /tmp && touch f", true),
            ("cd /tmp && builtin cd /tmp && touch f", true),
            (
                "mkdir -p /tmp/snap && cd /tmp && time cd /tmp/snap && touch f",
                true,
            ),
            ("cd /tmp && eval cd /tmp && echo hi > out.txt", true),
            ("cd /tmp && command cd -L -- /tmp && touch f", true),
            // Two bare `mktemp` calls share one anchor, so the binding the word names is
            // what decides whether the `cd` lands in a directory the command made.
            ("A=$(mktemp -d); B=$(mktemp); cd \"$B\"; touch f", false),
            ("A=$(mktemp); B=$(mktemp -d); cd \"$B\"; touch f", true),
            ("A=$(mktemp -d); B=$(mktemp); cd \"$A\"; touch f", true),
            // `-t` and the print-and-exit options are unmodelled, so the call binds nothing:
            // the variable stays empty and the `cd` does not move.
            ("T=$(mktemp -d -t x.XXXXXX); cd \"$T\" && touch f", false),
            ("T=$(mktemp -d -t); cd $T && touch f", false),
            (
                "T=$(mktemp -d --version); cd \"$T\" && echo hi > src/main.rs",
                false,
            ),
            ("T=$(mktemp -d -V); cd \"$T\" && touch f", false),
            // An absolute template with `-p` is rejected by GNU and joined by BSD: the call
            // may make no name, so the binding is unknown.
            (
                "T=$(mktemp -d -p /tmp /tmp/tpl.XXXXXX); cd \"$T\" && touch f",
                false,
            ),
            // A template ending in the random part both flavours read is made under `-p`'s
            // directory, which the guard resolves like any other word.
            (
                "T=$(mktemp -d -p /tmp x.XXXXXX); cd \"$T\" && touch f",
                true,
            ),
            (
                "T=$(mktemp -d -p \"$TMPDIR\" x.XXXXXX); cd \"$T\" && touch f",
                true,
            ),
            ("T=$(mktemp -d -p \"$TMPDIR\"); cd \"$T\" && touch f", true),
            // Two templates name two names, one of them where the command line does not
            // place it: the binding is unknown.
            (
                "T=$(mktemp -d /tmp/a.XXXXXX b.XXXXXX); cd \"$T\" && touch f",
                false,
            ),
            // A value that is a `mktemp` anchor outright keeps the provenance: the second
            // variable names the directory the same call made.
            ("T=$(mktemp -d); U=\"$T\"; cd \"$U\" && touch f", true),
            (
                "T=$(mktemp -d); U=\"$T\"; U2=\"$U\"; cd \"$U2\" && touch f",
                true,
            ),
        ];
        run_cases(&cases);

        // A template naming a component the filesystem cannot create makes the call fail and
        // bind nothing, so its anchor must not be trusted: the `cd` does not move and the
        // write would land in the workspace.
        let too_long = "a".repeat(256);
        assert_rejected(&format!(
            "T=$(mktemp -d /tmp/{too_long}.XXXXXX); cd \"$T\" && touch f"
        ));
    }

    /// The two `mktemp` flavours differ in where a bare call makes its name: BSD's uses the
    /// owner's per-user folder and ignores `TMPDIR`, GNU's reads the `TMPDIR` the command
    /// itself set. Both flavours are asserted, so the host decides nothing.
    #[test]
    fn mktemp_flavour_dependent_forms() {
        let bsd = [(
            "export TMPDIR=/__mahbot_readonly_test_ws__; T=$(mktemp -d); cd \"$T\" && touch f",
            true,
        )];
        run_cases_on(&test_ctx_mktemp(true), &bsd);
        let gnu = [
            (
                "export TMPDIR=/__mahbot_readonly_test_ws__; T=$(mktemp -d); cd \"$T\" && touch f",
                false,
            ),
            (
                "export TMPDIR=/tmp; T=$(mktemp -d); cd \"$T\" && touch f",
                true,
            ),
            // A `mktemp` name, or a file's name, is not a directory to make one in.
            ("T=$(mktemp -d); TMPDIR=\"$T\"; mktemp -d", false),
            ("T=$(mktemp); export TMPDIR=\"$T\"; mktemp -d", false),
        ];
        run_cases_on(&test_ctx_mktemp(false), &gnu);
    }

    /// The synthetic anchor is not on disk: only a word that came from the binding is the
    /// directory the call made, never a literal spelling of the anchor's text.
    #[test]
    fn temp_anchor_text_is_not_a_created_directory() {
        let anchor = temp_anchor_path(&crate::tools::path::normalize_path(
            &crate::temp::bare_mktemp_landing_root(),
        ));
        assert_rejected(&format!(
            "T=$(mktemp -d); cd \"{}\"; touch f",
            anchor.display()
        ));
    }

    /// A loop over temp paths is anchored at the directory its words name, so a `..` chain
    /// is judged at the depth the real path has.
    #[test]
    fn loop_temp_anchor_matches_the_word_depth() {
        let cases = [
            ("for f in /tmp/a; do touch \"$f/../x\"; done", true),
            ("for f in /tmp/a; do touch \"$f/../../x\"; done", false),
            // A glob-free word binds its own value, so a directory is judged as itself.
            ("for f in /tmp; do touch \"$f/x\"; done", true),
            ("for f in /tmp/; do touch \"$f/x\"; done", true),
            ("for f in /tmp; do touch \"$f/../x\"; done", false),
            ("for f in /var/tmp/a; do touch \"$f/../../x\"; done", false),
            ("for f in /tmp/*.db; do touch \"$f/../x\"; done", true),
            // A glob over a pinned temp variable is resolved before its directory is taken.
            ("for f in $TMPDIR/*.db; do touch \"$f/../x\"; done", true),
            (
                "for f in \"$TMPDIR\"/*.db; do touch \"$f/../x\"; done",
                true,
            ),
            ("for f in /var/tmp/*; do touch \"$f/../../x\"; done", false),
            // Two directories cannot share one anchor, so the words bind as literals.
            (
                "for f in /tmp/a /var/tmp/b; do touch \"$f/../x\"; done",
                true,
            ),
        ];
        run_cases(&cases);
    }

    /// An unquoted expansion is several argv words, so a mutator — like a `sed` operand —
    /// judges each field, with the literal text on either side of it kept.
    #[test]
    fn multi_field_mutator_operands_are_judged_field_by_field() {
        let cases = [
            ("cd /tmp && for f in a b; do touch $f; done", true),
            (
                "cd /tmp && for f in a /etc/passwd; do touch $f; done",
                false,
            ),
            ("cd /tmp && X=\"a b\"; touch $X", true),
            ("cd /tmp && X=\"a /etc/passwd\"; touch $X", false),
            ("cd /tmp && X=\"a b\"; echo hi > $X", true),
            ("cd /tmp && X=\"a /etc/passwd\"; echo hi > $X", false),
            ("cd /tmp && for f in a b; do touch \"$f\".log; done", true),
        ];
        run_cases(&cases);
    }

    /// A path is judged by what it names, not by where its quote sits: a partly
    /// quoted path resolves like the unquoted one, and one that climbs out of the
    /// temporary folder stays refused.
    #[test]
    fn partly_quoted_path_acceptance() {
        let cases = [
            ("echo hi > \"$TMPDIR\"/f", true),
            ("echo hi > \"$TMPDIR/f\"", true),
            ("cd /tmp && cp x \"$TMPDIR\"/", true),
            ("cd /tmp && touch \"$TMPDIR\"/f", true),
            // The quoted expansion must not hide a `..` escape.
            ("cd /tmp && echo hi > \"$TMPDIR\"/../../outside", false),
            ("cd /tmp && echo hi > \"$TMPDIR\"/../../outside/f", false),
            // A backslash-newline is a line continuation, not path text: the shell joins
            // the lines before the word is formed, so the climb is judged as written.
            ("touch \"/tmp/..\\\n/etc/passwd\"", false),
            ("touch \"/tmp/..\\\n\"/etc/passwd", false),
            ("cd /tmp && touch \"f\\\nile\"", true),
            ("touch \"/tmp\\\n/f\"", true),
            ("touch \"/tmp\"/f", true),
            ("touch \"/etc\"/passwd", false),
            // A single quote inside double quotes is ordinary text: the expansion after it
            // still expands, so its `..` is part of the judged path.
            (
                "mkdir \"/tmp/f'\"; X=/../../../__mahbot_readonly_test_ws__/x; echo hi > \"/tmp/f'$X\"",
                false,
            ),
            ("mkdir \"/tmp/f'\"; X=/x; echo hi > \"/tmp/f'$X\"", true),
        ];

        run_cases(&cases);
    }

    /// An in-place edit naming a relative file after a `cd` into the temporary folder:
    /// both sed readings must agree that every file they could write is inside.
    #[test]
    fn sed_inplace_relative_after_cd_acceptance() {
        let cases = [
            ("cd /tmp && sed -i '' 's/a/b/' f", true),
            ("cd /tmp && sed -i 's/a/b/' f", true),
            ("cd /tmp && sed -i.bak 's/a/b/' f", true),
            ("cd /tmp && sed -i '' -e 's/a/b/' f", true),
            ("cd /tmp && sed -i '' 's/a/b/' f1 f2", true),
            // Relative to the workspace, not to a temporary folder.
            ("sed -i '' 's/a/b/' f", false),
            ("cd /tmp && sed -i '' 's/a/b/' /etc/passwd", false),
            // A separate non-empty suffix reads as the script under GNU sed, so both
            // readings' operands are judged: inside the temporary folder they all stay
            // there, and relative to the workspace one of them is outside.
            ("cd /tmp && sed -i .bak 's/a/b/' f", true),
            ("sed -i .bak 's/a/b/' f", false),
            // A loop variable is one word per iteration: every iteration inside the
            // temporary folder writes nothing outside.
            ("cd /tmp && for f in a b; do sed -i 's/x/y/' $f; done", true),
            (
                "cd /tmp && for f in a /etc/passwd; do sed -i 's/x/y/' $f; done",
                false,
            ),
            // Whitespace an unquoted expansion contributes after the loop variable is a
            // field boundary: `$f$g` is `a` and `/etc/passwd`, not one path.
            (
                "cd /tmp && g=\" /etc/passwd\" && for f in a; do sed -i 's/x/y/' $f$g; done",
                false,
            ),
            (
                "cd /tmp && g=\" b\" && for f in a; do sed -i 's/x/y/' $f$g; done",
                true,
            ),
        ];

        run_cases(&cases);
    }

    /// A `sed` flag with its value attached does not consume the next word, so a file
    /// named there is judged rather than swallowed as the flag's value.
    #[test]
    fn sed_attached_flag_value_acceptance() {
        let cases = [
            ("sed -i -e's/a/b/' /etc/passwd /tmp/x", false),
            ("cd /tmp && sed -i -fscript.sed /etc/passwd f", false),
            // A script file is text the guard cannot read: the spelling is refused whether
            // or not its files are inside the temporary folder.
            ("cd /tmp && sed -i -fscript.sed f", false),
            // `-l80` supplies its own value; with no explicit script the next word is the
            // script, so only `/tmp/b` is a file.
            ("sed -i -l80 /etc/a /tmp/b", true),
            ("sed -i -e's/a/b/' -l80 /etc/a /tmp/b", false),
            ("sed -i -e's/a/b/' -le /etc/a /tmp/b", false),
            ("sed -i -e's/a/b/' /tmp/f", true),
            ("sed -i --expression='s/a/b/' /tmp/f", true),
            ("sed -i --expression 's/a/b/' /etc/passwd", false),
            // A long-option abbreviation is resolved against the whole table: `--exp` is
            // `--expression`, so the next word is its script, not the file.
            ("sed --exp 's/a/b/' -i /etc/passwd /tmp/x", false),
            ("sed -i --expr='s/a/b/' /tmp/f", true),
            ("sed -i --exp 's/a/b/' /tmp/f", true),
            // A script file supplied through a bound word is still a script file: the word
            // the command determines is `-f`, so the next word is the file, not a script.
            ("F=-f; sed \"$F\" /tmp/p", false),
            ("F=--file; sed -i \"$F\" /tmp/p /tmp/f", false),
            ("E=-e; sed -i \"$E\" 's/a/b/' /tmp/f", true),
        ];

        run_cases(&cases);
    }

    /// A print-mode `sed` operand the command itself determines cannot be the in-place
    /// flag; one whose value is unknown still could be.
    #[test]
    fn sed_print_mode_known_operand_acceptance() {
        let cases = [
            ("sed -n '1,120p' $TMPDIR/x", true),
            ("sed -n '1,120p' \"$TMPDIR/x\"", true),
            ("sed -n '1,5p' $TMPDIR/x", true),
            ("c=HEAD; sed -n '1,5p' $c", true),
            ("sed -n '1,5p' $c", false),
            ("for f in a b; do sed -n '1,5p' $f; done", true),
            ("for f in a -i; do sed -n '1,5p' $f; done", false),
            // A relative literal is a word the loop binds, never a temp anchor — even
            // when the tracked folder happens to be the temporary one.
            (
                "cd /tmp && for f in a -i; do sed -n '1,5p' $f /etc/passwd; done",
                false,
            ),
            // A literal that field-splits into an option is not a safe iteration either.
            ("for f in \"a -i\"; do sed -n '1,5p' $f; done", false),
            // A range computed by the same command from literals is known.
            ("for r in 1,5p 6,10p; do sed -n $r $TMPDIR/x; done", true),
            // A range produced by another command is not: its output can start with `-`.
            ("sed -n \"$(grep -n x f | cut -d: -f1),+40p\" f", false),
            ("sed -n \"$(grep -n x f),+40p\" f", false),
            // A glob can expand to several files, which grep then prefixes with a name.
            ("sed -n \"$(grep -n x *),+40p\" f", false),
            // `:-` takes its default for an empty binding, and that default could be `-i`;
            // `-` keeps the empty value, so the word contributes no flag.
            ("X=; sed ${X:--i} 's/a/b/' f", false),
            ("X=; sed ${X-foo} 's/a/b/' f", true),
        ];

        run_cases(&cases);
    }

    /// The `w`/`W`/`e` commands of a `sed` script write a file and run a command, so a
    /// spelling carrying them is not a read — and a script file is text the guard cannot
    /// read at all.
    #[test]
    fn sed_script_writing_or_executing_rejection() {
        let cases = [
            ("sed -n 'w /etc/passwd' f", false),
            ("sed -n '/x/w /etc/passwd' f", false),
            ("sed 's/a/b/w /etc/passwd' f", false),
            ("sed 's/a/b/we' f", false),
            ("sed '1e touch /etc/x' f", false),
            ("sed 's/a/b/e' f", false),
            ("sed -e 'w /etc/x' f", false),
            ("sed --expression='w /etc/x' f", false),
            ("sed -f script.sed f", false),
            // GNU getopt permutes, so a script-supplying flag after the first operand is
            // still an option — and the operands before it are files.
            ("sed p -e 'w /etc/x' f", false),
            ("sed p -f /tmp/s.sed f", false),
            ("sed 's/a/b/' -e 'w /etc/x' f", false),
            ("sed p -e 's/a/b/' f", true),
            // A script that only prints is not a write, whatever its text.
            ("sed -n '1,120p' f", true),
            ("sed -n '/new/p' f", true),
            ("sed 's/new/old/' f", true),
            ("sed -n 'y/w/W/' f", true),
            ("sed -n 'p;d' f", true),
            ("sed -n '1{h;x}' f", true),
            // A word in a suffix position is judged as the script only when it reads as
            // one: a backup suffix is arbitrary text.
            ("cd /tmp && sed -i .bak 's/a/b/' f", true),
            ("cd /tmp && sed -i '~' 's/a/b/' f", true),
            ("sed -i 'w /etc/passwd' f", false),
        ];

        run_cases(&cases);
        let err = check_command("sed -n 'w /etc/passwd' f", &test_ctx()).unwrap_err();
        assert!(
            err.contains("script that writes a file or runs a command"),
            "expected the script rule, got: {err}"
        );
    }

    /// The guard never panics and never builds unbounded work for one word, whatever text
    /// it is handed: every shape below is judged, and each bound — the candidate and field
    /// cap, the walk depth a tree and its `eval` bodies may reach — refuses instead of
    /// building or walking past it.
    #[test]
    fn pathological_input_is_judged_not_panicked() {
        let ctx = test_ctx();
        let deep =
            |open: &str, close: &str| format!("{}x{}", open.repeat(1000), close.repeat(1000));
        // Shapes no parser, word walker or script reader may trip over.
        for input in [
            "\\",
            "$",
            "\"",
            "'",
            "`",
            "$(",
            "${",
            "$'",
            "$\"",
            "\\\n",
            "touch \\",
            "touch \"\\",
            "cd ",
            "sed -i '",
            "sed -n 'w",
            "git log --",
            "tar -",
            "mktemp -",
            "mahbot ",
            "touch /tmp/\u{1F600}",
            "touch \"/tmp/файл\\\n/../x\"",
        ] {
            // The verdict is the guard's business; not crashing is the contract.
            let _ = check_command(input, &ctx);
        }
        for input in [
            // A two-field expansion repeated multiplies the candidates past the cap, and a
            // single word carrying many fields past the field cap.
            format!("for f in a b; do touch {}; done", "$f".repeat(64)),
            format!("X=\"a b\"; touch {}", "$X".repeat(4096)),
            // Every field is inside temp, so only the field cap refuses this one.
            format!("X=\"{}\"; touch $X", "/tmp/a ".repeat(70)),
            // Nested substitutions and an `eval` chain past the walk's budget.
            deep("$(echo ", ")"),
            format!("{}echo hi", "eval ".repeat(1000)),
        ] {
            assert!(check_command(&input, &ctx).is_err(), "not refused: {input}");
        }
        let err = check_command(&deep("( ", " )"), &ctx).expect_err("refused");
        assert!(err.contains("nests too deeply"), "{err}");
        // One budget bounds both nestings, so an `eval` chain spends it from inside the tree
        // that carries it: this tree and this chain each pass alone, and only their sum is
        // refused.
        let wrap = |evals: usize| {
            format!(
                "{}(eval '{}echo hi'){}",
                "( ".repeat(30),
                "eval ".repeat(evals),
                " )".repeat(30)
            )
        };
        let ctx = test_ctx();
        assert!(check_command(&wrap(10), &ctx).is_ok());
        // The service runs the guard on a 2 MiB tokio worker, so the bound has to hold there.
        std::thread::Builder::new()
            .stack_size(2 * 1024 * 1024)
            .spawn(move || {
                let err = check_command(&wrap(15), &ctx).expect_err("refused");
                assert!(err.contains("nests too deeply"), "{err}");
            })
            .expect("spawn")
            .join()
            .expect("a nested eval chain is refused, not walked");
    }

    /// A word is walked by characters, so text in any script cannot crash the judgement.
    #[test]
    fn non_ascii_words_are_judged_by_characters() {
        let cases = [
            ("touch '/tmp/файл'", true),
            ("cd '/tmp' && touch 'файл'", true),
            ("cd /tmp && touch 'файл'", true),
            ("sed -n '/## Итог/,/^$/p' f", true),
            ("sed -n 's/файл/x/p' f", true),
            ("rm '/etc/файл'", false),
        ];

        run_cases(&cases);
    }

    /// The null device and the standard streams are a place a command may OPEN for
    /// output — never a path it removes, renames or changes the mode of.
    #[test]
    fn write_device_acceptance() {
        let cases = [
            ("echo hi > /dev/null", true),
            ("echo hi > /dev/stdout", true),
            ("echo hi > /dev/stderr", true),
            ("cat f > /dev/fd/2", true),
            ("cat f > /dev/fd/1", true),
            // A higher descriptor is another fd, not an output stream — and standard
            // input is not one either: reopening it can reopen an ordinary file.
            ("cat f > /dev/fd/3", false),
            ("echo hi > /dev/stdin", false),
            ("echo hi > /dev/fd/0", false),
            ("tee /dev/null", true),
            ("tee /dev/stderr", true),
            ("dd if=x of=/dev/null", true),
            ("cp x /dev/null", true),
            ("curl -o /dev/null https://example.com", true),
            ("curl -o - https://example.com", true),
            ("curl --output /dev/stderr https://example.com", true),
            ("curl -o /dev/fd/2 https://example.com", true),
            ("wget -O /dev/null https://example.com", true),
            ("wget -O - https://example.com", true),
            // A word that expands to several fields is judged field by field, and a device
            // field is accepted like a temp one.
            ("X=\"/tmp/f /dev/null\"; tee $X", true),
            ("X=\"/tmp/f /dev/null\"; cp x $X", true),
            ("X=\"/tmp/f /etc/passwd\"; tee $X", false),
            // `zip` keeps the temp rule whatever its archive is opened on.
            ("zip /dev/null f", false),
            ("zip /etc/out.zip f", false),
            ("curl -o /dev/tty https://example.com", false),
            ("rm /dev/null", false),
            ("mv x /dev/null", false),
            ("touch /dev/null", false),
            ("mkdir /dev/null", false),
            ("chmod 777 /dev/null", false),
            ("sed -i 's/a/b/' /dev/null", false),
        ];

        run_cases(&cases);
    }

    /// The owner's own per-user temp folder is a temp root of the guard — resolved at need,
    /// the same answer the reading tool uses — while another user's folder of that shape is
    /// not one. The seam keeps the case off the host it runs on.
    #[test]
    fn owner_per_user_temp_folder_is_a_temp_root() {
        let dir = tempfile::tempdir().expect("temp dir");
        let owner = dir.path().join("T");
        std::fs::create_dir_all(&owner).expect("owner temp dir");
        let _held = crate::temp::hold_owner_temp_dir_for_test(&owner);
        // The folder is the guard's own root, which the surrounding temp dir would hide if
        // only the under-check were asserted.
        assert!(
            crate::tools::path::allowed_temp_roots().contains(&owner),
            "the owner's per-user temp folder is a temp root of its own"
        );
        // Another user's per-user folder has the same shape and is not the owner's.
        let ctx = CheckContext::for_platform(
            Path::new("/__mahbot_readonly_test_ws__"),
            ShellPlatform::Unix,
        );
        assert!(
            check_command("touch /var/folders/zz/zzz/T/f", &ctx).is_err(),
            "another user's per-user folder is not a temp root"
        );
    }

    /// A command whose output flags override one another is judged by the one that takes
    /// effect — but a spelling that names both standard output and a file is judged by
    /// the file.
    #[test]
    fn output_flag_override_acceptance() {
        let cases = [
            ("wget -O /tmp/a https://example.com", true),
            ("wget -O /etc/a -O /tmp/b https://example.com", true),
            ("wget -O /tmp/a -O /etc/b https://example.com", false),
            ("wget -O /etc/a -O - https://example.com", false),
            ("wget -O - -O /tmp/b https://example.com", true),
        ];

        run_cases(&cases);
    }

    /// A long output option is resolved against the whole set, so an abbreviation of
    /// `--output-dir` is not read as the value-less `--output`; a log file is a place a
    /// command opens for output too.
    #[test]
    fn output_flag_abbreviation_acceptance() {
        let cases = [
            (
                "cd /tmp && curl -o f --output-d /etc https://example.com",
                false,
            ),
            (
                "cd /tmp && curl -o f --output-d /tmp https://example.com",
                true,
            ),
            // `--output-dir` on its own places no file, so it writes nothing; with `-o` it
            // names where the file lands.
            ("curl --output-dir=/etc https://example.com", true),
            ("curl --output-dir=/tmp https://example.com", true),
            (
                "cd /tmp && curl -o f --output-dir=/etc https://example.com",
                false,
            ),
            ("curl --output=/etc/x https://example.com", false),
            ("curl --output=/tmp/x https://example.com", true),
            ("wget -O /tmp/a -o /etc/log https://example.com", false),
            ("wget -O /tmp/a -o /tmp/log https://example.com", true),
            // An attached short value is the flag's own, in a cluster too.
            ("wget -O /tmp/a -o/etc/log https://example.com", false),
            ("wget -O /tmp/a -qo/etc/log https://example.com", false),
            ("wget -O /tmp/a -o/tmp/log https://example.com", true),
            ("wget -O/tmp/a https://example.com", true),
            ("wget -O/tmp/a -O/etc/x https://example.com", false),
            // A long output option resolves by unique abbreviation, so a log flag cannot
            // hide behind one.
            (
                "wget --output-f=/etc/log -O /tmp/a https://example.com",
                false,
            ),
            (
                "wget --output-f=/tmp/log -O /tmp/a https://example.com",
                true,
            ),
            (
                "wget -O /tmp/a --append-o /etc/log https://example.com",
                false,
            ),
            (
                "wget -O /tmp/a --output-doc=/etc/x https://example.com",
                false,
            ),
            // `-P` only places the document, and `-O` names it outright: with `-O` the
            // prefix is inert.
            (
                "wget -O /tmp/a --directory-p=/etc https://example.com",
                true,
            ),
            ("wget --directory-p=/etc https://example.com", false),
            ("wget --directory-p=/tmp https://example.com", true),
            // `--output` is ambiguous between the document and the file: wget rejects it,
            // so the word is not read as either.
            ("wget -O /tmp/a --output https://example.com", true),
            // A write device is a place the output is opened under, so it writes nothing.
            (
                "cd /tmp && curl --output-dir=/dev/null -o f https://example.com",
                true,
            ),
            (
                "cd /tmp && curl --output-dir=/etc -o f https://example.com",
                false,
            ),
        ];

        run_cases(&cases);
    }

    /// A help or version request is answered by printing only for a verb the guard has no
    /// write rule for; a verb with a row is judged on its words, whatever the token.
    #[test]
    fn help_version_acceptance() {
        let cases = [
            // A verb the guard has no write rule for answers the request by printing, and the
            // request is its first argument, whatever follows it.
            ("ls --help", true),
            ("ls --help -a", true),
            ("git --version", true),
            ("cargo --version", true),
            // A help token further in the line may be an operand.
            ("curl -o --help URL", false),
            // A verb with a write rule gets no exemption: the guard cannot know what its
            // option letters mean on every platform, so `mv -h` (renames), `tar -h` (follows
            // a symlink), `unzip -V` (extracts) and the harmless `cp --help` are all judged
            // on their words.
            ("cp --help", false),
            ("mv -h /workspace/f /tmp/", false),
            ("tar -h", false),
            ("unzip -V archive.zip", false),
        ];

        run_cases(&cases);
    }

    /// The product's own read-only subcommands, each named in full in the dashed spelling
    /// its command line accepts.
    #[test]
    fn product_read_only_acceptance() {
        let cases = [
            ("mahbot config reference", true),
            ("mahbot config about", true),
            ("mahbot config list", true),
            ("mahbot config get chat_model", true),
            ("mahbot config list-users", true),
            ("mahbot config list-grants", true),
            ("mahbot config list-custom-roles", true),
            ("mahbot config profile", true),
            ("mahbot workspace reference", true),
            ("mahbot workspace board", true),
            ("mahbot workspace ticket --ticket-id w-1", true),
            ("mahbot workspace profile", true),
            ("mahbot workspace profile --workspace w-1", true),
            ("mahbot jobs status --id abc", true),
            ("mahbot jobs status --id abc --wait", true),
            ("mahbot jobs reference", true),
            ("mahbot jobs", false),
            ("mahbot jobs bogus", false),
            ("mahbot config set chat_model x", false),
            ("mahbot config list_users", false),
            ("mahbot config", false),
            ("mahbot workspace", false),
            // A help or version request the CLI answers by printing, whatever family.
            ("mahbot --help", true),
            ("mahbot -h", true),
            ("mahbot --version", true),
            ("mahbot config --help", true),
            ("mahbot config -h", true),
            ("mahbot workspace -h", true),
            ("mahbot config set -- --help", false),
            // A help token the preceding flag would swallow as its value is not a request.
            ("mahbot config set --help", true),
            ("mahbot workspace show -h", true),
            ("mahbot document create --title --help", false),
            ("mahbot config set --name --help", false),
        ];

        run_cases(&cases);
    }

    /// A read-only git command's variable operand is refused only when its value is
    /// unknown or could be an option; a value the command sets counts as known.
    #[test]
    fn git_variable_operand_acceptance() {
        let cases = [
            ("c=HEAD; git log $c", true),
            ("c=HEAD; git show $c:path", true),
            ("c=main; git diff $c -- .", true),
            ("for c in HEAD main; do git log $c; done", true),
            ("git log $c", false),
            ("git show $c:path", false),
            // A value that is harmless standing alone, but dash-leading once expanded.
            ("c=output=/etc/x; git log --$c", false),
            ("for c in --output=/etc/x; do git log $c; done", false),
            ("git log --output=/etc/x", false),
            // The literal prefix is part of the first field: `--$c` is `--output=/etc/x`.
            ("c=\"output=/etc/x \"; git diff --$c", false),
            ("for f in output=/etc/x; do git diff --$f; done", false),
            // So is the literal suffix: `$f--output=/etc/x` is a field of its own.
            ("f=\"a \"; git diff $f--output=/etc/x", false),
            // A quoted space is not a field boundary: `$f"b -c"` is `a` and `b -c`.
            ("f=\"a \"; git diff $f\"b -c\"", true),
            // The braced spelling is the same variable.
            ("c=HEAD; git log ${c}", true),
            ("git log ${c}", false),
            ("c=output=/etc/x; git log --${c}", false),
            // Whitespace an unquoted expansion contributes after the loop variable is a
            // field boundary: `$f$g` is `a` and `--output=/etc/x`.
            (
                "g=\" --output=/etc/x\"; for f in a; do git diff $f$g; done",
                false,
            ),
            ("g=\" b\"; for f in a; do git diff $f$g; done", true),
        ];

        run_cases(&cases);
    }

    /// The refusal says which rule it is about: a variable operand refused because it
    /// could be an option does not claim an output option is present.
    #[test]
    fn git_operand_refusal_names_its_own_rule() {
        let err = check_command("git log $c", &test_ctx()).unwrap_err();
        assert!(
            err.contains("could be an option"),
            "expected the operand rule, got: {err}"
        );
        assert!(
            !err.contains("`--output` is not allowed"),
            "the operand rule must not claim an output flag is present: {err}"
        );
    }

    /// A `sed` refusal because an operand could expand to `-i` must not claim the flag is
    /// present.
    #[test]
    fn sed_operand_refusal_names_its_own_rule() {
        let err = check_command("sed -n $x /etc/passwd", &test_ctx()).unwrap_err();
        assert!(
            err.contains("an operand could expand to an in-place flag"),
            "expected the operand rule, got: {err}"
        );
        assert!(
            !err.contains("it carried an in-place flag"),
            "the operand rule must not claim an in-place flag is present: {err}"
        );
        let err = check_command("sed --bogus 's/a/b/' /etc/passwd", &test_ctx()).unwrap_err();
        assert!(
            err.contains("an option it cannot resolve"),
            "expected the option rule, got: {err}"
        );
        let err = check_command("sed -i 's/a/b/' /etc/passwd", &test_ctx()).unwrap_err();
        assert!(
            err.contains("it carried an in-place flag"),
            "expected the flag rule, got: {err}"
        );
    }

    #[test]
    fn cd_flag_forms_fail_closed() {
        let cases = [
            // Option flags were parsed as the cd target (tracking `/tmp/-P`
            // etc.) while the runtime cd lands in /etc, $HOME, or $OLDPWD —
            // the chained write escapes every temp root.
            ("cd /tmp && cd -P /etc && touch f", false),
            ("cd /tmp && cd -L /etc && rm -rf x", false),
            ("cd /tmp && cd -PL /etc && touch f", false),
            ("cd /tmp && cd -P && touch f", false),
            ("cd /tmp && cd -L && touch f", false),
            ("cd /tmp && cd -PL && touch f", false),
            ("cd /tmp && cd -- $HOME && touch f", false),
            ("cd /tmp && cd -- - && touch f", false),
            ("cd /tmp && cd -- - && rm -rf x", false),
            ("cd /tmp && cd -P - && touch f", false),
            // Invalid options error at runtime (the cd never happens), so
            // tracking them would approve a write that lands in the real CWD.
            ("cd /tmp && cd -e /tmp && touch f", false),
            ("cd /tmp && cd -eP /tmp && touch f", false),
            ("cd /tmp && cd -Pe /tmp && touch f", false),
            ("cd /tmp && cd -@ /tmp && touch f", false),
            ("cd /tmp && cd -x /tmp && touch f", false),
            ("cd /tmp && cd -P-L /tmp && touch f", false),
            // A bound value that begins with a dash is an option to `cd`, not a folder:
            // the real cd lands in the home folder whatever the folder is called.
            ("D=-P && cd \"$D\" && touch f", false),
            ("D=-P && cd $D && touch f", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn git_read_only_acceptance() {
        let cases = [
            ("git stash show", true),
            ("git stash show stash@{0}", true),
            ("git show-ref", true),
            ("git ls-remote", true),
            ("git submodule status", true),
            ("git submodule status --recursive", true),
            ("git submodule", true),
            ("git config user.name", true),
            ("git config --global user.name", true),
            ("git config --list", true),
            ("git config -l", true),
            ("git config --get user.name", true),
            ("git config --get-all core.pager", true),
            ("git config --name-only --get-regexp '^core\\.'", true),
            ("git rebase --show-current", true),
            ("git push --dry-run", false), // push is an unconditional reject
            ("git push -n", false),        // push is an unconditional reject
            ("git push -n origin main", false), // push is an unconditional reject
            ("git clean -n", false),       // clean is an unconditional reject
            ("git clean --dry-run", false), // clean is an unconditional reject
            ("git clean -ndx", false),     // clean is an unconditional reject
            ("git --version 2>&1", true),
            ("git status 2>&1", true),
            ("git diff --output-indicator-new=+", true),
            ("git diff --output-indicator-old=-", true),
            (
                "git diff --output-indicator-new=+ --output-indicator-old=-",
                true,
            ),
            ("git config user.name Egor", false),
            ("git config --global user.name Egor", false),
            ("git config --add core.pager less", false),
            ("git config --edit", false),
            ("git config --unset user.name", false),
            ("git rebase --continue", false),
            ("git rebase main", false),
            ("git rebase", false),
            ("git push origin main", false),
            ("git push", false),
            ("git push --dry-run -f", false),
            ("git push -fn", false),
            ("git clean -f", false),
            ("git clean -n -f", false),
            ("git clean -fd", false),
            ("git clean", false),
            ("git stash pop", false),
            ("git stash apply", false),
            ("git stash drop", false),
            ("git stash push", false),
            ("git stash", false),
            // Exact stash subcommand matching: a mutation whose message
            // contains a read-form word must stay blocked (QA round: the
            // substring check allowed `git stash push -m "stash show"`).
            ("git stash push -m \"stash show\"", false),
            ("git stash push -m \"stash list\"", false),
            ("git stash store 0123abcd \"stash show\"", false),
            ("git stash show --stat stash@{0}", true),
            ("git stash list --oneline", true),
            ("git stash show --output=/tmp/x", false),
            ("git stash list --output=/tmp/x", false),
            ("git submodule foreach", false),
            ("git submodule update", false),
            ("git submodule add https://example.com/repo.git", false),
        ];

        run_cases(&cases);
    }

    /// `git notes` reads by listing or showing; adding, editing or removing notes writes.
    #[test]
    fn git_notes_read_only_acceptance() {
        let cases = [
            ("git notes list", true),
            ("git notes show HEAD", true),
            ("git notes add -m x", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn cargo_read_only_acceptance() {
        let cases = [
            ("cargo +nightly build", true),
            ("cargo +stable check", true),
            ("cargo +nightly test", true),
            ("cargo +nightly clippy", true),
            ("cargo +nightly doc", true),
            ("cargo +nightly run", true),
            ("cargo +nightly fix", true),
            ("cargo +nightly update", true),
            ("cargo --version 2>&1", true),
            ("cargo build 2>&1", true),
            ("git --version 2>&1", true),
            ("cargo fix --help", true),
            ("cargo run --help", true),
            ("cargo run -h", true),
            ("cargo nextest --version", true),
            ("cargo --version", true),
            ("cargo build -V", true),
            // Previously cargo-specific rejections — now generic treatment.
            ("cargo update --dry-run", true),
            ("cargo update", true),
            ("cargo generate-lockfile", true),
            ("cargo fix", true),
            ("cargo run", true),
            ("cargo run -- --help", true),
            ("cargo clippy --fix", true),
            ("cargo clippy -- --fix", true),
            ("cargo fmt", true),
            ("cargo fmt --check", true),
            ("cargo fmt -- --check", true),
            ("cargo install foo", true),
            ("cargo run > out.txt", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn keep_blocked_battery() {
        let cases = [
            ("kill 1234", false),
            ("kill -9 1234", false),
            ("pkill -f mahbot", false),
            ("killall chrome", false),
            ("ln -s /tmp/a /tmp/b", false),
            ("ln /tmp/a /tmp/b", false),
            ("unzip archive.zip", false),
            ("unzip -o archive.zip -d /tmp/out", false),
            ("rm ~/.mahbot/db/board.db-wal", false),
            ("rm $HOME/.mahbot/db/board.db-wal", false),
            ("rm -rf target", false),
            ("git init", false),
            ("git init /tmp/x", false),
            ("git commit -m test", false),
            ("git reset --hard", false),
            ("sed -i 's/a/b/' file", false),
            ("awk -i inplace '{print $1}' file", false),
            ("dd if=/dev/zero of=file bs=1 count=1", false),
            ("curl -o out.txt URL", false),
            ("wget -O out.txt URL", false),
        ];

        run_cases(&cases);
    }

    /// The spelling allowances that once sat outside the temp rule are gone: a mutating verb
    /// is refused whatever its first word or output mode says, while the pre-existing forms
    /// (a temp path, a help or version request, tar list mode) stay allowed.
    #[test]
    fn out_of_scope_allowances_are_gone() {
        let cases = [
            ("brew list", false),
            ("brew info git", false),
            ("npm ls", false),
            ("pip show requests", false),
            ("kill -0 1234", false),
            ("kill -l", false),
            ("unzip -l a.zip", false),
            ("patch --dry-run < x.diff", false),
            ("rsync -a ws/f /tmp/d", false),
            ("chmod 755 /tmp/x", false),
            ("chown user /tmp/x", false),
            ("chgrp staff /tmp/x", false),
            ("chattr -i /tmp/x", false),
            ("chflags nouchg /tmp/x", false),
            ("chcon -t tmp_t /tmp/x", false),
            ("setfacl -m u:user:r /tmp/f", false),
            ("setfattr -n user.x -v y /tmp/f", false),
            ("xattr -w user.x y /tmp/f", false),
            ("tar -cf - .", false),
            ("tar -cf /dev/null .", false),
            ("gzip -c f", false),
            ("zstd -dc f", false),
            ("zip /dev/null f", false),
            ("make -n", false),
            // The forms that were allowed before the removed allowances still are.
            ("tar -tzf a.tar.gz", true),
            ("tar tzf f", true),
            ("gzip -c /tmp/f", true),
            ("zip /tmp/out.zip /tmp/f", true),
        ];

        run_cases(&cases);
    }

    /// `NAME=$(mktemp -d)` / backtick spellings bind a fresh name under a temp root
    /// with an unknown concrete value; writes via `$NAME` resolve under that root.
    /// A non-temp word resolves outside it, and an unknown binding fails closed.
    #[test]
    #[expect(clippy::too_many_lines)] // data-driven test battery
    fn temp_var_binding_acceptance() {
        let cases = [
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/f\"", true),
            // A dry run creates nothing, so the binding is unknown and the `cd` is untracked.
            ("T=$(mktemp -u -d); cd \"$T\" && touch f", false),
            ("T=$(mktemp --dry-run -d); cd \"$T\" && touch f", false),
            ("T=$(mktemp -d); cd \"$T\" && touch f", true),
            ("SNAP=$(mktemp -d)\necho hi > \"$SNAP/out\"", true),
            ("SNAP=$(mktemp -d)\ncp /etc/passwd \"$SNAP/out\"", true),
            ("SNAP=$(mktemp -d)\nmkdir -p \"$SNAP/a/b\"", true),
            ("SNAP=$(mktemp -d)\nrm -rf \"$SNAP\"", true),
            ("SNAP=$(mktemp -d)\nrm -rf \"$SNAP/\"", true),
            ("SNAP=`mktemp -d`\ntouch \"$SNAP/f\"", false), // backticks — fail-closed (use $())
            ("SNAP=\"$(mktemp -d)\"\ntouch \"$SNAP/f\"", true),
            ("export SNAP=$(mktemp -d)\ntouch \"$SNAP/f\"", true),
            ("echo $(SNAP=$(mktemp -d); touch \"$SNAP/f\")", true),
            ("SNAP=$(mktemp -d)\ntouch $SNAP/f", true),
            ("SNAP=$(mktemp -d)\ntouch ${SNAP}/f", true),
            ("SNAP=/tmp/snap\ntouch \"$SNAP/f\"", true),
            ("SNAP=$TMPDIR/snap\ntouch \"$SNAP/f\"", true),
            (
                "SNAP=/tmp/snap\ndir=$SNAP/.mahbot/db\nmkdir -p \"$dir\"",
                true,
            ),
            ("SNAP=/etc\ntouch \"$SNAP/f\"", false),
            (
                "SNAP=/__mahbot_readonly_test_ws__/snap\nmkdir -p \"$SNAP/db\"",
                false,
            ),
            ("SNAP=$FOO\ntouch \"$SNAP/f\"", false),
            ("SNAP=/etc\nSNAP=$(mktemp -d)\ntouch \"$SNAP/f\"", true),
            ("SNAP=$(mktemp -d)\nSNAP=/etc\ntouch \"$SNAP/f\"", false),
            (
                "SNAP=$(mktemp -d)\nSNAP=/tmp/other\ntouch \"$SNAP/f\"",
                true,
            ),
            ("SNAP=/tmp/snap touch $SNAP/f", true),
            ("SNAP=/etc touch $SNAP/f", false),
            ("touch $FOO/f", false),
            (
                "SNAP=$(mktemp -d /tmp/mahbot.XXXXXX)\ntouch \"$SNAP/f\"",
                true,
            ),
            // Positional templates that provably resolve under a temp root
            // bind — including the `-- <template>` form and variables
            // expanding to a temp path.
            (
                "SNAP=$(mktemp -d -- /tmp/mahbot.XXXXXX)\ntouch \"$SNAP/f\"",
                true,
            ),
            (
                "SNAP=$(mktemp -d \"$TMPDIR/mahbot.XXXXXX\")\ntouch \"$SNAP/f\"",
                true,
            ),
            // Absolute non-temp, $HOME, relative (shell-cwd) and workspace
            // templates fail closed — no temp-root binding, writes via the
            // variable reject.
            (
                "SNAP=$(mktemp -d /etc/mahbot.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            (
                "SNAP=$(mktemp -d /__mahbot_readonly_test_ws__/snap.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            (
                "SNAP=$(mktemp -d $HOME/snap.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            ("SNAP=$(mktemp -d snap.XXXXXX)\ntouch \"$SNAP/f\"", false),
            ("SNAP=$(mktemp -d ./snap.XXXXXX)\ntouch \"$SNAP/f\"", false),
            (
                "SNAP=$(mktemp -d -- /etc/mahbot.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            ("SNAP=$(mktemp -d -- snap.XXXXXX)\ntouch \"$SNAP/f\"", false),
            (
                "SNAP=$(mktemp -d -- $HOME/snap.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            // A second positional template makes mktemp error at runtime —
            // the variable would bind empty, so no temp anchor.
            (
                "SNAP=$(mktemp -d /tmp/a.XXXXXX /tmp/b.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            // A template without trailing X's makes mktemp error at runtime —
            // the variable would bind empty, so no temp anchor.
            ("SNAP=$(mktemp -d /tmp/foo)\ntouch \"$SNAP/f\"", false),
            ("SNAP=$(mktemp -d /tmp/foo.XX)\ntouch \"$SNAP/f\"", false),
            // mktemp -p to a provably existing temp dir binds; to a
            // non-temp dir does not. mktemp never creates the -p directory,
            // so a nonexistent one makes it error at runtime and bind the
            // variable empty — the chained write would land outside every
            // temp root (false temp anchor), so it fails closed.
            ("SNAP=$(mktemp -d -p /tmp)\ntouch \"$SNAP/f\"", true),
            ("SNAP=$(mktemp -d -p /etc)\ntouch \"$SNAP/f\"", false),
            (
                "SNAP=$(mktemp -d -p /tmp/nonexistent_x)\ntouch \"$SNAP/f\"",
                false,
            ),
            (
                "SNAP=$(mktemp -d -p /tmp/nonexistent_x) ; touch \"$SNAP/f\"",
                false,
            ),
            (
                "mkdir -p /tmp/snapdir; SNAP=$(mktemp -d -p /tmp/snapdir)\ntouch \"$SNAP/f\"",
                true,
            ),
            (
                "SNAP=$(mktemp -d --suffix=.foo /tmp/x.XXXXXX)\ntouch \"$SNAP/f\"",
                false,
            ),
            // The same fail-closed shapes must hold when the initial cwd is a
            // tracked temp dir: the raw `$(mktemp ...)` substitution string
            // must never resolve as a literal path against a tracked temp cwd
            // and bind as a temp value — at runtime mktemp errors, SNAP binds
            // empty, and the chained write lands outside every temp root.
            (
                "cd /tmp; SNAP=$(mktemp -d -p /tmp/nonexistent_x); touch $SNAP/f",
                false,
            ),
            (
                "cd /tmp\nSNAP=$(mktemp -d -p /tmp/nonexistent_x)\ntouch $SNAP/f",
                false,
            ),
            (
                "cd /tmp && SNAP=$(mktemp -d -p /tmp/nonexistent_x) && touch $SNAP/f",
                false,
            ),
            ("cd /tmp; SNAP=$(mktemp -d -p /etc); touch $SNAP/f", false),
            (
                "cd /tmp; SNAP=$(mktemp -d /etc/foo.XXXXXX); touch $SNAP/f",
                false,
            ),
            (
                "cd /tmp; SNAP=$(mktemp -d --suffix=.foo /tmp/x.XXXXXX); touch $SNAP/f",
                false,
            ),
            // Workspace-targeting chains through the unprovable substitution
            // stay blocked.
            (
                "cd /tmp; SNAP=$(mktemp -d -p /etc); rm -rf $SNAP/Users/egordezic/Desktop/mahbot",
                false,
            ),
            (
                "cd /tmp; SNAP=$(mktemp -d -p /etc); echo pwn > $SNAP/Users/egordezic/Desktop/mahbot/x",
                false,
            ),
            (
                "cd /tmp; SNAP=$(mktemp -d -p /etc); tee $SNAP/Users/egordezic/Desktop/mahbot/x",
                false,
            ),
            // A substitution used directly in a path argument is equally
            // unprovable: at runtime mktemp errors, the empty expansion makes
            // the write land at /f or the workspace path.
            ("cd /tmp; touch $(mktemp -d -p /etc)/f", false),
            ("cd /tmp; echo hi > $(mktemp -d -p /etc)/f", false),
            (
                "cd /tmp; rm -rf $(mktemp -d -p /etc)/Users/egordezic/Desktop/mahbot",
                false,
            ),
            ("cd /tmp; touch `mktemp -d -p /etc`/f", false),
            ("cd /tmp; SNAP=$(mktemp -d); touch $SNAP/f", true),
            ("cd /tmp; SNAP=$(mktemp -d -p /tmp); touch $SNAP/f", true),
            // A single-quoted `$(...)` is a literal, not a substitution: it
            // never binds a temp root. A substitution embedded in a larger
            // value is unprovable too — fail-closed.
            ("SNAP='$(mktemp -d)'\ntouch \"$SNAP/f\"", false),
            (
                "cd /tmp; SNAP=pre$(mktemp -d -p /etc); touch $SNAP/f",
                false,
            ),
            // Parameter expansions with modifiers (`${FOO:-../etc}`) are
            // unprovable: the default can carry `..` and escape the temp
            // root at runtime, so words containing them fail to resolve.
            ("cd /tmp; echo hi > /tmp/${FOO:-../etc}/f", false),
            ("echo hi > /tmp/${FOO:-../etc}/f", false),
            ("cd /tmp; touch /tmp/${FOO//x/../etc}/f", false),
            ("cd /tmp; echo hi > \"/tmp/${FOO:-../etc}/f\"", false),
        ];

        run_cases(&cases);
    }

    /// A quoted literal is one word, including through an indirect binding.
    #[test]
    fn quoted_literal_binding_acceptance() {
        let cases = [
            ("X=\"/tmp/a b\"; touch \"$X\"", true),
            ("X=\"/tmp/a b\"; F=\"$X\"; touch \"$F\"", true),
            ("X=/tmp/a; F=\"$X\"; touch \"$F\"", true),
            ("X=\"/etc/a b\"; F=\"$X\"; touch \"$F\"", false),
        ];

        run_cases(&cases);
    }

    /// Opaque suffixes (`$$`, `$RANDOM`) under a temp prefix resolve; without
    /// a temp anchor, or after an escape segment, they stay fail-closed. An
    /// arbitrary unbound variable is never treated as an opaque suffix —
    /// only the `$RANDOM` builtin is.
    #[test]
    fn opaque_suffix_acceptance() {
        let cases = [
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/$RANDOM/f\"", true),
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/$$/f\"", true),
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/$RANDOM\"", true),
            ("SNAP=$(mktemp -d)\necho hi > \"$SNAP/$RANDOM/out\"", true),
            ("touch \"/tmp/$RANDOM/f\"", true),
            ("touch \"$RANDOM/f\"", false),
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/$FOO/f\"", false),
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/$PATH/f\"", false),
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/$RANDOM/../f\"", false),
            (
                "SNAP=$(mktemp -d)\ntouch \"$SNAP/$RANDOM/../../etc/passwd\"",
                false,
            ),
            ("SNAP=$(mktemp -d)\ntouch \"$SNAP/../$RANDOM/f\"", true),
        ];

        run_cases(&cases);
    }

    /// The documented snapshot-query procedure (idiomatic and literal
    /// spellings) passes; workspace-targeting variants of the same shapes stay blocked.
    #[test]
    fn snapshot_query_procedure_acceptance() {
        let cases = [
            (
                "SNAP=$(mktemp -d)\nmkdir -p \"$SNAP/.mahbot/db\"\ncp ~/.mahbot/db/board.db \"$SNAP/.mahbot/db/\"\nHOME=\"$SNAP\" mahbot debug --db board \"SELECT 1\"\nrm -rf \"$SNAP\"",
                true,
            ),
            // Full for-loop spelling: copies every store file plus its `-wal`
            // sidecar (a snapshot must include uncheckpointed committed frames).
            (
                "SNAP=$(mktemp -d)\nmkdir -p \"$SNAP/.mahbot/db\"\nfor db in ~/.mahbot/db/*.db; do\ncp \"$db\" \"$SNAP/.mahbot/db/\"\ncp \"$db-wal\" \"$SNAP/.mahbot/db/\" 2>/dev/null || true\ndone\nHOME=\"$SNAP\" mahbot debug --db sessions \"SELECT COUNT(*) FROM messages\"\nrm -rf \"$SNAP\"",
                true,
            ),
            (
                "SNAP=/tmp/mahbot-snap\ndir=$SNAP/.mahbot/db\nmkdir -p \"$dir\"\ncp ~/.mahbot/db/board.db \"$dir/\"\nHOME=\"$SNAP\" mahbot debug --db board \"SELECT 1\"\nrm -rf \"$SNAP\"",
                true,
            ),
            (
                "SNAP=/__mahbot_readonly_test_ws__/snap\nmkdir -p \"$SNAP/.mahbot/db\"",
                false,
            ),
            (
                "SNAP=$(mktemp -d)\ncp ~/.mahbot/db/board.db /__mahbot_readonly_test_ws__/out",
                false,
            ),
            (
                "SNAP=$(mktemp -d)\nrm -rf /__mahbot_readonly_test_ws__",
                false,
            ),
        ];

        run_cases(&cases);
    }

    /// Denial messages teach the recognized spelling: a literal temp path or
    /// `NAME=$(mktemp -d)` for unresolvable variables.
    #[test]
    fn denial_message_education() {
        let ctx = test_ctx();
        let err = check_command("touch $FOO/out", &ctx).unwrap_err();
        assert!(
            err.contains("$(mktemp -d)"),
            "scratch-mutator denial should teach the variable spelling: {err}"
        );
        let err = check_command("rm $FOO/out", &ctx).unwrap_err();
        assert!(
            err.contains("$(mktemp -d)"),
            "temp-mutator denial should teach the variable spelling: {err}"
        );
        // A literal path refusal names the temp route as well, not only how to
        // inspect instead — on both mutator rows that hold a temp grant.
        let err = check_command("rm /__mahbot_readonly_test_ws__/x", &ctx).unwrap_err();
        assert!(
            err.contains("use a path under `/tmp`"),
            "temp-mutator denial should name the temp location: {err}"
        );
        let err = check_command("touch /__mahbot_readonly_test_ws__/x", &ctx).unwrap_err();
        assert!(
            err.contains("use a path under `/tmp`"),
            "scratch-mutator denial should name the temp location: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_fails_closed() {
        // A symlink inside a temp root pointing at an existing non-temp dir:
        // writes through it land outside every temp root. The target must
        // exist for canonicalize to resolve through it; `/etc` is a stable
        // non-temp anchor that does not depend on the test process cwd (the
        // checkout can itself live under a temp root in CI/dev setups).
        let target = std::path::PathBuf::from("/etc");
        let link = std::env::temp_dir().join(format!("mahbot_ro_probe_{}", std::process::id()));
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        let link_str = link.to_string_lossy().into_owned();
        let cases = [
            (format!("cd {link_str} && touch f"), false),
            (format!("cd {link_str} ; touch f"), false),
            (format!("touch {link_str}/f"), false),
            (format!("rm -rf {link_str}/x"), false),
            (format!("echo hi > {link_str}/out.txt"), false),
            (format!("tee {link_str}/x"), false),
            (format!("cp /tmp/a {link_str}/dest"), false),
        ];
        for (command, allowed) in &cases {
            if *allowed {
                ok(command);
            } else {
                assert_rejected(command);
            }
        }
        let _ = std::fs::remove_file(&link);
    }

    #[test]
    fn prefixed_cd_and_dotdot_escapes_fail_closed() {
        let cases = [
            // Prefixed cd forms (`command`/`builtin`/`time`/`eval`) run the cd
            // in the current shell; a non-temp target must reset fail-closed.
            ("cd /tmp && command cd /etc && touch f", false),
            ("cd /tmp && command cd -- /etc && touch f", false),
            ("cd /tmp && builtin cd $HOME && touch f", false),
            ("cd /tmp && builtin cd -P /etc && touch f", false),
            ("cd /tmp && time cd ~ && touch f", false),
            ("cd /tmp && eval cd \"$HOME\" && touch f", false),
            (
                "cd /tmp && command cd /__mahbot_readonly_test_ws__ && rm -rf x",
                false,
            ),
            (
                "cd /tmp && builtin cd /__mahbot_readonly_test_ws__ && touch f",
                false,
            ),
            (
                "mkdir -p /tmp/qa_b && cd /tmp/qa_a/../qa_b && touch ../x",
                false,
            ),
            (
                "mkdir -p /tmp/qa_b && cd /tmp && cd qa_a/../qa_b && touch ../x",
                false,
            ),
            (
                "mkdir -p /tmp/qa_b && cd /tmp && SNAP=$(mktemp -d -p qa_a/../qa_b) && touch $SNAP/f",
                false,
            ),
            (
                "mkdir -p /tmp/qa_b && cd /tmp && SNAP=$(mktemp -d qa_a/../qa_b.XXXXXX) && touch $SNAP/f",
                false,
            ),
            (
                "mkdir -p /tmp/qa_b && cd /tmp && cd -P qa_a/../qa_b && touch ../x",
                false,
            ),
            ("cd /tmp && command cd /tmp && touch f", true),
            ("cd /tmp && builtin cd -P /tmp && touch f", true),
            ("cd /tmp && command -p cd /tmp && touch f", true),
            ("cd /tmp && time -p cd /tmp && touch f", true),
            ("cd /tmp && command \"cd\" /tmp && touch f", true),
            ("cd /tmp && eval 'cd /tmp' && touch f", true),
            ("cd /tmp && eval \"cd /tmp\" && touch f", true),
            // Informational/invalid prefix options never execute the cd, so
            // they are not routed — tracking stays where the real CWD is.
            ("cd /tmp && command -v cd /tmp && touch f", true),
            ("cd /tmp && builtin -p cd /tmp && touch f", true),
        ];

        run_cases(&cases);
    }

    #[test]
    fn quoted_eval_and_brace_escapes_fail_closed() {
        let cases = [
            // Quoted eval bodies run in the current shell: a cd inside moves
            // the real CWD behind the guard — fail closed.
            ("cd /tmp && eval 'cd /etc' && touch f", false),
            ("cd /tmp && eval \"cd /etc\" && touch f", false),
            ("cd /tmp && eval \"cd $HOME\" && touch f", false),
            ("cd /tmp && command eval 'cd /etc' && touch f", false),
            ("cd /tmp && time eval 'cd /etc' && touch f", false),
            ("cd /tmp && builtin eval 'cd /etc' && touch f", false),
            ("cd /tmp && eval 'cd /etc' && rm -rf x", false),
            ("cd /tmp && eval 'cd /etc; echo hi' && touch f", false),
            ("cd /tmp && eval 'cd /tmp && cd /etc' && touch f", false),
            // A `;` inside the body is a real separator — the body validates
            // as a list: the cd tracks and the temp-scoped touch stays
            // allowed (matches bash — the outer `touch g` lands in /tmp).
            ("cd /tmp && eval 'cd /tmp; touch f' && touch g", true),
            // Quoted eval bodies WITHOUT a cd verb are validated as command
            // text (the body executes in the current shell — a mutator
            // inside rejects).
            ("eval 'echo hi'", true),
            ("eval 'ls'", true),
            ("eval \"echo hi\"", true),
            ("eval 'touch /tmp/x'", true),
            ("eval 'rm -rf /tmp/x'", true),
            ("eval 'touch f'", false),
            ("eval 'echo hi && touch f'", false),
            ("eval 'cd /tmp; rm -rf /tmp/x'", true),
            ("eval echo hi", true),
            ("eval touch /tmp/x", true),
            ("eval touch f", false),
            ("eval rm -rf /__mahbot_readonly_test_ws__", false),
            // Brace groups run in the current shell: a cd inside changes the
            // real CWD without tracking, and a mutator inside writes
            // unvalidated — both fail closed.
            ("cd /tmp && { cd /etc; } && touch f", false),
            ("cd /tmp && { cd /etc } && touch f", false),
            ("cd /tmp && { cd /etc;\n} && touch f", false),
            ("cd /tmp && { cd /etc; } && rm -rf x", false),
            ("{ touch f; }", false),
            ("cd /tmp && { cd /tmp; } && touch f", false),
        ];

        run_cases(&cases);
    }

    #[test]
    fn prefix_option_and_quoted_verb_fail_closed() {
        let cases = [
            // `command -p` / `time -p` execute the cd in the current shell —
            // a non-temp target must reset fail-closed.
            ("cd /tmp && command -p cd /etc && touch f", false),
            ("cd /tmp && command -p cd -P /etc && touch f", false),
            ("cd /tmp && time -p cd /etc && touch f", false),
            ("cd /tmp && time -p cd ~ && touch f", false),
            (
                "cd /tmp && command -p cd /__mahbot_readonly_test_ws__ && rm -rf x",
                false,
            ),
            ("cd /tmp && command \"cd\" /etc && touch f", false),
            ("cd /tmp && builtin 'cd' $HOME && touch f", false),
            ("cd /tmp && time \"cd\" /etc && touch f", false),
            ("cd /tmp && command 'pushd' /etc && touch f", false),
            ("\"cd\" /etc && touch f", false),
            (
                "cd /tmp && \"cd\" /__mahbot_readonly_test_ws__ && rm -rf x",
                false,
            ),
        ];

        run_cases(&cases);
    }

    /// Composed forwarding prefixes (`command builtin cd`, `time command cd`,
    /// `builtin -- command cd`, ...) execute the forwarded verb in the current
    /// shell — a cd hidden behind composed prefixes routes through cd tracking
    /// (fail-closed for non-temp targets) instead of falling through as an
    /// unmodeled non-mutator. Informational composed forms never execute.
    #[test]
    fn composed_forwarding_prefixes_fail_closed() {
        let cases = [
            ("cd /tmp && command builtin cd /etc && touch f", false),
            ("cd /tmp && command command cd /etc && touch f", false),
            ("cd /tmp && builtin command cd /etc && touch f", false),
            ("cd /tmp && command -p builtin cd /etc && touch f", false),
            ("cd /tmp && time command cd /etc && touch f", false),
            ("cd /tmp && time builtin cd /etc && touch f", false),
            ("cd /tmp && builtin -- command cd /etc && touch f", false),
            (
                "cd /tmp && command builtin command cd /etc && touch f",
                false,
            ),
            (
                "cd /tmp && command builtin cd /__mahbot_readonly_test_ws__ && rm -rf x",
                false,
            ),
            ("cd /tmp && command builtin cd /tmp && touch f", true),
            ("time command cd /tmp && touch f", true),
            ("cd /tmp && command -pp builtin cd /etc && touch f", false),
            ("cd /tmp && command -v builtin && touch f", true),
            ("cd /tmp && command builtin -v cd && touch f", true),
            ("cd /tmp && builtin command -v cd && touch f", true),
            ("cd /tmp && time command -v cd && touch f", true),
            // An env-assignment word after `command`/`builtin` is the COMMAND
            // name (`command FOO=bar cd /tmp` errors 127 — the cd never runs),
            // so tracking stays unchanged and a chained write fails closed.
            ("command FOO=bar cd /tmp; touch f", false),
            ("builtin FOO=bar cd /tmp; touch f", false),
            ("command -- FOO=bar cd /tmp; touch f", false),
            ("command -p FOO=bar cd /tmp; touch f", false),
            ("command -pp FOO=bar cd /tmp; touch f", false),
            ("command builtin FOO=bar cd /tmp; touch f", false),
            ("command -pp builtin FOO=bar cd /tmp; rm -rf x", false),
            ("command -p FOO=bar cd /tmp; rm -rf x", false),
            // `time` takes a full command list: the env assignment is valid
            // and the timed cd runs (tracked to the temp dir).
            ("time FOO=bar cd /tmp && touch f", true),
            ("time FOO=bar cd /etc && touch f", false),
            ("time -p FOO=bar cd /tmp && touch f", true),
        ];

        run_cases(&cases);
    }

    /// `time` is a forwarding prefix only as the UNQUOTED first word of a
    /// full segment, outside a `!`-negated list (bash 3.2 probe-verified):
    /// quoted `"time"`/`'time'`, an env assignment before it, a
    /// `command`/`builtin` before it, a nested `time time`, and `! time` all
    /// resolve to the external `time` command whose timed command runs in a
    /// child — the guard must not track a cwd the shell never reaches
    /// (fail-closed: a chained relative write against the workspace rejects).
    #[test]
    fn time_prefix_requires_head_position_and_unquoted() {
        let cases = [
            // Quoted `time` — P0 shape: the timed cd runs in a child, the
            // real CWD stays in the workspace, so a chained relative write
            // must reject against it.
            ("\"time\" cd /tmp && touch f", false),
            ("'time' cd /tmp && touch f", false),
            ("\"time\" cd /tmp; rm -rf x", false),
            // Bare quoted segment is allowed-but-untracked (nothing runs in
            // the workspace); P0 protection comes from the chained-write
            // rejection above.
            ("\"time\" cd /tmp", true),
            ("'time' cd /tmp", true),
            ("\"time\" cd /tmp && cd /tmp && touch f", true),
            // The shared-path quote-normalization still surfaces mutators
            // behind quoted `time` to the blocklist dispatch (external time
            // executes its command).
            ("\"time\" rm -rf /__mahbot_readonly_test_ws__", false),
            ("\"time\" git commit -m test", false),
            // The `cd /tmp && "time" cd /etc && touch f` shape flips from
            // REJECT to ALLOW: the first cd tracks /tmp, the quoted-time cd
            // runs in a child (no tracking change), and the write resolves
            // against the tracked /tmp — matching the real shell (the
            // pre-fix REJECT came from buggy /etc tracking).
            ("cd /tmp && \"time\" cd /etc && touch f", true),
            ("cd /tmp && 'time' cd /etc && touch f", true),
            ("command time cd /tmp && touch f", false),
            ("builtin time cd /tmp && touch f", false),
            ("command -- time cd /tmp && touch f", false),
            ("command time cd /etc && touch f", false),
            ("time time cd /tmp && touch f", false),
            ("command time export SNAP=/tmp; cd $SNAP; touch f", false),
            ("TMPDIR=/tmp time cd /tmp && touch f", false),
            ("TMPDIR=/tmp time cd /etc && touch f", false),
            ("TMPDIR=/tmp time export SNAP=/tmp; touch $SNAP/f", false),
            (
                "TMPDIR=/tmp time export SNAP=/tmp; cd $SNAP; touch f",
                false,
            ),
            // `!` negation demotes `time` (external) but not `cd` (current
            // shell — the pinned `! cd /tmp && touch f` ALLOW stays).
            ("! time cd /tmp; touch f", false),
            ("! time cd /tmp; rm -rf x", false),
            ("! time cd /tmp && touch f", false),
            ("! time cd /tmp | cat; touch f", false),
            ("! cd /tmp; touch f", true),
            ("! cd /tmp && touch f", true),
            // Unquoted head-of-list `time` keeps forwarding (current-shell
            // timed command — tracking unchanged).
            ("time cd /tmp && touch f", true),
            ("time cd /etc && touch f", false),
            ("time -p cd /tmp && touch f", true),
            ("time command cd /tmp && touch f", true),
            ("time builtin cd /tmp && touch f", true),
            ("time export SNAP=/tmp; touch $SNAP/f", true),
            (
                "time export SNAP=/tmp && cd /tmp && cd $SNAP && touch f",
                true,
            ),
            ("time FOO=bar cd /tmp && touch f", true),
            ("time -p FOO=bar cd /tmp && touch f", true),
            // Quoted `-p` after unquoted head-of-list `time` is the TIMED
            // COMMAND (`-p: command not found` — nothing executes, no
            // tracking), not the option: a chained write lands in the
            // workspace and must reject. Bare segment is allowed-but-
            // untracked (the command errors, the real CWD is untouched).
            ("time \"-p\" cd /tmp; touch f", false),
            ("time \"-p\" cd /tmp; rm -rf x", false),
            ("time '-p' cd /tmp; touch f", false),
            ("time \"-p\" cd /tmp && touch f", false),
            ("time \"-p\" cd /tmp || touch f", false),
            ("time \"-p\" cd /tmp", true),
            // `'time' '-p'`: quoted time resolves external (child process),
            // and the quoted option would be its timed command either way —
            // no tracking, chained write rejects.
            ("'time' '-p' cd /tmp; touch f", false),
            ("time -p \"-p\" cd /tmp; touch f", false),
            // Unquoted `-p` forwards a quoted timed command (`"cd"` is the
            // builtin — current shell, tracking unchanged).
            ("time -p \"cd\" /tmp && touch f", true),
        ];

        run_cases(&cases);
    }

    /// `time` is the EXTERNAL command at the first word of an
    /// if/elif/while/until condition or case-arm body (probe-verified on
    /// bash 3.2: the timed cd runs in a child, the parent CWD stays put) —
    /// the guard must not track a cwd the shell does not reach, so a write
    /// chained inside the condition rejects against the real CWD. A
    /// separator/newline before the first word returns `time` to the
    /// reserved word (`if \n time cd /tmp` tracks), and bodies keep it reserved.
    #[test]
    fn time_in_construct_conditions_is_external() {
        let cases = [
            // Condition-head / arm-head time: external — no tracking,
            // chained write rejects against the workspace.
            ("if time cd /tmp; touch f; then :; fi", false),
            ("if time cd /tmp && touch f; then :; fi", false),
            ("if time cd /tmp; rm -rf x; then :; fi", false),
            ("while time cd /tmp; touch f; do :; done", false),
            ("until time cd /tmp; touch f; do :; done", false),
            (
                "if false; then :; elif time cd /tmp; touch f; then :; fi",
                false,
            ),
            ("case x in x) time cd /tmp; touch f;; esac", false),
            ("if ! time cd /tmp; touch f; then :; fi", false),
            // A newline before the first word returns `time` to reserved:
            // tracked, chained temp write allowed.
            ("if\n time cd /tmp; touch f; then :; fi", true),
            // After a separator inside the condition / arm, `time` is
            // reserved again — the demotion covers the first unit only.
            ("if true && time cd /tmp && touch f; then :; fi", true),
            ("if cd /tmp && time cd /etc && touch f; then :; fi", false),
            ("case x in x) true && time cd /tmp && touch f;; esac", true),
            ("if true; then time cd /tmp; touch f; fi", true),
            ("if false; then :; else time cd /tmp; touch f; fi", true),
            ("while true; do time cd /tmp; touch f; break; done", true),
        ];

        run_cases(&cases);
    }

    /// Concatenated-quote / ANSI-C / escape / substitution-formed cd verbs
    /// reset (chained relative writes reject); the same verb forms for
    /// mutators reject outright. Each residual spelling gets its own case.
    #[test]
    fn unmodeled_verb_forms_fail_closed() {
        let cases = [
            ("cd /tmp && \"c\"d /etc && touch f", false),
            ("cd /tmp && \"c\"d /tmp && touch f", false),
            ("cd /tmp && c'd' /etc && touch f", false),
            ("cd /tmp && \"c\"'d' /etc && touch f", false),
            ("cd /tmp && $'cd' /etc && touch f", false),
            ("cd /tmp && $'cd' /tmp && touch f", false),
            ("cd /tmp && c\\144 /etc && touch f", false),
            ("cd /tmp && $(printf c)d /etc && touch f", false),
            ("cd /tmp && $(printf c)d /tmp && touch f", false),
            ("cd /tmp && \"p\"ushd /etc && touch f", false),
            ("\"r\"m -rf /__mahbot_readonly_test_ws__", false),
            ("\"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"c\"p /etc/passwd /__mahbot_readonly_test_ws__/out", false),
            ("\"g\"it commit -m x", false),
            ("\"m\"kdir /__mahbot_readonly_test_ws__/x", false),
            ("$'rm' -rf /__mahbot_readonly_test_ws__", false),
            ("r\\155 -rf /__mahbot_readonly_test_ws__", false),
            ("$(printf r)m -rf /__mahbot_readonly_test_ws__", false),
            ("eval '\"t\"ouch /__mahbot_readonly_test_ws__/x'", false),
            ("eval '\"c\"d /etc' && touch f", false),
            // Fully-quoted mutators execute the unquoted command — the
            // blocklist dispatch normalizes the verb.
            ("\"rm\" -rf /__mahbot_readonly_test_ws__", false),
            ("\"touch\" /__mahbot_readonly_test_ws__/x", false),
            ("\"cp\" /etc/passwd /__mahbot_readonly_test_ws__/out", false),
            ("\"mkdir\" /__mahbot_readonly_test_ws__/x", false),
            ("\"sed\" -i s/a/b/ /__mahbot_readonly_test_ws__/f", false),
            ("\"git\" commit -m x", false),
            ("\"git\" status", true),
            // Prefix-wrapped quoted mutators route through the same
            // normalization (sudo/env/nice/npx forward the command).
            ("sudo \"rm\" -rf /__mahbot_readonly_test_ws__", false),
            ("env \"touch\" /__mahbot_readonly_test_ws__/x", false),
            (
                "nice \"cp\" /etc/passwd /__mahbot_readonly_test_ws__/out",
                false,
            ),
            ("npx \"git\" push", false),
            // Fully-quoted PREFIXES are stripped before the blocklist dispatch
            // too — `"env"` forwards like `env`, so the quoted mutator verb
            // behind it must still be found (quote-level-deep variant).
            ("\"env\" \"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"exec\" \"r\"m -rf /__mahbot_readonly_test_ws__", false),
            ("\"npx\" \"g\"it push", false),
            ("\"env\" \"git\" push", false),
            ("\"nice\" \"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"nohup\" \"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"sudo\" \"rm\" -rf /__mahbot_readonly_test_ws__", false),
            ("\"env\" \"ls\" /tmp", true),
            ("\"env\" \"git\" status", true),
            // Brace-expansion verbs (`{touch,}` expands to `touch`) cannot be
            // normalized to a single word — unprovable, rejected.
            ("{touch,} f", false),
            ("{cp,} a b", false),
            ("{rm,} -rf /__mahbot_readonly_test_ws__", false),
            ("{touch,} /tmp/ok", false),
            ("cd /tmp && {touch,} f", false),
            ("{touch,} /tmp/x && echo hi", false),
            // Brace expansion in ARGUMENT position is not a verb — benign
            // commands with brace-expanded args stay allowed.
            ("echo {a,b}", true),
            ("ls {a,b}", true),
            ("\"ls\" -la /tmp", true),
            ("\"echo\" hi", true),
            ("sudo \"ls\" /tmp", true),
            ("\"c\"at /etc/passwd", false),
            ("cd /tmp && command \"cd\" /tmp && touch f", true),
            ("\"cd\" /tmp && touch f", true),
        ];

        run_cases(&cases);
    }

    /// `--` after a forwarding prefix executes the command in the current
    /// shell; a non-temp target must reset fail-closed. Informational/invalid
    /// prefix options never execute the command — tracking stays unchanged.
    #[test]
    fn prefix_dashdash_and_informational_options() {
        let cases = [
            ("cd /tmp && command -- cd /etc && touch f", false),
            ("cd /tmp && builtin -- cd /etc && touch f", false),
            ("cd /tmp && command -p -- cd /etc && touch f", false),
            ("cd /tmp && command -- 'cd' /etc && touch f", false),
            ("cd /tmp && command -- pushd /etc && touch f", false),
            ("cd /tmp && command -- cd /tmp && touch f", true),
            ("cd /tmp && builtin -- cd -P /tmp && touch f", true),
            ("cd /tmp && command -p -- cd /tmp && touch f", true),
            ("cd /tmp && command -p -p cd /etc && touch f", false),
            ("cd /tmp && command -p -p cd /tmp && touch f", true),
            // Combined short flags forward like repeated -p (`-pp` executes);
            // a -v/-V anywhere in the combination is informational.
            ("cd /tmp && command -pp cd /etc && touch f", false),
            ("cd /tmp && command -pp cd /tmp && touch f", true),
            ("cd /tmp && command -ppp cd /tmp && touch f", true),
            ("command -pp rm -rf /__mahbot_readonly_test_ws__", false),
            ("cd /tmp && command -pp -v cd /etc && touch f", true),
            // Informational options never execute the command: tracking stays
            // where the real CWD is (a chained temp write stays allowed).
            ("cd /tmp && command -v cd /tmp && touch f", true),
            ("cd /tmp && command -V cd && touch f", true),
            ("cd /tmp && command -p -v cd /etc && touch f", true),
            ("cd /tmp && command -pv cd /etc && touch f", true),
            ("cd /tmp && command -x cd /etc && touch f", true),
            ("cd /tmp && builtin -p cd /tmp && touch f", true),
            // time consumes at most one -p: the second becomes the timed
            // command (`-p: command not found`), so cd never runs — tracking
            // unchanged. A chained relative write is validated against the
            // real (unchanged) CWD and must reject when that is the workspace.
            ("time -p -p cd /tmp && touch f", false),
            ("cd /tmp && time -p -p cd /etc && touch f", true),
            ("cd /tmp && time -p -p cd /tmp && touch f", true),
            ("cd /tmp && time -- cd /etc && touch f", true),
            ("cd /tmp && time -v cd /etc && touch f", true),
            ("cd /tmp && time -p cd /etc && touch f", false),
        ];

        run_cases(&cases);
    }

    /// `cd` in a pipeline member or after a single `&` runs in a subshell or
    /// child — the parent CWD does not change, and the state before the
    /// boundary continues after it.
    #[test]
    fn pipeline_and_background_cd_fail_closed() {
        let cases = [
            ("cd /tmp | true && touch f", false),
            ("cd /tmp | cat && touch f", false),
            ("cd /tmp | true\n touch f", false),
            ("cd /tmp && ls | grep x && touch f", true),
            ("cd /tmp && cd /etc | true && touch f", true),
            // Constructs as pipeline members run in subshells — their state
            // never leaks into the parent chain.
            ("ls | { SNAP=/tmp/x; } && touch $SNAP/f", false),
            ("ls | { cd /etc; } && touch f", false),
            ("ls | ( SNAP=/tmp/x ) && touch $SNAP/f", false),
            ("ls | if true; then SNAP=/tmp/x; fi && touch $SNAP/f", false),
            // A brace cd in a pipeline is contained (subshell) — the parent
            // cwd stays /tmp for the chained write.
            ("cd /tmp && ls | { cd /tmp; } && touch f", true),
            ("cd /tmp & touch f", false),
            ("cd /tmp & rm -rf x", false),
            ("cd /tmp & touch /tmp/x", true),
            ("cd /tmp && touch a & touch f", false),
            ("cd /tmp & echo done", true),
            ("cd /tmp && touch f", true),
            ("echo hi 2>&1", true),
            ("echo hi &> /tmp/out", true),
            ("echo hi >& /tmp/out", true),
            ("echo hi <&1", true),
            ("cat /tmp/x >& /tmp/out", true),
            // An ESCAPED `\>`/`\<` at segment end is a literal argument, not a
            // redirect operator — the following `&`/`|` IS a separator, so the
            // trailing command is validated independently (fail-closed).
            ("echo a\\> & touch f", false),
            ("echo a\\< & touch f", false),
            ("echo a\\> & touch /tmp/ok", true),
            ("echo a\\> | rm -rf /__mahbot_readonly_test_ws__", false),
            ("echo a\\> | grep x && touch /tmp/ok", true),
            ("echo a\\> 2>&1 & touch f", false),
            // A QUOTED `>`/`<` is a literal argument — the trailing quote keeps
            // the `&`/`|` a separator, so the trailing command is validated
            // independently (fail-closed).
            ("echo \">\" & touch f", false),
            ("echo '>' & touch f", false),
            ("echo \">\" | rm -rf /__mahbot_readonly_test_ws__", false),
            ("echo '<' | rm -rf /__mahbot_readonly_test_ws__", false),
            ("echo \"a>b\" & touch f", false),
            ("echo hi \"2>&1\" & touch f", false),
            ("echo x > \"/tmp/out\" & touch f", false),
            ("echo \"a\" > /tmp/out & touch f", false),
            ("echo hi >| /tmp/out", true),
            // `||` is an OR-list, not a pipeline: the left side runs in the
            // current shell and the right side only on failure. State threads
            // like `&&` — a cd on the left tracks (baseline behavior).
            ("cd /tmp || touch f", true),
            ("cd /tmp || rm -rf x", true),
            ("cd /tmp || true && touch f", true),
            ("cd /etc || true && touch f", false),
            ("false || rm -rf /__mahbot_readonly_test_ws__", false),
            ("false || touch /__mahbot_readonly_test_ws__/x", false),
            ("cd /tmp && (cd /etc || true) && touch f", true),
            ("cd /tmp/nonexistent_x || touch f", false),
        ];

        run_cases(&cases);
    }

    /// Explicit PWD assignment must not be masked by tracked-cwd resolution.
    #[test]
    fn explicit_pwd_assignment_fails_closed() {
        let cases = [
            ("export PWD=/etc && touch $PWD/f", false),
            ("PWD=/etc touch $PWD/f", false),
            ("cd /tmp && export PWD=/etc && touch $PWD/f", false),
            ("cd /tmp && PWD=/etc touch $PWD/f", false),
            ("cd /tmp && export PWD=/etc && touch /tmp/ok", true),
            ("cd /tmp && PWD=/tmp && touch $PWD/f", true),
            ("touch $PWD/f", false),
            ("cd /tmp && touch $PWD/out", true),
        ];

        run_cases(&cases);
    }

    /// The brace-group eval shape (`{ eval 'cd /etc'; }`) runs the eval body
    /// in the current shell — chained relative writes fail closed.
    #[test]
    fn brace_eval_body_fails_closed() {
        let cases = [
            ("cd /tmp && { eval 'cd /etc'; } && touch f", false),
            ("cd /tmp && { eval \"cd /etc\"; } && touch f", false),
            ("cd /tmp && { eval 'cd /tmp'; } && touch f", false),
            ("cd /tmp && { eval 'cd /etc' ; } && rm -rf x", false),
            ("cd /tmp && { ls; } && touch f", true),
            ("{ echo hi; } && touch /tmp/x", true),
            ("cd /tmp && { echo cd; } && touch f", true),
            ("cd /tmp && { echo \"hello cd\"; } && touch f", true),
            ("cd /tmp && { grep cd file; } && touch f", true),
        ];

        run_cases(&cases);
    }

    /// `cd` with extra operands: the runtime shell ignores extras and executes
    /// the cd to the first target — the guard cannot prove the target across
    /// shells, so tracking resets fail-closed.
    #[test]
    fn cd_extra_operands_fail_closed() {
        let cases = [
            ("cd /tmp extra && touch f", false),
            ("cd /tmp && cd /etc extra && touch f", false),
            ("cd /tmp && cd -P /tmp extra && touch f", false),
            ("cd /tmp && command cd /tmp extra && touch f", false),
            ("eval 'cd /tmp extra' && touch f", false),
        ];

        run_cases(&cases);
    }

    /// Control-construct bodies and conditions get the same checks as
    /// top-level commands: workspace-targeting mutations and disallowed
    /// redirects reject; pure reads and temp-scoped writes stay allowed —
    /// across every construct class, both case spellings, nested constructs,
    /// constructs in substitutions, `!`-negated commands, and `&`/`|&` backgrounds.
    #[test]
    fn control_construct_bodies_and_conditions() {
        let cases = [
            ("if true; then touch f; fi", false),
            ("if true; then touch /tmp/f; fi", true),
            ("if false; then echo hi; fi", true),
            ("if true; then echo hi > f; fi", false),
            ("if true; then echo hi > /tmp/out; fi", true),
            ("if cd /etc; then echo hi; fi", true),
            ("if true; then rm -rf f; else echo hi; fi", false),
            ("if false; then echo a; elif true; then touch f; fi", false),
            ("if false; then echo a; else touch /tmp/f; fi", true),
            ("if true\nthen touch f; fi", false),
            ("while true; do touch f; done", false),
            ("while true; do touch /tmp/f; done", true),
            ("while grep -q x file; do echo hi; done", true),
            ("until false; do rm -rf x; done", false),
            ("until false; do touch /tmp/f; done", true),
            ("for x in a b; do touch f; done", false),
            ("for x in a b; do touch /tmp/f; done", true),
            ("for x in /tmp/*.db; do rm \"$x\"; done", true),
            (
                "for db in ~/.mahbot/db/*.db; do cp \"$db\" /tmp/x/; done",
                true,
            ),
            ("for x in a; do rm \"$x\"; done", false),
            ("for ((i=0; i>3; i++)); do echo hi; done", true),
            ("for ((i=0; i>3; i++)); do touch f; done", false),
            ("for x; do echo hi; done", true),
            // `do` is a LIST WORD on the runtime shell (bash 3.2 iterates over
            // it in `for x in do; do ...`); omitting the `;`/newline before
            // `do` is a syntax error there, and the guard's rejection matches.
            ("for x in do; do echo hi; done", true),
            ("for x in a b do echo hi; done", false),
            ("select x in a b; do touch f; done", false),
            ("select x in a b; do echo hi; done", true),
            ("case x in a|b) touch f;; esac", false),
            ("case x in a|b) echo hi;; esac", true),
            ("case x in a) touch /tmp/f;; b) touch /tmp/g;; esac", true),
            ("case x in a) touch f;; esac", false),
            ("case x in\na) echo hi;;\nesac", true),
            ("case x in\nx) touch f;;\nesac", false),
            ("( touch f )", false),
            ("( touch /tmp/f )", true),
            ("( cd /tmp && touch f )", true),
            ("( cd /etc && touch f )", false),
            ("{ touch f; }", false),
            ("{ touch /tmp/f; }", true),
            ("cd /tmp && { rm -rf x; }", true),
            ("f() { touch f; }", false),
            ("f() { touch /tmp/f; }", true),
            ("function f { rm -rf x; }", false),
            ("function f() { touch /tmp/f; }", true),
            ("function f () { touch /tmp/f; }", true),
            ("function f() { touch f; }", false),
            ("f () ( touch /tmp/f )", true),
            ("if true; then for x in a; do touch f; done; fi", false),
            ("if true; then for x in a; do touch /tmp/f; done; fi", true),
            ("while true; do if false; then touch f; fi; done", false),
            (
                "if true; then while false; do cd /tmp; done; fi; touch f",
                false,
            ),
            ("echo $(if true; then touch f; fi)", false),
            ("echo $(if true; then touch /tmp/f; fi)", true),
            ("echo $(for x in /tmp/*; do echo $x; done)", true),
            ("echo $(while true; do touch f; done)", false),
            ("! cd /tmp && touch f", true),
            ("! cd /etc && touch f", false),
            ("! ls && touch /tmp/x", true),
            ("cd /tmp & touch f", false),
            ("cd /tmp & touch /tmp/x", true),
            ("cd /tmp |& true && touch f", false),
            ("ls |& grep x && touch /tmp/x", true),
            // Heredocs inside construct bodies: the body is stripped before
            // the walker; a workspace redirect on the delimiter line rejects
            // (the terminator must be on its own line — `EOF; fi` is not a
            // valid terminator in bash either, so nothing runs there).
            ("if true; then cat <<EOF\nbody\nEOF\nfi", true),
            ("if true; then cat <<EOF > f\nbody\nEOF\nfi", false),
            ("while true; do cat <<EOF > /tmp/out\nbody\nEOF\ndone", true),
            ("while true; do echo hi", false),
            ("for x in a b; do echo hi", false),
            ("{ echo hi; ", false),
            ("( echo hi ", false),
            ("for x in $(touch f); do echo hi; done", false),
            ("for x in $(touch /tmp/x); do echo hi; done", true),
            ("for ((i=$(touch f); i<3; i++)); do echo hi; done", false),
            ("case $(touch f) in a) echo hi;; esac", false),
            ("case $(touch /tmp/x) in a) echo hi;; esac", true),
            ("if $(touch f); then echo hi; fi", false),
            ("if $(touch /tmp/x); then echo hi; fi", true),
        ];

        run_cases(&cases);
    }

    /// Nothing set inside if/while/for/case/select bodies or subshells leaks
    /// after the construct: post-construct commands are validated from the
    /// pre-construct cwd — the `if false; then cd /tmp; fi; touch f` shape in
    /// both the `;` and newline spellings rejects.
    #[test]
    fn construct_state_does_not_leak() {
        let cases = [
            ("if false; then cd /tmp; fi; touch f", false),
            ("if false; then cd /tmp; fi\ntouch f", false),
            ("if true; then cd /tmp; fi; touch f", false),
            ("while false; do cd /tmp; done; touch f", false),
            ("for x in a; do cd /tmp; done; touch f", false),
            ("case x in a) cd /tmp;; esac; touch f", false),
            ("( cd /tmp ); touch f", false),
            ("f() { cd /tmp; }; touch f", false),
            ("cd /tmp && if true; then touch f; fi", true),
            ("cd /tmp && while true; do touch f; done", true),
            ("cd /tmp && { touch f; }", true),
            (
                "SNAP=$(mktemp -d)\nif true; then touch \"$SNAP/f\"; fi",
                true,
            ),
            // Construct changes never affect a chained write after the
            // construct, even with an intervening separator.
            ("if false; then cd /tmp; fi ; touch f", false),
            // A cd inside a body or condition runs in the CURRENT shell (bash
            // if/for/while/case bodies are not subshells) — the leaked CWD is
            // untrackable, so chained relative writes fail closed.
            ("cd /tmp && if true; then cd /etc; fi && touch f", false),
            ("cd /tmp && if true; then cd /etc; fi\ntouch f", false),
            ("cd /tmp && if cd /etc; then :; fi && touch f", false),
            (
                "cd /tmp && if false; then :; elif true; then cd /etc; fi && touch f",
                false,
            ),
            (
                "cd /tmp && if false; then :; else cd /etc; fi && touch f",
                false,
            ),
            ("cd /tmp && for x in 1; do cd /etc; done && touch f", false),
            (
                "cd /tmp && while true; do cd /etc; break; done && touch f",
                false,
            ),
            (
                "cd /tmp && until false; do cd /etc; break; done && touch f",
                false,
            ),
            ("cd /tmp && case a in a) cd /etc;; esac && touch f", false),
            (
                "cd /tmp && if true; then if true; then cd /etc; fi; fi && touch f",
                false,
            ),
            ("cd /tmp && if true; then echo hi; fi && touch f", true),
            ("cd /tmp && for x in 1; do echo hi; done && touch f", true),
            ("cd /tmp && (cd /etc) && touch f", true),
            ("cd /tmp && (cd /tmp) && touch f", true),
            // Non-temp var rebindings inside current-shell construct bodies
            // leak at runtime (`if true; then export TMPDIR=/etc; fi; touch
            // $TMPDIR/f` writes to /etc) — the binding poisons the outer
            // tracking so the chained write fails closed.
            (
                "if true; then export TMPDIR=/etc; fi; touch $TMPDIR/f",
                false,
            ),
            (
                "if true; then export TMPDIR=/etc; fi\ntouch $TMPDIR/f",
                false,
            ),
            (
                "cd /tmp && if true; then export TMPDIR=/etc; fi && touch $TMPDIR/f",
                false,
            ),
            (
                "for x in 1; do export TMPDIR=/etc; done; touch $TMPDIR/f",
                false,
            ),
            (
                "while true; do export TMPDIR=/etc; break; done; touch $TMPDIR/f",
                false,
            ),
            (
                "case a in a) export TMPDIR=/etc;; esac; touch $TMPDIR/f",
                false,
            ),
            (
                "if true; then export TMPDIR=/etc; else export TMPDIR=/tmp; fi; touch $TMPDIR/f",
                false,
            ),
            (
                "if true; then export TMPDIR=/tmp; fi; touch $TMPDIR/f",
                true,
            ),
            ("( export TMPDIR=/etc ); touch $TMPDIR/f", true),
            // A variable FIRST bound inside a conditional part is uncertain
            // (the branch may not execute, leaving it unset at runtime —
            // `if false; then D=/tmp; fi; touch $D/f` writes to /f), so it
            // poisons even when the binding is temp-scoped.
            ("if false; then D=/tmp; fi; touch $D/f", false),
            ("if true; then D=/tmp; fi; touch $D/f", false),
            ("if false; then D=/tmp; fi\ntouch $D/f", false),
            (
                "cd /tmp && if false; then D=/tmp; fi; cd $D && touch f",
                false,
            ),
            ("while false; do D=/tmp; done; touch $D/f", false),
            ("for x in 1; do D=/tmp; done; touch $D/f", false),
            ("case a in a) D=/tmp;; esac; touch $D/f", false),
            (
                "if true; then if false; then D=/tmp; fi; fi; touch $D/f",
                false,
            ),
            ("( D=/tmp ); touch $D/f", false),
        ];

        run_cases(&cases);
    }

    /// Quoted and prefix-composed `export` verbs bind exactly like a plain
    /// export (the shell concatenates quotes and the forwarding prefixes run
    /// in the current shell), so a non-temp binding poisons the tracked
    /// variable and a chained `$VAR` expansion fails closed. Non-forwarding
    /// prefixes (`env`/`sudo`) run the export in a child shell — nothing
    /// leaks, so the outer binding stays.
    #[test]
    fn quoted_and_prefixed_export_bindings() {
        let cases = [
            (
                "\"export\" TMPDIR=/__mahbot_readonly_test_ws__; touch $TMPDIR/f",
                false,
            ),
            ("'export' TMPDIR=/etc; touch $TMPDIR/f", false),
            (
                "export \"TMPDIR=/__mahbot_readonly_test_ws__\"; touch $TMPDIR/f",
                false,
            ),
            ("export TMPDIR=\"/etc\"; touch $TMPDIR/f", false),
            ("export \"TMPDIR\"=/etc; touch $TMPDIR/f", false),
            ("command export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("builtin export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("time export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("command -p export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("builtin -- export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("command builtin export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("time -p export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("env export TMPDIR=/etc; touch $TMPDIR/f", true),
            ("sudo export TMPDIR=/etc; touch $TMPDIR/f", true),
            ("\"export\" TMPDIR=/tmp; touch $TMPDIR/f", true),
            ("export \"TMPDIR=/tmp\"; touch $TMPDIR/f", true),
            ("command export TMPDIR=/tmp; touch $TMPDIR/f", true),
            ("\"export\" SNAP=/tmp/x; touch \"$SNAP/f\"", true),
            ("command -v export; touch $TMPDIR/f", true),
            ("export TMPDIR=/etc; touch $TMPDIR/f", false),
            ("export TMPDIR=/tmp; touch $TMPDIR/f", true),
        ];

        run_cases(&cases);
    }

    /// The two pinned temp-idiot shapes stay allowed: a temp-cwd cd followed
    /// by a temp-scoped removal in a body, and a temp-dir binding followed by
    /// a temp-scoped copy in a body.
    #[test]
    fn pinned_temp_idiot_shapes_allowed() {
        let cases = [
            ("cd /tmp && { rm -rf x; }", true),
            ("cd /tmp && { rm -rf x; } && touch /tmp/ok", true),
            ("SNAP=$(mktemp -d) && { cp /etc/passwd \"$SNAP/\"; }", true),
            (
                "SNAP=$(mktemp -d)\nmkdir -p \"$SNAP/d\"\n{ cp /etc/passwd \"$SNAP/d/\"; }",
                true,
            ),
            ("cd /tmp && { rm -rf /__mahbot_readonly_test_ws__; }", false),
            (
                "SNAP=$(mktemp -d) && { cp /etc/passwd /__mahbot_readonly_test_ws__/; }",
                false,
            ),
        ];

        run_cases(&cases);
    }

    /// `time`-prefixed operands that are not simple commands still execute and
    /// must be validated (all bash-verified): a `!`-negated operand runs in
    /// the CURRENT shell (`time ! rm f` deletes; `time ! cd /tmp` propagates
    /// the cd), and a subshell/arithmetic operand runs in a child (`time
    /// ( rm f )`) — the grammar's `command` production allows the subshell as
    /// a child node, which the walker dispatches via walk_node. External-time
    /// forms never bind their args: quoted `"time"` and `! time` leave the
    /// heredoc body on the baseline TMPDIR (safe-direction fixes), while the
    /// leading-assignment form (`TMPDIR=/etc time cat`) still binds (bash
    /// applies the command's assignment prefix to the body expansion) and
    /// `time FOO=bar ! cmd` binds FOO for the body even though `!` as a
    /// command errors. `VAR=val time ! cmd` is over-rejected: external time
    /// fails on the `!` operand (nothing executes).
    #[test]
    fn time_prefixed_non_simple_operands() {
        let cases = [
            ("time ! rm -rf ./x", false),
            ("time ! touch f", false),
            ("time -p ! rm -rf ./x", false),
            ("time ! ! rm -rf ./x", false),
            ("VAR=val time ! rm -rf ./x", false),
            ("time ! echo hi", true),
            ("time ! cd /tmp && cat > f", true),
            ("time ( rm -rf ./x )", false),
            ("time ( git commit -m test )", false),
            ("time ( ( rm -rf ./x ) )", false),
            ("time ( rm -rf ./x ) | cat", false),
            ("time ( rm -rf ./x ) <<EOF\nbody\nEOF", false),
            ("time (( i = $(rm -rf ./x) ))", false),
            ("time ( echo hi )", true),
            ("time ( cd /tmp && touch f )", true),
            // Broken-parse variants: the grammar emits an ERROR node (rejected
            // fail-closed at parse). Bash-valid dangerous shapes reject
            // correctly; the benign `time ! ( echo hi )` over-rejects (parse
            // error) — safe direction, accepted parser-gap family.
            ("time -p ( rm f )", false),
            ("time ! ( rm f )", false),
            ("time ! ( echo hi )", false),
            ("time ! { rm f; }", false),
            ("time ( rm f ) extra", false),
            // `command`/`builtin` with a construct operand is a bash syntax
            // error — rejection is safe (ALLOW→REJECT vs the old guard).
            ("command { rm -rf ./x; }", false),
            ("command ( rm -rf ./x )", false),
            ("builtin ( rm -rf ./x )", false),
            (
                "\"time\" TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                true,
            ),
            (
                "! time TMPDIR=/etc cat <<EOF\n$(touch $TMPDIR/x)\nEOF",
                true,
            ),
            ("TMPDIR=/etc time cat <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            ("time FOO=/etc ! touch f <<EOF\n$(touch $FOO/x)\nEOF", false),
            // Flattened brace-group operands reject via the stray `{`/`}`
            // reserved-word checks (bash-valid temp writes over-reject).
            ("time { rm -rf ./x; }", false),
            ("time { cat > /tmp/out; }", false),
        ];
        run_cases(&cases);
    }
}
