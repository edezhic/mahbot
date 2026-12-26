//! Read-only shell command validation (tree-sitter AST walker).
//!
//! [`check_command`] separates safe inspection from workspace-mutating commands;
//! [`check_line_divergences`] is the one rule the unrestricted mode consults too.
//!
//! One recursive walk over the bash parse tree, **fail-closed**: any parse error, missing or
//! unrecognized node rejects, and every output redirect and temp-gated mutator path is validated
//! against the tracked cwd and temp bindings.
//!
//! A path is judged by what it names ([`known_word`]): a literal as itself, a variable the command
//! bound to one non-option word as that word, anything else unknown. A `sed` spelling is judged by
//! its script too — `w`/`W`/`e` write or execute, and a script file (`-f`) is unreadable. The
//! script is located wherever its flag sits: GNU getopt permutes, so a `-e` after an operand still
//! supplies it. The verb comes from the tree's `command_name`; a substitution-formed verb is
//! rejected unless a variable was bound earlier to a literal.
//!
//! A help or version request is the one spelling classified as not-a-write
//! ([`is_help_or_version`]), and only for a verb the guard has no write rule for; a verb with a row
//! is judged on its words, whatever the token.
//!
//! Known parser gaps (herestrings, extglob, `<>` redirects, several heredocs per line, unterminated
//! quotes) over-reject fail-closed — that is expected, not a bug: denials hint the plainer
//! spelling. The retained text-scanning helpers live in [`crate::tools::shell::scan`]; this module
//! uses only word-level helpers, on words reconstructed from the syntax tree. The Windows (cmd.exe)
//! layer is [`windows`], an additive layer active only when [`ShellPlatform::Windows`]: a spelling
//! exempted for the unix verdicts stays refused there.
//!
//! # What the guard does not model: the command's environment
//!
//! A verdict is about the command's *words*; commands run in the owner's own environment
//! ([`crate::shell_env`]), handed over unfiltered, so `PATH` decides which program a bare name
//! reaches and the loader preload variables what code it starts with. The temp-variable bindings
//! and the home the commands see are the two values the product pins itself.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use tree_sitter::{Node, Parser, Tree};

use super::scan::{self, CdScan};
// The platform whose shell runs the validated command string, read from the module tree's single
// source.
use super::{BSD_MKTEMP, SHELL_PLATFORM, ShellPlatform};

mod windows;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellMode {
    Full,
    ReadOnly,
}

/// Commands rejected unconditionally (any invocation).
///
/// Script interpreters (bash, python, node) and container tools (docker, kubectl) are deliberately
/// NOT listed: prefix stripping covers the wrappers, accepting false negatives through indirection
/// (`sh -c "rm -rf /"`). The ownership and attribute family (`chmod`, `chown`, `chgrp`, `chattr`,
/// `chflags`, `chcon`, `setfacl`, `setfattr`, `xattr`) is listed as a whole: each changes metadata
/// of a path that may lie outside the temporary folder.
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

/// The requests a verb with no write rule answers by printing.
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

/// Git subcommands that always write.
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
    // push/clean mutate even with dry-run-shaped values.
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

/// `git branch`/`git tag` list triggers and verify flags: a bare positional after one is a pattern,
/// otherwise a ref created or deleted.
const GIT_REF_SHORT_LIST: &[char] = &['l'];
/// Tag list shorts: `-l`, and `-n` (optional count — `git tag -n 1` lists, `1` is a pattern).
const GIT_TAG_SHORT_LIST: &[char] = &['l', 'n'];

/// `git remote` mutation verbs — always reject.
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
    /// Whether the host's `mktemp` is BSD's — a value, like `platform`.
    pub(crate) bsd_mktemp: bool,
}

impl CheckContext {
    /// Context for a session rooted at `workspace_root`.
    pub(super) fn for_workspace(workspace_root: &Path) -> Self {
        Self::for_platform(workspace_root, SHELL_PLATFORM)
    }

    /// [`Self::for_workspace`] with an explicit platform: a value, never a `cfg`.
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

/// A `mktemp` anchor: the path one level below the directory the call landed in.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TempOrigin {
    anchor: String,
    dir: bool,
}

/// What a command determined a variable's value to be.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BoundValue {
    /// Exactly one word, fully expanded at assignment time.
    Word(String),
    /// One word computed from another binding (`F="$X/snap"`): as known as the word it came from
    /// where a path is judged, but never the literal a command word must be.
    Derived(String),
    /// Every iteration of a loop header bound to a literal.
    Words(Vec<String>),
    /// A fresh name a `mktemp` call made: unknown, but provably one level below the anchor.
    Temp(TempOrigin),
    /// An empty binding (`X=`, `unset X`).
    Empty,
    /// An unbound `$RANDOM`: one segment, accepted only inside a temp prefix.
    Opaque,
    /// Not the command's to determine: computed, inherited, or several words.
    Unknown,
}

/// Mutable state for one command string: the tracked cwd and temp bindings.
struct ValidationState<'a> {
    ctx: &'a CheckContext,
    /// Tracked cwd. `None` = fail-closed: relative paths reject.
    cwd: Option<std::path::PathBuf>,
    /// `cd`/`pushd`/`popd` verbs executed so far in this shell context.
    cd_count: u64,
    /// Tracked bindings: the session temp variables plus the command's own.
    vars: std::collections::HashMap<String, BoundValue>,
    /// Directories provably created by an earlier `mkdir` in this chain.
    created_dirs: std::collections::HashSet<std::path::PathBuf>,
    /// How much of [`MAX_WALK_DEPTH`] this call stack has used.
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

    /// Snapshot of the tracking state, for substitutions and construct parts (a subshell or
    /// conditional boundary): their `cd`/export must not leak.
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

/// Validate a shell command for read-only execution: one parse and walk, `Ok(())` when every
/// command, redirect and substitution is safe, else the rejection message.
pub(super) fn check_command(command_str: &str, ctx: &CheckContext) -> Result<(), String> {
    let trimmed = command_str.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let mut state = ValidationState::new(ctx);
    parse_and_walk(trimmed, &mut state)
}

/// The whole-line Windows divergences ([`windows::check_line`]) as their own entry: the
/// unrestricted mode has no walk to reach them, so both modes refuse the same lines with the same
/// wording. A text the bash grammar cannot parse passes — the shapes that fail the parse are this
/// platform's own.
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

/// The parser gaps the guard over-rejects on both platforms.
const PARSE_GAP_EXAMPLES: &str = "herestrings, `<>` redirects, unquoted `%(` in git --format";

/// The deepest nesting the recursive walk descends into, counted across `eval` re-parses: one
/// budget for both, so a chain of bodies cannot multiply the bound. The walker recurses once per
/// level, so a deeper command would overflow the stack and take the whole call down; it is refused
/// instead. The unrestricted mode has no recursive walk, so it needs no such bound.
const MAX_WALK_DEPTH: usize = 256;

/// What one `eval` level costs from [`MAX_WALK_DEPTH`].
const EVAL_LEVEL_COST: usize = 16;

/// The depth of `root`, counted with an explicit stack so the count cannot overflow. A tree already
/// past [`MAX_WALK_DEPTH`] returns at once: the caller only needs to know it is over budget.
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

/// The rewrite worth asking for, per platform.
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

/// Fail-closed rejection for a command the grammar cannot parse.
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

/// Shared walker context: the raw source and the state at the start of the most recent command-ish
/// unit — the value a hoisted redirect of an enclosing `redirected_statement` binds to. Walkers
/// descending into inner commands wrap their traversal in [`LastStartGuard`], so an inner start
/// cannot shift it.
struct W<'a> {
    /// Owned source text — `eval` bodies are re-parsed, so it outlives the caller.
    src: String,
    last_start: ValidationState<'a>,
}

/// RAII restore of `w.last_start`: a walker over inner commands must wrap the traversal.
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

/// Node kinds whose children are inert text/expansion syntax.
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

/// Raw source text of a node (never normalized — quotes and escapes preserved).
fn node_text(node: Node, w: &W) -> String {
    node.utf8_text(w.src.as_bytes()).unwrap_or("").to_string()
}

/// Validate every executed substitution in a word-ish node: substitution bodies as nested commands,
/// arithmetic and parameter-expansion nodes for their nested `$(...)` only. String content is never
/// a command — `bash -c "rm f"` stays allowed (documented script-content residual) while
/// `echo "$(rm f)"` rejects.
fn walk_word_substitutions<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    flags: WalkFlags,
) -> Result<(), String> {
    // Fail-closed on parse errors (defensive: sub-tree walks must never skip them).
    if node.is_error() || node.is_missing() {
        return Err(parse_error(&w.src, state.ctx.platform));
    }
    // The node itself may be a substitution (`echo $(touch f)`).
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
        // command_name, herestring and test_command substitutions all execute.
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

/// Validate a substitution node's inner commands against its own snapshot. The body must not
/// disturb `w.last_start`, which the enclosing redirected_statement reads as the state at its
/// owning command's start.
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

/// Dispatch one node to its handler; an unrecognized kind fails closed.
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

/// Walk sibling nodes: commands execute in order with threaded state; `&` restores the chain-start
/// state (the whole chain ran in a background child); stray `;;`-family terminators reject;
/// `time_external` applies to the first command-ish child only; `extras` append to the LAST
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
                    // The chain up to `&` ran in a background child — its changes are discarded.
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

/// One command's words from the syntax tree, with the parser-split re-join: an unbraced expansion
/// mid-word (`$SNAP/$RANDOM/f`) parses as two nodes, the first ending in a bare `$`, so the adapter
/// merges them back into one word for the path/flag predicates.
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
                // Standalone substitutions expand to argv words — visible to the flag scans.
                push_word(&mut words, node_text(child, w));
            }
            "variable_assignment" => {
                // Kept in the word list too: resolve_verb expects leading assignments first.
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

/// Push a word, merging it into the previous one when that word ends with a bare `$`.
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

    // Substitutions execute BEFORE this command's env bindings. A `time` operand may be a subshell
    // (`time ( rm -rf ./x )`), validated against a snapshot; only `subshell` is dispatched here.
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

/// The product's own executable, named as `Cargo.toml` spells it.
const PRODUCT_BINARY: &str = env!("CARGO_PKG_NAME");

/// The product binary's read-only subcommands, each named in full — never by its first word, so
/// `mahbot config set` cannot ride in on `mahbot config reference`. Case-sensitive, like the
/// binary's own table: `mahbot DEBUG` names no entry point.
const PRODUCT_READ_ONLY: &[&[&str]] = &[
    // The documented read-only query surface: a read-only store query or a schema dump.
    &["debug"],
    // The product's own record, read by tail or byte range.
    &["trace"],
    // A refused rewrite falls back to system `grep` on unix, errors on Windows.
    &["__grep-engine"],
    // The product's environment read spawns its child dumper — prints, changes nothing.
    &["__env-dump"],
];

/// The `config`/`users`/`workspace`/`agents` print-only operations.
const PRODUCT_READ_ONLY_UNIX: &[&[&str]] = &[
    &["config", "reference"],
    &["config", "about"],
    &["config", "get"],
    &["config", "list"],
    &["users", "list-users"],
    &["users", "list-grants"],
    &["workspace", "reference"],
    &["workspace", "list"],
    &["workspace", "show"],
    &["workspace", "board"],
    &["workspace", "ticket"],
    &["workspace", "profile"],
    &["agents", "list"],
    &["agents", "result"],
    &["agents", "list-custom-roles"],
    // The owner's own chat: its visible history and its state, never sending.
    &["chat", "history"],
    &["chat", "state"],
];

/// The words after a segment's command word, quotes kept.
fn words_after_verb(segment: &str) -> Option<Vec<&str>> {
    let words = scan::split_words_keeping_substitutions(segment);
    let cmd_idx = super::find_first_command_word_index(&words)?;
    Some(words[cmd_idx + 1..].to_vec())
}

/// [`words_after_verb`] without the redirect operators and their targets.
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

/// Refuse a `chat history`/`chat state` segment that names an account other than the owner's.
fn chat_user_refusal(words: &[String]) -> Option<String> {
    let chat_read = words.first().map(String::as_str) == Some("chat")
        && matches!(words.get(1).map(String::as_str), Some("history" | "state"));
    if !chat_read {
        return None;
    }
    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        let user = if word == "--user" {
            iter.next().map(String::as_str)
        } else {
            word.strip_prefix("--user=")
        };
        if let Some(user) = user
            && user != crate::users::ADMIN_USER_NAME
        {
            return Some(format!(
                "`{PRODUCT_BINARY} chat` reads only the owner's chat — `--user` names an account \
                 other than `admin`, and a read-only shell may read only the owner's chat."
            ));
        }
    }
    None
}

/// The verdict for the product's own binary: only its read-only forms run.
///
/// Its other command lines start it, change it or drive it: the `config`/`users`/`workspace`
/// writing operations carry the owner's authority (configuration, accounts and grants, and
/// workspaces), `agents` dispatches the work and drives the agents it reaches, and the producing
/// families make files with the owner's account — a read-only shell must not be a way around those
/// roles' permissions. Each allowed form is named in full. Two commands have sentences of their
/// own below: the `read` family, whose reading reaches any path, and `ask`, which buys a model
/// request. `mahbot chrome …` is refused deliberately — the CLI drives the LIVE daemon, while the
/// chrome tool works in a per-run namespace.
fn check_product_segment(segment: &str, state: &ValidationState) -> Result<(), String> {
    let Some(words) = words_after_verb(segment) else {
        return Ok(());
    };
    let rest: Vec<String> = words.iter().map(|word| shell_word(word)).collect();
    // The bare binary's own request prints and exits whatever follows.
    if rest
        .first()
        .is_some_and(|word| HELP_VERSION_TOKENS.contains(&word.as_str()))
    {
        return Ok(());
    }
    // A family's request is answered the same way, but a help token a preceding flag would swallow
    // is not a request (`--title --help`). `chat send` takes everything after the message's first
    // token as text (`chat send as hi -h` sends `hi -h`), so `chat` is never a help request here —
    // only the allowlist below decides. Unix-only.
    let chat_family = rest.first().map(String::as_str) == Some("chat");
    let previous_is_flag = rest.len() >= 2 && rest[rest.len() - 2].starts_with('-');
    if state.ctx.platform == ShellPlatform::Unix
        && !chat_family
        && !previous_is_flag
        && !rest.iter().any(|word| word == "--")
        && rest
            .last()
            .is_some_and(|word| HELP_VERSION_TOKENS.contains(&word.as_str()))
    {
        return Ok(());
    }
    // Positional prefix match: scanning the list would admit `mahbot foo debug`.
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
        if let Some(reason) = chat_user_refusal(&rest) {
            return reject(segment, &reason, "omit `--user` or use `--user admin`.");
        }
        return Ok(());
    }
    // `mahbot chat -h` prints the family's help and exits; its operations are the allowlist above.
    if chat_family && rest.len() == 2 && HELP_VERSION_TOKENS.contains(&rest[1].as_str()) {
        return Ok(());
    }
    // The reader reaches any path and address with the owner's authority.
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
    // `ask` spends the owner's money and reaches the network.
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
             finds one already running brings its window forward or restarts a windowless \
             instance into a windowed one, its `config`/`users`/`workspace` \
             families' writing operations carry the owner's own configuration, account and \
             workspace authority, its `agents` family dispatches work and drives the agents it \
             reaches, and its {producing} operations run the assistant's own tools for them, \
             making files with the owner's own account (a document written where the caller \
             says) — the same authority the roles holding those tools already have, so a \
             read-only shell must not be a way around them."
        ),
        "use `mahbot debug` or `mahbot trace` for read-only data, and leave anything that changes or drives the product to the assistant.",
    )
}

/// The ported segment validator.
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
    // A variable verb bound to a literal is rebuilt so dispatch sees the literal.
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
            // A standalone `$(...)` at command position runs in a subshell, already validated.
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
    // Windows (cmd.exe) layer: its verb spelling and `%VAR%` expansion differ.
    let mut joined: Option<String> = None;
    if state.ctx.platform == ShellPlatform::Windows {
        let text = joined.get_or_insert_with(|| originals.join(" "));
        match windows::check_segment(words, verb_idx, text, state.ctx) {
            windows::WinVerdict::Allow => return Ok(()),
            windows::WinVerdict::Refuse(rejection) => return Err(rejection),
            windows::WinVerdict::Pass => {}
        }
    }
    // Matched on the resolved verb: cd/pushd/popd are builtins with no path form.
    if matches!(verb.as_ref(), "cd" | "pushd" | "popd") {
        process_cd_words(words, verb_idx, &verb, state);
        return Ok(());
    }
    if verb == "eval" {
        handle_eval_body(&words[verb_idx + 1..], state)?;
        return Ok(());
    }
    // Reserved words at command position are stray terminators; `{`/`}` open a group.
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
    // A path-spelled verb dispatches on its basename, a variable only on the RAW word.
    let first_word = first_word.to_string();
    let verb_raw = cmd_words[cmd_idx].to_string();
    let first_word = match classify_verb_word(&first_word) {
        VerbClass::Literal(v) => v.to_string(),
        VerbClass::Unprovable => match resolve_unprovable_verb(&verb_raw, state) {
            Some(resolved) => {
                // Rewrite the variable word so the predicates see the literal verb.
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
    // cmd.exe matches case-insensitively and ignores the extension; unix stays exact.
    let first_word = windows::dispatch_word(state.ctx.platform, &verb_raw, first_word);

    // The product's binary, judged on the folded dispatch basename.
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
        // cmd.exe dispatches `GIT.EXE`; fold that word for the case-sensitive git dispatch.
        if state.ctx.platform == ShellPlatform::Windows
            && let Some(idx) = super::find_first_command_word_index(words)
        {
            segment = segment_with_word_replaced(words, idx, "git");
        }
        // `git --version`/`--help` prints and exits; a later help token is an operand.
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

/// A `redirected_statement` hoists its command's redirects above the suffix ending at that command:
/// the body is walked first, then each redirect validates against `w.last_start`.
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
    // A `!`-negated body demotes a leading `time`; condition/case-arm heads do the same.
    let owner_negated = flags.negated || flags.time_external || body.kind() == "negated_command";
    let (mut assignments, assignment_only) = owning_command(body).map_or_else(
        || (Vec::new(), false),
        |n| owning_command_assignments(n, w, owner_negated),
    );
    if assignment_only {
        // An assignment-only command binds before the heredoc body expands and its redirect opens.
        for a in &assignments {
            bind_assignment_word(a, &mut redirect_state);
        }
        assignments = Vec::new();
    }
    for r in redirects {
        if r.kind() == "heredoc_redirect" {
            // Body substitutions expand after the command's assignments; `&&`/`||` tails after it.
            validate_heredoc(*r, w, &mut redirect_state, &assignments, state)?;
        } else {
            validate_file_redirect(*r, w, &mut redirect_state)?;
        }
    }
    Ok(())
}

/// The command that owns a hoisted redirect.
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

/// The env assignments of the redirect's owning command, and whether it is assignment-only.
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
            // A FORWARDING `time` operand's assignments parse as plain words yet bind.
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
                        // The timed operand is a full command list: one `!` then env assignments.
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

/// Collect argument words the parser swallowed into a hoisted redirect node.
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
            // Standalone heredoc (no owning command): body and tail run against the current state.
            let mut snap = state.snapshot();
            validate_heredoc(node, w, state, &[], &mut snap)
        }
        "herestring_redirect" => Err(parse_error(&w.src, state.ctx.platform)),
        _ => Err(unrecognized_node(node, w)),
    }
}

/// Validate a `> file`-family redirect: an output op must hit the null device or a temp path;
/// fd-dups and input ops pass.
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

/// The spellings that name a place an output lands with nothing written: unix `/dev/null`,
/// `/dev/stdout`, `/dev/stderr`, `/dev/fd/1`–`/dev/fd/2`; cmd.exe's `NUL` family. Only a command
/// that OPENS a path may name one: `rm /dev/null` stays refused.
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

/// [`writes_outside_temp`] for a path a command OPENS for output on unix.
fn writes_outside_temp_or_device(word: &str, state: &ValidationState) -> bool {
    word_writes_outside(word, state, is_write_device)
}

/// True when an output flag's value names standard output.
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

/// Validate a heredoc redirect: a plain delimiter, executing marker-line children, and an unquoted
/// body's substitutions plus a minimal scan of its raw text. Bash expands the body after the
/// command's assignments but before it runs.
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
                // The delimiter must be a single bare or quoted word.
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
                // A redirect on the marker line opens when the command starts — pre-assignment.
                validate_file_redirect(*c, w, cmd_state)?;
            }
            "pipeline" => {
                // A `|`-glued member forks WITH the owning command.
                let mut snap = cmd_state.snapshot();
                walk_node(*c, w, &mut snap, WalkFlags::default(), Vec::new())?;
            }
            kind if is_commandish(kind) => {
                walk_node(*c, w, tail_state, WalkFlags::default(), Vec::new())?;
            }
            kind if is_wordish(kind) => {
                // Same-line words are the command's arguments; body-line words are glitches.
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

/// Minimal scan of raw unquoted-heredoc text: backticks and unescaped `$(` execute.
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

/// Merge a construct part's state: a cd leaks — reset; bindings are uncertain — forget.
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

/// True when a list separator appears between the construct keyword and the first command.
fn head_has_separator(src: &str, after: usize, start: usize) -> bool {
    src.get(after..start)
        .is_some_and(|s| s.contains(['\n', ';']))
}

/// Walk one construct part against a snapshot, then merge via [`note_part_cd`].
fn walk_part<'a>(
    nodes: &[Node],
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
    time_external: bool,
    head_end: usize,
) -> Result<(), String> {
    let mut part = state.snapshot();
    // The head demotion covers the FIRST unit only; the parser drops newlines.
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
                // else_clause children: `else`, body commands — the body is the FIRST field.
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
    // The arm-head `time` demotion is consumed by a separator after the `)`; a newline tracks.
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
    // `(( ... ))` arithmetic command — substitutions inside execute.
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

/// `declare`/`local`/`typeset`/`readonly`/`export` bind their assignments (`export TMPDIR=/etc`
/// re-binds it outside temp). Option words and bare names do not.
fn walk_declaration<'a>(
    node: Node,
    w: &mut W<'a>,
    state: &mut ValidationState<'a>,
) -> Result<(), String> {
    // Two passes mirroring bash: ALL substitutions expand before ANY assignment applies.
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

/// Synthetic anchor for a `mktemp` binding: the directory the call lands in plus one level, so `..`
/// chains over it give the same verdict.
fn temp_anchor_path(landing: &Path) -> PathBuf {
    landing.join(TEMP_ANCHOR_SEGMENT)
}

const TEMP_ANCHOR_SEGMENT: &str = "__mahbot_temp__";

/// Placeholder segment for an unbound variable used as an opaque suffix after a temp anchor. Must
/// not contain `/` or `..`.
const OPAQUE_SEGMENT: &str = "__mahbot_opaque__";

fn is_under_temp_prefix(out: &str, state: &ValidationState) -> bool {
    let p = Path::new(out);
    p.is_absolute() && crate::tools::path::is_path_under_roots(p, &state.ctx.temp_roots)
}

/// The folder BSD's `mktemp` uses when the command line names none: the owner's per-user temp
/// folder, which ignores `TMPDIR`. `None` when the guard does not accept that place.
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

/// `Some((name, span, empty_takes_default, default))` for a `${NAME:-DEFAULT}`/`${NAME-DEFAULT}`
/// reference. `:-` takes the default for an empty value too, which the caller must not read as an
/// empty expansion. The default's own text is judged only for a variable the command binds; for an
/// inherited one it can point anywhere.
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

/// The contribution of a `${NAME:-DEFAULT}` default: its text when literal, else unknown.
fn default_text(default: &str) -> BoundValue {
    if default.contains(['$', '`', '\\', '"', '\'', '}']) {
        BoundValue::Unknown
    } else {
        BoundValue::Word(default.to_string())
    }
}

/// The value the command determines for `$name`, else unknown.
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
    /// Several fields, any of which may be the value. Never one path.
    Many(Vec<String>),
    /// No field at all (an empty value).
    Empty,
    /// Not the command's to determine.
    Unknown,
}

/// The `$…` reference at the start of `rest` and what it contributes.
fn reference(rest: &str, state: &ValidationState) -> Option<(usize, BoundValue)> {
    // ANSI-C and translated quoting: the escapes can spell any character.
    if rest.starts_with("$'") || rest.starts_with("$\"") {
        return Some((rest.len(), BoundValue::Unknown));
    }
    // The special parameters carry values this judgement does not model.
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
        // Taken only for a command binding whose value is empty under `:-`.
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

/// A binding as a reference contributes: an unbound `$RANDOM` is one opaque segment.
fn referenced(name: &str, binding: BoundValue) -> BoundValue {
    match binding {
        BoundValue::Unknown if name == "RANDOM" => BoundValue::Opaque,
        binding => binding,
    }
}

/// What a path a command acts on names: a literal as itself, a variable the command bound to one
/// word as that word, anything else unknown.
fn known_word(word: &str, state: &ValidationState) -> Known {
    known_word_origin(word, state).0
}

/// [`known_word`] plus where the word came from: the `mktemp` binding whose anchor it names
/// outright, when its whole value is that anchor through whole `.` segments and slashes. A literal
/// spelling carries no origin.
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
                // A backslash-newline is a line continuation: the shell removes both.
                if next == '\n' {
                    i += 2;
                    continue;
                }
                // Outside double quotes a backslash escapes any character; inside, only these four.
                if !in_double || matches!(next, '$' | '\\' | '`' | '"') {
                    w.push_char(next);
                } else {
                    w.push_char('\\');
                    w.push_char(next);
                }
                w.started = true;
                i += 1 + next.len_utf8();
            }
            // A single quote opens quoting only outside double quotes; inside them it is text.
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

/// The `mktemp` binding origin of a finished word.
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
    /// A loop variable over `a b` gives two candidates; an unquoted expansion's whitespace opens a
    /// new field in each, the literal text staying with the field it touches.
    candidates: Vec<Vec<String>>,
    /// Quoting or literal text opened a field: `""` is a word, `$X` with `X=` is none.
    started: bool,
    /// Where the unbound `$RANDOM` segment begins in the open field.
    opaque_at: Option<usize>,
    /// The `mktemp` anchor inserted as the field's whole start.
    temp_origin: Option<TempOrigin>,
}

/// The most candidates one word may carry and the most fields one candidate may hold.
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

/// Apply one `$…` reference to the word being assembled. `Some` is the word's final verdict.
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
            // An unquoted expansion splits on its own whitespace: the first field joins the open
            // one, the rest open new fields. An empty piece is a field boundary, not nothing.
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
        // The anchor's origin is kept only when it is the word's whole start.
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
            // A loop variable is one word per iteration.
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
            // A random segment can be neither `..` nor a path of its own.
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

/// Resolve a path word into an absolute path against the tracked cwd. `None` when it is not exactly
/// one known path — unknown or several values, a tilde, a relative glob, or no tracked cwd.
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

/// True when a path word resolves outside every temp root (or cannot be proven under one) — the
/// temp-write gate. A multi-field word is judged field by field, all of them inside.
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

/// [`word_writes_outside`] with no allowance.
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
    // Canonicalize: a symlink inside a temp root pointing outside is not temp.
    crate::util::canonical_ancestor_and_tail(path).is_none_or(|(canonical, _)| {
        crate::tools::path::is_path_under_roots(&canonical, &ctx.temp_roots)
    })
}

/// True when a variable name is a refused `GIT_*` binding: git reads them as exec vectors
/// (GIT_CONFIG_*, GIT_DIR, GIT_EXEC_PATH, GIT_ASKPASS), invisible to the subcommand allowlist.
/// `GIT_PAGER` is exempt.
fn git_env_name_denied(name: &str) -> bool {
    name.starts_with("GIT_") && name != "GIT_PAGER"
}

/// Reject `GIT_*` env bindings (quote-stripped). Also fires on non-git commands (`GIT_DIR=/tmp
/// ls`): fail-closed trade-off closing transitive git invocation.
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

/// Bind a `NAME=value` assignment word, stripping balanced quotes first.
fn bind_assignment_word(w: &str, state: &mut ValidationState) {
    let Some((name, value)) = w.split_once('=') else {
        return;
    };
    apply_single_binding(name, value, state);
}

/// Bind a `NAME=value` assignment to what the command made of the value: one word, a `mktemp`
/// anchor, or an empty binding. Anything else is unknown — the guard never guesses.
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
            // A value that is a `mktemp` anchor outright keeps the provenance.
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

/// Detect a `NAME=$(mktemp …)` assignment: a fresh name under a temp root, provably one level below
/// the directory the call lands in. `None` when the call is not provable.
///
/// The landing directory must exist: mktemp never creates it, so a missing one binds empty.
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

/// Whether the name a template makes can exist (a component past 255 bytes cannot).
fn template_name_fits(template: &str) -> bool {
    Path::new(template)
        .file_name()
        .is_some_and(|name| name.len() <= 255)
}

/// What a `mktemp` command line says: place, template, directory, dry run.
struct MktempCall<'a> {
    target_dir: Option<&'a str>,
    template: Option<&'a str>,
    dir: bool,
    creates: bool,
}

/// Parse a `mktemp` command line's arguments. `None` for an option the guard does not model: the
/// tables under-approximate "harmless". The place is read from `-p DIR` and the positional template
/// alone.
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
                // `-u` prints the name without making it.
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
    /// The place is outside the accepted roots, or cannot be proven inside.
    Unknown,
}

/// The place a `mktemp` call writes its name in: `-p DIR` (with the template under it), else the
/// template's own directory, else where a bare call lands. An absolute template with `-p` is
/// unprovable — GNU rejects it, BSD joins it.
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
        // The bare call uses the flavour's default template in the temp folder.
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

/// The temp folder a bare `mktemp` uses, per flavour.
fn temp_name_root(state: &ValidationState) -> Option<PathBuf> {
    if state.ctx.bsd_mktemp {
        mktemp_landing_root(state.ctx)
    } else {
        tmpdir_root(state)
    }
}

/// The `$TMPDIR` a `mktemp` call reads: the command's own, else the session's.
fn tmpdir_root(state: &ValidationState) -> Option<PathBuf> {
    match state.vars.get("TMPDIR") {
        Some(BoundValue::Word(text) | BoundValue::Derived(text)) => {
            temp_dir_path(Path::new(text), state)
        }
        Some(_) => None,
        None => temp_dir_path(Path::new(&crate::temp::shell_tmpdir()), state),
    }
}

/// True when a `mktemp` invocation writes its name outside the accepted roots.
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

/// A directory a `mktemp` call creates its name in, when provably under temp.
fn temp_dir_path(raw: &Path, state: &ValidationState) -> Option<std::path::PathBuf> {
    let normalized = crate::tools::path::normalize_path(raw);
    (is_path_under_temp(&normalized, state.ctx) && path_exists_or_created(raw, &normalized, state))
        .then_some(normalized)
}

/// [`temp_dir_path`] for a word the command may have quoted or bound.
fn temp_dir_under_temp(word: &str, state: &ValidationState) -> Option<std::path::PathBuf> {
    temp_dir_path(&resolve_path_word(word, state)?, state)
}

/// A `cd`/`mktemp` target is reachable when the raw path resolves or an `mkdir` made it.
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

/// Resolve a `cd`/`pushd`/`popd` target. pushd/popd always reset fail-closed; only `cd` tracks. A
/// bare `cd`, `cd -P` or an invalid option resets — the cd errors at runtime, so tracking would
/// approve a write in the real CWD.
fn process_cd_words(words: &[&str], cd_idx: usize, verb: &str, state: &mut ValidationState) {
    // Every executed cd/pushd/popd moves the real CWD; construct walkers count it.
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
    // A word after the target is an extra operand: reset fail-closed.
    if words.get(next).is_some() {
        state.cwd = None;
        return;
    }
    // The tracked folder moves only when the change resolves to exactly one known path; an empty,
    // multi-field or unknown expansion leaves it unknown. The raw word is judged: quoting decides
    // whether an empty is a move.
    let Some((path, made_dir)) = cd_target(words[next - 1], state) else {
        state.cwd = None;
        return;
    };
    let normalized = crate::tools::path::normalize_path(&path);
    if !is_path_under_temp(&normalized, state.ctx) {
        // A target outside the accepted roots is tracked only when it exists.
        state.cwd = path.is_dir().then_some(path);
        return;
    }
    // Under a temp root a failed `cd` leaves the CWD one level shallower, where `..` escapes.
    state.cwd =
        (made_dir || path_exists_or_created(&path, &normalized, state)).then_some(normalized);
}

/// The `cd` target as the command determines it, and whether the command made it a directory. A
/// value beginning with `-` is an option, not a target: `cd` lands in the home folder.
fn cd_target(target: &str, state: &ValidationState) -> Option<(std::path::PathBuf, bool)> {
    let (known, origin) = known_word_origin(target, state);
    match known {
        // A quoted empty word is not a move (`cd ""`).
        Known::One(text) if text.is_empty() => state.cwd.clone().map(|cwd| (cwd, false)),
        Known::One(text) if !text.starts_with('-') => {
            let path = resolve_known_path(&text, state)?;
            // The created name reached through a trailing slash or `.`.
            Some((path, origin.is_some_and(|origin| origin.dir)))
        }
        _ => None,
    }
}

/// An `eval` segment evaluates its body in the current shell: decoded (one layer of quotes) and
/// re-parsed + walked as command text — a `cd` inside tracks, a mutator rejects. Unparseable bodies
/// fail closed.
fn handle_eval_body(body_words: &[&str], state: &mut ValidationState) -> Result<(), String> {
    let joined = body_words.join(" ");
    let decoded = if let Some((content, _)) = scan::strip_outer_quotes(&joined) {
        content.to_string()
    } else {
        // Unquoted body: strip quotes so the re-parse sees the words eval would split on.
        let mut s = String::with_capacity(joined.len());
        s.extend(joined.chars().filter(|c| !matches!(c, '\'' | '"')));
        s
    };
    if decoded.trim().is_empty() {
        return Ok(());
    }
    // Each `eval` level spends a share of the walk's nesting budget.
    if state.walk_depth + EVAL_LEVEL_COST > MAX_WALK_DEPTH {
        return Err(too_deep_error(&decoded));
    }
    state.walk_depth += EVAL_LEVEL_COST;
    let walked = parse_and_walk(&decoded, state);
    state.walk_depth -= EVAL_LEVEL_COST;
    walked
}

/// Parse `text` with the bash grammar: `Err` when no parser, `Ok(None)` when no tree.
fn parse_bash(text: &str) -> Result<Option<Tree>, String> {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_bash::LANGUAGE.into())
        .map_err(|_| "failed to initialize the bash parser".to_string())?;
    Ok(parser.parse(text, None))
}

/// Parse `text` with the bash grammar and walk it against `state`.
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

/// Walk one parsed tree against `state`.
fn walk_tree(root: Node, text: &str, state: &mut ValidationState) -> Result<(), String> {
    // The Windows whole-line divergences (a comment, an unquoted `;`, a heredoc) are refused here,
    // once for the whole command string and in every nesting position.
    windows::check_line(root, text, state.ctx.platform)?;
    let mut w = W {
        src: text.to_string(),
        last_start: state.snapshot(),
    };
    walk_node(root, &mut w, state, WalkFlags::default(), Vec::new())
}

/// Record temp directories an approved `mkdir` created, so a later `cd` tracks them.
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
            // Without `-p`, a target is provably created only when its parent exists or was made.
            p.is_dir()
                || state
                    .created_dirs
                    .contains(&crate::tools::path::normalize_path(p))
        }) {
            state.created_dirs.insert(dir);
        }
    }
}

/// The for-loop variable's binding: a temp anchor when every header word is a temp path by its
/// text, else the literals when every field cannot be an option. Each value binds field by field,
/// since an unquoted `$f` splits.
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
        // Every iteration is one field; an option-shaped field leaves the variable unbound.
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

/// The directory every loop word's matches sit in, when all are temp globs: a glob leaves its last
/// component partial, so the match is one segment under that directory. `None` for a glob-free word
/// and for globs in different directories.
fn temp_loop_dir(words: &[String], state: &ValidationState) -> Option<std::path::PathBuf> {
    let mut common: Option<std::path::PathBuf> = None;
    for word in words {
        let glob_at = word.find(['*', '?', '['])?;
        let prefix = &word[..glob_at];
        if prefix.is_empty() {
            return None;
        }
        // A relative word is a literal the loop binds: `for f in a -i` makes `$f` an option.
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

/// Classification of a command verb word: provably literal, or unprovable (fail-closed).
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
    /// A forwarding prefix with informational options never executes the command.
    Informational,
    None,
}

/// First effective command word: after env assignments and the forwarding prefixes
/// (`command`/`builtin`, plus `time` at the head), each prefix's option grammar decides whether the
/// command executes.
///
/// `command`: `-p` (repeatable) and `--` forward, `-v`/`-V` and invalid options are informational.
/// `builtin`: `--` forwards. `time` forwards only as the unquoted first word, outside a `!` list
/// and a condition/case-arm head — every other spelling is the external command. Leading env
/// assignments are valid before the first prefix and after `time`, never after `command`/`builtin`
/// (there a `FOO=bar` word is the command NAME).
fn resolve_verb<'a>(words: &[&'a str], negated: bool) -> VerbResolution<'a> {
    let mut i = 0;
    // Env assignments are valid before the first prefix and after `time`, never after `command`.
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
                // `time` is the reserved word only as the unquoted first word of the FULL segment.
                let Some(past) = consume_time_prefix(words, i, negated) else {
                    return VerbResolution::Verb {
                        idx: i,
                        class: classify_verb_word(w),
                    };
                };
                // `time` consumes at most one `-p`, matched on the RAW word.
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
        // The forwarded verb may itself be a prefix; only `time` takes a command list.
        i = idx;
        if unquoted == "time" {
            let (after, _) = scan_time_operand_head(words, i);
            i = after;
        }
    }
}

/// Consume a forwarding keyword-`time` prefix at `words[i]`, or `None`.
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

/// Scan the head of a forwarding `time` operand: a single `!` negation, then env assignments.
/// Shared by [`resolve_verb`] and heredoc-body binding so the scans cannot drift.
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

/// Classify a verb word as provably literal or unprovable: a balanced-quoted word is literal;
/// anything with `$`, backslashes, brace expansion or unbalanced quotes cannot be normalized —
/// unprovable, fail-closed.
pub(super) fn classify_verb_word(w: &str) -> VerbClass<'_> {
    // Unix-only: this arm widens the accept-set for a single-quoted command word, the spelling the
    // unix engine rewrite uses. On Windows that path is read by [`resolve_unprovable_verb`].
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

/// Resolve a variable-formed command word (`"$BIN"`, `$BIN`, `${BIN}`) to a provably literal name.
/// Only a binding whose value is a single substitution-free word counts.
fn resolve_var_command_word(word: &str, state: &ValidationState) -> Option<String> {
    // Strip one balanced outer quote pair; the rest must be one bare variable reference.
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

/// Resolve a verb word the classifier calls unprovable: on Unix as a variable bound to a literal,
/// on Windows as a cmd.exe command word. `None` keeps the rejection.
fn resolve_unprovable_verb(word: &str, state: &ValidationState) -> Option<String> {
    if state.ctx.platform == ShellPlatform::Windows {
        // The Windows verb key reads a path-qualified, extension-qualified or quoted spelling.
        return windows::verb_key(word);
    }
    resolve_var_command_word(word, state)
}

/// True when the words are exactly one bare substitution span at command position.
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

/// The shared rejection text of the unprovable-verb sites in [`check_words`].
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

/// The backtick-substitution suggestion, per platform: cmd.exe cannot run `$()`.
fn backtick_suggestion(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => "use `$()` instead of backticks, e.g. `echo \"$(ls)\"`.",
        ShellPlatform::Windows => {
            "drop the substitution — cmd.exe runs neither backticks nor `$()`."
        }
    }
}

/// Rebuild the segment text with the word at `idx` replaced by `value`.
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

/// One suggestion text of a rejection row, selected by platform.
type Suggestion = fn(ShellPlatform) -> &'static str;

/// One temp-gated mutator dispatch row.
struct MutatorCheck {
    verbs: &'static [&'static str],
    /// Reject predicate: true when the invocation writes outside temp.
    rejects: Option<fn(&str, &str, &ValidationState) -> bool>,
    /// Rejection reason template with a `{verb}` placeholder.
    rejection: &'static str,
    /// The suggestion pair: the temp-path spelling, then the literal fallback.
    suggestions: (Suggestion, Suggestion),
}

/// A `tee` operand is a path the command OPENS, so a write device is accepted.
fn scratch_rejects(segment: &str, verb: &str, state: &ValidationState) -> bool {
    let outside: fn(&str, &ValidationState) -> bool = if verb == "tee" {
        writes_outside_temp_or_device
    } else {
        writes_outside_temp
    };
    !scratch_paths_under_temp(segment, state, outside)
}

/// True when a temp mutator writes outside temp.
fn temp_rejects(segment: &str, verb: &str, state: &ValidationState) -> bool {
    !temp_mutator_paths_under_temp(segment, verb, state)
}

/// True when the verb's first argument is a help or version request, which a command answers by
/// printing whatever follows; a token further in the line may be an operand.
///
/// Only the git dispatch reads this: every other verb with a write rule is judged on its words
/// alone, because the guard cannot know what a verb's option letters mean on every platform
/// (`mv -h` renames, `tar -h` follows a symlink, `unzip -V` extracts).
fn is_help_or_version(rest: &[&str]) -> bool {
    let Some(token) = rest.first() else {
        return false;
    };
    HELP_VERSION_TOKENS.contains(&shell_word(token).as_str())
}

/// Read-only inspection commands in this platform's own spellings.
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

/// How to name a temp destination in this platform's own shell.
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

/// How to name the directory a `mktemp` call makes its name in.
fn mktemp_hint(platform: ShellPlatform) -> &'static str {
    match platform {
        ShellPlatform::Unix => temp_path_hint(platform),
        ShellPlatform::Windows => {
            "name the daemon temp root as a literal absolute path with `-p DIR` — a `%TMP%`/`%TEMP%` operand is not read here."
        }
    }
}

/// The fallback for a refused write that had a temp grant to lose.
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

/// Temp-gated mutator dispatch, iterated in order.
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

/// A flag-dependent check: reject when `verb` matches and `predicate` holds.
struct FlagCheck {
    verb: &'static str,
    predicate: fn(&str, &ValidationState) -> bool,
    /// The refusal. A row with more than one reason computes which applies.
    rejection: fn(&str, &ValidationState) -> &'static str,
    /// Suggestion text, fixed: a flag row names only the invoked verb.
    suggestion: &'static str,
}

/// Flag-dependent checks: reject commands that use mutation flags.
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

/// Collect the non-flag path-like arguments of a segment, so temp-gated mutators see every real
/// path.
fn non_flag_path_args(segment: &str) -> Vec<String> {
    words_without_redirects(segment).map_or_else(Vec::new, |words| {
        words
            .into_iter()
            .filter(|word| !word.starts_with('-'))
            .map(str::to_string)
            .collect()
    })
}

/// True when a path argument holds a `$` variable that failed to resolve.
fn has_unresolved_var_path(segment: &str, state: &ValidationState) -> bool {
    non_flag_path_args(segment)
        .iter()
        .any(|p| p.contains('$') && resolve_path_word(p, state).is_none())
}

/// True when every path argument of a mutator stays inside a temp root.
fn scratch_paths_under_temp(
    segment: &str,
    state: &ValidationState,
    outside: fn(&str, &ValidationState) -> bool,
) -> bool {
    let paths = non_flag_path_args(segment);
    !paths.is_empty() && paths.iter().all(|path| !outside(path, state))
}

/// True when a temp mutator's path arguments all resolve under temp.
fn temp_mutator_paths_under_temp(segment: &str, first_word: &str, state: &ValidationState) -> bool {
    if first_word == "cp" {
        return cp_destination_under_temp(segment, state);
    }
    scratch_paths_under_temp(segment, state, writes_outside_temp)
}

/// Identify the `cp` destination, or reject the command.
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

/// Where a `cp` destination flag takes its value: the next word or attached.
enum TargetValue<'a> {
    Next,
    Attached(&'a str),
}

/// The `cp` destination flag: `-t`/`--target-directory` on both platforms and, on unix, its GNU
/// abbreviations, `-tDIR` and a cluster carrying `t`. `S` and `Z` take values, so text after either
/// is not a `t`.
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

/// `$'...'`/`$"..."` tokens with backslash escapes are unprovable — flag candidates.
fn is_unprovable_flag_token(part: &str) -> bool {
    (part.starts_with("$'") || part.starts_with("$\"")) && part.contains('\\')
}

/// True when `w` holds a substitution span at a flag-delivering position: the normalized word
/// starts with `-` or with `$`/backtick and holds any span. Literal operands (`file$(echo x)`)
/// never match, and a bare `$var` stays exempt because temp variables must stay usable as flag
/// values; the `${var}` spelling is NOT exempt (`curl http://x/${port}/` rejects, `$port` allows) —
/// an accepted asymmetry.
fn substitution_could_form_flag(w: &str, p: &str) -> bool {
    debug_assert_eq!(p, shell_word(w));
    (word_has_substitution(w) && (p.starts_with('-') || p.starts_with(['$', '`'])))
        || unquoted_span_could_field_split_flag(w)
}

/// True when an UNQUOTED `$(...)`/backtick/`${...}` span in `w` could field-split a standalone flag
/// at runtime. A span provably echoing one whitespace-free field cannot create a boundary; any
/// unprovable span fails closed.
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
    /// Fixed literal text (or a substitution body that provably echoes plain tokens).
    Lit(String),
    /// An unprovable expansion: its output can be ANY string.
    Any,
}

/// Decompose `w` into literal parts and substitution spans. A body that provably echoes plain
/// tokens folds to its fixed output; everything else is [`WordPart::Any`].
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

/// True when `c` is a safe echo-fold char: alphanumeric plus a fixed punctuation set.
fn is_safe_echo_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(c, '_' | '.' | '/' | '+' | ':' | '@' | '%' | '=' | ',' | '-')
}

#[derive(Clone, Copy)]
enum EchoDashes {
    /// Reject `-`-prefixed tokens (they could be `echo` flags).
    Reject,
    /// Allow `-`-prefixed literal tokens (`echo -i` must fold).
    Allow,
}

/// Fold a substitution BODY to its provable `echo` output; `None` when unprovable.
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

/// True when a substitution word `w` could expand to a mutation token at a fixed-token gate. ANY
/// unprovable span makes the output arbitrary and an unquoted expansion field-splits, so the token
/// can be its own argv word. Runs on the RAW word.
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

/// True when `w` contains a bare `$name` expansion; its value is unprovable.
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

/// True when `w` could deliver a mutation flag at a fixed-dictionary flag position: a substitution
/// word that could form a flag, or a word-start bare `$var`. Fail-closed; a MID-word bare var that
/// field-splits a flag escapes — accepted residual.
fn unprovable_flag_word(w: &str, p: &str) -> bool {
    debug_assert_eq!(p, shell_word(w));
    substitution_could_form_flag(w, p) || (contains_bare_var(w) && p.starts_with(['$', '`']))
}

/// True when a substitution word could expand to `token` or holds a bare `$var`.
fn word_could_form_token_or_bare_var(w: &str, token: &str) -> bool {
    word_could_form_token(w, token, "") || contains_bare_var(w)
}

/// True when `w` holds any expansion the fixed-dictionary gates fail closed on.
fn word_has_unprovable_expansion(w: &str) -> bool {
    word_has_substitution(w) || contains_bare_var(w)
}

/// True when any single-dash token in `command` holds a char from `mutation`, cluster-aware (`-df`,
/// `-wt`). `value_taking` chars consume the rest of their token; a word that could deliver a char
/// via substitution or `$var` fails closed.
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

/// Is `w` a `sed` in-place flag candidate at the flag position? A word that could reach argv as
/// `-i`/`-I`/`--in-place` counts, whether or not its value can be resolved; [`sed_verdict`] pairs
/// it with [`sed_flag`]'s slot model. A word the command itself determines is judged by its value,
/// so only an unprovable word is judged here, by what it could become (`sed -n "$(grep -n pat
/// f),+25p" file` could be `-i` with that affix as its backup suffix, so it stays refused).
fn sed_inplace_candidate(w: &str, state: &ValidationState) -> bool {
    // Unix only: cmd.exe expands no `$`.
    if state.ctx.platform == ShellPlatform::Unix && !matches!(known_word(w, state), Known::Unknown)
    {
        return false;
    }
    let p = shell_word(w);

    if p.starts_with('-') {
        // A substitution anywhere in a dash-word could hide `-i` (`-$(echo i)`).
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

    // Field-split capability: an unquoted expansion could split a standalone flag into argv.
    let fully_quoted = scan::strip_outer_quotes(w).is_some_and(|(inner, _)| inner.len() < w.len());
    if !fully_quoted && (unquoted_span_could_field_split_flag(w) || contains_bare_var(w)) {
        return true;
    }

    // Whole-word substitution with a provable value: fold it and re-apply the flag test.
    if let Some(folded) = sed_whole_word_substitution_fold(w) {
        return literal_word_is_inplace_flag(&shell_word(&folded));
    }

    // An unprovable whole-word substitution could BE `-i` — reject.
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
            // What is left is unset or inherited and could BE `-i`.
            return true;
        }
        if is_pure_special_var(inner) {
            return true; // `"$@"`/`"$*"`/`"$?"`… — value unprovable (`set -- -i`)
        }
        if scan::substitution_span(inner, 0).is_some_and(|(_, end)| end == inner.len()) {
            return true; // pure `"$(...)"`/backtick: value unprovable
        }
        // Literal affixes around a LEADING expansion: a provable literal echo keeps the word an
        // operand; any other producer's output could be `-i` plus a suffix, and an unbound bare
        // variable stays an operand only when its affix starts an address.
        if let Some((name, rest)) = leading_bare_var(inner) {
            // A binding the judgement could not resolve is unprovable and could be dash-leading.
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
                // The fold is a literal field prefix, so the plain flag test applies.
                Some(folded) => literal_word_is_inplace_flag(&format!("{folded}{rest}")),
                // Any other producer's output is unprovable.
                None => true,
            };
        }
        return false; // no leading expansion: the word cannot become dash-leading
    }

    false
}

/// `Some(NAME)` when `s` (quote-stripped) is exactly one variable reference, else `None`.
fn pure_var_name(s: &str) -> Option<&str> {
    let rest = s.strip_prefix('$')?;
    let name = match rest.strip_prefix('{') {
        Some(braced) => braced.strip_suffix('}')?,
        None => rest,
    };
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .then_some(name)
}

/// True when `s` is exactly one special parameter — unprovable.
fn is_pure_special_var(s: &str) -> bool {
    s.strip_prefix('$').is_some_and(|rest| {
        !rest.is_empty()
            && rest.len() <= 2
            && rest
                .chars()
                .all(|c| matches!(c, '@' | '*' | '?' | '$' | '!' | '#' | '0'..='9'))
    })
}

/// Split `s` into a leading bare variable reference and the literal remainder.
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

/// True when `s` shape-provably starts a sed address/range — a first char that can never begin a
/// flag: digit, `,`, `/`, `+`, `'`, `{`. `$` is excluded (last-line address and variable prefix).
fn sed_affix_starts_address(s: &str) -> bool {
    s.starts_with(|c: char| c.is_ascii_digit() || matches!(c, ',' | '/' | '+' | '\'' | '{'))
}

/// Fold a whole-word substitution to its provable output, or `None`.
fn sed_whole_word_substitution_fold(w: &str) -> Option<String> {
    let inner = scan::strip_outer_quotes(w).map_or(w, |(c, _)| c);
    let (body, end) = scan::substitution_span(inner, 0)?;
    if end != inner.len() {
        return None; // not a whole-word substitution (trailing literal after close)
    }
    sed_echo_fold(body)
}

/// Fold one substitution BODY to its provable `echo` output.
fn sed_echo_fold(body: &str) -> Option<String> {
    echo_token_fold(body, EchoDashes::Allow)
}

/// Why a `sed` spelling may write outside temp, or `None` when it may not.
///
/// [`SedFlag`] resolves the slots and the in-place flag; [`sed_inplace_candidate`] adds the words
/// the guard cannot resolve. BSD takes a bare `-i`'s next word as the suffix, GNU as the script.
fn sed_verdict(command: &str, state: &ValidationState) -> Option<&'static str> {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    let verb_idx = super::find_first_command_word_index(&parts)?;
    let parts = &parts[verb_idx + 1..];
    // An ambiguous long option could take a value or supply the script: refuse.
    let Some(flags) = parts
        .iter()
        .map(|part| sed_flag(part, state))
        .collect::<Option<Vec<SedFlag>>>()
    else {
        return Some(SED_UNRESOLVED_WHY);
    };
    // The script's own commands count: `w`/`W` write a file and `e` runs a command.
    if sed_script_writes(parts, &flags, state) {
        return Some(SED_SCRIPT_WHY);
    }
    // In-place flag position: a word [`SedFlag`] resolved as the flag, or one that could reach argv
    // as one — any single-dash flag containing `i`/`I`, or an abbreviated `--in-place[=SUFFIX]`.
    let i_pos = parts.iter().enumerate().position(|(i, part)| {
        flags[i].in_place != InPlace::None || sed_inplace_candidate(part, state)
    })?;
    // The slot accounting is a unix reading; cmd.exe keeps the absolute-path collection.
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
    // A flag the command carries is reported; a word that could expand to one is not.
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

/// True when a `sed` spelling's script writes a file or runs a command: the `w`/`W`/`e` commands,
/// the `w`/`e` flags of `s`, and a script file (`-f`), which the guard cannot read.
fn sed_script_writes(parts: &[&str], flags: &[SedFlag], state: &ValidationState) -> bool {
    // An explicit script anywhere makes every operand a file.
    let explicit = flags.iter().any(SedFlag::supplies_script);
    // A bare `-i` takes the next word as its suffix on BSD and not on GNU: both are judged.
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
        // A non-flag word is the positional script unless `-e`/`-f` supplies one.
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
        // A bare `-i` may have taken this word as its backup suffix.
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

/// How strictly a word in a script position is read.
#[derive(Clone, Copy)]
enum Reading {
    Exact,
    Lenient,
}

/// True when the script `word` writes a file or runs a command. An undetermined word under
/// [`Reading::Exact`] may be one, so it refuses; in a suffix position the next word carries the
/// script.
fn sed_script_word_writes(word: &str, state: &ValidationState, reading: Reading) -> bool {
    match known_word(word, state) {
        Known::One(script) => sed_script_commands_write(&script, reading),
        Known::Many(fields) => fields
            .iter()
            .any(|field| sed_script_commands_write(field, reading)),
        Known::Unknown => {
            // An undetermined word in the script position is the script itself — it may write.
            !matches!(reading, Reading::Lenient) && !sed_inplace_candidate(word, state)
        }
        Known::Empty => false,
    }
}

/// True when a `sed` script writes a file or runs a command: the `w`/`W`/`e` commands and the
/// `w`/`e` flags of `s`. A script the scanner cannot follow counts under [`Reading::Exact`].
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
            // `s/…/…/flags`: the `w` and `e` flags write and execute.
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
            // The rest of the line is the command's own text.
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
            // Not a command this scanner knows: sed rejects the script, so it writes nothing.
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

/// The index after the delimiter-terminated run at `start`, `None` when unterminated.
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

/// The index after a sed address at `i`, `None` when none starts there.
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

/// The `sed` refusal names the rule it is about.
fn sed_rejection(command: &str, state: &ValidationState) -> &'static str {
    sed_verdict(command, state).unwrap_or(SED_FLAG_WHY)
}

/// The pre-slot operand collection cmd.exe keeps.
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

/// The words after the in-place flag that a reading writes: `extra_slots` is how many non-flag
/// words it spends before the first file, plus the positional script unless `-e`/`-f` supplies it.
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

/// What one `sed` word supplies, read from the first letter that decides its cluster: `e`/`f`
/// supply the script, `l` takes a value, `i`/`I` end it with the flag's own suffix.
#[derive(Default)]
struct SedFlag {
    /// The word reaches argv as an option — as written, or as its bound value.
    option: bool,
    script: SedScript,
    /// The in-place flag the word carries.
    in_place: InPlace,
    /// The word takes the next word as its value (a bare flag only).
    takes_next: bool,
}

/// The in-place flag a word carries, and whether its suffix is attached.
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum InPlace {
    #[default]
    None,
    /// `-i`/`-I`/`--in-place` alone: BSD reads the next word as the suffix.
    Bare,
    /// The suffix is attached (`-i.bak`, `--in-place=.bak`).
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
    /// The script is carried inside the word.
    Attached(String),
    /// The script is the following word.
    Next,
    /// The script lives in a file (`-f`), whose text the guard cannot read.
    File,
}

/// The GNU `sed` long options: `(name, supplies the script, takes a value)`. An abbreviation
/// resolves only against a complete table — `--exp` is `--expression`.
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

/// The one option in `names` that `name` spells exactly or abbreviates uniquely.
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

/// Resolve a long option against a complete `table` of `(name, first, second)`.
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

/// `None` for a `sed` long option the table cannot resolve (ambiguous or unknown).
///
/// The slot model: which word reaches argv as an option and what it supplies. The in-place-flag
/// possibility is [`sed_inplace_candidate`]'s judgement.
fn sed_flag(raw: &str, state: &ValidationState) -> Option<SedFlag> {
    let known = known_word(raw, state);
    // A word expanding to several fields puts them in argv one by one, so one can be the flag.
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
        // Ambiguous, or absent from the complete table: refuse.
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
    // `word` cannot start with `--` here: resolved above.
    let Some(cluster) = word.strip_prefix('-') else {
        return Some(SedFlag::default());
    };
    if cluster.is_empty() {
        return Some(SedFlag::default()); // a lone `-` is a file operand
    }
    // The deciding letter is the first of `e`/`f`/`l`/`i`/`I`, read as written.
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

/// Check if `awk -i inplace` is present.
fn has_inplace(command: &str, _state: &ValidationState) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    parts.windows(2).any(|w| {
        let p0 = shell_word(w[0]);
        let p1 = shell_word(w[1]);
        // A bare `$var` with a pinned prefix stays allowed; one that could expand fails closed.
        let bare_operand = contains_bare_var(w[1]) && {
            let prefix = &p1[..p1.find('$').unwrap_or(p1.len())];
            prefix.is_empty() || "inplace".starts_with(prefix)
        };
        (p0 == "-i" || word_could_form_token_or_bare_var(w[0], "-i"))
            && (p1 == "inplace" || word_could_form_token(w[1], "inplace", "") || bare_operand)
    })
}

/// Resolve the `of=` operand of `w` when the whole word is provable.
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

/// Check if `dd of=...` writes outside temp. Every `of=` operand is evaluated (GNU dd honors the
/// last), so an unprovable value or a bare `$var` that could field-split one fails closed.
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

/// Curl short flags that take a value: their attached values consume the rest.
const CURL_VALUE_TAKING: &[char] = &[
    'A', 'b', 'c', 'C', 'd', 'D', 'e', 'E', 'F', 'H', 'h', 'K', 'm', 'P', 'Q', 'r', 't', 'T', 'u',
    'U', 'w', 'x', 'X', 'y', 'Y', 'z',
];

/// Output-flag family for one tool.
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

/// What a long output option does: names a file, a directory, or writes to CWD.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputLong {
    File,
    Dir,
    AlwaysBlocked,
}

/// Resolve a long option against the gate's output options by unique abbreviation.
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

/// True when an output flag's value writes outside temp.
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

/// Check if a curl/base64-style command writes outside temp. Every output flag is evaluated:
/// `-O`/`--remote-name*` always write to CWD, `-o`/`--output` are temp-gated.
fn has_output_mutation(command: &str, state: &ValidationState, spec: &OutputFlagSpec) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);

    // A substitution word could deliver an output flag — fail closed.
    if parts
        .iter()
        .any(|w| substitution_could_form_flag(w, &shell_word(w)))
    {
        return true;
    }

    // `--output-dir` only places a file `-o` names, so it is judged once one is seen.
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
                    // The directory is opened under, so a write device there writes nothing either.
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
    // ANSI-C `$'...'` tokens with escapes are unprovable flag candidates.
    if parts.iter().any(|p| is_unprovable_flag_token(p)) {
        return true;
    }

    // Single-dash forms, standalone or clustered (`-so`, `-OJ`, quoted `'-so'`).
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

/// Check if curl writes outside temp.
fn has_curl_mutation(command: &str, state: &ValidationState) -> bool {
    has_output_mutation(command, state, &CURL_OUTPUT_FLAGS)
}

/// Check if `wget` writes outside temp: `-O`/`--output-document` and `-P`/`--directory-prefix` are
/// allowed under temp, and `-`/a device writes nothing. Without an output flag wget writes to CWD.
fn has_wget_mutation(command: &str, state: &ValidationState) -> bool {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);

    if parts
        .iter()
        .any(|w| substitution_could_form_flag(w, &shell_word(w)))
    {
        return true;
    }

    // A log file (`-o`/`--output-file`, `-a`) is another place wget opens; an attached value counts
    // too. cmd.exe keeps its reading: a flag is its own word, matched exactly.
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

    // Unix keeps the last value, unless it is stdout or a device.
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

    // No output flag → wget writes to CWD.
    true
}

/// What a `wget` long output option names.
#[derive(Clone, Copy)]
enum WgetOutput {
    /// A log file.
    Log,
    /// The downloaded document.
    Document,
    /// The directory the document is placed in.
    Dir,
}

/// `wget`'s long output options, resolved by unique abbreviation on unix.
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

/// The `wget` short flags whose value is the rest of the cluster.
const WGET_VALUE_SHORT: &[char] = &[
    'e', 'i', 'l', 'o', 'O', 'P', 't', 'T', 'U', 'w', 'Y', 'A', 'R', 'D', 'I', 'X', 'B', 'Q',
];

/// Every value of a `wget` short flag `letter`, attached or as the next word, including inside a
/// boolean cluster. With `allow_attached` off (cmd.exe) only the next word is read.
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

/// Non-operation tar flags (format/output modifiers).
const TAR_SAFE_CHARS: &[char] = &['v', 'f', 'z', 'j', 'J'];

/// Long options that execute programs or mutate archives even in list mode. The generic
/// fall-through must never see these; GNU abbreviations match down to four characters.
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

/// Benign long options that are prefixes of [`TAR_EXEC_LONG_OPTIONS`] and must fall through.
const TAR_BENIGN_LONG_OPTIONS: &[&str] = &["--checkpoint"];

/// What one `tar` spelling names.
#[derive(Default)]
struct TarSpelling {
    /// Operation letters, in order.
    operations: Vec<char>,
    /// The archive `-f`/`--file` points at.
    archive: Option<String>,
    /// The archive was attached to the `f` in the same cluster (`-tf-`) — never accepted.
    archive_attached: bool,
    /// A long option runs a program or rewrites the archive.
    exec: bool,
    /// A short flag that consumes the next word (`-C`, `-T`, `-X`, `-b`, `-H`).
    value_short: bool,
}

/// Parse a `tar` command line for the list-only check.
fn tar_spelling(command: &str, state: &ValidationState) -> Option<TarSpelling> {
    let parts: Vec<&str> = scan::split_words_keeping_substitutions(command);
    // Locate the tar verb: the first word whose shell-delivered form is `tar` or ends with `/tar`.
    // A drive-letter spelling loses its backslashes in the bash parse, so the check refuses.
    let verb_idx = parts.iter().position(|w| {
        let p = shell_word(w);
        p == "tar"
            || p.ends_with("/tar")
            || (state.ctx.platform == ShellPlatform::Windows
                && windows::verb_key(&p).is_some_and(|key| key == "tar"))
    })?;
    let mut spelling = TarSpelling::default();
    // Only the unix list-mode check reads the archive; cmd.exe keeps its `-f`-as-format reading.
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
        // A dash cluster, or the BSD/GNU dash-less one right after the verb.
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

/// True when tar is list-only, dash-less clusters included. This is the **whitelist** for
/// [`is_tar_mutating`]'s negative detection: add new safe operations here.
fn is_tar_list_only(spelling: &TarSpelling) -> bool {
    !spelling.exec
        && !spelling.value_short
        && !spelling.archive_attached
        // A list whose `-f` value looks like an option keeps its historical refusal.
        && !spelling
            .archive
            .as_deref()
            .is_some_and(|archive| archive.starts_with('-') && archive != "-")
        && !spelling.operations.is_empty()
        && spelling.operations.iter().all(|c| *c == 't')
}

/// True when `tar` is mutating.
///
/// # Negative detection
///
/// tar combines short flags (`-xvf`, `-czf`), so enumerating mutating flags is impractical:
/// anything not explicitly list-only is mutating.
fn is_tar_mutating(command: &str, state: &ValidationState) -> bool {
    let Some(spelling) = tar_spelling(command, state) else {
        return true;
    };
    !is_tar_list_only(&spelling)
}

/// True when `base64` writes output outside temp.
fn has_base64_mutation(command: &str, state: &ValidationState) -> bool {
    has_output_mutation(command, state, &BASE64_OUTPUT_FLAGS)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RefLongKind {
    /// List-mode trigger — bare positionals become patterns.
    List,
    /// Value-taking option (`--sort`); NOT a list trigger (a bare word after it creates a ref).
    Value,
}

/// Collapsed `git branch`/`git tag` long-option table: list-mode triggers, the value-taking
/// `--format`/`--sort` and the tag verify flag. Every other long option is unknown (fail-closed),
/// so a following bare word rejects.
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
    // `--verify` is tag-only; on branch it is unknown (create-active).
    let mut matches = GIT_REF_LONG_OPTS
        .iter()
        .filter(|(name, _)| name.starts_with(base) && !(sub == "branch" && *name == "--verify"));
    let first = matches.next()?;
    if matches.next().is_some() {
        return None; // ambiguous within the table — fail closed
    }
    Some(first.1)
}

/// Rejection for a git subcommand that mutates.
fn git_mutation_rejection(subcommand: &str) -> String {
    format!(
        "⚠️ Read-only mode: `git {subcommand}` is not allowed — it mutates.\n\
         Suggestion: inspect state with read-only git commands instead \
         (e.g. `git status`, `git log`, `git diff`, `git show`)."
    )
}

/// Check `git branch`/`git tag` with the collapsed rule set.
fn check_git_ref_subcommand(subcommand: &str, sub: &str) -> Result<(), String> {
    let words = scan::split_words_keeping_substitutions(subcommand);
    let mut list = false;
    let mut verify = false;
    let mut saw_name = false;
    let mut consume_next = false;
    for raw in words.iter().skip(1) {
        let w = shell_word(raw);
        // A substitution/bare-`$var` word is unprovable — fail closed.
        if unprovable_flag_word(raw, &w) {
            return Err(git_mutation_rejection(subcommand));
        }
        // Name-less mutations (`-u`, `--unset-upstream`) — invisible to the bare-name rule.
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
            // Short cluster: `l` lists, `v` (tag) verifies; an unknown short stops the scan.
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
        // Unknown/ambiguous long options are skipped; only a FOLLOWING bare word is a ref name.
    }
    if verify || list || !saw_name {
        return Ok(());
    }
    Err(format!(
        "⚠️ Read-only mode: `git {subcommand}` is not allowed — it names a {sub} ref, which creates or modifies it.\n\
         Suggestion: use `git {sub} --list` or `git {sub} --merged` to list existing {sub}es read-only."
    ))
}

/// For a matched git subcommand, check for mutation verbs.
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

/// Extract the subcommand: skip env assignments, the `git` word and global flags.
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

/// Exec-flag blocks across the whole command: any token longer than 2 that prefixes a blocked flag
/// rejects. `--filter` shadows `--filters`; `--text` is benign on the diff family and grep.
const GIT_EXEC_LONG_FLAGS: &[&str] = &[
    "--ext-diff",
    "--textconv",
    "--show-signature",
    "--filters",
    "--upload-pack",
    "--exec",
    "--receive-pack",
];

/// Subcommands where git resolves exact `--text` to the benign `-a/--text`.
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

/// Subcommand-scoped exec flags (`-O`, the help viewers).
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

/// Reject `--output` on any git subcommand and a variable operand that could expand into one.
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
    // A variable operand is refused only when unknown or option-shaped: `git log $c` with `c=HEAD`
    // names a revision, `git log --$c` can become `--output=/etc/x`.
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

/// True when a git operand is an expansion whose value is unknown or `-`-leading.
fn git_operand_could_be_option(word: &str, state: &ValidationState) -> bool {
    if !contains_bare_var(word) && !word_has_substitution(word) {
        return is_unprovable_flag_token(word);
    }
    // Unix only: cmd.exe expands no `$`.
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

/// Reject git invocations that can execute programs through flag/config/env channels invisible to
/// the subcommand allowlist. Runs FIRST. Config-injecting globals (`-c`, `--config-env`) and the
/// repo-redirect globals (`--git-dir`, `--work-tree`) reject.
fn check_git_exec_vectors(trimmed: &str) -> Result<(), String> {
    let words = scan::split_words_keeping_substitutions(trimmed);
    let Some(git_idx) = super::find_first_command_word_index(&words) else {
        return Ok(());
    };
    // Env bindings before `git` — catches `env`/`sudo`-wrapped forms.
    for w in &words[..git_idx] {
        if super::is_env_assignment(w) {
            check_git_env_binding(w)?;
        }
    }
    // Global-region flags between `git` and the subcommand: `git log -c` lives in the subcommand
    // region and stays allowed. `-c` injects config that executes programs; long globals redirect
    // the repo or inject config.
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
        // GNU abbreviations (`--git-di=/evil`) resolve to the protected options.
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

/// Phase-3 read-only git rules: `stash show`, `config` read forms, `rebase --show-current`,
/// `submodule status`. `Some(result)` on a match, `None` to fall through.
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

    // Exec-vector scan FIRST — before the extension allowlist.
    check_git_exec_vectors(trimmed)?;

    if subcommand.is_empty() || subcommand == "git" {
        return Ok(());
    }

    // `--output` file-write vector — before the extension allowlist.
    check_git_output_flag(trimmed, &subcommand, state)?;

    if let Some(result) = check_git_read_only_extensions(trimmed, &subcommand) {
        return result;
    }

    // git subcommands that always write — rejected regardless of flags.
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
            // hash-object -w writes the object; `-t` is value-taking, so `-tw` is `-t w`.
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

/// `git notes` reads in `list`/`show`; every other operation mutates.
fn check_git_notes(subcommand: &str, state: &ValidationState) -> Result<(), String> {
    // The list/show allowance is a unix reading.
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

    /// Hermetic test context: the workspace root is a fixed absolute path outside every temp root,
    /// since a `tempfile::tempdir()` fixture would lie inside the allowed roots, making a
    /// workspace-write assertion impossible. Pinned to [`ShellPlatform::Unix`] whatever the host —
    /// the roots and variables stay host-derived on purpose, so the battery targets the unix hosts
    /// it is written for.
    fn test_ctx() -> CheckContext {
        CheckContext {
            workspace_root: std::path::PathBuf::from("/__mahbot_readonly_test_ws__"),
            temp_roots: crate::tools::path::allowed_temp_roots(),
            // Match the session shell env — the single source production reads.
            temp_vars: crate::temp::shell_temp_vars(),
            platform: ShellPlatform::Unix,
            bsd_mktemp: BSD_MKTEMP,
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

    #[test]
    fn empty_whitespace_and_unknown() {
        let cases = [
            ("", true),
            ("   ", true),
            ("some_obscure_tool --flag", true),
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

    /// Every branch/tag creation and mutation vector from the git 2.50.1 tables rejects.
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

    /// Mutation flags in later positions are caught; a bare-word remote verb is allowed.
    #[test]
    fn git_mutation_in_later_position() {
        let cases = [
            ("git branch --sort=-committerdate -d", true), // git errors at runtime — safe
            // branch: --delete in position 2.
            ("git branch --sort=-committerdate --delete feature", false),
            ("git tag -l v1.* --delete", true), // git errors (list + delete conflict) — safe
            // tag: -d in position 2.
            ("git tag -l v1.* -d", true), // git errors (list + delete conflict) — safe
            // remote: "add" after a safe sub-subcommand is a remote name, not a verb.
            ("git remote show add", true),
            // remote: a bare-word verb after a flag is the first non-flag argument — rejected.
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
            // combined short-flag clusters.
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
            // every output flag is evaluated: a later outside-temp flag rejects (fail-closed).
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
            // exec/mutating long options reject in list mode.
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
            // an all-safe dash-less cluster stays rejected: not provably list.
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
            // base64: the last output flag wins; any outside-temp write rejects (also --output=).
            ("base64 --output /tmp/x -o out file", false),
            ("base64 -o out --output /tmp/x file", false), // fail-closed over-rejection
            ("base64 -o /tmp/x --output /tmp/y file", true),
            ("base64 --output=/tmp/x file", true),
            ("base64 --output=out file", false),
        ];

        run_cases(&cases);
    }

    /// Print-mode operands are not mistaken for the in-place flag.
    #[test]
    fn sed_print_mode_regressions() {
        let cases = [
            ("sed -n '1,25p' \"$D/src/lib.rs\"", true),
            // a pure quoted expansion could BE the flag.
            ("sed \"$(echo -i)\" 's/a/b/' file", false),
            ("sed \"$(printf '%s' -i)\" 's/a/b/' file", false),
            ("sed -e \"$(grep x file)\" file", false),
            ("sed \"$X\" 's/a/b/' file", false),       // unbound
            ("sed 's/a/b/' \"$f\"", false),            // unbound operand
            ("X=-i; sed \"$X\" 's/a/b/' file", false), // bound to the flag
            ("X=-n; sed \"$X\" file", true),           // bound, provably not -i
            ("F=file.txt; sed 's/a/b/' \"$F\"", true), // bound literal operand
            // a flag-leading bound value makes the whole word the flag.
            ("D=-i; sed -n '1,25p' \"$D/src/lib.rs\"", false),
            ("D=/tmp/x; sed -n '1,25p' \"$D/src/lib.rs\"", true),
            ("sed \"$(echo -i)foo\" file", false),
            // a dash-led literal affix is the flag when the leading expansion yields empty.
            ("D=$(echo -i); sed -n '1,25p' \"$D/src/lib.rs\"", false),
            ("sed \"$(echo)-i\" file", false),
            ("sed \"$D-i\" file", false),
            ("D=$(mktemp -d); sed -n '1,25p' \"$D/src/lib.rs\"", true),
            ("D=-i; sed -n '1,25p' \"${D}/src/lib.rs\"", false),
            // a leading substitution is tolerated only as a provable literal echo.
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
            // an empty-bound var behaves like unbound: an address affix stays an operand.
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

    /// Parse errors and grammar-gap shapes fail closed.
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

    /// Heredoc marker-line tails execute and are validated.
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

    /// Substitutions in declaration/unset children execute and are validated. Bash expands ALL
    /// substitutions before ANY assignment applies, so an earlier binding cannot mask a later one.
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
            // Bash expands with the pre-binding state: earlier bindings do not leak in.
            ("export MYTMP=/tmp x=$(touch $MYTMP/f)", false),
            ("export TMPDIR=/tmp x=$(touch $TMPDIR/f)", true),
            ("unset TMPDIR", true),
            ("export TMPDIR=/tmp", true),
            ("declare x=1", true),
            ("export A=1 B=2", true),
        ];
        run_cases(&cases);
    }

    /// Heredoc body and marker-line substitutions expand BEFORE the owning command runs, so they
    /// validate against its start state — a cd-owning heredoc cannot smuggle writes via the post-cd
    /// cwd. The body expands AFTER the command's VAR=value assignments apply, while an
    /// assignment-only owner applies them before both. A `|`-glued member forks at pipeline start,
    /// the `&&`/`||` tail runs after the command (post-cd temp writes stay allowed).
    #[test]
    fn cd_owning_heredoc_state() {
        let cases = [
            // Body/marker-line substitutions and the marker-line redirect expand pre-cd.
            ("cd /tmp <<EOF\n$(rm -rf .)\nEOF", false),
            ("cd /tmp <<EOF\n$(touch rel)\nEOF", false),
            ("cd /tmp <<EOF\n$(mkdir x)\nEOF", false),
            ("cd /tmp <<EOF\n$(rm -rf x)\nEOF", false),
            ("cd /tmp <<EOF\n$(echo hi > wsfile)\nEOF", false),
            ("cd /tmp <<EOF > rel\nbody\nEOF", false),
            // A `|`-glued member forks at pipeline start: `rm f` runs in the pre-cd cwd.
            ("cd /tmp <<EOF | rm f\nbody\nEOF", false),
            ("cd /tmp <<EOF | touch /tmp/f\nbody\nEOF", true),
            // Body substitutions see the command's assignments; marker-line words do not.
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
            // Construct-owning redirects open at the CONSTRUCT's start.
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
            // An assignment-only owner binds before the body expands and the redirect opens.
            ("TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF", false),
            (
                "cd /tmp && TMPDIR=/etc <<EOF\n$(touch $TMPDIR/x)\nEOF",
                false,
            ),
            ("TMPDIR=/etc <<EOF > \"$TMPDIR/f\"\nbody\nEOF", false),
            ("TMPDIR=/tmp/xyzzy <<EOF > \"$TMPDIR/f\"\nbody\nEOF", true),
            ("TMPDIR=/tmp/xyzzy <<EOF\n$(touch $TMPDIR/x)\nEOF", true),
            ("A=1 B=2 <<EOF > /tmp/f\nbody\nEOF", true),
            // Substitution bodies run in subshells: their cds must not shift the redirect state.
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

    /// Substitutions in redirect nodes execute and are validated.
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

    /// The source-span re-join: unbraced expansions split by the parser merge back.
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

    /// Declaration/unset temp bindings: `export TMPDIR=/etc` poisons.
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

    /// Every delegating shell prefix (one that forwards its arguments as a command) dispatches for
    /// read-only validation; non-delegating builtins (`cd`, `pushd`, `popd`, `export`, `source`,
    /// `.`) are excluded. Three scenarios per prefix: `rm file` must be rejected, `git push` must
    /// be rejected (no prefix may mask the git command word), `git status` must be allowed.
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
    /// Git exec vectors reject even on allowlisted subcommands.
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

    /// The product's own binary runs only its read-only forms, each named in full; a bare launch,
    /// the chrome frontend, the writing and producing families are refused. Words after the verb
    /// match positionally.
    #[cfg(unix)]
    #[test]
    fn product_binary_runs_only_its_read_only_forms() {
        let cases = [
            ("mahbot", false),
            ("mahbot paused", false),
            ("mahbot chrome status", false),
            ("mahbot users add-user --name bob", false),
            ("mahbot workspace pause", false),
            // `agents` dispatches work and drives the agents it reaches.
            ("mahbot agents dispatch --message 'go do it'", false),
            (
                "mahbot agents dispatch --addressee manager --place proj --message hi",
                false,
            ),
            ("mahbot agents stop --agent w-1", false),
            ("mahbot bench-openrouter", false),
            // `users` and `agents` writing operations carry the owner's authority.
            ("mahbot users grant-tool --user x --tool y", false),
            (
                "mahbot agents create-custom-role --name r --prompt p",
                false,
            ),
            // They run the assistant's own tools, making files with the owner's account.
            ("mahbot edit create --format pdf --output-dir /tmp", false),
            (
                "mahbot edit replace --path /tmp/x.txt --old-string a --new-string b",
                false,
            ),
            // The reader reaches any path with the owner's authority.
            ("mahbot read --path /tmp/x.txt", false),
            // `ask` buys a model request.
            ("mahbot ask --turn user:hi", false),
            // `chat` sends as the user or to the user; only the owner's history and state read.
            ("mahbot chat send as --user admin hi", false),
            ("mahbot chat send to --user admin hi", false),
            ("mahbot chat", false),
            ("mahbot chat history --user bob", false),
            ("mahbot chat state --user=bob", false),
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

    /// `ask` spends money and reaches the network; its help is still free text.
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

    /// A read-only shell may read only the owner's chat, never another account's.
    #[test]
    fn chat_reads_only_the_owners_chat() {
        let ctx = test_ctx();
        ok("mahbot chat history");
        ok("mahbot chat history --user admin");
        ok("mahbot chat state --user=admin");
        for cmd in [
            "mahbot chat history --user bob",
            "mahbot chat history --user=bob",
            "mahbot chat state --user alice",
            "mahbot chat state --user=alice",
            "mahbot chat history --user admin --user bob",
        ] {
            let reason = check_command(cmd, &ctx).expect_err("another account's chat is refused");
            assert!(reason.contains("only the owner's chat"), "{reason}");
        }
    }

    /// `chat send` is refused even with a trailing help token, which its parser takes as text.
    #[test]
    fn chat_send_is_refused_even_with_a_trailing_help_token() {
        for cmd in [
            "mahbot chat send as hi -h",
            "mahbot chat send as --user admin hi --help",
            "mahbot chat send to probe -h",
            "mahbot chat send as hi -V",
            "mahbot chat send to hi --version",
            "mahbot chat send as --user bob hi -h",
        ] {
            assert_rejected(cmd);
        }
        ok("mahbot chat -h");
        ok("mahbot chat --help");
        ok("mahbot chat history -h");
    }

    /// Every fixed heredoc pattern and its mutating sibling.
    #[test]
    fn heredoc_acceptance() {
        let cases = [
            // A write right after the terminator must not escape scanning.
            ("cat <<EOF\nbody\nEOF\ntouch workspace_file", false),
            ("cat <<EOF\nbody\nEOF\ntouch /tmp/scratch_file", true),
            // A write on the delimiter line must be scanned.
            ("cat <<EOF > workspace_file", false),
            ("cat <<EOF > /tmp/out", false), // unterminated heredoc — parser error, fail-closed
            // Mutator-shaped text in the body is literal — allowed.
            ("cat <<EOF\nrm -rf /tmp\nEOF", true),
            ("cat <<EOF\ncat > workspace_file\nEOF", true),
            (
                "cat <<EOF1 <<EOF2 > /tmp/out\nbody1 > x\nEOF1\nbody2 > y\nEOF2",
                false, // multiple heredocs per line — parser error, fail-closed
            ),
            ("cat <<-EOF\n\tbody\n\tEOF", true),
            // <<- strips ALL leading tabs, so a 2+-tab terminator still terminates.
            ("cat <<-EOF\n\tbody\n\t\tEOF", true),
            ("cat <<-EOF\n\tbody\n\t\tEOF\ntouch workspace_file", false),
            ("cat <<-EOF\n\tbody\n\t\t\tEOF\ntouch workspace_file", false),
            ("cat <<-EOF\n\tbody\n\t\tEOF\ntouch /tmp/scratch_file", true),
            ("cat <<EOF\r\nbody\r\nEOF\r\ntouch workspace_file", false),
            ("cat <<EOF\r\nbody\r\nEOF", true),
            ("cat <<EOF\nbody\nEOF", true),
            ("cat <<'EOF'\nbody\nEOF", true),
            // Workspace write chained with && on the line after the terminator.
            ("cat <<EOF\nbody\nEOF\n&& touch workspace_file", false),
            // Double-quoted `$()` in an unquoted body still expands (quote chars are literal).
            ("cat <<EOF\n\"$(touch workspace_file)\"\nEOF", false),
            // Multi-tab <<- terminator with a substitution body and a write after it.
            (
                "cat <<-EOF\n\t$(touch workspace_file)\n\t\tEOF\ntouch /tmp/ok",
                false,
            ),
            // A command on the terminator line is not a terminator in bash.
            ("cat <<EOF\nbody\nEOF && touch workspace_file", false), // parser terminates at EOF; the tail is over-rejected (bash treats it as body)
            // fd-prefixed heredoc body not scanned as command text.
            ("tee /tmp/x 3<< 'EOF'\nbody\nEOF", true),
            // `$(...)`/backticks inside UNQUOTED heredoc bodies execute.
            ("cat <<EOF\n$(touch workspace_file)\nEOF", false),
            ("cat <<EOF\n$(echo hi > workspace_file)\nEOF", false),
            ("cat <<EOF\n`touch workspace_file`\nEOF", false),
            ("cat <<EOF\n$(touch /tmp/x)\nEOF", true),
            ("cat <<EOF\n$(echo hi > /tmp/out)\nEOF", true),
            ("cat <<EOF\n$(echo $(touch workspace_file))\nEOF", false),
            // Escaped `\$(` in an unquoted body is literal; the minimal scan over-rejects it.
            ("cat <<EOF\n\\$(touch workspace_file)\nEOF", false),
            ("cat <<'EOF'\n$(touch workspace_file)\nEOF", true),
            ("cat <<\"EOF\"\n$(touch workspace_file)\nEOF", true),
            ("cat <<EOF\ntouch workspace_file\nEOF", true),
            // A body substitution in the first of several heredocs is still scanned.
            ("cat <<A <<B\n$(touch workspace_file)\nA\nB", false),
            // Body substitution plus a workspace write after the terminator — both caught.
            ("cat <<EOF\n$(echo hi)\nEOF\ntouch workspace_file", false),
            // Body substitution under a temp cd is allowed (the state at its position applies).
            ("cd /tmp && cat <<EOF\n$(touch rel)\nEOF", true), // Dangling `<<` markers (no delimiter): bash errors on these and
            // executes nothing — parse errors fail closed.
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
            // A temp-qualified var whose relative target resolves to the workspace rejects.
            ("echo $(tee /tmp/ok > ws_out)", false),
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
            // mv/rm: every arg must be under temp (a workspace source is a delete).
            ("mv /tmp/a /tmp/b", true),
            ("mv ws_file /tmp/out", false),
            ("rm /tmp/scratch.txt", true),
            ("rm ws_file", false),
        ];

        run_cases(&cases);
    }

    /// The `cp` destination flag in every spelling: `--target-dir`, attached `-tDIR`.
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
            // A cluster carrying `t`; `S`/`Z` take the rest as their value, which may be the `t`.
            ("cd /tmp && cp -vt /etc/x src", false),
            ("cd /tmp && cp -vt /tmp/d src", true),
            ("cd /tmp && cp -avt/tmp/d src", true),
            ("cd /tmp && cp -vt/etc/x src", false),
            ("cd /tmp && cp -St /etc/x src", true),
        ];

        run_cases(&cases);
    }

    /// Only a word from the binding names the directory the call made.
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

    /// An unquoted expansion is several argv words, so a mutator judges each field.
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

    /// An in-place edit of a relative file after a cd into the temp folder.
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
            // A separate non-empty suffix reads as the script under GNU sed.
            ("cd /tmp && sed -i .bak 's/a/b/' f", true),
            ("sed -i .bak 's/a/b/' f", false),
            // A loop variable is one word per iteration; every iteration is inside.
            ("cd /tmp && for f in a b; do sed -i 's/x/y/' $f; done", true),
            (
                "cd /tmp && for f in a /etc/passwd; do sed -i 's/x/y/' $f; done",
                false,
            ),
            // Whitespace after the loop variable is a field boundary: `$f$g` is two fields.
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

    /// A print-mode operand the command determines cannot be the flag.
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
            // A relative literal is a word the loop binds, never a temp anchor.
            (
                "cd /tmp && for f in a -i; do sed -n '1,5p' $f /etc/passwd; done",
                false,
            ),
            // A literal that field-splits into an option is not a safe iteration.
            ("for f in \"a -i\"; do sed -n '1,5p' $f; done", false),
            // A range computed from literals is known.
            ("for r in 1,5p 6,10p; do sed -n $r $TMPDIR/x; done", true),
            // A range produced by another command can start with `-`.
            ("sed -n \"$(grep -n x f | cut -d: -f1),+40p\" f", false),
            ("sed -n \"$(grep -n x f),+40p\" f", false),
            // A glob can expand to several files, which grep prefixes with a name.
            ("sed -n \"$(grep -n x *),+40p\" f", false),
            // `:-` takes its default for an empty binding, and that default could be `-i`.
            ("X=; sed ${X:--i} 's/a/b/' f", false),
            ("X=; sed ${X-foo} 's/a/b/' f", true),
        ];

        run_cases(&cases);
    }

    /// The `w`/`W`/`e` commands write a file and run a command.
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
            // GNU getopt permutes: a script flag after an operand still supplies the script.
            ("sed p -e 'w /etc/x' f", false),
            ("sed p -f /tmp/s.sed f", false),
            ("sed 's/a/b/' -e 'w /etc/x' f", false),
            ("sed p -e 's/a/b/' f", true),
            // A script that only prints is not a write.
            ("sed -n '1,120p' f", true),
            ("sed -n '/new/p' f", true),
            ("sed 's/new/old/' f", true),
            ("sed -n 'y/w/W/' f", true),
            ("sed -n 'p;d' f", true),
            ("sed -n '1{h;x}' f", true),
            // A word in a suffix position is read as the script only when it reads as one.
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

    /// The guard never panics and never builds unbounded work for one word.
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
            // A two-field expansion repeated multiplies candidates past the cap.
            format!("for f in a b; do touch {}; done", "$f".repeat(64)),
            format!("X=\"a b\"; touch {}", "$X".repeat(4096)),
            // Every field is inside temp; only the field cap refuses this one.
            format!("X=\"{}\"; touch $X", "/tmp/a ".repeat(70)),
            // Nested substitutions and an `eval` chain past the walk's budget.
            deep("$(echo ", ")"),
            format!("{}echo hi", "eval ".repeat(1000)),
        ] {
            assert!(check_command(&input, &ctx).is_err(), "not refused: {input}");
        }
        let err = check_command(&deep("( ", " )"), &ctx).expect_err("refused");
        assert!(err.contains("nests too deeply"), "{err}");
        // One budget bounds both nestings: each alone passes, only their sum is refused.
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
        // The service runs the guard on a 2 MiB tokio worker, so the bound must hold there.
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

    /// A word is walked by characters, so any script cannot crash the judgement.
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

    /// The null device and the standard streams may be OPENED, never removed.
    #[test]
    fn write_device_acceptance() {
        let cases = [
            ("echo hi > /dev/null", true),
            ("echo hi > /dev/stdout", true),
            ("echo hi > /dev/stderr", true),
            ("cat f > /dev/fd/2", true),
            ("cat f > /dev/fd/1", true),
            // A higher descriptor is another fd, and standard input reopens an ordinary file.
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
            // A multi-field word is judged field by field; a device field is accepted.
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

    /// The owner's own per-user temp folder is a temp root (resolved at need, as the reading tool
    /// does); another user's folder of that shape is not.
    #[test]
    fn owner_per_user_temp_folder_is_a_temp_root() {
        let dir = tempfile::tempdir().expect("temp dir");
        let owner = dir.path().join("T");
        std::fs::create_dir_all(&owner).expect("owner temp dir");
        let _held = crate::temp::hold_owner_temp_dir_for_test(&owner);
        // The folder is the guard's own root, which the surrounding temp dir would hide.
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

    /// A command whose output flags override one another is judged by the one that takes effect.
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

    /// A help or version request is answered by printing only for a verb with no write rule.
    #[test]
    fn help_version_acceptance() {
        let cases = [
            // A verb with no write rule prints the request, whatever follows it.
            ("ls --help", true),
            ("ls --help -a", true),
            ("git --version", true),
            ("cargo --version", true),
            // A help token further in the line may be an operand.
            ("curl -o --help URL", false),
            // A verb with a write rule gets no exemption: option letters differ per platform.
            ("cp --help", false),
            ("mv -h /workspace/f /tmp/", false),
            ("tar -h", false),
            ("unzip -V archive.zip", false),
        ];

        run_cases(&cases);
    }

    /// The product's read-only subcommands, each named in full in its dashed spelling.
    #[test]
    fn product_read_only_acceptance() {
        let cases = [
            ("mahbot config reference", true),
            ("mahbot config about", true),
            ("mahbot config list", true),
            ("mahbot config get chat_model", true),
            ("mahbot users list-users", true),
            ("mahbot users list-grants", true),
            ("mahbot agents list-custom-roles", true),
            ("mahbot workspace reference", true),
            ("mahbot workspace board", true),
            ("mahbot workspace ticket --ticket-id w-1", true),
            ("mahbot workspace profile", true),
            ("mahbot workspace profile --workspace w-1", true),
            ("mahbot agents list", true),
            ("mahbot agents result --job-id abc", true),
            ("mahbot agents result --agent w-1", true),
            ("mahbot chat history", true),
            ("mahbot chat history --user admin", true),
            ("mahbot chat state", true),
            ("mahbot chat state --user=admin", true),
            ("mahbot chat history --user bob", false),
            ("mahbot chat history --user=bob", false),
            ("mahbot chat state --user bob", false),
            ("mahbot chat send as --user admin hi", false),
            ("mahbot chat send to hi", false),
            ("mahbot chat", false),
            // The job reader is gone: `agents result` is how a dispatch is read now.
            ("mahbot jobs status --id abc", false),
            ("mahbot jobs reference", false),
            ("mahbot jobs", false),
            ("mahbot jobs bogus", false),
            // The profile is `workspace`'s alone now.
            ("mahbot config profile", false),
            ("mahbot config set chat_model x", false),
            ("mahbot config list_users", false),
            ("mahbot config", false),
            ("mahbot users", false),
            ("mahbot users add-user --name bob", false),
            (
                "mahbot agents create-custom-role --name r --prompt p",
                false,
            ),
            ("mahbot workspace", false),
            // A help or version request the CLI answers by printing, whatever family.
            ("mahbot --help", true),
            ("mahbot -h", true),
            ("mahbot --version", true),
            ("mahbot config --help", true),
            ("mahbot config -h", true),
            ("mahbot workspace -h", true),
            ("mahbot config set -- --help", false),
            // A help token the preceding flag would swallow is not a request.
            ("mahbot config set --help", true),
            ("mahbot workspace show -h", true),
            ("mahbot edit create --title --help", false),
            ("mahbot config set --name --help", false),
        ];

        run_cases(&cases);
    }

    /// The refusal names the rule it is about.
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

    /// A `sed` refusal for an operand that could expand to `-i` names that rule.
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

    /// A mutating verb is refused whatever its first word says.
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
            ("tar -tzf a.tar.gz", true),
            ("tar tzf f", true),
            ("gzip -c /tmp/f", true),
            ("zip /tmp/out.zip /tmp/f", true),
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

    /// Opaque suffixes resolve under a temp prefix; without an anchor they fail closed.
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

    /// Denial messages teach the spelling: a literal temp path or `NAME=$(mktemp -d)`.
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
        // A literal path refusal names the temp route too.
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
        // A symlink inside a temp root pointing at an existing non-temp dir writes outside.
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
            // Prefixed cd forms run in the current shell; a non-temp target resets fail-closed.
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
            // Informational/invalid prefix options never execute the cd — tracking stays put.
            ("cd /tmp && command -v cd /tmp && touch f", true),
            ("cd /tmp && builtin -p cd /tmp && touch f", true),
        ];

        run_cases(&cases);
    }

    #[test]
    fn quoted_eval_and_brace_escapes_fail_closed() {
        let cases = [
            // A quoted eval body runs in the current shell: a cd inside moves the real CWD.
            ("cd /tmp && eval 'cd /etc' && touch f", false),
            ("cd /tmp && eval \"cd /etc\" && touch f", false),
            ("cd /tmp && eval \"cd $HOME\" && touch f", false),
            ("cd /tmp && command eval 'cd /etc' && touch f", false),
            ("cd /tmp && time eval 'cd /etc' && touch f", false),
            ("cd /tmp && builtin eval 'cd /etc' && touch f", false),
            ("cd /tmp && eval 'cd /etc' && rm -rf x", false),
            ("cd /tmp && eval 'cd /etc; echo hi' && touch f", false),
            ("cd /tmp && eval 'cd /tmp && cd /etc' && touch f", false),
            // A `;` in the body is a real separator: the body validates as a list.
            ("cd /tmp && eval 'cd /tmp; touch f' && touch g", true),
            // A quoted eval body without a cd is validated as text: a mutator inside rejects.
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
            // Brace groups run in the current shell: an inside cd and mutator both fail closed.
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
            // `command -p` / `time -p` run the cd in the current shell.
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

    /// Composed forwarding prefixes execute the forwarded verb in the current shell, so a hidden cd
    /// routes through cd tracking instead of falling through as an unmodeled non-mutator.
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
            // After `command`/`builtin` an assignment word is the COMMAND name.
            ("command FOO=bar cd /tmp; touch f", false),
            ("builtin FOO=bar cd /tmp; touch f", false),
            ("command -- FOO=bar cd /tmp; touch f", false),
            ("command -p FOO=bar cd /tmp; touch f", false),
            ("command -pp FOO=bar cd /tmp; touch f", false),
            ("command builtin FOO=bar cd /tmp; touch f", false),
            ("command -pp builtin FOO=bar cd /tmp; rm -rf x", false),
            ("command -p FOO=bar cd /tmp; rm -rf x", false),
            // `time` takes a full command list: the assignment is valid and the timed cd runs.
            ("time FOO=bar cd /tmp && touch f", true),
            ("time FOO=bar cd /etc && touch f", false),
            ("time -p FOO=bar cd /tmp && touch f", true),
        ];

        run_cases(&cases);
    }

    /// `time` is the EXTERNAL command at the first word of a condition or case-arm body, so a write
    /// chained inside the condition rejects. A separator before the first word returns it to the
    /// reserved word.
    #[test]
    fn time_in_construct_conditions_is_external() {
        let cases = [
            // Condition-head time: external — no tracking, the chained write rejects.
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
            // A newline before the first word returns `time` to reserved: tracked.
            ("if\n time cd /tmp; touch f; then :; fi", true),
            // After a separator inside the condition, `time` is reserved again.
            ("if true && time cd /tmp && touch f; then :; fi", true),
            ("if cd /tmp && time cd /etc && touch f; then :; fi", false),
            ("case x in x) true && time cd /tmp && touch f;; esac", true),
            ("if true; then time cd /tmp; touch f; fi", true),
            ("if false; then :; else time cd /tmp; touch f; fi", true),
            ("while true; do time cd /tmp; touch f; break; done", true),
        ];

        run_cases(&cases);
    }

    /// Concatenated-quote / ANSI-C / escape / substitution-formed cd verbs reset.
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
            // Fully-quoted mutators execute the unquoted command — dispatch normalizes the verb.
            ("\"rm\" -rf /__mahbot_readonly_test_ws__", false),
            ("\"touch\" /__mahbot_readonly_test_ws__/x", false),
            ("\"cp\" /etc/passwd /__mahbot_readonly_test_ws__/out", false),
            ("\"mkdir\" /__mahbot_readonly_test_ws__/x", false),
            ("\"sed\" -i s/a/b/ /__mahbot_readonly_test_ws__/f", false),
            ("\"git\" commit -m x", false),
            ("\"git\" status", true),
            // Prefix-wrapped quoted mutators route through the same normalization.
            ("sudo \"rm\" -rf /__mahbot_readonly_test_ws__", false),
            ("env \"touch\" /__mahbot_readonly_test_ws__/x", false),
            (
                "nice \"cp\" /etc/passwd /__mahbot_readonly_test_ws__/out",
                false,
            ),
            ("npx \"git\" push", false),
            // Fully-quoted PREFIXES are stripped before dispatch too — `"env"` forwards like env.
            ("\"env\" \"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"exec\" \"r\"m -rf /__mahbot_readonly_test_ws__", false),
            ("\"npx\" \"g\"it push", false),
            ("\"env\" \"git\" push", false),
            ("\"nice\" \"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"nohup\" \"t\"ouch /__mahbot_readonly_test_ws__/x", false),
            ("\"sudo\" \"rm\" -rf /__mahbot_readonly_test_ws__", false),
            ("\"env\" \"ls\" /tmp", true),
            ("\"env\" \"git\" status", true),
            // Brace-expansion verbs cannot be normalized to one word — rejected.
            ("{touch,} f", false),
            ("{cp,} a b", false),
            ("{rm,} -rf /__mahbot_readonly_test_ws__", false),
            ("{touch,} /tmp/ok", false),
            ("cd /tmp && {touch,} f", false),
            ("{touch,} /tmp/x && echo hi", false),
            // Brace expansion in ARGUMENT position is not a verb — benign commands stay allowed.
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

    /// A cd in a pipeline member or after a single `&` runs in a subshell or child: the parent CWD
    /// does not change.
    #[test]
    fn pipeline_and_background_cd_fail_closed() {
        let cases = [
            ("cd /tmp | true && touch f", false),
            ("cd /tmp | cat && touch f", false),
            ("cd /tmp | true\n touch f", false),
            ("cd /tmp && ls | grep x && touch f", true),
            ("cd /tmp && cd /etc | true && touch f", true),
            // Constructs as pipeline members run in subshells — no leak.
            ("ls | { SNAP=/tmp/x; } && touch $SNAP/f", false),
            ("ls | { cd /etc; } && touch f", false),
            ("ls | ( SNAP=/tmp/x ) && touch $SNAP/f", false),
            ("ls | if true; then SNAP=/tmp/x; fi && touch $SNAP/f", false),
            // A brace cd in a pipeline is contained: the parent cwd stays /tmp.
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
            // An ESCAPED `\>` at segment end is a literal argument; the `&`/`|` still separates.
            ("echo a\\> & touch f", false),
            ("echo a\\< & touch f", false),
            ("echo a\\> & touch /tmp/ok", true),
            ("echo a\\> | rm -rf /__mahbot_readonly_test_ws__", false),
            ("echo a\\> | grep x && touch /tmp/ok", true),
            ("echo a\\> 2>&1 & touch f", false),
            // A QUOTED `>` is a literal argument; the `&`/`|` after it still separates.
            ("echo \">\" & touch f", false),
            ("echo '>' & touch f", false),
            ("echo \">\" | rm -rf /__mahbot_readonly_test_ws__", false),
            ("echo '<' | rm -rf /__mahbot_readonly_test_ws__", false),
            ("echo \"a>b\" & touch f", false),
            ("echo hi \"2>&1\" & touch f", false),
            ("echo x > \"/tmp/out\" & touch f", false),
            ("echo \"a\" > /tmp/out & touch f", false),
            ("echo hi >| /tmp/out", true),
            // `||` is an OR-list: state threads like `&&`, and a cd on the left tracks.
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

    /// The brace-group eval shape (`{ eval 'cd /etc'; }`) runs in the current shell.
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

    /// `cd` with extra operands: the shell cds to the first target, so tracking resets.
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

    /// Nothing set inside a construct body or subshell leaks after it.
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
            // Construct changes never affect a chained write, even across a separator.
            ("if false; then cd /tmp; fi ; touch f", false),
            // A cd inside a body runs in the CURRENT shell, so chained relative writes fail closed.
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
            // Non-temp rebindings inside current-shell bodies leak, poisoning the outer tracking.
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
            // A variable first bound inside a conditional part may not be set at runtime.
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

    /// Quoted and prefix-composed `export` verbs bind like a plain export, so a non-temp binding
    /// poisons the tracked variable. Non-forwarding prefixes (`env`/`sudo`) run the export in a
    /// child.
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

    /// The two pinned temp-idiot shapes stay allowed.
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
}
