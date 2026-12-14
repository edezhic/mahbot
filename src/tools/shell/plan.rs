//! The runner's own decomposition of a rewritten command line.
//!
//! This service is a **windowed** program, so a shell neither waits for it nor reports its status.
//! Where such a call's result matters the runner spawns the image as argv, waits, and reports its
//! own status — never a fold's shell text. A member it cannot reproduce as one plain call of the
//! image is refused loudly; a shape this reading cannot reach stays with the shell. The file search
//! is that same image, so its refusal must never look like "no matches".
//!
//! A plan is a linear chain of steps in *pipe groups* — maximal runs joined by `|` — each run and
//! waited for on its own. Consecutive verbatim members become ONE [`Run::Shell`] step (`cmd.exe /C
//! "<text>"`), which keeps cmd.exe's quoting, redirects, builtins and `%VAR%` expansion in one
//! step; a member that is this service's own image becomes a [`Run::Own`] step, spawned as argv
//! with no interpreter between. Both ends of a `|` are steps of their own, since cmd.exe pipes
//! exactly the stdout of the command before a `|` and gates the pipeline on that command's
//! connector, and a group's members are piped by the runner. The run reports the LAST executed
//! group's LAST member's status.
//!
//! Every [`Step`] carries its directory, derived by [`build`] from the line's own `cd` members
//! ([`tracked_cd`]). The engine's drift guard asserts the rendered line and this plan agree: a
//! disagreement would be a search whose output came from somewhere the agent did not look.
//!
//! Refused, with [`refusal_message`] rendering the tool error rather than a partial result: a
//! redirection the runner cannot apply ([`redirects_supported`]); an own-image member [`build`]
//! cannot run as one plain call ([`own_image_reference`]); a fold whose shell state a later fold
//! would have observed; a `cd` the tracking cannot follow ([`tracked_cd`], [`keyword_cd`]) — a
//! following step would run in the wrong directory.
//!
//! Accepted residuals: an own-image call spelled through what this model cannot read keeps the
//! shell's; a script this product runs on its own behalf is not a line this runner sees; a
//! bare-name `mahbot …` never in command position stays the shell's; only the image's own file name
//! counts as this service; an own step gets this runner's environment, never a fold's `set`.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::FutureExt;
use futures_util::stream::FuturesUnordered;
use futures_util::stream::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout};

use super::grep_engine;
use super::grep_engine::windows;
use super::scan;
use super::windows_line::{Executed, Written};
use super::{
    CaptureBudget, Captured, KillOnDrop, Readers, RunOwner, SHELL_PIPE_READ_CAP, ShellPlatform,
    ShellRunResult, Stream, Tree, Watchdog, build_program_command, build_shell_command,
};

/// A call of this service's own image, spawned by the runner itself.
#[derive(Debug)]
pub(super) struct Plan {
    pub(super) steps: Vec<Step>,
    /// This service's own image: the program every [`Run::Own`] step runs, and the path
    /// [`own_image_plan`] compares words against.
    pub(super) exe: PathBuf,
}

#[derive(Debug)]
pub(super) struct Step {
    pub(super) run: Run,
    pub(super) cwd: PathBuf,
    pub(super) join: Join,
}

#[derive(Debug)]
pub(super) enum Run {
    /// One `cmd.exe /C "<text>"` fold of adjacent verbatim members; a pipe-feeding member is never
    /// folded.
    Shell { text: String },
    Own {
        /// The member's argv after the image path, already as cmd.exe would have delivered it.
        args: Vec<String>,
        redirects: Vec<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Join {
    First,
    And,
    Or,
    /// `&`: runs regardless, and its failure does not stop the line. A bare line break ENDS the
    /// command, so the shell respells it as this `&`.
    Always,
    Pipe,
}

impl Join {
    /// The connector's spelling: what the fold text joins its members with, and what the drift
    /// guard checks.
    #[must_use]
    pub(super) fn spelling(self) -> &'static str {
        match self {
            Join::First => "",
            Join::And => "&&",
            Join::Or => "||",
            Join::Always => "&",
            Join::Pipe => "|",
        }
    }
}

/// One member as the decomposition needs it: the text cmd.exe must run, or the argv the runner
/// spawns the image with. [`build`] is the one folding rule for both callers.
#[derive(Debug)]
pub(super) enum Member {
    /// A verbatim member: cmd.exe runs it inside its fold unless [`build`] finds an own-image call.
    Shell { text: String },
    /// An own-image member its caller already decided on: a served search, whose engine argv
    /// ([`grep_engine`]) the runner spawns.
    Own {
        argv: Vec<String>,
        redirects: Vec<String>,
        /// The cwd the analyzer tracked — authoritative for a search, whose spec names it too.
        cwd: PathBuf,
    },
}

/// Why a plan could not be built. Never a fallback to the shell: the reason becomes the
/// agent-facing tool error and no command runs.
#[derive(Debug)]
pub(super) enum Refusal {
    /// A member names this service's own image in a shape the runner cannot run.
    OwnImageInShell,
    OwnImageSpelling(String),
    /// The member cannot run as it stands and must not go to the shell: an inapplicable redirect,
    /// or a shape the runner cannot decompose.
    Shape(String),
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // The agent-facing causes name the program as the agent spelled it: `mahbot` is the
            // word the call was written with.
            Refusal::OwnImageInShell => write!(
                f,
                "the line also runs `mahbot` itself in a shape the runner cannot run as \
                 one plain call of the image — a launcher, or a word the shell would \
                 expand first — so it is refused rather than run with output nobody can \
                 vouch for"
            ),
            Refusal::OwnImageSpelling(spelling) => write!(
                f,
                "a shell member runs `{spelling}`, which names `mahbot`'s file name but \
                 is not the program the runner spawns — a call the runner cannot \
                 reproduce, so it is refused rather than run with output nobody can \
                 vouch for"
            ),
            Refusal::Shape(reason) => write!(f, "{reason}"),
        }
    }
}

/// Build the plan for `members` — in order, each with its following connector — tracking the line's
/// own cwd from `root_cwd`. The one reading of a line for both callers. Windows only.
pub(super) fn build(
    members: &[(Member, String)],
    exe: &Path,
    root_cwd: &Path,
) -> Result<Plan, Refusal> {
    let mut steps: Vec<Step> = Vec::new();
    // The fold being accumulated: its text, its first member's join and its cwd. Flushed when an
    // own step or the line's end ends it.
    let mut fold: Option<Fold> = None;
    // Where the line's own `cd` members have left it: every fold starts here and every own step
    // runs here, tracked by [`tracked_cd`] so it cannot disagree with the engine's spec files.
    let mut tracked = root_cwd.to_path_buf();
    // The directory the tracking lost ([`tracked_cd`], [`keyword_cd`]): kept until a step of its
    // own needs it, since a move inside a fold is not observable outside it.
    let mut untracked_cd: Option<String> = None;
    for (index, (member, _)) in members.iter().enumerate() {
        let join = join_before(members, index)?;
        // This member's OWN connector: a `|` there makes its stdout the pipe's input, which no fold
        // may share.
        let feeds_pipe = members[index].1 == "|";
        // A step of its own is spawned in the tracked directory, so an untracked `cd` is refused
        // where one begins; a member inside the `cd`'s own fold has cmd.exe's own state.
        if (matches!(member, Member::Own { .. }) || fold.is_none())
            && let Some(cause) = &untracked_cd
        {
            return Err(Refusal::Shape(cause.clone()));
        }
        let (args, redirects, cwd) = match member {
            Member::Own {
                argv,
                redirects,
                cwd,
            } => (argv.clone(), redirects.clone(), cwd.clone()),
            Member::Shell { text } => {
                let words = member_words(text);
                // A plain own-image call is not the shell's: the runner waits for it and reports
                // the child's own status. It becomes an own step here, which is why the fold
                // breaks.
                if let Some((args, redirects)) = own_call(&words, exe) {
                    // An own step needs the tracked directory even with a fold open.
                    if let Some(cause) = &untracked_cd {
                        return Err(Refusal::Shape(cause.clone()));
                    }
                    let cwd = tracked.clone();
                    (args, redirects, cwd)
                } else {
                    // Not a plain call, yet unreproducible as one — a launcher spelling, an
                    // unmatched path, an expanded word. Refused, never handed over.
                    if let Some(refusal) = own_image_reference(&words, text, exe) {
                        return Err(refusal);
                    }
                    // A `cd` inside cmd's keyword forms (`if exist x cd sub`): whether it runs
                    // depends on the condition, which this model does not evaluate, so the
                    // directory is unknown — refused where a later step needs it.
                    if let Some(cause) = keyword_cd(&words, text) {
                        untracked_cd = Some(cause);
                    }
                    // The directory the line is in *before* this member's own `cd` runs: the fold
                    // it may open starts there and runs the `cd` itself.
                    let fold_cwd = tracked.clone();
                    match tracked_cd(&words, text, &tracked, feeds_pipe || join == Join::Pipe) {
                        Ok(Some(moved)) => tracked = moved,
                        Ok(None) => {}
                        Err(cause) => untracked_cd = Some(cause),
                    }
                    // cmd.exe pipes exactly the stdout of the command before a `|` and gates the
                    // pipeline on its connector, so both ends of a pipe are steps of their own.
                    if feeds_pipe {
                        flush_fold(&mut steps, &mut fold);
                    }
                    fold_push(&mut fold, text, join, fold_cwd);
                    // A member that *takes* a pipe ends its fold too: what follows gets the shell's
                    // stdin, not that pipe's, so `… | head -3 && cat` must not read the search's
                    // leftovers.
                    if feeds_pipe || join == Join::Pipe {
                        flush_fold(&mut steps, &mut fold);
                    }
                    continue;
                }
            }
        };
        flush_fold(&mut steps, &mut fold);
        redirects_supported(&redirects).map_err(Refusal::Shape)?;
        tracked.clone_from(&cwd);
        steps.push(Step {
            run: Run::Own { args, redirects },
            cwd,
            join,
        });
    }
    flush_fold(&mut steps, &mut fold);
    // A fold is a fresh cmd.exe: state it sets dies with it, so a later fold that would have
    // observed it cannot be reproduced (cmd's errorlevel excepted).
    if let Some(reason) = state_across_folds(&steps) {
        return Err(Refusal::Shape(reason));
    }
    Ok(Plan {
        steps,
        exe: exe.to_path_buf(),
    })
}

/// Add one verbatim member to the open fold, opening one at `start_cwd` (the directory before this
/// member's own `cd`, which the fold runs itself).
fn fold_push(fold: &mut Option<Fold>, text: &str, join: Join, start_cwd: PathBuf) {
    match fold {
        Some(open) => {
            open.text.push(' ');
            open.text.push_str(join.spelling());
            open.text.push(' ');
            open.text.push_str(text);
        }
        None => {
            *fold = Some(Fold {
                text: text.to_string(),
                join,
                cwd: start_cwd,
            });
        }
    }
}

struct Fold {
    text: String,
    join: Join,
    cwd: PathBuf,
}

fn flush_fold(steps: &mut Vec<Step>, fold: &mut Option<Fold>) {
    if let Some(open) = fold.take() {
        steps.push(Step {
            run: Run::Shell { text: open.text },
            cwd: open.cwd,
            join: open.join,
        });
    }
}

/// The join of the member at `index` to the one before it: only connectors a fold can spell on ONE
/// line reach this table, so `"\n"` falls to the refusal.
fn join_before(members: &[(Member, String)], index: usize) -> Result<Join, Refusal> {
    if index == 0 {
        return Ok(Join::First);
    }
    match members[index - 1].1.as_str() {
        "&&" => Ok(Join::And),
        "||" => Ok(Join::Or),
        "&" => Ok(Join::Always),
        "|" => Ok(Join::Pipe),
        other => Err(Refusal::Shape(format!(
            "the rewritten line carries the connector `{other}`, which this \
             platform's runner does not read"
        ))),
    }
}

/// The first fold that changes shell state a LATER fold would have observed — the one class this
/// decomposition cannot reproduce: each fold is its own `cmd.exe`.
fn state_across_folds(steps: &[Step]) -> Option<String> {
    for (index, step) in steps.iter().enumerate() {
        let Run::Shell { text } = &step.run else {
            continue;
        };
        if !steps[index + 1..]
            .iter()
            .any(|later| matches!(later.run, Run::Shell { .. }))
        {
            continue;
        }
        if let Some(verb) = state_verb(text) {
            return Some(format!(
                "the shell member `{verb}` changes state the line's later members would \
                 have seen, and the runner gives each member its own interpreter"
            ));
        }
    }
    None
}

/// The first state-changing cmd.exe builtin one of a fold's members names, or `None`. Absent on
/// purpose: `cd`/`chdir`, whose move the analyzer tracks, and the console verbs. `pushd`/`popd`
/// stay: the stack they push is state a later fold could read.
fn state_verb(text: &str) -> Option<String> {
    /// Verbs whose effect outlives the command and is observable by a later fold: the environment
    /// and its scope, plus the directory stack's pair.
    const STATE_VERBS: &[&str] = &["set", "setlocal", "endlocal", "path", "pushd", "popd"];
    for (member, _) in
        windows::segment_command(text).expect("a fold is the members the segmenter read, rejoined")
    {
        let words = member_words(&member);
        // The command word ([`command_word_index`]): a `set` behind a redirection is still the
        // member's own command.
        let Some(verb) = command_word_index(&words).map(|index| &words[index]) else {
            continue;
        };
        if let Some(key) = windows::verb_key(command_word(&verb.value))
            && STATE_VERBS.contains(&key.as_str())
        {
            return Some(key);
        }
    }
    None
}

/// The closed set of redirect spellings the runner can apply: `>`/`1>` and `>>`/`1>>` (stdout),
/// `2>`/`2>>` (stderr), `<` (stdin), the merge `2>&1`, and `nul`/`NUL` as the null device.
/// Everything else is a named refusal, never an approximation, and the reason names the spelling
/// since the agent can change it and the runner cannot.
fn redirects_supported(redirects: &[String]) -> Result<(), String> {
    parse_redirects(redirects).map(|_| ())
}

#[derive(Debug)]
enum Redirect {
    Stdin(String),
    Stdout { target: String, append: bool },
    Stderr { target: String, append: bool },
    MergeIntoStdout,
}

/// Parse a member's verbatim redirect spellings; `Err` is the agent-facing refusal for one outside
/// the closed set.
fn parse_redirects(redirects: &[String]) -> Result<Vec<Redirect>, String> {
    let mut parsed = Vec::new();
    let mut words = redirects.iter();
    while let Some(token) = words.next() {
        let spelling = split_redirect(token).map_err(|why| unsupported(token, why))?;
        let (stream, append, glued) = match spelling {
            // The merge names both descriptors, so no word is its target.
            RedirectSpelling::MergeIntoStdout => {
                parsed.push(Redirect::MergeIntoStdout);
                continue;
            }
            RedirectSpelling::Operator {
                stream,
                append,
                glued,
            } => (stream, append, glued),
        };
        // A spelling with no target takes the next word; an operator at the end of the list is a
        // target the shell never got either.
        let target = if let Some(glued) = glued {
            glued
        } else {
            let Some(word) = words.next() else {
                return Err(format!(
                    "the runner cannot apply the redirection `{token}` to a member it \
                     spawns itself — its target word is missing"
                ));
            };
            word
        };
        // A target cmd.exe would have expanded: the runner would open it as text the shell never
        // delivered.
        if windows::has_percent_expansion(target) {
            return Err(format!(
                "the runner cannot apply the redirection `{token}` to a member it spawns \
                 itself — its target `{target}` carries a `%…%` pair, which cmd.exe \
                 would have expanded before the member ran"
            ));
        }
        // A drive-relative target (`> C:out.txt`) names a file in ANOTHER drive's current
        // directory: joined onto the runner's cwd it would open a different file silently.
        let delivered = windows::unquote_word(target);
        if windows::is_drive_relative(&delivered) {
            return Err(format!(
                "the runner cannot apply the redirection `{token}` to a member it spawns \
                 itself — its target `{delivered}` is drive-relative, naming another \
                 drive's current directory"
            ));
        }
        let target = target.to_string();
        parsed.push(match stream {
            Stream::Stdin => Redirect::Stdin(target),
            Stream::Stdout => Redirect::Stdout { target, append },
            Stream::Stderr => Redirect::Stderr { target, append },
        });
    }
    Ok(parsed)
}

#[derive(Debug, Clone, Copy)]
enum RedirectSpelling<'a> {
    Operator {
        stream: Stream,
        append: bool,
        glued: Option<&'a str>,
    },
    /// `2>&1`.
    MergeIntoStdout,
}

/// The redirect one token spells, or why it is outside the runner's closed set.
///
/// Read exactly where the shared classifier sees an operator: a token opening with `>`/`<` is a
/// redirect, one carrying it later (`x>out.txt`) is not. `>`/`>>` take `1` at most, `<` no digit.
fn split_redirect(token: &str) -> Result<RedirectSpelling<'_>, Unsupported> {
    if token == "2>&1" {
        return Ok(RedirectSpelling::MergeIntoStdout);
    }
    // A `&`-carrying spelling names another descriptor's destination, not a file the runner could
    // open.
    if token.contains('&') {
        return Err(Unsupported::Descriptor);
    }
    let (stream, append, tail) = match token.as_bytes() {
        [b'1', b'>', b'>', ..] => (Stream::Stdout, true, &token[3..]),
        [b'1', b'>', ..] => (Stream::Stdout, false, &token[2..]),
        [b'2', b'>', b'>', ..] => (Stream::Stderr, true, &token[3..]),
        [b'2', b'>', ..] => (Stream::Stderr, false, &token[2..]),
        [b'>', b'>', ..] => (Stream::Stdout, true, &token[2..]),
        [b'>', ..] => (Stream::Stdout, false, &token[1..]),
        [b'<', ..] => (Stream::Stdin, false, &token[1..]),
        _ => return Err(Unsupported::Spelling),
    };
    // `<>file` is the read-write redirect: two ways into one file, which the closed set lacks.
    if tail.starts_with('>') {
        return Err(Unsupported::Spelling);
    }
    Ok(RedirectSpelling::Operator {
        stream,
        append,
        glued: (!tail.is_empty()).then_some(tail),
    })
}

/// Why one redirect token is outside the closed set, as [`split_redirect`] read it.
#[derive(Debug, Clone, Copy)]
enum Unsupported {
    /// A dup that is not the merge (`>&2`, `3>&1`) or the combined `&>`: another descriptor's
    /// destination, which the runner has none of.
    Descriptor,
    /// A spelling the closed set does not have at all (a multi-digit descriptor, `<>`).
    Spelling,
}

/// The refusal for one redirect token the runner cannot apply, naming the spelling and, for a
/// non-merge dup, the descriptor it takes over.
#[must_use]
fn unsupported(token: &str, why: Unsupported) -> String {
    match why {
        Unsupported::Descriptor => format!(
            "the runner cannot apply the redirection `{token}` to a member it spawns \
             itself — the one descriptor merge it applies is `2>&1`, whose destination \
             the member's stdout already has, and its combined `&>` is not applied either"
        ),
        Unsupported::Spelling => format!(
            "the runner cannot apply the redirection `{token}` to a member it spawns \
             itself — it applies `2>&1`, `>`, `1>`, `>>`, `1>>`, `2>`, `2>>` and `<`, \
             the target-taking ones with their target glued to the operator or as the \
             next word"
        ),
    }
}

impl Plan {
    /// The single own-image step of a plan [`own_image_plan`] built: argv, redirect tokens and cwd.
    /// `None` for a compound line.
    #[must_use]
    pub(super) fn direct_own(&self) -> Option<(&[String], &[String], &Path)> {
        let [step] = self.steps.as_slice() else {
            return None;
        };
        match &step.run {
            Run::Own { args, redirects } => Some((args, redirects, &step.cwd)),
            Run::Shell { .. } => None,
        }
    }
}

/// Apply one own-image member's redirects to the command that runs it, and report which streams
/// they took over and which merge the caller must perform. Targets resolve against `cwd`, not the
/// daemon's working directory, and the list applies left to right.
pub(super) fn apply_redirects(
    cmd: &mut tokio::process::Command,
    redirects: &[String],
    cwd: &Path,
) -> io::Result<AppliedRedirects> {
    let parsed = parse_redirects(redirects).map_err(io::Error::other)?;
    let mut applied = AppliedRedirects::default();
    // What the member's stdout is at each point: `None` while it is still the caller's.
    let mut stdout: Option<RedirectDest> = None;
    for redirect in &parsed {
        match redirect {
            Redirect::Stdin(target) => {
                cmd.stdin(stdin_stdio(target, cwd)?);
                applied.streams.push(Stream::Stdin);
            }
            Redirect::Stdout { target, append } => {
                let dest = RedirectDest::open(target, *append, cwd)?;
                cmd.stdout(dest.stdio()?);
                applied.streams.push(Stream::Stdout);
                stdout = Some(dest);
            }
            Redirect::Stderr { target, append } => {
                cmd.stderr(RedirectDest::open(target, *append, cwd)?.stdio()?);
                applied.streams.push(Stream::Stderr);
            }
            // Stderr joins the file stdout was sent to; with stdout the caller's the merge happens
            // at that destination, which the caller wires. A `2>` written *before* the merge is
            // overridden.
            Redirect::MergeIntoStdout => {
                if let Some(dest) = &stdout {
                    cmd.stderr(dest.stdio()?);
                    applied.streams.push(Stream::Stderr);
                } else {
                    applied.streams.retain(|stream| *stream != Stream::Stderr);
                    applied.merge_into_stdout = true;
                }
            }
        }
    }
    Ok(applied)
}

#[derive(Debug, Default)]
pub(super) struct AppliedRedirects {
    /// The streams the redirects took over; the caller wires none of them. A merge whose stdout the
    /// caller still owns is not among them.
    pub(super) streams: Vec<Stream>,
    /// `2>&1` with stdout left to the caller: the stderr belongs wherever the caller sends its
    /// stdout.
    pub(super) merge_into_stdout: bool,
}

/// Where a redirect sends a stream: the null device, or a file the runner opened and keeps open, so
/// a later `2>&1` reaches the SAME file instead of a second offset.
enum RedirectDest {
    /// `nul`/`NUL`.
    Null,
    File(std::fs::File),
}

impl RedirectDest {
    /// Open one output redirect's target: the null device for `nul`/`NUL`, else the file, truncated
    /// for `>`, appended for `>>`, resolved against `cwd`.
    fn open(target: &str, append: bool, cwd: &Path) -> io::Result<Self> {
        // The target cmd.exe would deliver, judged as the device in every spelling it accepts by
        // [`scan::is_null_device`], and opened as a file otherwise.
        let target = windows::unquote_word(target);
        if scan::is_null_device(&target) {
            return Ok(RedirectDest::Null);
        }
        let path = cwd.join(&target);
        Ok(RedirectDest::File(if append {
            std::fs::OpenOptions::new()
                .append(true)
                .create(true)
                .open(path)?
        } else {
            std::fs::File::create(path)?
        }))
    }

    /// The stdio for one stream sent here. A file is *cloned*, so the two streams share one offset
    /// as cmd.exe's merge gives them.
    fn stdio(&self) -> io::Result<Stdio> {
        match self {
            RedirectDest::Null => Ok(Stdio::null()),
            RedirectDest::File(file) => Ok(Stdio::from(file.try_clone()?)),
        }
    }
}

/// The stdio an input redirect's target names.
fn stdin_stdio(target: &str, cwd: &Path) -> io::Result<Stdio> {
    let target = windows::unquote_word(target);
    if scan::is_null_device(&target) {
        return Ok(Stdio::null());
    }
    Ok(Stdio::from(std::fs::File::open(cwd.join(&target))?))
}

/// Whether a line the segmenter refused names the image where cmd.exe would run a command from:
/// read at its first word and for the image's path anywhere in it.
#[must_use]
fn own_image_in_text(text: &str, exe: &Path) -> bool {
    let Some(words) = windows::tokenize(text) else {
        // An unreadable text is still read at its first word — where a command can start — and for
        // the image's path anywhere in it.
        return names_image(text.split_whitespace().next().unwrap_or(""), exe)
            || spelling_in_text(text, exe);
    };
    names_image_in_words(&words, exe)
}

/// Whether one text's words name the image where cmd.exe would run a command from: its opening
/// word, a word after a connector (read on the word's own spelling, so a quoted `"&"` is an
/// argument), or a launcher's command word.
#[must_use]
fn names_image_in_words(words: &[grep_engine::GrepWord], exe: &Path) -> bool {
    let mut starts_command = true;
    let mut index = 0;
    while let Some(word) = words.get(index) {
        // A redirection does not consume the command position either: `> out.txt mahbot -V` is the
        // call, and a target word belongs to the redirection.
        if word.redirect {
            index += if word.needs_target { 2 } else { 1 };
            continue;
        }
        if starts_command {
            if names_image(&word.value, exe) {
                return true;
            }
            let launcher = windows::verb_key(command_word(&word.value))
                .is_some_and(|key| LAUNCHER_VERBS.contains(&key.as_str()));
            if launcher && launcher_hands_image(words, index, exe).is_some() {
                return true;
            }
        }
        // cmd.exe's punctuation does not consume the command position: the word after a `(` or a
        // lone `@` can still start one.
        starts_command = matches!(word.raw.as_str(), "&&" | "||" | "&" | "|")
            || (starts_command && is_decoration(&word.value));
        index += 1;
    }
    false
}

/// The refusal for a member naming the image in a shape the runner cannot run as one plain call, or
/// `None` when it names no image (the member then stays with its fold).
fn own_image_reference(words: &[grep_engine::GrepWord], text: &str, exe: &Path) -> Option<Refusal> {
    let first = command_word_index(words)?;
    let word = &words[first];
    if is_own_image_word(&word.value, exe) {
        return Some(Refusal::OwnImageInShell);
    }
    if let Some(spelling) = names_image_file(&word.value, exe) {
        return Some(Refusal::OwnImageSpelling(spelling.to_string()));
    }
    let launcher = windows::verb_key(command_word(&word.value))
        .is_some_and(|key| LAUNCHER_VERBS.contains(&key.as_str()));
    if launcher {
        return match launcher_hands_image(words, first, exe) {
            Some(HandsOn::ToCommand) => Some(Refusal::OwnImageInShell),
            // The launcher's command word is unreadable: the cause claims only what was read, since
            // a word after it is not proof of what it runs.
            Some(HandsOn::Unreadable) => Some(Refusal::Shape(format!(
                "the line's member `{text}` runs a launcher whose own command word this \
                 model cannot read while `mahbot` appears after it, so the call is not \
                 one the runner can make"
            ))),
            None => None,
        };
    }
    None
}

/// The verbs that hand the image on rather than run it: `start`, `call`, and an explicit
/// interpreter.
const LAUNCHER_VERBS: &[&str] = &["start", "call", "cmd", "powershell", "pwsh"];

/// Whether a launcher at `words[launcher]` hands the line to the image: the word its own grammar
/// gives its command to ([`launched_command`]) — or, when that word is unreadable, any word after
/// the launcher. A word merely *carried* (`cmd /c dir mahbot`) is not one.
fn launcher_hands_image(
    words: &[grep_engine::GrepWord],
    launcher: usize,
    exe: &Path,
) -> Option<HandsOn> {
    match launched_command(words, launcher) {
        Some(at) => names_image(&words[at].value, exe).then_some(HandsOn::ToCommand),
        None => words[launcher + 1..]
            .iter()
            .any(|word| names_image(&word.value, exe))
            .then_some(HandsOn::Unreadable),
    }
}

/// How a launcher hands the line on the image, as far as this model can read it: only
/// [`HandsOn::ToCommand`] says the image is the word the launcher runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HandsOn {
    /// The word the launcher's own grammar hands its command to is the image.
    ToCommand,
    /// That word is not one this model can see, while a word after the launcher names the image.
    Unreadable,
}

/// The word a launcher's grammar hands its command to, or `None` when this model cannot see one.
fn launched_command(words: &[grep_engine::GrepWord], launcher: usize) -> Option<usize> {
    let key = windows::verb_key(command_word(&words[launcher].value))?;
    let rest = &words[launcher + 1..];
    let offset = match key.as_str() {
        "cmd" => {
            // cmd.exe's own `/c`/`/k` (`-c`/`-k` too): the spelling carrying the text cmd.exe runs.
            // A bare `c` is an ordinary argument.
            let switch = rest.iter().position(|word| {
                is_switch_word(&word.value)
                    && matches!(word.value[1..].to_ascii_lowercase().as_str(), "c" | "k")
            })?;
            switch + 1
        }
        "start" => rest
            .iter()
            .position(|word| !is_switch_word(&word.value) && !word.raw.starts_with('"'))?,
        "call" => 0,
        "powershell" | "pwsh" => rest.iter().position(|word| !is_switch_word(&word.value))?,
        _ => return None,
    };
    let at = launcher + 1 + offset;
    (at < words.len()).then_some(at)
}

/// Whether one word is a switch spelling (`/wait`, `-Command`): a switch character followed by a
/// single component. Another separator makes it a path.
#[must_use]
fn is_switch_word(word: &str) -> bool {
    word.starts_with(['/', '-']) && !word[1..].contains(['/', '\\'])
}

/// Whether one word names the image at all — by identity or its file name through a path. The
/// *detection* reading: it never says the member can be run as a plain call.
#[must_use]
fn names_image(word: &str, exe: &Path) -> bool {
    is_own_image_word(word, exe) || names_image_file(word, exe).is_some()
}

/// The spelling of one word naming the image's file name through a path (`.\mahbot.exe`).
#[must_use]
fn names_image_file<'a>(word: &'a str, exe: &Path) -> Option<&'a str> {
    let name = image_file_name(exe)?;
    let (_, file) = command_word(word).rsplit_once(['\\', '/'])?;
    windows::verb_key(file)
        .is_some_and(|key| Some(key) == windows::verb_key(name))
        .then_some(word)
}

/// Whether one word names the image *by identity*: its full path, case and separator aside, or its
/// bare file name. Only the `.exe` suffix folds.
#[must_use]
fn is_own_image_word(word: &str, exe: &Path) -> bool {
    if windows::same_spelling(Path::new(command_word(word)), exe) {
        return true;
    }
    let Some(name) = image_file_name(exe) else {
        return false;
    };
    windows::verb_key(command_word(word)).is_some_and(|key| Some(key) == windows::verb_key(name))
}

/// One word read as a command word: cmd.exe's `@` prefix and group parentheses dropped, so the
/// command word of `(mahbot` and `@mahbot` is `mahbot`.
#[must_use]
fn command_word(word: &str) -> &str {
    word.trim_start_matches(['@', '(']).trim_end_matches(')')
}

/// The index of the word a member's command starts at: punctuation and a redirection take no
/// command position. `None` when there is none.
#[must_use]
fn command_word_index(words: &[grep_engine::GrepWord]) -> Option<usize> {
    let mut index = 0;
    while let Some(word) = words.get(index) {
        if word.redirect {
            index += if word.needs_target { 2 } else { 1 };
            continue;
        }
        if is_decoration(&word.value) {
            index += 1;
            continue;
        }
        return Some(index);
    }
    None
}

/// Whether one word is nothing but punctuation (`(`, `)`, `@`) and so names no command of its own:
/// it keeps the command position it stands in, but is never one the runner runs.
#[must_use]
fn is_decoration(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|c| matches!(c, '(' | ')' | '@'))
}

/// The words of one member text — total for the segmenter's own text, so a text that does not
/// tokenize panics rather than falling open to the shell.
#[must_use]
fn member_words(text: &str) -> Vec<grep_engine::GrepWord> {
    windows::tokenize(text).expect("the segmenter's own text always tokenizes")
}

/// This image's file name, split on every separator Windows accepts. Not `Path::file_name`, which
/// on a `/`-separator host would leave `C:\…\mahbot.exe` whole.
#[must_use]
fn image_file_name(exe: &Path) -> Option<&str> {
    exe.to_str()?
        .rsplit(['\\', '/'])
        .next()
        .filter(|name| !name.is_empty())
}

/// The coarse half of [`own_image_in_text`]: whether the raw text carries the image's path
/// spelling. The one signal left for a line the model cannot read.
#[must_use]
fn spelling_in_text(text: &str, exe: &Path) -> bool {
    let spelled = fold_path(&crate::util::strip_verbatim_prefix(exe).to_string_lossy());
    !spelled.is_empty() && fold_path(text).contains(&spelled)
}

/// The comparison spelling of a path or a line: `/` folded to `\`, lowercased.
#[must_use]
fn fold_path(text: &str) -> String {
    text.replace('/', "\\").to_lowercase()
}

pub(super) enum OwnImage {
    None,
    /// The line names the image and the decomposition covers it: one step for a lone call, the
    /// whole chain otherwise.
    Direct(Plan),
    /// The line names the image in a shape the runner cannot run; the cause is for
    /// [`refusal_message`].
    Refused(String),
}

/// Read a line the serve decision did not plan — `mahbot debug …`, `mahbot -V` — for a call of this
/// service's own image. `None` when it names no own image; a line that names it is read with the
/// same cmd.exe model the rewrite is built from, and a shape that reading cannot represent is
/// refused rather than run. The refusal quotes `written`; `executed` is the platform's reading.
#[must_use]
fn own_image_plan(
    executed: Executed<'_>,
    written: Written<'_>,
    exe: &Path,
    cwd: &Path,
) -> OwnImage {
    let Some(members) = windows::segment_command(executed.0) else {
        // A line the segmenter refused is read twice: for a call where a command can start, and for
        // the image's path anywhere in the text.
        return if own_image_in_text(executed.0, exe) || spelling_in_text(executed.0, exe) {
            OwnImage::Refused(format!(
                "the line names `mahbot` but cannot be read as cmd.exe's own chain of \
                 commands (`{}`), and a call in a line the runner cannot read is not \
                 one it can make itself — run it as a line of its own",
                written.0
            ))
        } else {
            OwnImage::None
        };
    };
    // The line is the runner's only when a member names the image; one that only *carries* the name
    // (`grep -rn mahbot .`) is the shell's.
    if !members
        .iter()
        .any(|(text, _)| names_image_in_words(&member_words(text), exe))
    {
        return OwnImage::None;
    }
    let line: Vec<(Member, String)> = members
        .into_iter()
        .map(|(text, conn)| (Member::Shell { text }, conn))
        .collect();
    // Tracked from the workspace root the analyzer starts from, so both readings spell a directory
    // the same.
    let root = grep_engine::canonical_or_lexical(cwd, ShellPlatform::Windows);
    match build(&line, exe, &root) {
        Ok(plan) => OwnImage::Direct(plan),
        Err(refusal) => OwnImage::Refused(refusal.to_string()),
    }
}

/// The plan a line that runs this service's own image is to be run by, or [`OwnImage::None`] for a
/// line that is the shell's. Windows only: elsewhere the shell waits for its children. A failed
/// lookup is fail-open.
#[must_use]
pub(super) fn plan_for_command(
    executed: Executed<'_>,
    written: Written<'_>,
    cwd: &Path,
) -> OwnImage {
    if super::SHELL_PLATFORM != super::ShellPlatform::Windows {
        return OwnImage::None;
    }
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            tracing::debug!(
                err = %e,
                "no own executable path: a line naming this service's image runs as the shell runs it"
            );
            return OwnImage::None;
        }
    };
    own_image_plan(executed, written, &exe, cwd)
}

/// The argv and redirect tokens of one member's plain call of this service's own image, or `None`
/// when the member is not one: no command word, one that does not name the image by identity, or a
/// `%…%` word cmd.exe would have expanded (refused, not run). The argv is the words after the
/// command word; redirect tokens ride along verbatim.
fn own_call(words: &[grep_engine::GrepWord], exe: &Path) -> Option<(Vec<String>, Vec<String>)> {
    let first = command_word_index(words)?;
    if !is_own_image_word(&words[first].value, exe) {
        return None;
    }
    let mut argv = Vec::new();
    let mut redirects = Vec::new();
    let mut index = 0;
    while let Some(word) = words.get(index) {
        if word.redirect {
            redirects.push(word.raw.clone());
            if word.needs_target
                && let Some(target) = words.get(index + 1)
            {
                redirects.push(target.raw.clone());
                index += 1;
            }
        } else if index > first {
            if windows::has_percent_expansion(&word.raw) {
                return None;
            }
            argv.push(word.value.clone());
        }
        index += 1;
    }
    Some((argv, redirects))
}

/// The cwd a `cd`-family member hands the members after it, or `None` when it is not one: the
/// analyzer's own tracking ([`grep_engine::resolve_cd`]), so a member's directory cannot disagree
/// with the engine's cwd gate. `Err` is the refusal for a change this tracking cannot follow — an
/// unknown spelling, a redirection before the command word, a refused target, or any of them beside
/// a pipe. A step run in the wrong directory is a wrong answer, not a missing one.
fn tracked_cd(
    words: &[grep_engine::GrepWord],
    text: &str,
    cwd: &Path,
    piped: bool,
) -> Result<Option<PathBuf>, String> {
    let platform = ShellPlatform::Windows;
    // The member's command word (punctuation and a leading redirection take no position), with
    // whether it is the member's first: a redirect-only member's first spelling stands in.
    let command = command_word_index(words).map(|at| (at, words[at].value.as_str()));
    let (leads, verb) = match command {
        Some((at, verb)) => (at == 0, verb),
        None => (false, text.split_whitespace().next().unwrap_or("")),
    };
    // One side of a pipe is its own interpreter in cmd.exe, so which directory the members after it
    // see is unanswerable here.
    if piped && names_cd_family(verb) {
        return Err(untrackable_cd(
            text,
            "runs on one side of a pipe, which the shell gives an interpreter of its own",
        ));
    }
    if grep_engine::is_cd_segment(verb, platform) {
        if !leads {
            return Err(untrackable_cd(
                text,
                "cannot be read where the tracking starts",
            ));
        }
        return grep_engine::resolve_cd(text, cwd, Path::new(""), platform)
            .map(Some)
            .map_err(|_| untrackable_cd(text, "is a form the runner cannot track"));
    }
    if grep_engine::is_cd_spelling(verb, platform) {
        return Err(untrackable_cd(
            text,
            "is a spelling of cmd.exe's own directory change that the runner cannot track",
        ));
    }
    Ok(None)
}

/// Whether one word names cmd.exe's directory-change family in any spelling the tracking reads.
#[must_use]
fn names_cd_family(word: &str) -> bool {
    let platform = ShellPlatform::Windows;
    grep_engine::is_cd_segment(word, platform) || grep_engine::is_cd_spelling(word, platform)
}

/// The refusal for a `cd`-family member inside one of cmd.exe's keyword forms (`if exist x cd
/// sub`), or `None` when the command word is no keyword form. The keyword's condition decides
/// whether that `cd` runs, and this model does not evaluate conditions, so the members after it
/// would run in a directory the shell might not have used.
fn keyword_cd(words: &[grep_engine::GrepWord], text: &str) -> Option<String> {
    const KEYWORD_FORMS: &[&str] = &["if", "else", "for"];
    let at = command_word_index(words)?;
    let key = windows::verb_key(&words[at].value);
    if !key
        .as_deref()
        .is_some_and(|key| KEYWORD_FORMS.contains(&key))
    {
        return None;
    }
    words[at + 1..]
        .iter()
        .any(|word| names_cd_family(command_word(&word.value)))
        .then(|| {
            format!(
                "the line's member `{text}` runs a directory change inside one of the \
                 shell's own keyword forms, whose condition decides whether it runs at \
                 all, so the directory the line is left in is not something this model \
                 can read"
            )
        })
}

/// The refusal for a `cd`-family member this tracking cannot follow.
fn untrackable_cd(text: &str, why: &str) -> String {
    format!(
        "the line's `cd` member `{text}` {why}, so a step of its own after it cannot be \
         run in the directory the shell would have used"
    )
}

/// The agent-facing failure for a line [`own_image_plan`] refused: the shared
/// [`super::REFUSAL_FRAME`] plus this entry point's consequence.
#[must_use]
pub(super) fn refusal_message(cause: &str) -> String {
    format!(
        "{}{cause}. This is not the command's output.",
        super::REFUSAL_FRAME
    )
}

/// Whether a group whose first step joins with `join` runs after the group before it reported
/// `previous` — cmd.exe's rule on cmd's errorlevel: `&&` needs a zero, `||` any non-zero (a
/// signal-killed member has no code), and `&` and the first step always run. A skipped group leaves
/// the errorlevel in place.
#[must_use]
fn runs_after(join: Join, previous: Option<i32>) -> bool {
    match join {
        Join::And => previous == Some(0),
        Join::Or => previous != Some(0),
        Join::First | Join::Always | Join::Pipe => true,
    }
}

/// The plan's pipe groups: a step whose join is [`Join::Pipe`] continues the group before it, every
/// other join starts a new one.
#[must_use]
fn pipe_groups(steps: &[Step]) -> Vec<std::ops::Range<usize>> {
    let mut groups = Vec::new();
    let mut start = 0;
    for (index, step) in steps.iter().enumerate() {
        if index > 0 && step.join != Join::Pipe {
            groups.push(start..index);
            start = index;
        }
    }
    if !steps.is_empty() {
        groups.push(start..steps.len());
    }
    groups
}

struct MemberRun {
    child: Child,
    /// The member's pid, taken from the child at spawn — what the memory watchdog samples, while
    /// the member is in its set.
    pid: u32,
    status: Option<std::process::ExitStatus>,
}

/// How many bytes a plan run's capture readers may keep: one budget per stream ([`CaptureBudget`]),
/// shared by every member writing it.
struct CaptureBudgets {
    stdout: CaptureBudget,
    stderr: CaptureBudget,
}

impl CaptureBudgets {
    fn new() -> Self {
        Self {
            stdout: CaptureBudget::new(SHELL_PIPE_READ_CAP),
            stderr: CaptureBudget::new(SHELL_PIPE_READ_CAP),
        }
    }
}

/// Run a plan: every group in order, each member spawned with the containment the single-child
/// runner gives its one child, its output captured into the run's streams, and the run's bounds —
/// one deadline, one memory cadence, one capture budget per stream, one output drain — applied to
/// the plan as a whole. The result maps onto the same [`ShellRunResult`] variants a shell run
/// produces; a completed run reports the last executed group's last member's status.
pub(super) async fn run(
    plan: &Plan,
    timeout: Duration,
    drain_windows: super::DrainWindows,
    memory_limit: Option<u64>,
    owner: RunOwner,
) -> ShellRunResult {
    let start = std::time::Instant::now();
    let mut tree = Tree::new(owner);
    // Kill-on-drop: an aborted task must not orphan a member. Disarmed on every path that reaped
    // them or ended the tree itself.
    let mut kill_guard = KillOnDrop::new(tree.clone());
    let cancel = tokio_util::sync::CancellationToken::new();
    let budgets = CaptureBudgets::new();
    let mut readers = Readers::default();
    let mut watchdog = Watchdog::new(Some(timeout));
    // cmd's errorlevel: the last executed group's status gates the next, and a skipped group leaves
    // it in place.
    let mut previous: Option<i32> = None;
    let mut reported: Option<std::process::ExitStatus> = None;

    for group in pipe_groups(&plan.steps) {
        if !runs_after(plan.steps[group.start].join, previous) {
            continue;
        }
        let mut members =
            match spawn_group(plan, group, &mut tree, &mut readers, &budgets, &cancel).await {
                Ok(members) => members,
                // Every group was killed and reaped by the spawn path, so the guard is disarmed.
                // The capture readers are cancelled too, or one would outlive the run.
                Err(e) => {
                    cancel.cancel();
                    kill_guard.disarm();
                    return ShellRunResult::SpawnFailed(e);
                }
            };
        let named_pid = members.first().map(|member| member.pid);
        match wait_group(&mut members, &mut watchdog, memory_limit).await {
            GroupEnd::Reaped => {
                let last = members.last().and_then(|member| member.status);
                previous = last.and_then(|status| status.code());
                reported = last;
            }
            GroupEnd::TimedOut => {
                end_group(&tree, &mut members, &mut kill_guard).await;
                let (stdout, stderr) =
                    collect_stopped(&cancel, &mut readers, drain_windows.cancel).await;
                return ShellRunResult::TimedOut {
                    stdout,
                    stderr,
                    pid: named_pid,
                    elapsed: start.elapsed(),
                };
            }
            GroupEnd::MemoryExceeded { used, limit } => {
                end_group(&tree, &mut members, &mut kill_guard).await;
                let (stdout, stderr) =
                    collect_stopped(&cancel, &mut readers, drain_windows.cancel).await;
                return ShellRunResult::MemoryExceeded {
                    stdout,
                    stderr,
                    pid: named_pid,
                    elapsed: start.elapsed(),
                    used,
                    limit,
                };
            }
            GroupEnd::Failed(e) => {
                // A member that could not be reaped may still be running: the guard stays armed and
                // ends the run's tree.
                return ShellRunResult::SpawnFailed(e);
            }
        }
    }

    // Every group ran or was skipped: the job is kept rather than closed.
    kill_guard.disarm();
    let drained = readers.drain(drain_windows.drain).await;
    // The first group of a non-empty plan always runs: no status here means a plan nobody built — a
    // failed run, not a panic.
    let Some(status) = reported else {
        return ShellRunResult::SpawnFailed(io::Error::other("the plan has no step to run"));
    };
    if drained {
        tree.retain_after_completion();
        let (stdout, stderr) = readers.collect(drain_windows.cancel).await;
        return ShellRunResult::Completed {
            stdout,
            stderr,
            status,
            elapsed: start.elapsed(),
        };
    }
    // The drain bound was exceeded: a leftover process still holds a capture pipe. The whole tree
    // is stopped, and a stop that took is a completed run.
    super::leftover_result(
        super::LeftoverPolicy::Command,
        tree,
        &mut readers,
        &cancel,
        drain_windows,
        super::RunEnd {
            status,
            scope: None,
            start,
        },
    )
    .await
}

/// Spawn one group's members left to right, connecting them with real pipes the runner owns. A
/// member that cannot be spawned, or a redirect the runner cannot open, ends the group: the tree is
/// ended and the members already started are reaped here.
async fn spawn_group(
    plan: &Plan,
    group: std::ops::Range<usize>,
    tree: &mut Tree,
    readers: &mut Readers,
    budgets: &CaptureBudgets,
    cancel: &tokio_util::sync::CancellationToken,
) -> io::Result<Vec<MemberRun>> {
    let mut members: Vec<MemberRun> = Vec::with_capacity(group.len());
    // What the member before this one left to read, or `None` for the group's first, whose stdin is
    // inherited.
    let mut feed: Option<Pipe> = None;
    for index in group.clone() {
        let step = &plan.steps[index];
        let mut cmd = match &step.run {
            Run::Shell { text } => build_shell_command(text, &step.cwd),
            Run::Own { args, .. } => build_program_command(&plan.exe, args, &step.cwd),
        };
        // The member's own redirects, applied by the runner: a `2>&1` whose stdout the runner still
        // owns makes the wiring below share that destination.
        let applied = match &step.run {
            Run::Own { redirects, .. } => match apply_redirects(&mut cmd, redirects, &step.cwd) {
                Ok(applied) => applied,
                // A redirect the runner cannot open ends the group as a failed spawn does: this
                // group's earlier members are reaped here, letting the caller disarm the kill
                // guard.
                Err(e) => {
                    end_group_members(tree, &mut members).await;
                    return Err(e);
                }
            },
            Run::Shell { .. } => AppliedRedirects::default(),
        };
        let fed_by_pipe = feed.is_some();
        if fed_by_pipe && !applied.streams.contains(&Stream::Stdin) {
            cmd.stdin(Stdio::piped());
        }
        // stdout is piped unless redirected: a non-last member's pipe is the next member's input,
        // the last's the run's capture.
        if !applied.streams.contains(&Stream::Stdout) {
            cmd.stdout(Stdio::piped());
        }
        if !applied.streams.contains(&Stream::Stderr) {
            cmd.stderr(Stdio::piped());
        }
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(e) => {
                end_group_members(tree, &mut members).await;
                return Err(e);
            }
        };
        // The platform answers `None` only once the child is reaped, which the wait path below
        // does: the pid is what the memory watchdog samples.
        let pid = child
            .id()
            .expect("a freshly spawned child still has its pid");
        tree.attach(&child);
        match feed.take() {
            // The first member of the group: its stdin is this process's own.
            None => {}
            Some(pipe) => match child.stdin.take() {
                Some(write_end) => connect_pipe(pipe, write_end),
                // The member's own redirect took its stdin (`… | grep x . < in.txt`): the redirect
                // wins, so the producer's pipe is closed.
                None => drop(pipe),
            },
        }
        let piped = index + 1 < group.end;
        let mut stdout = child.stdout.take();
        let mut stderr = child.stderr.take();
        if piped {
            feed = Some(Pipe {
                stdout: stdout.take(),
                // A merged stderr is one of the streams the consumer's input carries; without a
                // merge it stays the run's stderr channel.
                stderr: if applied.merge_into_stdout {
                    stderr.take()
                } else {
                    None
                },
            });
        }
        if let Some(pipe) = stdout {
            readers.push(
                Captured::Stdout,
                pipe,
                budgets.stdout.clone(),
                cancel.clone(),
            );
        }
        if let Some(pipe) = stderr {
            // A merged stderr is the member's stdout destination, so its bytes join the run's
            // captured stdout and its budget.
            let (stream, budget) = if applied.merge_into_stdout {
                (Captured::Stdout, budgets.stdout.clone())
            } else {
                (Captured::Stderr, budgets.stderr.clone())
            };
            readers.push(stream, pipe, budget, cancel.clone());
        }
        members.push(MemberRun {
            child,
            pid,
            status: None,
        });
    }
    Ok(members)
}

/// The pipe between two members of a group.
struct Pipe {
    /// The producer's stdout, or `None` when a redirect of its own sent it elsewhere. A `2>&1`
    /// written before such a `>` still feeds this pipe; a pipe nothing writes into is closed.
    stdout: Option<ChildStdout>,
    /// The producer's stderr, when it merged into its stdout: the pipe's input too when a later `>`
    /// took stdout over, otherwise that stdout's destination, fed by a second pump.
    stderr: Option<ChildStderr>,
}

/// Connect the pipe the member before left to the member just spawned: its stdout into the
/// consumer's stdin, plus its stderr when the producer merged the two. A producer with nothing to
/// read leaves the consumer's input dropped, the end-of-input cmd.exe's pipeline gives it.
fn connect_pipe(pipe: Pipe, write_end: ChildStdin) {
    match (pipe.stdout, pipe.stderr) {
        (Some(stdout), Some(stderr)) => {
            let shared = SharedStdin::new(write_end);
            spawn_merged_copy(stdout, shared.clone());
            spawn_merged_copy(stderr, shared);
        }
        (Some(stdout), None) => spawn_pipe_copy(stdout, write_end),
        // The member's own `>` sent stdout to a file, but its `2>&1` came first: the merged stream
        // is the pipe's input even though nothing writes stdout into it.
        (None, Some(stderr)) => spawn_pipe_copy(stderr, write_end),
        (None, None) => drop(write_end),
    }
}

/// The write end of one pipe between two members, shared by the pumps that feed it: each takes the
/// handle for one chunk, and the input closes when the last handle drops.
#[derive(Clone)]
struct SharedStdin(Arc<tokio::sync::Mutex<ChildStdin>>);

impl SharedStdin {
    fn new(write_end: ChildStdin) -> Self {
        SharedStdin(Arc::new(tokio::sync::Mutex::new(write_end)))
    }
}

/// Copy one member's stream into the next member's stdin. The task ends when either end does: the
/// consumer exiting drops the producer's next write, the producer exiting closes the consumer's
/// input. Deliberately not bounded by the capture budget: a pipeline member's stream must reach its
/// consumer whole.
fn spawn_pipe_copy(
    mut from: impl tokio::io::AsyncRead + Unpin + Send + 'static,
    mut to: ChildStdin,
) {
    tokio::spawn(async move {
        let _ = tokio::io::copy(&mut from, &mut to).await;
    });
}

/// Copy one of a member's two merged streams into the shared write end of its pipe, one chunk at a
/// time so the streams interleave.
fn spawn_merged_copy(
    mut from: impl tokio::io::AsyncRead + Unpin + Send + 'static,
    to: SharedStdin,
) {
    tokio::spawn(async move {
        let mut buf = [0_u8; MERGED_COPY_CHUNK];
        loop {
            match from.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(read) => {
                    let mut write_end = to.0.lock().await;
                    if write_end.write_all(&buf[..read]).await.is_err() {
                        break;
                    }
                }
            }
        }
    });
}

const MERGED_COPY_CHUNK: usize = 8 * 1024;

/// How waiting for one group's members ended; the bounds are the shared [`Watchdog`]'s.
enum GroupEnd {
    Reaped,
    TimedOut,
    MemoryExceeded { used: u64, limit: u64 },
    Failed(io::Error),
}

/// Wait for every member of one group under the run's shared bounds, recording each member's status
/// as it is reaped.
async fn wait_group(
    members: &mut [MemberRun],
    watchdog: &mut Watchdog,
    memory_limit: Option<u64>,
) -> GroupEnd {
    // The statuses land here because each member's own wait future borrows it. Every member arrives
    // unwaited and un-reaped, so one without a status is still running.
    debug_assert!(
        members.iter().all(|member| member.status.is_none()),
        "a member is waited for as soon as it is spawned, never twice"
    );
    let mut statuses: Vec<Option<std::process::ExitStatus>> = vec![None; members.len()];
    // The pids the watchdog samples: a reaped member leaves both sets at once.
    let mut live: Vec<(usize, u32)> = members
        .iter()
        .enumerate()
        .map(|(index, member)| (index, member.pid))
        .collect();
    let end = {
        let mut pending: FuturesUnordered<_> = members
            .iter_mut()
            .enumerate()
            .map(|(index, member)| member.child.wait().map(move |result| (index, result)))
            .collect();
        loop {
            tokio::select! {
                biased;
                Some((index, result)) = pending.next() => {
                    match result {
                        Ok(status) => {
                            statuses[index] = Some(status);
                            live.retain(|(at, _)| *at != index);
                        }
                        Err(e) => break GroupEnd::Failed(e),
                    }
                    if statuses.iter().all(Option::is_some) {
                        break GroupEnd::Reaped;
                    }
                }
                () = &mut watchdog.deadline => break GroupEnd::TimedOut,
                _ = watchdog.sample.tick() => {
                    let pids: Vec<u32> = live.iter().map(|(_, pid)| *pid).collect();
                    if let Some(limit) = memory_limit
                        && let Some(sample) = watchdog.measure(&pids, limit)
                    {
                        break GroupEnd::MemoryExceeded {
                            used: sample.used,
                            limit: sample.limit,
                        };
                    }
                }
            }
        }
    };
    match end {
        GroupEnd::Reaped => {
            for (member, status) in members.iter_mut().zip(statuses) {
                member.status = status;
            }
            GroupEnd::Reaped
        }
        other => other,
    }
}

/// End the group the run was waiting for: each member is signalled (the fallback where containment
/// could not be established), the tree ends them together, then they are reaped.
async fn end_group(tree: &Tree, members: &mut [MemberRun], kill_guard: &mut KillOnDrop) {
    end_group_members(tree, members).await;
    // Reaped — disarm the guard (the explicit kill already ran).
    kill_guard.disarm();
}

/// [`end_group`]'s kill-and-reap for a caller that owns the disarm decision.
async fn end_group_members(tree: &Tree, members: &mut [MemberRun]) {
    for member in members.iter_mut() {
        let _ = member.child.start_kill();
    }
    tree.terminate();
    for member in members.iter_mut() {
        let _ = member.child.wait().await;
    }
}

/// Collect a run being stopped: cancel the capture readers and take what they hold, so every stop
/// path reports its partial output instead of a hang.
async fn collect_stopped(
    cancel: &tokio_util::sync::CancellationToken,
    readers: &mut Readers,
    cancel_grace: Duration,
) -> (Vec<u8>, Vec<u8>) {
    cancel.cancel();
    readers.collect(cancel_grace).await
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::super::{SHELL_PIPE_TAIL_CAP, TRUNCATED_MIDDLE};
    use super::*;

    /// The image and root every case runs against: shapes a real install has, never touched.
    const EXE: &str = r"C:\Program Files\MahBot\mahbot.exe";
    const ROOT: &str = r"C:\ws";

    fn shell(text: &str, conn: &str) -> (Member, String) {
        (
            Member::Shell {
                text: text.to_string(),
            },
            conn.to_string(),
        )
    }

    fn own(argv: &[&str], redirects: &[&str], cwd: &str, conn: &str) -> (Member, String) {
        (
            Member::Own {
                argv: argv.iter().map(|word| (*word).to_string()).collect(),
                redirects: redirects.iter().map(|word| (*word).to_string()).collect(),
                cwd: PathBuf::from(cwd),
            },
            conn.to_string(),
        )
    }

    fn served(cwd: &str, conn: &str) -> (Member, String) {
        own(
            &["__grep-engine", "--spec-file", r"C:\tmp\spec.json"],
            &[],
            cwd,
            conn,
        )
    }

    fn plan(members: &[(Member, String)]) -> Plan {
        build_at(ROOT, members).expect("a decomposable line")
    }

    fn build_at(root: &str, members: &[(Member, String)]) -> Result<Plan, Refusal> {
        build(members, Path::new(EXE), &tracked_root_of(root))
    }

    fn tracked_root_of(root: &str) -> PathBuf {
        grep_engine::canonical_or_lexical(Path::new(root), ShellPlatform::Windows)
    }

    fn direct_plan(command: &str) -> Plan {
        match own_image_plan(
            Executed(command),
            Written(command),
            Path::new(EXE),
            Path::new(ROOT),
        ) {
            OwnImage::Direct(plan) => plan,
            OwnImage::Refused(cause) => panic!("{command}: refused: {cause}"),
            OwnImage::None => panic!("{command}: not read as an own-image line"),
        }
    }

    fn refusal_cause(command: &str) -> String {
        match own_image_plan(
            Executed(command),
            Written(command),
            Path::new(EXE),
            Path::new(ROOT),
        ) {
            OwnImage::Refused(cause) => cause,
            OwnImage::Direct(_) | OwnImage::None => {
                panic!("{command}: expected a refusal")
            }
        }
    }

    fn shell_text(step: &Step) -> &str {
        match &step.run {
            Run::Shell { text } => text,
            Run::Own { .. } => panic!("expected a shell step"),
        }
    }

    fn step_cwds(plan: &Plan) -> Vec<&Path> {
        plan.steps.iter().map(|step| step.cwd.as_path()).collect()
    }

    /// A verbatim member that is a plain call of this service's own program becomes an own step, so
    /// `mahbot … && grep …` is the runner's rather than a refusal.
    #[test]
    fn a_fold_member_that_calls_the_image_becomes_an_own_step() {
        for (members, args) in [
            (vec![shell("mahbot -V", "")], ["-V"].as_slice()),
            (
                vec![shell("echo hi", "&&"), shell("mahbot -V", "")],
                ["-V"].as_slice(),
            ),
            (
                vec![shell(r#""C:\Program Files\MahBot\mahbot.exe" debug"#, "")],
                ["debug"].as_slice(),
            ),
            // cmd.exe's `@` no-echo prefix, glued or alone: not a word of the command it opens, so
            // the argv is what follows it.
            (vec![shell("@mahbot -V", "")], ["-V"].as_slice()),
            (vec![shell("@ mahbot -V", "")], ["-V"].as_slice()),
            // A redirection written before the command takes no command position: the call is the
            // one it names, and the redirection is its own.
            (vec![shell("> out.txt mahbot -V", "")], ["-V"].as_slice()),
            (
                vec![
                    shell("grep -n x f.txt", "&&"),
                    shell("2> err.txt mahbot debug", ""),
                ],
                ["debug"].as_slice(),
            ),
        ] {
            let plan = build_at(ROOT, &members).expect("a call of the image is the runner's");
            let own: Vec<&Step> = plan
                .steps
                .iter()
                .filter(|step| matches!(step.run, Run::Own { .. }))
                .collect();
            assert_eq!(own.len(), 1, "{members:?}");
            let Run::Own { args: argv, .. } = &own[0].run else {
                unreachable!("filtered to the own step");
            };
            assert_eq!(argv, args, "{members:?}");
        }
        let redirected = plan(&[shell("> out.txt mahbot -V", "")]);
        let Run::Own { redirects, .. } = &redirected.steps[0].run else {
            panic!("a call of the image is an own step");
        };
        assert_eq!(redirects, &[">".to_string(), "out.txt".to_string()]);
        for text in [
            "echo mahbot",
            "type mahbot.exe",
            "echo (mahbot -V)",
            "echo @mahbot -V",
            "echo hi > mahbot.exe",
            "echo hi < mahbot -V.txt",
            "cmd /c dir mahbot",
            "cmd -c dir mahbot",
            r#"cmd /c "dir mahbot""#,
            r#"powershell -c "Get-Process mahbot""#,
            r"start /d C:\ws notepad mahbot",
            "mahbot.bat -V",
            "mahbot.com -V",
        ] {
            let plan = plan(&[shell(text, "&&"), served(ROOT, "")]);
            assert_eq!(plan.steps.len(), 2, "{text}");
        }
    }

    /// A fold whose shell state a later fold would have observed is refused: each fold is a fresh
    /// cmd.exe. A `cd`, `pushd <target>` and a console verb are allowed.
    #[test]
    fn a_state_changing_fold_before_another_fold_refuses_the_line() {
        for member in ["set MAHBOT_TEST=1", "path C:\\other", "pushd src"] {
            let refusal = build_at(
                ROOT,
                &[
                    shell(member, "&&"),
                    served(ROOT, "&&"),
                    shell("echo done", ""),
                ],
            )
            .expect_err("the state dies with the fold");
            assert!(matches!(refusal, Refusal::Shape(_)), "{member}: {refusal}");
        }

        plan(&[shell("set MAHBOT_TEST=1", "&&"), served(ROOT, "")]);
        plan(&[shell("cd src", "&&"), served(r"C:\ws\src", "")]);
        plan(&[shell("pushd src", "&&"), served(r"C:\ws\src", "")]);
        plan(&[
            shell("color 0A", "&&"),
            served(ROOT, "&&"),
            shell("echo done", ""),
        ]);
    }

    /// A line naming the image among other members is decomposed with the analyzer's own cmd.exe
    /// model, every plain call of the image becoming an own step.
    #[test]
    fn own_image_plan_decomposes_a_compound_line() {
        let root = tracked_root_of(ROOT);
        let sub = root.join("sub");
        let plan = direct_plan(&format!(r#"cd sub && "{EXE}" --version && echo done"#));
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(shell_text(&plan.steps[0]), "cd sub");
        assert_eq!(shell_text(&plan.steps[2]), "echo done");
        assert_eq!(plan.steps[2].join, Join::And);
        assert_eq!(
            step_cwds(&plan),
            vec![root.as_path(), sub.as_path(), sub.as_path()]
        );
        let Run::Own { args, .. } = &plan.steps[1].run else {
            panic!("the call of the image is an own step");
        };
        assert_eq!(args, &["--version"]);

        let plan = direct_plan(&format!(r#""{EXE}" -V | head -3"#));
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[1].join, Join::Pipe);
        assert_eq!(pipe_groups(&plan.steps), vec![0..2]);
        assert_eq!(shell_text(&plan.steps[1]), "head -3");
        assert_eq!(step_cwds(&plan), vec![root.as_path(), root.as_path()]);

        let plan = direct_plan(&format!(r#""{EXE}" debug --db board "SELECT 1" > out.txt"#));
        let Some((args, redirects, _)) = plan.direct_own() else {
            panic!("a lone call is one own step");
        };
        assert_eq!(args, &["debug", "--db", "board", "SELECT 1"]);
        assert_eq!(redirects, &[">".to_string(), "out.txt".to_string()]);

        let plan = direct_plan(&format!(r#""{EXE}" -V 2>&1 | head -2"#));
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[1].join, Join::Pipe);
        let Run::Own { args, redirects } = &plan.steps[0].run else {
            panic!("the call of the image is an own step");
        };
        assert_eq!(args, &["-V"]);
        assert_eq!(redirects, &["2>&1".to_string()]);
    }

    /// A shape the generic decomposition cannot represent is refused through the plan's own
    /// refusals, never handed to the shell.
    #[test]
    fn an_unrepresentable_own_image_line_is_refused() {
        // A launcher spelling: the member names the image, but not in a command position the runner
        // can spawn.
        for command in ["start mahbot -V", "cmd /c mahbot bench-openrouter"] {
            let cause = refusal_cause(command);
            assert!(cause.contains("runs `mahbot` itself"), "{command}: {cause}");
        }
        // A dup the runner has no destination for, on a member it spawns itself.
        let cause = refusal_cause("mahbot -V >&2");
        assert!(cause.contains("`>&2`"), "{cause}");
        // A `cd` the tracking cannot follow: the call after it would run in a directory the shell
        // would not have used.
        let cause = refusal_cause("cd /x && mahbot -V");
        assert!(cause.contains("`cd` member"), "{cause}");
        // A `%…%` argument cmd.exe would have expanded before the image saw it: not one plain call,
        // so refused.
        let cause = refusal_cause("mahbot -V %TEMP%");
        assert!(cause.contains("runs `mahbot` itself"), "{cause}");
        // A call the line *opens* with, whose text carries no spelling of the image's path: the
        // bare name is read in command position, so the call is refused.
        let cause = refusal_cause("mahbot -V (x)");
        assert!(cause.contains("cannot be read"), "{cause}");
        // The same line with the call further along: the reading walks the connectors the tokenizer
        // still sees, and the path spelling catches what it cannot.
        let cause = refusal_cause("cd sub && mahbot -V (x)");
        assert!(cause.contains("cannot be read"), "{cause}");
        let cause = refusal_cause(r"cd sub && C:\Program Files\MahBot\mahbot.exe -V (x)");
        assert!(cause.contains("cannot be read"), "{cause}");
        // cmd.exe's own punctuation does not hide a call: the `@` no-echo prefix and a group's
        // parentheses, in both spellings the model can be given.
        for command in ["@start mahbot -V", "@cmd /c mahbot -V"] {
            let cause = refusal_cause(command);
            assert!(cause.contains("runs `mahbot` itself"), "{command}: {cause}");
        }
        for command in [
            "(mahbot -V)",
            "( mahbot -V )",
            "mahbot -V )",
            "(cd x & mahbot -V)",
        ] {
            let cause = refusal_cause(command);
            assert!(cause.contains("cannot be read"), "{command}: {cause}");
        }
    }

    /// The cwd every member carries: in `cd src && grep -rn x . | head -3` the tail's fold starts
    /// where the search tracked, not in the line's own cwd.
    #[test]
    fn the_cwd_a_fold_starts_in_is_the_members_own() {
        let root = tracked_root_of(ROOT);
        let plan = plan(&[
            shell("cd src", "&&"),
            served(r"C:\ws\src", "|"),
            shell("head -3", ""),
        ]);
        assert_eq!(
            step_cwds(&plan),
            vec![
                root.as_path(),
                Path::new(r"C:\ws\src"),
                Path::new(r"C:\ws\src")
            ]
        );
        // … the same directory the runner tracks for the same line spelled with this service's own
        // call.
        let generic = direct_plan(&format!(r#"cd src && "{EXE}" -V | head -3"#));
        assert_eq!(generic.steps.len(), plan.steps.len());
        assert_eq!(generic.steps[1].cwd, generic.steps[2].cwd);
        assert!(generic.steps[2].cwd.ends_with("src"));
    }

    #[cfg(unix)]
    fn shell_plan(steps: &[(&str, Join)]) -> Plan {
        Plan {
            steps: steps
                .iter()
                .map(|(text, join)| Step {
                    run: Run::Shell {
                        text: (*text).to_string(),
                    },
                    cwd: std::env::temp_dir(),
                    join: *join,
                })
                .collect(),
            exe: PathBuf::from(EXE),
        }
    }

    #[cfg(unix)]
    async fn run_plan(plan: &Plan) -> ShellRunResult {
        run(
            plan,
            Duration::from_secs(20),
            crate::tools::shell::DrainWindows::with_drain(Duration::from_secs(5)),
            None,
            RunOwner::Agent,
        )
        .await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_group_runs_only_when_its_connector_says_so() {
        let skipped = run_plan(&shell_plan(&[
            ("exit 3", Join::First),
            ("echo never", Join::And),
        ]))
        .await;
        let ShellRunResult::Completed { stdout, status, .. } = skipped else {
            panic!("a completed run");
        };
        assert!(stdout.is_empty(), "the `&&` group must not run");
        assert_eq!(status.code(), Some(3), "the failed group's status stays");

        let ran = run_plan(&shell_plan(&[
            ("exit 3", Join::First),
            ("echo after-failure", Join::Or),
        ]))
        .await;
        let ShellRunResult::Completed { stdout, status, .. } = ran else {
            panic!("a completed run");
        };
        assert_eq!(String::from_utf8_lossy(&stdout), "after-failure\n");
        assert_eq!(status.code(), Some(0), "the last member's status");
    }

    /// A pipeline is gated by its head's connector: an unsatisfied `&&` before the head skips the
    /// whole group. A fold around the head would have run it anyway.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unsatisfied_head_takes_its_pipeline_with_it() {
        let result = run_plan(&shell_plan(&[
            ("exit 3", Join::First),
            ("echo x", Join::And),
            ("cat", Join::Pipe),
        ]))
        .await;
        let ShellRunResult::Completed { stdout, status, .. } = result else {
            panic!("a completed run");
        };
        assert!(stdout.is_empty(), "the `&&` group must not run");
        assert_eq!(status.code(), Some(3), "the failed group's status stays");
    }

    /// `steps` as a plan of own-image steps running `sh`, so the redirect and pipe wiring of an own
    /// step is driven here too.
    #[cfg(unix)]
    fn program_plan(steps: &[(&[&str], &[&str], Join)]) -> Plan {
        Plan {
            steps: steps
                .iter()
                .map(|(args, redirects, join)| Step {
                    run: Run::Own {
                        args: args.iter().map(|word| (*word).to_string()).collect(),
                        redirects: redirects.iter().map(|word| (*word).to_string()).collect(),
                    },
                    cwd: std::env::temp_dir(),
                    join: *join,
                })
                .collect(),
            exe: PathBuf::from("/bin/sh"),
        }
    }

    /// `> out.txt 2>&1`: the merge follows the stdout the member's own `>` left, so both streams
    /// are the one file.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_merge_after_a_redirect_takes_that_redirects_destination() {
        let dir = std::env::temp_dir();
        let target = dir.join(format!("plan-merge-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&target);
        let result = run_plan(&program_plan(&[(
            &["-c", "echo out; echo err >&2"],
            &[">", &target.to_string_lossy(), "2>&1"],
            Join::First,
        )]))
        .await;
        let ShellRunResult::Completed { stdout, .. } = result else {
            panic!("a completed run");
        };
        assert!(
            stdout.is_empty(),
            "the member's own redirect took its streams: {}",
            String::from_utf8_lossy(&stdout)
        );
        let written = std::fs::read_to_string(&target).expect("the redirect's file");
        let mut lines: Vec<&str> = written.lines().collect();
        lines.sort_unstable();
        assert_eq!(lines, ["err", "out"]);
        let _ = std::fs::remove_file(&target);
    }

    /// `2> err.txt 2>&1`: the merge comes later, so it re-points stderr at stdout's destination —
    /// the caller's capture — as cmd.exe's left-to-right application does.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_merge_after_a_redirect_overrides_it() {
        let dir = std::env::temp_dir();
        let target = dir.join(format!("plan-override-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&target);
        let result = run_plan(&program_plan(&[(
            &["-c", "echo out; echo err >&2"],
            &["2>", &target.to_string_lossy(), "2>&1"],
            Join::First,
        )]))
        .await;
        let ShellRunResult::Completed { stdout, stderr, .. } = result else {
            panic!("a completed run");
        };
        // Both streams arrive in the run's stdout, in the order the readers were created (the
        // module docs' residuals).
        assert_eq!(String::from_utf8_lossy(&stdout), "out\nerr\n");
        assert!(
            stderr.is_empty(),
            "the later merge left no stderr channel: {}",
            String::from_utf8_lossy(&stderr)
        );
        assert_eq!(
            std::fs::read_to_string(&target).expect("the redirect's file"),
            ""
        );
        let _ = std::fs::remove_file(&target);
    }

    /// A member that floods stdout cannot truncate another member's stderr: each stream has a
    /// budget, and the flood is written before the marker so a shared budget would lose it.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_flooded_stdout_does_not_truncate_stderr() {
        let result = run_plan(&program_plan(&[(
            &["-c", "head -c 1048576 /dev/zero; echo marker >&2"],
            &[],
            Join::First,
        )]))
        .await;
        let ShellRunResult::Completed { stdout, stderr, .. } = result else {
            panic!("a completed run");
        };
        assert_eq!(
            stdout.len(),
            SHELL_PIPE_READ_CAP + SHELL_PIPE_TAIL_CAP + TRUNCATED_MIDDLE.len() + 2,
            "the head is the cap and the rest is kept as the stream's end"
        );
        assert_eq!(String::from_utf8_lossy(&stderr), "marker\n");
    }

    /// `2>&1 > out.txt` on a member of a pipe group: the merge came first, so the pipe was already
    /// the stderr's destination when the `>` took stdout over.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_merge_before_a_redirect_still_feeds_the_pipe() {
        let dir = std::env::temp_dir();
        let target = dir.join(format!("plan-merge-pipe-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&target);
        let result = run_plan(&program_plan(&[
            (
                &["-c", "echo out; echo err >&2"],
                &["2>&1", ">", &target.to_string_lossy()],
                Join::First,
            ),
            (&["-c", "cat"], &[], Join::Pipe),
        ]))
        .await;
        let ShellRunResult::Completed { stdout, .. } = result else {
            panic!("a completed run");
        };
        assert_eq!(String::from_utf8_lossy(&stdout), "err\n");
        assert_eq!(
            std::fs::read_to_string(&target).expect("the redirect's file"),
            "out\n"
        );
        let _ = std::fs::remove_file(&target);
    }

    /// A run past its deadline ends the whole run and reports a `TimedOut` naming the group it
    /// waited for — with what the members had already written still collected.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_plan_past_its_deadline_is_stopped_and_named() {
        // 300 ms is far past the member's own `echo`, so what it wrote is collected, and far short
        // of the 30 s it would sleep.
        let result = run(
            &shell_plan(&[("echo started; sleep 30", Join::First)]),
            Duration::from_millis(300),
            crate::tools::shell::DrainWindows::with_drain(Duration::from_secs(5)),
            None,
            RunOwner::Agent,
        )
        .await;
        let ShellRunResult::TimedOut {
            stdout,
            pid,
            elapsed,
            ..
        } = result
        else {
            panic!("expected a timeout, got {result:?}");
        };
        assert!(pid.is_some(), "the group the run waited for is named");
        assert!(
            elapsed < Duration::from_secs(20),
            "the watchdog must not wait out the member: {elapsed:?}"
        );
        assert!(
            String::from_utf8_lossy(&stdout).contains("started"),
            "the member's output up to the stop is collected: {}",
            String::from_utf8_lossy(&stdout)
        );
    }

    /// A run over its memory ceiling is ended like a timeout but reported as a memory failure of
    /// its own, never as one that ran out of time.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_plan_over_the_memory_ceiling_is_stopped() {
        /// Small enough that the member below crosses it long before the test machine's own limit
        /// could be relevant.
        const CEILING: u64 = 16 * 1024 * 1024;
        /// What the member holds — 64 MiB, four times the ceiling.
        const PAYLOAD: usize = 64 * 1024 * 1024;

        let result = run(
            &shell_plan(&[(
                &format!("x=$(yes x | head -c {PAYLOAD}); sleep 30"),
                Join::First,
            )]),
            Duration::from_secs(30),
            crate::tools::shell::DrainWindows::with_drain(Duration::from_secs(5)),
            Some(CEILING),
            RunOwner::Agent,
        )
        .await;
        let ShellRunResult::MemoryExceeded {
            used,
            limit,
            elapsed,
            ..
        } = result
        else {
            panic!("expected a memory failure, got {result:?}");
        };
        assert_eq!(limit, CEILING);
        assert!(
            used > limit,
            "the tripping sample exceeds the ceiling: {used}"
        );
        assert!(
            elapsed < Duration::from_secs(20),
            "the watchdog must not wait out the member: {elapsed:?}"
        );
    }

    /// A member that leaves a descendant holding the capture pipe open past the drain bound is
    /// stopped with the run's tree: the last member's status and the output collected so far are
    /// the result.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_leftover_holder_past_the_drain_bound_is_stopped() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let pid_path = tmp.path().join("leftover.pid");
        let command = format!("echo out; sleep 999 & echo $! > {}", pid_path.display());
        let result = run(
            &shell_plan(&[(command.as_str(), Join::First)]),
            Duration::from_secs(20),
            crate::tools::shell::DrainWindows::with_drain(Duration::from_millis(300)),
            None,
            RunOwner::Agent,
        )
        .await;
        let ShellRunResult::Completed { stdout, status, .. } = result else {
            panic!("expected Completed, got {result:?}");
        };
        assert_eq!(status.code(), Some(0), "the member's own status");
        assert!(
            String::from_utf8_lossy(&stdout).contains("out"),
            "what the member wrote before the bound is collected: {}",
            String::from_utf8_lossy(&stdout)
        );
        let pid: i32 = std::fs::read_to_string(&pid_path)
            .expect("the member wrote the descendant's pid")
            .trim()
            .parse()
            .expect("valid pid file");
        crate::util::test::wait_for_death(pid).await;
    }

    /// A redirect the runner cannot open for a later member of a group ends the group exactly as a
    /// failed spawn does: the members already spawned are killed and reaped.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_redirect_that_cannot_be_opened_ends_the_group() {
        let dir = std::env::temp_dir();
        let marker = dir.join(format!("plan-cleanup-{}.txt", std::process::id()));
        let _ = std::fs::remove_file(&marker);
        let target = dir.join(format!("plan-missing-{}/out.txt", std::process::id()));
        let result = run_plan(&program_plan(&[
            // A member that would write its marker a fifth of a second from now: the marker's
            // absence is the kill having reached it.
            (
                &[
                    "-c",
                    &format!("sleep 0.1; echo done > {}", marker.display()),
                ],
                &[],
                Join::First,
            ),
            // Its own redirect names a directory that does not exist, so the runner cannot open it
            // — while the member before it is already running, the pipe being their connect.
            (
                &["-c", "cat"],
                &[">", &target.to_string_lossy()],
                Join::Pipe,
            ),
        ]))
        .await;
        let ShellRunResult::SpawnFailed(_) = result else {
            panic!("expected a spawn failure, got {result:?}");
        };
        // Twice the member's own delay: the marker would be there by now had it survived.
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !marker.exists(),
            "the group's earlier member must be killed, not left running"
        );
    }
}
