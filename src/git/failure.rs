//! What a failed git step can honestly tell the owner: the step, git's own reason, and the outcome
//! the text proves.
//!
//! A cause the product cannot tell apart (a 403 that is either a scope or no write access, a 404 a
//! wrong path or a private repository) is never picked: the message repeats git's words.
//! Credentials are scrubbed here, once, so every surface that shows the text is covered.

use std::fmt;
use std::sync::LazyLock;

use regex::Regex;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitStep {
    /// Asking the destination which commits it carries.
    Probe,
    Pull,
    Push,
    /// Resolving what a press would do, before any network step.
    Sync,
}

impl GitStep {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Probe => "probe",
            Self::Pull => "pull",
            Self::Push => "push",
            Self::Sync => "sync",
        }
    }
}

/// What a failure proves; anything else stays [`Self::Unknown`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitFailureKind {
    /// No answer came back: DNS, connect, a dropped connection, the deadline.
    Unreachable,
    /// The remote answered and refused the credentials or access.
    AccessRefused,
    /// The remote answered and rejected the update, not for access.
    UpdateRejected,
    /// Local: git could not start, had no credential, or the repository is unusable.
    Local,
    /// The text settles nothing.
    Unknown,
}

impl GitFailureKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Unreachable => "unreachable",
            Self::AccessRefused => "access-refused",
            Self::UpdateRejected => "update-rejected",
            Self::Local => "local",
            Self::Unknown => "unknown",
        }
    }

    /// The claim the message makes; `None` when unknown.
    const fn clause(self) -> Option<&'static str> {
        match self {
            Self::Unreachable => Some("the remote could not be reached"),
            Self::AccessRefused => Some("the remote refused access"),
            Self::UpdateRejected => Some("the remote rejected the update"),
            Self::Local => Some("the failure was local"),
            Self::Unknown => None,
        }
    }
}

/// How much of git's text is kept: the cause can sit at either end, so the cut keeps both.
const MAX_REASON_BYTES: usize = 600;

const MAX_SHORT_REASON_BYTES: usize = 160;

/// Prefixes that are never the cause: hints, continuation lines, `To …`.
const CAUSE_SKIP_PREFIXES: &[&str] = &["hint:", "note:", "...", "to ", "from "];

/// One line cut to [`MAX_SHORT_REASON_BYTES`], keeping both ends: git's cause can sit at either end
/// of a long line.
fn cut_line(line: &str) -> String {
    if line.len() <= MAX_SHORT_REASON_BYTES {
        return line.to_string();
    }
    let head = MAX_SHORT_REASON_BYTES * 2 / 3;
    let tail = MAX_SHORT_REASON_BYTES / 3;
    format!(
        "{}\u{2026}{}",
        &line[..line.floor_char_boundary(head)],
        &line[line.ceil_char_boundary(line.len() - tail)..],
    )
}

/// One failed git step: what was attempted, what git said, what it proves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitFailure {
    step: GitStep,
    remote: Option<String>,
    kind: GitFailureKind,
    /// git's words, or the product's, scrubbed and capped.
    reason: String,
}

impl GitFailure {
    /// Build from git's text, scrubbed and capped.
    #[must_use]
    pub(crate) fn new(
        step: GitStep,
        remote: Option<&str>,
        kind: GitFailureKind,
        reason: &str,
    ) -> Self {
        Self {
            step,
            remote: remote.map(str::to_string),
            kind,
            reason: crate::util::truncate_sandwich(
                &redact(reason.trim()),
                MAX_REASON_BYTES,
                "git output",
            )
            .trim()
            .to_string(),
        }
    }

    /// A failure with no remote involved.
    #[must_use]
    pub(crate) fn local(step: GitStep, remote: Option<&str>, reason: &str) -> Self {
        Self::new(step, remote, GitFailureKind::Local, reason)
    }

    /// A failure from git's text, letting it decide what it proves.
    #[must_use]
    pub(crate) fn classified(step: GitStep, remote: Option<&str>, report: &str) -> Self {
        Self::new(step, remote, classify(report), report)
    }

    #[must_use]
    pub const fn step(&self) -> GitStep {
        self.step
    }

    #[must_use]
    pub const fn kind(&self) -> GitFailureKind {
        self.kind
    }

    #[must_use]
    pub fn remote(&self) -> Option<&str> {
        self.remote.as_deref()
    }

    /// The modal and log row.
    #[must_use]
    pub fn message(&self) -> String {
        self.sentence(&self.compose((!self.reason.is_empty()).then_some(self.reason.as_str())))
    }

    /// One line for the toast.
    #[must_use]
    pub fn toast(&self) -> String {
        self.sentence(&self.short())
    }

    /// One line for the sync tooltip, capped.
    #[must_use]
    pub fn short(&self) -> String {
        self.compose(self.cause_line().map(cut_line).as_deref())
    }

    fn sentence(&self, text: &str) -> String {
        format!(
            "Sync could not {}: {text}",
            self.action().unwrap_or_else(|| "run".to_string())
        )
    }

    /// The claim followed by `text`; a missing part is left out.
    fn compose(&self, text: Option<&str>) -> String {
        match (self.kind.clause(), text) {
            (Some(claim), Some(text)) => format!("{claim} \u{2014} {text}"),
            (Some(claim), None) => claim.to_string(),
            (None, Some(text)) => text.to_string(),
            (None, None) => "git gave no reason".to_string(),
        }
    }

    /// The first line that is not a header, a hint or trailing advice; the last is the fallback.
    fn cause_line(&self) -> Option<&str> {
        let mut first = None;
        let mut last = None;
        for line in self
            .reason
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            let skipped = CAUSE_SKIP_PREFIXES
                .iter()
                .any(|prefix| starts_with_ignore_case(line, prefix));
            if first.is_none() && !skipped {
                first = Some(line);
            }
            last = Some(line);
        }
        first.or(last)
    }

    /// Dedupe key: the step and the cause, measurements folded out. The step is in the key, so a
    /// probe's failure does not swallow a pull or push that failed the same way afterwards.
    #[must_use]
    pub fn dedupe_key(&self) -> String {
        static ELAPSED: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i)\bafter \d+ (?:ms|milliseconds?)\b")
                .expect("the elapsed pattern compiles")
        });
        format!(
            "{}:{}",
            self.step.label(),
            ELAPSED.replace_all(&self.reason, "after ? ms")
        )
    }

    /// What could not be done; `None` for the whole sync.
    fn action(&self) -> Option<String> {
        match self.step {
            GitStep::Probe => Some(format!(
                "ask {} what it carries",
                self.remote.as_deref().unwrap_or("the remote")
            )),
            GitStep::Pull => Some("pull".to_string()),
            GitStep::Push => Some("push".to_string()),
            GitStep::Sync => None,
        }
    }
}

/// Whether `line` opens with `prefix`, ASCII-case-insensitively.
fn starts_with_ignore_case(line: &str, prefix: &str) -> bool {
    line.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

/// git's report is both streams: refusal on stderr, a hook's reason on stdout.
pub(crate) fn report(stderr: &str, stdout: &str) -> String {
    [stderr.trim(), stdout.trim()]
        .into_iter()
        .filter(|stream| !stream.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Why a network git command did not answer.
#[derive(Debug)]
pub(crate) enum GitNetworkFailure {
    /// git could not be started at all.
    Spawn { command: String, error: String },
    /// Waiting for git failed, so its exit state is unknown.
    WaitFailed { command: String, error: String },
    /// No answer came back before the deadline.
    TimedOut { command: String, secs: u64 },
    /// git ran and exited non-zero; `stderr` and `stdout` are its report.
    Exited {
        command: String,
        status: Option<i32>,
        stderr: String,
        stdout: String,
    },
}

impl GitNetworkFailure {
    /// The failure to show, attributed to `step` and `remote`.
    #[must_use]
    pub(crate) fn into_failure(self, step: GitStep, remote: Option<&str>) -> GitFailure {
        match self {
            Self::Spawn { error, .. } => {
                GitFailure::local(step, remote, &format!("git could not be started: {error}"))
            }
            Self::WaitFailed { command, error } => GitFailure::local(
                step,
                remote,
                &format!("git {command} could not be waited for: {error}"),
            ),
            Self::TimedOut { secs, .. } => GitFailure::new(
                step,
                remote,
                GitFailureKind::Unreachable,
                &format!("no answer came back within {secs}s"),
            ),
            Self::Exited {
                status,
                stderr,
                stdout,
                ..
            } => {
                let report = report(&stderr, &stdout);
                let reason = if report.is_empty() {
                    // git exited silently: state the exit, never invent a cause.
                    status.map_or_else(String::new, |code| {
                        format!("git exited with status {code} and printed nothing")
                    })
                } else {
                    report
                };
                GitFailure::classified(step, remote, &reason)
            }
        }
    }
}

impl fmt::Display for GitNetworkFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn { command, error } => {
                write!(f, "git {command} could not be started: {error}")
            }
            Self::WaitFailed { command, error } => {
                write!(f, "git {command} could not be waited for: {error}")
            }
            Self::TimedOut { command, secs } => {
                write!(f, "git {command} timed out after {secs}s")
            }
            Self::Exited {
                command,
                stderr,
                stdout,
                ..
            } => write!(
                f,
                "git {command} failed: {}",
                redact(&report(stderr, stdout))
            ),
        }
    }
}

impl std::error::Error for GitNetworkFailure {}

/// git's text that means the failure was local; lines prefixed `remote:` never match.
const LOCAL_MARKERS: &[&str] = &[
    "terminal prompts disabled",
    "could not read username",
    "could not read password",
    // git's words for "not a work tree"; a `does not appear to be a git repository` is the
    // destination's answer.
    "not a git repository:",
    "not a git repository (or any",
    "index.lock",
    "is not a git command",
    "unable to create",
    "could not create directory",
    "unable to write",
    "unable to open",
    "could not open",
    "cannot open",
    "unable to unlink",
    "could not unlink",
    "unable to reset",
    "could not reset index",
    // Only a local ref/index update: `unable to update url base from redirection` is the transport
    // answering, never a local failure.
    "unable to update ref",
    "could not update ref",
];

/// git's text that means the remote refused the credentials or the access. A bare "permission
/// denied" counts only because the local write failures printing it are matched first.
const ACCESS_MARKERS: &[&str] = &[
    "authentication failed",
    "authentication required",
    "access denied",
    "permission denied",
    "invalid username or password",
    "invalid credentials",
    "returned error: 401",
    "returned error: 403",
    "http 401",
    "http 403",
    "denied to ",
    "not allowed to push",
    "not permitted to access",
    "not authorized to access",
    "not authorized to push",
];

/// git's text that means policy rejected the update, never access; settled first, since a protected
/// branch reads like a denial.
const POLICY_MARKERS: &[&str] = &[
    "protected branch",
    "branch is protected",
    "gh006",
    // Azure DevOps states its branch policy in wording an access marker would take.
    "pushes to this branch are not permitted",
    // Gerrit's own prohibition, in the same shape.
    "prohibited by",
];

/// git's text that means the update was rejected for another reason.
const REJECTED_MARKERS: &[&str] = &[
    "[rejected]",
    "[remote rejected]",
    "non-fast-forward",
    "fetch first",
    "failed to push some refs",
    "hook declined",
    "pre-receive hook",
    "update declined",
    "stale info",
];

/// git's text that means no answer came back.
const UNREACHABLE_MARKERS: &[&str] = &[
    "could not resolve host",
    "failed to connect",
    "couldn't connect to server",
    "connection refused",
    "connection timed out",
    "operation timed out",
    "connection reset",
    "remote end hung up",
    "network is unreachable",
    "no route to host",
    "name or service not known",
    "temporary failure in name resolution",
];

/// What git's report proves about the remote.
///
/// Local markers first, against lines not attributed to the server only. Then policy rejections,
/// then access refusals, then other update rejections, and only then reachability — an SSH refusal
/// prints both `Permission denied (publickey)` and `Could not read from remote repository`, so a
/// transport line must never turn a refusal into an unreachable remote.
fn classify(report: &str) -> GitFailureKind {
    let local_text = report
        .lines()
        .filter(|line| !line.trim_start().starts_with("remote:"))
        .collect::<Vec<_>>()
        .join("\n")
        .to_lowercase();
    let text = report.to_lowercase();
    let has =
        |haystack: &str, markers: &[&str]| markers.iter().any(|marker| haystack.contains(marker));
    if has(&local_text, LOCAL_MARKERS) {
        GitFailureKind::Local
    } else if has(&text, POLICY_MARKERS) {
        GitFailureKind::UpdateRejected
    } else if has(&text, ACCESS_MARKERS) {
        GitFailureKind::AccessRefused
    } else if has(&text, REJECTED_MARKERS) {
        GitFailureKind::UpdateRejected
    } else if has(&text, UNREACHABLE_MARKERS) {
        GitFailureKind::Unreachable
    } else {
        GitFailureKind::Unknown
    }
}

/// The userinfo of any URL git echoes: `https://user:token@host` becomes `https://***@host`.
///
/// A coloned userinfo may hold `/` (a password can carry one unencoded), so that form is matched
/// first and may cross a slash; without a colon, a `/` ends the authority and the `@` is part of a
/// path, never a credential.
fn redact(text: &str) -> String {
    static USERINFO: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?i)(https?|ssh|git|ftp)://(?:[^/\s@]*:[^\s@]*|[^/\s@]+)@")
            .expect("the credential pattern compiles")
    });
    USERINFO.replace_all(text, "${1}://***@").into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tooltip's line: the claim and the cause, never git's `hint:` lines.
    #[test]
    fn short_keeps_the_cause_line() {
        let failure = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "remote: Permission to o/r.git denied to someone.\n\
             fatal: unable to access 'https://github.com/o/r.git/': \
             The requested URL returned error: 403",
        );
        assert_eq!(
            failure.short(),
            "the remote refused access \u{2014} remote: Permission to o/r.git denied to someone."
        );

        // An SSH refusal names the method before git's generic summary.
        let ssh = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "git@github.com: Permission denied (publickey).\n\
             fatal: Could not read from remote repository.\n\n\
             Please make sure you have the correct access rights\n\
             and the repository exists.",
        );
        assert_eq!(
            ssh.short(),
            "the remote refused access \u{2014} git@github.com: Permission denied (publickey)."
        );

        // A rejected push names the ref and its reason before the hints.
        let rejected = GitFailure::new(
            GitStep::Push,
            Some("origin"),
            GitFailureKind::UpdateRejected,
            "To /tmp/remote.git\n\
             ! [rejected]        main -> main (non-fast-forward)\n\
             error: failed to push some refs to '/tmp/remote.git'\n\
             hint: Updates were rejected because the tip of your current branch is behind",
        );
        assert_eq!(
            rejected.short(),
            "the remote rejected the update \u{2014} \
             ! [rejected]        main -> main (non-fast-forward)"
        );

        // A long single line keeps both ends.
        let long = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::Unreachable,
            &format!(
                "fatal: unable to access '{}': The requested URL returned error: 403",
                "https://github.com/o/r/".repeat(12)
            ),
        );
        assert!(long.short().ends_with("error: 403"), "{}", long.short());
        assert!(
            long.short().len() < MAX_SHORT_REASON_BYTES + 80,
            "{}",
            long.short()
        );

        assert_eq!(
            GitFailure::new(GitStep::Push, None, GitFailureKind::Local, "").short(),
            "the failure was local"
        );
    }

    /// git's measurements change; folded out so one outage is one row.
    #[test]
    fn dedupe_key_folds_out_measurements() {
        let first = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::Unreachable,
            "fatal: unable to access 'https://x/': Failed to connect to x port 443 after 75002 ms: \
             Couldn't connect to server",
        );
        let second = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::Unreachable,
            "fatal: unable to access 'https://x/': Failed to connect to x port 443 after 75031 ms: \
             Couldn't connect to server",
        );
        assert_eq!(first.dedupe_key(), second.dedupe_key());

        let forbidden = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "fatal: unable to access 'https://x/': The requested URL returned error: 403",
        );
        let unauthorized = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "fatal: unable to access 'https://x/': The requested URL returned error: 401",
        );
        assert_ne!(forbidden.dedupe_key(), unauthorized.dedupe_key());

        // The step is part of the key: a probe must not swallow a later pull failing alike.
        let report = "fatal: unable to access 'https://x/': Could not resolve host: x";
        let probe = GitFailure::new(
            GitStep::Probe,
            Some("origin"),
            GitFailureKind::Unreachable,
            report,
        );
        let pull = GitFailure::new(
            GitStep::Pull,
            Some("origin"),
            GitFailureKind::Unreachable,
            report,
        );
        assert_ne!(probe.dedupe_key(), pull.dedupe_key());
    }

    /// Scrubbed once here, so every surface carries the same text.
    #[test]
    fn credentials_are_scrubbed_from_every_surface() {
        let failure = GitFailure::new(
            GitStep::Push,
            Some("origin"),
            GitFailureKind::AccessRefused,
            "fatal: unable to access 'https://oauth2:ghp_secret@github.com/o/r.git/': \
             The requested URL returned error: 403",
        );
        let message = failure.message();
        assert!(!message.contains("ghp_secret"), "{message}");
        assert!(!message.contains("oauth2"), "{message}");
        assert!(
            message.contains("https://***@github.com/o/r.git/"),
            "{message}"
        );

        // A password can carry an unencoded `/`, so the colon form crosses it.
        let slash = GitFailure::new(
            GitStep::Push,
            None,
            GitFailureKind::AccessRefused,
            "fatal: unable to access 'https://user:pa/ss@github.com/o/r.git/': error: 403",
        )
        .message();
        assert!(!slash.contains("pa/ss"), "{slash}");
        assert!(slash.contains("https://***@github.com/o/r.git/"), "{slash}");

        let path = redact("fatal: bad ref 'https://github.com/o/r@v1.git'");
        assert!(path.contains("o/r@v1.git"), "{path}");
    }

    /// Capped, keeping the tail: the cause is in the last lines.
    #[test]
    fn cap_keeps_the_tail_with_the_cause() {
        let noise = "remote: counting objects\n".repeat(200);
        let failure = GitFailure::new(
            GitStep::Push,
            None,
            GitFailureKind::UpdateRejected,
            &format!("{noise}fatal: the repository is protected"),
        );
        assert!(
            failure.message().len() < MAX_REASON_BYTES + 200,
            "the stored text is capped: {}",
            failure.message().len()
        );
        assert!(
            failure
                .message()
                .ends_with("fatal: the repository is protected"),
            "{}",
            failure.message()
        );
        assert!(
            failure.message().contains("bytes omitted"),
            "{}",
            failure.message()
        );
    }

    /// Classified without reading git's text: no spawn is local, a deadline is no answer, a silent
    /// exit states the exit.
    #[test]
    fn network_failures_are_classified_by_origin() {
        let spawn = GitNetworkFailure::Spawn {
            command: "push".to_string(),
            error: "No such file or directory (os error 2)".to_string(),
        }
        .into_failure(GitStep::Push, Some("origin"));
        assert_eq!(spawn.kind(), GitFailureKind::Local);
        assert!(spawn.message().contains("could not be started"));

        let timed_out = GitNetworkFailure::TimedOut {
            command: "push".to_string(),
            secs: 300,
        }
        .into_failure(GitStep::Push, None);
        assert_eq!(timed_out.kind(), GitFailureKind::Unreachable);
        assert!(timed_out.message().contains("within 300s"));
        let wait_failed = GitNetworkFailure::WaitFailed {
            command: "push".to_string(),
            error: "No child processes (os error 10)".to_string(),
        }
        .into_failure(GitStep::Push, Some("origin"));
        assert_eq!(wait_failed.kind(), GitFailureKind::Local);
        assert!(
            wait_failed.message().contains("could not be waited for"),
            "{}",
            wait_failed.message()
        );

        let silent = GitNetworkFailure::Exited {
            command: "push".to_string(),
            status: Some(128),
            stderr: String::new(),
            stdout: String::new(),
        }
        .into_failure(GitStep::Push, None);
        assert_eq!(silent.kind(), GitFailureKind::Unknown);
        assert!(silent.message().contains("exited with status 128"));
    }
}
