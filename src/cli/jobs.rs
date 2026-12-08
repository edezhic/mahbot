//! `mahbot jobs` — a dispatched job's state and answer, read from its record.
//!
//! A command line only front end: no tool of any agent's stands behind it, so it is an entry point
//! beside `mahbot trace` and `mahbot debug` rather than a [`crate::cli::FAMILIES`] family. What it
//! reads is the record a dispatch's acknowledgement printed an id for — one row of the `jobs` table
//! in the core store, kept [`crate::jobs::RECORD_RETENTION_HOURS`] and then purged — and it reads it
//! the way `mahbot debug` does ([`crate::db::debug::query_core`]): through the running instance's
//! diagnostic channel while it holds the store, and by a direct read-only open when the product is
//! stopped. So a state is answered either way, and nothing here is a second writer or a second copy
//! of any rule.
//!
//! The record carries the state, the answer and the reason, and nothing about whom the work was
//! addressed to — a deliberate decision, so neither this command nor its help claims one.

use std::path::Path;
use std::time::{Duration, Instant};

use crate::cli::Exit;
use crate::cli::grammar;
use crate::db::debug::Ending;
use crate::db::read_limit::Budget;
use crate::outcome::Outcome;
use crate::util::lock::InstanceLockState;
use crate::util::{print_stderr, print_stdout};

/// How long a wait pauses between polls while an instance holds the store: a running product
/// settles a record within the turn that answers it, so a second is the finest grain worth asking
/// at — and a poll is a query against the product's single writing connection, which a quarter
/// second of polling would ask a third of a million times a day.
const POLL_HELD: Duration = Duration::from_secs(1);

/// How long a wait pauses between polls while nothing holds the store: a stopped product cannot
/// settle a record at all, so polling it faster would only read the same row again.
const POLL_FREE: Duration = Duration::from_secs(2);

/// The longest id either kind of record carries — a 10-character NanoID and a chain's 16 hex
/// characters both sit well inside it.
const MAX_ID_BYTES: usize = 64;

/// This command's exit-code convention — its own, not the shared family convention every other
/// `mahbot <family>` uses — stated once, so the family's help and the operation's cannot drift.
const EXIT_CODES: &str = "\
Exit codes (this command's own, not the shared family convention):
  0  the state was read — running and unknown included; under --wait, the job finished with an
     answer
  1  under --wait: it finished any other way, its record is gone, or the bound expired with it
     still running
  2  the store could not be read, or the storage root could not be resolved — a wait retries a
     read that fails while an instance holds the store, and ends here when nothing does
  3  this command rejected the call";

/// What `mahbot jobs -h` prints: the family's whole surface. The retention the help names is the
/// constant the purge runs on, so the two cannot drift.
fn usage() -> String {
    let hours = crate::jobs::RECORD_RETENTION_HOURS;
    format!(
        "\
mahbot jobs — a dispatched job's state and answer, read from its record

Usage:
  mahbot jobs status --id <id> [--wait] [--timeout <secs>]
  mahbot jobs reference

Flags:
  -h, --help         Print this help and exit

This is a command line only front end: no tool of any agent's stands behind it, and nothing here is
carried into a running instance as an operation. What it reads is the record a dispatch's
acknowledgement printed an id for — one row of the jobs table in the core store, kept {hours} hours
and then purged — and it reads it the way 'mahbot debug' does: through the running instance's
diagnostic channel while it holds the store, and by a direct read-only open when the product is
stopped. 'status' answers either way.

{EXIT_CODES}

'mahbot jobs reference' has the whole surface: every flag, every state, and what the answer is."
    )
}

/// What `mahbot jobs status -h` prints.
fn status_usage() -> String {
    let hours = crate::jobs::RECORD_RETENTION_HOURS;
    format!(
        "\
mahbot jobs status — one dispatched job's state, and its answer once it has one

Usage:
  mahbot jobs status --id <id>
  mahbot jobs status --id <id> --wait [--timeout <secs>]

Flags:
  --id <id>          The id a dispatch printed — required, and the only way to name the record
  --wait             Keep polling until the job settles
  --timeout <secs>   Bound the whole wait, in whole seconds; needs --wait, and a bound too large
                     for the clock to hold is no bound at all
  -h, --help         Print this help and exit

The states it reports are five: running, finished with an answer, finished without an answer,
stopped and failed. A record that settles as done with no answer reads as finished without one,
because a round can settle as done after it died before producing an answer; a token this command
does not know reads as failed. An id no record is kept under is unknown.

--wait has NO timeout by default. Its de-facto bound is the record's own {hours}-hour retention: the
record is purged then and the wait reports it gone. A shell's own timeout applies when it is run
from one. With --timeout the wait ends at the bound and reports the job still running.

The record is read whether or not the product is running. It answers for any record it finds and
makes no claim about who created it — the record does not carry the addressee. A chain's id names
the chain rather than one run of it, so polling it reports the most recent run.

A wait retries a read that fails while an instance holds the store, so a graceful restart or a
self-update is ridden out; a read that fails with nothing holding the store ends it as exit 2. The
answer is prose, word for word: no truncation, no quoting, and no machine format beyond the exit
code.

{EXIT_CODES}"
    )
}

/// What the caller asked for, once the words are read.
enum Asked {
    /// `mahbot jobs -h`.
    Help,
    /// `mahbot jobs status -h`.
    StatusHelp,
    /// `mahbot jobs status …`.
    Status(StatusAsk),
    /// `mahbot jobs reference`.
    Reference,
}

/// One `mahbot jobs status` call.
struct StatusAsk {
    /// The record's id, already checked against the shape a record's key has.
    id: String,
    /// Whether to poll until the job settles.
    wait: bool,
    /// The whole wait's bound in seconds; `None` waits as long as the record exists.
    timeout: Option<u64>,
}

/// `mahbot jobs` — the process exit code. The words are judged before the storage root is resolved,
/// so a mistyped flag never opens anything.
#[must_use]
pub async fn run(args: &[String]) -> i32 {
    let asked = match parse(args) {
        Ok(asked) => asked,
        Err(reason) => {
            print_stderr(&format!("mahbot jobs: {reason}"));
            print_stderr("run 'mahbot jobs -h' for usage.");
            return Exit::Usage.code();
        }
    };
    match asked {
        Asked::Help => {
            print_stdout(&usage());
            Exit::Ok.code()
        }
        Asked::StatusHelp => {
            print_stdout(&status_usage());
            Exit::Ok.code()
        }
        // The shipped text verbatim: stdout carries its bytes without the one trailing line break
        // `print_stdout` puts back.
        Asked::Reference => {
            let text = crate::prompt::load_prompt("jobs_reference.md");
            print_stdout(crate::cli::printed_line(&text));
            Exit::Ok.code()
        }
        Asked::Status(ask) => status(&ask).await,
    }
}

/// Read this command's words — the tokens after `jobs`. The grammar is [`crate::cli::grammar`]'s
/// and a value is read VERBATIM: the very next token, whatever it looks like. Only what is this
/// command's own is refused here, and a refusal names the flag, never the value.
fn parse(args: &[String]) -> Result<Asked, String> {
    let Some(word) = args.first() else {
        return Err("no operation was given: name 'status' or 'reference'".to_string());
    };
    if grammar::is_help(word) {
        return Ok(Asked::Help);
    }
    match word.as_str() {
        "status" => parse_status(&args[1..]),
        // `reference` takes no words of its own: the shipped text is the whole of it.
        "reference" => match args.get(1) {
            None => Ok(Asked::Reference),
            Some(_) => Err("'reference' takes no arguments".to_string()),
        },
        // An operation word is a command word, not a value: naming it back is what lets the caller
        // see the mistyping.
        other => Err(format!("unknown operation '{other}'")),
    }
}

/// [`parse`] for the `status` operation.
fn parse_status(tail: &[String]) -> Result<Asked, String> {
    let mut id: Option<String> = None;
    let mut wait = false;
    let mut timeout: Option<u64> = None;
    let mut rest = tail.iter();
    while let Some(token) = rest.next() {
        let (name, inline) = match grammar::read_token(token)? {
            grammar::Token::Help => return Ok(Asked::StatusHelp),
            grammar::Token::Flag { name, inline } => (name, inline),
        };
        // `--wait` is a switch: it carries no value, so `--wait=x` is refused rather than reading
        // the next token as one.
        if name == "wait" {
            if inline.is_some() {
                return Err("flag '--wait' takes no value".to_string());
            }
            if wait {
                return Err(grammar::repeated_flag(name));
            }
            wait = true;
            continue;
        }
        let given = match name {
            "id" => id.is_some(),
            "timeout" => timeout.is_some(),
            // A mistyped flag is refused as unknown before its value is even looked at, so
            // `--bogus` and `--bogus=x` say the same thing.
            _ => return Err(grammar::unknown_flag(name, "jobs status")),
        };
        let value = match inline {
            Some(value) => value.to_string(),
            None => rest
                .next()
                .cloned()
                .ok_or_else(|| grammar::flag_value_missing(name))?,
        };
        if given {
            return Err(grammar::repeated_flag(name));
        }
        match name {
            "id" => id = Some(checked_id(&value)?),
            _ => {
                timeout = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| grammar::bad_number(name, "seconds"))?,
                );
            }
        }
    }
    let Some(id) = id else {
        return Err("flag '--id' is required: 'mahbot jobs status --id <id>'".to_string());
    };
    if timeout.is_some() && !wait {
        return Err(
            "flag '--timeout' needs '--wait': a single read has no wait to bound".to_string(),
        );
    }
    Ok(Asked::Status(StatusAsk { id, wait, timeout }))
}

/// The id as the record's key, checked before it reaches a statement: 1 to [`MAX_ID_BYTES`] bytes,
/// every one of them `[A-Za-z0-9_-]` — the alphabet of [`crate::generate_id`]'s 10-character NanoID
/// and of a chain's 16-hex id.
///
/// The id is INLINED into the statement rather than bound because both read routes (the instance's
/// diagnostic channel and the direct read-only open) then run the identical statement, which is
/// what keeps them one read path; this check is what makes that safe. A refusal names the flag,
/// never the value.
fn checked_id(value: &str) -> Result<String, String> {
    let shaped = (1..=MAX_ID_BYTES).contains(&value.len())
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !shaped {
        return Err(
            "flag '--id' needs the id a dispatch printed: 1 to 64 characters of letters, digits, \
             '_' or '-'"
                .to_string(),
        );
    }
    Ok(value.to_string())
}

/// `mahbot jobs status`, one read or a wait.
async fn status(ask: &StatusAsk) -> i32 {
    let Some(root) = crate::config::storage_root() else {
        print_stderr("mahbot jobs: the storage root cannot be resolved");
        return Exit::Environment.code();
    };
    if !ask.wait {
        // One read, so the read limit's process-ending half stays armed: a wedged statement is cut
        // and reported the way `mahbot debug` cuts one, instead of hanging the command.
        return match read_state(&root, &ask.id, Ending::Watchdog).await {
            Ok(report) => {
                print_stdout(&report.one_shot(&ask.id));
                Exit::Ok.code()
            }
            Err(e) => unreadable(&e),
        };
    }
    wait(&root, ask).await
}

/// The store could not be read: this command's exit 2, with the reason on stderr — never the raw
/// low-level error on its own, so a machine with no store reads as a store that could not be read.
fn unreadable(e: &anyhow::Error) -> i32 {
    print_stderr(&format!("mahbot jobs: the store could not be read: {e:#}"));
    Exit::Environment.code()
}

/// Poll the record until it settles, the bound expires, or nothing can be read at all.
///
/// Each attempt is its own read with its own [`Budget`]: the read limit bounds ONE read, and a wait
/// is a sequence of independent reads whose whole purpose is the wait, so the command-wide budget
/// rule ([`crate::db::read_limit`]'s module docs) is deliberately not applied across polls — and
/// neither route arms the process-ending half ([`Ending::Cooperative`]), because a caller that
/// polls for as long as the record exists must not be killed by the budget of one of its polls.
/// Nothing is held between them either — no lock, no flight guard — so a waiting caller never
/// stands in the way of a graceful restart or a self-update.
async fn wait(root: &Path, ask: &StatusAsk) -> i32 {
    // `checked_add`: a bound beyond what an instant can hold is no bound at all, rather than the
    // panic an unchecked addition would raise on the caller's own input.
    let deadline = ask
        .timeout
        .and_then(|secs| Instant::now().checked_add(Duration::from_secs(secs)));
    // Whether a failed read has been reported already: a wait that outlives a self-update must not
    // repeat it every poll, and a wait that never recovers must not be silent.
    let mut warned = false;
    loop {
        let attempt = read_state(root, &ask.id, Ending::Cooperative).await;
        if let Ok(report) = &attempt
            && report.state != State::Running
        {
            print_stdout(&report.waited(&ask.id));
            return if report.state == State::FinishedWithAnswer {
                Exit::Ok.code()
            } else {
                Exit::Failed.code()
            };
        }
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return match attempt {
                Ok(report) => {
                    print_stdout(&report.waited(&ask.id));
                    Exit::Failed.code()
                }
                Err(e) => unreadable(&e),
            };
        }
        // One probe per round decides both what a failed read means and how long to wait next: an
        // instance may be restarting (a graceful drain or a self-update), and a read that failed
        // under it is retried; a read that failed with nothing holding the store has no restart
        // coming, so the store itself is unreadable and the wait ends as exit 2.
        let held = matches!(
            crate::util::lock::instance_lock_state_settled(root),
            InstanceLockState::Held
        );
        if let Err(e) = &attempt {
            if !held {
                return unreadable(e);
            }
            if !warned {
                print_stderr(&format!(
                    "mahbot jobs: the store could not be read yet ({e:#}) — an instance holds it, \
                     so the wait continues"
                ));
                warned = true;
            }
        }
        tokio::time::sleep(if held { POLL_HELD } else { POLL_FREE }).await;
    }
}

/// One attempt: the record as the store holds it right now.
struct Report {
    state: State,
    reason: Option<String>,
    answer: Option<String>,
    created_at: String,
    updated_at: String,
}

impl Report {
    /// The record one attempt read, or the absent record when the id names no row.
    fn from_row(row: Option<&[String]>) -> Self {
        let cell = |idx: usize| row.and_then(|cells| cells.get(idx)).map(String::as_str);
        // NULL arrives as an empty cell — [`crate::db::format_cell`] prints it that way — so an
        // empty cell is "no value" here too, and an empty answer is exactly a record with none.
        let filled = |idx: usize| {
            cell(idx)
                .filter(|text| !text.is_empty())
                .map(str::to_string)
        };
        Self {
            state: state(cell(0), cell(2)),
            reason: filled(1),
            answer: filled(2),
            created_at: cell(3).unwrap_or_default().to_string(),
            updated_at: cell(4).unwrap_or_default().to_string(),
        }
    }

    /// What one read reports: the state as it stands, with the answer a settled record kept.
    fn one_shot(&self, id: &str) -> String {
        let line = match self.state {
            State::Unknown => format!("Job {id}: unknown — no record is kept under that id."),
            State::Running => format!("Job {id}: running — created {}.", self.created_at),
            State::FinishedWithAnswer => format!(
                "Job {id}: finished with an answer — created {}, settled {}.\n\n{}",
                self.created_at,
                self.updated_at,
                self.answer.as_deref().unwrap_or_default()
            ),
            State::FinishedWithoutAnswer => format!(
                "Job {id}: finished without an answer — created {}, settled {}.",
                self.created_at, self.updated_at
            ),
            State::Stopped => format!(
                "Job {id}: stopped — created {}, settled {}.",
                self.created_at, self.updated_at
            ),
            State::Failed => format!(
                "Job {id}: failed — created {}, settled {}.",
                self.created_at, self.updated_at
            ),
        };
        self.with_reason(line)
    }

    /// What a wait that ended reports: the settling word, the absent record, or the bound.
    fn waited(&self, id: &str) -> String {
        let line = match self.state {
            State::Unknown => {
                format!("Job {id} is gone — no record is kept under that id.")
            }
            State::Running => format!("Job {id} is still running — the wait ended at its bound."),
            State::FinishedWithAnswer => format!(
                "Job {id} finished with an answer.\n\n{}",
                self.answer.as_deref().unwrap_or_default()
            ),
            State::FinishedWithoutAnswer => format!("Job {id} finished without an answer."),
            State::Stopped => format!("Job {id} stopped."),
            State::Failed => format!("Job {id} failed."),
        };
        self.with_reason(line)
    }

    /// The reason a stop or a failure left, on its own line under the one it explains.
    fn with_reason(&self, line: String) -> String {
        match (self.state, self.reason.as_deref()) {
            (State::Stopped | State::Failed, Some(reason)) => format!("{line}\nReason: {reason}"),
            _ => line,
        }
    }
}

/// What a record says the job is doing — the five states this command reports, plus the absent row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Running,
    FinishedWithAnswer,
    FinishedWithoutAnswer,
    Stopped,
    Failed,
    Unknown,
}

/// The state a record holds, from its `status` and whether it kept an `answer` — the status
/// vocabulary is [`Outcome`]'s, never re-spelled here. `Done` and `Empty` both mean "finished"; the
/// answer is what separates one that has something to report from one that has not, because a round
/// can settle as `done` after it died before producing an answer. A token this build does not know
/// reads as `failed`: the record moved in a way this command cannot describe, which is never a
/// success.
fn state(status: Option<&str>, answer: Option<&str>) -> State {
    let Some(status) = status else {
        return State::Unknown;
    };
    let answered = answer.is_some_and(|answer| !answer.is_empty());
    match Outcome::parse(status) {
        // `Deferred` has not finished — a later pass retries it — so a reader is told it runs.
        Some(Outcome::Running | Outcome::Deferred) => State::Running,
        Some(Outcome::Done | Outcome::Empty) if answered => State::FinishedWithAnswer,
        // `Superseded`: another writer did the work, so this record is over with nothing to report.
        Some(Outcome::Done | Outcome::Empty | Outcome::Superseded) => State::FinishedWithoutAnswer,
        Some(Outcome::Stopped) => State::Stopped,
        Some(Outcome::Failed) | None => State::Failed,
    }
}

/// Read the record `id` names, over the same read path `mahbot debug` uses. `ending` is the
/// caller's: a single read is ended by the watchdog, a poll is not.
async fn read_state(root: &Path, id: &str, ending: Ending) -> anyhow::Result<Report> {
    let sql = format!(
        "SELECT status, reason, answer, created_at, updated_at FROM jobs WHERE id = '{id}' LIMIT 1"
    );
    let budget = Budget::start();
    let rows = crate::db::debug::query_core(root, &sql, &budget, ending).await?;
    Ok(Report::from_row(rows.first().map(Vec::as_slice)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flag tail as the caller would have typed it, one word per argument.
    fn words(line: &str) -> Vec<String> {
        line.split(' ').map(str::to_string).collect()
    }

    #[test]
    fn the_id_is_required_and_its_shape_is_checked_before_a_statement_sees_it() {
        assert!(
            matches!(parse(&words("status")), Err(ref reason) if reason.contains("--id")),
            "a status call with no id cannot name a record"
        );
        for malformed in [
            "status --id bad/id",
            "status --id 1.5",
            "status --id 'quoted'",
            "status --id",
        ] {
            assert!(
                matches!(parse(&words(malformed)), Err(ref reason) if reason.contains("--id")),
                "'{malformed}' must be refused, naming the flag"
            );
        }
        assert!(
            matches!(parse(&words("status --id A1_b-c9")), Ok(Asked::Status(_))),
            "letters, digits, '_' and '-' are the whole alphabet an id uses"
        );
        let long = format!("status --id {}", "a".repeat(MAX_ID_BYTES + 1));
        assert!(
            matches!(parse(&words(&long)), Err(ref reason) if reason.contains("--id")),
            "an id past {MAX_ID_BYTES} bytes names no record"
        );
    }

    #[test]
    fn a_timeout_needs_a_wait_to_bound() {
        assert!(
            matches!(parse(&words("status --id abc --timeout 30")), Err(ref reason) if reason.contains("--timeout")),
            "a single read has no wait to bound"
        );
        assert!(
            matches!(
                parse(&words("status --id abc --wait --timeout 30")),
                Ok(Asked::Status(StatusAsk {
                    timeout: Some(30),
                    wait: true,
                    ..
                }))
            ),
            "a bounded wait takes whole seconds"
        );
        assert!(
            matches!(
                parse(&words("status --id abc --wait")),
                Ok(Asked::Status(StatusAsk {
                    timeout: None,
                    wait: true,
                    ..
                }))
            ),
            "an unbounded wait is the default"
        );
    }

    #[test]
    fn a_help_where_a_flag_may_stand_asks_for_help() {
        assert!(matches!(parse(&words("-h")), Ok(Asked::Help)));
        assert!(matches!(parse(&words("status -h")), Ok(Asked::StatusHelp)));
        assert!(matches!(
            parse(&words("status --id abc --wait -h")),
            Ok(Asked::StatusHelp)
        ));
        assert!(
            !matches!(parse(&words("status --id -h")), Ok(Asked::StatusHelp)),
            "a help token where a VALUE stands is that value, taken verbatim"
        );
        assert!(
            matches!(parse(&words("bogus")), Err(ref reason) if reason.contains("bogus")),
            "an operation word is named back"
        );
    }

    /// One row's `status` and `answer` as the store holds them, and the state they mean.
    struct Case {
        name: &'static str,
        status: Option<&'static str>,
        answer: Option<&'static str>,
        expected: State,
    }

    #[test]
    fn the_state_is_derived_from_the_status_and_the_answer_together() {
        let cases = [
            Case {
                name: "a launched record is running",
                status: Some("launched"),
                answer: None,
                expected: State::Running,
            },
            Case {
                name: "done with an answer",
                status: Some("done"),
                answer: Some("the report"),
                expected: State::FinishedWithAnswer,
            },
            Case {
                name: "done_no_answer with an answer",
                status: Some("done_no_answer"),
                answer: Some("the report"),
                expected: State::FinishedWithAnswer,
            },
            Case {
                name: "done with none",
                status: Some("done"),
                answer: None,
                expected: State::FinishedWithoutAnswer,
            },
            Case {
                name: "done with a blank answer",
                status: Some("done"),
                answer: Some(""),
                expected: State::FinishedWithoutAnswer,
            },
            Case {
                name: "stopped",
                status: Some("stopped"),
                answer: None,
                expected: State::Stopped,
            },
            Case {
                name: "failed",
                status: Some("failed"),
                answer: None,
                expected: State::Failed,
            },
            Case {
                name: "deferred has not finished — a later pass retries it",
                status: Some("deferred"),
                answer: None,
                expected: State::Running,
            },
            Case {
                name: "superseded is over with nothing to report",
                status: Some("superseded"),
                answer: None,
                expected: State::FinishedWithoutAnswer,
            },
            Case {
                name: "a token no record holds",
                status: Some("some_future_ending"),
                answer: None,
                expected: State::Failed,
            },
            Case {
                name: "no record at all",
                status: None,
                answer: None,
                expected: State::Unknown,
            },
        ];
        for case in cases {
            assert_eq!(
                state(case.status, case.answer),
                case.expected,
                "{}",
                case.name
            );
        }
    }

    #[test]
    fn a_settled_answer_is_printed_whole_after_a_blank_line() {
        let report = Report {
            state: State::FinishedWithAnswer,
            reason: None,
            answer: Some("first line\nsecond line".to_string()),
            created_at: "2026-12-08T20:51:13+03:00".to_string(),
            updated_at: "2026-12-08T20:52:01+03:00".to_string(),
        };
        assert_eq!(
            report.one_shot("abc"),
            "Job abc: finished with an answer — created 2026-12-08T20:51:13+03:00, settled 2026-12-08T20:52:01+03:00.\n\nfirst line\nsecond line"
        );
        assert_eq!(
            report.waited("abc"),
            "Job abc finished with an answer.\n\nfirst line\nsecond line"
        );
    }

    #[test]
    fn a_reason_follows_the_stop_or_failure_it_explains() {
        let stopped = Report {
            state: State::Stopped,
            reason: Some("the product stopped before this handover's answer was delivered".into()),
            answer: None,
            created_at: "2026-12-08T20:51:13+03:00".to_string(),
            updated_at: "2026-12-08T20:52:01+03:00".to_string(),
        };
        assert!(
            stopped.one_shot("abc").ends_with(
                "\nReason: the product stopped before this handover's answer was delivered"
            ),
            "got: {}",
            stopped.one_shot("abc")
        );
        assert!(stopped.waited("abc").ends_with(
            "\nReason: the product stopped before this handover's answer was delivered"
        ));
        let running = Report {
            state: State::Running,
            reason: None,
            answer: None,
            created_at: "2026-12-08T20:51:13+03:00".to_string(),
            updated_at: String::new(),
        };
        assert_eq!(
            running.one_shot("abc"),
            "Job abc: running — created 2026-12-08T20:51:13+03:00."
        );
    }

    #[test]
    fn an_absent_record_is_reported_as_unknown_rather_than_as_an_error() {
        let report = Report::from_row(None);
        assert_eq!(report.state, State::Unknown);
        assert_eq!(
            report.one_shot("abc"),
            "Job abc: unknown — no record is kept under that id."
        );
        assert_eq!(
            report.waited("abc"),
            "Job abc is gone — no record is kept under that id."
        );
    }

    #[test]
    fn a_row_is_read_by_its_columns_and_a_null_cell_is_no_value() {
        let row = vec![
            "done".to_string(),
            String::new(),
            "the report".to_string(),
            "2026-12-08T20:51:13+03:00".to_string(),
            "2026-12-08T20:52:01+03:00".to_string(),
        ];
        let report = Report::from_row(Some(row.as_slice()));
        assert_eq!(report.state, State::FinishedWithAnswer);
        assert_eq!(report.reason, None, "a NULL reason is no reason");
        assert_eq!(report.answer.as_deref(), Some("the report"));
    }
}
