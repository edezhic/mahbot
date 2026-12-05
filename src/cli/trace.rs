//! `mahbot trace` — the product's own record, read by tail or byte range.
//!
//! Read the product's own record — the tail by lines, or a byte range — without loading the file
//! whole. The read tool refuses files over its size gate and this file is unbounded by design, so
//! the Assistant reads it here. The display masks model control tokens, as `mahbot debug` does; the
//! file itself stays verbatim.

use std::io::Write as _;

use crate::cli::Exit;
use crate::cli::grammar;
use crate::trace::Range;
use crate::util::{print_stderr, print_stdout};

/// What `--tail` reads when neither it nor `--offset` is given: a screenful and a little more, so
/// a start line and the block after it usually arrive together.
const DEFAULT_TAIL_LINES: usize = 100;

/// What `--length` reads when the caller names an offset and no length: one chunk of a file that is
/// unbounded, which is a screenful many times over.
const DEFAULT_LENGTH_BYTES: u64 = 65536;

/// What `-h` prints: the whole surface of this command. The ceiling is the read's own constant, so
/// the help cannot drift from the rule it describes.
fn usage() -> String {
    let mib = crate::trace::read::MAX_READ_MIB;
    format!(
        "\
mahbot trace — the product's own record, read by tail or byte range

Usage:
  mahbot trace [--tail <lines>]
  mahbot trace --offset <bytes> [--length <bytes>]

Flags:
  --tail <lines>     The last <lines> lines of the record (default 100)
  --offset <bytes>   A byte range starting at <bytes>
  --length <bytes>   How many bytes from the offset (default 65536)
  -h, --help         Print this help and exit

The record is <storage root>/trace.log: how the service started, what panicked, what faulted and
what it wrote to its own standard output and error. It is append-only and never rotated, so a read
names the part it wants rather than taking the file whole: a tail is the last {mib} MiB of it, and a
byte range is at most {mib} MiB. A flag's value is the token right after it, taken verbatim."
    )
}

/// What the caller asked for, once the words are read.
enum Asked {
    /// `-h`/`--help`.
    Help,
    /// Which part of the file to read.
    Read(Range),
}

/// `mahbot trace` — the process exit code. The words are judged before anything is opened, so a
/// mistyped flag never touches the record.
#[must_use]
pub fn run(args: &[String]) -> i32 {
    let range = match parse(args) {
        Ok(Asked::Help) => {
            print_stdout(&usage());
            return Exit::Ok.code();
        }
        Ok(Asked::Read(range)) => range,
        Err(reason) => return refuse(&reason),
    };
    let Some(root) = crate::config::storage_root() else {
        print_stderr("mahbot trace: the storage root cannot be resolved");
        return Exit::Failed.code();
    };
    let path = crate::trace::path(&root);
    if !path.exists() {
        print_stderr(&format!(
            "mahbot trace: no trace.log yet at {}",
            path.display()
        ));
        return Exit::Failed.code();
    }
    let read = match range {
        Range::Tail(lines) => crate::trace::read::tail(&path, lines),
        Range::Bytes { offset, length } => crate::trace::read::bytes(&path, offset, length),
    };
    match read {
        Ok(bytes) => {
            // The file stays verbatim; the display masks model control tokens, as `mahbot debug`
            // does. Captured provider and library output is exactly the text that can carry one,
            // and this text lands in the caller's own context.
            let text = String::from_utf8_lossy(&bytes);
            let masked = crate::util::control_token::neutralize(&text);
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(masked.as_bytes());
            let _ = out.flush();
            Exit::Ok.code()
        }
        // The read owns the ceiling on a byte range; a range it refuses as invalid is the
        // caller's mistake, so it is answered as one rather than as a failed read.
        Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => refuse(&e.to_string()),
        Err(e) => {
            print_stderr(&format!("mahbot trace: {e}"));
            Exit::Failed.code()
        }
    }
}

/// Read this command's flag tail — the tokens after `trace`. The grammar is
/// [`crate::cli::grammar`]'s and a value is read VERBATIM: the very next token, whatever it looks
/// like. Only what is this command's own is refused here, and a refusal names the flag, never the
/// value.
fn parse(args: &[String]) -> Result<Asked, String> {
    let mut tail: Option<usize> = None;
    let mut offset: Option<u64> = None;
    let mut length: Option<u64> = None;
    let mut rest = args.iter();
    while let Some(token) = rest.next() {
        let (name, inline) = match grammar::read_token(token)? {
            grammar::Token::Help => return Ok(Asked::Help),
            grammar::Token::Flag { name, inline } => (name, inline),
        };
        let given = match name {
            "tail" => tail.is_some(),
            "offset" => offset.is_some(),
            "length" => length.is_some(),
            // A mistyped flag is refused as unknown before its value is even looked at, so
            // `--bogus` and `--bogus=x` say the same thing.
            _ => return Err(grammar::unknown_flag(name, "trace")),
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
            "tail" => tail = Some(number(name, "lines", &value)?),
            "offset" => offset = Some(number(name, "bytes", &value)?),
            _ => length = Some(number(name, "bytes", &value)?),
        }
    }
    match (offset, tail) {
        (Some(_), Some(_)) => Err(
            "flags '--offset' and '--tail' cannot be given together: read a byte range or a tail, \
             not both"
                .to_string(),
        ),
        (None, _) if length.is_some() => {
            Err("flag '--length' needs '--offset': a byte range starts at an offset".to_string())
        }
        (Some(offset), None) => Ok(Asked::Read(Range::Bytes {
            offset,
            length: length.unwrap_or(DEFAULT_LENGTH_BYTES),
        })),
        (None, tail) => Ok(Asked::Read(Range::Tail(tail.unwrap_or(DEFAULT_TAIL_LINES)))),
    }
}

/// One flag's value as a whole number of `unit`. `Err` names the flag and what it counts, never
/// the value the caller wrote.
fn number<T: std::str::FromStr>(name: &str, unit: &str, value: &str) -> Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| grammar::bad_number(name, unit))
}

/// Refuse what was asked for as the caller's own mistake: the words cannot mean it.
fn refuse(reason: &str) -> i32 {
    print_stderr(&format!("mahbot trace: {reason}"));
    print_stderr("run 'mahbot trace -h' for usage.");
    Exit::Usage.code()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flag tail as the caller would have typed it, one word per argument.
    fn words(line: &str) -> Vec<String> {
        line.split(' ').map(str::to_string).collect()
    }

    #[test]
    fn a_bare_command_reads_the_default_tail() {
        assert!(
            matches!(parse(&[]), Ok(Asked::Read(Range::Tail(DEFAULT_TAIL_LINES)))),
            "a bare 'mahbot trace' must read the last {DEFAULT_TAIL_LINES} lines"
        );
        assert!(
            matches!(parse(&words("--tail=5")), Ok(Asked::Read(Range::Tail(5)))),
            "an inline value is the flag's value, as in every other flag tail"
        );
    }

    #[test]
    fn an_offset_alone_reads_one_default_length() {
        assert!(
            matches!(
                parse(&words("--offset 4096")),
                Ok(Asked::Read(Range::Bytes {
                    offset: 4096,
                    length: DEFAULT_LENGTH_BYTES
                }))
            ),
            "a byte range starts at the offset and runs for the default length"
        );
        assert!(
            matches!(
                parse(&words("--offset 4096 --length 10")),
                Ok(Asked::Read(Range::Bytes {
                    offset: 4096,
                    length: 10
                }))
            ),
            "a named length is the range's length"
        );
    }

    #[test]
    fn the_help_states_the_reads_own_ceiling() {
        let mib = crate::trace::read::MAX_READ_MIB;
        let text = usage();
        assert!(
            text.contains(&format!("a tail is the last {mib} MiB")),
            "{text}"
        );
        assert!(text.contains(&format!("at most {mib} MiB")), "{text}");
    }

    #[test]
    fn a_length_is_taken_as_given_and_the_read_owns_its_ceiling() {
        assert!(
            matches!(
                parse(&words("--offset 0 --length 99999999999")),
                Ok(Asked::Read(Range::Bytes {
                    length: 99_999_999_999,
                    ..
                }))
            ),
            "the ceiling is the read's rule, not the grammar's"
        );
    }

    #[test]
    fn a_length_without_an_offset_and_an_offset_with_a_tail_are_refused() {
        let Err(reason) = parse(&words("--length 10")) else {
            panic!("'--length' alone must be refused: a byte range starts at an offset");
        };
        assert!(
            reason.contains("'--length'") && reason.contains("'--offset'"),
            "the refusal must name both flags, got: {reason}"
        );
        let Err(reason) = parse(&words("--tail 3 --offset 0")) else {
            panic!("'--tail' with '--offset' must be refused: they name two different reads");
        };
        assert!(
            reason.contains("'--tail'") && reason.contains("'--offset'"),
            "the refusal must name both flags, got: {reason}"
        );
    }

    #[test]
    fn a_bad_number_names_the_flag_and_never_the_value() {
        for (line, flag) in [("--tail two-hundred", "tail"), ("--offset 1x", "offset")] {
            let Err(reason) = parse(&words(line)) else {
                panic!("'{line}' must be refused: a number that is not one");
            };
            assert!(
                reason.contains(&format!("'--{flag}'")),
                "the refusal must name '--{flag}', got: {reason}"
            );
            assert!(
                !reason.contains(line.split(' ').nth(1).expect("a value")),
                "the refusal must not echo the value, got: {reason}"
            );
        }
    }

    #[test]
    fn a_stray_word_is_refused_without_being_echoed() {
        let Err(reason) = parse(&words("100")) else {
            panic!("a word where a flag was expected must be refused");
        };
        assert!(
            !reason.contains("100"),
            "a value mistyped as a positional must not travel back out, got: {reason}"
        );
        assert!(
            matches!(parse(&words("-h")), Ok(Asked::Help)),
            "'-h' must ask for help"
        );
    }

    #[test]
    fn run_answers_help_and_refusals_with_their_exit_classes() {
        assert_eq!(run(&words("-h")), Exit::Ok.code());
        assert_eq!(run(&words("--bogus")), Exit::Usage.code());
        assert_eq!(run(&words("--bogus=x")), Exit::Usage.code());
        assert_eq!(run(&words("--tail")), Exit::Usage.code());
    }
}
