//! What became of one piece of work handed to an agent — the one vocabulary, shared by every record
//! that answers that question.
//!
//! The stored tokens are the ones `jobs.status` and `agents.status` already carry (`launched`,
//! `done`, `done_no_answer`, `failed`), so the four that predate this module need no conversion. It
//! is not a payload: what the work produced lives beside it, and `agents.outcome` is such a
//! payload, not a second vocabulary.
//!
//! These seven variants are all the product distinguishes; a finer one goes in the payload.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// Accepted and not finished — the stored token `launched`.
    Running,
    /// Finished and produced its answer.
    Done,
    /// Finished with nothing to report; not a failure.
    Empty,
    /// A deliberate stop cut it short — a freeze, a cancel, a drain, a shutdown; nothing went
    /// wrong, so it must never read as a failure.
    Stopped,
    /// It did not run, and a later pass retries it.
    Deferred,
    /// Another writer already did it.
    Superseded,
    /// Something went wrong.
    Failed,
}

impl Outcome {
    /// The stored token `jobs.status` and `agents.status` hold: `Running` is `launched`.
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "launched",
            Self::Done => "done",
            Self::Empty => "done_no_answer",
            Self::Stopped => "stopped",
            Self::Deferred => "deferred",
            Self::Superseded => "superseded",
            Self::Failed => "failed",
        }
    }

    /// The outcome a stored token names, or `None` for a value this build does not know: the caller
    /// decides what that means.
    #[must_use]
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw {
            "launched" => Some(Self::Running),
            "done" => Some(Self::Done),
            "done_no_answer" => Some(Self::Empty),
            "stopped" => Some(Self::Stopped),
            "deferred" => Some(Self::Deferred),
            "superseded" => Some(Self::Superseded),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

impl std::fmt::Display for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_outcome_round_trips_and_the_stored_tokens_are_unchanged() {
        assert_eq!(Outcome::Running.as_str(), "launched");
        assert_eq!(Outcome::Done.as_str(), "done");
        assert_eq!(Outcome::Empty.as_str(), "done_no_answer");
        assert_eq!(Outcome::Failed.as_str(), "failed");
        for outcome in [
            Outcome::Running,
            Outcome::Done,
            Outcome::Empty,
            Outcome::Stopped,
            Outcome::Deferred,
            Outcome::Superseded,
            Outcome::Failed,
        ] {
            assert_eq!(Outcome::parse(outcome.as_str()), Some(outcome));
            assert_eq!(outcome.to_string(), outcome.as_str());
        }
        assert_eq!(Outcome::parse("running"), None, "not a stored token");
    }
}
