//! Shared chrome automation core: the chrome-use CLI spawn mechanics and the tolerant envelope
//! contract every chrome frontend needs.
//!
//! Frontends own their user-facing text; the [`actions`] registry is the one shared source of
//! LLM-facing action descriptions. [`profile`] pins a caller-named Chrome profile per session, and
//! [`leave_guard`] suppresses the leave-page confirmation.
//!
//! ## The two clocks
//!
//! Chrome-use bounds each call to a clock the product DECLARES up front
//! (`AGENT_BROWSER_DEFAULT_TIMEOUT`): the verb's forwarded `--timeout` where chrome-use honours one
//! (`wait`, `expect`), [`CHROME_USE_DECLARED_BUDGET`] otherwise, and a probe's own bound
//! ([`probe_clocks`]). The product's kill rides [`KILL_SLACK`] above that declaration plus any
//! relay self-heal, so on every step whose outcome IS the caller's verdict chrome-use gives up
//! first and its honest verdict reaches the caller, not a mahbot kill.
//!
//! No declaration may reach chrome-use's client tolerance ([`CHROME_USE_OWN_BUDGET`]): declared at
//! the tolerance, chrome-use runs out of tolerance instead of reporting, and its
//! session-unresponsive verdict (which stops the session and loses its tabs) replaces its honest
//! one.
//!
//! The product's OWN bounded extra work — a probe, or a composite operation's best-effort sub-step
//! — is the exception: the product's bound IS the kill, it is declared to chrome-use capped at
//! [`CHROME_USE_DECLARED_BUDGET`], and relay self-heal is suppressed ([`CliRecovery::Suppressed`])
//! so an unanswered probe reports "the tool did not answer". Their failure never fails the
//! operation.

use std::time::Duration;

pub(crate) mod actions;
pub(crate) mod cli;
pub(crate) mod cli_sessions;
pub(crate) mod contract;
pub(crate) mod files;
pub(crate) mod forms;
pub(crate) mod leave_guard;
pub(crate) mod lock_json;
pub(crate) mod profile;
pub(crate) mod spawn;

/// Name prefix of every session the `mahbot chrome` CLI creates (named and ephemeral).
pub(crate) const CLI_SESSION_PREFIX: &str = "mahbot-chrome-";

/// Session namespaces the CLI must never stop without an explicit `--force`.
const PROTECTED_SESSION_PREFIXES: [&str; 2] = ["agent-tab-", "link-enricher-"];

/// Whether a caller-supplied session name is another agent's ([`PROTECTED_SESSION_PREFIXES`]),
/// checked on the name as given, before [`physical_session_name`] prefixes it — the prefixed
/// `mahbot-chrome-agent-tab-1` is this CLI's own session.
#[must_use]
pub(crate) fn is_protected_session(name: &str) -> bool {
    PROTECTED_SESSION_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

/// The chrome-use session name a `mahbot chrome --session <name>` invocation creates — `<name>`
/// prefixed with [`CLI_SESSION_PREFIX`] unless it already carries that prefix.
#[must_use]
pub(crate) fn physical_session_name(name: &str) -> String {
    if name.starts_with(CLI_SESSION_PREFIX) {
        name.to_string()
    } else {
        format!("{CLI_SESSION_PREFIX}{name}")
    }
}

/// The margin by which the product's kill rides above the clock a step runs to (a forwarded
/// `--timeout`, [`CHROME_USE_DECLARED_BUDGET`], or the product's own bound for a best-effort
/// sub-step), so a child answering at the very end of its deadline is reaped rather than killed;
/// its bytes are collected in their own [`spawn`] drain window.
pub(crate) const KILL_SLACK: Duration = Duration::from_secs(2);

/// chrome-use's own CLIENT TOLERANCE: its 30 s CDP command cap plus a 15 s socket-read margin.
/// Never a declaration: declared AT the tolerance, chrome-use runs out of tolerance instead of
/// reporting, so its session-unresponsive verdict (which stops the session) replaces its honest
/// one. Every declaration must stay strictly under it — the value a forwarded `--timeout` is
/// refused against ([`crate::chrome::cli`]).
pub(crate) const CHROME_USE_OWN_BUDGET: Duration = Duration::from_secs(45);

/// The chrome-side deadline DECLARED for a verb the product forwards no `--timeout` to:
/// [`CHROME_USE_OWN_BUDGET`] less one [`KILL_SLACK`], so chrome-use gives up first.
pub(crate) const CHROME_USE_DECLARED_BUDGET: Duration =
    CHROME_USE_OWN_BUDGET.saturating_sub(KILL_SLACK);

/// One `session stop`'s bound: the 8 s shutdown grace plus a reconnect under chrome-use's own 20 s
/// — ≈28 s end to end — about doubled, so an estimate drifting with a chrome-use release cannot
/// charge a working stop as a failure. Shared by the CLI's stop verbs and `chrome_release`'s
/// `ATTEMPT_TIMEOUT`, which holds it alongside a reserve per browser-read phase: a stop the pass
/// cannot hold in full is not spawned, so its names stay retries for a later pass.
pub(crate) const SESSION_STOP_TIMEOUT: Duration = Duration::from_secs(60);

/// The relay self-heal chrome-use may run inside a call whose relay connection is gone, pinned to
/// its own `AGENT_BROWSER_RELAY_REVIVE_SECS` default so the tool's clock and [`kill_bound`] agree.
pub(crate) const RELAY_RECOVERY_BUDGET: Duration = Duration::from_secs(45);

/// Whether a chrome-use call may run chrome-use's own relay self-heal.
///
/// [`Suppressed`](Self::Suppressed) is ONLY for the product's own bounded extra work: probe calls
/// and composite best-effort sub-steps.
#[derive(Debug, Clone, Copy)]
pub(crate) enum CliRecovery {
    /// The call may run chrome-use's relay self-heal.
    Allowed,
    /// The call must not run chrome-use's relay self-heal.
    Suppressed,
}

impl CliRecovery {
    /// The recovery window the product's kill has to ride above under this policy.
    #[must_use]
    pub(crate) fn budget(self) -> Duration {
        match self {
            Self::Allowed => RELAY_RECOVERY_BUDGET,
            Self::Suppressed => Duration::ZERO,
        }
    }
}

/// The ONE derivation of the product's kill: the clock the call runs to, plus any relay recovery,
/// plus [`KILL_SLACK`]. Saturating, so an absurd bound cannot overflow.
#[must_use]
pub(crate) fn kill_bound(chrome_side: Duration, recovery: CliRecovery) -> Duration {
    chrome_side
        .saturating_add(recovery.budget())
        .saturating_add(KILL_SLACK)
}

/// The two clocks of one chrome-use call, derived together by [`clocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ChromeCallClocks {
    /// The deadline declared to chrome-use (its `AGENT_BROWSER_DEFAULT_TIMEOUT`).
    pub(crate) chrome_side: Duration,
    /// The product's own kill for this call.
    pub(crate) kill: Duration,
}

/// Derive the two clocks of one chrome-use call: a forwarded `--timeout` IS the chrome-side clock,
/// else [`CHROME_USE_DECLARED_BUDGET`]; the kill is [`kill_bound`] above it.
#[must_use]
pub(crate) fn clocks(declared: Option<Duration>, recovery: CliRecovery) -> ChromeCallClocks {
    let chrome_side = declared.unwrap_or(CHROME_USE_DECLARED_BUDGET);
    ChromeCallClocks {
        chrome_side,
        kill: kill_bound(chrome_side, recovery),
    }
}

/// The clocks of the product's own probe: the product's `bound` IS the kill, and that same bound is
/// DECLARED to chrome-use, capped at [`CHROME_USE_DECLARED_BUDGET`] — so a probe under the cap
/// declares the bound it really runs to, and one above it (the `session stop` paths) declares the
/// cap.
#[must_use]
pub(crate) fn probe_clocks(bound: Duration) -> ChromeCallClocks {
    ChromeCallClocks {
        chrome_side: bound.min(CHROME_USE_DECLARED_BUDGET),
        kill: bound,
    }
}

/// Default `open` operation budget (20 s): bounds the waits `open` drives — the error-page probe,
/// the settle / `--expect` wait and the content capture. NOT a kill bound on the navigation, which
/// runs to [`CHROME_USE_DECLARED_BUDGET`].
pub(crate) const DEFAULT_OPEN_TIMEOUT: Duration = Duration::from_secs(20);

/// Default condition deadline for `wait`/`expect` (8 s). Deliberately far below
/// [`CHROME_USE_OWN_BUDGET`]: a forward declaring the tolerance makes chrome-use lose its honest
/// "condition was not met" verdict — and the session its tabs.
pub(crate) const DEFAULT_STEP_TIMEOUT: Duration = Duration::from_secs(8);

/// Prefix of per-invocation ephemeral CLI sessions — the ONLY CLI prefix the daemon-side start-up
/// sweep may close, and only for names [`cli_sessions`] does not hold. Named sessions are never
/// swept (cookie persistence is a feature).
pub(crate) const CLI_EPHEMERAL_PREFIX: &str = "mahbot-chrome-ephemeral-";

/// A navigation that ends here never committed — the tab stayed on the scratch `about:blank` page.
/// Keyed on the final URL only, so content-free pages (image URLs, PDFs) are not false-flagged.
pub(crate) fn is_blank_page_url(url: &str) -> bool {
    let url = url.trim();
    url.is_empty() || url.starts_with("about:blank")
}

/// chrome-use's scratch error-page URL: DNS/refused/unsafe-port navigations return rc=0 with
/// success:true and commit to `chrome-error://chromewebdata/` (a prefix match — no false positives
/// on 404/5xx). A TLS-intercepting portal with a fake certificate is the accepted false positive.
pub(crate) fn is_chrome_error_page(url: &str) -> bool {
    url.trim().starts_with("chrome-error://")
}
/// How a navigation ended, read off the answer's committed URL.
pub(crate) enum NavigationFailure {
    Blank,
    ErrorPage,
}
/// The one reading both the interactive tool and a render capture refuse a navigation by.
pub(crate) fn navigation_failure(
    response: &crate::chrome::contract::ChromeResponse,
) -> Option<NavigationFailure> {
    let committed = response.data.as_ref()?.get("url")?.as_str()?;
    if is_blank_page_url(committed) {
        Some(NavigationFailure::Blank)
    } else if is_chrome_error_page(committed) {
        Some(NavigationFailure::ErrorPage)
    } else {
        None
    }
}
pub(crate) fn error_page_code(probe: &crate::chrome::contract::ChromeResponse) -> Option<String> {
    crate::chrome::contract::parse_error_page_probe(probe)
        .filter(|probe| probe.is_error_page)
        .and_then(|probe| probe.code)
}

/// Escape a string for a single-quoted JavaScript literal, shared by the CLI's count/eval shims and
/// the tool's `innerText` eval: the backslash is doubled first, so `it\'s` can neither end the
/// literal nor survive as an escape.
#[must_use]
pub(crate) fn escape_js_single_quoted(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\'', "\\'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocks_declare_the_verb_clock_and_ride_the_kill_above_it() {
        // No declared deadline: one margin under chrome-use's tolerance, so the tool always gives
        // up first. Hand-computed, not derived from `clocks`.
        assert_eq!(
            clocks(None, CliRecovery::Allowed),
            ChromeCallClocks {
                chrome_side: CHROME_USE_DECLARED_BUDGET,
                kill: Duration::from_secs(90),
            }
        );
        // A declared deadline the verb forwards IS the chrome-side clock.
        assert_eq!(
            clocks(Some(Duration::from_secs(10)), CliRecovery::Allowed).chrome_side,
            Duration::from_secs(10)
        );
        assert!(
            clocks(Some(Duration::from_secs(10)), CliRecovery::Allowed).kill
                > Duration::from_secs(10)
        );
        // A suppressed step keeps the same declared clock but spends no recovery window.
        assert_eq!(
            clocks(None, CliRecovery::Suppressed),
            ChromeCallClocks {
                chrome_side: CHROME_USE_DECLARED_BUDGET,
                kill: Duration::from_secs(45),
            }
        );
        // A probe's kill is the product's own bound, which it also declares, up to the cap.
        assert_eq!(
            probe_clocks(Duration::from_secs(8)),
            ChromeCallClocks {
                chrome_side: Duration::from_secs(8),
                kill: Duration::from_secs(8),
            }
        );
        // A probe whose own bound sits above the cap declares the cap.
        assert_eq!(
            probe_clocks(Duration::from_secs(60)),
            ChromeCallClocks {
                chrome_side: CHROME_USE_DECLARED_BUDGET,
                kill: Duration::from_secs(60),
            }
        );
    }

    #[test]
    fn session_names_get_the_cli_prefix_once_and_protected_names_are_recognised() {
        assert_eq!(physical_session_name("docs"), "mahbot-chrome-docs");
        assert_eq!(
            physical_session_name("mahbot-chrome-docs"),
            "mahbot-chrome-docs"
        );
        assert!(is_protected_session("agent-tab-1"));
        assert!(is_protected_session("link-enricher-7"));
        // A CLI session whose name merely starts like a protected one is our own.
        assert!(!is_protected_session("mahbot-chrome-agent-tab-1"));
        assert!(!is_protected_session("docs"));
    }

    /// A selector is escaped for a single-quoted JS literal.
    #[test]
    fn escape_js_single_quoted_escapes_backslashes_and_quotes() {
        assert_eq!(
            escape_js_single_quoted("it's"),
            "it\\'s",
            "a quote is escaped"
        );
        assert_eq!(
            escape_js_single_quoted("a\\b"),
            "a\\\\b",
            "a backslash is doubled"
        );
        assert_eq!(
            escape_js_single_quoted("a\\'b"),
            "a\\\\\\'b",
            "the backslash before a quote is escaped too"
        );
    }
}
