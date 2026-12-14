//! The chrome-use envelope parsing, shared by the `chrome` tool and the `mahbot chrome` CLI:
//! chrome-use answers with a classic `success` key or a newer `ok` key, so [`ChromeResponse`] is
//! the single parser and [`ChromeResponse::verdict`] the shared failure precedence, so the two
//! cannot drift. The `mahbot chrome` stdout contract ([`SCHEMA_VERSION`], [`OutKind`],
//! [`OutEnvelope`]) lives here too.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::LazyLock;

/// Response from chrome-use `--json` commands — the ONE envelope parser. There is no schema-version
/// marker and the envelope varies within one binary (`session list` answers `ok:true`, everything
/// else `success:true`), so tolerance is structural: every field is [`Option`].
#[derive(Debug, Default, Deserialize)]
pub(crate) struct ChromeResponse {
    #[serde(default)]
    pub(crate) success: Option<bool>,
    #[serde(default)]
    pub(crate) ok: Option<bool>,
    pub(crate) data: Option<Value>,
    pub(crate) error: Option<String>,
    pub(crate) code: Option<String>,
    #[serde(default)]
    pub(crate) retryable: Option<bool>,
    /// Any other top-level keys, so chrome-use's degraded-success `warning` field is visible
    /// ([`chrome_use_warning`]).
    #[serde(flatten)]
    pub(crate) extra: serde_json::Map<String, Value>,
}

impl ChromeResponse {
    pub(crate) fn is_success(&self) -> bool {
        envelope_success(self.success, self.ok)
    }

    /// Tri-state verdict: `Some(true)` on success, `Some(false)` on failure, `None` when no verdict
    /// key is present.
    pub(crate) fn verdict(&self) -> Option<bool> {
        if self.success.is_none() && self.ok.is_none() {
            return None;
        }
        Some(self.is_success())
    }

    /// The single `Value`-path parse entry: unknown keys land in `extra`, and a non-object payload
    /// yields a default.
    #[must_use]
    pub(crate) fn from_value(v: &Value) -> Self {
        serde_json::from_value(v.clone()).unwrap_or_default()
    }

    /// Tolerance-first membership check over a `session list` envelope: only an explicit failure
    /// rules the target out. Handles the `sessions` and legacy `data.sessions` shapes.
    #[must_use]
    pub(crate) fn lists_session(&self, target: &str) -> bool {
        if self.verdict() == Some(false) {
            return false;
        }
        let names = self
            .extra
            .get("sessions")
            .or_else(|| self.data.as_ref().and_then(|data| data.get("sessions")));
        let Some(Value::Array(rows)) = names else {
            return false;
        };
        rows.iter().any(|row| match row {
            Value::String(name) => name == target,
            row => row.get("name").and_then(Value::as_str) == Some(target),
        })
    }
}

/// The Chrome tab id one row of a `tab list --all` answer names: the row's `chromeTabId`, or the id
/// the relay's `handle` carries (`chrome-tab:<id>`).
#[must_use]
pub(crate) fn tab_id_of(row: &Value) -> Option<i64> {
    row.get("chromeTabId").and_then(Value::as_i64).or_else(|| {
        row.get("handle")?
            .as_str()?
            .strip_prefix("chrome-tab:")?
            .parse()
            .ok()
    })
}

/// chrome-use's `warning` field — the degraded-success signal for `type` and `press`, inside `data`
/// or at the top level. It appears ONLY on a degraded exit-0 success, so its presence means the
/// action may not have taken effect.
pub(crate) fn chrome_use_warning(resp: &ChromeResponse) -> Option<Value> {
    let sources: [Option<&serde_json::Map<String, Value>>; 2] = [
        Some(&resp.extra),
        resp.data.as_ref().and_then(Value::as_object),
    ];
    sources
        .into_iter()
        .flatten()
        .find_map(|map| map.get("warning").cloned())
}

/// A warning's text as shown to a caller: a plain string unquoted, any other value as its JSON.
pub(crate) fn warning_text(warning: &Value) -> String {
    warning
        .as_str()
        .map_or_else(|| warning.to_string(), str::to_string)
}

/// Stable fragments of chrome-use's browser-replacement note, matched as fragments: the
/// parenthesized reason drifts.
const SELF_LAUNCHED_BROWSER_PHRASES: [&str; 2] =
    ["previous browser is gone", "a fresh one was launched"];

/// The browser-replacement note: `Some(text)` when the command ran in a browser chrome-use launched
/// itself, so the browser was not the owner's and callers report it as a plain failure
/// ([`self_launched_browser_error`]). Deliberately distinct from the degraded-success warnings the
/// same field carries: those mean the action may not have taken effect, this one that the browser
/// was not the owner's at all.
#[must_use]
pub(crate) fn self_launched_browser_note(resp: &ChromeResponse) -> Option<String> {
    let warning = chrome_use_warning(resp)?;
    let text = warning
        .as_str()
        .map_or_else(|| warning.to_string(), str::to_string);
    let lower = text.to_ascii_lowercase();
    SELF_LAUNCHED_BROWSER_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
        .then_some(text)
}

/// Opening sentence of [`self_launched_browser_error`], so a caller that must recognize that
/// failure never re-spells it.
const SELF_LAUNCHED_BROWSER_PREFIX: &str =
    "chrome-use launched a browser of its own for this command";

/// The failure a call whose envelope carried [`self_launched_browser_note`] gets. NOT the
/// daemon-down path: the daemon and relay may be healthy, so the call must never be a quiet success
/// and the daemon must not be marked unhealthy.
#[must_use]
fn self_launched_browser_diagnosis(note: &str) -> String {
    format!(
        "{SELF_LAUNCHED_BROWSER_PREFIX} ({note}). The work ended up in \
         a browser chrome-use started itself, not the owner's real logged-in Chrome — the tool \
         could not resolve the connection to the real browser, so the page state this action \
         assumed is not there and nothing read or written here happened in the owner's session."
    )
}

/// The tool's copy: retry, then hand the diagnosis over as it came.
#[must_use]
pub(crate) fn self_launched_browser_error(note: &str) -> String {
    format!(
        "{}. Retry the action; if it keeps happening, report it as it came — the extension and \
         the relay are the owner's side to repair, not this tool's.",
        self_launched_browser_diagnosis(note)
    )
}

/// The CLI's copy, keeping the repair path the tool's copy leaves out.
#[must_use]
pub(crate) fn self_launched_browser_cli_error(note: &str) -> String {
    format!(
        "{}. Retry the action; if it keeps happening, check the extension at \
         chrome://extensions and the relay, then retry.",
        self_launched_browser_diagnosis(note)
    )
}

#[must_use]
pub(crate) fn is_self_launched_browser_error(message: &str) -> bool {
    message.starts_with(SELF_LAUNCHED_BROWSER_PREFIX)
}

/// The failure text for output the product had to cut off, at the byte cap
/// ([`crate::chrome::spawn::PIPE_READ_CAP`]) or when the window ended mid-stream.
#[must_use]
pub(crate) fn truncated_output_error() -> String {
    format!(
        "the answer chrome-use wrote was cut off by mahbot before it could be read in full — it \
         exceeded the {} MiB mahbot collects per stream, or a process the command left behind kept \
         writing past the collection window — so it could not be parsed. The command itself may \
         well have succeeded: retry with a narrower action (a smaller selector or page region) \
         rather than reading this as malformed output from chrome-use.",
        crate::chrome::spawn::PIPE_READ_CAP / (1024 * 1024)
    )
}

/// Parse the FIRST JSON value chrome-use wrote: a leftover process can write into the inherited
/// channel afterwards, and those bytes must not turn a finished answer into malformed output.
pub(crate) fn parse_first<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Option<T> {
    serde_json::Deserializer::from_slice(bytes)
        .into_iter::<T>()
        .next()?
        .ok()
}

/// The note a caller appends when a leftover process still held the call's output channel
/// ([`crate::chrome::spawn::CliOutput::leftover_pipes`]) — on a failing result too. The helper it
/// names stops on its own idle timeout.
#[must_use]
pub(crate) fn chrome_leftover_pipe_note(session: &str) -> String {
    format!(
        "[leftover helper] a helper chrome-use starts itself — the daemon of chrome-use session \
         `{session}` — still holds the call's output channel, so no more of its output could be \
         collected. chrome-use starts that helper on its own and stops it on its own idle timeout; \
         to stop it now, run `{}`.",
        chrome_session_stop_command(session)
    )
}

/// The `session stop` command addressing chrome-use session `session`'s leftover helper — the
/// recipe [`chrome_leftover_pipe_note`] embeds. The name is rendered bare and that is safe:
/// producers and chrome-use restrict it to `[A-Za-z0-9_-]`; quoting is not used, as the recipe may
/// run in `cmd.exe`. `--force` is part of it because the interactive tool's sessions live under the
/// protected `agent-tab-*` prefix.
#[must_use]
pub(crate) fn chrome_session_stop_command(session: &str) -> String {
    format!("mahbot chrome session stop {session} --force")
}

/// Core success predicate: an explicit `false` on either key loses, and a payload with neither key
/// is not a success.
fn envelope_success(success: Option<bool>, ok: Option<bool>) -> bool {
    !(success == Some(false) || ok == Some(false)) && (success == Some(true) || ok == Some(true))
}

/// Extract textual content from a snapshot `data` field: a plain string, or an object with `text`,
/// `result`, `content`, or the `snapshot` shape. `None` when none of these match, and the caller
/// falls back.
pub(crate) fn extract_snapshot_text(data: &serde_json::Value) -> Option<String> {
    data.as_str().map(String::from).or_else(|| {
        ["text", "result", "content", "snapshot"]
            .iter()
            .find_map(|key| data.get(*key).and_then(Value::as_str).map(String::from))
    })
}

/// Unwrap the JS result from an eval response: `data = {origin, result}` with both keys is the
/// wrapper.
pub(crate) fn eval_result(resp: &ChromeResponse) -> Option<&Value> {
    resp.data
        .as_ref()
        .map(|d| match (d.get("result"), d.get("origin")) {
            (Some(result), Some(_)) => result,
            _ => d,
        })
}

/// The ONE error-page probe eval, shared by the CLI `open` action and the tool: a JSON verdict on
/// whether the tab committed to a Chrome error page, plus the net error token from
/// `div.error-code` — empty until the neterror script renders it, so callers must keep the
/// generic fallback.
pub(crate) const ERROR_PAGE_PROBE_JS: &str = "JSON.stringify({err: location.protocol === 'chrome-error:', code: (document.querySelector('.error-code') || {}).textContent || ''})";

#[derive(Debug, PartialEq)]
pub(crate) struct ErrorPageProbe {
    pub(crate) is_error_page: bool,
    pub(crate) code: Option<String>,
}

/// Parse an error-page probe response. `None` = inconclusive (callers treat the probe as passed).
pub(crate) fn parse_error_page_probe(resp: &ChromeResponse) -> Option<ErrorPageProbe> {
    let data = eval_result(resp)?;
    let verdict = if let Some(text) = extract_snapshot_text(data) {
        let t = text.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("null") || t.eq_ignore_ascii_case("undefined") {
            return None;
        }
        serde_json::from_str::<Value>(t)
            .ok()
            .or_else(|| extract_net_error_code(t).map(|c| json!({ "err": true, "code": c })))
    } else if let v @ Value::Object(_) = data {
        Some(v.clone())
    } else {
        None
    }?;
    let is_error_page = verdict.get("err").and_then(Value::as_bool) == Some(true);
    let code = is_error_page.then(|| {
        verdict
            .get("code")
            .and_then(Value::as_str)
            .unwrap_or_default()
    });
    Some(ErrorPageProbe {
        is_error_page,
        code: code.and_then(extract_net_error_code),
    })
}

pub(crate) fn eval_count(resp: &ChromeResponse) -> Option<u64> {
    let data = eval_result(resp)?;
    data.as_u64()
        .or_else(|| data.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
}

fn trim_extract_rows(rows: Vec<Value>, limit: Option<usize>) -> (Vec<Value>, usize, usize) {
    let total = rows.len();
    let returned = limit.map_or(total, |l| l.min(total));
    let trimmed: Vec<Value> = rows.into_iter().take(returned).collect();
    (trimmed, total, returned)
}

/// Rows from an `extract --json` `data` field: `{extracted: […], count, origin, meta}`; a bare
/// object becomes a one-element list.
fn extract_rows(data: &Value) -> Vec<Value> {
    match data {
        Value::Object(o) => match o.get("extracted") {
            Some(Value::Array(a)) => a.clone(),
            Some(other) => vec![other.clone()],
            None => vec![Value::Object(o.clone())],
        },
        Value::Array(a) => a.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    }
}

/// The ONE extract output contract: `data` carries the (possibly trimmed) rows, `total` the honest
/// count, `returned` only when a `limit` applied.
#[must_use]
pub(crate) fn extract_output(data: &Value, limit: Option<usize>) -> Value {
    let (trimmed, total, returned) = trim_extract_rows(extract_rows(data), limit);
    let mut payload = json!({ "data": trimmed, "total": total });
    if limit.is_some() {
        payload["returned"] = json!(returned);
    }
    payload
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ExpectOutcome {
    pub(crate) pass: bool,
    pub(crate) actual: Option<Value>,
    /// chrome-use sets `timedOut: true` when the condition never held. mahbot never passes
    /// --no-wait, so a false verdict arrives folded into `timedOut`; a bare `pass:false` is
    /// defensive.
    pub(crate) timed_out: bool,
}

/// Parse the `expect` verdict out of a `data` value. `None` when it carries no boolean `pass` key.
#[must_use]
pub(crate) fn expect_outcome(data: &Value) -> Option<ExpectOutcome> {
    let obj = data.as_object()?;
    let pass = obj.get("pass")?.as_bool()?;
    Some(ExpectOutcome {
        pass,
        actual: obj.get("actual").cloned(),
        timed_out: obj
            .get("timedOut")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

/// `mahbot chrome` stdout envelope schema version.
pub(crate) const SCHEMA_VERSION: u32 = 1;

/// Classification of one CLI step — drives the emitted `kind` and the exit code (site problems rc
/// 1, environment problems rc 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutKind {
    Ok,
    Empty,
    Timeout,
    Network,
    Redesign,
    NotFound,
    Error,
    Environment,
    Usage,
    /// A tab is already working in a different Chrome profile than the one named. Distinct from
    /// `Usage` and `Environment`: the caller must use a new session or the tab's profile, and it is
    /// re-checked after the step.
    Conflict,
}

impl OutKind {
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Empty => "empty",
            Self::Timeout => "timeout",
            Self::Network => "network",
            Self::Redesign => "redesign",
            Self::NotFound => "not-found",
            Self::Error => "error",
            Self::Environment => "environment",
            Self::Usage => "usage",
            Self::Conflict => "conflict",
        }
    }

    /// Exit code for this kind: site/data problems rc 1, environment rc 2, usage rc 3. A profile
    /// conflict shares the environment class.
    #[must_use]
    pub(crate) const fn exit_code(self) -> i32 {
        match self {
            Self::Ok | Self::Empty => 0,
            Self::Timeout | Self::Network | Self::Redesign | Self::NotFound | Self::Error => 1,
            Self::Environment | Self::Conflict => 2,
            Self::Usage => 3,
        }
    }
}

// Failure signatures live here, not in chrome_daemon, so the interpretation layer stays
// dependency-free and both frontends classify without frontend coupling.

/// Per-session wedge signature: the CDP attach is unresponsive and every command on that session
/// times out while daemon and relay may be healthy. A DaemonWedge signal, and MUST keep triggering
/// the watchdog's auto-recovery.
pub(crate) fn is_session_unresponsive_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("session unresponsive")
        || lower.contains("cdp session is unresponsive after attaching")
}

/// Detect the daemon-unavailable signature: its daemon is dead or wedged and the CLI eventually
/// reports "daemon may be busy or unresponsive". Covers the 1.5.8x-era texts and the session-wedge
/// texts.
pub(crate) fn is_daemon_unavailable_error(msg: &str) -> bool {
    // The session-wedge texts are also DaemonWedge signals for the watchdog's auto-recovery.
    if is_session_unresponsive_error(msg) {
        return true;
    }
    let lower = msg.to_ascii_lowercase();
    lower.contains("resource temporarily unavailable")
        || lower.contains("os error 35")
        || lower.contains("os error 11")
        || lower.contains("daemon may be busy or unresponsive")
        || lower.contains("daemon failed to start")
        || lower.contains("auto-launch failed")
        // Colon form only — "failed to connect to <host>" is a page-level navigation failure.
        || lower.contains("failed to connect:")
}

/// Relay-side failure signature: the daemon is alive but cannot drive Chrome through the relay. A
/// wedge clears on restart; a relay drop needs the extension to republish.
pub(crate) fn is_relay_unavailable_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("relay isn't connected")
        || lower.contains("relay is not")
        || lower.contains("relay dropped")
        || lower.contains("relay down")
        || lower.contains("could not drive your chrome")
}

/// Stable error-envelope `code` values that are unambiguously daemon-side. `connection_failed` is
/// shared with page-level failures, so the text matcher stays the source of truth.
pub(crate) fn is_daemon_unavailable_code(code: Option<&str>) -> bool {
    matches!(code, Some("browser_not_launched"))
}

/// Structural failures of a call that never left the product: the relay and daemon signatures,
/// "browser not launched", "requires ab-connect" and "only works over the extension relay".
pub(crate) fn never_dispatched_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    is_relay_unavailable_error(msg)
        || is_daemon_unavailable_error(msg)
        || lower.contains("browser not launched")
        || lower.contains("requires ab-connect")
        || lower.contains("only works over the extension relay")
}

/// Structural failures that provably never reached the browser — [`never_dispatched_error`] plus
/// "event stream closed", "command timed out", "stale target" and "target closed".
pub(crate) fn unreached_browser_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    never_dispatched_error(msg)
        || lower.contains("event stream closed")
        || lower.contains("command timed out")
        || lower.contains("stale target")
        || lower.contains("target closed")
}

/// Error signatures of a leftover tab the daemon can no longer re-drive: its binding went stale and
/// the extension never re-attaches `about:` URLs. "Navigated across processes" is a recoverable
/// OAuth/SSO retarget and must stay OUT.
pub(crate) fn is_unreachable_tab_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("can no longer be resolved")
        || lower.contains("owns no resolvable tab")
        || lower.contains("no attached tab")
        || lower.contains("its tab is gone")
        || lower.contains("stale session")
        || lower.contains("unknown session")
        || lower.contains("the relay lost it")
}

/// Actionable error for a call that hit an orphaned tab: daemon and relay are up, only the tab is
/// unreachable. Fail fast without marking the daemon unhealthy.
pub(crate) fn unreachable_tab_message(error: &str) -> String {
    format!(
        "{error}. The chrome-use extension lost its debugger attach to this tab and never \
         re-attaches about:blank tabs, so this session cannot drive it again. The tab is \
         this session's, and the product closes a session's tabs itself — at run end, and \
         when a wedged session is recovered — so leave it alone; use another `tab` name \
         for a page this session can drive (the chrome daemon itself is healthy)."
    )
}

/// Which frontend reads a rewritten refusal: the agent tool addresses a `tab`, the command line a
/// `session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reader {
    Tool,
    Cli,
}

impl Reader {
    pub(crate) const fn noun(self) -> &'static str {
        match self {
            Self::Tool => "tab",
            Self::Cli => "session",
        }
    }
}

/// chrome-use's session-binding refusal naming two DIFFERENT Chrome profiles: the text embeds both
/// relay endpoints with their profiles, so the two ids decide. The same profile on both sides is a
/// relay-endpoint rebind and yields `None`; the bound id is returned (the first the helper names).
fn profile_switch(msg: &str) -> Option<String> {
    if !msg
        .to_ascii_lowercase()
        .contains("already bound to profile")
    {
        return None;
    }
    let ids = profile_ids(msg);
    let bound = *ids.first()?;
    ids.iter().any(|id| *id != bound).then(|| bound.to_string())
}

fn profile_ids(msg: &str) -> Vec<&str> {
    const MARKER: &str = "chrome profile ";
    let lower = msg.to_ascii_lowercase();
    let mut ids = Vec::new();
    let mut at = 0;
    while let Some(found) = lower[at..].find(MARKER) {
        let start = at + found + MARKER.len();
        let after = &msg[start..];
        let end = after
            .char_indices()
            .find(|(i, c)| match c {
                ')' | ';' | ',' => true,
                '.' => after[i + 1..]
                    .chars()
                    .next()
                    .is_none_or(char::is_whitespace),
                _ => false,
            })
            .map_or(after.len(), |(i, _)| i);
        let id = after[..end].trim().trim_matches(|c| c == '\'' || c == '"');
        if !id.is_empty() {
            ids.push(id);
        }
        at = start + end;
    }
    ids
}

/// The one wording for a profile conflict. `subject` names the tab/session when known; `actual` and
/// `named` are profile descriptions (`"Your Chrome" (Profile 8)`), `named` absent when only the
/// helper's id is known. The helper's advice is never relayed.
pub(crate) fn profile_conflict_message(
    reader: Reader,
    subject: Option<&str>,
    actual: &str,
    named: Option<&str>,
) -> String {
    let noun = reader.noun();
    let subject = subject.map_or_else(
        || format!("this {noun}"),
        |name| format!("{noun} \"{name}\""),
    );
    match named {
        Some(named) => format!(
            "{subject} is working in profile {actual}; this call asked for {named}. A {noun} is \
             never switched silently — use a new {noun} for a different profile."
        ),
        None => format!(
            "{subject} is working in profile {actual}. A {noun} is never switched silently — use \
             a new {noun} for a different profile, or name {actual}."
        ),
    }
}

/// chrome-use's advice for a profile that is not connected (it names a verb this product lacks),
/// rewritten in product terms.
fn is_profile_unavailable_advice(msg: &str) -> bool {
    msg.to_ascii_lowercase().contains("connect --browser")
}

fn profile_unavailable_message(reader: Reader) -> String {
    format!(
        "the Chrome profile this {} is pinned to is not reachable right now. The product brings a \
         named profile up before the call, so retry once; if it persists, open that profile's \
         window and make sure its chrome-use extension is enabled there.",
        reader.noun()
    )
}

/// Classify a step failure and word the message the caller sees — one decision, so a message can
/// never carry one kind's wording under another kind's name. Environment signatures win, as rc 2
/// must not be masked by page-level text. The profile-specific arms apply only when a profile is in
/// force (`profile`); a profile-blind call keeps the classification and the verbatim text.
pub(crate) fn classify_call_failure(
    code: Option<&str>,
    error: &str,
    profile: Option<Reader>,
) -> (OutKind, String) {
    if is_daemon_unavailable_error(error)
        || is_daemon_unavailable_code(code)
        || is_relay_unavailable_error(error)
    {
        return (OutKind::Environment, error.to_string());
    }
    if let Some(reader) = profile {
        if let Some(actual) = profile_switch(error) {
            let text = profile_conflict_message(reader, None, &format!("\"{actual}\""), None);
            return (OutKind::Conflict, text);
        }
        if is_profile_unavailable_advice(error) {
            return (OutKind::Environment, profile_unavailable_message(reader));
        }
    }
    let kind = classify_page_failure(code, error);
    (kind, reword(kind, error))
}

fn classify_page_failure(code: Option<&str>, error: &str) -> OutKind {
    if error.contains("net::ERR_") || code == Some("connection_failed") {
        return OutKind::Network;
    }
    // chrome-use's internal action timeout. Chrome-side deadlines equal the declared budget and the
    // mahbot kill rides KILL_SLACK above them. Matched by its phrasings, so an unrecognized
    // connect-timeout still classifies as Error.
    let lower = error.to_ascii_lowercase();
    if code == Some("timeout")
        || lower.contains("timed out after")
        || lower.contains("waitfor timed out")
    {
        return OutKind::Timeout;
    }
    if code == Some("element_not_found") || lower.contains("element not found") {
        return OutKind::NotFound;
    }
    OutKind::Error
}

/// Canonical net error token: the `net::ERR_*` form on CDP `errorText` and the bare `ERR_*`/`DNS_*`
/// form both canonicalize to it.
pub(crate) fn extract_net_error_code(text: &str) -> Option<String> {
    static NET_ERROR_CODE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:net::)?\b(ERR_[A-Z0-9_]+|DNS_[A-Z0-9_]+)").expect("valid net error regex")
    });
    NET_ERROR_CODE
        .captures(text)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

/// Coarse cause phrase for a net error token: DNS failures, refused connections, everything else in
/// one bucket. `ERR_NAME_NOT_RESOLVED` counts as DNS.
pub(crate) fn net_error_phrase(code: &str) -> &'static str {
    if code.starts_with("DNS_") || code == "ERR_NAME_NOT_RESOLVED" {
        "DNS resolution failure"
    } else if code == "ERR_CONNECTION_REFUSED" {
        "connection refused"
    } else {
        "site unreachable or connection failed"
    }
}

/// Start of the canned remediation hint chrome-use appends to some timeout failures; everything
/// from it on is stripped.
const STALE_RELAY_HINT_MARKER: &str = "Hint: the session's browser connection is unresponsive";

/// The message side: a Timeout-classified message loses chrome-use's canned stale-relay hint, which
/// is wrong here (there is no `connect` verb). If a release rephrases it the strip degrades to a
/// no-op.
fn reword(kind: OutKind, message: &str) -> String {
    if kind != OutKind::Timeout {
        return message.to_string();
    }
    match message.find(STALE_RELAY_HINT_MARKER) {
        Some(idx) => {
            let head = message[..idx].trim_end();
            head.strip_suffix('.').unwrap_or(head).to_string()
        }
        None => message.to_string(),
    }
}

/// Remediation appended to `wait` condition timeouts in BOTH frontends, after the honest chrome-use
/// text, so the CLI and the tool never drift.
pub(crate) const WAIT_TIMEOUT_NOTE: &str = " — the target never appeared within the deadline; consider verifying the \
     selector/text/URL or allowing more time";

pub(crate) const EXPECT_TIMEOUT_NOTE: &str =
    " — consider verifying the condition or allowing more time";

/// Append the condition-timeout remediation when `kind` is Timeout and `message` is chrome-use's
/// own text; an empty message is the mahbot-side kill.
pub(crate) fn with_condition_timeout_note(action: &str, kind: OutKind, message: &mut String) {
    let note = match (kind, action) {
        (OutKind::Timeout, "wait") => Some(WAIT_TIMEOUT_NOTE),
        (OutKind::Timeout, "expect") => Some(EXPECT_TIMEOUT_NOTE),
        _ => None,
    };
    if let Some(note) = note
        && !message.is_empty()
    {
        message.push_str(note);
    }
}

/// The one-line stdout envelope. `payload` must be a JSON object; it is flattened after `kind`.
pub(crate) struct OutEnvelope {
    pub(crate) action: String,
    pub(crate) ok: bool,
    pub(crate) kind: OutKind,
    pub(crate) payload: serde_json::Value,
}

impl OutEnvelope {
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        #[derive(Serialize)]
        struct Wire<'a> {
            schema: u32,
            action: &'a str,
            ok: bool,
            kind: &'a str,
            #[serde(flatten)]
            payload: &'a serde_json::Value,
        }
        let wire = Wire {
            schema: SCHEMA_VERSION,
            action: &self.action,
            ok: self.ok,
            kind: self.kind.as_str(),
            payload: &self.payload,
        };
        serde_json::to_string(&wire).expect("OutEnvelope serialization cannot fail")
    }

    pub(crate) fn emit(&self) {
        println!("{}", self.to_json());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrome_response_accepts_tolerant_envelopes() {
        let ok: ChromeResponse =
            serde_json::from_str(r#"{"ok":true,"data":{}}"#).expect("tolerant deserialize");
        assert!(ok.is_success());

        let success: ChromeResponse =
            serde_json::from_str(r#"{"success":true}"#).expect("tolerant deserialize");
        assert!(success.is_success());

        let failed: ChromeResponse =
            serde_json::from_str(r#"{"success":false}"#).expect("tolerant deserialize");
        assert!(!failed.is_success());

        let mixed: ChromeResponse =
            serde_json::from_str(r#"{"success":false,"ok":true}"#).expect("tolerant deserialize");
        assert!(!mixed.is_success());
    }

    #[test]
    fn self_launched_browser_note_matches_the_replacement_warning_only() {
        let note =
            |v: serde_json::Value| self_launched_browser_note(&ChromeResponse::from_value(&v));
        assert!(
            note(serde_json::json!({
                "success": true,
                "warning": "This session's previous browser is gone (its browser connection was dead) and a fresh one was launched for this command"
            }))
            .is_some()
        );
        assert!(
            note(serde_json::json!({
                "ok": true,
                "data": { "warning": "This session's previous browser is gone (its browser process had exited) and a fresh one was launched for this command" }
            }))
            .is_some()
        );
        // The degraded-success warnings keep today's behaviour: a `type` read-back mismatch and a
        // key-listener note are not browser replacement.
        assert!(
            note(serde_json::json!({
                "success": true,
                "warning": "typed text was rewritten by the page: expected 'ab', read back 'a'"
            }))
            .is_none()
        );
        assert!(
            note(serde_json::json!({
                "success": true,
                "data": { "warning": "no key listeners on the focused element" }
            }))
            .is_none()
        );
        assert!(note(serde_json::json!({ "success": true, "data": {} })).is_none());
    }

    #[test]
    fn classify_call_failure_mapping() {
        let blind = |code: Option<&str>, error: &str| classify_call_failure(code, error, None).0;
        let pinned = |code: Option<&str>, error: &str| {
            classify_call_failure(code, error, Some(Reader::Cli)).0
        };
        assert_eq!(
            blind(None, "daemon may be busy or unresponsive"),
            OutKind::Environment
        );
        assert_eq!(
            blind(Some("browser_not_launched"), "whatever"),
            OutKind::Environment
        );
        assert_eq!(blind(None, "relay isn't connected"), OutKind::Environment);
        assert_eq!(blind(None, "net::ERR_NAME_NOT_RESOLVED"), OutKind::Network);
        assert_eq!(
            blind(Some("connection_failed"), "connection refused"),
            OutKind::Network
        );
        // chrome-use's internal action timeout — kind timeout, rc 1.
        assert_eq!(
            blind(None, "Wait timed out after 15000ms"),
            OutKind::Timeout
        );
        assert_eq!(blind(None, "waitFor timed out: .submit"), OutKind::Timeout);
        assert_eq!(
            blind(Some("element_not_found"), "whatever"),
            OutKind::NotFound
        );
        assert_eq!(blind(None, "Element not found"), OutKind::NotFound);
        assert_eq!(blind(None, "some random issue"), OutKind::Error);
        assert_eq!(blind(Some("other_code"), "some issue"), OutKind::Error);
        let switch = "Session 'x' is already bound to profile/endpoint ws://127.0.0.1:59962/abc \
                      (Chrome profile Default); ws://127.0.0.1:55745/def is Chrome profile Profile \
                      8. Cannot switch to 'Profile 8' on an existing session. Start a new session \
                      with --session <name>.";
        assert_eq!(pinned(None, switch), OutKind::Conflict);
        assert_ne!(
            pinned(
                None,
                "Session 'x' is already bound to profile/endpoint ws://127.0.0.1:5000/abc (Chrome \
                 profile Default); ws://127.0.0.1:5001/def is Chrome profile Default. Cannot switch \
                 to 'ws://127.0.0.1:5001/def' on an existing session."
            ),
            OutKind::Conflict
        );
        assert_eq!(
            pinned(
                None,
                "the profile isn't connected; run `chrome-use connect --browser Work`"
            ),
            OutKind::Environment
        );
        assert_eq!(
            blind(
                None,
                "the profile isn't connected; run `chrome-use connect --browser Work`"
            ),
            OutKind::Error
        );
    }

    /// The classification decides the text too: a timeout message loses the canned hint, a profile
    /// diagnostic becomes the product-terms text.
    #[test]
    fn classify_call_failure_rewrites_profiles_and_strips_the_stale_relay_hint() {
        {
            let case = "timeout message strips stale relay hint";
            for (input, expected) in [
                (
                    "Wait timed out after 15000ms. Hint: the session's browser connection \
                     is unresponsive (likely a stale relay/service-worker mid-session). Reconnect \
                     with `connect`, or close the session and reopen it.",
                    "Wait timed out after 15000ms",
                ),
                (
                    "Wait timed out after 19000ms",
                    "Wait timed out after 19000ms",
                ),
            ] {
                assert_eq!(
                    classify_call_failure(None, input, None),
                    (OutKind::Timeout, expected.to_string()),
                    "case {case}: {input:?}"
                );
            }
        }

        {
            let case = "a message without a timeout phrasing is left alone";
            let hint = "Hint: the session's browser connection is unresponsive (likely a stale \
                        relay/service-worker mid-session). Reconnect with `connect`, or close the session \
                        and reopen it.";
            let untouched = [
                (None, hint.to_string(), OutKind::Error),
                (
                    None,
                    "relay isn't connected".to_string(),
                    OutKind::Environment,
                ),
                (None, format!("some other failure\n{hint}"), OutKind::Error),
            ];
            for (code, message, kind) in untouched {
                assert_eq!(
                    classify_call_failure(code, &message, None),
                    (kind, message.clone()),
                    "case {case}: {kind:?}"
                );
            }
        }

        {
            let switch = "Session 'x' is already bound to profile/endpoint ws://a (Chrome profile \
                          Default); ws://b is Chrome profile Profile 8. Cannot switch.";
            let (kind, conflict) = classify_call_failure(None, switch, Some(Reader::Cli));
            assert_eq!(kind, OutKind::Conflict);
            assert!(conflict.contains("\"Default\""), "{conflict}");
            assert!(conflict.contains("new session"), "{conflict}");
            assert!(!conflict.contains("--session"), "{conflict}");
            assert!(!conflict.contains('@'), "{conflict}");
            let (kind, tool) = classify_call_failure(None, switch, Some(Reader::Tool));
            assert_eq!(kind, OutKind::Conflict);
            assert!(tool.contains("new tab"), "{tool}");
            assert!(!tool.contains("session"), "{tool}");

            let advice = "run `chrome-use connect --browser Work`";
            let (kind, unavailable) = classify_call_failure(None, advice, Some(Reader::Cli));
            assert_eq!(kind, OutKind::Environment);
            assert!(
                unavailable.contains("this session is pinned"),
                "{unavailable}"
            );
            assert!(
                classify_call_failure(None, advice, None) == (OutKind::Error, advice.to_string()),
                "a profile-blind call keeps the helper text and its classification"
            );
        }
    }

    #[test]
    fn unreachable_tab_signature_and_message_are_stable() {
        for msg in [
            "the tab this session was driving can no longer be resolved (it was closed, or a flaky relay dropped it)",
            "the tab this command was driving is gone — it may have been closed, or the relay lost it",
            "this session owns no resolvable tab in its group. Refusing to run on a tab this session does not drive",
            "no attached tab ...",
            "unknown sessionId ...",
            "stale sessionId ... its tab is gone",
        ] {
            assert!(is_unreachable_tab_error(msg), "should detect: {msg}");
        }
        assert!(!is_unreachable_tab_error(
            "the tab this command was driving is gone — it navigated across processes"
        ));
        assert!(!is_unreachable_tab_error(
            "Auto-launch failed: Could not drive your Chrome through the ab-connect extension."
        ));
        assert!(!is_unreachable_tab_error(
            "Failed to read: Resource temporarily unavailable (os error 35)"
        ));
        assert!(!is_unreachable_tab_error(
            "chrome-use error: Element not found"
        ));
        let m = unreachable_tab_message("this session owns no resolvable tab");
        assert!(m.ends_with("the chrome daemon itself is healthy)."));
        assert!(m.contains("the product closes a session's tabs itself"));
        assert!(!m.contains("close the leftover tab in Chrome"));
    }

    #[test]
    fn unreached_browser_error_covers_structural_classes_but_not_a_refusal() {
        for msg in [
            "relay isn't connected",
            "daemon may be busy or unresponsive",
            "session unresponsive: no response within 45s",
            "Browser not launched",
            "this action requires ab-connect",
            "tabs.remove only works over the extension relay",
            "event stream closed before the call was answered",
            "command timed out after 30000ms",
            "stale target: the tab has moved",
            "Target closed",
        ] {
            assert!(unreached_browser_error(msg), "should detect: {msg}");
        }
        assert!(!unreached_browser_error(
            "call: tabs.remove refused — tab 7 is not owned by this relay \
             (agent-created or adopted tabs only)"
        ));
        assert!(!unreached_browser_error("Element not found"));
    }
}
