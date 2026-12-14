//! The `show_tab` tool: raise the browser tab the admin's Assistant is working in.
//!
//! That Assistant drives the owner's real browser through `mahbot chrome --session <name>`, and its
//! tab can sit among dozens across several profiles; this raises it in front of the owner's windows
//! and answers the profile, page title and address to pass on.
//!
//! Admin-Assistant-only by toolset construction, like `computer`: no role check here, and
//! [`crate::Role::tools`] offers it only in the admin's branch. Deliberately absent from the
//! `chrome` tool (which reaches guest workspaces and knows no person) and from `mahbot chrome`.
//!
//! chrome-use's `bringToFront` claims success optimistically, so the raise is verified against the
//! browser: the tab in front must be the session's, matched by Chrome tab id, in the focused
//! window. Evidence that cannot settle it is unconfirmed — never "raised", never "not raised".
//!
//! `keep` leaves the raised tab with the owner — out of the session's group and unowned — so the
//! turn's end, later collapsing and session expiry cannot close it. It is asked after every raise
//! except the one the browser reports as not brought forward, so a tab the person may be looking at
//! is never closed under their eyes. A tab an earlier raise left with the owner is re-adopted by
//! its exact handle, never by a loose match.
//!
//! Every ordinary outcome is an answer, never an error.

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use async_trait::async_trait;
use serde_json::{Value, json};

use crate::Workspace;
use crate::chrome::contract::ChromeResponse;
use crate::chrome::profile::{self, Profile};
use crate::chrome::{is_blank_page_url, is_protected_session, physical_session_name};
use crate::tools::Tool;
use crate::tools::chrome_daemon::{NoVerdict, cli_path, run_cli_json_at};

const CALL_TIMEOUT: Duration = Duration::from_secs(15);

/// One action for the owner, so its probes share this deadline rather than each spending a full
/// bound: the session list, the profile read, both tab lists, the raise, the verification reads
/// (twice over after [`SETTLE`]) and `keep`.
const ACTION_BUDGET: Duration = Duration::from_secs(60);

/// Grace before a "not raised" verdict: a window activation can land just after the helper's reply.
const SETTLE: Duration = Duration::from_millis(200);

fn probe_bound(deadline: Instant) -> Option<Duration> {
    super::chrome_tabs::spawn_budget(deadline, CALL_TIMEOUT)
}

const ASK_FOR_SESSION: &str = "Nothing was raised: name the session you are working in — the same \
     name you gave `mahbot chrome --session`.";
const NO_HELPER: &str = "Nothing was raised: chrome-use is not available on this machine.";
const UNANSWERED: &str = "Nothing was raised: the browser did not answer, so the session's tab is \
     unknown.";
const NOT_RAISED: &str = "The window was not raised.";
const RAISED: &str = "Raised the tab in front of the owner's other windows.";
const UNCONFIRMED: &str = "The browser did not confirm the window came to the front.";
const KEEP_NOTE: &str = "The tab may still be closed when the session ends: chrome-use did not keep \
     it open.";

fn refused(session: &str, reason: &str) -> String {
    format!("Nothing was raised: session \"{session}\" {reason}.")
}

pub(crate) struct ShowTabTool;

#[async_trait]
impl Tool for ShowTabTool {
    fn name(&self) -> &'static str {
        "show_tab"
    }

    fn is_advertised(&self) -> bool {
        super::chrome_daemon::is_advertised()
    }

    fn parameters_schema(&self) -> Value {
        super::tool_params_schema(
            &json!({
                "session": {
                    "type": "string",
                    "description": "The session name you gave `mahbot chrome --session` — the \
                                    session whose tab should be raised."
                }
            }),
            &["session"],
        )
    }

    async fn execute(&self, _ws: &Workspace, args: Value) -> Result<String> {
        let Some(name) = args
            .get("session")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
        else {
            return Ok(render(ASK_FOR_SESSION, None, None, None));
        };
        if is_protected_session(name) {
            let reason = "belongs to another agent, and only your own can be raised";
            return Ok(render(&refused(name, reason), None, None, None));
        }
        let Some(cli) = cli_path() else {
            return Ok(render(NO_HELPER, None, None, None));
        };
        let deadline = Instant::now() + ACTION_BUDGET;
        let session = physical_session_name(name);
        match run_cli_json_at(&cli, &["session", "list"], None, CALL_TIMEOUT).await {
            Ok(envelope) if ChromeResponse::from_value(&envelope).lists_session(&session) => {}
            Ok(_) => {
                let pinned = pinned_profile(&session);
                let reason = "is not running";
                return Ok(render(&refused(name, reason), pinned.as_ref(), None, None));
            }
            Err(_) => {
                let pinned = pinned_profile(&session);
                return Ok(render(UNANSWERED, pinned.as_ref(), None, None));
            }
        }
        let profile = known_profile(&cli, &session, deadline).await;
        let row = match session_tab(&cli, &session, deadline).await {
            SessionTab::Row(row) => row,
            SessionTab::NoTab => {
                let reason = "has no tab to raise";
                return Ok(render(&refused(name, reason), profile.as_ref(), None, None));
            }
            SessionTab::Unread => return Ok(render(UNANSWERED, profile.as_ref(), None, None)),
        };
        if tab_is_gone(&row) {
            let reason = "was working in a tab that is no longer open";
            return Ok(render(
                &refused(name, reason),
                profile.as_ref(),
                Some(&row),
                None,
            ));
        }
        if page_is_blank(&row) {
            let reason = "has no page open to raise";
            return Ok(render(&refused(name, reason), profile.as_ref(), None, None));
        }
        let browser = browser_tab(&cli, &session, &row.target_id, deadline).await;
        let verdict = match raise_tab(&cli, &session, browser.as_ref(), deadline).await {
            Raise::Reported => verification(&cli, &session, browser.as_ref(), deadline).await,
            Raise::Refused => Verification::NotRaised,
            Raise::Unsettled => Verification::Unconfirmed,
        };
        // Only a raise known to have failed is left to the session's cleanup; anything else is
        // handed to the owner, because a tab closing while the person may be looking at it is the
        // worse error.
        let note = if verdict == Verification::NotRaised {
            None
        } else {
            keep_for_owner(&cli, &session, deadline).await
        };
        Ok(render(
            verdict.text(),
            profile.as_ref(),
            Some(&row),
            note.as_deref(),
        ))
    }
}

/// `success` is only a claim to check; a failed, timed-out or unreadable probe is no verdict at
/// all.
#[derive(Debug, PartialEq, Eq)]
enum Raise {
    Reported,
    Refused,
    Unsettled,
}

#[must_use]
fn raise_outcome(result: &Result<Value, NoVerdict>) -> Raise {
    match result {
        Ok(_) => Raise::Reported,
        Err(NoVerdict::Reported(_)) => Raise::Refused,
        Err(_) => Raise::Unsettled,
    }
}

/// A tab an earlier raise left with the owner is re-adopted by its exact handle and activated,
/// `--force` overriding the refusal to take the front from another session's tab.
async fn raise_tab(
    cli: &Path,
    session: &str,
    browser: Option<&BrowserTab>,
    deadline: Instant,
) -> Raise {
    let Some(bound) = probe_bound(deadline) else {
        return Raise::Unsettled;
    };
    let brought = run_cli_json_at(cli, &["bringToFront"], Some(session), bound).await;
    let refusal = raise_outcome(&brought);
    if refusal != Raise::Refused {
        return refusal;
    }
    let Some(browser) = browser else {
        return Raise::Refused;
    };
    let Some(bound) = probe_bound(deadline) else {
        return Raise::Unsettled;
    };
    let adopted = run_cli_json_at(
        cli,
        &["tab", "adopt", &browser.handle, "--activate", "--force"],
        Some(session),
        bound,
    )
    .await;
    raise_outcome(&adopted)
}

/// Both must name the exact tab, never a match on title or address.
struct BrowserTab {
    tab_id: i64,
    handle: String,
}

async fn browser_tab(
    cli: &Path,
    session: &str,
    target_id: &str,
    deadline: Instant,
) -> Option<BrowserTab> {
    if target_id.is_empty() {
        return None;
    }
    let bound = probe_bound(deadline)?;
    let envelope = run_cli_json_at(cli, &["tab", "list", "--all"], Some(session), bound)
        .await
        .ok()?;
    browser_tab_of(&envelope, target_id)
}

/// Matched by the exact target id, so neither the adoption nor the confirmation can land on another
/// tab. `None` when the answer lacks the row, and for a tab the relay gives no Chrome id and
/// handle — its target id cannot be matched against the browser's own list.
#[must_use]
fn browser_tab_of(envelope: &Value, target_id: &str) -> Option<BrowserTab> {
    let row = envelope
        .pointer("/data/browserTabs")?
        .as_array()?
        .iter()
        .find(|row| row.get("targetId").and_then(Value::as_str) == Some(target_id))?;
    Some(BrowserTab {
        tab_id: crate::chrome::contract::tab_id_of(row)?,
        handle: row.get("handle").and_then(Value::as_str)?.to_string(),
    })
}

/// A failed read is not "no tab": the answer must not turn an unanswered browser into a claim.
#[derive(Debug, PartialEq, Eq)]
enum SessionTab {
    Row(TabRow),
    NoTab,
    Unread,
}

async fn session_tab(cli: &Path, session: &str, deadline: Instant) -> SessionTab {
    let Some(bound) = probe_bound(deadline) else {
        return SessionTab::Unread;
    };
    match run_cli_json_at(cli, &["tab", "list"], Some(session), bound).await {
        Ok(envelope) => session_tab_of(&envelope),
        Err(_) => SessionTab::Unread,
    }
}

/// The row the relay marks `active`; without a relay the single listed tab is taken, never guessed
/// among several.
#[must_use]
fn session_tab_of(envelope: &Value) -> SessionTab {
    let Some(rows) = envelope.pointer("/data/tabs").and_then(Value::as_array) else {
        return SessionTab::Unread;
    };
    let active = rows
        .iter()
        .find(|row| row.get("active").and_then(Value::as_bool) == Some(true));
    let single = match rows.as_slice() {
        [only] => Some(only),
        _ => None,
    };
    active
        .or(single)
        .map_or(SessionTab::NoTab, |row| SessionTab::Row(TabRow::of(row)))
}

/// `keep` for the raised tab, so it outlives the session. Asked whatever the row reported — a tab
/// the session did not create answers `wasOwned: false` with no effect, and a re-adoption makes a
/// kept tab the session's own again. A refusal or an unasked `keep` becomes one honest note, never
/// a failed raise.
async fn keep_for_owner(cli: &Path, session: &str, deadline: Instant) -> Option<String> {
    let Some(bound) = probe_bound(deadline) else {
        return Some(KEEP_NOTE.to_string());
    };
    run_cli_json_at(cli, &["keep"], Some(session), bound)
        .await
        .err()
        .map(|_| KEEP_NOTE.to_string())
}

fn pinned_profile(session: &str) -> Option<Profile> {
    profile::pinned(session).profile().cloned()
}

/// The helper's serving report, else the recorded pin; `None` when neither answers.
async fn known_profile(cli: &Path, session: &str, deadline: Instant) -> Option<Profile> {
    let Some(bound) = probe_bound(deadline) else {
        return pinned_profile(session);
    };
    profile::of_session(cli, session, bound)
        .await
        .or_else(|| pinned_profile(session))
}

async fn extension_call(
    cli: &Path,
    session: &str,
    method: &str,
    args: &str,
    deadline: Instant,
) -> Option<Value> {
    let bound = probe_bound(deadline)?;
    run_cli_json_at(
        cli,
        &["extension", "call", method, args],
        Some(session),
        bound,
    )
    .await
    .ok()
}

/// No identity to check against means nothing to confirm, so such a tab is never passed off as
/// raised.
async fn verification(
    cli: &Path,
    session: &str,
    browser: Option<&BrowserTab>,
    deadline: Instant,
) -> Verification {
    let Some(browser) = browser else {
        return Verification::Unconfirmed;
    };
    let verdict = browser_verdict(cli, session, browser, deadline).await;
    if verdict != Verification::NotRaised {
        return verdict;
    }
    // Activation can land just after the helper's reply, so a "not raised" verdict is asked once
    // more.
    tokio::time::sleep(SETTLE).await;
    browser_verdict(cli, session, browser, deadline).await
}

async fn browser_verdict(
    cli: &Path,
    session: &str,
    browser: &BrowserTab,
    deadline: Instant,
) -> Verification {
    let fronts = extension_call(
        cli,
        session,
        "tabs.query",
        r#"{"active":true,"lastFocusedWindow":true}"#,
        deadline,
    )
    .await
    .and_then(|envelope| front_tabs(&envelope));
    let focused = extension_call(cli, session, "windows.getLastFocused", "{}", deadline)
        .await
        .and_then(|envelope| focused_window(&envelope));
    verify(browser, fronts, focused)
}

#[derive(Debug, PartialEq, Eq)]
struct TabRow {
    /// `Some(false)` means gone (a stale record); `None` means the relay could not be asked.
    relay_attached: Option<bool>,
    /// Matched against `tab list --all` to re-adopt a tab an earlier raise left with the owner.
    target_id: String,
    title: String,
    /// `None` when the row carries no address — which is not the same as a blank page.
    url: Option<String>,
}

impl TabRow {
    fn of(row: &Value) -> Self {
        let text = |key: &str| {
            row.get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string()
        };
        Self {
            relay_attached: row.get("relayAttached").and_then(Value::as_bool),
            target_id: text("targetId"),
            title: text("title"),
            url: row.get("url").and_then(Value::as_str).map(str::to_string),
        }
    }
}

/// Whether the tab the session points at is gone: `relayAttached: false`, never an absent key.
#[must_use]
fn tab_is_gone(row: &TabRow) -> bool {
    row.relay_attached == Some(false)
}

/// chrome-use titles a scratch tab `about:blank` and points it there, so the address decides.
#[must_use]
fn page_is_blank(row: &TabRow) -> bool {
    row.url.as_deref().is_some_and(is_blank_page_url)
}

/// A split view marks `active` per pane, so an answer can name more than one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrontTab {
    tab_id: i64,
    window_id: Option<i64>,
}

/// `None` when the answer carries no result array at all.
#[must_use]
fn front_tabs(envelope: &Value) -> Option<Vec<FrontTab>> {
    envelope
        .pointer("/data/result")?
        .as_array()?
        .iter()
        .map(|row| {
            Some(FrontTab {
                tab_id: row.get("id")?.as_i64()?,
                window_id: row.get("windowId").and_then(Value::as_i64),
            })
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FocusedWindow {
    id: i64,
    focused: bool,
}

#[must_use]
fn focused_window(envelope: &Value) -> Option<FocusedWindow> {
    let row = envelope.pointer("/data/result")?;
    Some(FocusedWindow {
        id: row.get("id")?.as_i64()?,
        focused: row.get("focused")?.as_bool()?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verification {
    Confirmed,
    Unconfirmed,
    NotRaised,
}

impl Verification {
    fn text(self) -> &'static str {
        match self {
            Self::Confirmed => RAISED,
            Self::Unconfirmed => UNCONFIRMED,
            Self::NotRaised => NOT_RAISED,
        }
    }
}

/// Only our tab in front, in the window reported as focused and frontmost, confirms the raise; a
/// reading that cannot settle it is [`Verification::Unconfirmed`].
#[must_use]
fn verify(
    browser: &BrowserTab,
    fronts: Option<Vec<FrontTab>>,
    focused: Option<FocusedWindow>,
) -> Verification {
    let (Some(fronts), Some(focused)) = (fronts, focused) else {
        return Verification::Unconfirmed;
    };
    let Some(front) = fronts.iter().find(|front| front.tab_id == browser.tab_id) else {
        // The browser answered, and its front tab is another one.
        return Verification::NotRaised;
    };
    match front.window_id {
        // Our tab is in front of some other window: the owner's window did not come forward.
        Some(window) if window != focused.id => Verification::NotRaised,
        Some(_) if !focused.focused => Verification::NotRaised,
        Some(_) => Verification::Confirmed,
        // Our tab is in front, but the answer gives no window to hold against the focused one.
        None => Verification::Unconfirmed,
    }
}

/// Display name and directory, or `unknown`.
#[must_use]
fn profile_text(profile: Option<&Profile>) -> String {
    profile.map_or_else(
        || "unknown".to_string(),
        |profile| format!("{} ({})", profile.display, profile.dir),
    )
}

/// One fact per line: the verdict, the profile (or `unknown`), the page when known, then a note.
#[must_use]
fn render(
    verdict: &str,
    profile: Option<&Profile>,
    row: Option<&TabRow>,
    note: Option<&str>,
) -> String {
    let mut out = String::from(verdict);
    out.push_str("\nProfile: ");
    out.push_str(&profile_text(profile));
    if let Some(row) = row {
        let title = row.title.trim();
        if !title.is_empty() {
            out.push_str("\nPage: ");
            out.push_str(title);
        }
        if let Some(url) = row
            .url
            .as_deref()
            .map(str::trim)
            .filter(|url| !url.is_empty())
        {
            out.push_str("\nAddress: ");
            out.push_str(url);
        }
    }
    if let Some(note) = note {
        out.push('\n');
        out.push_str(note);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tab_row(active: bool, title: &str, url: &str) -> Value {
        json!({
            "active": active,
            "relayAttached": true,
            "targetId": "HEX",
            "title": title,
            "url": url,
        })
    }

    fn tab_list(rows: &[Value]) -> Value {
        json!({"success": true, "data": {"tabs": rows}})
    }

    fn front_answer(fronts: &[(i64, i64)]) -> Value {
        json!({"success": true, "data": {"result": fronts.iter().map(|(tab, window)| json!({
            "id": tab,
            "windowId": window,
        })).collect::<Vec<_>>()}})
    }

    fn focused(id: i64, focused: bool) -> Value {
        json!({"success": true, "data": {"result": {
            "id": id,
            "focused": focused,
        }}})
    }

    fn identity() -> BrowserTab {
        BrowserTab {
            tab_id: 7,
            handle: "chrome-tab:7".to_string(),
        }
    }

    #[test]
    fn the_session_tab_is_the_active_row_and_an_unreadable_list_is_not_an_empty_session() {
        let answer = tab_list(&[
            tab_row(false, "Other", "https://other.example"),
            tab_row(true, "Docs", "https://docs.example/page"),
        ]);
        let SessionTab::Row(row) = session_tab_of(&answer) else {
            panic!("the active row is the session's tab");
        };
        assert_eq!(row.title, "Docs");
        assert_eq!(row.url.as_deref(), Some("https://docs.example/page"));
        assert!(!tab_is_gone(&row));

        // No active marker: a single listed tab is the one the session works in; several are not
        // guessed between.
        let unmarked = tab_row(false, "Docs", "https://docs.example");
        assert!(matches!(
            session_tab_of(&tab_list(std::slice::from_ref(&unmarked))),
            SessionTab::Row(_)
        ));
        assert_eq!(
            session_tab_of(&tab_list(&[unmarked.clone(), unmarked])),
            SessionTab::NoTab
        );
        assert_eq!(session_tab_of(&tab_list(&[])), SessionTab::NoTab);

        // A successful answer carrying no tab array is a failed read, never "no tab".
        assert_eq!(
            session_tab_of(&json!({"success": true})),
            SessionTab::Unread
        );
    }

    #[test]
    fn a_tab_is_gone_only_when_the_relay_says_so() {
        assert!(tab_is_gone(&TabRow::of(
            &json!({"targetId": "HEX", "relayAttached": false})
        )));
        // A direct-CDP row has no relay flag at all, which is not evidence of a closed tab.
        assert!(!tab_is_gone(&TabRow::of(&json!({"targetId": "HEX"}))));
    }

    #[test]
    fn the_tab_identity_comes_from_the_exact_row_and_needs_a_relay_handle() {
        let all = json!({"success": true, "data": {"browserTabs": [
            {"handle": "chrome-tab:1", "targetId": "OTHER"},
            {"chromeTabId": 2, "handle": "chrome-tab:2", "targetId": "HEX"},
        ]}});
        let found = browser_tab_of(&all, "HEX").expect("the exact row carries the identity");
        assert_eq!((found.tab_id, found.handle.as_str()), (2, "chrome-tab:2"));
        // No exact target id means no adoption: a URL or title match could land on another tab.
        assert!(browser_tab_of(&all, "docs.example").is_none());
        // A CDP handle is a target id, so the tab has no id to confirm against and no handle to
        // re-adopt by.
        let direct = json!({"success": true, "data": {"browserTabs": [{"handle": "ABC123", "targetId": "HEX"}]}});
        assert!(browser_tab_of(&direct, "HEX").is_none());
        assert!(browser_tab_of(&json!({"success": true}), "HEX").is_none());
    }

    #[test]
    fn the_raise_is_confirmed_only_by_our_own_tab_in_the_focused_window() {
        let browser = identity();
        let window = focused_window(&focused(3, true)).expect("a focused window must parse");
        let fronts = front_tabs(&front_answer(&[(7, 3)])).expect("a front answer must parse");
        assert_eq!(
            verify(&browser, Some(fronts), Some(window)),
            Verification::Confirmed
        );

        // A split view marks more than one tab active: ours may not come first.
        let split =
            front_tabs(&front_answer(&[(8, 3), (7, 3)])).expect("a front answer must parse");
        assert_eq!(
            verify(&browser, Some(split), Some(window)),
            Verification::Confirmed
        );

        // Another tab in front, even in the right window, is not our raise.
        let other = front_tabs(&front_answer(&[(8, 3)])).expect("a front answer must parse");
        assert_eq!(
            verify(&browser, Some(other), Some(window)),
            Verification::NotRaised
        );
        // Our tab in another window is not the owner's window coming forward.
        let elsewhere = front_tabs(&front_answer(&[(7, 4)])).expect("a front answer must parse");
        assert_eq!(
            verify(&browser, Some(elsewhere), Some(window)),
            Verification::NotRaised
        );
        // Our tab in front while the browser itself is behind another application.
        let behind = focused_window(&focused(3, false)).expect("a focused window must parse");
        let fronts = front_tabs(&front_answer(&[(7, 3)])).expect("a front answer must parse");
        assert_eq!(
            verify(&browser, Some(fronts), Some(behind)),
            Verification::NotRaised
        );
        // Our tab in front, but no window to hold against the focused one: the reading cannot
        // settle it.
        let windowless = front_tabs(&json!({"success": true, "data": {"result": [{"id": 7}]}}))
            .expect("a front answer must parse");
        assert_eq!(
            verify(&browser, Some(windowless), Some(window)),
            Verification::Unconfirmed
        );
    }

    #[tokio::test]
    async fn a_call_without_a_session_asks_for_one() {
        let ws = crate::workspace::test_ws("show-tab-missing");
        for args in [json!({}), json!({"session": "  "})] {
            let answer = ShowTabTool.execute(&ws, args).await.unwrap();
            assert!(answer.starts_with("Nothing was raised"), "{answer}");
            assert!(answer.contains("name the session"), "{answer}");
        }
    }

    #[tokio::test]
    async fn another_agents_session_is_refused_before_the_session_is_probed() {
        let ws = crate::workspace::test_ws("show-tab-protected");
        let answer = ShowTabTool
            .execute(&ws, json!({"session": "agent-tab-1"}))
            .await
            .unwrap();
        assert!(answer.contains("another agent"), "{answer}");
        // The gate runs before the live-session probe, which would answer "is not running" for this
        // name.
        assert!(!answer.contains("is not running"), "{answer}");
    }
}
