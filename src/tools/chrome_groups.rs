//! What a browser step leaves behind in Chrome's tab groups: the agent's group is named and
//! collapsed, and the command line's own tabs are kept out of it.
//!
//! chrome-use opens every tab it creates in the browser's tab group for that session's project (`✦
//! <project>`), and adding a tab to a group expands it. Each frontend leaves its groups collapsed
//! afterwards: [`settle`] after an agent's step (collapse, then name the group through chrome-use's
//! own `session name` — the one naming path, since it moves the project record the next agent tab
//! is placed by), [`leave_command_line_tabs`] after a command-line step that created a tab, and
//! [`collapse_own_groups`] after any other one.
//!
//! Only [`settle`] answers a [`Note`]; the tails are silent. The verbs covered are `open` (its tabs
//! read before the step) and `click` (its reply names the tab).

use super::chrome_daemon::{NoVerdict, run_cli_json_at};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, Instant};

/// The agent's tab-group label, mark included; chrome-use may append a suffix, so match the prefix.
const AGENT_GROUP_TITLE: &str = "✦ agents";

const PROJECT_MARK: &str = "✦ ";

/// The budget one stage of a tail's chrome-use calls shares: cosmetic work riding a step's return
/// costs a bounded wait, never the step.
const TAIL_BUDGET: Duration = Duration::from_secs(5);

const CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// A tail's trouble as the Issues view keys it — the failing leg's own reason plus the line the
/// owner reads. Only [`settle`] answers one.
pub(crate) struct Note {
    pub(crate) reason: &'static str,
    pub(crate) detail: String,
}

const TABS_UNREAD_REASON: &str = "chrome-tabs:tabs-unread";
const GROUP_NOT_COLLAPSED_REASON: &str = "chrome-tabs:group-not-collapsed";
const GROUP_NOT_NAMED_REASON: &str = "chrome-tabs:agent-group-not-named";

pub(crate) enum Opened<'a> {
    Baseline(&'a BTreeSet<i64>),
    Tab(&'a str),
}

/// Leave the agent's tab group named and collapsed after one step; answers the first leg that did
/// not work.
pub(crate) async fn settle(cli: &Path, session: &str) -> Option<Note> {
    let tabs = match own_rows(cli, session).await {
        Ok(tabs) => tabs,
        Err(reason) => return answered(cli, session, Some(unread(&reason))).await,
    };
    // The collapse comes first and on its own budget: it is what the owner sees, so a slow naming
    // stage cannot cost it.
    let (mut trouble, states) = collapse_each(cli, session, groups_of(&tabs)).await;
    if let Some(group) = placement_group(&tabs)
        && let Some(state) = states.get(&group)
        && nameable(state)
        && let Some(detail) = name_group(cli, session).await
    {
        trouble.get_or_insert(Note {
            reason: GROUP_NOT_NAMED_REASON,
            detail,
        });
    }
    answered(cli, session, trouble).await
}

/// Leave a command-line step's own tab as an ordinary tab: taken out of the group, with this
/// session's groups collapsed again. Silent by design.
pub(crate) async fn leave_command_line_tabs(cli: &Path, session: &str, opened: Opened<'_>) {
    let Ok(tabs) = own_rows(cli, session).await else {
        return;
    };
    // The collapse only needs the listing; the move needs the created-row decision too, so a
    // refused answer costs the move, never the collapse.
    let groups = groups_of(&tabs);
    let targets: Vec<OwnTab> = match opened {
        Opened::Baseline(before) => created_of(tabs)
            .unwrap_or_default()
            .into_iter()
            .filter(|tab| tab.group.is_some() && !before.contains(&tab.tab))
            .collect(),
        // The reply names the tab, so this leg needs no ownership answer: only the relay's word
        // that it was adopted keeps it where it is.
        Opened::Tab(id) => tabs
            .into_iter()
            .filter(|tab| tab.group.is_some() && tab.session_tab.as_deref() == Some(id))
            .filter(|tab| tab.created != Some(false))
            .collect(),
    };
    if !targets.is_empty() {
        ungroup(cli, session, &targets, Instant::now() + TAIL_BUDGET).await;
    }
    collapse_each(cli, session, groups).await;
}

/// Leave the groups of a named-session command-line step collapsed, as the command always has;
/// runs after the envelope, so its reads cost the caller nothing.
pub(crate) async fn collapse_own_groups(cli: &Path, session: &str) {
    let Ok(tabs) = own_rows(cli, session).await else {
        return;
    };
    collapse_each(cli, session, groups_of(&tabs)).await;
}

/// The tabs a session has created itself, for an `open` step's baseline: `None` when the answer
/// could not be read or named no ownership decision.
pub(crate) async fn created_tabs(cli: &Path, session: &str) -> Option<BTreeSet<i64>> {
    let tabs = own_rows(cli, session).await.ok()?;
    Some(
        created_of(tabs)
            .ok()?
            .into_iter()
            .map(|tab| tab.tab)
            .collect(),
    )
}

async fn own_rows(cli: &Path, session: &str) -> Result<Vec<OwnTab>, NoVerdict> {
    list(cli, session, Instant::now() + TAIL_BUDGET).await
}

fn unread(reason: &NoVerdict) -> Note {
    Note {
        reason: TABS_UNREAD_REASON,
        detail: format!("the step's own tabs could not be read: {}", reason.text()),
    }
}

/// [`settle`]'s answer: the trouble it met, unless the browser side has no `extension call` door at
/// all (an extension absent, disabled or older) — a fact about the host whose once-only issue the
/// release sweep files, so no step repeats it.
async fn answered(cli: &Path, session: &str, trouble: Option<Note>) -> Option<Note> {
    let trouble = trouble?;
    let doorless = crate::tools::chrome_tabs::ownership_door_missing(
        cli,
        session,
        Instant::now() + CALL_TIMEOUT,
    )
    .await;
    (!doorless).then_some(trouble)
}

/// Collapse every group in `groups` that is not collapsed, reading each first so a group the
/// browser no longer has is nothing to do. Answers the first trouble and the state read.
async fn collapse_each(
    cli: &Path,
    session: &str,
    groups: Vec<i64>,
) -> (Option<Note>, BTreeMap<i64, GroupState>) {
    let deadline = Instant::now() + TAIL_BUDGET;
    let mut trouble = None;
    let mut states = BTreeMap::new();
    for group in groups {
        let state = match group_state(cli, session, group, deadline).await {
            Ok(Some(state)) => state,
            Ok(None) => continue,
            Err(detail) => {
                trouble.get_or_insert(Note {
                    reason: GROUP_NOT_COLLAPSED_REASON,
                    detail,
                });
                continue;
            }
        };
        if !state.collapsed
            && let Some(detail) = write_collapsed(cli, session, group, deadline).await
        {
            trouble.get_or_insert(Note {
                reason: GROUP_NOT_COLLAPSED_REASON,
                detail,
            });
        }
        states.insert(group, state);
    }
    (trouble, states)
}

/// Whether the group still needs the name. Only a group chrome-use minted is renamed — its project
/// groups carry [`PROJECT_MARK`], while the owner's keep their title; one titled after its session
/// is older chrome-use's per-session group.
fn nameable(state: &GroupState) -> bool {
    match state.title.as_deref() {
        Some(title) => title.starts_with(PROJECT_MARK) && !title.starts_with(AGENT_GROUP_TITLE),
        None => true,
    }
}

/// Name the agent's group through chrome-use's own `session name` — the only naming path, because
/// it moves the project record the next agent tab is placed by. Its verdict is read too: an
/// extension that cannot retitle an open group accepts the label without renaming.
async fn name_group(cli: &Path, session: &str) -> Option<String> {
    match call(
        cli,
        session,
        &["session", "name", AGENT_GROUP_TITLE],
        Instant::now() + TAIL_BUDGET,
    )
    .await
    {
        Ok(answer) => match renamed(&answer) {
            Some(true) => None,
            Some(false) => Some(format!(
                "the browser did not rename the agent group to {AGENT_GROUP_TITLE}"
            )),
            None => Some(
                "the browser's answer to naming the agent group carried no readable verdict"
                    .to_string(),
            ),
        },
        Err(reason) => Some(format!(
            "the agent group could not be named: {}",
            reason.text()
        )),
    }
}

/// chrome-use's own verdict on a `session name` call (`renamedExistingGroup`); `None` when the
/// answer does not say.
fn renamed(answer: &Value) -> Option<bool> {
    answer
        .get("renamedExistingGroup")
        .or_else(|| answer.pointer("/data/renamedExistingGroup"))
        .and_then(Value::as_bool)
}

/// Write `collapsed: true` on `group`, answering the first reason the write did not take; a
/// refusal is answered, never raised.
async fn write_collapsed(
    cli: &Path,
    session: &str,
    group: i64,
    deadline: Instant,
) -> Option<String> {
    let args = json!([group, { "collapsed": true }]).to_string();
    let envelope = match call(
        cli,
        session,
        &["extension", "call", "tabGroups.update", &args],
        deadline,
    )
    .await
    {
        Ok(envelope) => envelope,
        Err(reason) => {
            return Some(format!(
                "group {group} could not be collapsed: {}",
                reason.text()
            ));
        }
    };
    match group_state_of(&envelope) {
        Ok(state) if !state.collapsed => Some(format!(
            "group {group} did not report collapsed after the write"
        )),
        Ok(_) => None,
        Err(reason) => Some(format!(
            "group {group}'s collapsed state carried no readable answer: {}",
            reason.text()
        )),
    }
}

/// Take the tabs a step created out of their groups; best-effort, a refusal leaves them grouped.
async fn ungroup(cli: &Path, session: &str, opened: &[OwnTab], deadline: Instant) {
    let ids: Vec<i64> = opened.iter().map(|tab| tab.tab).collect();
    let args = json!([ids]).to_string();
    let _ = call(
        cli,
        session,
        &["extension", "call", "tabs.ungroup", &args],
        deadline,
    )
    .await;
}

/// One `tab list --all` row this session owns: the Chrome tab id, the session's own id, its group,
/// and the relay's word for how the session came by it.
struct OwnTab {
    tab: i64,
    session_tab: Option<String>,
    group: Option<i64>,
    created: Option<bool>,
}

/// The rows of an answer that belong to THIS session — the owner's and other sessions' never count.
fn own_tabs(envelope: &Value) -> Result<Vec<OwnTab>, NoVerdict> {
    envelope
        .pointer("/data/browserTabs")
        .and_then(Value::as_array)
        .ok_or(NoVerdict::Unreadable)?
        .iter()
        .filter(|row| row.pointer("/owner/kind").and_then(Value::as_str) == Some("self"))
        .map(own_tab)
        .collect()
}

/// One owned row: the id the door takes, the group it sits in (`-1` is Chrome's ungrouped
/// spelling), and whether the relay says this session created it.
fn own_tab(row: &Value) -> Result<OwnTab, NoVerdict> {
    let tab = crate::chrome::contract::tab_id_of(row).ok_or(NoVerdict::Unreadable)?;
    let group = match row.get("groupId") {
        None | Some(Value::Null) => None,
        Some(id) => Some(id.as_i64().ok_or(NoVerdict::Unreadable)?),
    }
    .filter(|id| *id >= 0);
    let created = match row.get("ownership").and_then(Value::as_str) {
        Some("created") => Some(true),
        Some(_) => Some(false),
        None => None,
    };
    Ok(OwnTab {
        tab,
        session_tab: row.get("tabId").and_then(Value::as_str).map(String::from),
        group,
        created,
    })
}

fn created_of(tabs: Vec<OwnTab>) -> Result<Vec<OwnTab>, NoVerdict> {
    let mut created = Vec::new();
    for tab in tabs {
        match tab.created {
            Some(true) => created.push(tab),
            Some(false) => {}
            None => return Err(NoVerdict::Unreadable),
        }
    }
    Ok(created)
}

fn placement_group(tabs: &[OwnTab]) -> Option<i64> {
    let says_created = tabs.iter().any(|tab| tab.created == Some(true));
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for tab in tabs {
        if let Some(group) = tab.group
            && (!says_created || tab.created == Some(true))
        {
            *counts.entry(group).or_default() += 1;
        }
    }
    // The most common group; a tie goes to the lower id.
    let mut best: Option<(usize, i64)> = None;
    for (group, count) in counts {
        if best.is_none_or(|(top, _)| count > top) {
            best = Some((count, group));
        }
    }
    best.map(|(_, group)| group)
}

fn groups_of(tabs: &[OwnTab]) -> Vec<i64> {
    tabs.iter()
        .filter_map(|tab| tab.group)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

struct GroupState {
    title: Option<String>,
    collapsed: bool,
}

fn group_state_of(envelope: &Value) -> Result<GroupState, NoVerdict> {
    let result = envelope
        .pointer("/data/result")
        .ok_or(NoVerdict::Unreadable)?;
    Ok(GroupState {
        title: result
            .get("title")
            .and_then(Value::as_str)
            .map(String::from),
        collapsed: result
            .get("collapsed")
            .and_then(Value::as_bool)
            .ok_or(NoVerdict::Unreadable)?,
    })
}

/// Ask the relay what `group` is right now: `None` when the browser no longer has it, and `Err` for
/// every other answer, a refusal included.
async fn group_state(
    cli: &Path,
    session: &str,
    group: i64,
    deadline: Instant,
) -> Result<Option<GroupState>, String> {
    let id = group.to_string();
    let unreadable = |reason: &NoVerdict| {
        format!(
            "group {group}'s live state could not be read: {}",
            reason.text()
        )
    };
    let envelope = match call(
        cli,
        session,
        &["extension", "call", "tabGroups.get", &id],
        deadline,
    )
    .await
    {
        Ok(envelope) => envelope,
        Err(reason) if group_gone(&reason) => return Ok(None),
        Err(reason) => return Err(unreadable(&reason)),
    };
    group_state_of(&envelope)
        .map(Some)
        .map_err(|reason| unreadable(&reason))
}

/// Whether a refused `tabGroups.get` is the browser saying the group is gone: `tabGroups.get: No
/// group with id: <id>`.
fn group_gone(reason: &NoVerdict) -> bool {
    matches!(reason, NoVerdict::Reported(msg) if msg.contains("No group with id"))
}

async fn list(cli: &Path, session: &str, deadline: Instant) -> Result<Vec<OwnTab>, NoVerdict> {
    own_tabs(&call(cli, session, &["tab", "list", "--all"], deadline).await?)
}

async fn call(
    cli: &Path,
    session: &str,
    args: &[&str],
    deadline: Instant,
) -> Result<Value, NoVerdict> {
    let timeout =
        super::chrome_tabs::spawn_budget(deadline, CALL_TIMEOUT).ok_or(NoVerdict::TimedOut)?;
    run_cli_json_at(cli, args, Some(session), timeout).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn own(tab: i64, group: Option<i64>, created: Option<bool>) -> OwnTab {
        OwnTab {
            tab,
            session_tab: Some(format!("t{tab}")),
            group,
            created,
        }
    }

    /// Only THIS session's grouped tabs are read: the owner's, another session's and ungrouped ones
    /// (`groupId` absent, null or `-1`) are never part of a tail's answer, and a row of ours the
    /// answer cannot place refuses the whole answer rather than hiding a group.
    #[test]
    fn only_this_sessions_own_tabs_are_read() {
        let envelope = json!({
            "data": { "browserTabs": [
                {"chromeTabId": 1, "tabId": "t1", "groupId": 7, "owner": {"kind": "self"}},
                {"chromeTabId": 2, "tabId": "t2", "groupId": 7, "owner": {"kind": "self"}},
                {"chromeTabId": 3, "groupId": 9, "owner": {"kind": "user"}},
                {"chromeTabId": 4, "groupId": 11, "owner": {"kind": "session", "session": "other"}},
                {"chromeTabId": 5, "owner": {"kind": "self"}},
                {"handle": "chrome-tab:6", "groupId": 9, "owner": {"kind": "self"}},
                {"chromeTabId": 7, "groupId": -1, "owner": {"kind": "self"}},
                {"chromeTabId": 8, "groupId": null, "owner": {"kind": "self"}}
            ]}
        });
        let tabs = own_tabs(&envelope).expect("readable");
        assert_eq!(groups_of(&tabs), [7, 9]);
        let ids: Vec<(i64, Option<&str>)> = tabs
            .iter()
            .map(|tab| (tab.tab, tab.session_tab.as_deref()))
            .collect();
        assert_eq!(
            ids,
            [
                (1, Some("t1")),
                (2, Some("t2")),
                (5, None),
                (6, None),
                (7, None),
                (8, None)
            ]
        );

        for unreadable in [
            json!({ "data": {} }),
            json!({ "data": { "browserTabs": [
                {"chromeTabId": 1, "groupId": "7", "owner": {"kind": "self"}}
            ]}}),
        ] {
            assert!(matches!(own_tabs(&unreadable), Err(NoVerdict::Unreadable)));
        }
    }

    /// The rows a command-line tail may move are exactly the tabs THIS session created; a created
    /// row with no usable id refuses the answer.
    #[test]
    fn created_rows_are_this_sessions_own_and_nothing_else() {
        let envelope = json!({
            "data": { "browserTabs": [
                {"chromeTabId": 1, "groupId": 7, "owner": {"kind": "self"}, "ownership": "created"},
                {"chromeTabId": 2, "owner": {"kind": "self"}, "ownership": "created"},
                {"chromeTabId": 3, "groupId": -1, "owner": {"kind": "self"}, "ownership": "created"},
                {"handle": "chrome-tab:4", "groupId": 7, "owner": {"kind": "self"}, "ownership": "created"},
                {"chromeTabId": 5, "groupId": 7, "owner": {"kind": "self"}, "ownership": "adopted"},
                {"chromeTabId": 6, "groupId": 9, "owner": {"kind": "user"}},
                {"chromeTabId": 7, "groupId": 11, "owner": {"kind": "session", "session": "other"}}
            ]}
        });
        let created = created_of(own_tabs(&envelope).expect("readable")).expect("readable");
        let named: Vec<(i64, Option<i64>)> =
            created.iter().map(|tab| (tab.tab, tab.group)).collect();
        assert_eq!(named, [(1, Some(7)), (2, None), (3, None), (4, Some(7))]);

        for unreadable in [
            json!({ "data": {} }),
            json!({ "data": { "browserTabs": [
                {"chromeTabId": 1, "owner": {"kind": "self"}}
            ]}}),
            json!({ "data": { "browserTabs": [
                {"groupId": 7, "owner": {"kind": "self"}, "ownership": "created"}
            ]}}),
        ] {
            assert!(matches!(
                own_tabs(&unreadable).and_then(created_of),
                Err(NoVerdict::Unreadable)
            ));
        }
    }

    /// A placement is where most of the session's created tabs sit: a tie goes to the lower id.
    #[test]
    fn a_sessions_placement_is_the_group_most_created_tabs_sit_in() {
        let tabs = [
            own(1, Some(7), Some(true)),
            own(2, Some(7), Some(true)),
            own(3, Some(9), Some(true)),
            own(4, Some(4), Some(false)),
        ];
        assert_eq!(placement_group(&tabs), Some(7));

        let tie = [own(1, Some(7), Some(true)), own(2, Some(3), Some(true))];
        assert_eq!(placement_group(&tie), Some(3));

        let older_relay = [
            own(1, None, None),
            own(2, Some(5), None),
            own(3, Some(5), None),
        ];
        assert_eq!(placement_group(&older_relay), Some(5));

        assert_eq!(placement_group(&[own(1, None, Some(true))]), None);
    }
}
