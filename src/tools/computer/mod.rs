//! Computer (GUI observe/act) tool for the admin's Assistant.
//!
//! The platform-agnostic core lives in [`core`]; [`linux`], [`macos`], [`windows`] and [`stub`]
//! implement the backend. All GUI actions are serialized through a process-wide lock. macOS privacy
//! grants belong to the terminal the daemon started from; Windows refuses elevated windows and
//! cannot reach the secure desktop.
//!
//! The agent-facing description is `src/prompt/tool/computer.md` plus the running platform's own
//! file ([`PLATFORM_DESCRIPTION`]); a caveat that matters only when a call goes wrong belongs in
//! the failure that raises it.
//!
//! # Identifiers last for the session
//!
//! `apps` and `windows` answer with opaque ids that later actions take as a target; an id names
//! that surface for the whole session, and a reset ([`end_session`]) or restart ends them. Every
//! use re-checks the surface: a gone one is `surface-gone`, an unknown id says so, and element refs
//! expire with the turn that minted them and are replaced by each fresh observation (including a
//! post-action one).
//!
//! # Bounded by the product, not the machine
//!
//! This process aborts on a failed allocation, so one [`core::CaptureBudget`] per capture call
//! bounds every pixel buffer, and every kept string is capped at [`core::MAX_VALUE_CHARS`].
//!
//! # Every argument is bounded, and no call waits forever
//!
//! Every [`ComputerAction`] argument is a value from a declared set or bounded by a range or cap,
//! checked before [`ACTION_LOCK`] is taken — so a bad call costs a round trip, never a wait behind
//! the lock, a capture or a permission prompt — and every accessibility exchange has a deadline
//! that still answers, naming the surface and whether anything was applied.
//!
//! # A session or desktop that cannot receive the call is refused
//!
//! A locked screen, a switched-away session and no interactive desktop fail with
//! `desktop-unavailable` — not `degraded`, whose retry guidance would loop in a state a retry
//! cannot fix; a window on a desktop nobody is looking at fails with `other-desktop`, because it
//! captures blank or stale and a point sent to it lands on the showing desktop. A platform that
//! cannot answer leaves the call as it was: a window is never refused on a guess.

mod core;
mod linux;
mod macos;
mod windows;
// Every other platform: the capability is absent, so the stub is never advertised.
#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
mod stub;

use self::core::{
    AppInfo, Backend, Capture, ElementAct, MouseButton, Region, ScrollDirection, TargetSpec,
};
use crate::util::{TOOL_OUTPUT_BUDGET_BYTES, UnwrapPoison};
use crate::{Tool, Workspace};
use anyhow::Context;
use async_trait::async_trait;
use serde::Deserialize;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::time::{Duration, Instant};
use strum::IntoEnumIterator;
use tracing::debug;

/// One computer tool call. All points/regions are normalized 0-1000 relative to the surface.
#[derive(Debug, Clone, Deserialize, Serialize, strum::EnumIter)]
#[serde(rename_all = "snake_case")]
enum ComputerAction {
    /// Read a surface: full observation (records it and mints refs), narrowed, or `changed`.
    Observe {
        target: Option<String>,
        #[serde(rename = "ref")]
        reference: Option<String>,
        depth: Option<usize>,
        kind: Option<String>,
        changed: Option<bool>,
        screenshot: Option<bool>,
        mark: Option<bool>,
    },
    Screenshot {
        target: Option<String>,
    },
    Zoom {
        target: Option<String>,
        region: Region,
    },
    // NOTE: `Apps`/`Cursor` must stay EMPTY STRUCT variants (`{}`): `{"apps": {}}` needs one.
    Apps {},
    Windows {
        app: Option<String>,
    },
    Click {
        target: Option<String>,
        #[serde(rename = "ref")]
        reference: Option<String>,
        x: Option<f64>,
        y: Option<f64>,
        button: Option<MouseButton>,
        double: Option<bool>,
        modifiers: Option<Vec<core::Modifier>>,
    },
    Type {
        text: String,
        target: Option<String>,
        #[serde(rename = "ref")]
        reference: Option<String>,
    },
    Press {
        keys: String,
    },
    Scroll {
        direction: ScrollDirection,
        amount: Option<u32>,
        target: Option<String>,
        x: Option<f64>,
        y: Option<f64>,
    },
    Drag {
        from: (f64, f64),
        to: (f64, f64),
        target: Option<String>,
    },
    Cursor {},
    Wait {
        seconds: f64,
    },
}

/// Canonical wire names for every [`ComputerAction`] variant.
static ACTION_WIRE_NAMES: LazyLock<Vec<String>> = LazyLock::new(|| {
    <ComputerAction as IntoEnumIterator>::iter()
        .map(|action| wire_name(&action))
        .collect()
});

fn wire_name(action: &ComputerAction) -> String {
    let v = serde_json::to_value(action).expect("ComputerAction serializes");
    match v {
        Value::String(s) => s,
        Value::Object(obj) => {
            assert_eq!(obj.len(), 1, "ComputerAction must serialize to one tag");
            obj.keys().next().expect("one tag").clone()
        }
        other => panic!("unexpected ComputerAction serialization: {other}"),
    }
}

const EXPECTED_ACTION_SHAPE: &str = "one of: {\"observe\":{\"target\":\"a1\"}}, \
    {\"observe\":{\"changed\":true}}, {\"observe\":{\"ref\":\"e3\",\"kind\":\"button\"}}, \
    {\"observe\":{\"target\":\"a1\",\"screenshot\":true,\"mark\":true}}, \
    {\"screenshot\":{\"target\":\"screen\"}}, \
    {\"zoom\":{\"target\":\"a1\",\"region\":[x0,y0,x1,y1]}}, {\"apps\":{}}, \
    {\"windows\":{\"app\":\"Safari\"}}, \
    {\"click\":{\"ref\":\"e3\"} or {\"x\":<0-1000>,\"y\":<0-1000>}}, \
    {\"type\":{\"text\":\"...\"}}, {\"press\":{\"keys\":\"cmd+shift+t\"}}, \
    {\"scroll\":{\"direction\":\"down\",\"amount\":3}}, \
    {\"drag\":{\"from\":[x,y],\"to\":[x,y]}}, {\"cursor\":{}}, {\"wait\":{\"seconds\":2}}";

/// Wheel ticks a `scroll` moves when `amount` is omitted.
const DEFAULT_SCROLL_AMOUNT: u32 = 3;

const MAX_WAIT_SECS: f64 = 10.0;

/// The modifiers a click names, one schema entry each — and the most a click may carry.
const MODIFIERS: [&str; 4] = ["cmd", "ctrl", "alt", "shift"];

/// One schema entry per [`ComputerAction`]: the schema and the checks read the same entries.
static ACTION_ENTRIES: LazyLock<Vec<Value>> = LazyLock::new(|| {
    vec![
        super::action_entry_schema(
            "observe",
            "Read a surface tree; optionally capture it and mark refs.",
            &[],
            &json!({
                "target": {"type": "string"},
                "ref": {"type": "string"},
                "depth": {"type": "integer", "minimum": 1, "maximum": core::MAX_TREE_DEPTH},
                "kind": {"type": "string"},
                "changed": {"type": "boolean"},
                "screenshot": {"type": "boolean"},
                "mark": {"type": "boolean"}
            }),
        ),
        super::action_entry_schema(
            "screenshot",
            "Capture a surface as an image.",
            &[],
            &json!({
                "target": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "zoom",
            "Capture a crop; [x0, y0, x1, y1] normalized.",
            &["region"],
            &json!({
                "target": {"type": "string"},
                "region": {"type": "array", "minItems": 4, "maxItems": 4, "items": {"type": "number"}}
            }),
        ),
        super::action_entry_schema("apps", "List applications.", &[], &json!({})),
        super::action_entry_schema(
            "windows",
            "List windows (all or one app).",
            &[],
            &json!({
                "app": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "click",
            "Click a ref or point.",
            &[],
            &json!({
                "target": {"type": "string"},
                "ref": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "double": {"type": "boolean"},
                "modifiers": {"type": "array", "maxItems": MODIFIERS.len(), "items": {"enum": MODIFIERS}}
            }),
        ),
        super::action_entry_schema(
            "type",
            "Set value or type into focus.",
            &["text"],
            &json!({
                "text": {"type": "string"},
                "target": {"type": "string"},
                "ref": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "press",
            "Press a key chord.",
            &["keys"],
            &json!({
                "keys": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "scroll",
            "Scroll, optionally at a point.",
            &["direction"],
            &json!({
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "amount": {"type": "integer", "minimum": 1, "maximum": core::MAX_SCROLL_AMOUNT},
                "target": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"}
            }),
        ),
        super::action_entry_schema(
            "drag",
            "Drag between points.",
            &["from", "to"],
            &json!({
                "from": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
                "to": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
                "target": {"type": "string"}
            }),
        ),
        super::action_entry_schema("cursor", "Report pointer position.", &[], &json!({})),
        super::action_entry_schema(
            "wait",
            "Pause (seconds).",
            &["seconds"],
            &json!({
                "seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_WAIT_SECS}
            }),
        ),
    ]
});

/// Refuse a field the action does not take: the schema declares `additionalProperties: false`.
fn check_action_fields(action_value: &Value) -> anyhow::Result<()> {
    let Some((name, payload)) = action_value.as_object().and_then(|o| o.iter().next()) else {
        return Ok(());
    };
    let Some(payload) = payload.as_object() else {
        return Ok(());
    };
    let Some(entry) = ACTION_ENTRIES
        .iter()
        .find(|entry| entry["properties"].get(name.as_str()).is_some())
    else {
        return Ok(());
    };
    let accepted = entry["properties"][name.as_str()]["properties"]
        .as_object()
        .map(|props| props.keys().map(String::as_str).collect::<Vec<_>>())
        .unwrap_or_default();
    let Some(extra) = payload.keys().find(|key| !accepted.contains(&key.as_str())) else {
        return Ok(());
    };
    anyhow::bail!(
        "{name} does not take '{extra}' — its arguments are: {}",
        if accepted.is_empty() {
            "none".to_string()
        } else {
            accepted.join(", ")
        }
    )
}

/// Check every argument before the lock is taken and before anything is captured or looked up.
fn validate_action(action: &ComputerAction) -> anyhow::Result<()> {
    match action {
        ComputerAction::Observe {
            target,
            reference,
            depth,
            kind,
            changed,
            screenshot,
            mark,
        } => {
            check_opt_arg("target", target.as_deref())?;
            check_observation(
                reference.as_deref(),
                *depth,
                kind.as_deref(),
                *changed,
                *screenshot,
                *mark,
            )?;
        }
        ComputerAction::Screenshot { target } => check_opt_arg("target", target.as_deref())?,
        ComputerAction::Zoom { target, region } => {
            check_opt_arg("target", target.as_deref())?;
            core::check_region(region)?;
        }
        ComputerAction::Apps {} | ComputerAction::Cursor {} => {}
        ComputerAction::Windows { app } => check_opt_arg("app", app.as_deref())?,
        ComputerAction::Click {
            target,
            reference,
            x,
            y,
            button,
            double,
            modifiers,
        } => check_click(
            target.as_deref(),
            reference.as_deref(),
            *x,
            *y,
            *button,
            *double,
            modifiers.as_deref(),
        )?,
        ComputerAction::Type {
            text,
            target,
            reference,
        } => {
            core::check_arg_len("text", text)?;
            check_opt_arg("target", target.as_deref())?;
            check_opt_arg("ref", reference.as_deref())?;
        }
        ComputerAction::Press { keys } => core::check_arg_len("keys", keys)?,
        ComputerAction::Scroll {
            amount,
            target,
            x,
            y,
            ..
        } => {
            core::check_scroll_amount(amount.unwrap_or(DEFAULT_SCROLL_AMOUNT))?;
            check_opt_arg("target", target.as_deref())?;
            if coord_pair(*x, *y, "scroll anchor")?.is_none() && target.is_some() {
                anyhow::bail!(
                    "scroll without x and y does not address a surface — the wheel goes to \
                     whatever is under the pointer; pass x and y to scroll the surface you \
                     name, or drop target"
                );
            }
        }
        ComputerAction::Drag { from, to, target } => {
            core::check_point("drag start", from.0, from.1)?;
            core::check_point("drag end", to.0, to.1)?;
            check_opt_arg("target", target.as_deref())?;
        }
        ComputerAction::Wait { seconds } => {
            if !seconds.is_finite() || *seconds <= 0.0 || *seconds > MAX_WAIT_SECS {
                anyhow::bail!("wait seconds must be in (0, {MAX_WAIT_SECS}] — got {seconds}");
            }
        }
    }
    Ok(())
}

/// The three arguments that narrow an observation, the one that replaces it with a change, and the
/// two that add a capture to a full observation.
fn check_observation(
    reference: Option<&str>,
    depth: Option<usize>,
    kind: Option<&str>,
    changed: Option<bool>,
    screenshot: Option<bool>,
    mark: Option<bool>,
) -> anyhow::Result<()> {
    check_opt_arg("ref", reference)?;
    check_opt_arg("kind", kind)?;
    if let Some(depth) = depth
        && !(1..=core::MAX_TREE_DEPTH).contains(&depth)
    {
        let max = core::MAX_TREE_DEPTH;
        anyhow::bail!("observe depth must be 1-{max} levels below the surface — got {depth}");
    }
    if changed.unwrap_or(false) && (reference.is_some() || depth.is_some() || kind.is_some()) {
        anyhow::bail!(
            "observe takes changed on its own: it answers what differs from the recorded look, \
             which a ref, depth or kind would narrow — drop them, or drop changed to look at \
             part of the tree"
        );
    }
    if mark == Some(true) && screenshot == Some(false) {
        anyhow::bail!(
            "observe takes mark with a screenshot — mark: true draws the refs onto the capture, \
             so screenshot cannot be false; drop screenshot or set it true"
        );
    }
    if (screenshot == Some(true) || mark == Some(true))
        && (reference.is_some() || depth.is_some() || kind.is_some() || changed.unwrap_or(false))
    {
        anyhow::bail!(
            "observe takes screenshot and mark on a full observation only — they capture the \
             whole surface, which ref, depth, kind or changed would narrow; drop them, or drop \
             screenshot/mark to narrow the tree"
        );
    }
    Ok(())
}

/// A click is one of two forms, and neither carries the other's arguments.
fn check_click(
    target: Option<&str>,
    reference: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
    button: Option<MouseButton>,
    double: Option<bool>,
    modifiers: Option<&[core::Modifier]>,
) -> anyhow::Result<()> {
    check_opt_arg("target", target)?;
    check_opt_arg("ref", reference)?;
    match (reference, x, y) {
        // An element press is one form: no button, second click or modifier.
        (Some(reference), None, None) => {
            if modifiers.is_some_and(|m| !m.is_empty())
                || button.is_some_and(|b| b != MouseButton::Left)
                || double.is_some_and(|d| d)
            {
                anyhow::bail!(
                    "click on element {reference} takes no button, double or modifiers beyond the \
                     plain left click — those belong to coordinate clicks; drop them, or drop ref \
                     and give x and y to click a point"
                );
            }
        }
        (Some(_), _, _) => anyhow::bail!(
            "click takes a ref or x/y, never both — drop x and y to click the element, or drop ref \
             to click the point"
        ),
        (None, Some(x), Some(y)) => {
            core::check_point("click point", x, y)?;
            check_modifiers(modifiers)?;
        }
        (None, x, y) => anyhow::bail!(
            "click needs a ref or both x and y — got {}",
            match (x, y) {
                (Some(_), None) => "x alone",
                (None, Some(_)) => "y alone",
                _ => "neither",
            }
        ),
    }
    Ok(())
}

/// A coordinate pair: both members, or neither — half a point names no position.
fn coord_pair(x: Option<f64>, y: Option<f64>, what: &str) -> anyhow::Result<Option<(f64, f64)>> {
    match (x, y) {
        (Some(x), Some(y)) => {
            core::check_point(what, x, y)?;
            Ok(Some((x, y)))
        }
        (None, None) => Ok(None),
        (Some(_), None) | (None, Some(_)) => {
            anyhow::bail!("{what} needs both x and y, or neither")
        }
    }
}

fn check_opt_arg(field: &str, value: Option<&str>) -> anyhow::Result<()> {
    value.map_or(Ok(()), |value| core::check_arg_len(field, value))
}

/// Refuse a modifier list longer than the modifiers there are.
fn check_modifiers(modifiers: Option<&[core::Modifier]>) -> anyhow::Result<()> {
    let Some(modifiers) = modifiers else {
        return Ok(());
    };
    if modifiers.len() > MODIFIERS.len() {
        anyhow::bail!(
            "click modifiers take at most {} entries, one for each of {} — got {}",
            MODIFIERS.len(),
            MODIFIERS.join(", "),
            modifiers.len()
        );
    }
    Ok(())
}

fn corrective_action_error(received: &Value) -> String {
    format!(
        "Invalid computer action arguments. Expected action to be {EXPECTED_ACTION_SHAPE}. \
         Received: {received}"
    )
}

/// Tolerant normalization: a tagged object, a flattened name, or a stringified JSON object.
fn normalize_action(action: Value, args: &Value) -> Result<(Value, Option<String>), String> {
    match action {
        Value::Object(map) if map.len() == 1 => {
            let (name, inner) = map.into_iter().next().expect("len == 1");
            if !ACTION_WIRE_NAMES.iter().any(|n| n == &name) {
                return Err(corrective_action_error(&json!({name: inner})));
            }
            if let Some(extra) = args
                .as_object()
                .and_then(|o| o.keys().find(|k| k.as_str() != "action"))
            {
                return Err(format!(
                    "unexpected argument '{extra}' beside the action — send the action and \
                     nothing else at the top level"
                ));
            }
            match inner {
                Value::Object(o) => Ok((json!({name: o}), None)),
                _ => Err(corrective_action_error(&json!({name: inner}))),
            }
        }
        Value::String(s) => {
            let s = s.trim();
            if s.starts_with('{') {
                let parsed: Value = serde_json::from_str(s)
                    .map_err(|_| corrective_action_error(&Value::String(s.to_string())))?;
                return normalize_action(parsed, args);
            }
            if ACTION_WIRE_NAMES.iter().any(|n| n == s) {
                return build_action_from_siblings(s, args);
            }
            Err(corrective_action_error(&Value::String(s.to_string())))
        }
        other => Err(corrective_action_error(&other)),
    }
}

fn build_action_from_siblings(name: &str, args: &Value) -> Result<(Value, Option<String>), String> {
    let Some(obj) = args.as_object() else {
        return Err(corrective_action_error(args));
    };
    let mut siblings = serde_json::Map::new();
    for (k, v) in obj {
        if k == "action" {
            continue;
        }
        siblings.insert(k.clone(), v.clone());
    }
    if let Some(payload) = siblings.remove(name) {
        let note = format!("sibling '{name}' object used as action payload");
        return match payload {
            Value::Object(o) => {
                if let Some(extra) = siblings.keys().next() {
                    return Err(format!(
                        "unexpected argument '{extra}' beside the '{name}' payload — send the \
                         payload or the flattened fields, not both"
                    ));
                }
                Ok((json!({name: o}), Some(note)))
            }
            _ => Err(corrective_action_error(&Value::Object(siblings))),
        };
    }
    Ok((
        json!({name: siblings}),
        Some(format!("flattened fields wrapped into {name} action")),
    ))
}

#[cfg(test)]
static TEST_BACKEND: LazyLock<std::sync::Mutex<Option<&'static dyn Backend>>> =
    LazyLock::new(|| std::sync::Mutex::new(None));

fn backend() -> &'static dyn Backend {
    #[cfg(test)]
    if let Some(backend) = *TEST_BACKEND.lock().unwrap_poison() {
        return backend;
    }
    #[cfg(target_os = "linux")]
    {
        &linux::LINUX_BACKEND
    }
    #[cfg(target_os = "macos")]
    {
        &macos::MACOS_BACKEND
    }
    #[cfg(target_os = "windows")]
    {
        &windows::WINDOWS_BACKEND
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        &stub::STUB_BACKEND
    }
}

/// Cheap, synchronous availability check for advertisement ([`Backend::is_supported`]).
pub(crate) fn is_advertised() -> bool {
    backend().is_supported()
}

type CaptureProbe = (Instant, bool);

static CAPTURE_CACHE: LazyLock<std::sync::Mutex<Option<CaptureProbe>>> =
    LazyLock::new(|| std::sync::Mutex::new(None));

/// TTL for a cached capture probe; an expired cache is treated as empty.
const CAPTURE_PROBE_TTL: Duration = Duration::from_secs(60);

/// Probe the capture channel and cache the result; `cached_capture_available()` reads it.
pub async fn warm_capture_probe() {
    let ok = backend().capture_available().await;
    set_capture_cache(ok);
}

fn set_capture_cache(ok: bool) {
    let mut guard = CAPTURE_CACHE.lock().unwrap_poison();
    *guard = Some((Instant::now(), ok));
}

/// Cached capture availability, or `None` when empty/expired (→ re-probe).
pub(crate) fn cached_capture_available() -> Option<bool> {
    let guard = CAPTURE_CACHE.lock().unwrap_poison();
    let (ts, ok) = guard.as_ref()?;
    if ts.elapsed() > CAPTURE_PROBE_TTL {
        return None;
    }
    Some(*ok)
}

/// Whether a still is known to work right now; unknown counts as no.
pub(crate) fn capture_known_available() -> bool {
    cached_capture_available() == Some(true)
}

static ACTION_LOCK: LazyLock<tokio::sync::Mutex<()>> =
    LazyLock::new(|| tokio::sync::Mutex::new(()));

/// The pending image of each agent (a screenshot, zoom or combined observation), keyed by
/// [`core::agent_key`].
static CAPTURES: LazyLock<std::sync::Mutex<HashMap<String, PathBuf>>> =
    LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// Drop the state one turn owns at run end: its pending capture and its last refs.
pub(crate) fn cleanup_turn_state(agent_key: &str) {
    CAPTURES.lock().unwrap_poison().remove(agent_key);
    core::cleanup_turn(agent_key);
}

/// End everything a reset session minted: its ids, its last surface, and macOS's window handles.
pub(crate) fn end_session(agent_key: &str) {
    core::end_session(agent_key);
    #[cfg(target_os = "macos")]
    macos::forget_agent_windows(agent_key);
}

/// The asset holding this platform's own half of the description; `None` for the stub.
const PLATFORM_DESCRIPTION: Option<&str> = if cfg!(target_os = "linux") {
    Some("tool/computer_linux.md")
} else if cfg!(target_os = "macos") {
    Some("tool/computer_macos.md")
} else if cfg!(target_os = "windows") {
    Some("tool/computer_windows.md")
} else {
    None
};

/// Tool for observing and acting on the local GUI via the OS accessibility channel.
#[derive(Default)]
pub(crate) struct ComputerTool;

#[async_trait]
impl Tool for ComputerTool {
    fn name(&self) -> &'static str {
        "computer"
    }

    /// The shared contract plus this platform's own half — one installation is one platform.
    fn description(&self) -> String {
        let mut sections = vec![crate::prompt::load_prompt("tool/computer.md")];
        if let Some(asset) = PLATFORM_DESCRIPTION {
            sections.push(crate::prompt::load_prompt(asset));
        }
        crate::tools::tool_reference::standing(
            self.name(),
            &sections
                .iter()
                .map(|s| s.trim_end())
                .collect::<Vec<_>>()
                .join("\n\n"),
        )
    }

    fn is_advertised(&self) -> bool {
        self::is_advertised()
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "description": "One action per call.",
                    "oneOf": Value::Array(ACTION_ENTRIES.clone()),
                }
            },
            "required": ["action"],
        })
    }

    async fn execute(&self, _ws: &Workspace, args: Value) -> anyhow::Result<String> {
        let action = prepare_action(&args).await?;
        let _lock = ACTION_LOCK.lock().await;
        run_action(&action).await
    }

    /// The tool's text is a real result, so annotations are appended rather than replacing it.
    async fn execute_with_payloads(
        &self,
        _ws: &crate::Workspace,
        args: serde_json::Value,
    ) -> anyhow::Result<crate::tools::ToolOutput> {
        let action = prepare_action(&args).await?;
        // The capture path is taken under the same lock that produced it: concurrent calls in one
        // round cannot attach each other's file.
        let (text, capture) = {
            let _lock = ACTION_LOCK.lock().await;
            let text = run_action(&action).await?;
            let capture = take_capture_path(&action);
            (text, capture)
        };
        let (text, image_payloads) = match capture {
            Some(path) => match capture_payload(&path).await {
                Ok(payload) => (text, vec![payload]),
                Err(e) => (
                    format!("{text}\nno image could be attached to this result: {e}"),
                    Vec::new(),
                ),
            },
            None => (text, Vec::new()),
        };
        Ok(crate::tools::ToolOutput {
            text,
            image_payloads,
            text_is_content: true,
            preserve_text: false,
        })
    }
}

/// Validate one call's arguments and desktop gate before the action lock is taken: a bad call
/// costs a round trip, never a wait behind another call.
async fn prepare_action(args: &Value) -> anyhow::Result<ComputerAction> {
    let action_value = args
        .get("action")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!(corrective_action_error(args)))?;
    let (action_value, normalized_note) =
        normalize_action(action_value, args).map_err(anyhow::Error::msg)?;
    if let Some(note) = normalized_note {
        super::log_normalization_note("computer", &note);
    }
    check_action_fields(&action_value)?;
    let action: ComputerAction = serde_json::from_value(action_value).map_err(|e| {
        anyhow::anyhow!(
            "Invalid computer action arguments. Expected action to be {EXPECTED_ACTION_SHAPE}. \
             Serde error: {e}"
        )
    })?;
    validate_action(&action)?;
    debug!(action = ?action, "computer action");
    if needs_desktop(&action) {
        ensure_interactive_desktop().await?;
    }
    Ok(action)
}

/// Run one validated action under [`ACTION_LOCK`]: dispatch, answer, stale refresh and the
/// post-action observation are one serialized call.
async fn run_action(action: &ComputerAction) -> anyhow::Result<String> {
    let result = match dispatch(action).await {
        Ok(delivered) => Ok(answer(delivered).await),
        Err(err) => {
            if let Some((target, reference)) = ref_action_target(action)
                && core::is_stale_element(&err)
            {
                Ok(refresh_stale_ref(target, reference, err).await)
            } else {
                Err(err)
            }
        }
    };
    // A failure that confirmed the surface gone drops the id, so the table follows only what
    // exists.
    if let Err(err) = &result {
        forget_confirmed_gone(action, err);
    }
    result.map_err(|e| framework_next_step(action, e))
}

/// An observation's effective `(screenshot, mark)` flags: `mark` implies a screenshot.
fn observe_capture_flags(screenshot: Option<bool>, mark: Option<bool>) -> (bool, bool) {
    let mark = mark.unwrap_or(false);
    (screenshot.unwrap_or(false) || mark, mark)
}

fn action_wants_image(action: &ComputerAction) -> bool {
    match action {
        ComputerAction::Screenshot { .. } | ComputerAction::Zoom { .. } => true,
        ComputerAction::Observe {
            screenshot, mark, ..
        } => observe_capture_flags(*screenshot, *mark).0,
        _ => false,
    }
}

/// Take this call's capture path; the file is unique to the call that just produced it.
fn take_capture_path(action: &ComputerAction) -> Option<PathBuf> {
    if !action_wants_image(action) {
        return None;
    }
    CAPTURES.lock().unwrap_poison().remove(&core::agent_key())
}

async fn capture_payload(path: &std::path::Path) -> anyhow::Result<crate::tools::ImagePayload> {
    let meta = crate::util::local_image_to_compressed_data_uri_with_meta(path).await?;
    Ok(crate::tools::ImagePayload::from_compressed_meta(
        path,
        meta,
        crate::tools::ImagePayloadSource::Computer,
    ))
}

/// Whether an action needs the interactive desktop; listing, windows and `wait` do not.
fn needs_desktop(action: &ComputerAction) -> bool {
    !matches!(
        action,
        ComputerAction::Apps {} | ComputerAction::Windows { .. } | ComputerAction::Wait { .. }
    )
}

/// Refuse a call whose session cannot receive it, before any surface is resolved.
async fn ensure_interactive_desktop() -> anyhow::Result<()> {
    let Some(reason) = backend().desktop_unavailable().await else {
        return Ok(());
    };
    Err(core::taxonomy_error(
        core::ERR_DESKTOP_UNAVAILABLE,
        format!(
            "{reason} — this call needs an interactive desktop, so nothing was delivered or read; \
             tell the owner and run it again only once the session is back. Listing apps and \
             windows, and wait, still work"
        ),
    ))
}

/// Post input aimed at a point, refused when that surface is on a desktop no display shows.
async fn deliver_aimed(
    surface: &TargetSpec,
    input: core::RawInput,
) -> anyhow::Result<core::Actuation> {
    ensure_active_desktop(surface).await?;
    backend().raw_input(surface, input).await
}

/// The desktop gate, asked per call and never cached: a window moves between desktops.
async fn ensure_active_desktop(target: &TargetSpec) -> anyhow::Result<()> {
    // The screen is the desktop that is showing, by definition; only a window can be elsewhere.
    if matches!(target, TargetSpec::Screen) {
        return Ok(());
    }
    desktop_verdict(target, backend().off_active_desktop(target).await)
}

/// The gate over the platform's answer: only a positive "off every shown desktop" refuses.
fn desktop_verdict(target: &TargetSpec, off_active: Option<bool>) -> anyhow::Result<()> {
    match off_active {
        Some(true) => Err(core::other_desktop(target.describe())),
        _ => Ok(()),
    }
}

/// The one place a `framework-failed` answer gains its next step: retry, or check the surface.
fn framework_next_step(action: &ComputerAction, err: anyhow::Error) -> anyhow::Error {
    if !core::is_framework_failed(&err) {
        return err;
    }
    let next = match action {
        ComputerAction::Apps {} | ComputerAction::Windows { .. } | ComputerAction::Cursor {} => {
            "retry it once, and report it if it repeats"
        }
        ComputerAction::Screenshot { .. } | ComputerAction::Zoom { .. } => {
            "re-observe the target if it is a window, then take another route or report it"
        }
        _ => {
            if capture_known_available() {
                "re-observe or screenshot to check the target's state, then take another route \
                 or report it"
            } else {
                "re-observe to check the target's state, then take another route or report it"
            }
        }
    };
    anyhow::anyhow!("{err} — the call was abandoned, so {next}")
}

async fn dispatch(action: &ComputerAction) -> anyhow::Result<Delivered> {
    match action {
        ComputerAction::Apps {} => Ok(Delivered::Read(apps().await?)),
        ComputerAction::Windows { app } => Ok(Delivered::Read(windows(app.as_deref()).await?)),
        // Observations render within the output budget; every answer passes through the boundary.
        ComputerAction::Observe {
            target,
            reference,
            depth,
            kind,
            changed,
            screenshot,
            mark,
        } => {
            let (screenshot, mark) = observe_capture_flags(*screenshot, *mark);
            observe(
                target.as_deref(),
                reference.as_deref(),
                *depth,
                kind.clone(),
                changed.unwrap_or(false),
                screenshot,
                mark,
            )
            .await
        }
        ComputerAction::Screenshot { target } => {
            Ok(Delivered::Read(capture(target.as_deref(), None).await?))
        }
        ComputerAction::Zoom { target, region } => Ok(Delivered::Read(
            capture(target.as_deref(), Some(region)).await?,
        )),
        ComputerAction::Click {
            target,
            reference,
            x,
            y,
            button,
            double,
            modifiers,
        } => {
            click(
                target.as_deref(),
                reference.as_deref(),
                *x,
                *y,
                *button,
                *double,
                modifiers.as_deref(),
            )
            .await
        }
        ComputerAction::Type {
            text,
            target,
            reference,
        } => type_text(text, target.as_deref(), reference.as_deref()).await,
        ComputerAction::Press { keys } => press(keys).await,
        ComputerAction::Scroll {
            direction,
            amount,
            target,
            x,
            y,
        } => scroll(*direction, *amount, target.as_deref(), *x, *y).await,
        ComputerAction::Drag { from, to, target } => drag(*from, *to, target.as_deref()).await,
        ComputerAction::Cursor {} => Ok(Delivered::Read(cursor().await?)),
        ComputerAction::Wait { seconds } => {
            tokio::time::sleep(Duration::from_secs_f64(*seconds)).await;
            Ok(Delivered::Read(format!("waited {seconds}s")))
        }
    }
}

/// A chord is global input: it goes to the focused application, so no surface is resolved.
async fn press(keys: &str) -> anyhow::Result<Delivered> {
    let actuation = backend()
        .raw_input(
            &TargetSpec::Focused,
            core::RawInput::KeyChord {
                chord: keys.to_string(),
            },
        )
        .await?;
    Ok(Delivered::Global(core::impact_text(
        format!("pressed chord: {keys} — a chord goes to the focused application"),
        actuation.impact,
    )))
}

/// A drag states both ends of its gesture in the surface's own points.
async fn drag(from: (f64, f64), to: (f64, f64), target: Option<&str>) -> anyhow::Result<Delivered> {
    let surface = resolve_surface(target).await?;
    if let Some(report) = guard_coordinate_action(&surface, &[from, to]).await {
        return Ok(Delivered::Read(report));
    }
    let gesture = core::RawInput::Drag { from, to };
    let actuation = deliver_aimed(&surface, gesture.clone()).await?;
    let mut text = match &actuation.placed {
        Some(placed) => format!(
            "dragged {}{} — input {} to {}",
            placed.describe(),
            on_surface(&surface, Some(placed)),
            point_text(from),
            point_text(to)
        ),
        None => format!(
            "dragged{}{UNREAD_POSITION} — input {} to {}",
            on_surface(&surface, None),
            point_text(from),
            point_text(to)
        ),
    };
    text.push_str(unpinned_clause(&surface, &gesture));
    Ok(Delivered::OnSurface {
        text: core::impact_text(text, actuation.impact),
        surface,
    })
}

/// What one call delivered, and therefore what its answer still owes the caller.
enum Delivered {
    Read(String),
    OnSurface { text: String, surface: TargetSpec },
    Global(String),
}

/// A point as an answer states it: the normalized pair, never quoted without its scale.
fn point_text(point: (f64, f64)) -> String {
    format!(
        "({}, {}) of 0-{:.0}",
        point.0,
        point.1,
        core::NORMALIZED_MAX
    )
}

/// The surface clause of an action result; `""` when neither surface is known.
fn on_surface(target: &TargetSpec, placed: Option<&core::Placement>) -> String {
    match target {
        TargetSpec::Focused => placed.map_or_else(String::new, |placed| {
            let geo = placed.geometry;
            format!(" on the focused window at ({}, {})", geo.x, geo.y)
        }),
        other => format!(" on {}", other.describe()),
    }
}

/// The clause a pointer gesture appends when it is not pinned to the surface.
fn unpinned_clause(target: &TargetSpec, input: &core::RawInput) -> &'static str {
    if core::pinned_input(target, input) {
        ""
    } else {
        " — the input goes to whatever is under its coordinates"
    }
}

/// Settle time before reading the surface back after input: the window needs a moment to repaint.
const POST_ACTION_SETTLE: Duration = Duration::from_millis(100);

/// The final text of one call: what it did, and the surface's resulting state after it.
async fn answer(delivered: Delivered) -> String {
    match delivered {
        Delivered::Read(text) => text,
        Delivered::Global(text) => {
            // A global action addresses no surface: read back the last observed one, else the
            // focused window, without changing which surface is current.
            let surface = match core::last_surface() {
                Some(surface) => Some(surface),
                None => resolve_surface(None).await.ok(),
            };
            if let Some(surface) = surface {
                match post_action_observe(&surface).await {
                    Ok(obs) => observation_report(
                        format!(
                            "{text}\n[After: no surface addressed — {} now shows:]\n",
                            surface.describe()
                        ),
                        &surface,
                        obs,
                    ),
                    Err(note) => {
                        let focus = focus_text(None).await;
                        format!("{text}\n[After: no surface addressed — {focus}; {note}]")
                    }
                }
            } else {
                let focus = focus_text(None).await;
                format!("{text}\n[After: no surface addressed — {focus}]")
            }
        }
        Delivered::OnSurface { text, surface } => match post_action_observe(&surface).await {
            Ok(obs) => observation_report(
                format!(
                    "{text}\n[After: {} — resulting state:]\n",
                    surface.describe()
                ),
                &surface,
                obs,
            ),
            Err(note) => {
                let focus = focus_text(Some(&surface)).await;
                let state = surface_state(&surface).await;
                format!(
                    "{text}\n[After: {} — could not observe the surface after the action: \
                     {note}; {focus}; {state}]",
                    surface.describe()
                )
            }
        },
    }
}

/// Render a fresh observation against the remembered look (or as a bounded tree) and record it
/// without moving the surface a target-less call addresses.
fn render_and_record(surface: &TargetSpec, obs: core::Observation, budget: usize) -> String {
    let counts = core::counts(&obs.root);
    let rendered = if let Some(look) = core::with_look(surface) {
        core::render_changes(&look, &obs, counts, true, budget)
    } else {
        core::render_tree_bounded(&obs, counts, budget)
    };
    record_observation_unpinned(surface, obs, counts);
    rendered
}

/// Fit a prefix and the refreshed observation that follows it into one tool output, keeping the
/// observation intact by giving it whatever budget the prefix leaves.
fn observation_report(prefix: String, surface: &TargetSpec, obs: core::Observation) -> String {
    let max_prefix = TOOL_OUTPUT_BUDGET_BYTES.saturating_sub(800);
    let prefix = if prefix.len() > max_prefix {
        crate::util::cut_bytes(&prefix, max_prefix)
    } else {
        prefix
    };
    let budget = TOOL_OUTPUT_BUDGET_BYTES.saturating_sub(prefix.len());
    format!("{prefix}{}", render_and_record(surface, obs, budget))
}

/// Observe a surface after an action, refreshing its refs and remembered look without moving the
/// surface a target-less call addresses.
async fn post_action_observe(surface: &TargetSpec) -> Result<core::Observation, String> {
    tokio::time::sleep(POST_ACTION_SETTLE).await;
    match backend().observe(surface).await {
        Ok(obs) => Ok(obs),
        Err(err) => {
            if core::is_surface_gone(&err) {
                forget_gone_surface(None, Some(surface));
            }
            Err(crate::util::cut_bytes(&err.to_string(), 400))
        }
    }
}

/// The element that holds the focus, by kind and name, or the statement that it was not read.
async fn focus_text(surface: Option<&TargetSpec>) -> String {
    match backend().focused_element(surface).await {
        Some(element) => format!("focus: {}", element.describe()),
        // The read failed this time; it is never stated as an incapability of the platform.
        None => "focus: could not be read this time".to_string(),
    }
}

/// Why there is no remembered look of a surface: unobserved, dropped, or confirmed gone.
fn no_look() -> String {
    format!(
        "the tool keeps the {} most recently observed surfaces and holds no remembered look of \
         this one",
        core::MAX_LOOKS
    )
}

/// Whether the surface still sits where its remembered look found it.
async fn surface_state(surface: &TargetSpec) -> String {
    let Some((remembered, taken)) = core::remembered_geometry(surface) else {
        return format!("nothing to compare against — {}", no_look());
    };
    match backend().surface_geometry(surface).await {
        Ok(now) => match core::geometry_change(&remembered, &now) {
            Some(change) => format!(
                "the surface {change} since the observation taken {}",
                core::look_age(taken)
            ),
            None => format!(
                "the surface sits where the observation taken {} found it",
                core::look_age(taken)
            ),
        },
        Err(_) => "whether the surface moved could not be read".to_string(),
    }
}

/// The surface an action addresses: the target, else the last observed one, else the focus.
fn resolve_action_target(target: Option<&str>) -> anyhow::Result<TargetSpec> {
    if let Some(t) = target {
        return core::resolve_target(t);
    }
    Ok(core::last_surface().unwrap_or(TargetSpec::Focused))
}

/// [`resolve_action_target`] with the surface made concrete: the one window it addresses.
async fn resolve_surface(target: Option<&str>) -> anyhow::Result<TargetSpec> {
    let surface = resolve_in_place(target).await?;
    if !matches!(surface, TargetSpec::Focused) {
        return Ok(surface);
    }
    let win = backend().surface_window(&surface).await?;
    Ok(TargetSpec::from_window(&win))
}

/// The surface an action that may go to the focus addresses, resolved exactly once.
async fn resolve_in_place(target: Option<&str>) -> anyhow::Result<TargetSpec> {
    match resolve_action_target(target)? {
        app @ TargetSpec::App { .. } => {
            let win = backend().surface_window(&app).await?;
            Ok(TargetSpec::from_window(&win))
        }
        other => Ok(other),
    }
}

/// Drop the id a failed call was asked through when the failure confirmed that surface gone.
fn forget_confirmed_gone(action: &ComputerAction, err: &anyhow::Error) {
    if !core::is_surface_gone(err) {
        return;
    }
    let named = match action {
        ComputerAction::Windows { app } => app.as_deref(),
        ComputerAction::Observe { target, .. }
        | ComputerAction::Screenshot { target }
        | ComputerAction::Zoom { target, .. }
        | ComputerAction::Click { target, .. }
        | ComputerAction::Type { target, .. }
        | ComputerAction::Scroll { target, .. }
        | ComputerAction::Drag { target, .. } => target.as_deref(),
        ComputerAction::Apps {}
        | ComputerAction::Press { .. }
        | ComputerAction::Cursor {}
        | ComputerAction::Wait { .. } => None,
    };
    let by_ref = match action {
        ComputerAction::Click {
            reference: Some(reference),
            ..
        }
        | ComputerAction::Type {
            reference: Some(reference),
            ..
        } => core::resolve_ref(reference).ok().map(|(_, target)| target),
        _ => None,
    };
    let surface = by_ref.or_else(|| named.and_then(|arg| core::get_target(arg.trim())));
    forget_gone_surface(named, surface.as_ref());
}

/// Drop the remembered look and the target ids a gone surface leaves behind.
fn forget_gone_surface(named: Option<&str>, surface: Option<&TargetSpec>) {
    if let Some(surface) = surface {
        core::forget_look(surface);
        core::forget_target_of(surface);
    } else if let Some(arg) = named {
        core::forget_look_of_app_argument(arg);
    } else if let Some(surface) = core::last_surface() {
        core::forget_look(&surface);
        core::forget_target_of(&surface);
    }
    if let Some(id) = named {
        core::forget_target(id.trim());
    }
}

/// The target argument and ref of an actuating ref action, if this is one.
fn ref_action_target(action: &ComputerAction) -> Option<(Option<&str>, &str)> {
    match action {
        ComputerAction::Click {
            target,
            reference: Some(reference),
            ..
        }
        | ComputerAction::Type {
            target,
            reference: Some(reference),
            ..
        } => Some((target.as_deref(), reference.as_str())),
        _ => None,
    }
}

/// Report a ref action refused as stale and refresh the surface: observe it, render the current
/// state with refs, record it, and return the report carrying that refreshed state. A refusal is
/// a successful refresh, not a failed tool call: its refs are current and ready to act on.
async fn refresh_stale_ref(target: Option<&str>, reference: &str, err: anyhow::Error) -> String {
    let reason = err.to_string();
    let mut surface = core::resolve_ref(reference).ok().map(|(_, target)| target);
    if surface.is_none()
        && let Some(target) = target
    {
        surface = resolve_surface(Some(target)).await.ok();
    }
    if surface.is_none() {
        surface = core::last_surface();
    }
    let Some(surface) = surface else {
        return format!(
            "{reason} — nothing was sent; the surface could not be resolved to refresh its \
             observation — run observe for current refs"
        );
    };
    match backend().observe(&surface).await {
        Ok(obs) => observation_report(
            format!(
                "{reason} — nothing was sent; refreshed observation of {} with current refs:\n",
                surface.describe()
            ),
            &surface,
            obs,
        ),
        Err(refresh_err) => {
            if core::is_surface_gone(&refresh_err) {
                forget_gone_surface(target, Some(&surface));
            }
            format!(
                "{reason} — nothing was sent; the surface could not be observed to refresh refs: {}",
                crate::util::cut_bytes(&refresh_err.to_string(), 300)
            )
        }
    }
}

/// Guard a coordinate action against a changed surface: `Some(report)` means nothing was sent
/// because the state changed under the target, and the report carries a refreshed observation.
/// An unchanged surface gets a fresh recorded observation before the input is sent, so the
/// post-action diff shows the action's own effect.
async fn guard_coordinate_action(surface: &TargetSpec, points: &[(f64, f64)]) -> Option<String> {
    let look = core::with_look(surface)?;
    if matches!(surface, TargetSpec::Screen) {
        return None;
    }
    let obs = match backend().observe(surface).await {
        Ok(obs) => obs,
        Err(err) => {
            if core::is_unsupported(&err) {
                return None;
            }
            // A tree we could not read does not block the action unless the surface itself moved.
            if let Ok(now) = backend().surface_geometry(surface).await
                && let Some(change) = core::geometry_change(&look.obs.surface, &now)
            {
                return Some(
                    core::taxonomy_error(
                        core::ERR_STALE_ELEMENT,
                        format!(
                            "the surface {change} since the observation taken {} — nothing was \
                             sent; run observe to read its current state and refs",
                            core::look_age(look.taken_at)
                        ),
                    )
                    .to_string(),
                );
            }
            return None;
        }
    };
    let geometry = core::geometry_change(&look.obs.surface, &obs.surface);
    let point_change = core::point_target_change(&look.obs, &obs, points);
    if geometry.is_none() && point_change.is_none() {
        let counts = core::counts(&obs.root);
        record_observation_unpinned(surface, obs, counts);
        return None;
    }
    let mut reasons = Vec::new();
    if let Some(change) = geometry {
        reasons.push(format!("the surface {change}"));
    }
    if let Some(change) = point_change {
        reasons.push(change);
    }
    Some(observation_report(
        format!(
            "{}: the surface changed since the observation taken {} — {}; nothing was sent, and \
             the refreshed observation below has current refs:\n",
            core::ERR_STALE_ELEMENT,
            core::look_age(look.taken_at),
            reasons.join("; ")
        ),
        surface,
        obs,
    ))
}

async fn apps() -> anyhow::Result<String> {
    let listing = backend().list_apps().await?;
    // An a-id targets the app's own focused window, re-resolved at act time.
    let surfaces = listing
        .apps
        .iter()
        .map(|app| TargetSpec::App {
            app_pid: app.pid,
            app_name: app.name.clone(),
        })
        .collect::<Vec<_>>();
    let ids = core::store_app_targets(&surfaces);
    let mut lines = Vec::with_capacity(listing.apps.len());
    for (app, id) in listing.apps.iter().zip(&ids) {
        let pid = app.pid.map_or_else(|| "?".to_string(), |p| p.to_string());
        lines.push(format!("[{id}] {} (pid {pid})", app.name));
    }
    if lines.is_empty() {
        lines.push("no apps found".to_string());
    }
    let names = listing
        .apps
        .iter()
        .map(|app| app.name.as_str())
        .collect::<Vec<_>>();
    lines.push(frontmost_line(listing.frontmost.as_deref(), &names));
    Ok(lines.join("\n"))
}

/// The line that names what is in front, even when that application is not listed.
fn frontmost_line(frontmost: Option<&str>, listed: &[&str]) -> String {
    match frontmost {
        None => "frontmost application: unknown — the application in front could not be named"
            .to_string(),
        Some(name) => {
            if listed.iter().any(|app| app.eq_ignore_ascii_case(name)) {
                format!("frontmost application: {name}")
            } else {
                format!("frontmost application: {name} (not in the list above)")
            }
        }
    }
}

async fn windows(app: Option<&str>) -> anyhow::Result<String> {
    let app_info = match app {
        Some(arg) => {
            let info = resolve_app(arg).await?;
            // An id outlives the run that minted it, so its application is confirmed first.
            if backend().app_running(&info).await == Some(false) {
                return Err(core::app_absent(&info.name, core::AppAbsence::Quit));
            }
            Some(info)
        }
        None => None,
    };
    let listing = backend().list_windows(app_info.as_ref()).await?;
    let surfaces = listing
        .windows
        .iter()
        .map(TargetSpec::from_window)
        .collect::<Vec<_>>();
    let ids = core::store_window_targets(&surfaces);
    Ok(render_windows(&listing, &ids, app_info.as_ref()))
}

/// The listing as the model reads it: one line per window, then what the platform established.
fn render_windows(
    listing: &core::WindowListing,
    ids: &[String],
    requested: Option<&AppInfo>,
) -> String {
    let mut lines = listing
        .windows
        .iter()
        .zip(ids)
        .map(|(win, id)| {
            // The place in the order and the focused mark sit beside the identity.
            let mut line = format!("[{id}] ");
            if let Some(rank) = win.rank {
                let _ = write!(line, "#{rank} ");
            }
            let _ = write!(
                line,
                "{} — \"{}\" {}x{} @ ({}, {})",
                win.app_name,
                win.title,
                win.surface.width,
                win.surface.height,
                win.surface.x,
                win.surface.y
            );
            if win.focused {
                line.push_str(" [focused]");
            }
            line
        })
        .collect::<Vec<_>>();
    if lines.is_empty() {
        lines.push(
            if listing.unread.is_empty() {
                "no windows found"
            } else {
                "no windows could be read"
            }
            .to_string(),
        );
    }
    // An order that is not complete says which kind of incompleteness it is.
    if !listing.windows.is_empty() {
        match listing.order {
            core::WindowOrder::All => {}
            core::WindowOrder::Unknown => lines.push(
                "front-to-back order: unknown — the platform could not attribute one to the \
                 windows listed"
                    .to_string(),
            ),
            core::WindowOrder::Unread => lines.push(
                "front-to-back order: unknown — the list it is attributed from could not be read \
                 this time"
                    .to_string(),
            ),
            core::WindowOrder::Partial => {
                let total = listing.windows.len();
                let unplaced = listing
                    .windows
                    .iter()
                    .filter(|window| window.rank.is_none())
                    .count();
                let ranked = total - unplaced;
                lines.push(if ranked == 0 {
                    "front-to-back order: unknown — no listed window has an on-screen entry to be \
                     ranked by"
                        .to_string()
                } else {
                    format!(
                        "front-to-back order: given for {ranked} of the {total} listed windows (#1 \
                         is in front); {unplaced} {} no on-screen entry",
                        if unplaced == 1 { "has" } else { "have" }
                    )
                });
            }
        }
    }
    lines.push(if let Some(app) = requested {
        match listing.frontmost.as_deref() {
            None => format!(
                "whether {} is frontmost: unknown — the application in front could not be named",
                app.name
            ),
            Some(front) if front.eq_ignore_ascii_case(&app.name) => {
                format!("{} is frontmost", app.name)
            }
            Some(front) => format!("{} is not frontmost — {front} is", app.name),
        }
    } else {
        let names = listing
            .windows
            .iter()
            .map(|win| win.app_name.as_str())
            .collect::<Vec<_>>();
        frontmost_line(listing.frontmost.as_deref(), &names)
    });
    lines.extend(listing.unread.iter().map(|unread| {
        format!(
            "windows not listed for {}: {}",
            unread.app_name, unread.reason
        )
    }));
    lines.join("\n")
}

/// Resolve a `windows` app argument: a stored id, a numeric pid, or a raw app name.
async fn resolve_app(arg: &str) -> anyhow::Result<AppInfo> {
    let trimmed = arg.trim();
    if trimmed == "screen" {
        anyhow::bail!("'screen' is a surface, not an app — use the 'apps' action to list apps");
    }
    if let Some((pid, name)) = core::get_target(trimmed)
        .and_then(|target| target.app().map(|(pid, name)| (pid, name.to_string())))
    {
        return Ok(AppInfo { pid, name });
    }
    // Something shaped like one of this tool's ids is read as an id, known or not.
    if core::is_identifier(trimmed) {
        return Err(core::unknown_identifier(trimmed));
    }
    let apps = backend().list_apps().await?.apps;
    if let Ok(pid) = trimmed.parse::<u32>() {
        return apps
            .iter()
            .find(|a| a.pid == Some(pid))
            .cloned()
            .ok_or_else(|| no_app_error(trimmed, &apps));
    }
    if let Some(app) = apps.iter().find(|a| a.name.eq_ignore_ascii_case(trimmed)) {
        return Ok(app.clone());
    }
    Err(no_app_error(trimmed, &apps))
}

/// The refusal for an app argument matching no running application: a few names and a count.
fn no_app_error(name: &str, apps: &[AppInfo]) -> anyhow::Error {
    if apps.is_empty() {
        anyhow::anyhow!(
            "no running applications found — start '{name}' or list apps with the 'apps' action"
        )
    } else {
        const SHOWN: usize = 3;
        let candidates = apps
            .iter()
            .take(SHOWN)
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let more = apps.len().saturating_sub(SHOWN);
        let rest = if more == 0 {
            String::new()
        } else {
            format!(" and {more} more")
        };
        anyhow::anyhow!(
            "no running application matches '{name}' — running apps: {candidates}{rest}; use the \
             'apps' action for exact ids"
        )
    }
}

/// A ref-based action pins the observed surface; a target resolving elsewhere is a mistake.
fn ensure_ref_target_match(
    reference: &str,
    target: Option<&str>,
    cache_target: &TargetSpec,
) -> anyhow::Result<()> {
    let Some(t) = target else {
        return Ok(());
    };
    let given = core::resolve_target(t)?;
    let same_app =
        matches!(given, TargetSpec::App { .. }) && core::same_application(&given, cache_target);
    if given != *cache_target && !same_app {
        anyhow::bail!(
            "ref {reference} belongs to the surface observed for {} — drop the target argument \
             or re-observe the target you want",
            cache_target.describe()
        );
    }
    Ok(())
}

/// Bytes reserved for a combined observation's screenshot summary line.
const SCREENSHOT_NOTE_RESERVE: usize = 640;

/// Read a surface — the whole of it, part of what is already known, or what changed.
///
/// A **full** observation records a surface: it pins the surface a later target-less call
/// addresses, mints the refs, and replaces the remembered look (post-action observations and
/// stale refreshes do the same). A **narrow** look reads the remembered look and replaces nothing;
/// a **change** answer compares against it, and with no remembered look it is an ordinary full
/// observation. A failed observation replaces nothing.
async fn observe(
    target: Option<&str>,
    reference: Option<&str>,
    depth: Option<usize>,
    kind: Option<String>,
    changed: bool,
    screenshot: bool,
    mark: bool,
) -> anyhow::Result<Delivered> {
    // The surface a ref names is the one it was observed on; every other form resolves concretely.
    let (surface, at) = match reference {
        Some(reference) => {
            let (locator, cache_target) = core::resolve_ref(reference)?;
            ensure_ref_target_match(reference, target, &cache_target)?;
            (cache_target, Some(locator))
        }
        None => (resolve_surface(target).await?, None),
    };
    let narrow = core::Narrow { at, depth, kind };

    if changed {
        return Ok(Delivered::Read(observe_changed(&surface).await?));
    }
    if narrow.is_narrow() {
        let refs_valid = core::refs_belong_to(&surface);
        // The record is shared, so the view is rendered with no lock held.
        let Some(look) = core::with_look(&surface) else {
            let message = format!(
                "nothing to narrow — {}; run observe on it, or drop ref, depth and kind to read \
                 it now",
                no_look()
            );
            return Ok(Delivered::Read(crate::util::cut_bytes(
                &message,
                TOOL_OUTPUT_BUDGET_BYTES,
            )));
        };
        let answer = core::render_narrow(&look, &narrow, refs_valid, TOOL_OUTPUT_BUDGET_BYTES)?;
        return Ok(Delivered::Read(answer));
    }

    let obs = backend().observe(&surface).await?;
    let counts = core::counts(&obs.root);
    // Rendered before the observation is remembered: the record owns the tree.
    let budget = if screenshot {
        TOOL_OUTPUT_BUDGET_BYTES.saturating_sub(SCREENSHOT_NOTE_RESERVE)
    } else {
        TOOL_OUTPUT_BUDGET_BYTES
    };
    let mut full = render_full(&obs, counts, budget);
    if screenshot {
        let mark_obs = mark.then_some(&obs);
        match capture_on(&surface, None, mark_obs).await {
            Ok(summary) => append_note_bounded(&mut full, &summary, TOOL_OUTPUT_BUDGET_BYTES),
            Err(err) => {
                let note = format!(
                    "[screenshot failed: {}]",
                    crate::util::cut_bytes(&err.to_string(), 400)
                );
                append_note_bounded(&mut full, &note, TOOL_OUTPUT_BUDGET_BYTES);
            }
        }
    }
    record_observation(&surface, obs, counts);
    Ok(Delivered::Read(full))
}

/// The change answer, or an ordinary full observation when there is nothing to compare against.
async fn observe_changed(surface: &TargetSpec) -> anyhow::Result<String> {
    let obs = backend().observe(surface).await?;
    let counts = core::counts(&obs.root);
    if let Some(look) = core::with_look(surface) {
        return Ok(core::render_changes(
            &look,
            &obs,
            counts,
            false,
            TOOL_OUTPUT_BUDGET_BYTES,
        ));
    }
    let note = format!(
        "nothing to compare against — {}; it is now recorded and its refs are the ones to act on",
        no_look()
    );
    let mut output = render_full(
        &obs,
        counts,
        TOOL_OUTPUT_BUDGET_BYTES.saturating_sub(note.len() + 2),
    );
    append_note_bounded(&mut output, &note, TOOL_OUTPUT_BUDGET_BYTES);
    record_observation(surface, obs, counts);
    Ok(output)
}

/// Record a full observation: the surface, the refs, and the remembered look, all in one place.
fn record_observation(surface: &TargetSpec, obs: core::Observation, counts: core::Counts) {
    core::set_last_surface(surface.clone());
    record_observation_unpinned(surface, obs, counts);
}

/// Record a read-back without moving the surface a target-less call addresses (post-action
/// observations, coordinate guards and stale refreshes).
fn record_observation_unpinned(surface: &TargetSpec, obs: core::Observation, counts: core::Counts) {
    core::store_observation(surface.clone(), &obs);
    core::remember_look(surface, obs, counts);
}

/// Append a note within the output budget, cutting it honestly if the remaining room is short.
fn append_note_bounded(output: &mut String, note: &str, budget: usize) {
    let needs_newline = !output.is_empty() && !output.ends_with('\n');
    let prefix = usize::from(needs_newline);
    if output.len() + prefix + note.len() <= budget {
        if needs_newline {
            output.push('\n');
        }
        output.push_str(note);
        output.push('\n');
        return;
    }
    let available = budget.saturating_sub(output.len() + prefix);
    if available >= 4 {
        if needs_newline {
            output.push('\n');
        }
        output.push_str(&crate::util::cut_bytes(note, available.saturating_sub(1)));
    }
}

/// The full observation as the model reads it, within `budget`, with the thin-surface hint.
fn render_full(obs: &core::Observation, counts: core::Counts, budget: usize) -> String {
    let hint = (counts.interactive < core::AX_THIN_INTERACTIVE_ELEMENTS).then(|| {
        format!(
            "surface exposes few actionable elements — {} interactive of {} nodes read: {}",
            counts.interactive,
            counts.nodes,
            // A hint may only name a route that works now: a still when stills work, else a
            // statement.
            match cached_capture_available() {
                Some(true) => "use screenshot to see the rest",
                Some(false) => {
                    "stills are unavailable here, so act on the references it lists, or use \
                     apps/windows for another surface"
                }
                None => {
                    "act on the references it lists, or use apps/windows for another surface"
                }
            }
        )
    });
    let hint_reserve = hint.as_ref().map_or(0, |hint| hint.len() + 2);
    let mut output = core::render_tree_bounded(obs, counts, budget.saturating_sub(hint_reserve));
    if let Some(hint) = hint {
        append_note_bounded(&mut output, &hint, budget);
    }
    if output.len() > budget {
        return crate::util::cut_bytes(&output, budget);
    }
    output
}

async fn click(
    target: Option<&str>,
    reference: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
    button: Option<MouseButton>,
    double: Option<bool>,
    modifiers: Option<&[core::Modifier]>,
) -> anyhow::Result<Delivered> {
    if let Some(reference) = reference {
        let (locator, cache_target) = core::resolve_ref(reference)?;
        ensure_ref_target_match(reference, target, &cache_target)?;
        let impact = backend()
            .act_on_element(&cache_target, &locator, ElementAct::Press)
            .await?;
        return Ok(Delivered::OnSurface {
            text: core::impact_text(
                format!(
                    "clicked element {reference}{}",
                    on_surface(&cache_target, None)
                ),
                impact,
            ),
            surface: cache_target,
        });
    }
    let Some((x, y)) = coord_pair(x, y, "click point")? else {
        anyhow::bail!("click requires an element ref (preferred) or normalized x/y coordinates");
    };
    // A concrete surface: its own points map the point and name it.
    let target = resolve_surface(target).await?;
    if let Some(report) = guard_coordinate_action(&target, &[(x, y)]).await {
        return Ok(Delivered::Read(report));
    }
    let input = core::RawInput::Click {
        point: (x, y),
        button: button.unwrap_or(MouseButton::Left),
        double: double.unwrap_or(false),
        modifiers: modifiers.unwrap_or_default().to_vec(),
    };
    // What the point lies over is checked by the backend when it sends, after its own raise.
    let actuation = deliver_aimed(&target, input).await?;
    let mut text = match &actuation.placed {
        Some(placed) => format!(
            "clicked at {}{}",
            placed.describe(),
            on_surface(&target, Some(placed))
        ),
        None => format!("clicked{}{UNREAD_POSITION}", on_surface(&target, None)),
    };
    let _ = write!(text, " — input {}", point_text((x, y)));
    Ok(Delivered::OnSurface {
        text: core::impact_text(text, actuation.impact),
        surface: target,
    })
}

/// What a point action's answer says when the call ended without an answer.
const UNREAD_POSITION: &str = " — its position could not be read";

async fn type_text(
    text: &str,
    target: Option<&str>,
    reference: Option<&str>,
) -> anyhow::Result<Delivered> {
    if let Some(reference) = reference {
        let (locator, cache_target) = core::resolve_ref(reference)?;
        ensure_ref_target_match(reference, target, &cache_target)?;
        let impact = backend()
            .act_on_element(
                &cache_target,
                &locator,
                ElementAct::SetValue {
                    text: text.to_string(),
                },
            )
            .await?;
        return Ok(Delivered::OnSurface {
            text: core::impact_text(
                format!(
                    "set value on element {reference} in {}",
                    cache_target.describe()
                ),
                impact,
            ),
            surface: cache_target,
        });
    }
    // Typing without a ref goes to whatever holds the focus; the surface is resolved once.
    let surface = resolve_surface(target).await?;
    if let Some(report) = guard_coordinate_action(&surface, &[]).await {
        return Ok(Delivered::Read(report));
    }
    let input = core::RawInput::TypeText {
        text: text.to_string(),
    };
    let actuation = backend().raw_input(&surface, input.clone()).await?;
    Ok(Delivered::OnSurface {
        text: core::impact_text(
            format!(
                "typed text ({} chars){}",
                text.chars().count(),
                if core::pinned_input(&surface, &input) {
                    on_surface(&surface, None)
                } else {
                    " — the text goes to the focused element".to_string()
                }
            ),
            actuation.impact,
        ),
        surface,
    })
}

async fn scroll(
    direction: ScrollDirection,
    amount: Option<u32>,
    target: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
) -> anyhow::Result<Delivered> {
    let amount = amount.unwrap_or(DEFAULT_SCROLL_AMOUNT);
    let Some(point) = coord_pair(x, y, "scroll anchor")? else {
        // A point-less wheel is global input: no surface is resolved or raised.
        let actuation = backend()
            .raw_input(
                &TargetSpec::Focused,
                core::RawInput::Scroll {
                    point: None,
                    direction,
                    amount,
                },
            )
            .await?;
        return Ok(Delivered::Global(core::impact_text(
            format!(
                "scrolled {amount} ticks {direction:?} — a point-less wheel goes to whatever is \
                 under the pointer"
            ),
            actuation.impact,
        )));
    };
    let surface = resolve_surface(target).await?;
    if let Some(report) = guard_coordinate_action(&surface, &[point]).await {
        return Ok(Delivered::Read(report));
    }
    let input = core::RawInput::Scroll {
        point: Some(point),
        direction,
        amount,
    };
    let actuation = deliver_aimed(&surface, input.clone()).await?;
    let mut text = match &actuation.placed {
        Some(placed) => format!(
            "scrolled {amount} ticks {direction:?} at {}{}",
            placed.describe(),
            on_surface(&surface, Some(placed))
        ),
        None => format!(
            "scrolled {amount} ticks {direction:?}{}{UNREAD_POSITION}",
            on_surface(&surface, None)
        ),
    };
    let _ = write!(text, " — input {}", point_text(point));
    text.push_str(unpinned_clause(&surface, &input));
    Ok(Delivered::OnSurface {
        text: core::impact_text(text, actuation.impact),
        surface,
    })
}

async fn cursor_surface() -> anyhow::Result<(TargetSpec, core::SurfaceGeometry)> {
    let target = resolve_surface(None).await?;
    let geo = backend().surface_geometry(&target).await?;
    Ok((target, geo))
}

async fn cursor() -> anyhow::Result<String> {
    let (ax, ay) = backend().cursor_position().await?;
    // A surface that cannot be read degrades to the absolute pointer; a grant denial does not.
    let (target, geo) = match cursor_surface().await {
        Ok(resolved) => resolved,
        Err(e) if !core::is_permission_denied(&e) => {
            return Ok(format!(
                "cursor at absolute ({ax:.1}, {ay:.1}) — no surface to normalize against: {e}"
            ));
        }
        Err(e) => return Err(e),
    };
    if core::contains_point(&geo, ax, ay) {
        let (nx, ny) = core::surface_to_normalized(ax, ay, &geo)?;
        Ok(format!(
            "cursor at normalized ({nx:.1}, {ny:.1}){} — absolute ({ax:.1}, {ay:.1})",
            on_surface(&target, None)
        ))
    } else {
        Ok(format!(
            "cursor outside {surface} ({ax:.1}, {ay:.1}) — surface bounds x:[{:.1}, {:.1}] \
             y:[{:.1}, {:.1}]",
            geo.x,
            geo.x + geo.width,
            geo.y,
            geo.y + geo.height,
            surface = target.describe()
        ))
    }
}

/// Capture the target surface (optionally cropping a region) to a PNG under the managed temp dir,
/// record it for this call's attachment, and name the surface captured. The probe is cached: a
/// success refreshes it, and a failure on a cold cache probes once and caches the grant state.
async fn capture(target: Option<&str>, region: Option<&Region>) -> anyhow::Result<String> {
    // One resolution for the whole call: captured, mapped and pinned are the same surface.
    let target = resolve_surface(target).await?;
    capture_on(&target, region, None).await
}

/// The shared capture path over an already-resolved surface: clear any earlier pending capture,
/// capture, optionally mark observed refs, crop, encode, and record the new file for attachment.
async fn capture_on(
    surface: &TargetSpec,
    region: Option<&Region>,
    mark_obs: Option<&core::Observation>,
) -> anyhow::Result<String> {
    // A failed optional capture must never leave an older screenshot to be attached instead.
    CAPTURES.lock().unwrap_poison().remove(&core::agent_key());
    // A still is the read a hidden desktop makes lie: the window would come back blank or stale.
    ensure_active_desktop(surface).await?;
    // One allowance for everything this call holds at once — frame, composite and crop.
    let budget = core::CaptureBudget::default();

    let capture_result = backend().capture(surface, &budget).await;
    let mut cap = match capture_result {
        Ok(cap) => {
            // A successful capture proves the channel works: always refresh the cache.
            set_capture_cache(true);
            cap
        }
        Err(e) => {
            // A cached positive means the failure is transient, so the original error is surfaced.
            if cached_capture_available().is_none() {
                let ok = backend().capture_available().await;
                set_capture_cache(ok);
            }
            if cached_capture_available() == Some(false) {
                return Err(backend().capture_unavailable_error());
            }
            return Err(e);
        }
    };
    let mark_summary = mark_obs.map(|obs| core::mark_elements(&mut cap, obs));

    // The region is mapped into the capture's own pixels, never another surface's.
    let (cropped, rect_opt) = match region {
        Some(region) => {
            let rect = core::region_to_pixels(region, cap.width, cap.height)?;
            (
                core::crop_rgba(&cap, rect, &budget, "the zoom crop")?,
                Some(rect),
            )
        }
        None => (cap, None),
    };

    let (cw, ch) = (cropped.width, cropped.height);
    let path = encode_png(cropped)?;
    // A capture that produced pixels is an observation of that surface.
    core::set_last_surface(surface.clone());
    // Stash the capture under the owning agent id.
    CAPTURES
        .lock()
        .unwrap_poison()
        .insert(core::agent_key(), path.clone());
    let kind = if rect_opt.is_some() {
        "zoom"
    } else {
        "screenshot"
    };
    let rect_note = rect_opt.map_or_else(String::new, |(x, y, w, h)| {
        format!(" (cropped rect {x},{y},{w},{h})")
    });
    let mark_note = mark_summary.map_or_else(String::new, mark_note);
    let summary = format!(
        "{kind} of {}: {cw}x{ch} — {}{rect_note}{mark_note}",
        surface.describe(),
        path.display()
    );
    Ok(summary)
}

fn mark_note((marked, eligible): (usize, usize)) -> String {
    if eligible == 0 {
        " (elements marked: 0 — no interactive elements in bounds to mark)".to_string()
    } else if marked == 0 {
        format!(
            " (elements marked: 0 of {eligible} — element frames could not be scaled onto the \
             capture)"
        )
    } else if eligible > core::MAX_MARKED_ELEMENTS {
        format!(
            " (elements marked: {marked} of {eligible} — capped to the first {} interactive \
             elements)",
            core::MAX_MARKED_ELEMENTS
        )
    } else if marked < eligible {
        format!(" (elements marked: {marked} of {eligible})")
    } else {
        format!(" (elements marked: {marked})")
    }
}

/// Encode a capture to PNG on disk, returning the nonce path under the managed `computer/` dir.
fn encode_png(cap: Capture) -> anyhow::Result<PathBuf> {
    // The claim rides with the pixels: the call keeps paying for them until the encode is done.
    let (width, height, rgba, _claim) = cap.into_parts();
    crate::util::with_block_in_place(move || {
        let img = image::RgbaImage::from_raw(width, height, rgba)
            .ok_or_else(|| anyhow::anyhow!("capture dimensions mismatch"))?;
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .map_err(|e| anyhow::anyhow!("failed to encode screen capture as PNG: {e}"))?;
        let dir = crate::tools::shell::agent_temp_dir()
            .ok_or_else(|| anyhow::anyhow!("no agent temp dir available for screenshots"))?
            .join("computer");
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create screenshot dir {}", dir.display()))?;
        let nonce = rand::random::<u64>();
        let path = dir.join(format!("screenshot_{nonce:016x}.png"));
        crate::tools::shell::write_owned_spill(&path, &buf)
            .with_context(|| format!("failed to write screenshot {}", path.display()))?;
        Ok::<PathBuf, anyhow::Error>(path)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One canonical tagged action, normalized and parsed as `execute` does.
    #[expect(clippy::needless_pass_by_value)] // the payload is moved into the tagged form
    fn parsed_action(name: &str, payload: Value) -> ComputerAction {
        let args = json!({"action": {name: payload}});
        let (normalized, _) = normalize_action(args["action"].clone(), &args)
            .unwrap_or_else(|e| panic!("'{name}' should normalize: {e}"));
        serde_json::from_value(normalized).unwrap_or_else(|e| panic!("'{name}' should parse: {e}"))
    }

    fn refusal(action: &ComputerAction) -> String {
        validate_action(action)
            .expect_err("the action should be refused")
            .to_string()
    }

    /// Every numeric argument has a range and every string a cap; the refusal names it.
    #[test]
    fn an_argument_outside_its_range_is_refused_with_the_range() {
        let err = refusal(&parsed_action(
            "scroll",
            json!({"direction": "down", "amount": core::MAX_SCROLL_AMOUNT + 1}),
        ));
        assert!(
            err.contains(&format!("1-{}", core::MAX_SCROLL_AMOUNT)),
            "{err}"
        );
        assert!(
            validate_action(&parsed_action(
                "scroll",
                json!({"direction": "down", "amount": 0})
            ))
            .is_err()
        );
        assert!(validate_action(&parsed_action("scroll", json!({"direction": "down"}))).is_ok());

        let err = refusal(&parsed_action(
            "type",
            json!({"text": "Z".repeat(core::MAX_ARG_CHARS + 1)}),
        ));
        assert!(
            err.contains(&format!("max {}", core::MAX_ARG_CHARS)),
            "{err}"
        );
        assert!(
            !err.contains('Z'),
            "the refused text is counted, never echoed: {err}"
        );
        assert!(validate_action(&parsed_action("type", json!({"text": "ok"}))).is_ok());

        for seconds in [json!(0), json!(-1), json!(MAX_WAIT_SECS + 1.0)] {
            assert!(
                validate_action(&parsed_action("wait", json!({ "seconds": seconds }))).is_err()
            );
        }
        assert!(validate_action(&parsed_action("wait", json!({"seconds": 1}))).is_ok());

        assert!(
            validate_action(&parsed_action(
                "drag",
                json!({"from": [0, core::NORMALIZED_MAX + 1.0], "to": [1, 1]})
            ))
            .is_err()
        );
        // A corner outside 0-1000, and a region no area: both refused before the capture.
        assert!(
            validate_action(&parsed_action(
                "zoom",
                json!({"region": [0, 0, core::NORMALIZED_MAX + 1.0, 10]})
            ))
            .is_err()
        );
        assert!(
            validate_action(&parsed_action(
                "zoom",
                json!({"region": [10, 10, 1000, 10]})
            ))
            .is_err()
        );
        // Reversed corners are the same region, so they stay accepted.
        assert!(
            validate_action(&parsed_action(
                "zoom",
                json!({"region": [1000, 1000, 0, 0]})
            ))
            .is_ok()
        );

        // More modifiers than there are modifiers: each entry costs a key event.
        assert!(
            validate_action(&parsed_action(
                "click",
                json!({"x": 1, "y": 1, "modifiers": ["cmd", "cmd", "ctrl", "alt", "shift"]})
            ))
            .is_err()
        );
        assert!(
            validate_action(&parsed_action(
                "click",
                json!({"x": 1, "y": 1, "modifiers": ["cmd", "shift"]})
            ))
            .is_ok()
        );
    }

    /// An argument the action cannot honour is an error, not something dropped.
    #[test]
    fn an_argument_the_action_cannot_honour_is_refused() {
        let err = {
            let args = json!({"action": {"press": {"keys": "cmd+t", "target": "screen"}}});
            let (normalized, _) = normalize_action(args["action"].clone(), &args).unwrap();
            check_action_fields(&normalized).unwrap_err().to_string()
        };
        assert!(
            err.contains("does not take 'target'") && err.contains("keys"),
            "{err}"
        );

        let err = refusal(&parsed_action(
            "click",
            json!({"ref": "e3", "x": 10, "y": 10}),
        ));
        assert!(err.contains("never both"), "{err}");

        // A gesture only the coordinate form performs, and the same defaults restated on an element
        // click.
        assert!(
            validate_action(&parsed_action(
                "click",
                json!({"ref": "e3", "double": true})
            ))
            .is_err()
        );
        assert!(
            validate_action(&parsed_action(
                "click",
                json!({"ref": "e3", "button": "left", "double": false, "modifiers": []})
            ))
            .is_ok()
        );

        // Half a coordinate pair names no point, and a target with no point addresses no surface.
        assert!(validate_action(&parsed_action("click", json!({"x": 5}))).is_err());
        assert!(
            validate_action(&parsed_action(
                "scroll",
                json!({"direction": "down", "x": 5})
            ))
            .is_err()
        );
        assert!(
            validate_action(&parsed_action(
                "scroll",
                json!({"direction": "down", "target": "a1"})
            ))
            .is_err()
        );

        // An observation either narrows what is already known or asks what changed.
        assert!(
            validate_action(&parsed_action("observe", json!({"depth": 0}))).is_err(),
            "a depth of 0 shows nothing"
        );
        assert!(
            validate_action(&parsed_action(
                "observe",
                json!({"depth": core::MAX_TREE_DEPTH + 1})
            ))
            .is_err()
        );
        let err = refusal(&parsed_action(
            "observe",
            json!({"changed": true, "kind": "button"}),
        ));
        assert!(
            err.contains("changed on its own"),
            "the two questions are refused together: {err}"
        );
        assert!(validate_action(&parsed_action("observe", json!({"changed": true}))).is_ok());
        assert!(
            validate_action(&parsed_action(
                "observe",
                json!({"ref": "e3", "depth": 2, "kind": "button"})
            ))
            .is_ok()
        );

        // A field outside the action, whichever form the call used.
        let flattened = json!({"action": "click", "x": 1, "y": 1, "text": "hi"});
        let (normalized, note) = normalize_action(flattened["action"].clone(), &flattened).unwrap();
        assert!(
            note.is_some(),
            "the flattened form is still tolerated with its note"
        );
        assert!(check_action_fields(&normalized).is_err());

        let tagged = json!({"action": {"click": {"x": 1, "y": 1}}, "foo": 2});
        assert!(normalize_action(tagged["action"].clone(), &tagged).is_err());
    }

    /// A combined observation carries a screenshot and ref marks only on a full observation.
    #[test]
    fn observe_screenshot_and_mark_are_validated() {
        let observe = ACTION_ENTRIES
            .iter()
            .find(|entry| entry["properties"].get("observe").is_some())
            .expect("the observe schema entry");
        let props = &observe["properties"]["observe"]["properties"];
        assert!(props.get("screenshot").is_some(), "{props}");
        assert!(props.get("mark").is_some(), "{props}");

        for payload in [
            json!({"screenshot": true}),
            json!({"mark": true}),
            json!({"screenshot": true, "mark": true}),
            json!({"screenshot": false, "mark": false}),
            json!({"screenshot": false, "depth": 2}),
        ] {
            assert!(
                validate_action(&parsed_action("observe", payload.clone())).is_ok(),
                "{payload} should be accepted"
            );
        }
        let err = refusal(&parsed_action(
            "observe",
            json!({"screenshot": false, "mark": true}),
        ));
        assert!(err.contains("screenshot"), "{err}");
        for payload in [
            json!({"screenshot": true, "depth": 2}),
            json!({"mark": true, "kind": "button"}),
            json!({"screenshot": true, "changed": true}),
            json!({"mark": true, "ref": "e1"}),
        ] {
            let err = refusal(&parsed_action("observe", payload.clone()));
            assert!(
                err.contains("full observation"),
                "{payload} should be refused: {err}"
            );
        }
    }

    #[test]
    fn mark_note_names_the_mark_cap() {
        let note = mark_note((180, 250));
        assert!(note.contains("first 200"), "{note}");
        assert_eq!(mark_note((2, 2)), " (elements marked: 2)");
    }

    #[derive(Default)]
    struct FakeState {
        observation: Option<core::Observation>,
        geometry: Option<core::SurfaceGeometry>,
        gone: bool,
        capture_ok: bool,
    }

    static FAKE_STATE: LazyLock<std::sync::Mutex<FakeState>> =
        LazyLock::new(|| std::sync::Mutex::new(FakeState::default()));
    static FAKE_BACKEND: FakeBackend = FakeBackend;

    struct FakeBackend;

    impl FakeBackend {
        fn state() -> std::sync::MutexGuard<'static, FakeState> {
            FAKE_STATE.lock().unwrap_poison()
        }
    }

    struct FakeBackendGuard;

    impl Drop for FakeBackendGuard {
        fn drop(&mut self) {
            *TEST_BACKEND.lock().unwrap_poison() = None;
            *FakeBackend::state() = FakeState::default();
            *CAPTURE_CACHE.lock().unwrap_poison() = None;
        }
    }

    fn fake_backend(state: FakeState) -> FakeBackendGuard {
        *FakeBackend::state() = state;
        *TEST_BACKEND.lock().unwrap_poison() = Some(&FAKE_BACKEND);
        FakeBackendGuard
    }

    #[async_trait::async_trait]
    impl Backend for FakeBackend {
        fn is_supported(&self) -> bool {
            true
        }
        async fn desktop_unavailable(&self) -> Option<String> {
            None
        }
        async fn capture_available(&self) -> bool {
            true
        }
        fn capture_unavailable_error(&self) -> anyhow::Error {
            anyhow::anyhow!("capture unavailable")
        }
        async fn list_apps(&self) -> anyhow::Result<core::AppListing> {
            Ok(core::AppListing::default())
        }
        async fn list_windows(
            &self,
            _app: Option<&core::AppInfo>,
        ) -> anyhow::Result<core::WindowListing> {
            Ok(core::WindowListing::default())
        }
        async fn surface_window(
            &self,
            _target: &core::TargetSpec,
        ) -> anyhow::Result<core::WindowInfo> {
            anyhow::bail!("not used")
        }
        async fn surface_geometry(
            &self,
            _target: &core::TargetSpec,
        ) -> anyhow::Result<core::SurfaceGeometry> {
            Self::state()
                .geometry
                .ok_or_else(|| anyhow::anyhow!("no geometry"))
        }
        async fn observe(&self, _target: &core::TargetSpec) -> anyhow::Result<core::Observation> {
            let state = Self::state();
            if state.gone {
                return Err(core::surface_gone("TestApp"));
            }
            state
                .observation
                .clone()
                .ok_or_else(|| anyhow::anyhow!("no observation"))
        }
        async fn act_on_element(
            &self,
            _target: &core::TargetSpec,
            _locator: &core::Locator,
            _act: core::ElementAct,
        ) -> anyhow::Result<core::Impact> {
            anyhow::bail!("not used")
        }
        async fn raw_input(
            &self,
            _target: &core::TargetSpec,
            _input: core::RawInput,
        ) -> anyhow::Result<core::Actuation> {
            anyhow::bail!("not used")
        }
        async fn cursor_position(&self) -> anyhow::Result<(f64, f64)> {
            Ok((0.0, 0.0))
        }
        async fn capture(
            &self,
            _target: &core::TargetSpec,
            budget: &core::CaptureBudget,
        ) -> anyhow::Result<core::Capture> {
            if !Self::state().capture_ok {
                anyhow::bail!("capture failed");
            }
            core::Capture::alloc(budget, "fake capture", 4, 4)
        }
    }

    fn fake_observation(x: f64) -> core::Observation {
        let child = core::UiNode {
            role: "AXButton".to_string(),
            name: Some("OK".to_string()),
            value: None,
            frame: Some((10.0, 10.0, 80.0, 24.0)),
            actions: vec!["press".to_string()],
            focused: false,
            children: Vec::new(),
        };
        let root = core::UiNode {
            role: "AXWindow".to_string(),
            name: Some("Sample".to_string()),
            value: None,
            frame: Some((0.0, 0.0, 800.0, 600.0)),
            actions: Vec::new(),
            focused: true,
            children: vec![child],
        };
        core::Observation {
            app_name: "TestApp".to_string(),
            window_title: Some("Sample".to_string()),
            surface: core::SurfaceGeometry {
                x,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            root,
            truncation: core::Truncation::default(),
        }
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn answer_reports_and_records_post_action_state() {
        let _backend = fake_backend(FakeState {
            observation: Some(fake_observation(0.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-observe-test".to_string()), async {
                let surface = core::TargetSpec::Focused;
                let text = answer(Delivered::OnSurface {
                    text: "clicked".to_string(),
                    surface,
                })
                .await;
                assert!(text.contains("[After:"), "{text}");
                assert!(text.contains("[e2]"), "{text}");
                assert!(core::resolve_ref("e2").is_ok(), "refs were recorded");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn post_action_observe_drops_a_target_confirmed_gone() {
        let _backend = fake_backend(FakeState {
            gone: true,
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-post-gone-test".to_string()), async {
                let target = core::TargetSpec::Window {
                    app_pid: Some(7),
                    app_name: "Beta".to_string(),
                    key: core::WindowKey::new("k1"),
                    label: "K1".to_string(),
                };
                let id = core::store_window_targets(std::slice::from_ref(&target))[0].clone();
                let obs = fake_observation(0.0);
                let counts = core::counts(&obs.root);
                core::store_observation(target.clone(), &obs);
                core::remember_look(&target, obs, counts);
                let text = answer(Delivered::OnSurface {
                    text: "clicked".to_string(),
                    surface: target.clone(),
                })
                .await;
                assert!(text.contains("could not observe"), "{text}");
                assert!(
                    core::get_target(&id).is_none(),
                    "dead target id was dropped"
                );
                assert!(core::with_look(&target).is_none(), "dead look was dropped");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn coordinate_guard_refuses_a_changed_surface_and_refreshes_it() {
        let surface = core::TargetSpec::Focused;
        let before = fake_observation(0.0);
        let counts = core::counts(&before.root);
        let _backend = fake_backend(FakeState {
            observation: Some(fake_observation(20.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-guard-test".to_string()), async {
                record_observation_unpinned(&surface, before, counts);
                let report = guard_coordinate_action(&surface, &[(10.0, 10.0)])
                    .await
                    .expect("the moved surface is refused");
                assert!(report.starts_with(core::ERR_STALE_ELEMENT), "{report}");
                assert!(report.contains("moved by"), "{report}");
                assert!(report.contains("Refs refreshed"), "{report}");
                assert!(core::resolve_ref("e2").is_ok(), "refs were refreshed");
                assert!(
                    guard_coordinate_action(&surface, &[(10.0, 10.0)])
                        .await
                        .is_none(),
                    "the refreshed look matches the current surface"
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn stale_refresh_drops_a_target_confirmed_gone() {
        let _backend = fake_backend(FakeState {
            gone: true,
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-refresh-test".to_string()), async {
                let target = core::TargetSpec::Window {
                    app_pid: Some(7),
                    app_name: "Beta".to_string(),
                    key: core::WindowKey::new("k1"),
                    label: "K1".to_string(),
                };
                let id = core::store_window_targets(std::slice::from_ref(&target))[0].clone();
                let obs = fake_observation(0.0);
                let counts = core::counts(&obs.root);
                core::store_observation(target.clone(), &obs);
                core::remember_look(&target, obs, counts);
                let err = core::taxonomy_error(core::ERR_STALE_ELEMENT, "ref e1 changed");
                let report = refresh_stale_ref(Some(&id), "e1", err).await;
                assert!(report.contains("could not be observed"), "{report}");
                assert!(
                    core::get_target(&id).is_none(),
                    "dead target id was dropped"
                );
                assert!(core::with_look(&target).is_none(), "dead look was dropped");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn capture_paths_are_taken_by_the_capture_call_and_cleared_on_failure() {
        let _backend = fake_backend(FakeState {
            capture_ok: true,
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-capture-test".to_string()), async {
                let surface = core::TargetSpec::Focused;
                let summary = capture_on(&surface, None, None)
                    .await
                    .expect("capture succeeds");
                assert!(summary.contains("screenshot of"), "{summary}");
                let key = core::agent_key();
                assert!(CAPTURES.lock().unwrap_poison().contains_key(&key));
                let action = parsed_action("observe", json!({"screenshot": true}));
                let path = take_capture_path(&action).expect("the capture path is taken");
                assert!(!CAPTURES.lock().unwrap_poison().contains_key(&key));
                let _ = std::fs::remove_file(path);

                CAPTURES
                    .lock()
                    .unwrap_poison()
                    .insert(key.clone(), PathBuf::from("stale.png"));
                *FakeBackend::state() = FakeState {
                    capture_ok: false,
                    ..FakeState::default()
                };
                assert!(capture_on(&surface, None, None).await.is_err());
                assert!(
                    !CAPTURES.lock().unwrap_poison().contains_key(&key),
                    "a failed capture clears the previous path"
                );
            })
            .await;
    }

    /// The gate refuses only on the platform's positive answer, naming the window.
    #[test]
    fn only_a_positive_off_desktop_answer_refuses() {
        let surface = core::TargetSpec::Window {
            app_pid: Some(10),
            app_name: "Chrome".to_string(),
            key: core::WindowKey::new("k1"),
            label: "Inbox".to_string(),
        };
        let err = desktop_verdict(&surface, Some(true)).expect_err("a window elsewhere is refused");
        let text = err.to_string();
        assert!(text.starts_with(core::ERR_OTHER_DESKTOP), "{text}");
        assert!(text.contains("window \"Inbox\" of Chrome"), "{text}");
        assert!(text.contains("desktop no display is showing"), "{text}");
        assert!(text.contains("nothing was captured or sent"), "{text}");
        assert!(desktop_verdict(&surface, Some(false)).is_ok());
        assert!(desktop_verdict(&surface, None).is_ok());
    }
}
