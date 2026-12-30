//! Computer (GUI observe/act) tool for the admin's Assistant.
//!
//! The platform-agnostic core lives in [`core`]; [`linux`], [`macos`], [`windows`] and [`stub`]
//! implement the backend. All GUI actions are serialized through a process-wide lock. macOS privacy
//! grants belong to MahBot itself; Windows refuses elevated windows and cannot reach the secure
//! desktop.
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
    describe_kind_name,
};
use crate::util::{TOOL_OUTPUT_BUDGET_CHARS, UnwrapPoison};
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
        from: Endpoint,
        to: Endpoint,
        target: Option<String>,
    },
    Cursor {},
    Wait {
        seconds: Option<f64>,
        until: Option<WaitCondition>,
    },
    /// Run several actions in order with a single post-action observation.
    Batch {
        actions: Vec<ComputerAction>,
        between_ms: Option<u64>,
    },
    /// Launch an application, or switch to it when it is already running.
    Launch {
        app: String,
    },
    /// Minimize, maximize, restore, move or close a window.
    Window {
        op: WindowOpKind,
        target: Option<String>,
        x: Option<f64>,
        y: Option<f64>,
        width: Option<f64>,
        height: Option<f64>,
    },
    /// Open a menu or choose a menu item along `path`.
    Menu {
        target: Option<String>,
        path: Vec<String>,
    },
    /// Read or write the system clipboard.
    Clipboard {
        op: ClipboardOp,
        text: Option<String>,
    },
    /// Move the pointer over an element ref or a point.
    Hover {
        target: Option<String>,
        #[serde(rename = "ref")]
        reference: Option<String>,
        x: Option<f64>,
        y: Option<f64>,
    },
    /// Hold one key down for a duration.
    Hold {
        keys: String,
        seconds: Option<f64>,
    },
    /// Set an element's value by ref, escalating to focus-and-type when needed.
    SetValue {
        target: Option<String>,
        #[serde(rename = "ref")]
        reference: String,
        text: String,
    },
}

/// One end of a drag: a normalized point or an element ref.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
enum Endpoint {
    Point([f64; 2]),
    Ref(String),
}

// `ComputerAction` derives `strum::EnumIter`, which builds every variant from `Default` field
// values to read its wire name; the tool always names a drag endpoint explicitly.
impl Default for Endpoint {
    fn default() -> Self {
        Self::Point([0.0, 0.0])
    }
}

impl Endpoint {
    fn reference(&self) -> Option<&str> {
        match self {
            Endpoint::Point(_) => None,
            Endpoint::Ref(reference) => Some(reference),
        }
    }
}

/// What a condition wait waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum WaitFor {
    Appear,
    Disappear,
    Change,
}

/// A condition a `wait` polls until it holds or its timeout expires.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WaitCondition {
    #[serde(rename = "for")]
    what: WaitFor,
    target: Option<String>,
    #[serde(rename = "ref")]
    reference: Option<String>,
    kind: Option<String>,
    name: Option<String>,
    timeout: Option<f64>,
}

impl WaitCondition {
    fn timeout_secs(&self) -> f64 {
        self.timeout.unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS)
    }

    fn describe(&self) -> String {
        let matcher = match (&self.reference, &self.kind, &self.name) {
            (Some(reference), _, _) => format!("ref {reference}"),
            (None, kind, name) => match (kind, name) {
                (Some(kind), name) => describe_kind_name(kind, name.as_deref()),
                (None, Some(name)) => format!("\"{name}\""),
                (None, None) => "the surface".to_string(),
            },
        };
        match self.what {
            WaitFor::Appear => format!("{matcher} appears"),
            WaitFor::Disappear => format!("{matcher} disappears"),
            WaitFor::Change => format!("{matcher} changes"),
        }
    }
}

/// The window operations the `window` action names. `Default` exists only for `ComputerAction`'s
/// `strum::EnumIter`; every call names the operation explicitly.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default, strum::IntoStaticStr,
)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
enum WindowOpKind {
    #[default]
    Minimize,
    Maximize,
    Restore,
    Move,
    Close,
}

/// The clipboard operations the `clipboard` action names. `Default` exists only for
/// `ComputerAction`'s `strum::EnumIter`; every call names the operation explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
enum ClipboardOp {
    #[default]
    Get,
    Set,
    Clear,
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

/// Whether a `batch` may run this action: it runs actions and waits, not a batch, observations or
/// listings.
fn batchable(action: &ComputerAction) -> bool {
    !matches!(
        action,
        ComputerAction::Batch { .. }
            | ComputerAction::Observe { .. }
            | ComputerAction::Screenshot { .. }
            | ComputerAction::Zoom { .. }
            | ComputerAction::Apps {}
            | ComputerAction::Windows { .. }
            | ComputerAction::Cursor {}
    )
}

/// The action names a `batch` step may name, for its schema's `propertyNames`.
static BATCH_ACTION_NAMES: LazyLock<Vec<String>> = LazyLock::new(|| {
    <ComputerAction as IntoEnumIterator>::iter()
        .filter(batchable)
        .map(|action| wire_name(&action))
        .collect()
});

const EXPECTED_ACTION_SHAPE: &str = "one of: {\"observe\":{\"target\":\"a1\"}}, \
    {\"observe\":{\"changed\":true}}, {\"observe\":{\"ref\":\"e3\",\"kind\":\"button\"}}, \
    {\"observe\":{\"target\":\"a1\",\"screenshot\":true,\"mark\":true}}, \
    {\"screenshot\":{\"target\":\"screen\"}}, \
    {\"zoom\":{\"target\":\"a1\",\"region\":[x0,y0,x1,y1]}}, {\"apps\":{}}, \
    {\"windows\":{\"app\":\"Safari\"}}, \
    {\"click\":{\"ref\":\"e3\"} or {\"x\":<0-1000>,\"y\":<0-1000>}}, \
    {\"type\":{\"text\":\"...\"}}, {\"set_value\":{\"ref\":\"e3\",\"text\":\"...\"}}, \
    {\"press\":{\"keys\":\"cmd+shift+t\"}}, {\"hold\":{\"keys\":\"shift\",\"seconds\":1}}, \
    {\"scroll\":{\"direction\":\"down\",\"amount\":3}}, \
    {\"drag\":{\"from\":[x,y] or \"e3\",\"to\":[x,y] or \"e4\"}}, {\"hover\":{\"x\":<0-1000>,\"y\":<0-1000>}}, \
    {\"cursor\":{}}, {\"wait\":{\"seconds\":2}}, \
    {\"wait\":{\"until\":{\"for\":\"appear\",\"kind\":\"button\",\"name\":\"Save\",\"timeout\":5}}}, \
    {\"batch\":{\"actions\":[{\"click\":{\"ref\":\"e3\"}},{\"type\":{\"text\":\"hi\"}},{\"press\":{\"keys\":\"enter\"}}],\"between_ms\":100}}, \
    {\"launch\":{\"app\":\"Safari\"}}, {\"window\":{\"op\":\"maximize\",\"target\":\"w2\"}}, \
    {\"menu\":{\"path\":[\"File\",\"Export\"]}}, \
    {\"clipboard\":{\"op\":\"get\"}} or {\"clipboard\":{\"op\":\"set\",\"text\":\"...\"}}";

/// Wheel ticks a `scroll` moves when `amount` is omitted.
const DEFAULT_SCROLL_AMOUNT: u32 = 3;

/// Longest a `wait` holds the action lock: a fixed pause, and a condition's timeout.
const MAX_WAIT_SECS: f64 = 10.0;
const DEFAULT_WAIT_TIMEOUT_SECS: f64 = 5.0;

/// How long a `hold` keeps a key down when `seconds` is omitted.
const DEFAULT_HOLD_SECS: f64 = 0.5;

/// Ceilings on one `batch`: actions, the pause between them, and the total time the batch can
/// hold the input lock for — its waits, holds, pauses and each step's own bounded polling.
const MAX_BATCH_ACTIONS: usize = 20;
const MAX_BATCH_BETWEEN_MS: u64 = 5_000;
const MAX_BATCH_SECS: f64 = 20.0;

/// Ceiling on a `menu` path's depth.
const MAX_MENU_PATH: usize = 8;

/// The modifiers a click names, one schema entry each — and the most a click may carry.
const MODIFIERS: [&str; 4] = ["cmd", "ctrl", "alt", "shift"];

/// The chord that selects all text in the focused field on this platform.
#[cfg(target_os = "macos")]
const SELECT_ALL_CHORD: &str = "cmd+a";
#[cfg(not(target_os = "macos"))]
const SELECT_ALL_CHORD: &str = "ctrl+a";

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
            "Click a ref or point; background first, escalating to coordinates.",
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
            "Set value by ref (background first) or type into focus.",
            &["text"],
            &json!({
                "text": {"type": "string"},
                "target": {"type": "string"},
                "ref": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "set_value",
            "Set an element's value by ref.",
            &["ref", "text"],
            &json!({
                "target": {"type": "string"},
                "ref": {"type": "string"},
                "text": {"type": "string"}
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
            "Drag between two points or element refs.",
            &["from", "to"],
            &json!({
                "from": {"oneOf": [
                    {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
                    {"type": "string"}
                ]},
                "to": {"oneOf": [
                    {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
                    {"type": "string"}
                ]},
                "target": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "hover",
            "Move the pointer over a ref or point.",
            &[],
            &json!({
                "target": {"type": "string"},
                "ref": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"}
            }),
        ),
        super::action_entry_schema("cursor", "Report pointer position.", &[], &json!({})),
        super::action_entry_schema(
            "wait",
            "Pause, or wait for an element or the surface to change.",
            &[],
            &json!({
                "seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_WAIT_SECS},
                "until": {
                    "type": "object",
                    "properties": {
                        "for": {"type": "string", "enum": ["appear", "disappear", "change"]},
                        "target": {"type": "string"},
                        "ref": {"type": "string"},
                        "kind": {"type": "string"},
                        "name": {"type": "string"},
                        "timeout": {"type": "number", "exclusiveMinimum": 0, "maximum": MAX_WAIT_SECS}
                    },
                    "required": ["for"],
                    "additionalProperties": false
                }
            }),
        ),
        super::action_entry_schema(
            "batch",
            "Run several actions in one call with one post-action observation.",
            &["actions"],
            &json!({
                "actions": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_BATCH_ACTIONS,
                    "items": {
                        "type": "object",
                        "title": "batch action",
                        "propertyNames": {"enum": &*BATCH_ACTION_NAMES}
                    },
                    "description": "Action objects to run in order."
                },
                "between_ms": {"type": "integer", "minimum": 0, "maximum": MAX_BATCH_BETWEEN_MS}
            }),
        ),
        super::action_entry_schema(
            "launch",
            "Launch an application, or switch to it if running.",
            &["app"],
            &json!({
                "app": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "window",
            "Minimize, maximize, restore, move or close a window.",
            &["op"],
            &json!({
                "op": {"type": "string", "enum": ["minimize", "maximize", "restore", "move", "close"]},
                "target": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "width": {"type": "number"},
                "height": {"type": "number"}
            }),
        ),
        super::action_entry_schema(
            "menu",
            "Open a menu or choose a menu item along a path.",
            &["path"],
            &json!({
                "target": {"type": "string"},
                "path": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_MENU_PATH,
                    "items": {"type": "string"}
                }
            }),
        ),
        super::action_entry_schema(
            "clipboard",
            "Read or write the system clipboard.",
            &["op"],
            &json!({
                "op": {"type": "string", "enum": ["get", "set", "clear"]},
                "text": {"type": "string"}
            }),
        ),
        super::action_entry_schema(
            "hold",
            "Hold a key down for a duration.",
            &["keys"],
            &json!({
                "keys": {"type": "string"},
                "seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": core::MAX_HOLD_SECS}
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
    if let Some(extra) = payload.keys().find(|key| !accepted.contains(&key.as_str())) {
        anyhow::bail!(
            "{name} does not take '{extra}' — its arguments are: {}",
            if accepted.is_empty() {
                "none".to_string()
            } else {
                accepted.join(", ")
            }
        );
    }
    if name == "batch"
        && let Some(actions) = payload.get("actions").and_then(Value::as_array)
    {
        for (index, item) in actions.iter().enumerate() {
            check_action_fields(item)
                .map_err(|e| anyhow::anyhow!("batch step {}: {e}", index + 1))?;
        }
    }
    Ok(())
}

/// Check every argument before the lock is taken and before anything is captured or looked up.
#[expect(clippy::too_many_lines)] // one arm per action reads as one table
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
            modifiers,
            ..
        } => check_click(
            target.as_deref(),
            reference.as_deref(),
            *x,
            *y,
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
            check_endpoint("drag start", from)?;
            check_endpoint("drag end", to)?;
            check_opt_arg("target", target.as_deref())?;
        }
        ComputerAction::Wait { seconds, until } => match (seconds, until) {
            (Some(seconds), None) => {
                if !seconds.is_finite() || *seconds <= 0.0 || *seconds > MAX_WAIT_SECS {
                    anyhow::bail!("wait seconds must be in (0, {MAX_WAIT_SECS}] — got {seconds}");
                }
            }
            (None, Some(until)) => check_wait_condition(until)?,
            (Some(_), Some(_)) => anyhow::bail!("wait takes seconds or until, not both"),
            (None, None) => anyhow::bail!("wait needs seconds or until"),
        },
        ComputerAction::Batch {
            actions,
            between_ms,
        } => check_batch(actions, *between_ms)?,
        ComputerAction::Launch { app } => {
            if app.trim().is_empty() {
                anyhow::bail!("launch needs an app name or id");
            }
            core::check_arg_len("app", app)?;
        }
        ComputerAction::Window {
            op,
            target,
            x,
            y,
            width,
            height,
        } => {
            check_opt_arg("target", target.as_deref())?;
            if target.as_deref().is_some_and(|t| t.trim() == "screen") {
                anyhow::bail!("screen is not a window — pass a window or application target");
            }
            match op {
                WindowOpKind::Move => {
                    if coord_pair(*x, *y, "window position")?.is_none() {
                        anyhow::bail!(
                            "window move needs x and y — the window's new top-left corner, \
                             normalized 0-{:.0} of the screen",
                            core::NORMALIZED_MAX
                        );
                    }
                    match (width, height) {
                        (Some(w), Some(h)) => {
                            for (field, v) in [("width", *w), ("height", *h)] {
                                if !v.is_finite() || v <= 0.0 || v > core::NORMALIZED_MAX {
                                    anyhow::bail!(
                                        "window {field} must be in (0, {:.0}] — got {v}",
                                        core::NORMALIZED_MAX
                                    );
                                }
                            }
                        }
                        (None, None) => {}
                        _ => {
                            anyhow::bail!("window move takes width and height together, or neither")
                        }
                    }
                }
                _ => {
                    if x.is_some() || y.is_some() || width.is_some() || height.is_some() {
                        anyhow::bail!(
                            "window {} takes no x, y, width or height — those belong to move",
                            <&'static str>::from(*op)
                        );
                    }
                }
            }
        }
        ComputerAction::Menu { target, path } => {
            check_opt_arg("target", target.as_deref())?;
            if path.is_empty() {
                anyhow::bail!("menu needs a path — at least one menu title");
            }
            if path.len() > MAX_MENU_PATH {
                anyhow::bail!(
                    "menu path takes at most {MAX_MENU_PATH} entries — got {}",
                    path.len()
                );
            }
            for item in path {
                if item.trim().is_empty() {
                    anyhow::bail!("menu path entries must not be empty");
                }
                core::check_arg_len("menu item", item)?;
            }
        }
        ComputerAction::Clipboard { op, text } => match op {
            ClipboardOp::Set => {
                let Some(text) = text else {
                    anyhow::bail!("clipboard set needs text");
                };
                core::check_arg_len("text", text)?;
            }
            ClipboardOp::Get | ClipboardOp::Clear => {
                if text.is_some() {
                    anyhow::bail!("clipboard get and clear take no text");
                }
            }
        },
        ComputerAction::Hover {
            target,
            reference,
            x,
            y,
        } => {
            check_opt_arg("target", target.as_deref())?;
            check_opt_arg("ref", reference.as_deref())?;
            match (reference, x, y) {
                (Some(_), None, None) => {}
                (Some(_), _, _) => anyhow::bail!("hover takes a ref or x/y, never both"),
                (None, Some(_), Some(_)) => {
                    coord_pair(*x, *y, "hover point")?;
                }
                (None, x, y) => anyhow::bail!(
                    "hover needs a ref or both x and y — got {}",
                    match (x, y) {
                        (Some(_), None) => "x alone",
                        (None, Some(_)) => "y alone",
                        _ => "neither",
                    }
                ),
            }
        }
        ComputerAction::Hold { keys, seconds } => {
            if keys.trim().is_empty() {
                anyhow::bail!("hold needs a key name");
            }
            core::check_arg_len("keys", keys)?;
            let seconds = seconds.unwrap_or(DEFAULT_HOLD_SECS);
            if !seconds.is_finite() || seconds <= 0.0 || seconds > core::MAX_HOLD_SECS {
                anyhow::bail!(
                    "hold seconds must be in (0, {}] — got {seconds}",
                    core::MAX_HOLD_SECS
                );
            }
        }
        ComputerAction::SetValue {
            target,
            reference,
            text,
        } => {
            check_opt_arg("target", target.as_deref())?;
            if reference.trim().is_empty() {
                anyhow::bail!("set_value needs a ref");
            }
            core::check_arg_len("ref", reference)?;
            core::check_arg_len("text", text)?;
        }
    }
    Ok(())
}

fn check_endpoint(field: &str, endpoint: &Endpoint) -> anyhow::Result<()> {
    match endpoint {
        Endpoint::Point([x, y]) => core::check_point(field, *x, *y),
        Endpoint::Ref(reference) => {
            if reference.trim().is_empty() {
                anyhow::bail!("{field} ref must not be empty");
            }
            core::check_arg_len(field, reference)
        }
    }
}

fn check_wait_condition(cond: &WaitCondition) -> anyhow::Result<()> {
    check_opt_arg("until target", cond.target.as_deref())?;
    check_opt_arg("until ref", cond.reference.as_deref())?;
    check_opt_arg("until kind", cond.kind.as_deref())?;
    check_opt_arg("until name", cond.name.as_deref())?;
    if cond.reference.is_some() && (cond.kind.is_some() || cond.name.is_some()) {
        anyhow::bail!(
            "wait until takes ref or kind/name, never both — a ref already names the element"
        );
    }
    if matches!(cond.what, WaitFor::Appear | WaitFor::Disappear)
        && cond.reference.is_none()
        && cond.kind.is_none()
        && cond.name.is_none()
    {
        anyhow::bail!(
            "wait until {} needs ref, kind or name — name the element to watch",
            match cond.what {
                WaitFor::Appear => "appear",
                WaitFor::Disappear => "disappear",
                WaitFor::Change => "change",
            }
        );
    }
    let timeout = cond.timeout_secs();
    if !timeout.is_finite() || timeout <= 0.0 || timeout > MAX_WAIT_SECS {
        anyhow::bail!("wait until timeout must be in (0, {MAX_WAIT_SECS}] — got {timeout}");
    }
    Ok(())
}

fn check_batch(actions: &[ComputerAction], between_ms: Option<u64>) -> anyhow::Result<()> {
    if actions.is_empty() {
        anyhow::bail!("batch needs at least one action");
    }
    if actions.len() > MAX_BATCH_ACTIONS {
        anyhow::bail!(
            "batch takes at most {MAX_BATCH_ACTIONS} actions — got {}",
            actions.len()
        );
    }
    if let Some(ms) = between_ms
        && ms > MAX_BATCH_BETWEEN_MS
    {
        anyhow::bail!("batch between_ms must be at most {MAX_BATCH_BETWEEN_MS} — got {ms}");
    }
    let mut busy_secs = 0.0;
    for (index, item) in actions.iter().enumerate() {
        let step = index + 1;
        if !batchable(item) {
            anyhow::bail!(
                "batch step {step} is not an actuating action — a batch runs actions and waits, \
                 not observations or listings"
            );
        }
        validate_action(item).map_err(|e| anyhow::anyhow!("batch step {step}: {e}"))?;
        match item {
            ComputerAction::Wait { seconds, until } => {
                busy_secs += match (seconds, until) {
                    (Some(seconds), _) => *seconds,
                    (_, Some(until)) => until.timeout_secs(),
                    _ => 0.0,
                };
            }
            ComputerAction::Hold { seconds, .. } => {
                busy_secs += seconds.unwrap_or(DEFAULT_HOLD_SECS);
            }
            other => busy_secs += step_ceiling(other).as_secs_f64(),
        }
    }
    let busy_duration = Duration::from_secs_f64(busy_secs);
    let gap_duration = Duration::from_millis(
        between_ms
            .unwrap_or(0)
            .saturating_mul(actions.len().saturating_sub(1) as u64),
    );
    let total = busy_duration + gap_duration;
    if total > Duration::from_secs_f64(MAX_BATCH_SECS) {
        anyhow::bail!(
            "batch holds input for {:.1}s ({:.1}s of waits, holds and step polling plus {:.1}s of \
             between-step pauses) — at most {MAX_BATCH_SECS}s fits in one batch",
            total.as_secs_f64(),
            busy_duration.as_secs_f64(),
            gap_duration.as_secs_f64()
        );
    }
    Ok(())
}

/// A budget estimate of a step's own bounded polling: a launch polls for its application, a
/// window transition for its frame (a restore runs both the full-screen settle and the zoom
/// confirm), and each menu level for its submenu and items. It covers the longest (macOS) poll
/// phases, so a platform that polls less is over-counted a little; the batch cap estimates the
/// lock hold rather than accounting every platform call.
fn step_ceiling(action: &ComputerAction) -> Duration {
    match action {
        ComputerAction::Launch { .. } => {
            // A launch waits for the application; a switch to a running one waits for it to take
            // the front. One of the two paths runs, never both.
            polls(core::LAUNCH_POLL, core::LAUNCH_POLL_ATTEMPTS)
                .max(polls(core::WINDOW_SETTLE, core::WINDOW_SETTLE_ATTEMPTS))
        }
        ComputerAction::Window {
            op: WindowOpKind::Maximize,
            ..
        } => polls(core::WINDOW_SETTLE, core::WINDOW_SETTLE_ATTEMPTS),
        ComputerAction::Window {
            op: WindowOpKind::Restore,
            ..
        } => polls(core::WINDOW_SETTLE, 2 * core::WINDOW_SETTLE_ATTEMPTS),
        ComputerAction::Menu { path, .. } => polls(
            core::SUBMENU_POLL,
            2 * core::SUBMENU_POLL_ATTEMPTS * path.len().saturating_sub(1),
        ),
        _ => Duration::ZERO,
    }
}

/// `pause` × `attempts`, saturating rather than wrapping. Attempts are bounded constants or the
/// validated menu path length, so the cast cannot truncate.
#[expect(clippy::cast_possible_truncation)]
fn polls(pause: Duration, attempts: usize) -> Duration {
    pause.saturating_mul(attempts as u32)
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

/// A click names an element ref or a point, never both.
fn check_click(
    target: Option<&str>,
    reference: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
    modifiers: Option<&[core::Modifier]>,
) -> anyhow::Result<()> {
    check_opt_arg("target", target)?;
    check_opt_arg("ref", reference)?;
    match (reference, x, y) {
        (Some(_), None, None) => check_modifiers(modifiers)?,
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
                    "description": "One action, or a batch of actions, per call.",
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

/// Whether an action needs the interactive desktop; listing, windows, clipboard and a fixed wait do
/// not.
fn needs_desktop(action: &ComputerAction) -> bool {
    match action {
        ComputerAction::Apps {}
        | ComputerAction::Windows { .. }
        | ComputerAction::Clipboard { .. } => false,
        ComputerAction::Wait { until, .. } => until.is_some(),
        ComputerAction::Batch { actions, .. } => actions.iter().any(needs_desktop),
        _ => true,
    }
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
             windows, reading the clipboard, and a fixed wait still work"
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
        ComputerAction::SetValue {
            target,
            reference,
            text,
        } => set_value(target.as_deref(), reference, text).await,
        ComputerAction::Press { keys } => press(keys).await,
        ComputerAction::Hold { keys, seconds } => hold(keys, *seconds).await,
        ComputerAction::Scroll {
            direction,
            amount,
            target,
            x,
            y,
        } => scroll(*direction, *amount, target.as_deref(), *x, *y).await,
        ComputerAction::Drag { from, to, target } => drag(from, to, target.as_deref()).await,
        ComputerAction::Hover {
            target,
            reference,
            x,
            y,
        } => hover(target.as_deref(), reference.as_deref(), *x, *y).await,
        ComputerAction::Cursor {} => Ok(Delivered::Read(cursor().await?)),
        ComputerAction::Wait { seconds, until } => wait_action(*seconds, until.as_ref()).await,
        ComputerAction::Batch {
            actions,
            between_ms,
        } => run_batch(actions, *between_ms).await,
        ComputerAction::Launch { app } => launch(app).await,
        ComputerAction::Window {
            op,
            target,
            x,
            y,
            width,
            height,
        } => window_action(*op, target.as_deref(), *x, *y, *width, *height).await,
        ComputerAction::Menu { target, path } => menu(target.as_deref(), path).await,
        ComputerAction::Clipboard { op, text } => clipboard(*op, text.as_deref()).await,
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

/// Hold one key down for a duration; like a chord it goes to the focused application.
async fn hold(keys: &str, seconds: Option<f64>) -> anyhow::Result<Delivered> {
    let seconds = seconds.unwrap_or(DEFAULT_HOLD_SECS);
    let actuation = backend()
        .raw_input(
            &TargetSpec::Focused,
            core::RawInput::KeyHold {
                key: keys.to_string(),
                seconds,
            },
        )
        .await?;
    Ok(Delivered::Global(core::impact_text(
        format!("held {keys} for {seconds}s — a held key goes to the focused application"),
        actuation.impact,
    )))
}

/// A drag states both ends of its gesture as points or element refs on one surface.
async fn drag(from: &Endpoint, to: &Endpoint, target: Option<&str>) -> anyhow::Result<Delivered> {
    let mut surface: Option<TargetSpec> = None;
    let from_point = resolve_endpoint(from, target, &mut surface).await?;
    let to_point = resolve_endpoint(to, target, &mut surface).await?;
    let surface = match surface {
        Some(surface) => surface,
        None => resolve_surface(target).await?,
    };
    // A drag from or to a ref is aimed by the ref's fresh centre, not by remembered coordinates.
    let guarded = from.reference().is_none() && to.reference().is_none();
    if guarded
        && let Some(report) = guard_coordinate_action(&surface, &[from_point, to_point]).await
    {
        return Ok(Delivered::Refused(report));
    }
    let gesture = core::RawInput::Drag {
        from: from_point,
        to: to_point,
    };
    let actuation = deliver_aimed(&surface, gesture.clone()).await?;
    let mut text = match &actuation.placed {
        Some(placed) => format!(
            "dragged {}{} — input {} to {}",
            placed.describe(),
            on_surface(&surface, Some(placed)),
            point_text(from_point),
            point_text(to_point)
        ),
        None => format!(
            "dragged{}{UNREAD_POSITION} — input {} to {}",
            on_surface(&surface, None),
            point_text(from_point),
            point_text(to_point)
        ),
    };
    if let Some(reference) = from.reference() {
        let _ = write!(text, " (from element {reference})");
    }
    if let Some(reference) = to.reference() {
        let _ = write!(text, " (to element {reference})");
    }
    text.push_str(unpinned_clause(&surface, &gesture));
    Ok(Delivered::OnSurface {
        text: core::impact_text(text, actuation.impact),
        surface,
    })
}

/// Resolve one drag endpoint: a point as given, a ref to its element's current centre. The first
/// ref also pins the surface; two refs must name the same one.
async fn resolve_endpoint(
    endpoint: &Endpoint,
    target: Option<&str>,
    surface: &mut Option<TargetSpec>,
) -> anyhow::Result<(f64, f64)> {
    match endpoint {
        Endpoint::Point([x, y]) => {
            core::check_point("drag point", *x, *y)?;
            Ok((*x, *y))
        }
        Endpoint::Ref(reference) => {
            let (locator, cache_target) = core::resolve_ref(reference)?;
            ensure_ref_target_match(reference, target, &cache_target)?;
            match surface {
                Some(existing) if existing != &cache_target => anyhow::bail!(
                    "drag endpoints belong to different surfaces — {} and {}; a drag runs on \
                     one surface",
                    existing.describe(),
                    cache_target.describe()
                ),
                Some(_) => {}
                None => *surface = Some(cache_target.clone()),
            }
            backend().element_center(&cache_target, &locator).await
        }
    }
}

/// Move the pointer over an element ref or a point without pressing a button.
async fn hover(
    target: Option<&str>,
    reference: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
) -> anyhow::Result<Delivered> {
    let (surface, point, from_ref) = if let Some(reference) = reference {
        let (locator, cache_target) = core::resolve_ref(reference)?;
        ensure_ref_target_match(reference, target, &cache_target)?;
        let point = backend().element_center(&cache_target, &locator).await?;
        (cache_target, point, Some(reference))
    } else {
        let point = coord_pair(x, y, "hover point")?
            .ok_or_else(|| anyhow::anyhow!("hover needs a ref or both x and y"))?;
        let surface = resolve_surface(target).await?;
        if let Some(report) = guard_coordinate_action(&surface, &[point]).await {
            return Ok(Delivered::Refused(report));
        }
        (surface, point, None)
    };
    let input = core::RawInput::MouseMove { point };
    let actuation = deliver_aimed(&surface, input).await?;
    let mut text = match &actuation.placed {
        Some(placed) => format!(
            "moved pointer to {}{}",
            placed.describe(),
            on_surface(&surface, Some(placed))
        ),
        None => format!(
            "moved pointer{}{UNREAD_POSITION}",
            on_surface(&surface, None)
        ),
    };
    if let Some(reference) = from_ref {
        let _ = write!(text, " (element {reference})");
    }
    let _ = write!(text, " — input {}", point_text(point));
    Ok(Delivered::OnSurface {
        text: core::impact_text(text, actuation.impact),
        surface,
    })
}

/// Set an element's value by ref: background `SetValue` first, focus-and-type as the escalation.
async fn set_value(target: Option<&str>, reference: &str, text: &str) -> anyhow::Result<Delivered> {
    let (locator, cache_target) = core::resolve_ref(reference)?;
    ensure_ref_target_match(reference, target, &cache_target)?;
    match backend()
        .act_on_element(
            &cache_target,
            &locator,
            core::ElementAct::SetValue {
                text: text.to_string(),
            },
        )
        .await
    {
        Ok(impact) => Ok(Delivered::OnSurface {
            text: core::impact_text(
                format!(
                    "set value on element {reference} in {}",
                    cache_target.describe()
                ),
                impact,
            ),
            surface: cache_target,
        }),
        Err(err) if should_escalate(&err) => {
            escalate_set_value(&cache_target, &locator, reference, text, &err).await
        }
        Err(err) => Err(err),
    }
}

async fn escalate_set_value(
    surface: &TargetSpec,
    locator: &core::Locator,
    reference: &str,
    text: &str,
    reason: &anyhow::Error,
) -> anyhow::Result<Delivered> {
    let point = backend().element_center(surface, locator).await?;
    let click = core::RawInput::Click {
        point,
        button: MouseButton::Left,
        double: false,
        modifiers: Vec::new(),
    };
    deliver_aimed(surface, click).await?;
    backend()
        .raw_input(
            &TargetSpec::Focused,
            core::RawInput::KeyChord {
                chord: SELECT_ALL_CHORD.to_string(),
            },
        )
        .await?;
    // Typing nothing would leave the old value selected instead of cleared, so an empty value
    // deletes the selection.
    let focused = TargetSpec::Focused;
    let (target, input, typed) = if text.is_empty() {
        (
            &focused,
            core::RawInput::KeyChord {
                chord: "delete".to_string(),
            },
            "the selected value was deleted".to_string(),
        )
    } else {
        (
            surface,
            core::RawInput::TypeText {
                text: text.to_string(),
            },
            format!("{} chars were typed", text.chars().count()),
        )
    };
    let actuation = backend().raw_input(target, input).await?;
    let out = core::impact_text(
        format!(
            "set value on element {reference} in {} by focusing it: background set-value was \
             refused ({}), so it was clicked at {} and {typed}",
            surface.describe(),
            short_reason(reason),
            point_text(point),
        ),
        actuation.impact,
    );
    Ok(Delivered::OnSurface {
        text: out,
        surface: surface.clone(),
    })
}

fn short_reason(err: &anyhow::Error) -> String {
    crate::util::truncate(&err.to_string(), 160)
}

/// Refusals that are not worth escalating: a retry through coordinates cannot clear them.
const ESCALATION_HARD_REFUSALS: &[&str] = &[
    core::ERR_STALE_ELEMENT,
    core::ERR_PERMISSION_DENIED,
    core::ERR_SURFACE_GONE,
    core::ERR_DESKTOP_UNAVAILABLE,
    core::ERR_OTHER_DESKTOP,
    core::ERR_SELF_TARGET,
    core::ERR_BLOCKED,
    core::ERR_AMBIGUOUS_LOCATOR,
    core::ERR_NOT_MATCHED,
    core::ERR_DEGRADED,
];

/// Whether a failed background element action should be retried through coordinate input: the
/// platform cannot deliver it through accessibility, or it failed outside a taxonomy refusal.
fn should_escalate(err: &anyhow::Error) -> bool {
    !err.chain().any(|cause| {
        let text = cause.to_string();
        ESCALATION_HARD_REFUSALS
            .iter()
            .any(|word| text.starts_with(word))
    })
}

/// Poll interval for a condition wait.
const WAIT_POLL: Duration = Duration::from_millis(150);
/// Poll interval for a screen wait: each poll takes a full still, so it is slower than a tree read.
const SCREEN_WAIT_POLL: Duration = Duration::from_millis(400);

/// What a `wait.until` matches against the observed tree: an element ref's recorded identity, or
/// kind/name fields.
enum WaitMatcher {
    Locator(core::Locator),
    Fields {
        kind: Option<String>,
        name: Option<String>,
    },
}

impl WaitMatcher {
    fn has_matcher(&self) -> bool {
        match self {
            Self::Locator(_) => true,
            Self::Fields { kind, name } => kind.is_some() || name.is_some(),
        }
    }

    fn present(&self, root: &core::UiNode) -> bool {
        match self {
            Self::Locator(locator) => core::locator_matches(root, locator),
            Self::Fields { kind, name } => {
                core::find_element(root, kind.as_deref(), name.as_deref()).is_some()
            }
        }
    }

    fn differs(&self, before: &core::Observation, after: &core::Observation) -> bool {
        match self {
            Self::Locator(locator) => core::locator_differs(before, after, locator),
            Self::Fields { kind, name } => {
                core::element_differs(before, after, kind.as_deref(), name.as_deref())
            }
        }
    }
}

struct WaitOutcome {
    met: bool,
    description: String,
    elapsed: f64,
    surface: TargetSpec,
    obs: Option<core::Observation>,
    last_error: Option<String>,
}

impl WaitOutcome {
    fn line(&self, detailed: bool) -> String {
        let tail = if detailed && self.obs.is_some() {
            "; current state:"
        } else {
            ""
        };
        if self.met {
            format!(
                "waited until {} — met after {:.1}s{tail}",
                self.description, self.elapsed
            )
        } else {
            format!(
                "wait until {} timed out after {:.1}s — condition not met within the timeout{tail}",
                self.description, self.elapsed
            )
        }
    }

    /// The wait's answer line, with the last read error when polling hit one.
    fn summary(&self, detailed: bool) -> String {
        let mut line = self.line(detailed);
        if let Some(err) = &self.last_error {
            let _ = write!(line, "; last read error: {err}");
        }
        line
    }
}

async fn wait_action(
    seconds: Option<f64>,
    until: Option<&WaitCondition>,
) -> anyhow::Result<Delivered> {
    if let Some(seconds) = seconds {
        tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
        return Ok(Delivered::Read(format!("waited {seconds}s")));
    }
    let Some(until) = until else {
        anyhow::bail!("wait needs seconds or until");
    };
    let outcome = wait_condition(until).await?;
    let mut prefix = outcome.summary(true);
    if let Some(obs) = outcome.obs {
        prefix.push('\n');
        Ok(Delivered::Read(observation_report(
            prefix,
            &outcome.surface,
            obs,
        )))
    } else {
        Ok(Delivered::Read(prefix))
    }
}

async fn wait_condition(cond: &WaitCondition) -> anyhow::Result<WaitOutcome> {
    // Resolve the surface and matcher once: a ref pins the surface it was observed on.
    let (surface, matcher) = match &cond.reference {
        Some(reference) => {
            let (locator, cache_target) = core::resolve_ref(reference)?;
            ensure_ref_target_match(reference, cond.target.as_deref(), &cache_target)?;
            (cache_target, WaitMatcher::Locator(locator))
        }
        None => (
            resolve_surface(cond.target.as_deref()).await?,
            WaitMatcher::Fields {
                kind: cond.kind.clone(),
                name: cond.name.clone(),
            },
        ),
    };
    if matches!(surface, TargetSpec::Screen) {
        if matcher.has_matcher() || !matches!(cond.what, WaitFor::Change) {
            anyhow::bail!(
                "the screen has no accessibility tree — wait on a window to watch an element, \
                 or wait for a change on the screen (for: change with no ref, kind or name)"
            );
        }
        return wait_screen_change(cond).await;
    }
    let timeout = cond.timeout_secs();
    let started = Instant::now();
    let deadline = started + Duration::from_secs_f64(timeout);
    let mut baseline: Option<core::Observation> = None;
    let mut last_obs: Option<core::Observation> = None;
    let mut last_error = None;
    loop {
        // A read error is retried like the poll loop retries it: only a gone surface ends the wait.
        match backend().observe(&surface).await {
            Ok(obs) => {
                let base = baseline.get_or_insert_with(|| obs.clone());
                if wait_met(cond, &matcher, base, &obs) {
                    // A condition met only by an observation that finished after the deadline is
                    // a timeout, not a wait that succeeded in time.
                    let met = within(deadline);
                    return Ok(WaitOutcome {
                        met,
                        description: cond.describe(),
                        elapsed: started.elapsed().as_secs_f64(),
                        surface,
                        obs: Some(obs),
                        last_error,
                    });
                }
                last_obs = Some(obs);
            }
            Err(err) if core::is_surface_gone(&err) => {
                forget_gone_surface(cond.target.as_deref(), Some(&surface));
                return Err(err);
            }
            Err(err) => last_error = Some(crate::util::cut_chars(&err.to_string(), 200)),
        }
        if !within(deadline) {
            return Ok(WaitOutcome {
                met: false,
                description: cond.describe(),
                elapsed: started.elapsed().as_secs_f64(),
                surface,
                obs: last_obs,
                last_error,
            });
        }
        tokio::time::sleep(WAIT_POLL.min(deadline.saturating_duration_since(Instant::now()))).await;
    }
}

/// Whether `deadline` still leaves time: a condition met or a poll made after it is a timeout.
fn within(deadline: Instant) -> bool {
    Instant::now() <= deadline
}

/// Whether `current` meets a wait condition, judged against the wait's first observation.
fn wait_met(
    cond: &WaitCondition,
    matcher: &WaitMatcher,
    baseline: &core::Observation,
    current: &core::Observation,
) -> bool {
    match cond.what {
        WaitFor::Appear => matcher.present(&current.root),
        WaitFor::Disappear => !matcher.present(&current.root),
        WaitFor::Change => {
            if matcher.has_matcher() {
                matcher.differs(baseline, current)
            } else {
                core::surface_differs(baseline, current)
            }
        }
    }
}

/// Wait until the screen's pixels change; the screen has no accessibility tree to observe.
async fn wait_screen_change(cond: &WaitCondition) -> anyhow::Result<WaitOutcome> {
    let timeout = cond.timeout_secs();
    let started = Instant::now();
    let deadline = started + Duration::from_secs_f64(timeout);
    let baseline = screen_fingerprint().await?;
    let mut last_error = None;
    let outcome = |met: bool, elapsed: f64, last_error: Option<String>| WaitOutcome {
        met,
        description: cond.describe(),
        elapsed,
        surface: TargetSpec::Screen,
        obs: None,
        last_error,
    };
    loop {
        if !within(deadline) {
            return Ok(outcome(false, started.elapsed().as_secs_f64(), last_error));
        }
        tokio::time::sleep(
            SCREEN_WAIT_POLL.min(deadline.saturating_duration_since(Instant::now())),
        )
        .await;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(outcome(false, started.elapsed().as_secs_f64(), last_error));
        }
        // A still takes time to capture: the capture is charged to the deadline, so a change seen
        // only after the timeout is not reported as met.
        match tokio::time::timeout(remaining, screen_fingerprint()).await {
            Ok(Ok(fingerprint)) => {
                // A capture that runs synchronously inside its first poll can overrun `remaining`
                // before the timeout fires, so the deadline is checked again once it returns.
                if !within(deadline) {
                    return Ok(outcome(false, started.elapsed().as_secs_f64(), last_error));
                }
                if fingerprint != baseline {
                    return Ok(outcome(true, started.elapsed().as_secs_f64(), last_error));
                }
            }
            Ok(Err(err)) => last_error = Some(crate::util::cut_chars(&err.to_string(), 200)),
            Err(_) => return Ok(outcome(false, started.elapsed().as_secs_f64(), last_error)),
        }
    }
}

/// A fingerprint of the screen's current pixels, for change detection between stills.
async fn screen_fingerprint() -> anyhow::Result<u64> {
    let budget = core::CaptureBudget::default();
    let capture = backend().capture(&TargetSpec::Screen, &budget).await?;
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in &capture.rgba {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Ok(hash ^ (u64::from(capture.width) << 32) ^ u64::from(capture.height))
}

/// Run several actions in order with a single post-action observation of the last surface.
async fn run_batch(
    actions: &[ComputerAction],
    between_ms: Option<u64>,
) -> anyhow::Result<Delivered> {
    let between = Duration::from_millis(between_ms.unwrap_or(0));
    let mut lines: Vec<String> = Vec::new();
    let mut last_surface: Option<TargetSpec> = None;
    for (index, item) in actions.iter().enumerate() {
        let step = index + 1;
        if index > 0 && !between.is_zero() {
            tokio::time::sleep(between).await;
        }
        if let ComputerAction::Wait { seconds, until } = item {
            match (seconds, until) {
                (Some(seconds), None) => {
                    tokio::time::sleep(Duration::from_secs_f64(*seconds)).await;
                    lines.push(format!("[{step}] waited {seconds}s"));
                    continue;
                }
                (None, Some(cond)) => match wait_condition(cond).await {
                    Ok(outcome) => {
                        lines.push(format!("[{step}] {}", outcome.summary(false)));
                        // A tree wait retargets the batch's post-observation; a screen wait has
                        // no tree to observe, so it leaves the surface alone.
                        if outcome.obs.is_some() {
                            last_surface = Some(outcome.surface);
                        }
                        if !outcome.met {
                            return Ok(batch_delivered(
                                lines,
                                Some(format!(
                                    "batch stopped at step {step}: the wait condition was not met"
                                )),
                                last_surface,
                            ));
                        }
                    }
                    Err(err) => {
                        return Ok(
                            stop_batch_with_error(item, step, lines, last_surface, err).await
                        );
                    }
                },
                _ => unreachable!("wait was validated"),
            }
            continue;
        }
        match Box::pin(dispatch(item)).await {
            Ok(Delivered::OnSurface { text, surface }) => {
                last_surface = Some(surface);
                lines.push(format!("[{step}] {text}"));
            }
            Ok(Delivered::Read(text) | Delivered::Global(text)) => {
                lines.push(format!("[{step}] {text}"));
            }
            Ok(Delivered::Refused(text)) => {
                lines.push(format!("[{step}] {text}"));
                lines.push(format!(
                    "batch stopped at step {step}: the step was refused before anything was sent"
                ));
                return Ok(Delivered::Read(lines.join("\n")));
            }
            Ok(Delivered::Unobservable { text, surface }) => {
                let hides_last = last_surface.as_ref().is_some_and(|last| {
                    *last == surface
                        || matches!(surface, TargetSpec::Focused)
                        || (matches!(surface, TargetSpec::App { .. })
                            && core::same_application(last, &surface))
                });
                if hides_last {
                    last_surface = None;
                }
                lines.push(format!("[{step}] {text}"));
                // A batch that ends by closing or minimizing a window has nothing left to observe
                // there, like the same standalone call.
                if index + 1 == actions.len() {
                    return Ok(Delivered::Read(lines.join("\n")));
                }
            }
            Err(err) => {
                return Ok(stop_batch_with_error(item, step, lines, last_surface, err).await);
            }
        }
    }
    Ok(batch_delivered(lines, None, last_surface))
}

/// End a batch on a failed step: a stale ref refreshes into a full observation report (returned as
/// a plain read so no second post-observation follows); any other error keeps the prior step lines
/// and the framework's next-step guidance.
async fn stop_batch_with_error(
    item: &ComputerAction,
    step: usize,
    mut lines: Vec<String>,
    last_surface: Option<TargetSpec>,
    err: anyhow::Error,
) -> Delivered {
    if let Some((target, reference)) = ref_action_target(item)
        && core::is_stale_element(&err)
    {
        let report = refresh_stale_ref(target, reference, err).await;
        lines.push(format!("[{step}] {report}"));
        lines.push(format!(
            "batch stopped at step {step}: the ref was stale and nothing was sent for that step"
        ));
        return Delivered::Read(lines.join("\n"));
    }
    forget_confirmed_gone(item, &err);
    let err = framework_next_step(item, err);
    batch_delivered(
        lines,
        Some(format!("batch stopped at step {step}: {err}")),
        last_surface,
    )
}

fn batch_delivered(
    mut lines: Vec<String>,
    failure: Option<String>,
    last_surface: Option<TargetSpec>,
) -> Delivered {
    if let Some(failure) = failure {
        lines.push(failure);
    }
    let text = lines.join("\n");
    match last_surface {
        Some(surface) => Delivered::OnSurface { text, surface },
        None => Delivered::Global(text),
    }
}

async fn launch(app_arg: &str) -> anyhow::Result<Delivered> {
    let trimmed = app_arg.trim();
    if trimmed == "screen" {
        anyhow::bail!("'screen' is a surface, not an app — use the 'apps' action to list apps");
    }
    if let Some((pid, name)) = core::get_target(trimmed)
        .and_then(|target| target.app().map(|(pid, name)| (pid, name.to_string())))
    {
        return activate_running(AppInfo { pid, name }).await;
    }
    if core::is_identifier(trimmed) {
        return Err(core::unknown_identifier(trimmed));
    }
    let apps = backend().list_apps().await?.apps;
    let running = trimmed
        .parse::<u32>()
        .ok()
        .and_then(|pid| apps.iter().find(|a| a.pid == Some(pid)).cloned())
        .or_else(|| {
            apps.iter()
                .find(|a| a.name.eq_ignore_ascii_case(trimmed))
                .cloned()
        });
    if let Some(app) = running {
        activate_running(app).await
    } else {
        let app = backend().launch_app(trimmed).await?;
        let text = format!("launched {}", app.name);
        delivered_for_app(app, text).await
    }
}

async fn activate_running(app: AppInfo) -> anyhow::Result<Delivered> {
    let impact = backend().activate_app(&app).await?;
    let text = core::impact_text(format!("switched to {}", app.name), impact);
    delivered_for_app(app, text).await
}

async fn delivered_for_app(app: AppInfo, mut text: String) -> anyhow::Result<Delivered> {
    let spec = TargetSpec::App {
        app_pid: app.pid,
        app_name: app.name.clone(),
    };
    let id = core::store_app_targets(std::slice::from_ref(&spec))
        .into_iter()
        .next();
    if let Some(id) = id {
        let _ = write!(text, " as [{id}]");
    }
    match backend().surface_window(&spec).await {
        Ok(win) => {
            let surface = TargetSpec::from_window(&win);
            core::set_last_surface(surface.clone());
            Ok(Delivered::OnSurface {
                text: format!("{text} — {}", win.app_name),
                surface,
            })
        }
        Err(err) => {
            let note = if core::is_surface_gone(&err) {
                "no window is open yet".to_string()
            } else {
                format!(
                    "its focused window could not be resolved: {}",
                    crate::util::cut_chars(&err.to_string(), 200)
                )
            };
            Ok(Delivered::Read(format!(
                "{text} — {note}; run windows or observe once a window is open"
            )))
        }
    }
}

async fn window_action(
    op: WindowOpKind,
    target: Option<&str>,
    x: Option<f64>,
    y: Option<f64>,
    width: Option<f64>,
    height: Option<f64>,
) -> anyhow::Result<Delivered> {
    // Window management reaches a minimized window, so an app or focused target stays unresolved
    // here and the backend resolves it without the minimized refusal.
    let surface = resolve_action_target(target)?;
    if matches!(surface, TargetSpec::Screen) {
        anyhow::bail!("screen is not a window — pass a window or application target");
    }
    let core_op = match op {
        WindowOpKind::Minimize => core::WindowOp::Minimize,
        WindowOpKind::Maximize => core::WindowOp::Maximize,
        WindowOpKind::Restore => core::WindowOp::Restore,
        WindowOpKind::Close => core::WindowOp::Close,
        WindowOpKind::Move => {
            let (x, y) = coord_pair(x, y, "window position")?
                .ok_or_else(|| anyhow::anyhow!("window move needs x and y"))?;
            let screen = backend().surface_geometry(&TargetSpec::Screen).await?;
            let (px, py) = core::normalized_to_surface(x, y, &screen)?;
            core::WindowOp::Move {
                x: px,
                y: py,
                width: width.map(|w| w / core::NORMALIZED_MAX * screen.width),
                height: height.map(|h| h / core::NORMALIZED_MAX * screen.height),
            }
        }
    };
    let concrete = match &surface {
        TargetSpec::Window { .. } => Some(surface.clone()),
        _ => backend()
            .surface_window(&surface)
            .await
            .ok()
            .map(|win| TargetSpec::from_window(&win)),
    };
    let impact = backend().window_manage(&surface, core_op).await?;
    let named = concrete.as_ref().unwrap_or(&surface);
    let text = core::impact_text(
        format!(
            "{} {}",
            match op {
                WindowOpKind::Minimize => "minimized",
                WindowOpKind::Maximize => "maximized",
                WindowOpKind::Restore => "restored",
                WindowOpKind::Move => "moved",
                WindowOpKind::Close => "closed",
            },
            named.describe()
        ),
        impact,
    );
    match op {
        WindowOpKind::Minimize | WindowOpKind::Close => {
            if matches!(op, WindowOpKind::Close) {
                forget_gone_surface(target, concrete.as_ref().or(Some(&surface)));
            }
            Ok(Delivered::Unobservable {
                text,
                surface: concrete.unwrap_or(surface),
            })
        }
        _ => {
            let observed = match concrete {
                Some(surface) => Some(surface),
                None => backend()
                    .surface_window(&surface)
                    .await
                    .ok()
                    .map(|win| TargetSpec::from_window(&win)),
            };
            match observed {
                Some(surface) => Ok(Delivered::OnSurface { text, surface }),
                None => Ok(Delivered::Read(format!(
                    "{text} — its window could not be resolved to observe after the action"
                ))),
            }
        }
    }
}

async fn menu(target: Option<&str>, path: &[String]) -> anyhow::Result<Delivered> {
    let surface = resolve_surface(target).await?;
    if matches!(surface, TargetSpec::Screen) {
        anyhow::bail!(
            "menus belong to an application, not the screen — pass a window or application target"
        );
    }
    let impact = backend().menu(&surface, path).await?;
    let what = if path.len() == 1 {
        format!("opened menu {}", path[0])
    } else {
        format!("chose menu {}", path.join(" > "))
    };
    Ok(Delivered::OnSurface {
        text: core::impact_text(what, impact),
        surface,
    })
}

async fn clipboard(op: ClipboardOp, text: Option<&str>) -> anyhow::Result<Delivered> {
    match op {
        ClipboardOp::Get => {
            let content = backend().clipboard_get().await?;
            if content.is_empty() {
                return Ok(Delivered::Read("the clipboard holds no text".to_string()));
            }
            let total = content.chars().count();
            let shown = crate::util::truncate(&content, core::MAX_VALUE_CHARS);
            let mut out = format!("clipboard text ({total} chars):\n{shown}");
            if shown.chars().count() < total {
                let _ = write!(out, "\n[truncated at {} chars]", core::MAX_VALUE_CHARS);
            }
            Ok(Delivered::Read(out))
        }
        ClipboardOp::Set => {
            let text = text.unwrap_or_default();
            backend().clipboard_set(text).await?;
            Ok(Delivered::Read(format!(
                "copied {} chars to the clipboard",
                text.chars().count()
            )))
        }
        ClipboardOp::Clear => {
            backend().clipboard_set("").await?;
            Ok(Delivered::Read("cleared the clipboard".to_string()))
        }
    }
}

/// What one call delivered, and therefore what its answer still owes the caller.
enum Delivered {
    Read(String),
    OnSurface {
        text: String,
        surface: TargetSpec,
    },
    Global(String),
    /// Nothing was sent because the surface changed under the target; the text is the refusal.
    Refused(String),
    /// The action closed or minimized `surface`; there is nothing to observe there.
    Unobservable {
        text: String,
        surface: TargetSpec,
    },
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
        Delivered::Read(text) | Delivered::Refused(text) | Delivered::Unobservable { text, .. } => {
            text
        }
        Delivered::Global(text) => {
            // A global action addresses no surface: read back the last observed one, else the
            // focused window, without changing which surface is current. The screen has no tree
            // to read back.
            let surface = match core::last_surface() {
                Some(surface) => Some(surface),
                None => resolve_surface(None).await.ok(),
            }
            .filter(|surface| !matches!(surface, TargetSpec::Screen));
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
        // The screen has no accessibility tree to read back: report the focus instead.
        Delivered::OnSurface {
            text,
            surface: TargetSpec::Screen,
        } => {
            let focus = focus_text(None).await;
            format!("{text}\n[After: the screen has no accessibility tree to read back; {focus}]")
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
    let max_prefix = TOOL_OUTPUT_BUDGET_CHARS.saturating_sub(800);
    let prefix = if prefix.chars().count() > max_prefix {
        crate::util::cut_chars(&prefix, max_prefix)
    } else {
        prefix
    };
    let budget = TOOL_OUTPUT_BUDGET_CHARS.saturating_sub(prefix.chars().count());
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
            Err(crate::util::cut_chars(&err.to_string(), 400))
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

/// The surface's frame in the observation space — the space a remembered `Observation.surface`
/// lives in, so a comparison with it is like-for-like. Callers pass a window target, never Screen.
/// A minimized window's frame, where a backend still reports one (macOS; Linux and Windows refuse
/// it), is the last frame it had before minimizing: that is the geometry the remembered observation
/// holds, so it compares as unmoved, and the action paths refuse a minimized target themselves.
async fn observed_geometry(surface: &TargetSpec) -> anyhow::Result<core::SurfaceGeometry> {
    Ok(backend().surface_window(surface).await?.surface)
}

/// Whether the surface still sits where its remembered look found it.
async fn surface_state(surface: &TargetSpec) -> String {
    let Some((remembered, taken)) = core::remembered_geometry(surface) else {
        return format!("nothing to compare against — {}", no_look());
    };
    match observed_geometry(surface).await {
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
    match resolve_action_target(target)? {
        surface @ (TargetSpec::App { .. } | TargetSpec::Focused) => {
            let win = backend().surface_window(&surface).await?;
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
        | ComputerAction::SetValue { target, .. }
        | ComputerAction::Scroll { target, .. }
        | ComputerAction::Drag { target, .. }
        | ComputerAction::Hover { target, .. }
        | ComputerAction::Window { target, .. }
        | ComputerAction::Menu { target, .. } => target.as_deref(),
        ComputerAction::Wait { until, .. } => {
            until.as_ref().and_then(|cond| cond.target.as_deref())
        }
        ComputerAction::Apps {}
        | ComputerAction::Clipboard { .. }
        | ComputerAction::Launch { .. }
        | ComputerAction::Hold { .. }
        | ComputerAction::Press { .. }
        | ComputerAction::Cursor {}
        | ComputerAction::Batch { .. } => None,
    };
    let by_ref = ref_action_target(action)
        .and_then(|(_, reference)| core::resolve_ref(reference).ok())
        .map(|(_, target)| target);
    let surface = by_ref.or_else(|| named.and_then(|arg| core::get_target(arg.trim())));
    forget_gone_surface(named, surface.as_ref());
}

/// Drop the remembered look, the target ids and the pinned last surface a gone surface leaves
/// behind. Only a concrete window or application names what is gone: `Focused` and `Screen` say
/// nothing about which surface died, so they forget nothing.
fn forget_gone_surface(named: Option<&str>, surface: Option<&TargetSpec>) {
    match surface {
        Some(surface @ (TargetSpec::Window { .. } | TargetSpec::App { .. })) => {
            core::forget_look(surface);
            core::forget_target_of(surface);
            core::forget_last_surface(surface);
        }
        Some(_) => {}
        None => match named {
            Some(arg) => {
                core::forget_look_of_app_argument(arg);
                core::forget_last_surface_of_app_argument(arg);
            }
            None => {
                if let Some(last) = core::last_surface() {
                    core::forget_look(&last);
                    core::forget_target_of(&last);
                    core::forget_last_surface(&last);
                }
            }
        },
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
        }
        | ComputerAction::Hover {
            target,
            reference: Some(reference),
            ..
        }
        | ComputerAction::SetValue {
            target, reference, ..
        } => Some((target.as_deref(), reference.as_str())),
        ComputerAction::Drag { from, to, target } => {
            let reference = from.reference().or_else(|| to.reference())?;
            Some((target.as_deref(), reference))
        }
        ComputerAction::Wait {
            until: Some(cond), ..
        } => cond
            .reference
            .as_deref()
            .map(|reference| (cond.target.as_deref(), reference)),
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
                crate::util::cut_chars(&refresh_err.to_string(), 300)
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
            if let Ok(now) = observed_geometry(surface).await
                && let Some(change) = core::geometry_change(&look.obs.surface, &now)
            {
                return Some(
                    core::stale_element(format!(
                        "the surface {change} since the observation taken {} — nothing was \
                             sent; run observe to read its current state and refs",
                        core::look_age(look.taken_at)
                    ))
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

/// Characters reserved for a combined observation's screenshot summary line.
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
            return Ok(Delivered::Read(crate::util::cut_chars(
                &message,
                TOOL_OUTPUT_BUDGET_CHARS,
            )));
        };
        let answer = core::render_narrow(&look, &narrow, refs_valid, TOOL_OUTPUT_BUDGET_CHARS)?;
        return Ok(Delivered::Read(answer));
    }

    let obs = backend().observe(&surface).await?;
    let counts = core::counts(&obs.root);
    // Rendered before the observation is remembered: the record owns the tree.
    let budget = if screenshot {
        TOOL_OUTPUT_BUDGET_CHARS.saturating_sub(SCREENSHOT_NOTE_RESERVE)
    } else {
        TOOL_OUTPUT_BUDGET_CHARS
    };
    let mut full = render_full(&obs, counts, budget);
    if screenshot {
        let mark_obs = mark.then_some(&obs);
        match capture_on(&surface, None, mark_obs).await {
            Ok(summary) => append_note_bounded(&mut full, &summary, TOOL_OUTPUT_BUDGET_CHARS),
            Err(err) => {
                let note = format!(
                    "[screenshot failed: {}]",
                    crate::util::cut_chars(&err.to_string(), 400)
                );
                append_note_bounded(&mut full, &note, TOOL_OUTPUT_BUDGET_CHARS);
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
            TOOL_OUTPUT_BUDGET_CHARS,
        ));
    }
    let note = format!(
        "nothing to compare against — {}; it is now recorded and its refs are the ones to act on",
        no_look()
    );
    let mut output = render_full(
        &obs,
        counts,
        TOOL_OUTPUT_BUDGET_CHARS.saturating_sub(note.chars().count() + 2),
    );
    append_note_bounded(&mut output, &note, TOOL_OUTPUT_BUDGET_CHARS);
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
    let output_chars = output.chars().count();
    let note_chars = note.chars().count();
    if output_chars + prefix + note_chars <= budget {
        if needs_newline {
            output.push('\n');
        }
        output.push_str(note);
        output.push('\n');
        return;
    }
    let available = budget.saturating_sub(output_chars + prefix);
    if available >= 4 {
        if needs_newline {
            output.push('\n');
        }
        output.push_str(&crate::util::cut_chars(note, available.saturating_sub(1)));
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
    let hint_reserve = hint.as_ref().map_or(0, |hint| hint.chars().count() + 2);
    let mut output = core::render_tree_bounded(obs, counts, budget.saturating_sub(hint_reserve));
    if let Some(hint) = hint {
        append_note_bounded(&mut output, &hint, budget);
    }
    if output.chars().count() > budget {
        return crate::util::cut_chars(&output, budget);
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
    let button = button.unwrap_or(MouseButton::Left);
    let double = double.unwrap_or(false);
    let modifiers = modifiers.unwrap_or_default().to_vec();
    if let Some(reference) = reference {
        let (locator, cache_target) = core::resolve_ref(reference)?;
        ensure_ref_target_match(reference, target, &cache_target)?;
        let plain = button == MouseButton::Left && !double && modifiers.is_empty();
        let context_menu = button == MouseButton::Right && !double && modifiers.is_empty();
        let background = if plain {
            Some((ElementAct::Press, "clicked element", "press"))
        } else if context_menu {
            Some((
                ElementAct::ShowMenu,
                "opened the context menu of element",
                "menu action",
            ))
        } else {
            None
        };
        let mut escalation = background.is_none().then(|| {
            "delivered by coordinates — a double, middle or modified click has no background action"
                .to_string()
        });
        if let Some((act, verb, what)) = background {
            match backend().act_on_element(&cache_target, &locator, act).await {
                Ok(impact) => {
                    return Ok(Delivered::OnSurface {
                        text: core::impact_text(
                            format!("{verb} {reference}{}", on_surface(&cache_target, None)),
                            impact,
                        ),
                        surface: cache_target,
                    });
                }
                Err(err) if should_escalate(&err) => {
                    escalation = Some(format!(
                        "background {what} was refused ({}), so it was delivered by coordinates",
                        short_reason(&err)
                    ));
                }
                Err(err) => return Err(err),
            }
        }
        let point = backend().element_center(&cache_target, &locator).await?;
        return click_at(
            &cache_target,
            point,
            button,
            double,
            &modifiers,
            Some(reference),
            escalation,
        )
        .await;
    }
    let Some((x, y)) = coord_pair(x, y, "click point")? else {
        anyhow::bail!("click requires an element ref (preferred) or normalized x/y coordinates");
    };
    // A concrete surface: its own points map the point and name it.
    let target = resolve_surface(target).await?;
    if let Some(report) = guard_coordinate_action(&target, &[(x, y)]).await {
        return Ok(Delivered::Refused(report));
    }
    click_at(&target, (x, y), button, double, &modifiers, None, None).await
}

/// Deliver a click at one normalized point on an already-resolved surface.
async fn click_at(
    surface: &TargetSpec,
    point: (f64, f64),
    button: MouseButton,
    double: bool,
    modifiers: &[core::Modifier],
    reference: Option<&str>,
    escalation: Option<String>,
) -> anyhow::Result<Delivered> {
    let input = core::RawInput::Click {
        point,
        button,
        double,
        modifiers: modifiers.to_vec(),
    };
    // What the point lies over is checked by the backend when it sends, after its own raise.
    let actuation = deliver_aimed(surface, input).await?;
    let verb = match (button, double) {
        (MouseButton::Left, false) => "clicked",
        (MouseButton::Left, true) => "double-clicked",
        (MouseButton::Right, _) => "right-clicked",
        (MouseButton::Middle, _) => "middle-clicked",
    };
    let mut text = match &actuation.placed {
        Some(placed) => format!(
            "{verb} at {}{}",
            placed.describe(),
            on_surface(surface, Some(placed))
        ),
        None => format!("{verb}{}{UNREAD_POSITION}", on_surface(surface, None)),
    };
    if let Some(reference) = reference {
        let _ = write!(text, " (element {reference})");
    }
    if !modifiers.is_empty() {
        let names = modifiers
            .iter()
            .map(|m| format!("{m:?}").to_lowercase())
            .collect::<Vec<_>>()
            .join("+");
        let _ = write!(text, " with {names}");
    }
    let _ = write!(text, " — input {}", point_text(point));
    if let Some(note) = escalation {
        let _ = write!(text, " — {note}");
    }
    Ok(Delivered::OnSurface {
        text: core::impact_text(text, actuation.impact),
        surface: surface.clone(),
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
        return set_value(target, reference, text).await;
    }
    // Typing without a ref goes to whatever holds the focus; the surface is resolved once.
    let surface = resolve_surface(target).await?;
    if let Some(report) = guard_coordinate_action(&surface, &[]).await {
        return Ok(Delivered::Refused(report));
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
        return Ok(Delivered::Refused(report));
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
    let caveat_note = backend()
        .capture_caveat(surface)
        .map_or_else(String::new, |note| format!(" ({note})"));
    let summary = format!(
        "{kind} of {}: {cw}x{ch} — {}{rect_note}{mark_note}{caveat_note}",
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

        // A ref click takes the same gesture arguments as a point click.
        for payload in [
            json!({"ref": "e3", "double": true}),
            json!({"ref": "e3", "button": "right"}),
            json!({"ref": "e3", "modifiers": ["cmd", "shift"]}),
            json!({"ref": "e3", "button": "left", "double": false, "modifiers": []}),
        ] {
            assert!(
                validate_action(&parsed_action("click", payload.clone())).is_ok(),
                "{payload} should be accepted"
            );
        }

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

    /// Every action has one schema entry and every schema entry names one action.
    #[test]
    fn every_action_has_exactly_one_schema_entry() {
        let names = <ComputerAction as IntoEnumIterator>::iter()
            .map(|action| wire_name(&action))
            .collect::<Vec<_>>();
        assert_eq!(
            names.len(),
            ACTION_ENTRIES.len(),
            "ACTION_ENTRIES and ComputerAction drifted: {names:?}"
        );
        for name in names {
            assert!(
                ACTION_ENTRIES
                    .iter()
                    .any(|entry| entry["properties"].get(name.as_str()).is_some()),
                "action '{name}' has no schema entry"
            );
        }
    }

    /// The wait and batch argument rules: every refusal and acceptance in one table.
    #[test]
    #[expect(clippy::too_many_lines)]
    fn wait_and_batch_are_validated() {
        let cases: &[(&str, Value, bool)] = &[
            ("wait", json!({}), false),
            (
                "wait",
                json!({"seconds": 1, "until": {"for": "change"}}),
                false,
            ),
            ("wait", json!({"until": {"for": "appear"}}), false),
            (
                "wait",
                json!({"until": {"for": "appear", "ref": "e1", "kind": "button"}}),
                false,
            ),
            (
                "wait",
                json!({"until": {"for": "change", "timeout": MAX_WAIT_SECS + 1.0}}),
                false,
            ),
            (
                "wait",
                json!({"until": {"for": "appear", "kind": "button", "name": "Save", "timeout": 1}}),
                true,
            ),
            ("wait", json!({"until": {"for": "change"}}), true),
            ("batch", json!({"actions": []}), false),
            ("batch", json!({"actions": [{"observe": {}}]}), false),
            (
                "batch",
                json!({"actions": [{"batch": {"actions": [{"press": {"keys": "a"}}]}}]}),
                false,
            ),
            (
                "batch",
                json!({"actions": [{"wait": {"seconds": MAX_WAIT_SECS}}, {"wait": {"seconds": MAX_WAIT_SECS}}, {"wait": {"seconds": 1}}]}),
                false,
            ),
            (
                "batch",
                json!({"actions": [{"press": {"keys": "a"}}], "between_ms": MAX_BATCH_BETWEEN_MS + 1}),
                false,
            ),
            // Between-step pauses are not waits, but they share the batch's total time budget.
            (
                "batch",
                json!({"actions": [{"press": {"keys": "a"}}, {"press": {"keys": "b"}}, {"press": {"keys": "c"}}], "between_ms": MAX_BATCH_BETWEEN_MS}),
                true,
            ),
            (
                "batch",
                json!({"actions": [{"press": {"keys": "a"}}, {"press": {"keys": "b"}}, {"press": {"keys": "c"}}, {"press": {"keys": "d"}}, {"press": {"keys": "e"}}, {"press": {"keys": "f"}}], "between_ms": MAX_BATCH_BETWEEN_MS}),
                false,
            ),
            (
                "batch",
                json!({"actions": [{"click": {"x": 1, "y": 1}}, {"wait": {"seconds": 1}}]}),
                true,
            ),
            // A hold is a timed step too: it shares the batch's total time budget.
            (
                "batch",
                json!({"actions": [{"hold": {"keys": "a", "seconds": core::MAX_HOLD_SECS}}, {"hold": {"keys": "b", "seconds": core::MAX_HOLD_SECS}}]}),
                true,
            ),
            (
                "batch",
                json!({"actions": [{"hold": {"keys": "a", "seconds": core::MAX_HOLD_SECS}}, {"hold": {"keys": "b", "seconds": core::MAX_HOLD_SECS}}, {"wait": {"seconds": 1}}]}),
                false,
            ),
            // A launch, a window transition and a menu path poll for their results: that bounded
            // waiting is part of the batch's total too.
            (
                "batch",
                json!({"actions": [{"launch": {"app": "Safari"}}, {"wait": {"seconds": MAX_WAIT_SECS}}]}),
                true,
            ),
            (
                "batch",
                json!({"actions": [{"menu": {"path": ["File", "Export"]}}, {"wait": {"seconds": MAX_WAIT_SECS}}]}),
                true,
            ),
            (
                "batch",
                json!({"actions": [{"window": {"op": "restore"}}, {"wait": {"seconds": MAX_WAIT_SECS}}, {"hold": {"keys": "a", "seconds": core::MAX_HOLD_SECS}}]}),
                false,
            ),
            ("launch", json!({"app": " "}), false),
            ("launch", json!({"app": "Safari"}), true),
            ("window", json!({"op": "minimize"}), true),
            ("window", json!({"op": "move", "x": 10, "y": 10}), true),
            (
                "window",
                json!({"op": "move", "x": 10, "y": 10, "width": 100}),
                false,
            ),
            ("window", json!({"op": "close", "x": 10, "y": 10}), false),
            ("window", json!({"op": "close", "target": "screen"}), false),
            ("menu", json!({"path": []}), false),
            ("menu", json!({"path": ["File", "Export"]}), true),
            ("clipboard", json!({"op": "get"}), true),
            ("clipboard", json!({"op": "set"}), false),
            ("clipboard", json!({"op": "set", "text": "hi"}), true),
            ("clipboard", json!({"op": "get", "text": "hi"}), false),
            ("hover", json!({"ref": "e1", "x": 1, "y": 1}), false),
            ("hover", json!({"ref": "e1"}), true),
            ("hover", json!({"x": 1, "y": 1}), true),
            ("hold", json!({"keys": "space"}), true),
            (
                "hold",
                json!({"keys": "space", "seconds": core::MAX_HOLD_SECS + 1.0}),
                false,
            ),
            ("set_value", json!({"ref": "e1", "text": "hello"}), true),
            ("drag", json!({"from": "e1", "to": [10, 10]}), true),
            ("drag", json!({"from": "e1", "to": "e2"}), true),
            (
                "drag",
                json!({"from": [0, 0], "to": [core::NORMALIZED_MAX + 1.0, 0]}),
                false,
            ),
        ];
        for (name, payload, accepted) in cases {
            let result = validate_action(&parsed_action(name, payload.clone()));
            assert_eq!(result.is_ok(), *accepted, "{name} {payload}: {result:?}");
        }
        // A full batch of polling steps cannot fit the time cap on any platform.
        for action in [
            json!({"launch": {"app": "Safari"}}),
            json!({"menu": {"path": ["File", "Export"]}}),
        ] {
            let actions = vec![action; MAX_BATCH_ACTIONS];
            let result = validate_action(&parsed_action("batch", json!({ "actions": actions })));
            assert!(result.is_err(), "twenty polling steps: {result:?}");
        }
        assert!(
            check_action_fields(&json!({
                "batch": {"actions": [{"click": {"ref": "e1", "text": "x"}}]}
            }))
            .is_err()
        );
        assert!(
            serde_json::from_value::<ComputerAction>(json!({"set_value": {"ref": "e1"}})).is_err()
        );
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
    #[expect(clippy::struct_excessive_bools)]
    struct FakeState {
        observation: Option<core::Observation>,
        observations: std::collections::VecDeque<core::Observation>,
        geometry: Option<core::SurfaceGeometry>,
        gone: bool,
        capture_ok: bool,
        capture_caveat: Option<&'static str>,
        capture_changes: bool,
        capture_block_ms: std::collections::VecDeque<u64>,
        act_unsupported: bool,
        fail_observes: usize,
        element_center: Option<(f64, f64)>,
        inputs: Vec<core::RawInput>,
        element_acts: Vec<core::ElementAct>,
        acted_names: Vec<Option<String>>,
        launched: Vec<String>,
        window_ops: Vec<core::WindowOp>,
        menu_paths: Vec<Vec<String>>,
        clipboard: String,
        clipboard_writes: Vec<String>,
        window: Option<core::WindowInfo>,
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
            Self::state()
                .window
                .clone()
                .ok_or_else(|| anyhow::anyhow!("not used"))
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
            let mut state = Self::state();
            if state.gone {
                return Err(core::surface_gone("TestApp"));
            }
            if state.fail_observes > 0 {
                state.fail_observes -= 1;
                return Err(anyhow::anyhow!("the accessibility bus is busy"));
            }
            if let Some(obs) = state.observations.pop_front() {
                return Ok(obs);
            }
            state
                .observation
                .clone()
                .ok_or_else(|| anyhow::anyhow!("no observation"))
        }
        async fn act_on_element(
            &self,
            _target: &core::TargetSpec,
            locator: &core::Locator,
            act: core::ElementAct,
        ) -> anyhow::Result<core::Impact> {
            let mut state = Self::state();
            state.element_acts.push(act);
            state.acted_names.push(locator.name.clone());
            if state.act_unsupported {
                return Err(core::taxonomy_error(
                    core::ERR_UNSUPPORTED,
                    "element has no press action",
                ));
            }
            Ok(core::Impact::Done)
        }
        async fn raw_input(
            &self,
            _target: &core::TargetSpec,
            input: core::RawInput,
        ) -> anyhow::Result<core::Actuation> {
            Self::state().inputs.push(input);
            Ok(core::Actuation::of(core::Impact::Done))
        }
        async fn element_center(
            &self,
            _target: &core::TargetSpec,
            _locator: &core::Locator,
        ) -> anyhow::Result<(f64, f64)> {
            Self::state()
                .element_center
                .ok_or_else(|| anyhow::anyhow!("no centre"))
        }
        async fn launch_app(&self, name: &str) -> anyhow::Result<core::AppInfo> {
            Self::state().launched.push(name.to_string());
            Ok(core::AppInfo {
                pid: Some(42),
                name: name.to_string(),
            })
        }
        async fn activate_app(&self, _app: &core::AppInfo) -> anyhow::Result<core::Impact> {
            Ok(core::Impact::Done)
        }
        async fn window_manage(
            &self,
            _target: &core::TargetSpec,
            op: core::WindowOp,
        ) -> anyhow::Result<core::Impact> {
            Self::state().window_ops.push(op);
            Ok(core::Impact::Done)
        }
        async fn menu(
            &self,
            _target: &core::TargetSpec,
            path: &[String],
        ) -> anyhow::Result<core::Impact> {
            Self::state().menu_paths.push(path.to_vec());
            Ok(core::Impact::Done)
        }
        async fn clipboard_get(&self) -> anyhow::Result<String> {
            Ok(Self::state().clipboard.clone())
        }
        async fn clipboard_set(&self, text: &str) -> anyhow::Result<()> {
            Self::state().clipboard_writes.push(text.to_string());
            Ok(())
        }
        async fn cursor_position(&self) -> anyhow::Result<(f64, f64)> {
            Ok((0.0, 0.0))
        }
        async fn capture(
            &self,
            _target: &core::TargetSpec,
            budget: &core::CaptureBudget,
        ) -> anyhow::Result<core::Capture> {
            let (ok, changes, block) = {
                let mut state = Self::state();
                (
                    state.capture_ok,
                    state.capture_changes,
                    state.capture_block_ms.pop_front().unwrap_or(0),
                )
            };
            if block > 0 {
                // A synchronous capture like the real backends': it never yields to the runtime.
                std::thread::sleep(Duration::from_millis(block));
            }
            if !ok {
                anyhow::bail!("capture failed");
            }
            let mut capture = core::Capture::alloc(budget, "fake capture", 4, 4)?;
            if changes && !capture.rgba.is_empty() {
                static FRAME: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
                capture.rgba[0] = FRAME.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(capture)
        }
        fn capture_caveat(&self, _target: &core::TargetSpec) -> Option<&'static str> {
            Self::state().capture_caveat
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
    async fn coordinate_guard_fallback_compares_observation_geometry() {
        let surface = core::TargetSpec::Focused;
        let before = fake_observation(0.0);
        let counts = core::counts(&before.root);
        let _backend = fake_backend(FakeState {
            fail_observes: 1,
            geometry: Some(core::SurfaceGeometry {
                x: 0.0,
                y: 0.0,
                width: 1600.0,
                height: 1200.0,
            }),
            window: Some(test_window_info()),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-guard-fallback-space".to_string()), async {
                record_observation_unpinned(&surface, before, counts);
                assert!(
                    guard_coordinate_action(&surface, &[(10.0, 10.0)])
                        .await
                        .is_none(),
                    "an unchanged observation-space frame is not stale though pixel geometry differs"
                );
                let mut moved = test_window_info();
                moved.surface.x = 30.0;
                {
                    let mut fake = FakeBackend::state();
                    fake.fail_observes = 1;
                    fake.window = Some(moved);
                    fake.geometry = Some(core::SurfaceGeometry {
                        x: 0.0,
                        y: 0.0,
                        width: 800.0,
                        height: 600.0,
                    });
                }
                let report = guard_coordinate_action(&surface, &[(10.0, 10.0)])
                    .await
                    .expect("the moved surface is refused");
                assert!(report.starts_with(core::ERR_STALE_ELEMENT), "{report}");
                assert!(report.contains("moved by (30.0, 0.0)"), "{report}");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn surface_state_compares_observation_geometry() {
        let surface = core::TargetSpec::Focused;
        let before = fake_observation(0.0);
        let counts = core::counts(&before.root);
        let _backend = fake_backend(FakeState {
            window: Some(test_window_info()),
            geometry: Some(core::SurfaceGeometry {
                x: 0.0,
                y: 0.0,
                width: 1600.0,
                height: 1200.0,
            }),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-surface-state-space".to_string()), async {
                record_observation_unpinned(&surface, before, counts);
                let state = surface_state(&surface).await;
                assert!(
                    state.contains("sits where the observation"),
                    "an unchanged observation-space frame is not reported as resized: {state}"
                );
                let mut moved = test_window_info();
                moved.surface.x = 30.0;
                {
                    let mut fake = FakeBackend::state();
                    fake.window = Some(moved);
                    fake.geometry = Some(core::SurfaceGeometry {
                        x: 0.0,
                        y: 0.0,
                        width: 800.0,
                        height: 600.0,
                    });
                }
                let state = surface_state(&surface).await;
                assert!(
                    state.contains("moved by (30.0, 0.0)"),
                    "a moved observation-space frame is reported: {state}"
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
                let err = core::stale_element("ref e1 changed");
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
        let caveat = "a crop of the full-screen capture, so occluders appear";
        let _backend = fake_backend(FakeState {
            capture_ok: true,
            capture_caveat: Some(caveat),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-capture-test".to_string()), async {
                let surface = core::TargetSpec::Focused;
                let summary = capture_on(&surface, None, None)
                    .await
                    .expect("capture succeeds");
                assert!(summary.contains("screenshot of"), "{summary}");
                assert!(summary.contains(&format!(" ({caveat})")), "{summary}");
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

    fn save_button_node() -> core::UiNode {
        core::UiNode {
            role: "AXButton".to_string(),
            name: Some("Save".to_string()),
            value: None,
            frame: Some((100.0, 10.0, 80.0, 24.0)),
            actions: vec!["press".to_string()],
            focused: false,
            children: Vec::new(),
        }
    }

    fn with_save_button(mut obs: core::Observation) -> core::Observation {
        obs.root.children.push(save_button_node());
        obs
    }

    fn test_window_target() -> TargetSpec {
        TargetSpec::Window {
            app_pid: Some(1),
            app_name: "TestApp".to_string(),
            key: core::WindowKey::new("k1"),
            label: "Sample".to_string(),
        }
    }

    fn test_window_id() -> String {
        let window = test_window_target();
        core::store_window_targets(std::slice::from_ref(&window)).remove(0)
    }

    fn test_window_info() -> core::WindowInfo {
        core::WindowInfo {
            app_pid: Some(1),
            app_name: "TestApp".to_string(),
            title: "Sample".to_string(),
            key: core::WindowKey::new("k1"),
            surface: core::SurfaceGeometry {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            focused: true,
            rank: Some(0),
        }
    }

    /// The same observation with the Save button first, so renumbering a ref differs from the
    /// original tree.
    fn with_leading_save_button(mut obs: core::Observation) -> core::Observation {
        obs.root.children.insert(0, save_button_node());
        obs
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn wait_condition_waits_for_an_element_to_appear() {
        let _backend = fake_backend(FakeState {
            observations: [
                fake_observation(0.0),
                with_save_button(fake_observation(0.0)),
            ]
            .into_iter()
            .collect(),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-wait-appear".to_string()), async {
                let cond = parsed_wait(json!({
                    "for": "appear", "kind": "button", "name": "Save", "timeout": 1,
                    "target": test_window_id()
                }));
                let outcome = wait_condition(&cond).await.expect("wait runs");
                assert!(outcome.met, "the Save button appeared");
                assert!(
                    outcome.description.contains("appears"),
                    "{}",
                    outcome.description
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn wait_condition_retries_a_transient_read_error() {
        let _backend = fake_backend(FakeState {
            fail_observes: 1,
            observation: Some(with_save_button(fake_observation(0.0))),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-wait-retry".to_string()), async {
                let cond = parsed_wait(json!({
                    "for": "appear", "kind": "button", "name": "Save", "timeout": 1,
                    "target": test_window_id()
                }));
                let outcome = wait_condition(&cond).await.expect("the wait runs");
                assert!(outcome.met, "the Save button appeared after the retry");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn hover_by_point_refuses_a_changed_surface() {
        let _backend = fake_backend(FakeState {
            observation: Some(fake_observation(20.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-hover-guard".to_string()), async {
                let window = test_window_target();
                let window_id = core::store_window_targets(std::slice::from_ref(&window)).remove(0);
                let before = fake_observation(0.0);
                let counts = core::counts(&before.root);
                record_observation_unpinned(&window, before, counts);
                let delivered = hover(Some(&window_id), None, Some(10.0), Some(10.0))
                    .await
                    .expect("hover reports");
                assert!(
                    matches!(delivered, Delivered::Refused(_)),
                    "the moved surface refuses the hover"
                );
                assert!(FakeBackend::state().inputs.is_empty(), "nothing was moved");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn wait_condition_times_out_with_the_current_state() {
        let _backend = fake_backend(FakeState {
            observation: Some(fake_observation(0.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-wait-timeout".to_string()), async {
                let cond = parsed_wait(json!({
                    "for": "appear", "kind": "button", "name": "Save", "timeout": 0.05,
                    "target": test_window_id()
                }));
                let outcome = wait_condition(&cond).await.expect("wait runs");
                assert!(!outcome.met, "Save never appeared");
                assert!(outcome.elapsed >= 0.04, "elapsed {}", outcome.elapsed);
                assert!(
                    outcome.line(true).contains("timed out"),
                    "{}",
                    outcome.line(true)
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn screen_wait_polls_stills_and_refuses_element_conditions() {
        let _backend = fake_backend(FakeState {
            capture_ok: true,
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-wait-screen".to_string()), async {
                let change = parsed_wait(json!({
                    "for": "change", "timeout": 0.05, "target": "screen"
                }));
                let outcome = wait_condition(&change).await.expect("screen wait runs");
                assert!(!outcome.met, "unchanged stills never report a change");
                assert!(outcome.obs.is_none(), "the screen has no tree to return");
                let appear = parsed_wait(json!({
                    "for": "appear", "kind": "button", "target": "screen"
                }));
                let Err(err) = wait_condition(&appear).await else {
                    panic!("an element condition on the screen is refused");
                };
                assert!(err.to_string().contains("no accessibility tree"), "{err}");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn a_screen_wait_times_out_when_the_changed_still_arrives_after_the_deadline() {
        let _backend = fake_backend(FakeState {
            capture_ok: true,
            capture_changes: true,
            // The baseline still is instant; the poll's capture blocks past what is left of the
            // timeout, so the change is read after the deadline.
            capture_block_ms: [0, 400].into_iter().collect(),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-wait-screen-late".to_string()), async {
                let change = parsed_wait(json!({
                    "for": "change", "timeout": 0.45, "target": "screen"
                }));
                let outcome = wait_condition(&change).await.expect("screen wait runs");
                assert!(
                    !outcome.met,
                    "a change read after the timeout is not met: {}",
                    outcome.summary(false)
                );
                assert!(outcome.elapsed > 0.45, "{}", outcome.elapsed);
            })
            .await;
    }

    fn delivered_text(delivered: Delivered) -> (String, Option<TargetSpec>) {
        match delivered {
            Delivered::Read(text) | Delivered::Global(text) | Delivered::Refused(text) => {
                (text, None)
            }
            Delivered::OnSurface { text, surface } | Delivered::Unobservable { text, surface } => {
                (text, Some(surface))
            }
        }
    }

    #[expect(clippy::needless_pass_by_value)]
    fn parsed_wait(payload: Value) -> WaitCondition {
        match parsed_action("wait", json!({ "until": payload })) {
            ComputerAction::Wait {
                until: Some(cond), ..
            } => cond,
            _ => panic!("not a wait condition"),
        }
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn batch_stops_on_the_first_failing_step() {
        let _backend = fake_backend(FakeState::default());
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-batch-fail".to_string()), async {
                let actions = vec![
                    parsed_action("press", json!({"keys": "a"})),
                    parsed_action("click", json!({"ref": "e99"})),
                    parsed_action("press", json!({"keys": "b"})),
                ];
                let delivered = run_batch(&actions, None).await.expect("batch reports");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("[1]"), "{text}");
                assert!(text.contains("batch stopped at step 2"), "{text}");
                assert!(
                    !FakeBackend::state().inputs.iter().any(|i| matches!(
                        i,
                        core::RawInput::KeyChord { chord } if chord == "b"
                    )),
                    "the action after the failure never ran"
                );
            })
            .await;
    }

    #[test]
    fn ref_action_target_covers_new_ref_actions() {
        for (name, payload) in [
            ("set_value", json!({"ref": "e1", "text": "x"})),
            ("hover", json!({"ref": "e1"})),
            ("drag", json!({"from": "e1", "to": [1, 1]})),
            ("drag", json!({"from": [1, 1], "to": "e2"})),
            ("wait", json!({"until": {"for": "appear", "ref": "e1"}})),
        ] {
            let action = parsed_action(name, payload);
            assert!(ref_action_target(&action).is_some(), "{name} names a ref");
        }
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn batch_wait_keeps_the_refs_cache_and_retargets_the_post_observation() {
        let _backend = fake_backend(FakeState {
            observations: [
                fake_observation(0.0),
                with_leading_save_button(fake_observation(0.0)),
            ]
            .into_iter()
            .collect(),
            observation: Some(with_save_button(fake_observation(0.0))),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-batch-wait".to_string()), async {
                let window = test_window_target();
                core::store_observation(window.clone(), &fake_observation(0.0));
                let window_id = core::store_window_targets(std::slice::from_ref(&window)).remove(0);
                let actions = vec![
                    parsed_action(
                        "wait",
                        json!({"until": {"for": "appear", "kind": "button", "name": "Save", "timeout": 1, "target": window_id}}),
                    ),
                    parsed_action("click", json!({"ref": "e2"})),
                ];
                let delivered = run_batch(&actions, None).await.expect("batch runs");
                let (text, surface) = delivered_text(delivered);
                assert!(text.contains("waited until"), "{text}");
                assert_eq!(surface, Some(window), "the wait retargets the post-observation");
                assert_eq!(
                    FakeBackend::state().acted_names,
                    vec![Some("OK".to_string())],
                    "the ref resolved against the pre-batch observation, not the wait's"
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn batch_ending_in_a_screen_wait_is_not_an_on_surface_delivery() {
        let _backend = fake_backend(FakeState {
            capture_ok: true,
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-batch-screen-wait".to_string()), async {
                let actions = vec![parsed_action(
                    "wait",
                    json!({"until": {"for": "change", "timeout": 0.05, "target": "screen"}}),
                )];
                let delivered = run_batch(&actions, None).await.expect("batch runs");
                let text = answer(delivered).await;
                assert!(!text.contains("could not observe"), "{text}");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn batch_ending_in_window_close_or_minimize_is_not_post_observed() {
        for (op, verb, unpinned) in [("close", "closed", true), ("minimize", "minimized", false)] {
            let _backend = fake_backend(FakeState {
                geometry: Some(core::SurfaceGeometry {
                    x: 0.0,
                    y: 0.0,
                    width: 800.0,
                    height: 600.0,
                }),
                window: Some(test_window_info()),
                ..FakeState::default()
            });
            crate::agent::CURRENT_TOOL_AGENT_ID
                .scope(Some(format!("computer-batch-{op}")), async {
                    let window = test_window_target();
                    let window_id =
                        core::store_window_targets(std::slice::from_ref(&window)).remove(0);
                    core::set_last_surface(window.clone());
                    let actions = vec![
                        parsed_action("click", json!({"x": 10, "y": 10, "target": window_id})),
                        parsed_action("window", json!({"op": op, "target": window_id})),
                    ];
                    let delivered = run_batch(&actions, None).await.expect("batch runs");
                    let (text, surface) = delivered_text(delivered);
                    assert!(surface.is_none(), "nothing left to observe after {op}");
                    assert!(text.contains(verb), "{text}");
                    // A minimized window stays the target of a target-less call (window restore
                    // reaches it); only a closed one is unpinned.
                    assert_eq!(
                        core::last_surface(),
                        if unpinned { None } else { Some(window) },
                        "the pin after {op}"
                    );
                })
                .await;
        }
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn window_move_without_a_size_keeps_the_current_one() {
        let _backend = fake_backend(FakeState {
            geometry: Some(core::SurfaceGeometry {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            }),
            window: Some(test_window_info()),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-window-move".to_string()), async {
                let window = test_window_target();
                let window_id = core::store_window_targets(std::slice::from_ref(&window)).remove(0);
                let delivered = window_action(
                    WindowOpKind::Move,
                    Some(&window_id),
                    Some(100.0),
                    Some(100.0),
                    None,
                    None,
                )
                .await
                .expect("the window moves");
                let _ = delivered_text(delivered);
                let ops = &FakeBackend::state().window_ops;
                assert!(
                    ops.iter().any(|op| matches!(
                        op,
                        core::WindowOp::Move {
                            width: None,
                            height: None,
                            ..
                        }
                    )),
                    "a move without width/height leaves the size to the backend: {ops:?}"
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn set_value_escalates_and_clears_an_empty_value() {
        let _backend = fake_backend(FakeState {
            act_unsupported: true,
            element_center: Some((50.0, 50.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-set-value".to_string()), async {
                core::store_observation(core::TargetSpec::Focused, &fake_observation(0.0));
                let delivered = set_value(None, "e2", "hello")
                    .await
                    .expect("the set-value escalates");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("5 chars were typed"), "{text}");
                let inputs = FakeBackend::state().inputs.clone();
                assert!(
                    matches!(&inputs[0], core::RawInput::Click { point, button: MouseButton::Left, .. } if *point == (50.0, 50.0)),
                    "{inputs:?}"
                );
                assert!(
                    matches!(&inputs[1], core::RawInput::KeyChord { chord } if chord == SELECT_ALL_CHORD),
                    "{inputs:?}"
                );
                assert!(
                    matches!(&inputs[2], core::RawInput::TypeText { text } if text == "hello"),
                    "{inputs:?}"
                );

                FakeBackend::state().inputs.clear();
                let delivered = set_value(None, "e2", "")
                    .await
                    .expect("clearing escalates");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("deleted"), "{text}");
                let inputs = FakeBackend::state().inputs.clone();
                assert!(
                    matches!(inputs.last(), Some(core::RawInput::KeyChord { chord }) if chord == "delete"),
                    "{inputs:?}"
                );
                assert!(
                    !inputs
                        .iter()
                        .any(|input| matches!(input, core::RawInput::TypeText { text } if text.is_empty())),
                    "nothing empty is typed: {inputs:?}"
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn background_element_actions_try_the_accessibility_layer_first_and_escalate() {
        let _backend = fake_backend(FakeState {
            element_center: Some((50.0, 50.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-escalate".to_string()), async {
                core::store_observation(core::TargetSpec::Focused, &fake_observation(0.0));
                let delivered = click(None, Some("e2"), None, None, None, None, None)
                    .await
                    .expect("the background press runs");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("clicked element"), "{text}");
                {
                    let state = FakeBackend::state();
                    assert_eq!(state.element_acts, vec![core::ElementAct::Press]);
                    assert!(state.inputs.is_empty(), "no coordinate input was sent");
                }
                FakeBackend::state().element_acts.clear();
                let delivered = click(
                    None,
                    Some("e2"),
                    None,
                    None,
                    Some(MouseButton::Right),
                    None,
                    None,
                )
                .await
                .expect("the background context menu opens");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("context menu"), "{text}");
                {
                    let state = FakeBackend::state();
                    assert_eq!(state.element_acts, vec![core::ElementAct::ShowMenu]);
                    assert!(state.inputs.is_empty(), "no coordinate input was sent");
                }
                FakeBackend::state().act_unsupported = true;
                let delivered = click(
                    None,
                    Some("e2"),
                    None,
                    None,
                    Some(MouseButton::Right),
                    None,
                    None,
                )
                .await
                .expect("the refused menu action escalates");
                let (text, surface) = delivered_text(delivered);
                assert!(surface.is_some(), "an addressed surface comes back");
                assert!(text.contains("background menu action was refused"), "{text}");
                assert!(text.contains("delivered by coordinates"), "{text}");
                assert!(
                    FakeBackend::state().inputs.iter().any(|input| matches!(
                        input,
                        core::RawInput::Click { point, button: MouseButton::Right, double: false, .. }
                            if *point == (50.0, 50.0)
                    )),
                    "the escalated right-click landed on the element centre"
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn launch_window_menu_and_clipboard_dispatch_to_the_backend() {
        let _backend = fake_backend(FakeState {
            clipboard: "copied text".to_string(),
            window: Some(test_window_info()),
            geometry: Some(core::SurfaceGeometry {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            }),
            element_center: Some((25.0, 25.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-action-dispatch".to_string()), async {
                core::store_observation(core::TargetSpec::Focused, &fake_observation(0.0));
                let window_id = test_window_id();

                let delivered = dispatch(&parsed_action("launch", json!({"app": "Safari"})))
                    .await
                    .expect("launch runs");
                let (text, surface) = delivered_text(delivered);
                assert!(text.contains("launched Safari"), "{text}");
                assert!(surface.is_some(), "the launched app's window is addressed");
                assert_eq!(FakeBackend::state().launched, vec!["Safari".to_string()]);

                let delivered = dispatch(&parsed_action(
                    "window",
                    json!({"op": "minimize", "target": window_id}),
                ))
                .await
                .expect("window runs");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("minimized"), "{text}");
                assert_eq!(
                    FakeBackend::state().window_ops,
                    vec![core::WindowOp::Minimize]
                );

                let delivered = dispatch(&parsed_action(
                    "menu",
                    json!({"target": window_id, "path": ["File", "Export"]}),
                ))
                .await
                .expect("menu runs");
                let (text, surface) = delivered_text(delivered);
                assert!(text.contains("chose menu File > Export"), "{text}");
                assert_eq!(surface, Some(test_window_target()));
                assert_eq!(
                    FakeBackend::state().menu_paths,
                    vec![vec!["File".to_string(), "Export".to_string()]]
                );

                let delivered = dispatch(&parsed_action("clipboard", json!({"op": "get"})))
                    .await
                    .expect("clipboard get runs");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("copied text"), "{text}");
                dispatch(&parsed_action(
                    "clipboard",
                    json!({"op": "set", "text": "hi"}),
                ))
                .await
                .expect("clipboard set runs");
                dispatch(&parsed_action("clipboard", json!({"op": "clear"})))
                    .await
                    .expect("clipboard clear runs");
                assert_eq!(
                    FakeBackend::state().clipboard_writes,
                    vec!["hi".to_string(), String::new()]
                );

                let delivered = dispatch(&parsed_action("hover", json!({"ref": "e2"})))
                    .await
                    .expect("hover runs");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("moved pointer"), "{text}");
                let delivered = dispatch(&parsed_action(
                    "hold",
                    json!({"keys": "space", "seconds": 0.2}),
                ))
                .await
                .expect("hold runs");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("held space"), "{text}");
                let inputs = FakeBackend::state().inputs.clone();
                assert!(
                    matches!(inputs.as_slice(), [
                        core::RawInput::MouseMove { point: (25.0, 25.0) },
                        core::RawInput::KeyHold { key, seconds },
                    ] if key == "space" && (*seconds - 0.2).abs() < 1e-9),
                    "{inputs:?}"
                );

                // `type` with a ref delegates to `set_value`.
                let delivered =
                    dispatch(&parsed_action("type", json!({"ref": "e2", "text": "abc"})))
                        .await
                        .expect("type with a ref runs");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("set value"), "{text}");
                assert!(
                    FakeBackend::state()
                        .element_acts
                        .contains(&core::ElementAct::SetValue {
                            text: "abc".to_string(),
                        })
                );
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn stale_ref_on_a_new_ref_action_refreshes_in_a_batch() {
        let _backend = fake_backend(FakeState {
            observation: Some(fake_observation(0.0)),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-stale-new-ref".to_string()), async {
                let window = test_window_target();
                core::store_observation(window.clone(), &fake_observation(0.0));
                core::set_last_surface(window);
                let actions = vec![parsed_action(
                    "set_value",
                    json!({"ref": "e99", "text": "x"}),
                )];
                let delivered = run_batch(&actions, None).await.expect("batch reports");
                let (text, _) = delivered_text(delivered);
                assert!(text.contains("batch stopped at step 1"), "{text}");
                assert!(text.contains("refreshed observation"), "{text}");
                assert!(text.contains("stale"), "{text}");
                assert!(core::resolve_ref("e2").is_ok(), "refs were refreshed");
            })
            .await;
    }

    #[tokio::test]
    #[serial_test::serial(computer_backend)]
    async fn wait_on_an_unnamed_ref_tracks_that_element_not_any_of_its_role() {
        let mut before = fake_observation(0.0);
        before.root.children[0].name = None;
        before.root.children.push(core::UiNode {
            role: "AXButton".to_string(),
            name: Some("OK".to_string()),
            value: None,
            frame: Some((100.0, 10.0, 80.0, 24.0)),
            actions: vec!["press".to_string()],
            focused: false,
            children: Vec::new(),
        });
        let mut after = before.clone();
        after.root.children.remove(0);
        let _backend = fake_backend(FakeState {
            observations: [before.clone(), after.clone()].into_iter().collect(),
            observation: Some(after),
            ..FakeState::default()
        });
        crate::agent::CURRENT_TOOL_AGENT_ID
            .scope(Some("computer-wait-unnamed-ref".to_string()), async {
                let window = test_window_target();
                core::store_observation(window.clone(), &before);
                let window_id = core::store_window_targets(std::slice::from_ref(&window)).remove(0);
                let cond = parsed_wait(json!({
                    "for": "disappear", "ref": "e2", "timeout": 1, "target": window_id
                }));
                let outcome = wait_condition(&cond).await.expect("wait runs");
                assert!(
                    outcome.met,
                    "the unnamed button the ref names disappeared even though another button remains"
                );
            })
            .await;
    }
}
