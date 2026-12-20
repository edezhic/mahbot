//! The accessibility half of the Windows backend: reading a window's UI Automation tree and acting
//! on the element a ref points at, on the apartment thread (see [`super::thread`]) — platform
//! handles are only ever held inside one call.
//!
//! The tree is the CONTROL view, not the raw provider scaffolding. Roles are UIA control types
//! mapped onto the shared vocabulary [`super::super::core::INTERACTIVE_ROLES`] knows (`edit` →
//! `textfield`, `hyperlink` → `link`, `tabitem` → `tab`), so a ref's role matches on every
//! platform; `actions` is a hint, and real pattern support is probed when an action runs.
//!
//! Reading is capped lower than the other platforms (2000 nodes) because UIA charges one
//! cross-process call per property. A cap stops the walk and is recorded as truncation, and a name
//! or value is kept to `core::MAX_NAME_CHARS` / `core::MAX_VALUE_CHARS` because a document-shaped
//! field reports a whole file as its value. A provider that runs out of TIME abandons the read as
//! a `degraded` timeout rather than returning half a tree; one that refuses a single child or
//! property only ends that subtree or leaves one field absent.

use super::super::core::{
    self, ElementAct, Impact, Locator, Observation, SurfaceGeometry, TargetSpec, Truncation, UiNode,
};
use super::{input, window};
use std::time::Duration;
use windows::Win32::Foundation::{E_ACCESSDENIED, E_NOTIMPL};
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::UI::Accessibility::{
    ExpandCollapseState_Expanded, IUIAutomation, IUIAutomationElement,
    IUIAutomationExpandCollapsePattern, IUIAutomationInvokePattern,
    IUIAutomationLegacyIAccessiblePattern, IUIAutomationSelectionItemPattern,
    IUIAutomationTogglePattern, IUIAutomationTreeWalker, IUIAutomationValuePattern,
    UIA_AppBarControlTypeId, UIA_ButtonControlTypeId, UIA_CalendarControlTypeId,
    UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId, UIA_CustomControlTypeId,
    UIA_DataGridControlTypeId, UIA_DataItemControlTypeId, UIA_DocumentControlTypeId,
    UIA_E_ELEMENTNOTAVAILABLE, UIA_E_ELEMENTNOTENABLED, UIA_E_NOTSUPPORTED, UIA_E_TIMEOUT,
    UIA_EditControlTypeId, UIA_ExpandCollapsePatternId, UIA_GroupControlTypeId,
    UIA_HeaderControlTypeId, UIA_HeaderItemControlTypeId, UIA_HyperlinkControlTypeId,
    UIA_ImageControlTypeId, UIA_InvokePatternId, UIA_LegacyIAccessiblePatternId,
    UIA_ListControlTypeId, UIA_ListItemControlTypeId, UIA_MenuBarControlTypeId,
    UIA_MenuControlTypeId, UIA_MenuItemControlTypeId, UIA_PATTERN_ID, UIA_PaneControlTypeId,
    UIA_ProgressBarControlTypeId, UIA_RadioButtonControlTypeId, UIA_ScrollBarControlTypeId,
    UIA_SelectionItemPatternId, UIA_SemanticZoomControlTypeId, UIA_SeparatorControlTypeId,
    UIA_SliderControlTypeId, UIA_SpinnerControlTypeId, UIA_SplitButtonControlTypeId,
    UIA_StatusBarControlTypeId, UIA_TabControlTypeId, UIA_TabItemControlTypeId,
    UIA_TableControlTypeId, UIA_TextControlTypeId, UIA_ThumbControlTypeId,
    UIA_TitleBarControlTypeId, UIA_TogglePatternId, UIA_ToolBarControlTypeId,
    UIA_ToolTipControlTypeId, UIA_TreeControlTypeId, UIA_TreeItemControlTypeId, UIA_ValuePatternId,
    UIA_WindowControlTypeId,
};
use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor};
use windows::core::BSTR;

/// How long one walk may spend before it gives up — inside [`super::OBSERVE_TIMEOUT`], so a stuck
/// provider still ends as a clean timeout, and equal to the apartment thread's transaction timeout,
/// so one stalled read spends the whole walk; the check before the next read stops it there.
pub(super) const WALK_DEADLINE: Duration = Duration::from_secs(10);

/// Below `core::MAX_TREE_NODES`, since UIA pays one cross-process read per property; reaching it
/// stops the walk and is recorded as its ceiling.
const MAX_NODES: usize = 2000;

const VALUE_ROLES: &[&str] = &[
    "textfield",
    "combobox",
    "text",
    "document",
    "spinner",
    "slider",
];

pub(super) fn observe(uia: &IUIAutomation, target: &TargetSpec) -> anyhow::Result<Observation> {
    if matches!(target, TargetSpec::Screen) {
        return Err(core::screen_observe_error());
    }
    let resolved = window::resolve(target)?;
    let title = window::title_text(resolved.hwnd);
    let element = window_element(uia, &resolved)?;
    let budget = core::Budget::new(
        WALK_DEADLINE,
        "tree walk",
        core::window_description(&resolved.app_name, &title),
    );
    let tree = build_tree(uia, &element, resolved.surface, &budget)?;
    let mut truncation = tree.truncation;
    let window_title = Some(truncation.keep_name(&title));
    Ok(Observation {
        app_name: resolved.app_name,
        window_title,
        surface: resolved.surface,
        root: tree.root,
        truncation,
    })
}

pub(super) fn act_on_element(
    uia: &IUIAutomation,
    target: &TargetSpec,
    locator: &Locator,
    act: &ElementAct,
) -> anyhow::Result<Impact> {
    let resolved = window::resolve(target)?;
    window::ensure_actuation_allowed(Some(resolved.hwnd))?;
    window::ensure_not_own_window(resolved.hwnd)?;
    let element = window_element(uia, &resolved)?;
    let budget = core::Budget::new(
        WALK_DEADLINE,
        "tree walk",
        core::window_description(&resolved.app_name, &resolved.title),
    );
    let tree = build_tree(uia, &element, resolved.surface, &budget)?;
    let (matched, confirmed) = core::resolve_locator_confirmed(&tree.root, locator)?;
    let index = core::pre_order_index(&tree.root, matched);
    let element = tree.handles.get(index).ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_STALE_ELEMENT,
            "element is no longer in the window's tree — re-observe and use a fresh ref",
        )
    })?;
    let impact = match act {
        ElementAct::Press => press(element, &resolved),
        ElementAct::SetValue { text } => set_value(element, resolved.hwnd, text),
        ElementAct::ShowMenu => Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "context menu via accessibility is not supported — use a right click",
        )),
    }?;
    Ok(core::impact_note(impact, confirmed.note(locator)))
}

/// The element's centre in normalized 0-1000 surface coordinates, read fresh from the tree so an
/// escalated coordinate action lands on the element the ref still names.
pub(super) fn element_center(
    uia: &IUIAutomation,
    target: &TargetSpec,
    locator: &Locator,
) -> anyhow::Result<(f64, f64)> {
    let resolved = window::resolve(target)?;
    let element = window_element(uia, &resolved)?;
    let budget = core::Budget::new(
        WALK_DEADLINE,
        "tree walk",
        core::window_description(&resolved.app_name, &resolved.title),
    );
    let tree = build_tree(uia, &element, resolved.surface, &budget)?;
    let (matched, _) = core::resolve_locator_confirmed(&tree.root, locator)?;
    let index = core::pre_order_index(&tree.root, matched);
    let element = tree.handles.get(index).ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_STALE_ELEMENT,
            "element is no longer in the window's tree — re-observe and use a fresh ref",
        )
    })?;
    let point = clickable_point(element).ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "element has no visible point — re-observe, or act on it by coordinates",
        )
    })?;
    core::surface_to_normalized(f64::from(point.x), f64::from(point.y), &resolved.surface)
}

/// Traverse the target window's menu bar along `path` and invoke the last item.
pub(super) fn menu(
    uia: &IUIAutomation,
    target: &TargetSpec,
    path: &[String],
) -> anyhow::Result<Impact> {
    if path.is_empty() {
        return Err(core::taxonomy_error(
            core::ERR_NOT_MATCHED,
            "menu path is empty — name at least one menu item",
        ));
    }
    let resolved = window::resolve(target)?;
    window::ensure_actuation_allowed(Some(resolved.hwnd))?;
    window::ensure_not_own_window(resolved.hwnd)?;
    let root = window_element(uia, &resolved)?;
    let budget = core::Budget::new(
        WALK_DEADLINE,
        "menu walk",
        core::window_description(&resolved.app_name, &resolved.title),
    );
    // SAFETY: `uia` is this thread's client; the walker comes back owned.
    let walker = unsafe { uia.ControlViewWalker() }
        .map_err(|e| map_uia_error("open the accessibility tree walker", &e))?;
    let menubar = find_menu_bar(&walker, &root, &budget)?.ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!(
                "{} exposes no accessibility menu bar — use keyboard shortcuts, or click the menu \
                 by coordinates",
                core::window_description(&resolved.app_name, &resolved.title)
            ),
        )
    })?;
    let mut parent = menubar;
    let mut level = "the menu bar".to_string();
    for (index, wanted) in path.iter().enumerate() {
        let Some(found) = find_named(&walker, &parent, wanted, &budget)? else {
            let names = available_names(&walker, &parent, &budget)?;
            let available = if names.is_empty() {
                "no menu items are exposed under it".to_string()
            } else {
                format!("available: {}", names.join(", "))
            };
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "no menu item named \"{wanted}\" under {level} — {available}; nothing was chosen"
                ),
            ));
        };
        if index + 1 == path.len() {
            return invoke_menu_item(&found);
        }
        let realized = !menu_items(&walker, &found, &budget)?.is_empty();
        if !realized && !can_expand_menu_item(&found) {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "menu item \"{wanted}\" has no submenu — the path continues past a leaf item; \
                     nothing was chosen"
                ),
            ));
        }
        if let Impact::Unconfirmed(detail) = expand_menu_item(&found)? {
            return Ok(Impact::Unconfirmed(format!(
                "menu item \"{wanted}\" did not confirm expanding, so the rest of the menu path \
                 was not chosen — {detail}"
            )));
        }
        // UIA commonly realizes a submenu's items only once the item expands: poll for them
        // before descending, so the next lookup reads the opened menu.
        if !realized && !wait_for_submenu_items(&walker, &found, &budget)? {
            return Err(core::taxonomy_error(
                core::ERR_NOT_MATCHED,
                format!(
                    "menu item \"{wanted}\" expanded but exposed no submenu items — the path \
                     continues past a leaf item"
                ),
            ));
        }
        parent = found;
        level = format!("menu item \"{wanted}\"");
    }
    Ok(Impact::Done)
}

fn wait_for_submenu_items(
    walker: &IUIAutomationTreeWalker,
    item: &IUIAutomationElement,
    budget: &core::Budget,
) -> anyhow::Result<bool> {
    for attempt in 0..core::SUBMENU_POLL_ATTEMPTS {
        if attempt > 0 {
            std::thread::sleep(core::SUBMENU_POLL);
        }
        if !menu_items(walker, item, budget)?.is_empty() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Attributed to the surface the call addressed when it can be: the element must belong to the
/// resolved window's process, and a non-NULL native handle must root in that window. The handle
/// alone cannot be compared with the top-level one — a classic Win32 control reports its own child
/// handle and a WPF-style element reports NULL — so a NULL handle whose process matches is
/// accepted.
pub(super) fn focused_element(
    uia: &IUIAutomation,
    target: Option<&TargetSpec>,
) -> Option<core::FocusedElement> {
    // SAFETY: `uia` is this apartment thread's client; the element comes back owned.
    let element = unsafe { uia.GetFocusedElement() }.ok()?;
    if let Some(target) = target
        && !matches!(target, TargetSpec::Screen)
    {
        let resolved = window::resolve(target).ok()?;
        // SAFETY: `element` is live; the process id is returned by value.
        let pid = unsafe { element.CurrentProcessId() }.ok()?;
        if pid.cast_unsigned() != resolved.pid {
            return None;
        }
        // SAFETY: `element` is live; the handle is returned by value.
        let hwnd = unsafe { element.CurrentNativeWindowHandle() }.ok()?;
        if !hwnd.0.is_null() {
            // SAFETY: `hwnd` is an OS handle we do not own, checked non-null above.
            let root = unsafe { GetAncestor(hwnd, GA_ROOT) };
            let root = if root.0.is_null() { hwnd } else { root };
            if root != resolved.hwnd {
                return None;
            }
        }
    }
    // SAFETY: `element` is live; the control type is returned by value.
    let control_type = unsafe { element.CurrentControlType() }.map_or(0, |id| id.0);
    let kind = role_and_actions(control_type).0;
    // SAFETY: `element` is live; the name comes back as an owned `BSTR`.
    let name = unsafe { element.CurrentName() }
        .ok()
        .map(|name| name.to_string())
        .filter(|name| !name.is_empty());
    Some(core::FocusedElement {
        kind: kind.to_string(),
        name,
    })
}

fn window_element(
    uia: &IUIAutomation,
    resolved: &window::TargetWindow,
) -> anyhow::Result<IUIAutomationElement> {
    // SAFETY: `resolved.hwnd` is not owned here; `uia` is this thread's client.
    unsafe { uia.ElementFromHandle(resolved.hwnd) }.map_err(|e| {
        map_uia_error(
            &format!("open the accessibility tree of \"{}\"", resolved.title),
            &e,
        )
    })
}

struct Tree {
    root: UiNode,
    /// One element per node, in the same pre-order as `root` — the mapping
    /// [`core::pre_order_index`] lands in.
    handles: Vec<IUIAutomationElement>,
    truncation: Truncation,
}

struct Walk<'a> {
    walker: IUIAutomationTreeWalker,
    origin: (f64, f64),
    budget: &'a core::Budget,
    nodes: usize,
    handles: Vec<IUIAutomationElement>,
    truncation: Truncation,
}

fn build_tree(
    uia: &IUIAutomation,
    root: &IUIAutomationElement,
    surface: SurfaceGeometry,
    budget: &core::Budget,
) -> anyhow::Result<Tree> {
    // SAFETY: `uia` is this thread's `Ctx` client; the walker comes back owned, held by `Walk`.
    let walker = unsafe { uia.ControlViewWalker() }
        .map_err(|e| map_uia_error("open the accessibility tree walker", &e))?;
    let mut walk = Walk {
        walker,
        origin: (surface.x, surface.y),
        budget,
        nodes: 0,
        handles: Vec::new(),
        truncation: Truncation::default(),
    };
    let root = walk.node(root, 0)?;
    Ok(Tree {
        root,
        handles: walk.handles,
        truncation: walk.truncation,
    })
}

impl Walk<'_> {
    fn node(&mut self, element: &IUIAutomationElement, depth: usize) -> anyhow::Result<UiNode> {
        self.budget.check()?;
        self.nodes += 1;
        self.handles.push(element.clone());
        let mut node = read_node(element, self.origin, &mut self.truncation, self.budget)?;
        self.budget.check()?;
        if depth >= core::MAX_TREE_DEPTH {
            // Only a node with a subtree is a cut, so a leaf at the ceiling is not a truncation.
            // SAFETY: `element` belongs to this walk's client; the probe discards the child.
            if unsafe { self.walker.GetFirstChildElement(element) }.is_ok() {
                self.truncation.cut_depth(core::MAX_TREE_DEPTH);
            }
            return Ok(node);
        }
        // SAFETY: `element` belongs to this walk's client; the child comes back owned.
        let mut child = unsafe { self.walker.GetFirstChildElement(element) }.ok();
        while let Some(element) = child {
            if self.nodes >= MAX_NODES {
                self.truncation.hit_node_ceiling(MAX_NODES);
                break;
            }
            self.budget.check()?;
            node.children.push(self.node(&element, depth + 1)?);
            // SAFETY: as above — `element` is still alive here; the sibling comes back owned.
            child = unsafe { self.walker.GetNextSiblingElement(&element) }.ok();
        }
        Ok(node)
    }
}

fn read_node(
    element: &IUIAutomationElement,
    origin: (f64, f64),
    truncation: &mut Truncation,
    budget: &core::Budget,
) -> anyhow::Result<UiNode> {
    budget.check()?;
    // SAFETY: `element` is live; the control type is returned by value.
    let control_type = unsafe { element.CurrentControlType() }.map_or(0, |id| id.0);
    let (role, actions) = role_and_actions(control_type);
    budget.check()?;
    // SAFETY: `element` is live; the name comes back as an owned `BSTR`.
    let name = unsafe { element.CurrentName() }
        .ok()
        .map(|name| name.to_string())
        .filter(|name| !name.is_empty())
        .map(|name| truncation.keep_name(&name));
    budget.check()?;
    // SAFETY: `element` is live; the rectangle is returned by value.
    let frame = unsafe { element.CurrentBoundingRectangle() }
        .ok()
        .and_then(|rect| surface_frame(rect, origin));
    budget.check()?;
    let focused =
        // SAFETY: `element` is live and the focus flag comes back by value.
        unsafe { element.CurrentHasKeyboardFocus() }.is_ok_and(windows::core::BOOL::as_bool);
    let value = if VALUE_ROLES.contains(&role) {
        read_value(element, budget)?.map(|value| truncation.keep_value(&value))
    } else {
        None
    };
    Ok(UiNode {
        role: role.to_string(),
        name,
        value,
        frame,
        actions: actions.iter().map(|action| (*action).to_string()).collect(),
        focused,
        children: Vec::new(),
    })
}

/// The caller keeps it through [`Truncation::keep_value`], where the cap applies. `Err` is the
/// walk's budget spent; an absent pattern or unreadable value is `Ok(None)`.
fn read_value(
    element: &IUIAutomationElement,
    budget: &core::Budget,
) -> anyhow::Result<Option<String>> {
    budget.check()?;
    // SAFETY: `element` is live; the password flag is returned by value.
    if unsafe { element.CurrentIsPassword() }.is_ok_and(windows::core::BOOL::as_bool) {
        return Ok(None);
    }
    budget.check()?;
    // SAFETY: `element` is live; the pattern id is a constant and the pattern comes back owned.
    let Ok(pattern) =
        (unsafe { element.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId) })
    else {
        return Ok(None);
    };
    budget.check()?;
    // SAFETY: `pattern` is that owned interface; the value is an owned `BSTR`.
    let Ok(value) = (unsafe { pattern.CurrentValue() }) else {
        return Ok(None);
    };
    let value = value.to_string();
    Ok(if value.is_empty() { None } else { Some(value) })
}

fn surface_frame(rect: RECT, origin: (f64, f64)) -> Option<(f64, f64, f64, f64)> {
    let width = f64::from(rect.right - rect.left);
    let height = f64::from(rect.bottom - rect.top);
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    Some((
        f64::from(rect.left) - origin.0,
        f64::from(rect.top) - origin.1,
        width,
        height,
    ))
}

/// The role name and action hints for a UIA control type, keeping the shared vocabulary's spelling
/// where it knows the role (`edit` → `textfield`, `hyperlink` → `link`, `tabitem` → `tab`).
fn role_and_actions(control_type: i32) -> (&'static str, &'static [&'static str]) {
    const PRESS: &[&str] = &["press"];
    const SELECT: &[&str] = &["select"];
    const VALUE: &[&str] = &["set-value"];
    match control_type {
        x if x == UIA_ButtonControlTypeId.0 => ("button", PRESS),
        x if x == UIA_SplitButtonControlTypeId.0 => ("button", &["press", "expand"]),
        x if x == UIA_CheckBoxControlTypeId.0 => ("checkbox", &["toggle"]),
        x if x == UIA_RadioButtonControlTypeId.0 => ("radiobutton", SELECT),
        x if x == UIA_ComboBoxControlTypeId.0 => ("combobox", &["expand", "set-value"]),
        x if x == UIA_EditControlTypeId.0 => ("textfield", VALUE),
        x if x == UIA_HyperlinkControlTypeId.0 => ("link", PRESS),
        x if x == UIA_MenuItemControlTypeId.0 => ("menuitem", PRESS),
        x if x == UIA_MenuControlTypeId.0 => ("menu", &[]),
        x if x == UIA_MenuBarControlTypeId.0 => ("menubar", &[]),
        x if x == UIA_ListItemControlTypeId.0 => ("listitem", SELECT),
        x if x == UIA_DataItemControlTypeId.0 => ("listitem", SELECT),
        x if x == UIA_ListControlTypeId.0 => ("list", &[]),
        x if x == UIA_TabItemControlTypeId.0 => ("tab", SELECT),
        x if x == UIA_TabControlTypeId.0 => ("tabgroup", &[]),
        x if x == UIA_TreeItemControlTypeId.0 => ("treeitem", &["select", "expand"]),
        x if x == UIA_TreeControlTypeId.0 => ("tree", &[]),
        x if x == UIA_TableControlTypeId.0 => ("table", &[]),
        x if x == UIA_DataGridControlTypeId.0 => ("table", &[]),
        x if x == UIA_HeaderControlTypeId.0 => ("header", &[]),
        x if x == UIA_HeaderItemControlTypeId.0 => ("headeritem", SELECT),
        x if x == UIA_SliderControlTypeId.0 => ("slider", VALUE),
        x if x == UIA_SpinnerControlTypeId.0 => ("spinner", VALUE),
        x if x == UIA_ScrollBarControlTypeId.0 => ("scrollbar", &[]),
        x if x == UIA_ProgressBarControlTypeId.0 => ("progressbar", &[]),
        x if x == UIA_StatusBarControlTypeId.0 => ("statusbar", &[]),
        x if x == UIA_ToolBarControlTypeId.0 => ("toolbar", &[]),
        x if x == UIA_ToolTipControlTypeId.0 => ("tooltip", &[]),
        x if x == UIA_TitleBarControlTypeId.0 => ("titlebar", &[]),
        x if x == UIA_SeparatorControlTypeId.0 => ("separator", &[]),
        x if x == UIA_ThumbControlTypeId.0 => ("thumb", &[]),
        x if x == UIA_ImageControlTypeId.0 => ("image", &[]),
        x if x == UIA_TextControlTypeId.0 => ("text", &[]),
        x if x == UIA_DocumentControlTypeId.0 => ("document", VALUE),
        x if x == UIA_GroupControlTypeId.0 => ("group", &[]),
        x if x == UIA_PaneControlTypeId.0 => ("pane", &[]),
        x if x == UIA_WindowControlTypeId.0 => ("window", &[]),
        x if x == UIA_CalendarControlTypeId.0 => ("calendar", &[]),
        x if x == UIA_CustomControlTypeId.0 => ("custom", &[]),
        x if x == UIA_AppBarControlTypeId.0 => ("toolbar", &[]),
        x if x == UIA_SemanticZoomControlTypeId.0 => ("group", &[]),
        _ => ("unknown", &[]),
    }
}

/// Press an element the way a user would: the first accessibility action it actually supports, in
/// the order a screen reader tries them, and — only when it supports none — a click on its own
/// point.
fn press(
    element: &IUIAutomationElement,
    resolved: &window::TargetWindow,
) -> anyhow::Result<Impact> {
    // SAFETY: each closure is one method on a pattern `attempt` owns, on the thread that owns it.
    let pressed = attempt(
        element,
        UIA_InvokePatternId,
        |p: &IUIAutomationInvokePattern| unsafe { p.Invoke() },
    )
    .or_else(|| {
        attempt(
            element,
            UIA_TogglePatternId,
            |p: &IUIAutomationTogglePattern| unsafe { p.Toggle() },
        )
    })
    .or_else(|| {
        attempt(
            element,
            UIA_SelectionItemPatternId,
            |p: &IUIAutomationSelectionItemPattern| unsafe { p.Select() },
        )
    })
    .or_else(|| {
        attempt(
            element,
            UIA_ExpandCollapsePatternId,
            |p: &IUIAutomationExpandCollapsePattern| unsafe {
                if p.CurrentExpandCollapseState()
                    .is_ok_and(|state| state == ExpandCollapseState_Expanded)
                {
                    p.Collapse()
                } else {
                    p.Expand()
                }
            },
        )
    })
    .or_else(|| {
        attempt(
            element,
            UIA_LegacyIAccessiblePatternId,
            |p: &IUIAutomationLegacyIAccessiblePattern| unsafe { p.DoDefaultAction() },
        )
    });
    if let Some(result) = pressed {
        return result;
    }
    let point = clickable_point(element).ok_or_else(|| {
        core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "element supports no press action and has no visible point — re-observe, or click it by \
             coordinates",
        )
    })?;
    // A synthesised click is a point action, so the window must be in front first.
    window::activate(resolved.hwnd);
    window::ensure_foreground(resolved.hwnd)?;
    let impact = input::click_absolute(point.x, point.y)?;
    let local = core::surface_local((f64::from(point.x), f64::from(point.y)), &resolved.surface);
    Ok(core::impact_note(
        impact,
        format!(
            "the element supports no press action, so it was clicked at {}",
            core::placed_point(local, &resolved.surface)
        ),
    ))
}

/// `None` means "try the next one": the pattern is absent, or the action is unsupported. A pattern
/// that *fails* is the element's own answer and comes back as `Some`, so it is reported rather than
/// replaced by a coordinate click claiming a click the element never received.
fn attempt<T: windows::core::Interface>(
    element: &IUIAutomationElement,
    id: UIA_PATTERN_ID,
    action: impl FnOnce(&T) -> windows::core::Result<()>,
) -> Option<anyhow::Result<Impact>> {
    attempt_named(element, id, "press the element", action)
}

/// The same probe with its own description for the error text.
fn attempt_named<T: windows::core::Interface>(
    element: &IUIAutomationElement,
    id: UIA_PATTERN_ID,
    what: &str,
    action: impl FnOnce(&T) -> windows::core::Result<()>,
) -> Option<anyhow::Result<Impact>> {
    // SAFETY: `element` is live and the pattern id is a constant; the pattern comes back owned.
    let pattern = unsafe { element.GetCurrentPatternAs::<T>(id) }.ok()?;
    match action(&pattern) {
        Ok(()) => Some(Ok(Impact::Done)),
        Err(error) if is_unsupported(&error) => None,
        Err(error) => Some(map_uia_action_error(what, &error)),
    }
}

/// The element does not support the action at all, as opposed to having refused it.
fn is_unsupported(error: &windows::core::Error) -> bool {
    let code = error.code().0.cast_unsigned();
    code == UIA_E_NOTSUPPORTED || code == E_NOTIMPL.0.cast_unsigned()
}

/// Whether the element is a control a person would type into: an edit field, a numeric spinner, or
/// a document surface. A combo box is deliberately absent — a dropdown-only one shows no text
/// field, and typing into it would silently do nothing.
fn is_editable(element: &IUIAutomationElement) -> bool {
    // SAFETY: `element` is live; the control type is returned by value.
    let control_type = unsafe { element.CurrentControlType() }.map_or(0, |id| id.0);
    [
        UIA_EditControlTypeId.0,
        UIA_SpinnerControlTypeId.0,
        UIA_DocumentControlTypeId.0,
    ]
    .contains(&control_type)
}

fn clickable_point(element: &IUIAutomationElement) -> Option<POINT> {
    let mut point = POINT::default();
    // SAFETY: `point` is a live local the call fills in place.
    let reported = unsafe { element.GetClickablePoint(&raw mut point) };
    if reported.is_ok_and(windows::core::BOOL::as_bool) {
        return Some(point);
    }
    // SAFETY: `element` is live; the rectangle is returned by value.
    let rect = unsafe { element.CurrentBoundingRectangle() }.ok()?;
    if rect.right <= rect.left || rect.bottom <= rect.top {
        return None;
    }
    Some(POINT {
        x: rect.left + (rect.right - rect.left) / 2,
        y: rect.top + (rect.bottom - rect.top) / 2,
    })
}

fn control_type(element: &IUIAutomationElement) -> i32 {
    // SAFETY: `element` is live; the control type is returned by value.
    unsafe { element.CurrentControlType() }.map_or(0, |id| id.0)
}

fn element_name(element: &IUIAutomationElement) -> Option<String> {
    // SAFETY: `element` is live; the name comes back as an owned `BSTR`.
    unsafe { element.CurrentName() }
        .ok()
        .map(|name| name.to_string())
        .filter(|name| !name.is_empty())
}

fn name_matches(element: &IUIAutomationElement, wanted: &str) -> bool {
    element_name(element).is_some_and(|name| name.trim().eq_ignore_ascii_case(wanted.trim()))
}

fn find_menu_bar(
    walker: &IUIAutomationTreeWalker,
    root: &IUIAutomationElement,
    budget: &core::Budget,
) -> anyhow::Result<Option<IUIAutomationElement>> {
    let mut stack = vec![root.clone()];
    let mut seen = 0usize;
    while let Some(element) = stack.pop() {
        budget.check()?;
        seen += 1;
        if seen > MAX_NODES {
            break;
        }
        if control_type(&element) == UIA_MenuBarControlTypeId.0 {
            return Ok(Some(element));
        }
        for child in child_elements(walker, &element, budget)?.into_iter().rev() {
            stack.push(child);
        }
    }
    Ok(None)
}

fn child_elements(
    walker: &IUIAutomationTreeWalker,
    element: &IUIAutomationElement,
    budget: &core::Budget,
) -> anyhow::Result<Vec<IUIAutomationElement>> {
    let mut children = Vec::new();
    budget.check()?;
    // SAFETY: `element` belongs to this thread's client; the child comes back owned.
    let mut child = unsafe { walker.GetFirstChildElement(element) }.ok();
    while let Some(current) = child {
        budget.check()?;
        // SAFETY: `current` is owned and live; the sibling comes back owned.
        let next = unsafe { walker.GetNextSiblingElement(&current) }.ok();
        children.push(current);
        child = next;
    }
    Ok(children)
}

/// Whether an element is a `Menu` container: a submenu's items may be children of one rather
/// than of the menu item that opened it.
fn is_menu_container(element: &IUIAutomationElement) -> bool {
    control_type(element) == UIA_MenuControlTypeId.0
}

/// The menu items directly under `parent`, unwrapping `Menu` containers: a submenu's items may
/// sit under a Menu element, while a nested menu item's own subtree is never searched.
fn menu_items(
    walker: &IUIAutomationTreeWalker,
    parent: &IUIAutomationElement,
    budget: &core::Budget,
) -> anyhow::Result<Vec<IUIAutomationElement>> {
    let mut items = Vec::new();
    let mut stack: Vec<IUIAutomationElement> = child_elements(walker, parent, budget)?
        .into_iter()
        .rev()
        .collect();
    while let Some(child) = stack.pop() {
        if is_menu_container(&child) {
            for nested in child_elements(walker, &child, budget)?.into_iter().rev() {
                stack.push(nested);
            }
        } else {
            items.push(child);
        }
    }
    Ok(items)
}

fn find_named(
    walker: &IUIAutomationTreeWalker,
    parent: &IUIAutomationElement,
    wanted: &str,
    budget: &core::Budget,
) -> anyhow::Result<Option<IUIAutomationElement>> {
    Ok(menu_items(walker, parent, budget)?
        .into_iter()
        .find(|item| name_matches(item, wanted)))
}

fn available_names(
    walker: &IUIAutomationTreeWalker,
    parent: &IUIAutomationElement,
    budget: &core::Budget,
) -> anyhow::Result<Vec<String>> {
    Ok(menu_items(walker, parent, budget)?
        .iter()
        .filter_map(element_name)
        .collect())
}

/// Whether a menu item can open a submenu whose children UIA realizes only after expansion: the
/// element advertises the ExpandCollapse pattern. A leaf item exposes no such pattern, so it is
/// never invoked to find out whether it has a submenu.
fn can_expand_menu_item(element: &IUIAutomationElement) -> bool {
    // SAFETY: `element` is live and the pattern id is a constant; the pattern comes back owned.
    unsafe {
        element
            .GetCurrentPatternAs::<IUIAutomationExpandCollapsePattern>(UIA_ExpandCollapsePatternId)
    }
    .is_ok()
}

/// The Invoke pattern, or `None` when the element does not support it.
fn invoke_pattern(element: &IUIAutomationElement, ctx: &str) -> Option<anyhow::Result<Impact>> {
    attempt_named(
        element,
        UIA_InvokePatternId,
        ctx,
        |p: &IUIAutomationInvokePattern| unsafe { p.Invoke() },
    )
}

/// The LegacyIAccessible pattern's default action, or `None` when unsupported.
fn legacy_action_pattern(
    element: &IUIAutomationElement,
    ctx: &str,
) -> Option<anyhow::Result<Impact>> {
    attempt_named(
        element,
        UIA_LegacyIAccessiblePatternId,
        ctx,
        |p: &IUIAutomationLegacyIAccessiblePattern| unsafe { p.DoDefaultAction() },
    )
}

/// The ExpandCollapse pattern: expands the item (or, with `toggle`, collapses it when expanded),
/// or `None` when unsupported.
fn expand_collapse_pattern(
    element: &IUIAutomationElement,
    ctx: &str,
    toggle: bool,
) -> Option<anyhow::Result<Impact>> {
    attempt_named(
        element,
        UIA_ExpandCollapsePatternId,
        ctx,
        |p: &IUIAutomationExpandCollapsePattern| unsafe {
            let expanded = p
                .CurrentExpandCollapseState()
                .is_ok_and(|state| state == ExpandCollapseState_Expanded);
            if !expanded {
                p.Expand()
            } else if toggle {
                p.Collapse()
            } else {
                Ok(())
            }
        },
    )
}

fn expand_menu_item(element: &IUIAutomationElement) -> anyhow::Result<Impact> {
    let ctx = "expand the menu item";
    expand_collapse_pattern(element, ctx, false)
        .or_else(|| invoke_pattern(element, ctx))
        .or_else(|| legacy_action_pattern(element, ctx))
        .unwrap_or_else(|| {
            Err(core::taxonomy_error(
                core::ERR_UNSUPPORTED,
                "menu item supports no expand action — open its menu with the keyboard or a click",
            ))
        })
}

fn invoke_menu_item(element: &IUIAutomationElement) -> anyhow::Result<Impact> {
    let ctx = "invoke the menu item";
    invoke_pattern(element, ctx)
        .or_else(|| legacy_action_pattern(element, ctx))
        .or_else(|| expand_collapse_pattern(element, ctx, true))
        .unwrap_or_else(|| {
            Err(core::taxonomy_error(
                core::ERR_UNSUPPORTED,
                "menu item supports no invoke action — use the keyboard or click it by coordinates",
            ))
        })
}

/// The value pattern when writable, otherwise — for an EDITABLE control only — focus it and type
/// over its contents. Anything else is refused: typing into an arbitrary control is destructive.
fn set_value(element: &IUIAutomationElement, hwnd: HWND, text: &str) -> anyhow::Result<Impact> {
    // SAFETY: `element` is live; the password flag is returned by value.
    if unsafe { element.CurrentIsPassword() }.is_ok_and(windows::core::BOOL::as_bool) {
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "element is a password field — its value cannot be set through the accessibility \
             channel; click it and use `type` without a ref",
        ));
    }
    // SAFETY: `element` is live on this thread; the pattern and the `BSTR` are locals of this
    // block.
    unsafe {
        if let Ok(pattern) =
            element.GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
        {
            let read_only = pattern
                .CurrentIsReadOnly()
                .is_ok_and(windows::core::BOOL::as_bool);
            if !read_only {
                match pattern.SetValue(&BSTR::from(text)) {
                    Ok(()) => return Ok(Impact::Done),
                    Err(e) if is_unsupported(&e) => {}
                    Err(e) => return map_uia_action_error("set the element's value", &e),
                }
            }
        }
    }
    if !is_editable(element) {
        return Err(core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            "element has no writable value and is not an editable field — use click by \
             coordinates and raw typing instead",
        ));
    }
    // Typing goes to the foreground window, so the window comes first.
    window::activate(hwnd);
    window::ensure_foreground(hwnd)?;
    // SAFETY: `element` is live, focusing takes no pointer of ours, and it runs on the owning
    // thread.
    unsafe { element.SetFocus() }.map_err(|e| map_uia_error("focus the element", &e))?;
    if let Impact::Unconfirmed(detail) = input::select_all()? {
        return Err(core::taxonomy_error(
            core::ERR_DEGRADED,
            format!(
                "the element's value was not set and no text was typed — selecting its existing \
                 text was only partly delivered ({detail}), so the field's selection is now \
                 unknown"
            ),
        ));
    }
    if text.is_empty() {
        return input::delete_selection();
    }
    input::type_text_into_focus(text)
}

/// Everything [`map_uia_error`] classifies means the action was not performed, so it stays an
/// error; a provider out of time is the one case the element may have acted anyway, and it answers
/// [`Impact::Unconfirmed`] rather than inviting a second press.
fn map_uia_action_error(action: &str, error: &windows::core::Error) -> anyhow::Result<Impact> {
    if error.code().0.cast_unsigned() == UIA_E_TIMEOUT {
        return Ok(Impact::Unconfirmed(format!(
            "the element's provider did not answer {action} within its own timeout, so the call \
             was abandoned while it may still complete — {error}"
        )));
    }
    Err(map_uia_error(action, error))
}

/// A gone element and a disabled one each call for a different next step; anything else is
/// `degraded`.
fn map_uia_error(action: &str, error: &windows::core::Error) -> anyhow::Error {
    // Access denied is the typed permission failure, so a caller branching on it needs no text.
    if error.code() == E_ACCESSDENIED {
        return core::permission_denied(format!("failed to {action}: {error}"));
    }
    match error.code().0.cast_unsigned() {
        // Gone: its ref no longer resolves, so re-observing is the way back.
        UIA_E_ELEMENTNOTAVAILABLE => core::taxonomy_error(
            core::ERR_STALE_ELEMENT,
            format!(
                "failed to {action}: the element is no longer there — re-observe and act on the \
                 element the tree shows now ({error})"
            ),
        ),
        // Disabled: another element or a coordinate click is the way round it, not a retry.
        UIA_E_ELEMENTNOTENABLED => core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!(
                "failed to {action}: the control is disabled, so the action is not available for \
                 it until its state changes — act on an enabled element, or use coordinates \
                 ({error})"
            ),
        ),
        UIA_E_NOTSUPPORTED => core::taxonomy_error(
            core::ERR_UNSUPPORTED,
            format!(
                "failed to {action}: the control does not support it — act on it by coordinates \
                 or use another element ({error})"
            ),
        ),
        _ => core::taxonomy_error(core::ERR_DEGRADED, format!("failed to {action}: {error}")),
    }
}
