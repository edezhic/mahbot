# computer — reference

`action` is one tagged object per call, e.g. `{"click": {"ref": "e1"}}`; `batch` carries several of them.

Every point and region is normalized 0–1000 of the surface the call names. A region is `[x0, y0, x1, y1]`. Each string argument is capped at 2,000 characters; `depth` is 1–25; `amount` is 1–100; `seconds` is greater than 0 and at most 10.

## Actions

- `observe` — read a surface's tree and mint element refs (`e1`, `e2`, …). `target` names the surface; `ref` narrows to the subtree beneath an element; `depth` narrows to that many levels; `kind` narrows to one kind, matched against the kinds it prints; `changed` answers what differs from the remembered look; `screenshot: true` adds a capture of the same surface, and `mark: true` (which implies `screenshot`) draws the interactive elements' refs onto it — both apply to a full observation only.
- `screenshot` — capture a surface as an image; `target` names it.
- `zoom` — capture a crop; `region` is required and `target` names the surface.
- `apps` — list applications with their ids.
- `windows` — list windows with their ids, optionally for one application by `app`.
- `click` — click a `ref`, or a point by `x` and `y`. `button` is `left`, `right` or `middle`; `double` asks for a double click; `modifiers` is any of `cmd`, `ctrl`, `alt`, `shift`. A plain left click on a ref goes through the accessibility layer first; a right click tries the element's own menu action first; both escalate to a coordinate click at the element's centre when that is refused or impossible. Double clicks and modifier clicks on a ref are delivered by coordinates.
- `type` — set an element's value when `ref` names one (background first, escalating to click, select-all and type), or type into the focused control when it does not; `text` is required.
- `set_value` — set an element's value by `ref`; `text` is required. Same background-first path as `type` with a ref.
- `press` — press a key chord in `keys`, e.g. `"ctrl+c"`.
- `hold` — keep one key down in `keys` (a key name or modifier such as `shift`, `space`, `cmd`) for `seconds` (default 0.5, at most 10), then release it.
- `scroll` — scroll `direction` (`up`, `down`, `left`, `right`, the direction the view moves, so `down` reveals content further down), optionally at a point by `x` and `y` on `target`, by `amount` steps.
- `drag` — drag from `from` to `to` on `target`; each end is a point `[x, y]` or an element `ref`, whose current centre is used. A drag runs on one surface.
- `hover` — move the pointer over a `ref` or a point `x`/`y` without pressing a button; the target window is not raised.
- `cursor` — report the pointer position.
- `wait` — pause `seconds`, or wait for a condition with `until`.
- `batch` — run several actions in one call with one post-action observation.
- `launch` — start an application by `app` (a name or app id), or switch to it when it is already running.
- `window` — manage a window: `op` is `minimize`, `maximize`, `restore`, `move` or `close`, on `target`. `move` needs `x` and `y` (the window's new top-left corner, normalized 0–1000 of the screen) and optionally `width` and `height` together (normalized size of the screen; without them the window keeps its current size, which also works on a minimized window); the other operations take no coordinates.
- `menu` — open a menu or choose a menu item along `path`, a list of titles (at most 8). One title opens that menu; a longer path opens each menu and presses the last item. A path is refused rather than guessing when an intermediate item does not expose a submenu without being activated; open the menu first and pass the path it reveals.
- `clipboard` — `op` is `get`, `set` or `clear`; `set` needs `text`. `get` returns the clipboard text, capped at 2,000 characters.

## Waiting for a condition

`wait` takes either `seconds` (a fixed pause) or `until`, not both. `until` is an object:

- `for` — `appear`, `disappear` or `change`.
- `ref`, or `kind` and/or `name` — the element to watch. `appear` and `disappear` need one of these; `change` without them watches the whole surface. `ref` and `kind`/`name` are never given together.
- `target` — the surface to watch; defaults like every other action.
- `timeout` — seconds to keep polling, default 5, at most 10.

`change` on a matcher fires when that element appears, disappears, or its value, name, frame, actions, focus or subtree changes; without a matcher it fires on any tree or geometry change. A met or timed-out wait returns the surface's current observation with refs (a timeout is a normal result, not a failure). Polling is every 150 ms and holds the action lock for the wait's duration. The screen has no accessibility tree, so a wait on `screen` supports only `change` without a matcher — it polls stills every 400 ms until the pixels change and returns the wait line without a tree.

## Batching

`batch` takes `actions`, an array of action objects, and optional `between_ms` (pause between steps, default 0, at most 5,000). A batch runs actuating actions and `wait` only — never `observe`, `screenshot`, `zoom`, `apps`, `windows`, `cursor` or a nested `batch`. It holds at most 20 actions, and its waits, holds, between-step pauses and slow steps (a launch, a menu path, a window transition) total at most 20 seconds. Steps run in order under one lock and stop at the first failure or unmet wait condition, naming the step; the call returns one post-action observation of the last surface addressed, plus a line for each step.

## Which surface

With no `target`, a call acts on the surface you last observed or captured, before that on the focused window of the frontmost application. A full `observe`, and a `screenshot` or `zoom`, that names a target makes that surface current (a `"screen"` capture leaves the screen current); a failed one leaves it as it was, and a narrow look or a change answer never moves it.

A `w` id names exactly one window: it follows that window and fails as `surface-gone` once it is gone, never falling back to another window of the same application. An `a` id is the application's focused window at the moment of the call; `"screen"` is the whole desktop. An `a` or `w` id keeps naming the same application or window for the whole session, across turns; only resetting the conversation or restarting the service ends it. A listing keeps the id of a surface it already named, and a new surface gets a new id. An id the tool no longer knows says so — list again.

An observation's header names its surface.

## Observations and refs

A full `observe` records a surface and mints refs; the post-action observation that follows an actuating call, the preflight refresh before a coordinate action and the refresh a stale-state refusal carries also replace the remembered look and the refs. Refs are one per-agent set: any observation that records a surface replaces them, even one of another surface, and the end of the turn expires them. A ref belongs to the surface it was observed on and is acted on only if it still matches the latest recorded observation — its kind, its name and its place on the surface.

A narrow look reads what the tool already holds rather than the surface: it says it covers part of the surface, and a surface with no remembered look has nothing to narrow. `changed` reports what appeared, disappeared, moved and changed, and how old the comparison is. Neither replaces that look or the refs built from it, and a change answer prints no refs.

A tree shows at most 120 characters of a value and 200 of a name or title, cut with an ellipsis and counted in the header.

In a `windows` listing, `[focused]` marks the focused window of the application in front — or, in a listing of one application, that application's own — and `#N` its place among the windows listed, where the platform can attribute one.

## Background input and escalation

An action on a `ref` first tries the accessibility layer — invoke/press, set value, or the element's context-menu action — without raising the target window or taking focus from the owner. When the accessibility layer cannot deliver it or refuses it, the action escalates to coordinate input at the element's current centre, which raises the target window; the answer says which route ran and why it escalated. A stale ref is never escalated: nothing is sent and the refusal refreshes the observation. `applied but unconfirmed` is not escalated either, because the first attempt may have landed.

## Input routing

`press` and `hold` go to the focused application; a `scroll` without `x`/`y` follows the system's wheel routing; `hover` moves the pointer without raising a window. A coordinate `click` is checked against the window under its point at the moment it is sent, where the platform can attribute that window. `launch`, `menu`, `window` and `clipboard` act on the application or system rather than a point.

## Results

Beyond the observation itself, an actuating call returns the addressed surface's resulting state: a diff with current refs against the remembered look when there was one, else a fresh bounded observation. Those refs are minted and current, so the next action can use them without a separate `observe`. A global action (`press`, `hold`, point-less `scroll`) best-effort observes the last surface or focused window without changing which surface is current; if the surface cannot be observed after an action the answer says so and falls back to the focused element and surface geometry. `minimize`, `close`, `clipboard` and `wait` return their answer without a post-action observation; `close` drops the window's id.

A stale-state refusal sends nothing. A ref refused as stale, or a coordinate action whose surface moved or whose target element changed under the point, returns `stale-element` with a refreshed observation and current refs; if the surface cannot be observed while its geometry shows it moved, the refusal says so and asks for a fresh `observe` instead of carrying one.

`applied but unconfirmed` means part of the input may have landed and the platform cannot say how much: check the target's state before acting again, so a repeated click is not a second click.
