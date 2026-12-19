Observe and act on the local GUI through the OS accessibility channel: `observe`, `screenshot`, `zoom`, `apps`, `windows`, `click`, `type`, `press`, `scroll`, `drag`, `cursor`, `wait`. One action per call.

Use `apps` then `windows` to pick a target, `observe` to read it and get element refs, then act by `ref` where the tree exposes the control or by `x`/`y` where it does not. Use `screenshot` or `zoom` where the tree cannot show what you need; a full `observe` with `screenshot: true` returns the tree and an image of the same surface in one call, and `mark: true` also draws the interactive elements' refs onto that image.

A large tree comes back as a compact list of interactive elements with their refs — narrow it with `observe` and `ref`, `depth` or `kind` instead of expecting the whole tree. Every successful actuating action returns the surface's resulting state — a diff with fresh refs when it was observed before, else a fresh bounded observation — so you can act on what it shows without a separate `observe`. If an action's ref or coordinate state is stale, nothing is sent and the refusal carries a refreshed observation with current refs when the surface can be re-observed.

The platform backend decides what is available: a refused still or synthetic input fails before anything is sent, and a minimized window is refused for `observe`, a still and coordinate input — restore it first.

A call returns an observation — the tree with refs, the image, the applications or windows — or, for an action, what it delivered and the resulting state of the surface it addressed.
