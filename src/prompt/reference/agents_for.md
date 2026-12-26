## `for` — the steps after this call

`for` holds only the steps that come after this call: the call itself is step one of the chain, so the step you name in `for` is step two. A chain is at most ten steps, so `for` cannot go more than nine steps deep.

## Where a step works

`workspace` on a step is that step's own folder, and a step that names none works in the chain's own workspace — this call included, so naming a folder on the call, or on any step, moves the whole rest of the chain there. This is what `workspace`'s "omit to run in your own workspace" means inside a chain.

A folder is handed on in the form the next step takes — a role gets the workspace it is, a worker the directory — so a step is never refused over how an earlier step spelled it. The folder rules themselves do not change, so a worker step that would inherit a folder it cannot work in at all — a managed workspace above all — is refused before anything runs: the refusal names the step and the folder it would inherit, and the way out is to name on that step a folder it can work in, or not to chain it. A custom-role step given a managed workspace is refused at send time instead.

## Branches

A branch is a conversation with a name. `branch` names it explicitly; when it is omitted the tool generates a fresh name and reports it back. An explicit name already held by a branch or a custom role's branch is refused; a generated one is retried until it is free. A chain step addresses a branch by its name, so a branch step always names one; a role step may name its own `branch`. The name is visible in the sessions list and the running-agents view.
