# custom — reference

## Arguments

- `tool` — the name of one custom tool listed in the `<custom-tools>` block.
- `args` — a JSON object of that tool's arguments, keyed by the parameter names the block declares: `{"city": "Minsk", "days": 3}` for a tool declaring `city` and `days`.

## What reaches the script

Declared arguments arrive under the names you used, unchanged — an integral number is normalized (`days: 3.0` arrives as `3`), and an optional argument passed as `null` counts as omitted. Types are the declared ones: string, integer, boolean, or a list of strings. A required argument that is missing, or one of the wrong type, is refused before the script runs.

A key the block does not declare is ignored, not refused: the run still happens and the note `[ignored arguments: …]` is appended to its output or failure. A call refused before the tool is resolved (an unknown tool, no usable definition, no grant) carries no such note.

The script runs with the managed runtime, from your workspace root, never through a shell — nothing in the call can be read as shell syntax. It sees the arguments as one JSON argument: the declared parameters are exactly what arrives in it, and the caller's identity arrives beside it, in environment variables, never inside it.

## Who called

Beside its arguments, every script receives its caller's identity in three environment variables. Each is an independent fact about the turn that made the call, and each is empty when the turn does not have that fact — nothing is filled in from a default:

- `MAHBOT_CALLER_ACCOUNT` — the account acting: the owner's name, or a guest's. It is the literal text `the command line` when the turn started from a shell (a message handed over by `mahbot agents dispatch`), even though that turn acts with the owner's authority — the origin and the account are different facts, and the script gets the true one.
- `MAHBOT_CALLER_ROLE` — the role the turn runs as: `assistant`, or a custom role's own name. Empty for an automation's script, which is not an agent turn.
- `MAHBOT_CALLER_AGENT_ID` — the id of the agent executing the turn. Empty for an automation's script.

So the owner's Assistant reports the owner; a guest's Assistant reports that guest, never the owner; a custom role launched by the owner reports the owner, its own name and its agent id; a custom role staffing a pipeline stage reports an empty account, its own name and its agent id; an automation's script reports the account that owns the automation and nothing else.

The product sets these from the turn that is actually running: nothing in the call can supply or override them, and they never appear among the declared arguments. The identity is not a secret — a script may log it — but it is not an authorization input either: it describes the caller, it grants nothing.

Account names are arbitrary text, non-ASCII included; a role value is narrower — `assistant`, or a custom role's own name: ASCII letters, digits, `_` and `-`, starting with a letter.

## Refusals

- The tool does not exist, or its definition cannot be read (a malformed header is never repaired).
- It is not yours to call — availability is per account or per role, and the `<custom-tools>` block
  lists exactly what you hold.
- A required argument is missing, or a value is of the wrong type.

## Failures

Beyond the refusals, a call fails only when the run cannot complete: the script did not finish in time, ran out of memory, or could not start. A background process it leaves holding its output does not fail the run — the run's own exit status decides.

## Result

The script's own output, with the exit status when it is not clean. Output that outgrows the inline budget is kept whole in your `generated/` folder, where your `read` can open it, and deleted when the run ends.
