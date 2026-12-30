# agents — reference

## Arguments

- `message` — the work of a `send`, self-contained: the recipient sees this text and nothing of your conversation.
- `addressee` — required for a `send` that addresses a conversation, from the ones your schema offers: `assistant`, `branch`, `manager` or `role`.
- `branch` — (`branch`, `role`) the branch to start or continue, ASCII letters, digits, `_` and `-`, at most 32 characters. On a `branch` send it is generated as `branch-<id>` when omitted; on a `role` send it names that role's own branch.
- `name` — (`role`, `assistant`) the custom role of a `role` send (it must exist), or the account of an `assistant` send: omit it for your own account where `agents:send:own` is granted (with only `agents:send:admin`, omission addresses the admin assistant); a custom role's `assistant` send may omit it for its own account, or when the role is assigned to exactly one account.
- `workspace` — the folder the work runs in. A managed workspace is entered from outside its pipeline only through its Manager: a `manager` send requires it, while a `branch` or `role` send may name one only from a conversation already working inside it. A `quick` analysis accepts it; a `deep` analysis refuses it. Omit to use your own workspace.
- `analysis` — start an analysis run instead of addressing a conversation: `quick` (one round) or `deep` (multi-round). It refuses `addressee`, `branch` and `name`.
- `for` — (`send`, admin Assistant and command line only, not for `assistant`) the steps after this call: name the agent that continues the work and this step's answer goes straight on to it, so one call runs a whole chain and only the final answer comes back.
- `extract` — (`send`, admin Assistant and command line only, not for `assistant`) the JSON schema the answer must come back as: the supported subset, and what happens when the answer cannot be shaped, are stated under `extract` in this reference.
- `is_request` — whether the sender awaits an answer (default true).
- `agent` — (`stop`, `result`) the branch name or the custom role name.
- `job_id` — (`stop`, `result`) the message id a send's acknowledgement printed.

The command line and the tool both refuse an argument the chosen address does not take.

## What each addressee does

- `assistant` — an account's own assistant runs the message as that account, in its personal workspace. `name` names the account; omit it for your own account where that reach is granted (with only `agents:send:admin`, omission addresses the admin assistant). An account's assistant may address only what its grant allows: the admin assistant with `agents:send:admin` (`name: "admin"`), its own account with `agents:send:own`, and the custom roles assigned to it with `agents:send:role:<name>`. A custom role assigned to an account may address that account's assistant back. `for` and `extract` are refused for it.
- `branch` — a worker branch, named by `branch` or generated: one sub-agent with full read/search/edit/shell reach. The branch is kept, so it can be continued, noted and read by the name the acknowledgement reports.
- `manager` — a managed workspace's Manager, named by `workspace`. The Manager sees the message in its own conversation; users never see it.
- `role` — a custom role, named by `name`, optionally continued on its own `branch`.

## Sending

Every send returns before the work finishes: the message is one row addressed to the addressee, and the acknowledgement names the message id `agents result --job-id <id>` reads. A branch that is not running starts with the message as its first step. A paused workspace holds the message queued until it resumes. The answer goes to whoever asked: a note row into the asking conversation, or a chat message when the user asked directly.

A chain step without a spelled `branch` gets a generated name, and a repeat of the same call starts a new chain. A single `branch` send reports the branch name in its acknowledgement; a chain's acknowledgement names only the chain id and its message id.

## Analysis

`analysis: "quick"` is one round of two decorrelated analysts answering the question from different angles; their findings are consolidated by a synthesis pass into one answer with a summary, semantic grouping of restated facts, caveats, and independent verification of disputed groups. A focused question one batch can answer directly.

`analysis: "deep"` is a long multi-round investigation that can take hours: a planner splits the question into research sub-questions, analysts research them round by round while an orchestrator asks what else needs researching, and a synthesis pass delivers a source-cited answer with the unresolved questions listed. Because it can take hours, clarify the scope with the user and confirm it explicitly before dispatching.

`workspace` runs a `quick` round in another folder: an exact, case-sensitive managed workspace name, a `personal:<user>` key or an absolute path to a directory. A managed workspace, or anything inside one, is refused from outside its pipeline — its work goes through its board and Manager — so only a conversation working inside one may use it. The filesystem root and the product's data directory are refused. Omit it to run in your own workspace.

Every analysis call returns immediately without findings: the run is one `run` conversation whose top-level row carries the analysis mode, and the result goes to whoever asked: a note row into the asking conversation, or a chat message when the user asked directly. Dispatch early and keep working.

## `list`, `stop`, `result`

- `list` — every agent working right now that the holder may see, one line per live agent: its role, branch name, workspace, how long it has been working, latest activity and ticket, its newest running message row id and its conversation id. Queued work with no live agent and engine-driven `stage`/`run`/`chain` drivers are not listed.
- `stop` — `agent` (a branch or custom role name) or `job_id`. By name it stops the conversation's unfinished work — rows addressed to it and rows it sent (a one-off role run is stopped by id only); a caller stops only the rows it may see and stop, the admin assistant all of them. By `job_id` it withdraws that row if it is unfinished; a finished row cannot be stopped. Stopping sets `status = stopped` for good, and a new send works at once.
- `result` — `job_id` reads any message row by id (analysis and research runs included): its status, and its answer or failure reason once finished. `agent` reads the last finished row of a branch or custom role. An answer stays readable after completion; a row someone else's or nonexistent is one "not found".
