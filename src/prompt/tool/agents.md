One surface onto every named agent: the async worker, a worker's branch, a custom role, a workspace's Manager, and another account's assistant. Every message and every piece of work is one record; a send returns its message id at once.

Actions:
- `send` — hand one message to one addressee (`assistant`, `branch`, `manager` or `role`), start an analysis run with `analysis` (`quick` or `deep`), or start a chain with `for`. The work is `message`, the folder `workspace`. A branch that is not running starts with the message as its first step; a paused workspace holds the message until it resumes.
- `list` — every agent working right now (live work in progress, not queued work), one line per agent, with how long it has been working, its latest activity, workspace and ticket.
- `stop` — end unfinished work by `agent` (a branch or custom role name) or by `job_id` (the message id). Stopping is durable: the row becomes `stopped` and a new send works at once. A finished message cannot be stopped; a board row is nobody's; a user's message is the admin assistant's alone.
- `result` — read a message's state and answer by `job_id` (any work, analysis and research included), or the last finished answer of a branch or custom role by `agent`. It never waits.

One addressee per `send`, and only the arguments that address takes: `assistant` takes `name` (an account's own assistant; omit for your own); `branch` takes `branch` (omit for a generated name); `manager` takes `workspace` (the managed workspace); `role` takes `name` (the custom role) and optionally its own `branch`. Every send takes `workspace` to run elsewhere and `is_request` (default true). A managed workspace is entered from outside its pipeline only through its Manager: a conversation working inside one may address work there, and a custom role may address its Manager only with the `agents:send:manager` grant.

`analysis` starts a run instead of addressing a conversation: `quick` answers the question directly in one round from two analysts' findings consolidated by a synthesis pass, `deep` is a multi-round investigation that can take hours and whose scope is confirmed with the user first. `deep` refuses `workspace`; `analysis` refuses `addressee`, `branch` and `name`.

`for` names where this step's answer goes next, so one call runs a whole chain and only the final answer comes back; a chain is at most ten steps. `extract` asks for the answer as JSON matching a schema. Both belong to the admin Assistant and the command line alone, and neither is accepted for the `assistant` address.

A branch that starts its own conversation is named by the caller or generated as `branch-<id>`; the acknowledgement reports the name and the message id.
