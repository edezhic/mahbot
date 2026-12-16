One surface onto every named agent: the async worker, a worker's branch, a custom role (a continuous one included), a workspace's Manager, and another account's guest.

Actions:
- `dispatch` — start a conversation with the addressee, or continue the one it already has; the work is `message`, the folder `place`.
- `message` — put a note into an agent that already exists; it arrives at the agent's next step, in the folder that conversation already works in. A branch that is not running starts with the note as its first step.
- `research` — run a read-only research round; its findings arrive on their own. Ending a round is `stop`.
- `list` — every active agent and every dispatched job, with its latest action; a ticket's stage agents are listed too, and the board owns their life.
- `stop` — `agent` (a branch name or agent id) or `job_id`. It ends a branch, a research round or a dispatched job — those three and nothing else — cooperatively, at the next round boundary; a call in flight is never torn out from under it. Withdrawing is the job id's job: a report waiting when the record is named by `job_id` is withdrawn with it, while naming a branch by `agent` ends the branch and leaves a report it already queued to arrive. A stop that dropped one says so, and one that ended nothing and dropped nothing is refused rather than claimed. A ticket's stage agent, a workspace's Manager, an account's Assistant, a discovery pass, a cleanup pass, a verifier and a research orchestrator are refused, and the refusal says which it is. A guest stops only its own work.
- `result` — read a branch's or a job's state, and its answer once it is finished. It does not wait.

One addressee per `dispatch`, and one clause per addressee: `worker` — a fresh worker branch, named by `branch` or generated, its report returned as a `<worker-report>`; `worker_branch` — a worker conversation continued on `branch`; `manager` — a message to a managed workspace's Manager, named by `place`; `role` — starts the custom role `name`; `guest` — another account's own assistant, one-way, nothing comes back. A managed workspace is entered from outside its pipeline only through its Manager: a worker, a custom role or a role-addressed automation pointed at one is refused; a pipeline stage's own worker dispatch and profile-staffed roles run there normally.

Every dispatch returns before the work finishes: the answer arrives later in this conversation, and a continuous role takes its messages in order, one at a time. `for` names the agent this step's answer goes on to, so one call runs a whole chain and only the final answer comes back; a folder named on a step is where the chain's later steps work when they name none. `extract` asks for the answer as JSON matching a schema.

`research` with `depth` `quick` is one round; `deep` is a multi-round investigation that can take hours and whose scope is confirmed with the user first. `place` runs a quick round in another folder — never a managed workspace from outside its pipeline, whose work goes through its Manager; a deep round refuses `place`.

A branch that starts its own conversation is named by the caller or generated as two words joined by a hyphen; the acknowledgement reports the name.
