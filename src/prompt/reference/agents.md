# agents — reference

## Arguments

- `message` — the work of a `dispatch`, the note of a `message`, the question of a `research`. It is self-contained: the addressee sees this text and nothing of your conversation.
- `addressee` — required for `dispatch`, exactly one per call, from the ones your schema offers: `worker`, `worker_branch`, `manager`, `role` or `guest`.
- `place` — the folder the work runs in, where your schema accepts it; a holder that does not accept it runs the work in your own workspace. For `worker` and `worker_branch`: a directory outside the managed workspaces (a managed workspace, anything inside one, the filesystem root and the product's data directory are refused; a pipeline stage's own worker dispatch may use its own managed workspace); omit to run in your own workspace. For `manager`: required, the managed workspace to message by its exact name or its own folder. For `role`: a directory path or `personal:<user>` — a managed workspace is entered only through its Manager, and a pipeline stage's own profile-staffed role runs in its own managed workspace. For `research`: a directory or managed workspace name on a quick round only — a managed workspace from outside its pipeline is refused, while a pipeline stage's own quick round may use its own; a deep round refuses `place`, a custom role granted deep research included.
- `branch` — (`worker`, `worker_branch`) the conversation to start or continue, ASCII letters, digits, `_` and `-`, at most 32 characters; when omitted, one is generated as two words joined by a hyphen and the acknowledgement reports it. Created on first use; naming it again restores its history, and a later call may point it at another folder. For `role`: a branch of the role to continue, its history restored; omit for the role's own behaviour.
- `name` — required for `role` (the name of an existing custom role) and for `guest` (the guest's account name, exactly as it is written — no case or composition folding; your own account is refused).
- `for` — (`dispatch`, where your schema offers it) the steps after this call: name the agent that continues the work and this step's answer goes straight on to it, so one call runs a whole chain and only the final answer comes back. A step that names no `place` works in the folder the nearest earlier step named.
- `extract` — (`dispatch`, where your schema offers it) the JSON schema the answer must come back as: the supported subset, and what happens when the answer cannot be shaped, are stated under `extract` in this reference.
- `agent` — (`message`, `stop`, `result`) the branch name or the agent id, as `list` shows it.
- `job_id` — (`stop`, `result`) the id a dispatch's acknowledgement printed.
- `depth` — (`research`, where your schema offers both) `quick` or `deep`.

The command line refuses an argument the chosen address does not take; a tool call ignores it, so pass an argument only to the address that takes it.

## What each addressee does

- `worker` — a fresh worker branch, named by `branch` or generated: one sub-agent with full read/search/edit/shell reach, whose report comes back as a `<worker-report>` naming the folder it worked in. The branch is kept like any other, so it can be continued, noted and read by the name the acknowledgement reports.
- `worker_branch` — a worker conversation continued on `branch`, run as a normal worker; naming it again restores its history. Its report returns to the conversation that asked, as a `<worker-report>`.
- `manager` — an internal message to the Manager of one managed workspace. The Manager sees it wrapped in an `<assistant-message from="<user>">` envelope naming the caller's user; users never see it. Its answer arrives as a `<manager-message>` naming its workspace.
- `role` — starts an administrator-defined custom role. Its answer arrives as a `<custom-role-message>` naming the role, its branch when it has one, and the folder it ran in.
- `guest` — another account's own assistant runs the message as that account, in its personal workspace. The recipient sees an `<owner-assistant-message from="...">` envelope whose `from` names the sender — `the owner's assistant` or `the mahbot command line`. Nothing — no answer, no notice, no failure — comes back.

## Dispatch

Every dispatch is asynchronous: the call returns before the work finishes and the answer is injected into the running session at the next round boundary, before the next model call, if the turn is still running; a result arriving after the turn has ended starts a new turn. The Engineer dispatches workers the same way and may have several working at once, continuing when their reports arrive; a ticket's stage and the Maintainer keep their turn open across that wait.

A message to a continuous role is drained into its running turn at the next round boundary, with every pending message drained together in arrival order; a message arriving while no turn runs starts the next turn. A one-off dispatch starts a fresh agent right away and runs in parallel. The command line's handover is written down before the caller is answered.

## The job id

A dispatch's acknowledgement names where the work went — the branch a worker started or continued, the Manager's workspace, the custom role's branch — and the job id. The command line's `mahbot agents dispatch` prints that id, and `--deliver` is its own flag: a result is delivered by default, `--deliver=false` suppresses it, and the answer is then readable only by the job id.

A record is kept for 24 hours — the state the work reached and the answer it produced — and `mahbot agents result --job-id <id>` reads it through the running product; with the product stopped the command says so and reports failure. An id printed for a run of several steps names the run rather than one step of it, so reading it reports the most recent run. The one-way `guest` address prints no id, because nothing will answer it.

## Chains

`for` holds only the steps after this call: the call itself is step one, so the step named in `for` is step two, and a chain is at most ten steps. A step that names no `place` works in the folder the nearest earlier step named — this call included, so naming a folder on the call, or on any step, moves the whole rest of the chain there. A folder is handed on in the form the next step takes — a role gets the workspace it is, a worker the directory — so a step is never refused over how an earlier step spelled it. A worker step that would inherit a folder it cannot work in at all — a managed workspace above all — is refused before anything runs: the refusal names the step and the folder it would inherit. A custom-role step given a managed workspace is refused at dispatch time instead.

A chain keeps one branch name per step, derived from the chain and the step, so re-issuing the same chain continues the same branches — unless they have been swept, in which case the chain starts fresh. A name the caller spells instead is reported back in the acknowledgement.

## Research

`depth` `quick` is one round of two decorrelated analysts: each reports structured, claim-level findings, the results are merged with agreement brackets, and contradictory claims get a fresh-analyst verification pass appended as a `## Verification` section. A focused question one batch can answer directly.

`depth` `deep` is a long multi-round investigation that can take hours: it decomposes the question into sub-questions, runs rounds of fresh analysts over the remaining gaps, and delivers a compact, source-cited answer with the unresolved questions named, plus a detail file holding the full findings. Because it can take hours, clarify the scope with the user and confirm it explicitly before dispatching.

`place` runs a quick round in another folder: an exact, case-sensitive managed workspace name or an absolute path to a directory. `quick` honours it; a `deep` round refuses `place` outright, a custom role granted deep research included. A managed workspace, or anything inside one, is refused from outside its pipeline — its work goes through its board and Manager — so only a pipeline stage's own quick round may use its own managed workspace. The filesystem root and the product's data directory are refused. Omit it to run in your own workspace.

Every call returns immediately without findings. The result is injected into your running session at your next round boundary, before your next model call — no new turn is needed — wrapped in an `<analyze-tool-result>` envelope whose body starts with a `Job: <id>` line matching the dispatch acknowledgement. Dispatch early and keep working: the answer costs no waiting — a result arriving before your turn ends is injected at your next round boundary, and one arriving after it ends starts a new turn. A ticket stage and the maintainer keep their turn open and hold their own answer until every round they started has arrived.

## `message`, `list`, `stop`, `result`

- `message` — `message` is the note, `agent` the branch name or agent id. The note joins a running turn at its next round boundary, before its next model call, if that turn can absorb messages, and otherwise starts a new turn after the current one ends, in order, once; the same note twice is delivered twice. A branch that is not running starts with the note as its first step, in the folder it already works in — a note never moves a conversation.
- `list` — every active agent and dispatched job with its latest action. A live agent's is what it is doing now, from its live session — its activity label or the newest tool step of its current turn, with the time since that was updated — and a job with a live agent shows the same live state; a job without one keeps its latest recorded call. A ticket's stage agents appear too; their life belongs to the board.
- `stop` — `agent` (a branch name or agent id) or `job_id`. It reaches exactly three things: a named branch, a research round and a dispatched job. The work ends at its next round boundary; a call in flight is never torn out from under it. Withdrawing is the job id's job: a report waiting when the record is named by `job_id` is withdrawn with it — a dispatched job, a quick or deep round, a chain and a round whose row has moved on to a cleanup pass under the same id are all named that way. Naming a branch by `agent` ends the branch and leaves a report it already queued to arrive, whichever way it was dispatched. A stop that dropped one says so, while a stop that ended nothing and dropped nothing is refused rather than claimed. Everything else is refused, and the refusal says which it is: a ticket's stage agent, a workspace's Manager, an account's Assistant, a discovery pass, a cleanup pass, a verifier and a research orchestrator. A guest stops only its own work.
- `result` — `agent` or `job_id`. Reads the state and, once finished, the answer. It does not wait; a research round's findings arrive on their own, and `result` does not read them.

## Refusals

- A paused workspace: ticket rounds and launches are held until it is resumed. A discovery pass and a research run's analysts keep running in it, and a round the frozen stage already dispatched finishes — its result is held for the resume.
- A managed workspace entered from outside its pipeline: a worker, a custom role, a research round or a role-addressed automation pointed at one is refused, with its Manager named as the route. A workspace's own pipeline — its Manager, its profile-staffed roles, a stage's own worker dispatch and a quick research round in it — runs there normally.
- A `place` on a deep research round: refused outright, a custom role granted deep research included.
- An address your schema does not offer, and an address's own missing argument.
- A `role` name no custom role answers to, and a `guest` name that is not an existing account (or is your own).
- A `branch` that is not ASCII letters, digits, `_` and `-`, or is longer than 32 characters.
