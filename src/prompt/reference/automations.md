# automations — reference

One tool, three actions: `add`, `list` and `remove`. Only `action` is required; each action validates the arguments it takes and refuses a missing one with its own reason.

## add

### Arguments

- `text` — the automation's own text, stored with it and delivered when it fires. On a role-addressed automation it is the role's launch message, so it must not be empty.
- `fire_at` — the one-shot fire time: RFC3339/ISO-8601, UTC, in the future. Convert the user's local time to UTC; a time already past is refused.
- `interval_seconds` — the periodic interval in seconds: at least 5, at most about 292 years. The first fire is one interval from now.
- `daily_time` — the daily local time of day: strict 24-hour `HH:MM` in the host's local timezone, e.g. `09:00`. Pass the user's local time as written and never convert it to UTC; an invalid time is refused.
- `trigger` — an optional check, `{"tool": …, "args": …}`: `tool` names one usable custom tool from your shared folder **or** one of the built-in tools your own tool list holds, and `args` holds the arguments a normal call of that tool would take, keyed by the parameter names it declares. A trigger names one tool, never a chain, and the whole stored trigger — the name plus its arguments as JSON — is limited to 2000 characters. *The trigger* below says which tools can be one and what is refused when the automation is armed.
- `role` — address the automation to a custom role instead of yourself, by the role's name. Only the administrator may do this, and the role must exist.
- `identifier` — that role's branch, created on first use; omit for the role's default behaviour. Only with `role`.
- `workspace` — the folder the role works in: a folder path or `personal:<user>`; omit for your personal folder. A managed workspace is entered from outside its pipeline only through its Manager, so a role-addressed automation aimed at one is refused when armed and again when fired if it then points at one. Only with `role`.

`identifier` and `workspace` without `role` are refused: they are companions of `role`, never a target of their own.

### The schedule

Pass exactly one of `fire_at`, `interval_seconds` and `daily_time` — none, or more than one, is refused. A one-shot fires once and is then gone; a periodic automation fires every interval until removed; a daily automation fires once a day at its chosen local time. A daily schedule follows the host's current local timezone: after a timezone change the next firing is at the chosen local time in the new timezone, and DST transitions neither drift nor double-fire — a nonexistent slot fires at the first valid instant after the gap, and an ambiguous slot fires once at its first occurrence. An owner may hold 50 active automations at a time; arming one more is refused, so remove an obsolete one with the `remove` action first.

A firing that comes due while the product is not running is delivered when it next runs, marked `MISSED` and naming the moment it was due for. A missed daily firing is delivered once late and its schedule advances to the next future occurrence — missed days are not replayed.

### The trigger

A triggered automation runs its check at fire time instead of only delivering `text`:

- What can be a check: a usable script from your shared folder, or a built-in tool your own set holds that does its work on its own and reports back. A tool that acts on the conversation that armed it — `automations` itself, a dispatch, starting a research round — cannot be one, and neither can a tool this machine cannot serve right now, or a script whose header is unusable: a broken script is never answered by the built-in of the same name.
- The arguments are checked against the tool's own schema when the automation is armed: a field it does not declare, a required one left out, or a value of the wrong type is refused then rather than stored.
- The check runs under the grants of whoever armed it — yours, or the custom role's own — and is re-checked at fire time, so a grant withdrawn in between refuses the check instead of running it.
- Any output from the check wakes you with that output; a check that prints nothing delivers nothing and the automation stays armed.
- A check that does not finish in time, is stopped by the machine rather than by its own verdict (the time limit, the memory watchdog, a process that would not start), or fails before it can report (a built-in tool whose own call failed, a managed runtime still being installed, a daemon that is down, a store that could not be read) delivers nothing, stays pending and is retried after about a minute. After three such attempts you are told once that it is not producing a result, and it keeps retrying; a report that finally arrives after such retries is marked late and names the time it was due for.
- A verdict about the check itself wakes you with the reason and removes the automation: a non-zero exit of its own program, a tool no longer available or usable, or arguments it no longer accepts.

The check runs as you, in your personal workspace: a custom tool with the same grants your own `custom` calls have, and a built-in only while your own set still holds it — a tool it no longer holds is refused, not run.

### Role-addressed automations

`role` wakes a custom role's launch with `text` as its launch message, and the role's result comes back to you. Such an automation cannot carry a `trigger` — the text is the whole message — and only the administrator may arm one.

An automation aimed at a managed workspace from outside its pipeline is refused when armed, and again at fire time if it comes to point at one — it is not deleted: a periodic one stays armed for its next period, while a one-shot is marked fired.

### Result

The answer names the schedule and its next fire time in local and UTC terms — a daily automation says it is scheduled daily at its local time — repeats the stored text, and adds the trigger or the role target when there is one. It carries no id: read it from the `list` action, which is also where the trigger and the target are shown.

## list

Takes no arguments beyond `action`. The listing is read in full — it is never truncated — and covers the active automations of the owner whose conversation asked.

### Each line

`- <id>, <schedule>, <text>, next fire: <local time> (<utc> UTC)` — `<schedule>` is `one-shot`, `periodic (every <seconds> seconds)` or `daily at <HH:MM> local`. The text is shown on one line: line breaks and repeated whitespace collapse to single spaces. Two things append after the fire time:

- `, trigger: <tool> <args>` for an automation that carries a stored check.
- `, addressed to custom role "<role>"` for one that wakes a role, with `(branch "<identifier>")` and the folder when they were recorded.

Lines are ordered by next fire time, soonest first. The id is the one the `remove` action takes.

### Empty

`(no active automations)` — an automation that already fired one-shot is no longer active and does not appear.

## remove

### Arguments

- `id` — the automation to stop, exactly as the `list` action prints it.

### What it does

Only an active automation of your own can be removed: one that already fired, or was already removed, is not found, and the answer says `No active automation with that id.` rather than failing. A removal is final — the automation never fires again, and its text, trigger and role target go with it.

### Result

`Removed automation <id> (was set for <local time> (<utc> UTC)).` — naming the moment it had been set for, so you can tell the user which one went.
