Every action and field of the `workspace` tool; `mahbot workspace reference` prints it.

In a terminal the operation word is the action with `_` written `-` (`set-diagnostics`), each field a
flag of the same name, `_` written `-`; `action` is no flag. A value starting with `@` names a file
(`./@name` for a literal one), but a path field is resolved where the command runs and takes no file
form; a boolean is a bare switch (`--maintenance`, `=false` for false); a list repeats.

Bracketed fields are the ones the action reads.

- `reference` — this text, whole: every action, every field, and what is inert where.
- `list` (`workspace`) — the managed workspaces, read live: name, status in parentheses together
  with `, paused`, `, maintenance on` and the reason it is waiting, then the project folder; the
  active one is marked, or the listing says none is. Without `workspace`, every managed workspace;
  with it, only the one named. Use it for any question about current state — the
  `<managed-workspaces>` block is a session-start snapshot and carries neither state.
- `show` (`workspace`) — one workspace: path, status, pipeline, maintenance, active, commands.
  The `- pipeline:` line is `running`, `paused`, `waiting for its profile to be confirmed`,
  `nothing to claim` while its first discovery has not run or has failed, or `<agent> is editing the
  folder, so the stages that edit the folder wait` while another agent holds it — the hold covers the
  development claim, sanitation and every stage whose staffed role can change the tree, while
  analysis and verification read the folder unless a role that edits staffs verification.
  A confirmed profile this build cannot read never stops the workspace: the line says it runs on the
  default, and the line under it names what cannot be read. A workspace being re-analysed is
  `running`: reading never holds the pipeline out.
- `add` (`name`, `path`) — add a project directory and make it active; it starts pending, and its
  pipeline does not run until its profile is confirmed. Its first discovery pass begins by itself
  once the model provider is configured. Managed workspaces are for software projects only —
  documents, notes and research files go in the personal workspace. The name is up to 40 ASCII
  letters and underscores, starting with a letter; `path` must be an existing directory (absolute,
  relative or `~`, resolved where the call runs).
- `delete` (`workspace`) — remove a workspace, its jobs and its research runs; the folder and the
  tickets stay on disk.
- `pause` / `resume` (`workspace`) — freeze or unfreeze a pipeline: no stage advances, and every
  round on a ticket stops at its next round boundary — the analysis and verification stages
  included, whether or not it edits the tree; a resume lets work in flight continue from where it
  stopped, answers the messages the freeze kept, and re-drives the rounds a freeze actually
  stopped — one still running is left to finish. Reading outside a ticket is outside the freeze: a
  discovery pass and a research run's analysts run on, and an analysis round a frozen stage already
  dispatched finishes too — its result is delivered when the workspace resumes, so a pause never
  refuses a re-analysis. A pause is written for any status — a workspace whose first discovery has
  not run is held out of the pipeline by its `pending` status until it has. With no `workspace`, all
  of them, and the answer reports workspace by workspace: paused, resumed, or already in that state.
  That is a fleet-wide write — use it only when the owner asked for all of them, and then pass
  nothing else.
- `maintenance` (`workspace`, `maintenance`) — turn the background maintainer on or off.
- `rediscover` (`workspace`) — re-analyse a project: its per-role contexts are cleared and discovery
  starts again; the answer says so. Nothing refuses it: reading is outside both the freeze and the
  folder's single-writer hold, so a paused workspace and one another agent is editing are both
  re-analysed, and a re-analysis never lifts a pause.
- `rediscover_diagnostics` (`workspace`) — re-detect only the project's commands: the stored ones
  are cleared while they are; status, pause and per-role contexts are untouched. Nothing refuses it
  either, for the same reason: it reads the folder, so neither a pause nor another editor stops it.
- `set_diagnostics` (`workspace`, `format`, `format_check`, `lint`, `lint_fix`, `type_check`,
  `build`, `unit_test`) — write the project's commands by hand: omit a field to keep it, pass an
  empty string to clear it, and name at least one.
- `profile` (`workspace`) — read a workspace's profile: who staffs development, the reviewer and
  the tester, the criteria the reviewer and tester judge by, and the project's checks. Each list is
  printed whole, or — when one is too long for a single answer — its line says it is omitted and
  that the desktop window's Settings → Workspaces → profile shows it whole; a list is never cut
  short. The owner's list, the shipped list a slot running its shipped role falls back to, and the
  note that a custom-staffed slot judges by its own instructions all read this way, so what a reset
  returns is readable before it is made.
  A workspace added after the profile shipped waits until its profile is confirmed — its pipeline
  does not run, and it says so; a workspace that predates it is confirmed automatically. For an
  unconfirmed workspace it shows what confirmation puts in force. Reading is lenient: a removed
  setting, or a custom role deleted since, reads as the shipped default and the rest survives; a
  confirmed profile this build cannot read never stops the workspace — it is reported and the
  default runs.
- `confirm_profile` (`workspace`) — accept the workspace's profile as it stands. It copies no value:
  a slot the owner did not staff keeps following the default, so a later change to the default
  reaches it. Confirmation takes effect from the next stage round; a round already running finishes
  on the settings it started with.
- `set_profile` (`workspace`, `stage`, `role`, `criteria`) — change part of the profile; a field the
  call does not name is untouched. `stage` names the slot: `in_development`, `reviewer` or `tester`,
  and is required whenever `role` or `criteria` is given; any other stage is refused, and the
  refusal names the three that can be staffed. `role` is `builtin` for the shipped role, `none` to
  drop the reviewer (the only slot that may be dropped), or one of your custom roles by name — the
  slot then runs that role's own instructions and tools, and a name that does not exist is refused.
  `criteria` is what the reviewer or tester judges by: it replaces the shipped list, empty text
  restores it, it is refused for any other slot, and it may occupy at most 20480 bytes of the text
  as written, trimmed (a longer text is refused, never truncated). A slot staffed by a custom role
  that is later deleted runs the shipped role, and recreating a role under the same name re-attaches
  it.
- `reset_profile` (`workspace`) — return every profile field to the shipped default, keeping the
  confirmation.
- `use` (`workspace`) — make a workspace the active project.
- `board` (`workspace`, `phase`) — the tickets of the addressed workspaces, one line each: who
  filed it, its phase, its id and its title. Without `workspace`, every managed workspace's tickets
  come back together, each id carrying its project. Every non-archived ticket is listed, finished
  ones included; `phase` is one exact snake_case phase word (`in_development`, `done`, …) and
  narrows a long listing; `archived` is refused, and archived tickets are never listed — archiving
  is a one-way visibility switch. A listing that is too long is cut short and says it is partial.
- `ticket` (`ticket_id`, `full`) — one ticket by its full id, with the fields the project's manager
  sees: title, description, phase, filer, project, created and updated times, priority, the
  supersedes / superseded-by / prerequisites / archived markers, and the whole comment thread. A
  ticket is shortened by default — description cut at 500 characters, the three newest comments in
  full and older ones at 200 — and `full: true` is it whole and unclipped; the heaviest tickets
  carry hundreds of kilobytes of comments. An archived ticket is still readable here by its id.
- `comment` (`ticket_id`, `content`) — leave a clarification note on a ticket by its full id, as
  `assistant`: an ordinary comment in that ticket's thread. One left while an agent works on the
  ticket reaches it at the start of its next round without interrupting it; otherwise it waits in
  the thread until the ticket is next worked on. It never advances, blocks, cancels or unblocks a
  ticket, never changes a phase or a prerequisite, and cannot be edited or removed afterwards — so
  leave one only when the owner asks.

`workspace` names the managed workspace an action covers, spelled exactly as `list` does. Omit it
for `list` and `board` (every one) and for `pause` / `resume` (a fleet-wide freeze); `reference`,
`add`, `ticket` and `comment` do not read it. `ticket_id` is the full `<workspace>-<number>` id,
never a bare number.

`list`, `show`, `board` and `ticket` change nothing and work for any managed workspace, ready or
not, frozen or not. These are administrative actions you carry out yourself — never forward them to
a Manager, and never claim an outcome the call did not report. Close with the outcome in the reply
that ends your turn, naming the workspace — and, for a change you carried out, its resulting state.
