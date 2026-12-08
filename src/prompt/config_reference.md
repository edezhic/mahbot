Every action and field of the `mahbot_config` and `workspace` tools; `mahbot config reference` and
`mahbot workspace reference` print it.

In a terminal the operation word is the action with `_` written `-` (`setup-telegram-bot`), each
field a flag of the same name, `_` written `-`; `action` is no flag. A value starting with `@` names
a file (`./@name` for a literal one), but a path field is resolved where the command runs and takes
no file form; a boolean is a bare switch (`--maintenance`, `=false` for false); a list repeats.

`get` reads one setting whole, `list` summarises every one — a long value is clipped — and `set`
changes one. Values are effective — defaults resolved, never a stored row — and a change takes
effect at once. A credential is never read back in full: `get` gives a hint, `list` omits it. A
value too long for one read-back is refused. An unlisted name or field is refused, naming this
reference; an unlisted terminal flag, by the command itself.

## mahbot_config

Bracketed fields are the ones the action reads.

- `reference` — this text, whole.
- `about` — the product's own README, whole: what this system is, what it does and how it is set
  up. Static text, so it needs no running instance.
- `get` (`setting`) — one setting's effective value, whole.
- `list` — every setting summarised, credentials left out, `provider_order` for the two slot models
  only.
- `set` (`setting`, `value`) — change one setting, answering what it did. The provider's credential
  and endpoint go through `setup`: the answer is the value, then its report; neither is cleared here,
  and the endpoint's own key is refused alone, naming `setup`.
- `setup` (`provider_key`, `provider_endpoint`, `provider_endpoint_key`, `clear_provider_endpoint`,
  `telegram_token`, `owner`, `unbind_owner`) — the model provider (an OpenRouter key, or a custom
  endpoint and its optional key), the bot token and the owner, changing only what it names; a
  configured provider also finishes onboarding. The key is checked live; a rejected one is a warning
  on a saved key. `clear_provider_endpoint` goes back to OpenRouter's own, dropping its key row,
  leftover ones included.
- `setup_telegram_bot` (`token`) — save the bot token; checked live, and the listener reloads.
- `bind_telegram` (`handle`, `user`) / `unbind_telegram` (`user`) — bind a Telegram account (the
  owner's own, or a guest named by `user`) or remove its binding. A numeric handle is an address at
  once; a nickname gains one when its owner writes. One binding per account: a second is refused, so
  `unbind_telegram` frees one first.
- `add_user` (`name`, `telegram`) — create a guest account and, when `telegram` is given, bind it;
  without one it has no way in yet. The name is the account's folder too; names are caseless
  (`ALICE` collides with `Alice`), the owner's name is reserved, and an account already bound is
  refused.
- `delete_user` (`user`) — remove an account and its bindings; its sessions, chat history and folder
  stay on disk, and the answer names them. The owner cannot be deleted.
- `list_users` — every account with its Telegram binding.
- `setup_web_search` (`provider`, `key`) — register `deepseek` or `exa` with its key; both are
  required.
- `grant_tool` / `revoke_tool` (`user`, `tool`) — grant or revoke one tool for one account;
  idempotent. `tool` is `analyze`, `image_gen`, `video_gen`, or a script in the owner's `shared`
  folder; any other built-in tool's name is refused, and a kind (`analyze:quick`) is not accepted
  for the three.
- `list_grants` (`user`) — the recorded grants: `user` for one account, omitted for every account
  with any.
- `create_custom_role` / `update_custom_role` / `list_custom_roles` / `delete_custom_role`
  (`name`, `tools`, `behavior`, `prompt`) — the owner's own agents. `create_custom_role` needs
  `prompt`, `update_custom_role` one of `prompt`, `tools`, `behavior`; a name is up to 32 letters,
  digits, `_` and `-`, starting with a letter, and must not shadow an agent-id namespace (`role`,
  `ticket`, `maintainer`, `discovery`, …). A `tools` entry is a catalogue tool name, optionally
  `name:kind1,kind2` for one with kinds, or `custom:<script>` for one script in the owner's `shared`
  folder — one entry per script, so several scripts sit in the same list. A role holds the `custom`
  dispatcher exactly when its list names at least one script, and the plain `custom` entry means
  nothing; an empty array clears the list.

`user` names the account an action acts on: `bind_telegram` defaults to the owner and `list_grants`
to every account; the other four require it.

The profile's four actions — `profile`, `confirm_profile`, `set_profile`, `reset_profile` — are
here too, with the same fields as `workspace`'s: a workspace's profile is read, confirmed and
edited through the configuration tool as well.

## settings for get / set

- `provider_key` — the OpenRouter key. Secret; written by `setup`, which checks it live. Cannot be
  cleared.
- `provider_endpoint` — the chat endpoint; OpenRouter's own unless `setup` set a custom one, which
  `get` reports as the value in use. `setup` probes it and warns when it does not answer;
  `clear_provider_endpoint` settles it back. A custom endpoint is capped at 640 bytes. Pointing it
  at the OpenCode gateway (`opencode.ai`) is supported: requests to it carry the `x-opencode-session`
  header it requires and the product's own `User-Agent`.
- `provider_endpoint_key` — the custom endpoint's own key. Secret; written by `setup` with the
  endpoint (alone it names nothing, so `set` refuses it and names `setup`), and dropped when the
  endpoint settles back.
- `manager_model`, `worker_model` — the model slot for the manager-side roles and for workers; empty
  means the built-in default, which `get` reports.
- `image_gen_models`, `video_models` — catalogues of model names, newline- or comma-separated, at
  most 32, each name at most 128 characters; empty means the default model, which `get` reports. An
  image model the catalogue lacks or lists as text-only is refused (an unreachable catalogue passes
  silently); video models are taken as given.
- `provider_order:<model>` — that model's provider priority, comma-separated; empty means the
  product's own order. Inert for chat under a custom chat endpoint (a media model's order keeps
  applying — media always talks to OpenRouter), and `get` says so.
- `web_search_provider` — `deepseek`, `exa`, `auto` (or `automatic`), or empty for automatic. `get`
  names the backends text and picture search really use, and says when there is no search tool.
- `deepseek_key`, `exa_key` — the search backends' keys. Secrets.
- `telegram_bot_token` — Secret; checked live, and the listener hot-reloads.
- `telegram_local_server` — `local` or `cloud`: where the bot is served. `local` starts a switch and
  answers at once; it needs a bot token and the two credentials below. `get` reports the side served
  and whether a switch is in flight or blocked.
- `telegram_api_id`, `telegram_api_hash` — the local server's credentials; the hash is a secret.
  Each is shape-checked as the window's dialog does. Set the pair before switching.
- `voice_enabled` — wake-word voice input; off unless turned on. Refuses to turn on with an
  enrolment the current encoder cannot score. Needs a microphone: without one the pipeline reports
  the device failure and re-opens it by itself once a device is usable again.
- `tts_enabled` — spoken replies; off unless turned on. Turning it on fetches the voice model;
  speaking needs an audio output, and says so. A device that goes away after the open is reported,
  and re-opened by itself once one is available again.
- `autoupdate` — install newer versions by itself. Only a downloaded build updates itself (a
  registry-cache install included); elsewhere the window hides the control and `set` refuses for the
  same reason.
- `autolaunch` — start at login. Only a published copy registers itself (not a registry-cache
  install); a system-managed host refuses the registration, naming the command to run, and a masked
  unit refuses both ways, naming the unmask. `get` reports the decision and whether the registration
  is in place — `masked` when the unit is; `list` the decision alone.

Wake-word enrolment needs a microphone and stays in the window.

## workspace

Bracketed fields are the ones the action reads.

- `reference` — this text, whole: every action, every field, and what is inert where.
- `list` (`workspace`) — the managed workspaces, read live: name, status in parentheses together
  with `, paused`, `, maintenance on` and the reason it is waiting, then the project folder; the
  active one is marked, or the listing says none is. Without `workspace`, every managed workspace;
  with it, only the one named. Use it for any question about current state — the
  `<managed-workspaces>` block is a session-start snapshot and carries neither state.
- `show` (`workspace`) — one workspace: path, status, pipeline, maintenance, active, rules,
  commands. The `- pipeline:` line is `running`, `paused`, `waiting for its profile to be confirmed`,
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
- `set_rules` (`workspace`, `rules`) — write the project rules, at most 4000 characters (longer
  text is truncated). They reach a session's prompt when it is built or next compacted, not a
  running one.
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

## trace.log

`<storage root>/trace.log` — `~/.mahbot/trace.log` unless `HOME` says otherwise. Readable and
writable by the owner only; on Windows the user-profile directory's own ACL provides that.

It is not a log. Ordinary diagnostics still go to the logs store; this file holds the product's own
life and deaths: one `start` line per launch, with pid and time; every panic; every fatal signal
with its fault address, the file behind that address where the platform can name it, and a
backtrace; the failure blocks (start-up refusal, start-up failure, checkpoint, exit-checkpoint,
runtime-integrity, shrink-refused); and everything the service wrote to its own standard output and
error. A backtrace that could not be produced is itself recorded as a failure, and so is a death
whose fault address is in no known mapping.
The output capture is installed before anything is printed on a windowed build. Its forwarding
never blocks the printing thread: if the sink falls behind, lines are dropped and the drop is
counted in the ordinary log — so the last lines before a fault can be missing when the sink was
behind, and a forwarded line longer than 8 KiB is written cut rather than whole. A process that
exits normally hands over what is still queued first on unix; a Windows
process exits without running that drain, so its last queued lines can be lost. The fault recorder's
helper thread runs for a short-lived command line too, so a frontend that dies by signal still gets
a backtrace, and a fault takes whatever the process printed but the file had not yet received —
best-effort: a line can arrive split across two events, and a line the sink had already forwarded
is not in that tail.

Append-only and unbounded by design: it is never rotated, truncated or removed, by size or age. A
restart loop adds one block per start; a repeating identical condition is recorded once per run and
its repeats are counted.

Every event starts with a tagged header line `[mahbot-trace v1] <UTC time with offset> <kind> lines=<n> …`,
where the time always carries nine fractional digits, and the continuation lines belong to it. A
continuation line that begins with a backslash is escaped (one backslash is added to a line that
begins with a backslash or with the tag), so output that looks like a header stays inside its event.
Read it with `mahbot trace --tail 200`, or `mahbot trace --offset <bytes> --length <bytes>`. A read
is bounded: a tail is the last 8 MiB of the file, and a byte range above 8 MiB is refused rather than
served. The command masks model control tokens in what it prints, as `mahbot debug` does, because
captured provider output is exactly the text that can carry one; the file itself stays verbatim.

If the owner rotates, truncates or rewrites it, the reader starts again from the beginning — the
reset is recognised from the file's head, not only from the file getting shorter — while the running
service keeps writing to the file it opened until it restarts. Records still in the new file are
delivered to the issues view again.

A process the service spawns for its own use (the shell's grep serving, the shell-environment
dumper) writes nothing here: its records belong to the streams its spawn site gave it.

Deaths from before the upgrade are in the old files, which are no longer written and remain on
disk: `panic.log`, `error.log`, `daemon.log`, `update.log`.

On a Linux service install the service's own output no longer appears in the journal; it is in
`trace.log`.

On macOS the lookup that names the file behind a fault address is best-effort and may answer
`no known mapping`; the backtrace is what carries the weight there. A thread created inside a
third-party library without going through the standard library may lack the alternate signal stack
the fault recorder runs on.

Nothing written before the product's own code runs can be captured — a loader failure, a failed
launch, a static initialiser — nor the instant an in-place update hands the process over. A normal
short-lived command line (`mahbot help`, `mahbot debug`, a refused command) creates nothing; a
frontend that panics or dies by signal still writes its record.

## Other command lines

`mahbot mcp …` is the MCP connection surface: add a remote URL or a local command, sign in, grant a
connection to another account's assistant or a custom role, and inspect what a server offers. It has
its own reference — `mahbot mcp reference`. The model-visible `mcp` tool is a four-action dispatcher
(`describe`, `call`, `read_resource`, `get_prompt`); adding, removing, enabling, signing in and
granting are command-line only, so the native tool array never changes shape when a connection does.
