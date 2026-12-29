Every action and field of the `config` tool; `mahbot config reference` prints it.

In a terminal the operation word is the action with `_` written `-` (`setup-telegram-bot`), each
field a flag of the same name, `_` written `-`; `action` is no flag. A value starting with `@` names
a file (`./@name` for a literal one); a boolean is a bare switch (`--clear-provider-endpoint`,
`=false` for false); a list repeats.

`get` reads one setting whole, `list` summarises every one — a long value is clipped — and `set`
changes one. Values are effective — defaults resolved, never a stored row — and a change takes
effect at once. A credential is never read back in full: `get` gives a hint, `list` omits it. A
value too long for one read-back is refused. An unlisted name or field is refused, naming this
reference; an unlisted terminal flag, by the command itself.

## config

Bracketed fields are the ones the action reads.

- `reference` — this text, whole.
- `about` — the product's own README, whole: what this system is, what it does and how it is set
  up. Static text, so it needs no running instance.
- `get` (`setting`) — one setting's effective value, whole.
- `list` — every setting summarised, credentials left out, plus each slot's own
  `manager_provider_order` / `worker_provider_order` row.
- `set` (`setting`, `value`) — change one setting, answering what it did. The provider's credential
  and endpoint go through `setup`: the answer is the value, then its report; neither is cleared here,
  and the endpoint's own key is refused alone, naming `setup`.
- `setup` (`provider_key`, `provider_endpoint`, `provider_endpoint_key`, `clear_provider_endpoint`,
  `telegram_token`, `owner`, `unbind_owner`) — the model provider (an OpenRouter key, or a custom
  endpoint and its optional key), the bot token and the owner, changing only what it names; a
  configured provider also finishes onboarding. The key is checked live; a rejected one is a warning
  on a saved key. `clear_provider_endpoint` goes back to OpenRouter's own, dropping its key row,
  leftover ones included.
- `setup_telegram_bot` (`token`) — save the BotFather bot token; checked live, and the listener
  reloads. The follow-up account binding is the `users` tool's `bind_telegram`.
- `setup_web_search` (`provider`, `key`) — register `deepseek` or `exa` with its key; both are
  required.

## settings for get / set

- `provider_key` — the OpenRouter key. Secret; written by `setup`, which checks it live. Cannot be
  cleared.
- `provider_endpoint` — the chat endpoint; OpenRouter's own unless `setup` set a custom one, which
  `get` reports as the value in use. `setup` probes it and warns when it does not answer;
  `clear_provider_endpoint` settles it back. A custom endpoint is capped at 640 characters. Pointing it
  at the OpenCode gateway (`opencode.ai`) is supported: requests to it carry the `x-opencode-session`
  header it requires and the product's own `User-Agent`.
- `provider_endpoint_key` — the custom endpoint's own key. Secret; written by `setup` with the
  endpoint (alone it names nothing, so `set` refuses it and names `setup`), and dropped when the
  endpoint settles back.
- `manager_model`, `worker_model` — the model slot for the manager-side roles and for workers; empty
  means the built-in default, which `get` reports.
- `image_gen_model`, `video_model` — the model that generates pictures and clips; empty means the
  built-in default, which `get` reports. An image model the catalogue lacks or lists as text-only
  is refused (an unreachable catalogue passes silently); a video model is taken as given.
- `provider_order:<model>` — a media model's provider priority override, comma-separated; empty
  means the product's own pin. Valid only for a media model (a built-in media pin, a model in the
  shipped media catalogue snapshot, or the configured image/video model); a chat model is refused
  as not a setting. Media always talks to OpenRouter, so the order applies under a custom chat
  endpoint too.
- `manager_provider_order:<model>`, `worker_provider_order:<model>` — a model slot's own provider
  priority for that model, comma-separated; empty (or a value with no provider slugs) clears the
  override. Each entry is `provider[/variant][/region][/tier]` — 1 to 4 `/`-separated segments of
  ASCII letters, digits, `.`, `_` and `-` (no colons, spaces or non-ASCII characters; empty comma
  segments are ignored). Syntax and non-ASCII rules always refuse the save. An entry must be a
  provider slug or endpoint tag OpenRouter lists for that model, or a whole-segment prefix of one
  (provider case-insensitive, e.g. `cloudflare` matches `cloudflare/fp8`), so a bare quantization,
  region or variant token is refused when the catalogue is reachable. When the model's endpoint
  list cannot be fetched (offline, unknown model id) the value saves with a warning instead
  (fail-open). The manager-side roles (Manager, Assistant, Discovery, Engineer, Maintainer) use the
  manager list and the worker-side roles (Analyst, Worker, QA, Reviewer, Sanitation, custom roles)
  use the worker list, so the two slots can use different providers even on the same model. A
  non-empty slot list replaces the built-in default, never merges with it. Resolution for a request
  is: the slot's own list for the slot's current model → the built-in default for that slot's
  model → OpenRouter's default routing (no list). The default chat model has a per-slot built-in
  list; other DeepSeek-family models fall back to `deepseek`. A slot list applies only to the model
  it was set for: changing the slot's model keeps the old entry and resolves the new model through
  the built-in routing until a list is set for that slot and model. Under a custom chat endpoint
  `get` notes the list is inert for chat and `set` stores it without validation. `get` returns the
  stored slot-specific value (empty means no override); provider availability stays keyed by
  model, so with slots sharing a model an outage seen by one slot affects the other.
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

`mahbot mcp …` is the MCP connection surface: connection management — `add`, `update`, `remove`,
`enable`, `disable`, `login`, `logout`, `status`, `search`, `tools` — plus `list` and
`call`/`describe`. It has its own reference — `mahbot mcp reference`. Grants of a connection to an
account or a custom role live in the `users` tool and `mahbot users grant-mcp` / `revoke-mcp`, not
in `mahbot mcp`. `mahbot users` manages accounts, Telegram bindings and grants; `mahbot agents`
manages custom roles and dispatches work to agents. The model-visible `mcp` tool is a four-action
dispatcher (`describe`, `call`, `read_resource`, `get_prompt`); connection management is
command-line only, so the native tool array never changes shape when a connection does.
