## Custom roles

The owner's own agents, managed only by the admin Assistant through the `agents` tool: every other
holder of `agents` — the Engineer, Manager, Maintainer, a granted guest and a custom role — neither
sees nor can call these four actions. On the command line the action word is dashed
(`mahbot agents create-custom-role`), and the command line is unrestricted.

- `name` — the role's name: up to 32 ASCII letters, digits, `_` and `-`, starting with a letter. It
  must not shadow an agent-id namespace (`role`, `ticket`, `maintainer`, `discovery`, …) or a
  profile staffing token. `create_custom_role` refuses a name that already exists;
  `update_custom_role` and `delete_custom_role` require an existing role.
- `prompt` — the role's whole definition, everything the role is told. `create_custom_role` needs a
  non-empty prompt; `update_custom_role` may replace it, but never with an empty one.
- `tools` — the role's tool subset, an array of entries. An entry is a catalogue tool name,
  optionally `name:kind1,kind2` for a tool with kinds (`agents:send:branch`, `agents:research:quick`),
  `custom:<script>` for one script in the owner's `shared` folder — one entry per script, so
  several scripts sit in the same list — or `mcp:<server>` for an existing MCP connection (also
  grantable through the `users` tool's `grant_mcp`). A role holds the `custom` dispatcher exactly
  when its list names at least one script, and a plain `custom` entry is inert (means nothing). An
  empty array clears the role's own list; a role assigned to an account still holds `agents` to
  answer that account's assistant. `config` and `users` can never be in a custom role's tools, nor
  can computer use, the spoken reply (`say`) or raising a tab (`show_tab`).
- `behavior` — `continuous` (one conversation branch kept and continued across launches; the
  default on create) or `one_off` (a fresh agent per launch).

The four actions:

- `create_custom_role` (`name`, `prompt`, `tools`, `behavior`) — create a role. `name` and a
  non-empty `prompt` are required; `tools` defaults to none and `behavior` to `continuous`. Refuses
  an existing name, an invalid name, an unavailable tool or script, or a withheld tool.
- `update_custom_role` (`name`, `prompt`, `tools`, `behavior`) — change one or more fields; at least
  one of `prompt`, `tools` or `behavior` must be given, and omitted fields stay as they are.
- `list_custom_roles` — every role with its name, behaviour, tools and prompt.
- `delete_custom_role` (`name`) — remove the role, stop its unfinished work, signal its live turns,
  delete its conversations with their sessions, mark its automations removed, revoke its
  `agents:send:role:<name>` assignment from every account, notify the affected accounts and the
  owner through the Assistant. An ordinary branch is untouched.
