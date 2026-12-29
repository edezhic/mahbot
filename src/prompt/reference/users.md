# users — reference

Every action and field of the `users` tool; `mahbot users` exposes the same actions, with `_`
written `-` in the operation and flag names (`mahbot users add-user --name Alice`), where a value
starting with `@` names a file (`./@name` for a literal one). Changes take effect at once, and a
grant change notifies the affected live session.

## Actions

- `add_user` (`name`, `telegram`) — create a guest account and, when `telegram` is given, bind it
  with the same rules as `bind_telegram`; without one the account has no way in yet. The name is the
  account's personal-workspace folder too, so it must be creatable on every platform; names are
  caseless (`ALICE` collides with `Alice`), the owner's name (`admin`) is reserved, and an account
  that already holds a Telegram binding is refused — unbind it first. An existing account with no
  binding is reused. If the account is created but its personal-workspace folder cannot be created,
  the answer is partial and says so; the account itself survives.
- `delete_user` (`user`) — remove an account and its Telegram binding; its sessions, chat history
  and personal-workspace folder stay on disk, and the answer names them. The owner's account cannot
  be deleted, and an unknown account is refused.
- `list_users` — every account with its Telegram binding, naming whether it is the owner or a
  guest and saying when it has no binding yet.
- `bind_telegram` (`handle`, `user`) — bind a Telegram account: `handle` is a `@username` or a
  numeric id, and `user` names the account, defaulting to the owner; the account must exist. A
  numeric handle is an address at once; a nickname gains one when its owner writes. One binding per
  account: a second is refused, so `unbind_telegram` frees one first. A Telegram identity already
  bound to another account is refused — one Telegram account reaches one account. Telegram service
  identities, the reserved `unknown` nickname and all-zero numbers are refused. A guest chats with
  the Assistant agent only.
- `unbind_telegram` (`user`) — remove an account's Telegram binding; idempotent, so an account with
  no binding answers that nothing was removed. The account must exist.
- `grant_tool` / `revoke_tool` (`tool`, and `user` or `role`) — grant or revoke one entry in the
  shared grant grammar on exactly one of an account (`user`, which must exist) or a custom role
  (`role`, which must exist); idempotent, so a re-grant changes nothing and a revoke that touched
  nothing says so. An entry is `tool` or `tool:kind1,kind2` for a tool with kinds,
  `custom:<script>` for one script in the owner's `shared` folder, or `mcp:<server>` for an
  existing connection; a named script and a named connection must exist. For an account the
  grantable tools are `agents`, `image_gen` and `video_gen`; the account `agents` kinds are `list`,
  `research:quick`, `send:admin`, `send:own` and `send:role:<role-name>` (a bare `agents` entry
  means `list` alone, and the named role must exist). Any other built-in is refused. For a custom
  role the tools are its catalogue — a catalogue tool, `tool:kind1,kind2` for `agents` or
  `automations`, `custom:<script>`, or `mcp:<server>`; `config`, `users` and other withheld
  built-ins are refused. Granting a kind adds it to the tool's existing entry; revoking a kind
  removes just that kind, and revoking the bare tool removes the whole entry. For an account the
  answer lists the account's grants now; for a custom role it reports that one change.
- `list_grants` (`user`) — the recorded grants: `user` for one account, omitted for every account
  with any. A list includes both tool grants and MCP connection grants (`mcp:<server>`). An account
  with no grants answers so, and a named account that does not exist answers that there is no such
  user rather than claiming it has no grants.
- `grant_mcp` / `revoke_mcp` (`server`, `user` or `role`) — grant or revoke one MCP connection;
  idempotent. `server` must name an existing connection, and exactly one of `user` (an existing
  account) or `role` (an existing custom role) must be given — both or neither is refused. The
  grant is recorded as `mcp:<server>` on the target. The recipient sees the connection in its
  catalogue and can use it, sees no credentials, and cannot add, remove, reconfigure or re-sign-in.
