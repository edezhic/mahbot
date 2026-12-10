# `mahbot mcp` — MCP connections

Every command runs inside the running product and takes effect at once. A connection is a named server: a remote URL, or a local command run on this machine. Its state is `connected`, `awaiting sign-in`, `not started`, `failed` (with the reason) or `disabled`. A local server starts on first use, not at boot, and one that has died is started again by the next call that needs it. A command that cannot use a connection — it is disabled, its start failed, or it awaits a sign-in no stored refresh token can renew — exits non-zero with the reason, never as a healthy empty answer.

The model-visible `mcp` tool is a dispatcher (`describe`, `call`, `read_resource`, `get_prompt`). The actions below are the command line's own, except `call` and `describe`, which both surfaces share: a script calls a connection's tool and reads its arguments from here, while reading a server's resources and prompt templates stays the assistant's alone — a script has no conversation to feed them into.

## Actions

### `call`

`--server <name>` and `--tool <name>` run one tool of one connection; `--arguments` carries the tool's arguments as a single JSON object, or `@file` naming a file that holds it. The answer is printed on standard output as the tool gave it — the whole of it, with no budget and no pointer file. A part that is not text is not printed as bytes: the answer says what came back and the absolute path it was written to.

| flag | meaning |
| --- | --- |
| `--server <name>` | The connection, as `list` names it. |
| `--tool <name>` | The tool, as `tools` lists it. |
| `--arguments <json>` | The tool's arguments as one JSON object, `{}` for a tool that takes none, or `@file`. |

A tool that answers with a failure is a refusal: the exit code is non-zero and the tool's own words are the answer. An inline `--arguments` value that is not a JSON object is refused before the server is called (`arguments` must be an object) — the operation's failure, not this command's misuse — while a file that cannot be read or holds no JSON is this command's misuse.

### `describe`

`--server <name>` and `--tool <name>` print that tool's description and the arguments it takes: one entry per argument with its name, the type the server declared and whether it is required, then the server's own words for it. An argument that carries no description of its own is printed as the server declared it, so a nested shape is never guessed — and so is one that declares no `type` at all, as a `$ref` does. The connection is started on first use, so a server that has never run answers here — the first thing a script author asks. Without `--tool` the whole catalogue is printed, every description as the server wrote it.

### `list`

Print every connection on one line: its state, its tool count, and its last error when it has one.

### `add`

Add a connection.

| flag | meaning |
| --- | --- |
| `--server <name>` | The connection's name: ASCII letters, digits, `-`, `_` and `.`; 1–64 characters, and it may not start with `.`. |
| `--target <url-or-command>` | A remote server's `http(s)` URL, or a local command. A bare npm package name runs through the product's `bun x`; an executable on `PATH` runs directly. Python servers use `uvx`. |
| `--arg <value>` | One argument of a local command; repeat once per argument. |
| `--env KEY=VALUE` | One environment entry of a local command; repeat once per entry. The value is a credential and is never printed. |
| `--token <token>` | A static bearer token for a remote server; write `@file` to read it from a file. |
| `--client-id <id>` | A pre-registered OAuth client id. |
| `--client-secret <secret>` | That client's secret; write `@file` to read it from a file. |

A remote server may not take `--arg` or `--env`; a local server may not take `--token`, `--client-id` or `--client-secret` — its credential is its environment. A link-local or metadata address is refused; loopback and private-range addresses are allowed. A server reachable only over the retired 2024-11-05 HTTP+SSE transport is refused with that reason.

### `update`

Change a connection's target, arguments, environment or credentials. The same flags as `add`, with `--server` naming the existing connection. The connection keeps its identity, its per-tool switches and its grants. On the same target, an absent `--arg` or `--env` keeps the existing ones, and an empty `--token` or `--client-secret` clears it. A changed target is a different server: the arguments and environment are the ones this update names, and nothing the old target's credential said survives — its OAuth tokens, its static token and the client registered with its authorization server all go. A static token and an OAuth token are alternatives: `--token` replaces the OAuth credential, and a completed sign-in replaces the static token.

### `remove`

Remove a connection, its credentials and every grant of it.

### `enable` / `disable`

`enable` returns a disabled connection to `not started`; `disable` stops it and marks it `disabled`.

### `tools`

`--server <name>` lists the server's tools with `on`/`off`. A server that has never started is started here — this is the first call that needs it — and a failed one is started again, so the listing reports what it actually offers. A connection that cannot be used is a failure of this command: it exits non-zero with the reason the record carries, rather than printing an empty catalogue. Add `--tool <name>` and exactly one of `--on` / `--off` to switch one tool without touching the rest.

### `status`

One connection in detail: kind, state, address or command, protocol revision, how many tools are on, their names (with the switched-off ones named separately), credentials (masked), whether that connection's sign-in is in progress, when it last started, and the last error. Never a credential value.

### `login`

Start an OAuth sign-in for a remote server. Returns at once with the address to open; the flow runs in the product. Signing in never disturbs a connection that works: it keeps serving while the flow runs, and a flow that cannot start — the server publishes no authorization metadata, the callback port is taken — or that ends without tokens leaves the connection as usable as it was. One sign-in at a time. The loopback listener is fixed at `127.0.0.1:53117`; a taken port fails the command with that reason rather than binding another. A completed sign-in leaves the connection `not started`; the next call reconnects with the new credential.

### `logout`

Drop a remote connection's credentials — its OAuth tokens and any static token — and leave it `not started`, so the next call reconnects and, if the server then demands authorization, says so itself. A connection holding no token is left as it is and the answer says there was nothing to drop, so a server that works without authorization keeps working; a sign-in still running is stopped, and the answer says that too. A local server needs no sign-in and is refused, and so is a disabled connection.

### `search`

`--query <text>` searches the official MCP registry for the latest version of each server and prints one line per server, with a ready-to-run `add` line when the server offers the current Streamable HTTP transport or a package. The line carries the arguments and required environment variables the registry declares, pins the package version they describe, and suggests a name no other server uses, so it runs as printed; a required variable the registry gives no default for is left empty for you to fill, and the line names it along with any required argument it declares without a value. A package that names nothing to install, or one of a type this product does not add by name — an image, a bundle — gets no `add` line and is named with the command that runs it, and a server publishing several packages gets a line when any of them can be added. A server reachable only over the retired HTTP+SSE transport, at a URL template, or behind a header this product cannot send is named as such and gets no `add` line, because `add` would refuse it or the connection could not authenticate; one that needs a bearer token gets a line saying to supply it with `--token`.

### `grant` / `revoke`

`--server <name>` and exactly one of `--user <account>` or `--role <custom-role>`. A connection is granted as `mcp:<server>`; the recipient sees it in its catalogue and can use it, sees no credentials, and cannot add, remove, reconfigure or re-sign-in.

### `reference`

Print this text.

## Signing in

OAuth with PKCE over a loopback listener, the server's authorization metadata, and the registration order the protocol prescribes: a pre-registered client if one was supplied, then the client metadata document, then dynamic registration. When none is accepted the command reports what the server requires and stops. A server that works without authorization can still be signed in to — for quota, private data or write tools — and it keeps working either way.

A server that refuses a request for want of authorization — after the renewal below has had its one chance — puts the connection in `awaiting sign-in`, whether or not the refusal carries a `WWW-Authenticate` challenge, and the record then carries the command that starts the sign-in. A connection holding a static token is the exception: a refused token is reported as refused, with the command that replaces it, because a sign-in is not what it needs.

An access token that has run out is renewed by the product itself, from the refresh token the connection stores: no request meets the refusal because an hour passed — a call, or the tools list behind a start — and the connection is reopened with the fresh token. A sign-in is demanded only when the store holds no refresh token at all, or when the refresh itself was refused. So a check that runs on an interval keeps working overnight.

Every answer that demands a sign-in — the refusal of a call, an expired sign-in — opens with the same sentence, and `mahbot mcp status` carries it in the connection's `note` line:

```
'gmail' must be signed in — run `mahbot mcp login --server gmail`
```

That sentence is the contract a script matches on: the exit code is the refusal's, the same as any other, and the sentence is what tells the two apart.

## Local servers

An npm package runs through the product's own `bun x`, honouring the package's own shebang — a package that asks for Node gets Node when Node is installed, and says `needs Node` when it is not. A Python server runs through `uvx` only; a plain system `python3` is refused, and `uvx is missing` is reported when it is absent. A local server's error output goes to a file under the storage root and its tail is quoted in the state. A command that cannot be started reports the operating system's own reason beside it: a missing file, a file that is not executable and a permissions problem each read as what the system said.
