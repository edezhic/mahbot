# The `mcp` tool

One dispatcher onto every MCP connection you hold. The native tool array never changes shape: adding, removing or disabling a connection adds or removes no tool here.

## Actions

- `describe` — `{"action":"describe","server":"<name>","tool":"<tool>"}` returns that server tool's description and full argument schema. The `<mcp-servers>` block is an index, not the schema; describe before you call unless you already know the arguments. Omit `tool` to start the connection on first use and list everything it offers — that is the way in when the `<mcp-servers>` block showed nothing, and it is how a connection added or granted mid-session becomes usable.
- `call` — `{"action":"call","server":"<name>","tool":"<tool>","arguments":{…}}` runs the tool. `arguments` is the object the server's schema declares.
- `read_resource` — `{"action":"read_resource","server":"<name>","uri":"<uri>"}` returns the resource's content.
- `get_prompt` — `{"action":"get_prompt","server":"<name>","prompt":"<name>","arguments":{…}}` returns the prompt template's messages.

## What you get back

- Text is returned inline. A result larger than the tool output budget is written whole to a file under the caller's own `generated/mcp` and the answer points at it — read it with `read`.
- A picture or audio block becomes the usual `[IMAGE:path]` / `[AUDIO:path]` marker, and a binary resource a `[FILE:path]` marker. The paths are absolute.
- A server error is reported as the server worded it.

## States and sign-in

A connection is `connected`, `awaiting sign-in`, `not started`, `failed` (with the reason) or `disabled`. A local server starts on first use — the first call that needs it, or `mahbot mcp tools --server <name>`; opening Settings or reading this catalogue never starts one.

When a server needs OAuth, run `mahbot mcp login --server <name>`. It returns at once with an address to open and the state `awaiting sign-in`; the flow runs in the product, not in your turn, so it survives the turn ending. Open the address in the browser you are already signed into, and check `mahbot mcp status --server <name>` afterwards. What only a human can do — a password, a second factor, a captcha, an account you are not signed into — is something you see on the page and say. The flow itself reports only that it is waiting, or that it expired; it never claims to know which step the provider is showing.

## Managing connections

`list`, `add`, `update`, `remove`, `enable`, `disable`, `tools`, `status`, `login`, `logout`, `search`, `grant`, `revoke` and `reference` are command-line actions: `mahbot mcp …`. They are not part of this tool's schema. The catalogue is a session-start snapshot, so a change appears at the next session or compaction; do not try to hot-patch a live session.

## Grants

A connection you own can be granted to another account's assistant or to a custom role with `mahbot mcp grant`. The recipient sees it in its catalogue and can use it, sees no credentials, and cannot add, remove, reconfigure or re-sign-in. `mahbot mcp revoke` takes it away.
