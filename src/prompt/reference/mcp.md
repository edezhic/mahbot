# The `mcp` tool

One dispatcher onto every MCP connection you hold. The native tool array never changes shape: adding, removing or disabling a connection adds or removes no tool here.

## Actions

- `describe` — `{"action":"describe","server":"<name>","tool":"<tool>"}` returns that server tool's description and full argument schema. The `<mcp-servers>` block is an index, not the schema; describe before you call unless you already know the arguments. Omit `tool` to start the connection on first use and list everything it offers — that is the way in when the `<mcp-servers>` block showed nothing, and it is how a connection added or granted mid-session becomes usable.
- `call` — `{"action":"call","server":"<name>","tool":"<tool>","arguments":{…}}` runs the tool. `arguments` is the object the server's schema declares.
- `read_resource` — `{"action":"read_resource","server":"<name>","uri":"<uri>"}` returns the resource's content.
- `get_prompt` — `{"action":"get_prompt","server":"<name>","prompt":"<name>","arguments":{…}}` returns the prompt template's messages.

A field the action does not take — a resource address on a `call`, a tool name on a `read_resource` — is refused by name, never ignored. The arguments inside `arguments` are the server's to judge.

## What you get back

- Text is returned inline. A result larger than the tool output budget has its text written to a file under `generated/mcp` in your own workspace, and the answer points at it — read it with `read`. Pictures, sounds and videos in that result stay in the answer as their markers, because the file holds the words only.
- A picture or audio block becomes the usual `[IMAGE:path]` / `[AUDIO:path]` marker, and a binary resource a `[FILE:path]` marker. The paths are absolute.
- A failed request is one line: what failed, the HTTP status the server answered when the transport kept it, and the server's own words. A server error the transport delivered as a reply is reported as the server worded it.

## States and sign-in

A connection is `connected`, `awaiting sign-in`, `not started`, `failed` (with the reason) or `disabled`. A local server starts on first use — the first call that needs it, or `mahbot mcp tools --server <name>` — and one that has died is started again by the next call that needs it; opening Settings or reading this catalogue never starts one. A local server that cannot be started reports the operating system's own reason beside its command. A connection that cannot be used answers with the failure and its reason, never with an empty catalogue that reads as success. A disabled connection is refused outright; one awaiting a sign-in is retried only while the store still holds a refresh token to spend, and refused with the sign-in instruction once it does not. `describe` with no tool name fails when the connection's start did.

When a server needs OAuth, run `mahbot mcp login --server <name>`. It returns at once with an address to open; the flow runs in the product, not in your turn, so it survives the turn ending, and a connection that already works keeps working while it is in progress — a sign-in that cannot start or does not complete leaves it as usable as it was. A server that refuses a request for want of authorization — a `401`, whether or not it carries a challenge — leaves the connection `awaiting sign-in` with that same instruction once the stored refresh token has been tried and refused, so a refusal you see is a sign-in to start, not a transport failure to work around. A connection holding a static token is the exception: a refused token is reported as refused and names the command that replaces it, and `mahbot mcp update --server <name> --token <value>` makes the connection usable again. Open the address in the browser you are already signed into, and check `mahbot mcp status --server <name>` afterwards. What only a human can do — a password, a second factor, a captcha, an account you are not signed into — is something you see on the page and say. The flow itself never claims to know which step the provider is showing, and one that expires leaves it as usable as it was — run `mahbot mcp login --server <name>` again if the browser step did not land. The sign-in asks for every right the server's own resource document advertises — the consent screen may list them all, and narrowing that set is the person's decision there, never yours — and asks for long-lived access, so the connection keeps working past the first hour.

## Managing connections

`list`, `add`, `update`, `remove`, `enable`, `disable`, `tools`, `status`, `login`, `logout`, `search`, `grant`, `revoke` and `reference` are command-line actions: `mahbot mcp …`. They are not part of this tool's schema. The catalogue is a session-start snapshot, so a change appears at the next session or compaction; do not try to hot-patch a live session.

`call` and `describe` are the two actions the command line shares with this tool: `mahbot mcp call` runs a tool and prints its answer whole, and `mahbot mcp describe` prints a tool's arguments as a list, for a script that acts on the answer itself rather than sending it to you. `read_resource` and `get_prompt` stay yours alone — a script has no conversation to feed them into.

## Grants

A connection you own can be granted to another account's assistant or to a custom role with `mahbot mcp grant`. The recipient sees it in its catalogue and can use it, sees no credentials, and cannot add, remove, reconfigure or re-sign-in. `mahbot mcp revoke` takes it away.
