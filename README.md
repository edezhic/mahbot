<p align="center">
  <img src="assets/mb-icon-256.png" width="64" alt="MahBot">
</p>

# MahBot

Mahbot(i.e. __my bot__) is an agentic system that automates coding, office work and design, while also providing adaptive setup for your custom integrations and workflows. Batteries included:

- __One to rule them all__ assistant for automations, research, prototyping, and many other purposes
- __Others to help him out__ specialized and custom agents that the assistant can delegate tasks to and remain responsive for any volume of your requests
- __Work from anywhere__ through a Telegram bot, smooth GUI or voice control with full sync between their states, without context switches for you
- __Work with anything__ using the custom tools & integrations that the agents can build themselves on-the-fly to serve your needs
- __Tightly optimized__ LLM cache and device resources usage for lower costs and wider support
- __Out-of-the-box__ without skills, plugins or manual configurations

OpenRouter is the default provider, and DeepSeek V4.1 Flash is the default model. A custom self-hosted OpenAI-compatible endpoint (llama.cpp, vLLM, or alike) can be configured in Settings for chat requests. Note that media generation/editing tools are currently tied to OpenRouter — so its key is still needed for them even when a custom endpoint is used for the agents. Also, should work quite well with smaller models like Qwen 3.8 27b, and local + open-source mode is the primary long-term focus.

# Getting Started

Install and start it with one command. On unix-like systems:

```sh
curl -fsSL https://raw.githubusercontent.com/edezhic/mahbot/main/install.sh | sh
```

On Windows (PowerShell):

```sh
irm https://raw.githubusercontent.com/edezhic/mahbot/main/install.ps1 | iex
```

After the install mahbot opens on a provider picker, where you choose one of:
- OpenRouter — the recommended option: an API key from your OpenRouter account, and the default chat model comes with it;
- OpenCode — OpenCode's inference API, with an API key from your OpenCode account;
- a custom OpenAI-compatible endpoint — the URL, an optional key, and the model to run.

The rest of the onboarding will be explained and done through the assistant. Further updates will be installed & applied automatically, with graceful pause&resume and very little downtime for your agents.

## Running as a service (Linux servers)

On a Linux host with no display manager — a server with no graphical login — the same install
registers MahBot as a system service and starts it: it runs from boot with nobody logged in,
restarts itself when it fails, and drains its agents before it stops. The unit is
`/etc/systemd/system/mahbot.service`, and `systemctl status mahbot.service` shows it. A host with
a display manager gets the login entry the product writes at its first start instead. A masked
`mahbot.service` gets no login entry at all: a mask is the owner's decision that the service must
not run, and the product does not register itself beside it.
`MAHBOT_INSTALL_REGISTRATION=service|login` asks for the other registration explicitly, and a
re-run leaves an existing working registration alone. `MAHBOT_INSTALL_DRY_RUN=1` prints what the
install would do without changing anything.

Give it its credentials in one command, then work through Telegram:

```sh
mahbot config setup --provider-key sk-or-... --telegram-token 123456:ABC... --owner ./@yourname
```

A custom OpenAI-compatible endpoint instead of OpenRouter:

```sh
mahbot config setup --provider-endpoint http://127.0.0.1:8080/v1 --provider-endpoint-key secret \
  --telegram-token 123456:ABC... --owner ./@yourname
```

A secret may be written `@path` to be read from a file (`--provider-key @openrouter.key`), so it
never lands in your shell's history. The same `@` is the file form for `--owner` too, which is
what the `./` in `./@yourname` is for.

Everything else stays reachable from the same terminal, against the running service.
`mahbot config` reads and writes the settings — `get` one whole, `list` them summarised, `set` one
by name — covering the provider and its endpoint, the manager and worker model slots, the image
and video catalogues and their per-model provider routing, web search, the Telegram bot
including its local Bot API mode, the audio switches, auto-update and start-at-login; it also
manages the accounts, their tool grants and the custom roles. `mahbot config reference`
prints every action and every setting name in full. `mahbot workspace` does the same for the
managed projects: add or delete one, re-analyse it or re-detect its diagnostics commands, write
those commands by hand, choose the active project, and turn its background maintainer on or off.
The assistant in the bot can do all of it too, and can explain anything left to set up. A host
with a display manager gets the window from the same install at login
instead, with the same service behaviour underneath: the same updates, the same pause and resume.

# Software development

Mahbot treats software engineering as a managed pipeline, not a chat session: you drop a request to your assistant about any of the projects while it orchestrates other agents to clarify the details and only escalates real product decisions to you.

The best modern agentic dev practices built-in: scope analysis before and adversarial verification after every change, workspace discovery for per-role contexts, automatically detected & executed diagnostics commands, background maintenance process, and many more.

**Reliability** comes from orchestration and process, not based on the expectation that the current frontier model will one-shot any task. 

**Autonomy** is achieved using the pipeline - you can request a large amount of work and agents in the pipeline will ensure that every piece is analyzed, implemented, verified and commited.

Every request/ticket has a lifecycle with **redundant checks**:

| Phase | What happens |
|-------|----------------|
| **→ Analysis** | Parallel analysts research the ticket's assumptions & scope |
| **→ Planning** | Manager sees the analysis and refines/cancels/approved or escalates |
| **→ Queued** | Awaits in the engineer's queue according to it's priority |
| **→ Development** | Engineer implements the ticket (or the required fixes) |
| **→ Verification** | Deterministic checks with code reviewers and a tester |
| **→ Sanitation** | Audit untracked/new files in the working tree |
| **→ Done** | Auto git commit of the ticket's title & label |

Circuit breaker pauses the work if a ticket goes through too many bounces, escalates to the manager and he handles from there.

# Command line

MahBot's capabilities are also available from a terminal, so your own scripts and custom tools can use them: manage accounts, users, tool grants and custom roles; list and add managed workspaces, pause or resume a pipeline, read the board or a ticket and comment on it, and read or confirm a workspace's profile; hand work to any agent with `mahbot agents` — dispatch a message, put a note into a running one, start a research round, list the active ones, stop one — where a dispatch's acknowledgement prints the branch name and the job id, readable with `mahbot agents result --job-id <id>`, and a dispatch can ask that the result be delivered to no one; add, connect and grant MCP servers — remote over HTTP or local through bun or uvx — sign in to them, and call a connected server's tool from a script, printing the answer as it is and the arguments a tool takes; read a file, a folder or an http(s) address with your assistant's own reader — text and source, a picture, an SVG or HTML page, a PDF, a Word, Excel or PowerPoint file (modern or old binary), an archive or any other binary — as words, pictures or both, its whole text and every picture the range yields written into a folder of their own, and a document's page drawn into a picture of the format and size you ask for; ask the worker model one question with a conversation you supply as ordered turns, optionally getting the answer back as JSON matching a schema; write with `mahbot edit` — a plain text file created or edited in place, and documents (Word, Excel, PowerPoint and PDF: creating, filling your own template, editing, merging, splitting, rotating, cropping, resizing, filling forms) — and produce pictures and video; edit an existing photograph deterministically — crop, resize, rotate, convert formats, adjust colour and tone, sharpen, work on layers and many more; transcribe speech and turn text into audio; drive the browser you are already logged in to; run read-only queries against MahBot's own live stores with `mahbot debug`, and read the product's own record of its life and deaths — how it started, what panicked, what faulted, and what it wrote to its own standard output and error — with `mahbot trace`. Produced files land where you ask and nothing you already have is overwritten. Most commands work against the running product; speech, the browser, debug and trace work on their own. Every command reports its outcome in its exit code; run `mahbot -h`, then `<command> -h`, for the operations and flags.

# MCP servers

MahBot speaks the Model Context Protocol: a service that publishes an MCP server — remote over Streamable HTTP, or local as a process on this machine — becomes a set of tools your assistant can use. The assistant is the installer: ask it in words and it finds the server, adds it, signs in with OAuth where it can, and says plainly what it needs you for. The `mcp` tool is one always-present dispatcher — describe a tool, call it, read a resource, get a prompt template — plus a catalogue of the connected servers in the assistant's context, so the native tool array never changes shape when a connection is added, removed or disabled. Connections, per-tool switches and grants are managed from the command line (`mahbot mcp …`); Settings → Integrations shows each connection's name, state, tool count and last error, with disable/enable and remove. A connection can be granted to another account's assistant or to a custom role; the recipient uses it without seeing any credential.
