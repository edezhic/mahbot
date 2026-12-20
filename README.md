<p align="center">
  <img src="assets/mb-icon-256.png" width="64" alt="MahBot">
</p>

# MahBot

Mahbot(i.e. __my bot__) is an agentic system that automates coding, office work and design, while also self-evolving to fit your custom workflows. Batteries included:

- __One to rule them all__ assistant that talks to you and orchestrates the rest
- __Others to help him out__ with any volume of tasks, scaling on demand
- __Work from anywhere__ through a Telegram bot, smooth GUI or voice control
- __Work with anything__ as the integrations are being built on-the-fly
- __Tightly optimized__ for lower costs and wider support
- __Out-of-the-box__ without plugins or manual configurations

OpenRouter is the default provider, and DeepSeek V4.1 Flash is the default model. A custom chat completions endpoint can be configured in Settings, and mahbot should work quite well with smaller models like Qwen 4 35b. Local + open-source mode is the primary long-term focus. Note that media generation/editing tools are currently tied to OpenRouter — so its key is still needed for these tools even when a custom endpoint is used for the agents. 

# The pipeline

**Autonomy** is achieved using the pipeline - you can request a large amount of work and agents in the pipeline will ensure that every piece is analyzed, implemented, verified and commited. You drop a request to your assistant about any of the projects while it orchestrates other agents to clarify the details and only escalates important decisions to you.

**Reliability** comes from orchestration and process, not based on the expectation that the current frontier model will one-shot any task. Best practices built-in: scope analysis before and adversarial verification after every change, workspace discovery for per-role contexts, automatically detected & executed diagnostics commands, background maintenance process, and many more.

Every request/ticket has a lifecycle with **redundant checks**:

| Phase | What happens |
|-------|----------------|
| **→ Analysis** | Parallel analysts research the ticket's assumptions & scope |
| **→ Planning** | Manager sees the analysis and refines/cancels/approved or escalates |
| **→ Queued** | Awaits in the queue according to it's priority |
| **→ Development** | Agent implements the ticket's task |
| **→ Verification** | Agentic & deterministic checks in parallel |
| **→ Sanitation** | Audit untracked/new files in the working tree |
| **→ Done** | Auto git commit of the ticket's title & label |

Circuit breaker pauses the work if a ticket goes through too many bounces, escalates to the manager and he handles from there.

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

On a Linux host with no display manager — a server with no graphical login — the same install registers MahBot as a system service and starts it: it runs from boot with nobody logged in, restarts itself when it fails, and drains its agents before it stops. The unit is `/etc/systemd/system/mahbot.service`, and `systemctl status mahbot.service` shows it. 

A host with a display manager gets the login entry the product writes at its first start instead. A masked `mahbot.service` gets no login entry at all: a mask is the owner's decision that the service must not run, and the product does not register itself beside it. `MAHBOT_INSTALL_REGISTRATION=service|login` asks for the other registration explicitly, and a re-run leaves an existing working registration alone. 

Give it its credentials in one command, then work through Telegram:

```sh
mahbot config setup --provider-key sk-or-... --telegram-token 123456:ABC... --owner ./@yourname
```

A custom OpenAI-compatible endpoint instead of OpenRouter:

```sh
mahbot config setup --provider-endpoint http://127.0.0.1:8080/v1 --provider-endpoint-key secret \
  --telegram-token 123456:ABC... --owner ./@yourname
```

A secret may be written `@path` to be read from a file (`--provider-key @openrouter.key`), so it never lands in your shell's history. The same `@` is the file form for `--owner` too, which is what the `./` in `./@yourname` is for.

Everything else stays reachable from the same terminal, against the running service. `mahbot config` reads and writes the settings — `get` one whole, `list` them summarised, `set` one by name. `mahbot config reference` prints every action and every setting name in full.


# Command line

MahBot's capabilities are also available from a terminal, so your own scripts and custom tools can use them: manage accounts, users, tool grants and custom roles; list and add managed workspaces, pause or resume a pipeline, read the board or a ticket and comment on it, and read or confirm a workspace's profile; hand work to any agent with `mahbot agents` — dispatch a message, put a note into a running one, start a research round, list the active ones, stop one — where a dispatch's acknowledgement prints the branch name and the job id, readable with `mahbot agents result --job-id <id>`, and a dispatch can ask that the result be delivered to no one; add, connect and grant MCP servers with `mahbot mcp` — remote over HTTP or local through bun or uvx — sign in to them, and call a connected server's tool from a script, printing the answer as it is and the arguments a tool takes; read a file, a folder or an http(s) address with your assistant's own reader — text and source, a picture, an SVG or HTML page, a PDF, a Word, Excel or PowerPoint file (modern or old binary), an archive or any other binary — as words, pictures or both, its whole text and every picture the range yields written into a folder of their own, and a document's page drawn into a picture of the format and size you ask for; ask the worker model one question with a conversation you supply as ordered turns, optionally getting the answer back as JSON matching a schema; write with `mahbot edit` — a plain text file created or edited in place, and documents (Word, Excel, PowerPoint and PDF: creating, filling your own template, editing, merging, splitting, rotating, cropping, resizing, filling forms) — and produce pictures and video; edit an existing photograph deterministically with `mahbot photocraft` — layered editing with styles, masks and groups, adjustments, filters, geometry, crop, perspective and content-aware work, type, paths, selections and timeline operations, wide format conversion (PSD, TIFF and HEIC input among many), export options, folder batches and recorded actions (one action of a set selected with `--action-name`), with `commands` the catalogue of the full command set; transcribe speech and turn text into audio; drive the browser you are already logged in to; run read-only queries against MahBot's own live stores with `mahbot debug`, and read the product's own record of its life and deaths — how it started, what panicked, what faulted, and what it wrote to its own standard output and error — with `mahbot trace`. Produced files land where you ask, and a tool never overwrites an existing file it is asked to create. Most commands work against the running product; speech, the browser, debug and trace work on their own. Every command reports its outcome in its exit code; run `mahbot -h`, then `<command> -h`, for the operations and flags.
