List or stop the processes that belong to one garbage artifact — a path your task authorizes you to clean. A process belongs to it when it runs from it, holds one of its own files open, or was spawned by a process that does.

`list` (the default) reports the processes that belong, with their process number, their parent, how long they have been running, what they run and how they belong. `stop` ends the process you name together with what it spawned: it asks first and ends forcibly only if the process does not go.

Nothing that has been running for less than 24 hours is garbage — read the reported age and leave a fresh process alone. The running service, its agents, other agents' current work and the product's own helper processes (the browser automation helper, the local bot API server, the MCP server processes the product starts for its connections, the JavaScript runtime and ffmpeg) are never garbage, however old they are. `stop` reports a reused process number instead of stopping a stranger, and it never ends the service it runs in.

On Windows another process's working directory is not observable; there, belonging is established from what the process runs, its command line, the files it holds and who spawned it.
