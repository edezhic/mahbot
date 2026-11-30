# stray_processes — reference

## Arguments

- `path` — the garbage artifact whose processes you want. Required. It may already be deleted: a process still running from a deleted tree is found by its working directory or command line.
- `action` — `list` (default) or `stop`.
- `pid` — the process to stop, exactly as `list` reported it. Required for `stop`.
- `started` — the start time `list` reported for that process, in epoch milliseconds. Required for `stop`. It is the identity witness: if the number now belongs to a different process, nothing is stopped and the answer says so.

## Output

`list` prints one block per process: process number and parent, age (`2d 3h`, `41m`), the `started` value to pass back, what it runs, its working directory where the platform shows one, and how it belongs — `runs from the garbage`, `holds the garbage's own files open`, or `descends from <pid>`. At most 20 are printed; name a narrower artifact to see the rest. With nothing belonging it says `No process belongs to <path>` — or, when a probe behind the table did not complete, only that no process was found, so one may have been missed.

`stop` prints what happened to each process in the tree: `ended after the ask`, `ended forcibly`, `already gone`, or `still running`. At most 20 processes are listed individually; a larger tree is summarised with a remainder line, and the survivor count still covers all of it. A process number that now belongs to a different process is reported as such and left alone.

## Stopping

- `stop` ends the named process and what it spawned, children first, asking each to end (SIGTERM on macOS/Linux, `taskkill` without `/F` on Windows) and ending forcibly only what remains after a five-second grace (SIGKILL, `TerminateProcess`). A child whose parent already exited has been reparented and is no longer reachable by parent; the tree is what the process table still shows.
- The tool reports each process's age and does not refuse a stop on age: the 24-hour rule is yours to apply.
- The tool refuses to end the service it runs in and its parents; everything else is your judgement from the task.

## Platforms

- **macOS/Linux**: the working directory, executable, command line and open files are all observable, and a file held from an already-deleted tree is still seen. Another user's process is not readable, so its working directory, executable and open files are not shown; the product's agents run as your own identity, so a leftover of theirs is.
- **Windows**: held files come from the Restart Manager; a tree larger than a couple of thousand files is probed up to that many, and the answer says when the limit was hit. There is no graceful termination for a console process: `taskkill` without `/F` is the ask, and a process that does not go is ended with `TerminateProcess`.
