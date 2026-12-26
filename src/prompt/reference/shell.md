# shell — reference

## Arguments

- `command` — the shell command to execute. Required for a normal run and for a background one; in full mode it is ignored when `stop` is set.
- `timeout_secs` — timeout in seconds, default 600, max 3600. Full mode only: a background run ignores it.
- `background` — full mode only: run detached and return the path of the output file. Default false.
- `stop` — full mode only: the output-file path of a background session, passed alone.

## Output filtering

- 256 KB hard truncation per stream.
- Generic output shows first/last ~10 lines (max 200), with long lines (>500 characters) shortened.
- JSON output is replaced with a summary preview.
- `cargo test` hides passing tests, showing only failures and the summary.
- stderr on success shows only `warning:` and error lines.
- Large output spills to a temp file and prints a `[view with: read <path>]` hint; read that path for the full, unfiltered output.

## Read-only guard

These are the checks behind the banner's rules, not a complete account of every spelling.

### Unix

- Redirect and mutator spellings the guard knows: `> file`, `sed -i`, `awk -i inplace`, `dd of=`, and `tee`/`touch`/`cp`/`mv`/`rm`/`mkdir` against outside paths. The package managers (`npm`, `pip`, `brew`, …), `rsync`, and the whole ownership and attribute class (`chmod`, `chown`, `chgrp`, `chattr`, `chflags`, `chcon`, `setfacl`, `setfattr`, `xattr`) are refused in every spelling, a help or version request among them. A scratch directory can be bound with `NAME=$(mktemp -d -p "$TMPDIR")` and referenced as `$NAME`. `mktemp` may make its name only inside the temp folders: `-p DIR` and a positional template that names a path write where they name, and a bare call lands in one — Linux's in `$TMPDIR` (a value the same command sets counts), macOS's in the owner's per-user temp folder. A template bound into a variable must end in `XXXXXX`, the random part both flavours read. `-t`, `--tmpdir` and their attached values are refused: the guard models only `-p DIR` (attached as `-pDIR` too), a positional template, and where a bare call lands. `-d`/`--directory`, `-q`/`--quiet` and `-u`/`--dry-run` are read.
- A path is judged by what it names: a literal, or a variable the same command binds to one word that cannot be an option. So `T=$(mktemp -d); cd "$T" && touch f`, `cd ${TMPDIR:-/tmp} && touch f`, `"$TMPDIR"/f` and `cd /tmp && sed -i '' 's/a/b/' f` pass, while a variable that is unset, computed, or inherited without being one the product pins leaves the folder unknown and the write refused. `${VAR:-DEFAULT}` counts only for a variable the product pins or the command binds: its own value when it has one, else the default's text.
- A `sed` script is part of what the spelling does: the `w`/`W` commands write a file and `e` runs a command (`sed -n 'w /etc/passwd' f`, `sed 's/a/b/w /etc/passwd' f`, `sed '1e touch /etc/x' f`), so they are refused, and so is a script file (`sed -f script.sed f`), whose text the guard cannot read. A print-mode `sed` runs on an operand the command itself determines — a literal, or a `for` variable bound to literals — while a range computed by another command (`sed -n "$(grep -n x f),+40p" f`) is refused.
- A partly quoted path is one path. A path that climbs out of the temporary folder with `..` stays refused, quoted or not.
- `/dev/null`, `/dev/stdout`, `/dev/stderr`, `/dev/fd/1` and `/dev/fd/2` are accepted as a place a command writes to — a redirect target, `-o`, `of=`, `tee`, a copy destination — never as a path it removes, renames or changes the mode of. Standard input is not one of them, and a device named to any other command is refused.
- A command word bound to a literal in the same invocation passes (`BIN=cargo; "$BIN" --list`); substitution-derived bindings (`BIN=$(which cargo)`), unbound variables and loop variables stay rejected as command words.
- A help or version request (`--help`, `--version`, `-h`, `-V`) is answered by printing only for a verb the guard has no write rule for: `ls --help` and `git --version` pass, while a verb with a write rule is judged on its words alone — `cp --help`, `mv -h`, `tar -h` and `unzip -V` are refused with every other spelling of it, because the guard cannot know what a verb's option letters mean on every platform. `git notes list`/`show` read the notes.
- `mahbot chat` is readable only through `chat history` and `chat state`, and only for the owner's account (`--user admin` or no `--user`); `chat send` and any other `--user` are refused.
- A destructive verb in a different case is not recognised by the guard, though on a case-insensitive filesystem it still resolves.
- What an approved program starts with is the loader's: `LD_PRELOAD`/`LD_LIBRARY_PATH` (macOS: `DYLD_INSERT_LIBRARIES`/`DYLD_LIBRARY_PATH`); `$TMPDIR`/`$HOME` are the values the product pins.

### Windows

- File and tree mutator spellings: `del`/`erase`/`rd`/`md`/`move`/`ren`/`replace`/`mklink`; `copy`/`xcopy`/`robocopy` are gated on destination.
- The parser reads these spellings differently from cmd.exe: a relative operand never satisfies the temp gate, and `del /f,x` is refused.
- Wrapping in another interpreter or launcher is admitted. A command word spelled `%DEL%`, `d^el` or `del.` passes; so does a word escaping a separator or redirect character, unless it is read as a path operand of a known verb (`del %TEMP%\a\&b.txt` is refused).
- `PATHEXT` decides which extensions a bare name may carry; `ComSpec`, which interpreter a nested command gets.

### Common

- Why `GIT_PAGER` is excepted: a pager never spawns on captured output. `git -C <path> <read-only subcommand>` is allowed.
- `tar`'s read-only forms: the list spellings (`tar -tzf f`, `tar tzf f`, `tar --list`); extraction and creation are rejected in every form, including to standard output or into temp.
- The read-only calls it allows, each named in full: `mahbot debug`, `mahbot trace`, `__grep-engine`, `__env-dump`, and — on unix — `config reference|about|get|list`, `users list-users|list-grants`, `workspace reference|list|show|board|ticket|profile` and `agents list|result|list-custom-roles`. A help or version request (`--help`, `-h`, `--version`, `-V`) is answered on the binary itself on either platform, and on unix for any family too. Its other command lines start, change or drive the product; those families' remaining operations carry configuration, account and workspace authority, its `agents` family manages custom roles and dispatches agents, its `read` family reads files and fetches addresses through the running instance, and its producing families make documents with the owner's tools and account. A launch that finds it running starts no second service: it brings the running window forward or, when the running instance has no window, restarts it into a windowed one — a side effect of its own and why the guard refuses it.
- What the guard approves is the command's words, not what they run: commands run in the owner's environment, so an approved name runs whatever the owner's search path resolves it to. Nothing is compensated for.

## Background sessions (full mode)

- The output file lives in the OS temp area's `.agent` directory.
- `[exit status: terminated by signal]` means a signal ended it.
- Sessions are scoped to the agent that started them; no other agent can read or stop one, and the tree is destroyed when the run ends. Never assume a background process survives the run.
- Launch failures (command not found, not executable) are tool errors immediately on Unix; on Windows a missing or non-executable command starts a session whose file holds the interpreter's error and ends with `[exit status: 1]`.
- The read tool caps text files at 10 MB. Output files persist until the periodic temp cleaner or the OS temp sweep reclaims them; the daemon performs no startup purge.

## Grep engine

- A recursive walk may list files in a different order than system `grep`; the matching lines are the same.
- Windows: the shapes it recognises but cannot serve are a grep nested in another command (another interpreter's command line, `xargs grep …`, `find … -exec grep … +`, a second grep in a pipeline), an unsupported flag, a redirect glued to a search word (`grep -n x>out.txt` — spell it `grep -n x f.txt > out.txt`), a member that sets state a later member reads, an untracked `cd`, or a `mahbot` call that is not one plain call. A bare `mahbot` runs the product's own copy from its own full path (`mahbot -V`, `mahbot debug --db board "…"`), while a spelled-out other copy (`.\mahbot.exe`, `target\debug\mahbot.exe`) is refused. Left to the platform as written: its own program runs and you see its outcome, never an empty set — a search another program owns (`git grep …`), a search in the arguments of an unlisted program, a search whose program is spelled with a path, a grep word glued to `{` or a redirect operator (`{grep x f.txt`, `grep>x f.txt`), and `find … -exec grep … \;`. A word with two `%` is refused: `%…%` expands before any program runs, while a single `%` and every `!` are literal.
