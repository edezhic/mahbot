# jobs — reference

One dispatched job's record: the state it is in, and the answer it kept. `mahbot jobs status` reads
it by the id a dispatch printed; `mahbot jobs reference` is this text.

## The id

An acknowledgement that carries an id — `(job <id>)` — names a record in the `jobs` table of the
core store. The record is kept 24 hours after it settles (or after it was opened, when it never
settled) and is then purged, so an id older than that names nothing and is reported as unknown
rather than as an error.

The id is a flag's value, never a bare word: `mahbot jobs status --id <id>`. It is 1 to 64
characters of letters, digits, `_` and `-` — the alphabet of the 10-character NanoID a dispatch
prints and of a chain's 16-hex id. Anything else is this command's own misuse.

## Arguments

- `id` — required. The id the dispatch printed. Nothing else names the record.
- `wait` — a switch: poll until the job settles instead of reading the record once. It takes no
  value.
- `timeout` — whole seconds, and only with `wait`: the bound on the whole wait. Without it the wait
  has no bound of its own. A bound too large for the clock to hold is no bound at all.

## States

- `running` — the work is still going: the record is `launched`, or `deferred` (it did not run and a
  later pass retries it).
- `finished with an answer` — the record settled and kept an answer, printed after a blank line,
  verbatim and whole.
- `finished without an answer` — the record settled with nothing to report. A round can settle as
  `done` after it died before producing an answer, so this is read from the state and the answer
  together, never from the state alone.
- `stopped` — a deliberate stop cut it short: a workspace freeze, a cancel, a drain, a shutdown.
- `failed` — something went wrong. A status token this build does not know is reported as `failed`
  too: the record moved in a way the command cannot describe, which is never a success.
- `unknown` — no record is kept under that id: it never existed, or its 24 hours are up.

A `stopped` or `failed` record that carries a reason prints it on its own line under the state.

The record does not carry whom the work was addressed to, so neither the state nor this reference
claims an addressee: it answers for any record it finds.

## Chains

A chain's id names the chain, not one run of it. Polling it reports the most recent run: the record
is rewritten as the chain runs again, so a state read under a chain's id is the state of the run
that last settled there.

## Waiting

`--wait` polls until the job settles. Each poll is one short read, and nothing is held between
them, so a waiting caller never stands in the way of a graceful restart or a self-update.

The pause between polls is a second while an instance holds the store and two seconds while none
does — a stopped product cannot settle a record, so polling it faster would only read the same row
again.

A failed poll is not an answer on its own: while an instance holds the store the wait goes on, so a
self-update that is replacing the binary is ridden out, and the first failure is reported on stderr
so a wait that never recovers is not silent. A read that fails with nothing holding the store has no
restart coming, so it ends the wait as exit `2`.

There is NO timeout by default. The de-facto bound is the record's own 24-hour retention: the wait
reports the record gone when it is purged. A shell's own timeout applies when the wait is run from
one. `--timeout <secs>` ends the wait at the bound and reports the job still running.

## Output

Prose, word for word, on standard output. The answer is printed whole: no truncation, no quoting,
no wrapper. There is no machine-readable form — the exit code is the machine-readable half.

## Exit codes

This family's own convention, and it deliberately differs from the shared one every other
`mahbot <family>` command uses: here a `1` means the job did not finish with an answer — it stopped,
failed, its record is gone, or the wait's bound expired — never "the operation was not carried out".

Without `--wait`:

- `0` — the state was read. `running` and `unknown` are states, so both exit 0.
- `2` — the store could not be read.
- `3` — this command rejected the call: a missing or malformed id, `--timeout` without `--wait`, a
  flag it does not know.

With `--wait`:

- `0` — the job finished with an answer.
- `1` — it finished any other way, its record is gone, or the bound expired with it still running.
- `2` — the store could not be read: the wait ended at its bound with a failed read, a read failed
  while nothing held the store, or the storage root could not be resolved.
- `3` — this command rejected the call.
