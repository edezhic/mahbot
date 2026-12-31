# peers — reference

Peers are other MahBot instances run by other owners. Each paired peer has a local name and a
free-text description kept on this machine (the two sides need not use the same name); the
description tells you who the peer is, what device it runs on and the boundaries of communication,
and is an instruction to you rather than a programmatic restriction. The one right in this version
is «переписка»: it lets the peer send this machine text messages. Text only — attachments are
never accepted or sent.

The admin Assistant is the only holder of this tool; guests and custom roles never see it, and it
cannot be armed as an automation check. `mahbot peers` exposes the same actions from a terminal,
with `_` written `-` in the operation and field flags (`mahbot peers describe --peer alice --name Alice`).

## Connection

- `invite` (field: `fresh`, optional boolean) — create (or show the active) invitation token.
  While a pairing ceremony for the current invitation is in progress, `invite` reports that
  instead of replacing it (answer a pending comparison with `confirm` or `decline`). With `fresh`
  the current invitation is replaced by a fresh token (use it after `unlock` or whenever a
  previously shared token can no longer be joined); an in-flight confirmation is then declined and
  its outcome reported. An invitation lives for five minutes; pass the whole `mahbot-invite:…`
  token to the other owner out-of-band.
- `accept` (field: `invitation`) — enter the token the other owner sent you. The pairing ceremony
  starts in the background; the assistant asks the owner to confirm as a notice.
- `confirm` (field: `peer`, optional) — answer a pending comparison positively. Give `peer` as the
  fingerprint (full or a unique prefix) when more than one confirmation is pending. Confirm only
  after the owner's explicit "yes".
- `decline` (field: `peer`, optional) — answer a pending comparison negatively; the attempt ends
  with nothing paired.
- `unlock` (field: `peer`, optional) — clear the library's attempt/failure lock after repeated
  failed comparisons; an active invitation or a pending confirmation is left alone. Omit `peer`
  to clear the most recently attempted peer.
- Stale `confirm`/`decline` (nothing pending, expired or already answered) reports "nothing
  pending", never an error crash.

## Peers and rights

- `list` — every paired peer: name, fingerprint, description, «переписка» on/off, connection
  state.
- `describe` (fields: `peer`, `name`, `description`) — set or change the local name (short, unique
  on this machine) and/or the free-text description. Renaming never re-pairs and never loses the
  rights or state. After pairing the assistant asks the owner for the first name and description.
- `grant` (fields: `peer`, `right` optional) — grant «переписка» to the peer. `right` may be
  omitted; the only value is «переписка».
- `revoke` (fields: `peer`, `right` optional) — revoke «переписка»: the peer can no longer send
  messages to this machine; granting it again re-allows them.

## Sending

- `send` (fields: `peer`, `text`) — queue a text message to a named peer. Success means queued for
  delivery; a terminal failure (for example the peer revoked «переписка» on their side) arrives
  later as a notice, and the owner decides whether to resend. Text only, up to 4 MiB; no
  attachments.

## Beacon

- `beacon` (field: `address`, optional) — with no address, show the configured beacon document
  URL (default `https://mahbot.com/beacon.json`) and the listener's state; with an address, save it
  (`default` restores the built-in URL). The product fetches and pins the beacon's fingerprint. A
  changed address needs no manual service restart: the listener applies it on its next check, or
  as soon as an in-flight pairing attempt ends. An unreachable beacon disables only pairing
  (invite/accept report it), while established direct pairs keep working.
