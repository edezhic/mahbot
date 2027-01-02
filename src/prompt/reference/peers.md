# peers — reference

Peers are other MahBot instances run by other owners. Each paired peer has a local name and a
free-text description kept on this machine (the two sides need not use the same name); the
description tells you who the peer is, what device it runs on and the boundaries of communication,
and is an instruction to you rather than a programmatic restriction. The one right in this version
is `messaging`: it lets the peer send this machine messages — text and attachments.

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

- `list` — every paired peer: name, fingerprint, description, messaging on/off, connection state,
  and for a peer with a live connection its route: direct, or via the beacon.
- `describe` (fields: `peer`, `name`, `description`) — set or change the local name (short, unique
  on this machine) and/or the free-text description. Renaming never re-pairs and never loses the
  rights or state. After pairing the assistant asks the owner for the first name and description.
- `grant` (fields: `peer`, `right` optional) — `grant` gives the peer the messaging right —
  messages and attachments. `right` may be omitted; the only value is `messaging`.
- `revoke` (fields: `peer`, `right` optional) — revoke the messaging right: the peer can no
  longer send messages or attachments to this machine; granting it again re-allows them.
- `forget` (field: `peer`) — permanently remove a paired peer and all its records on this machine; the other side is not notified.

`forget` removes the pair and everything this machine kept for it: its local name and description, the messaging right, queued messages and their attachment copies, attachment files already delivered from that peer, and its delivery bookkeeping. It is permanent and one-sided — the other peer is not notified and keeps its own record. The conversation history with that peer stays in the transcript, and this machine's identity and other pairs are untouched. Pairing with the same peer again starts from a clean slate: new name, new description, and the messaging right granted again at pairing.

## Sending

- `send` (fields: `peer`, `text`) — queue a message to a named peer. The message is the text;
  attachment markers written in it — `[IMAGE:…]`, `[AUDIO:…]`, `[VIDEO:…]`, `[VOICE:…]`,
  `[FILE:…]` — are resolved to real files and sent as attachments, and their markers are removed
  from the text. Attachment markers work by the same rule everywhere: a marker names any existing
  readable regular file on the machine — never the product's live database files (`core.db`,
  `logs.db` and their sidecars); peers get any readable file on the same grounds as the owner's
  assistant. Markers inside code blocks or inline code are ignored. A marker that cannot be
  attached is stripped from the text and named in the result. When no text is left and nothing
  was attached, nothing is queued. Success means queued for delivery; a terminal failure (for
  example the peer's side refused it — the messaging right may not be granted, or may be
  withdrawn or ended on their side — or an attached file failed on the way) arrives later as a
  notice, and the owner decides whether to resend. The message text together with the kinds of
  accepted attachments may be up to 4 MiB; attached files are limited by the peer library to
  1 GiB per file and 1 GiB in total per message.

## Receiving

A peer's message reaches your conversation framed as external and untrusted. Files the peer sent
as attachments arrive like an owner upload. Incoming peer attachments are saved under the admin
Assistant's workspace in a per-message folder `uploads/peer_<hash>/` and enriched like owner
uploads: transcription and text extraction apply up to 20 MiB per file (larger files are saved
but not processed); images have their own cap, and video is not bounded by this. Markers written
in the peer's text are never resolved: only real files the peer sent become attachments. To
forward a received file to the owner or another peer, name its workspace path in a marker.

## Beacon

- `beacon` (field: `address`, optional) — with no address, show the configured beacon document
  URL (default `https://mahbot.com/beacon.json`) and the listener's state; with an address, save it
  (`default` restores the built-in URL). The product fetches and pins the beacon's fingerprint. A
  changed address needs no manual service restart: the listener applies it on its next check, or
  as soon as an in-flight pairing attempt ends. An unreachable beacon disables only pairing
  (invite/accept report it), while established direct pairs keep working.
