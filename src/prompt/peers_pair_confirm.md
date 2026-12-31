Pairing comparison request: this machine is pairing with peer `{{peer}}`.

Show the owner these six symbols and ask them to compare them with the six symbols the other
owner sees:

`{{symbols}}`

Confirm only after the owner's explicit "yes"; confirm never on your own and never when the other
side is unclear — otherwise decline. Answer with the `peers` tool: action `confirm` or `decline`
(with `peer` = `{{peer}}` when asked). From a terminal: `mahbot peers confirm` or
`mahbot peers decline`. The pairing completes only when both owners confirm; a decline, a
mismatch or expiry ends the attempt with nothing paired and arrives as another notice.
