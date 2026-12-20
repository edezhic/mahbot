## macOS

* Accessibility, input sending and Screen Recording are granted to MahBot itself in System Settings → Privacy & Security, not to the terminal that started it; a missing grant fails with `permission-denied` and asks macOS once.
* `cmd` is Command and `alt` is Option; `hold` also takes `shift`, `ctrl`, `alt`/`option` and `cmd`/`command` as key names.
* `type`, `drag` and `scroll` at a point on a named window raise that window and check it receives the input; if it cannot be raised the call fails and nothing was sent — bring the window forward and repeat.
* A window on a Space no display is showing is refused with `other-desktop` for a still and for input aimed at a point — that Space has to be brought into view, which this tool does not do.
* Background ref actions use AXPress/AXOpen, AXValue and AXShowMenu; escalation raises the window and clicks the element's centre. `window maximize` presses the window's zoom button, `move` sets its position and size, `menu` walks the application's menu bar by title, and `clipboard` uses the general pasteboard.
