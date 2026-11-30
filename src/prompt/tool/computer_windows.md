## Windows

* `cmd` in a chord is the Windows key and `win` taps it.
* Input is posted to the foreground window: `type`, `drag` and `scroll` at a point raise the named window and fail when it cannot hold the foreground — bring it forward and repeat.
* An element action uses the first action the element supports; a refusing control is reported, not clicked.
* A window on a virtual desktop that is not showing is refused with `other-desktop` for a still and for input aimed at a point — that desktop has to be brought into view, which this tool does not do.
