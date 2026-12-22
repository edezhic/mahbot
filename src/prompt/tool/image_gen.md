Generate pictures with an AI image model: text-to-image, or image-to-image when a generation carries reference `images`. One call carries one `prompt` shared by up to 10 `generations`; each generation has its own `images`, `aspect_ratio` and `size`, so one call can retouch a set or produce several shapes. An unset setting behaves as if the generation were alone; it never borrows a sibling's value.

Generations are requested together, so a batch takes about as long as its slowest picture. Every picture is attached as a native image and named by its position in the result, with its pixel size; the result carries one `[IMAGE:path]` marker per picture, and a picture reaches the user only when your reply names it. A generation that produced nothing costs its siblings nothing; only a call that produced nothing at all fails.

A reference must be PNG, JPEG or WebP and a local path must be inside your own workspace (an attachment, a previous output, or a file you filed).

Generation is not cheap: call this tool no more than 1–2 times in a row. When the latest result is unsatisfactory, show it to the user and offer concrete options for refining it rather than generating again and again until you consider the result good. Where there is no user to show it to, stop after 1–2 tries and report the best result with what you would refine next.
