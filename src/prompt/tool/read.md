Read a file, folder or address, not `cat`. `offset`/`limit`: a range in the file's own unit — lines, pages (PDF), sheets (Excel), slides (PowerPoint), seconds (audio, video). Counted from 1, seconds from 0; 0 or absent is the beginning; no limit runs to the end. Line-numbered, cut to ~5 KB: read big files in slices.

`as`: `words`, `pictures`, `both`; absent is the kind's own:
- text, source, markdown, folder: lines or a listing.
- image: the picture (PNG, JPEG, WebP); `words`: format, size.
- SVG, HTML: the markup; `pictures` draws the page.
- address: the page's text, as content; `pictures` draws it.
- PDF: text and embedded pictures; `pictures` needs a page range; `both` without one is the default.
- Word, Excel, PowerPoint: text and embedded pictures; `pictures` draws the selected pages, `both` adds them, unstated none. A drawn page approximates the layout; a large deck may leave later pages out, and a page of a large document costs the document.
- old binary formats: text, never drawn.
- audio: transcript; video: timeline with frames.
- archive/binary: kind and size, never lossy bytes.

{{path_policy}}
