Read a file, folder or http(s) address; prefer it over `cat`. `offset`/`limit` are a range in the file's unit — lines (text, source, markdown, address text), pages (PDF), sheets (Excel), slides (PowerPoint), seconds (audio, video). Counted from 1 except seconds; 0 or absent is the start, a start alone goes to the end. Text is line-numbered and cut to ~5 KB: read big files in slices.

`as` — `words`, `pictures` or `both`; absent is the kind's own answer:
- text, source, markdown, folder: lines or a listing; nothing to draw.
- image: the picture (PNG, JPEG, WebP); `words` gives format and size; others cannot be shown.
- SVG, HTML: the markup; `pictures` draws the page.
- address: the page's text, marked as content; `pictures` draws it.
- PDF: text and embedded pictures; `pictures` needs a page range and draws those pages; `both` without one is the default.
- Word, Excel, PowerPoint: text and embedded pictures; not drawable yet.
- audio: the transcript; video: a timeline with frame grids.
- archive or other binary: its kind and size, never lossy bytes.

{{path_policy}}
