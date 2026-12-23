Read a file, folder or address where the access allows (the path boundary below says where), not `cat`. PDF, Word, Excel and PowerPoint documents are read as their text, embedded pictures and drawn pages — the same door handles every format. `offset`/`limit`: a range in the file's own unit — lines, pages (PDF), sheets (Excel), slides (PowerPoint), seconds (audio, video). Counted from 1, seconds from 0; 0 or absent is the beginning; no limit runs to the end. Line-numbered, cut to ~5000 characters: read big files in slices.

Drawing a page is the same door: `page` draws that page of a document or a PDF and returns it as a picture — a deck's slides are its pages — with `format` (`png`, `jpeg`, `webp`) and `size` (`<width>x<height>`, at most 8192 on either side and 16 megapixels) choosing how it comes back — the same two apply to a picture being read and to a video's frame grids. A drawn or converted picture is delivered the way a picture is, and it lands in a scratch area: nothing is written into the project's own files.

`as`: `words`, `pictures`, `both`; absent is the kind's own:
- text, source, markdown, folder: lines or a listing.
- image: the picture (PNG, JPEG, WebP); `words`: format, size.
- SVG, HTML: the markup; `pictures` draws the page.
- address: the page's text, as content; `pictures` draws it.
- PDF: text, embedded pictures, annotations and form fields; `pictures` needs a page range; `both` without one is the default.
- Word, Excel, PowerPoint: text, embedded pictures and drawn pages; `pictures` draws the selected pages, `both` adds them, unstated none. Pages carry charts, shapes, tables and tracked changes as the document states; an Office page is drawn from the whole document, capped at 1000 pages.
- old binary `.doc`/`.xls`/`.ppt`: text and embedded pictures, read-only and not drawn as pages.
- audio: transcript; video: timeline with frames.
- archive/binary: kind and size, never lossy bytes.

{{path_policy}}
