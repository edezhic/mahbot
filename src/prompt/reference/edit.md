# edit — reference

## Plain text

- `create` — `path` names the file, `content` its text. An existing file is refused: use `replace` instead. A bare name lands in {{bare_name_location}}.
- `replace` — `path`, `old_string`, `new_string`, `multiple`. The file is edited in place. `old_string` must appear exactly once unless `multiple` is true; line endings need not match, and code files match semi-insensitively to whitespace. `new_string` must differ from `old_string`; an empty one deletes.

## Documents

`create` produces Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx` and PDF `.pdf` documents: `content` carries the blocks (or `sheets` for a workbook), with the structural fields the format takes (`slide_size`, `header`, `footer`, `metadata`). A bare name lands in the documents folder; a taken name gets a suffix, never an overwrite.

`fill_template` fills a copy of your own sample; `docx_edit`, `xlsx_edit` and `pptx_edit` edit Word, Excel and PowerPoint documents; `pdf_merge`, `pdf_split`, `pdf_rotate`, `pdf_crop`, `pdf_resize`, `pdf_text`, `pdf_image` and `pdf_form_fill` edit PDFs. Each takes `path` (or `paths` for a merge) and produces a new file; the input is never modified. Their structural vocabulary — runs of text, cells, sheets, slides, pages, ranges and the output name (`file_name`) — is their own; the `pdf_*` actions also take `metadata`, the PDF's own description.

Password-protected files are refused. The old binary `.doc`/`.xls`/`.ppt` formats are read-only — readable, never edited or saved. Unaccepted tracked changes are marked rather than passed off as final.

### Replacing text in a document

`docx_edit` and `pptx_edit` take `old_string`, `new_string` and `multiple` exactly as `replace` does — in the `edits` array too, for every operation that finds text: `replace_text`, `insert_text`, `remove_text`, `format_text`, `remove_paragraph`, `format_paragraph` and the notes operations. `new_string` belongs to the operations that replace; a removal or a formatting takes `old_string` and `multiple` only. A replacement outside the `edits` array on a deck names its `slide`.

The count comes from the writing side: the edit is run into a scratch copy with a unique marker, and the marker is counted in the produced file's own parts — the text the writer wrote, not a reading of it — each edit counted against the state the ones before it left. A count other than one refuses unless `multiple` is set; where the count cannot be established, the call refuses rather than replacing everything.

## Result

A text write answers `Written <n> bytes to <path>` or `Edited <path>: replaced <n> occurrence(s)`. A document action answers with the produced file's name and size and its `[FILE:…]` marker; `pdf_split` lists one marker per produced file.

