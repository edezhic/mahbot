Everything that writes: plain text and real documents. Fourteen actions — `create`, `replace`, `fill_template`, `docx_edit`, `xlsx_edit`, `pptx_edit`, `pdf_merge`, `pdf_split`, `pdf_rotate`, `pdf_crop`, `pdf_resize`, `pdf_text`, `pdf_image`, `pdf_form_fill`: write Word, Excel, PowerPoint and PDF documents from structured content, fill a copy of a template, edit Word, Excel and PowerPoint documents, and merge, split, rotate, crop, resize, annotate or fill the form fields of PDFs.

One `path` wherever a call has a single input; `pdf_merge` takes several by nature. `create` writes a text file at the given path, or produces a document at the given path (under the documents folder when only a name is given) and never overwrites — a taken name gets a suffix. `replace` edits its target in place. A document action produces a new file and never touches its input.

One replacement vocabulary everywhere a string is found: `old_string`/`new_string` with a single `multiple` flag. A replacement must match exactly once unless `multiple` is set; any other count refuses instead of replacing everything. The count is the writing side's own — text counts the spans it splices, and a document runs the same edit into a scratch copy and counts the replacements in the file that run produced — so it is never a guess over extracted text; where a document's count cannot be established the call refuses.

Document inputs are {{input_location}}, up to {{input_mb}} MB. Password-protected documents are refused; the old binary `.doc`/`.xls`/`.ppt` formats are read-only — readable, not editable or savable here.

{{path_policy}}
