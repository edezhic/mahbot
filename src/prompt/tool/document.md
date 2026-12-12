Create, edit and render documents: write a new .docx/.xlsx/.pptx/.pdf, fill a user's own sample, edit an existing Office file, change a PDF's pages, and render an SVG, a page of a PDF or of a Word, Excel or PowerPoint document, an HTML file or an http(s) address into a PNG. Pass `action` and that action's own arguments — every action is a fixed operation over the values you pass. Every `path` is {{input_location}}.

**The input is never modified.** Each call writes a new file into the workspace's `generated/` directory, whose name the tool owns — `file_name` is only a base name. Name every produced file in your reply with `[FILE:path]`, except a rendered picture: that one is named with the `[IMAGE:…]` marker its answer carries, because a PNG named with the file marker arrives as a document rather than a photo. The media sweep removes generated files that no session mentions. An input may be up to {{input_mb}} MB, except `render`'s, which are held to 10 MB.

The answer reports what it wrote and names every loss it found.

An Office page is drawn whole, because there is no per-page drawing for Office yet, so a page of a large document costs the document.
