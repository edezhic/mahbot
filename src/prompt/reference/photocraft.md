# photocraft — reference

Deterministic image editing, not generation: the engine applies its own commands to pixels you already have — layered editing with styles, masks and groups, adjustments, filters, geometry, crop, perspective and content-aware work, type, paths, selections and timeline operations, format conversion across a wide range of formats, folder batches, recorded actions and inspection.

## Actions

- `action` — one of `reference`, `commands`, `inspect`, `run`, `batch`, described below.
- `action: "reference"` — returns this document: every action and field, formats, export options and examples.
- `action: "commands"` — the engine's full command registry: each command's id, label and menu path. Menu categories include Layer, Filter, Edit, Image, Type, File, Select and View, and many commands have no menu path. Without `filter` the answer is a plain-text catalogue; with `filter` it is a JSON array of rows with keys `disabledReason`, `enabled`, `id`, `label`, `menu`, `needsDocument`, `params` and `shortcut`, and each match's `params` documents its parameters (names, ranges, defaults, result shape). In a headless registry lookup, a row that needs a document has `enabled: false` with `disabledReason: "no document open"` (or `"no document"` / `"no active layer"`): that is expected and does NOT mean the command cannot run in a chain. A broad filter drops whole commands and says how many it left out — narrow the filter rather than guessing at a cut-off row.
- `action: "inspect"` — one file's size, colour mode, depth and layer tree as JSON, with a `format` field the product adds from the file name (the engine's own report carries none). Run it first on a format you have not fed the engine before. `detail` adds every text run and paragraph run, anti-aliasing and full layer-effect settings. A heavily layered document keeps its size, mode and depth and cuts the layer tree to the layers that fit, counting the rest; a report too large to capture at all says so in a plain-text note and keeps only the format the file name gives.
- `action: "run"` — `input`, an optional `chain`, `output`, export options and PDF import options. Steps run in order against the one open document, then it is saved. `params` is optional, and an empty `chain` is a plain open-and-convert. With no `input` at all, pass `canvas` instead — the new document's own parameters, like `{"width": 800, "height": 600}` — and the chain starts from a canvas created from nothing. An `output` file that already exists is refused; missing parent folders are created. With no `output`, a fresh file is written into `generated/` (see Output). When `format` is given and `output` is too, the output's extension must match it (case-insensitive), or the call is refused; with no `output`, the fresh name uses the `format` extension.
- `action: "batch"` — applies one `chain`, one `format` conversion or one `actions` file to every file in an `input` folder, written into an `output` folder that must be new or empty. Name `chain` or `actions`, never both; `action_name` (CLI `--action-name`) names one action of an `actions` file and needs `actions`. A batch needs at least one of `chain`, `format` or `actions` — with none, every file would be copied under a new name. `actions` is an existing actions file: a Photoshop Actions file (`.atn`), an `actions.json` set (with `action_name` naming which action of the set to play), or a droplet. With no `chain` or `actions`, `format` converts every file into that format, which is how a folder of HEIC photographs becomes PNG. `quality` (1-100) sets the lossy quality, and TIFF output keeps its layers — naming `tif` or `tiff` in `format` does that on its own, while `tiff_layers` keeps them in a folder of TIFFs written without a `format`. `recursive` includes subfolders, with every result written flat into `output` (a later file of the same name replaces an earlier one); `naming` names each result with tokens such as `{name}`, `{serial}`, `{date}` and `{ext}` — the result's extension is appended only when the template includes `{ext}`, so a template without it writes extension-less names; `start_serial` (1-4294967295) sets the first serial number; `stop_on_error` stops after the first failed input; `error_log` writes failed inputs and reasons to the text file you name, replacing any file already there. PDFs are skipped by `batch`.

## Chain steps

The `chain` is a JSON array, one object per step: `{"command": "filter.sharpen.smartSharpen", "params": {"amount": 80}}`. Each step's `command` is an engine command id; `params` is its optional parameter object.

Order matters: a filter needs an active pixel layer, so create adjustment layers last — once one is created it becomes the active layer and a following filter fails.

Everyday jobs, as chains:

- Colour and tone: `image.adjustments.levels`, `layer.newAdjustmentLayer.curves` (`{"points": [[0,0], [64,48], [192,212], [255,255]]}`), `layer.newAdjustmentLayer.hueSaturation` (`{"saturation": -100}` desaturates), `layer.newAdjustmentLayer.vibrance`, `image.adjustments.invert`.
- Sharpen: `filter.sharpen.smartSharpen` — `{"amount": 80}` also applies its own radius and noise reduction, which the result JSON names.
- Crop, resize and rotate: filter the registry for `crop` or `rotate`; resize is `image.imageSize`. The ids carry their menu path, so the document-wide ones start with `image.`.
- Perspective: `edit.perspectiveWarp` (`{"planes": [{"src": [[x,y], …], "dst": [[x,y], …]}]}`) and `image.perspectiveCrop` (`{"corners": [[x,y], …]}`) correct perspective; both take corner coordinates in document pixels.
- Content-aware work: `edit.contentAwareFill` fills a selection from its surroundings, `paint.contentAwareMove` moves selected content, and `edit.contentAwareScale` resizes with content-aware scaling.
- Layers, groups, masks and styles: `layer.new.layer`, `layer.new.group`, `layer.duplicate`, `layer.groupLayers`, `layer.layerMask.revealSelection`, `layer.vectorMask.fromPath`, `layer.createClippingMask`. `layer.newAdjustmentLayer.*` creates adjustment layers; the result JSON names the created layer.
- Type, paths and selections: `type.create`, `type.edit`, `type.setStyle`, `select.rect`, `select.subject`, `select.colorRange`, `path.set`, `path.toSelection`.
- Timeline: `timeline.create` (`{"duration": 30, "fps": 30}`), `timeline.setFrame`, `timeline.setProps`, `timeline.info`.
- Format conversion, HEIC included: name the extension you want in `output` (or `format`).
- A look to reuse: `file.export.colorLookupTables` writes a `.cube` from the document's adjustment layers.

A file parameter inside a chain — a watermark, a placed layer — is resolved by the engine against its own working directory (the product's install root), not the caller's workspace, so give an absolute path for any file a command parameter names.

## Export options

`run` and `batch` take the same export options (and `convert` uses them internally):

| Field | Values | Meaning |
|-------|--------|---------|
| `format` | writable extension | Output format extension: names a fresh `generated/` output's extension; with an `output`, its extension must match. With a batch and no `chain`/`actions`, the conversion format. Must name a writable extension. |
| `quality` | 1-100 | JPEG or WebP quality. A WebP written with a quality is lossy; without one it is lossless. |
| `metadata` | `all`, `none`, `scrub` | `all` (default) keeps XMP, text and EXIF; `none` omits XMP and text; `scrub` also omits EXIF and any resolution stored in EXIF. `scrub` requires a flat raster output; PSD, PSB and `.pcraft` otherwise keep their XMP. ICC profiles follow the engine's usual rules. Some exporters warn and drop fields they cannot carry — a palette PNG, for example, drops text metadata. IPTC is dropped. Do not assume metadata passes through every export unchanged. |
| `tiff_layers` | bool | Keep layers in TIFF output (Photoshop layer data); TIFF output is flat without it. Naming `tif`/`tiff` in `format` or as the output extension keeps them anyway. |
| `tiff_compression` | `none`, `lzw`, `zip` | Compress TIFF output; `none` is the default. |
| `tiff_transparency` | `on`, `off` | TIFF Save Transparency: `on` keeps transparency ahead of any alpha or spot channels; `off` composites the image over white. Without it, transparency is kept unless the document has alpha or spot channels. |
| `tiff_pyramid` | bool | Also write a TIFF image pyramid: half-size copies after the full image. |
| `tga_bits` | 24, 32 | A TGA's bits per pixel: 32 writes the alpha channel (or else the transparency) as its alpha, 24 none. Without it: 32 with an alpha channel or transparency, else 24. |
| `dpx_bits` | 8, 10, 12, 16 | A DPX's bits per sample. Without it: 8 for an 8-bit document, else 16. |
| `dds_compression` | `none`, `bc1`, `bc2`, `bc3` | A DDS texture's compression: `none` (uncompressed, default), `bc1` (DXT1), `bc2` (DXT3) or `bc3` (DXT5). |
| `dds_mipmaps` | bool | Also write a DDS texture's full mip chain. |
| `jpeg_format` | `baseline`, `optimized`, `progressive` | A JPEG's scans. `baseline` is the default; `optimized` fits Huffman tables to the image (RGB is written 4:2:0 and keeps the standard tables, so only Gray and CMYK shrink); `progressive` writes progressive scans. |
| `pcraft_full_composite` | bool | Request the flattened document at its canvas size in `.pcraft` output as `composite/full.png`; check the manifest's `full_composite` member. |
| `no_maximize_compatibility` | bool | A layered PSD/PSB stores Photoshop's white placeholder instead of the merged image (Maximize Compatibility off): a smaller file and a faster save, but readers that show only the merged image see white. Bitmap, Indexed Color and Duotone documents still write the real image. |
| `gpu` | bool | `true` prefers GPU rendering, falling back to CPU when unavailable or unsupported; `false` forces CPU rendering. |

## Formats

The engine writes 42 extensions: `png`, `apng`, `jpg`, `jpeg`, `jpe`, `jfif`, `webp`, `gif`, `bmp`, `dib`, `tga`, `icb`, `vda`, `vst`, `ico`, `pnm`, `pbm`, `pgm`, `ppm`, `pam`, `pfm`, `dds`, `qoi`, `exr`, `hdr`, `fits`, `fit`, `fts`, `dpx`, `jxl`, `jls`, `cin`, `iff`, `lbm`, `ilbm`, `pdf`, `tif`, `tiff`, `psd`, `psb`, `ora`, `pcraft`.

`jxl` is write-only: writing works, but reading fails ("JPEG XL support isn't included in this build"). `jls` is read and write. ORA writes RGB or Grayscale documents; PDF writes RGB, Grayscale, CMYK and Multichannel documents. An indexed document must be converted first, and PDF output is flattened.

Read-only inputs can be opened, edited and saved to another format, but not written back: HEIC/HEIF, SVG, PCX, XPM, JP2, DICOM, camera raw formats, Affinity (`.afphoto`, `.afpub`), Krita (`.kra`), GIMP (`.xcf`), Paint.NET (`.pdn`), Adobe Illustrator (`.ai`) and DXF (`.dxf`). AVIF is neither read nor written in this build ("Avif: decoding is not available for this format"). A fresh output for a read-only input, or for one with no extension, becomes `.png`; name `output` to write another format.

PDF input: `run` opens PDFs at 300 dpi by default and imports all pages; `pdf_dpi` sets the resolution and `pdf_pages` selects pages, 1-based, as `"3"` or `"2-7"`. Both are refused unless `input` names a `.pdf` file. A chained `run` with PDF import options imports the PDF into a temporary `.pcraft` document first, then runs the chain on it. `batch` skips PDFs.

## Output and no-overwrite

A generated file keeps the input's format when it is writable, so a layered document stays layered; an input the engine only reads, or one with no extension, becomes `.png`, and so does a canvas created from nothing; `format` sets the fresh output's extension.

`run` refuses an `output` that already exists and leaves it untouched, and creates missing parent folders for a new output; `batch` refuses an `output` folder that is not empty and creates a missing one. The vendor's in-place mode is never used. The no-overwrite guarantee covers the output file or folder the tool produces: a chain command that itself writes files (such as `file.export.colorLookupTables`) writes where it is told, and `error_log` replaces the file you name.

## Layers and metadata

The native `.pcraft` format, PSD, PSB and TIFF keep layers and layer styles; PNG and JPG export flattens, and the engine says so.

EXIF, XMP and ICC are carried by default through an open-and-save, subject to the `metadata` option and to what each exporter can carry: some exporters warn and drop fields they cannot hold (palette PNG dropping text metadata is one example), and IPTC is dropped in every format. Document-level XMP fields — title, author, keywords, copyright — are written by `file.fileInfo`, which also reads a camera's EXIF back; camera EXIF itself is read-only.

## Batch answers

A `batch` writes into a folder that is new or empty, and its answer opens with how many files were written and then lists them; a count the folder could not be read in full for is stated as a floor ("at least"), and a folder that could not be read at all says that rather than counting nothing, so a short read is never passed off as the count. A long list is cut to its first and last lines with a count of the ones left out, so a file it does not name was still written; the per-file lines are kept where they fit, and every file it failed on is named with its reason.

The engine's per-file warnings are collapsed to one line per kind, `warning (<n> lines): <what it says>` (`(1 line)` for a single one), where the count is how many warning lines of that kind it printed — one per file, so it reads as the number of files affected; a warning naming a per-file value shows `N` in its place, and the numbers every file agreed on are kept. The engine's own succeeded and failed counts are kept however long the batch, and every file it failed on is named with its reason — a batch with more failures than one answer can hold says how many more there were, so read the counts before reporting a batch's outcome. A batch that stops partway keeps the files it already wrote and says how many there are; `error_log` writes the failed inputs and reasons to the text file you name, replacing any file already there, and `naming` decides each result's name with `start_serial` as its first serial number.

## Result

A `run` answers with the output path: an `[IMAGE:path]` marker only for png, jpg, jpeg and webp outputs, and a `[FILE:path]` marker for every other format, including other picture formats. A `batch` answers with the count and the files written. `commands` without `filter` is plain text and with `filter` is JSON; `inspect` is JSON, with a plain-text note keeping the format when the capture was too large.
