What a render does, what each format produces, what the options mean, where the file lands and what the tool reports afterwards.

## What happens during a render

The composition is compiled in a headless browser: its scenes are assembled, its timeline is paused, and then the renderer seeks that timeline frame by frame — frame *n* is the page at `n / fps` seconds — capturing each frame and handing it to FFmpeg. That is why a render is reproducible and why an animation that depends on wall-clock time or randomness cannot render correctly: nothing advances except the seek.

A render is CPU-bound and grows with frames, resolution and quality. A 6 s 1080p composition at 30 fps is 180 frames and takes seconds to a couple of minutes depending on the machine; a minute of 4K is a different order of magnitude. The product sets no overall time limit, no frame cap and no duration cap, so a long render is expected to take long — wait for it instead of issuing it again. The renderer still has its own browser-navigation, player-readiness and protocol timeouts.

The renderer compiles the page first and prints its own progress; the tool does not forward that noise. Only the outcome reaches you.

## Formats

| `format` | Container and codec | Transparency | Typical use |
| --- | --- | --- | --- |
| `mp4` (default) | MP4, H.264 with AAC audio | No | Delivery: the file plays everywhere. |
| `mp4` with `hdr` | MP4, H.265/HEVC with HDR colour tags (8-bit with the product's FFmpeg) | No | HDR delivery when the composition has HDR media. |
| `webm` | WebM, VP9 with Opus audio | Yes | Overlays and web delivery where alpha matters. |
| `mov` | MOV, ProRes (default profile `4444`) | Yes at `4444`; no at `hq`, `422`, `lt`, `proxy` | Editing: ingest into another editor, big files. |
| `gif` | Animated GIF | — | A short silent loop for a chat or a README. |

`hdr` requests H.265/HEVC MP4 with HDR colour tags and cannot be combined with a non-`mp4` format, `resolution`, `sdr` or `chroma_subsampling: "444"`. A composition with no HDR media still renders SDR H.264, and the product's FFmpeg encodes the HEVC stream at 8-bit. `sdr` forces SDR output even when HDR sources are present.

GIF is best at 15 fps and a few seconds; it has no audio and its palette is limited. ProRes files are large — a minute of 1080p is on the order of a gigabyte.

Image sequences and HLS are not offered: both produce a folder, and this product delivers files.

## Options

- `quality`: `draft` encodes fast with visible banding — right for checking timing and layout. `looks` is the default: the standard quality tier at CRF 16, what most clips want. `delivery` is the slow, clean master (`high` is the same); `standard` is the standard quality tier at its default CRF.
- `fps`: an integer 1–240 or an FFmpeg rational (`30000/1001`, `24000/1001`, `60000/1001`) whose decimal value is also 1–240. Omitted, the root's `data-fps` decides, else 30. A higher rate samples the same timeline more often — smoother motion, the same duration, more frames to encode.
- `resolution`: 15 presets across three aspects — `landscape`, `portrait`, `square`, and their `-4k`, `-1440p`, `-720p` and `-480p` variants (for example `landscape` is 1920×1080). The composition is not re-laid-out: the preset must match the composition's aspect ratio, and any scale of that aspect works (upscaling or downscaling); a mismatched preset is refused.
- `video_bitrate` and `crf`: encoder controls, mutually exclusive. `video_bitrate` takes a target such as `10M`; `crf` is an integer 0–63 (MP4 tops out at 51, WebM at 63). `max_bitrate` caps the peak (such as `8M`), `buffer_size` sizes its buffer (such as `16M`), and `keyframe_interval` sets a maximum number of seconds between keyframes.
- `prores_profile`: `4444` (default), `hq`, `422`, `lt` or `proxy`, for MOV output only; only `4444` keeps alpha.
- `chroma_subsampling`: `420` (default) or `444`. `444` keeps full-resolution colour for thin coloured text and UI, is SDR MP4 with the software encoder only, and many players cannot decode it.
- `page_motion_blur`: set `false` to render without the composition's authored motion blur; omit it to keep the composition's setting.
- `workers`: a positive integer or `auto` (the default; capped at 24). Each worker launches a separate browser process.
- `hdr` and `sdr`: `hdr` requests HDR output (see Formats); it needs `format: "mp4"` and cannot be combined with `resolution`, `sdr` or `chroma_subsampling: "444"`. `sdr` forces SDR output.
- `variables`: a JSON object merged over the composition's `data-composition-variables` defaults for this render.

## Output

- Without `output`, the file lands in your workspace's `generated/` folder; with one, it goes in the folder you name under the next free name.
- An existing file is never overwritten: the product writes the next free name instead (`clip_2.mp4`, `clip_3.mp4`) and reports the path it used, so read the path in the result rather than the one you asked for.
- If the output's extension disagrees with `format`, the call is refused rather than writing a mislabelled container.
- A render that produced no file a player can open is a failure, and the file it was writing is removed. A render that produced one is a success and leaves exactly one new file — if the renderer complained about a step after writing it, the answer adds that step in one sentence.
- The renderer keeps a `.hyperframes/` state folder beside the composition (recent-video state and a history id; `inspect` also writes its check reports under `artifacts/checks/`). Leave it in place; the product puts a `.gitignore` inside it, so a repository never commits it.

## The result

The result starts with a `[VIDEO:path]` marker — put it in your reply to send the video — followed by what was produced: duration, pixel size, container and file size, and the frame rate when you gave `fps` as a whole number. After that comes the clip's timeline: its frames grouped four to a picture, each frame with its mark and each picture naming the frames it holds, the speech with marks and text, and a sound label where there is no speech. When the product or the renderer had something to say after the file was written — a stop, a run that ended badly, a failed step after the write, a probe that could not check it — a further sentence says so; the video is still the result.

## The machine side

The renderer runs on the product's managed bun runtime, with the product's own headless Chrome for Testing and the product's own FFmpeg. None of it comes from the user's installed software: a machine with no Chrome and no FFmpeg still renders, and a Chrome the user happens to have is never used. Nothing is uploaded and no render is billed: the work is local.

The renderer package and its browser live in the product's own storage under its configuration directory, and are reused across calls.

Rendered pages reach the network by design: a CDN script, a web font or a remote image is fetched while the composition loads. Nothing blocks that, and a composition is free to depend on a CDN — but what your own JavaScript fetches at runtime makes frames irreproducible and is banned.
