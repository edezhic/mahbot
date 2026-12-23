HyperFrames renders an HTML page to video by seeking a paused timeline frame by frame and encoding the frames with FFmpeg. Frames are reproducible frame by frame: each frame is a function of timeline time and fps, and nothing is uploaded anywhere — the renderer, its browser and its FFmpeg are the product's own.

You do not run the renderer yourself — there is no `hyperframes` command to call. This tool is the whole interface: author the composition as a file in your workspace, then `render` it.

The instruction text below is mahbot's own; it follows the guidance HyperFrames publishes (HyperFrames, heygen-com/hyperframes, Apache-2.0) and is not the vendor's text.

## The composition

A composition is an ordinary HTML document whose root element carries `data-composition-id`, `data-width`, `data-height` and `data-duration`. Everything visible lives in that root; the video is exactly `data-duration` seconds long — overrun is cut, an early end holds the last frame.

Each timed element is a clip: `class="clip"` with `data-start` and `data-duration` in seconds, local to the file that declares it. A clip shows over `[start, start + duration)` — an end state placed exactly on the end is never rendered, so land the final state a frame before it.

Every composition builds one paused timeline and registers it under its own id, after its tweens:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.14.2/dist/gsap.min.js"></script>
    <style>
      html, body { margin: 0; width: 1280px; height: 720px; overflow: hidden; background: #0b1020; }
      #root { position: relative; width: 100%; height: 100%; }
      #title { position: absolute; left: 80px; top: 260px; color: #fff; font: 700 96px sans-serif; }
    </style>
  </head>
  <body>
    <div id="root" data-composition-id="main" data-start="0" data-duration="6"
         data-width="1280" data-height="720">
      <h1 id="title" class="clip" data-start="0.3" data-duration="5.2">Hello</h1>
    </div>
    <script>
      const tl = gsap.timeline({ paused: true });
      tl.fromTo("#title", { opacity: 0, y: 40 },
        { opacity: 1, y: 0, duration: 0.5, ease: "power3.out" }, 0.3);
      window.__timelines["main"] = tl;
      tl.seek(0);
    </script>
  </body>
</html>
```

A longer video is a project folder: `index.html` as the root composition, scene files under `compositions/`, media and fonts under `assets/`. A scene file wraps its style, markup and script in `<template>` and is mounted from the root by `data-composition-src`, with the host, the scene root and `window.__timelines[...]` all sharing the same id.

## Editing an existing recording

Copy the recording into the composition's project folder (`assets/recording.mp4`) and reference it by that relative path — never a link that expires or needs a login.

Lay the recording out as segments, one `<video>` each: `<video class="clip" src="assets/recording.mp4" muted playsinline data-start="0" data-duration="4.5" data-media-start="12"></video>`. `data-start` is where the segment sits on the output timeline, `data-duration` is how long it shows, `data-media-start` is the in-point into the recording — a cut is the gap between two segments, a trim a shorter `data-duration` or a later `data-media-start`.

Retime a segment with `data-playback-rate`, a constant source-speed multiplier, or along a speed ramp with a `rate` lane in `data-automation` (see below).

Sound is its own `<audio id="music" src="assets/music.mp3" data-start="0" data-duration="30" data-media-start="0">`, with its own start, duration and in-point, so music or voice sits on a separate track from the picture; a segment that keeps its own sound carries `data-has-audio="true"` instead of `muted`.

Titles and overlays are their own `.clip` elements, above the picture in paint order (`z-index`).

The root's `data-duration` is the finished length. To move or scale a video, animate a wrapper around it, not the video itself.

## Sound, speed and look

- **Speed ramps**: `data-automation` is a JSON envelope on a `<video>` or `<audio>`: `{"version":1,"lanes":[{"target":"rate","points":[{"t":0,"v":1},{"t":2,"v":0.4}]}]}`. `t` is seconds from the clip's start and `v` is 0.1–10 (0.85–1.15 for speech); a `rate` lane overrides `data-playback-rate`.
- **Level and fades**: `data-volume` is gain (`1` is 0 dB, up to `3.98` is +12 dB), and `data-fade-in` / `data-fade-out` are linear edge fades in seconds. A `volume` lane in `data-automation` shapes ducking and envelopes and multiplies `data-volume`, so write a clip's level in one of them. A lane holds its first value back to the clip's start and its last value to its end; `curve` (−1 to 1) bends the segment leaving a point.
- **Audio effects**: `data-fx-chain` is a JSON chain of nodes applied in signal order, e.g. `{"version":1,"nodes":[{"type":"highpass","id":"n1","params":{"frequency":80}},{"type":"limiter","id":"n3","params":{"limit":-1}}]}`. Effects include `gain`, `highpass`, `lowpass`, `peaking`, `lowshelf`, `highshelf`, `compressor`, `limiter`, `gate`, `saturate`, `delay`, `reverb`, `chorus`, `phaser` and `bitcrush`; an `id` is what an `fx.<nodeId>.<param>` automation lane targets, and `enabled: false` bypasses a node.
- **Colour grading**: put `data-color-grading` on a `<video>`, `<img>` or `<canvas>`, e.g. `data-color-grading='{"preset":"warm-daylight","intensity":1}'`. It grades the whole element in SDR.
- **Shader transitions**: declare them from script with `HyperShader.init(...)` or `window.__hf.transitions`; the renderer recognizes both. A palette fill on the composition root is dropped when the video uses shader transitions or HDR media, so put the background on a full-bleed child.
- **Captions**: one sub-composition host with `data-track-kind="captions"` holds every caption group. `transcribe` returns the transcript text to build the groups from; keep one group visible at a time and keep captions inside the safe area.
- **Motion blur**: opt in with `data-motion-blur="on"` on the composition root; `data-motion-blur-shutter` sets the shutter angle in degrees (0–720, default 240), `data-motion-blur-events="on"` runs timeline callbacks while blur looks for movers, and `data-motion-blur="off"` opts a subtree out. `render` with `page_motion_blur: false` renders without the composition's blur.

## The three rules that break renders

1. **Everything visible is a function of timeline time.** No `Date.now()`, no unseeded `Math.random()`, no `setTimeout`, no `repeat: -1`, no network fetches at runtime, never `play()`, `pause()` or seek media. A frame must be reproducible from its timestamp alone.
2. **Register the timeline.** A composition (and every scene) that does not set `window.__timelines[<data-composition-id>]` makes the render poll for 45 s and then show static frames. A genuinely still composition declares `data-no-timeline` on its root instead.
3. **Animate what the renderer owns.** Never tween `display`, `visibility` or `autoAlpha` on a `.clip` — animate a child. Never put a CSS `transform` on an element GSAP transforms. Give every `<audio>` an `id`; a timed `<video>` needs `data-has-audio="true"` or `muted`; time a `<video>` or its wrapper, never both.

`data-track-index` is a Studio lane only: the render never reads it, and paint order is CSS `z-index`. Tracks do not prevent overlap.

Fonts: a family installed on the machine resolves by name, and so do the families the renderer bundles (`action: "reference"` → `topic: "authoring"` lists them, and says which are only fetched from Google at render time). Any other family needs an `@font-face` pointing at a file in the composition's own `assets/fonts/`: a name alone is fetched from Google when the render reaches it, which needs a working connection. Asset paths are relative to the composition file (`assets/logo.png`), never absolute.

Rendered pages do reach the network — a CDN script, a web font, a remote image is fetched while the page loads. That is normal and allowed; only runtime *fetches driven by your JavaScript* are banned, because they make frames irreproducible.

## Rendering

`render` takes the composition — a path to an `.html` file, or a project folder holding `index.html` — and an output file. Options:

- `format`: `mp4` (H.264/AAC, the default), `webm` (VP9/Opus, supports transparency), `mov` (ProRes; the default `4444` profile keeps alpha, `hq`/`422`/`lt`/`proxy` drop it), `gif`.
- `quality`: `draft` (fast iteration), `looks` (default: the standard quality tier at CRF 16), `delivery` (slower, clean master; `high` is the same), `standard` (the standard quality tier at its default CRF).
- `fps`: an integer 1–240 or an FFmpeg-style rational such as `30000/1001` whose value is also 1–240; defaults to the root's `data-fps`, else 30.
- `resolution`: one of 15 presets — `landscape`, `portrait`, `square`, and their `-4k`, `-1440p`, `-720p` and `-480p` variants. The preset must match the composition's aspect ratio; any scale of that aspect works (upscaling or downscaling), and a mismatched preset is refused.
- `video_bitrate` (such as `10M`) or `crf` (integer 0–63): mutually exclusive encoder controls. `max_bitrate` and `buffer_size` cap peaks; `keyframe_interval` sets the maximum seconds between keyframes.
- `prores_profile`: `4444` (default), `hq`, `422`, `lt` or `proxy` for MOV. `chroma_subsampling`: `420` (default) or `444` for SDR MP4.
- `page_motion_blur`: set `false` to render without the composition's authored page motion blur; omit it to keep the composition's setting.
- `workers`: a positive integer or `auto` (default, capped at 24).
- `hdr`: requests HDR output — H.265/HEVC MP4 with HDR colour tags. It needs `format: "mp4"` and cannot be combined with `resolution`, `sdr` or `chroma_subsampling: "444"`. A composition with no HDR media still renders SDR H.264, and the product's FFmpeg encodes the HEVC stream at 8-bit. `sdr` forces SDR.
- `variables`: a JSON object of render-time values merged over the composition's `data-composition-variables` defaults.

A render produces exactly one file. A frame count follows from duration and fps (6 s at 30 fps is 180 frames); a minute of 1080p is a normal size, and the work grows with resolution, fps and quality.

The product sets no overall time limit on a render, and a long one is not a stalled one. Do not re-issue a render because it is slow — wait for it. The renderer still has its own readiness and protocol timeouts, and the product can stop a run that overruns the machine's memory; either is reported as a failure rather than as a broken composition.

## Audio and media actions

- `inspect`: runs the full validation gate — lint, runtime, layout, motion, contrast, craft and audio — without rendering, and reports findings with a code, message and fix.
- `timeline`: prints the project's tracks and clips as text.
- `transcribe`: transcribes speech locally from an audio or video file and returns a summary line and the transcript text. It uses the renderer's local speech runtime and model.
- `tts`: synthesizes speech locally from text to a WAV file; it needs a system Python 3 with the `kokoro-onnx` and `soundfile` packages.
- `audio`: analyzes an audio or video file for kind, moments, onsets, loudness, silence and envelope.
- `normalize_audio`: sets one clip's `data-volume` to an LUFS target or matches a reference clip's loudness; `write: false` reports the gain without changing `index.html`.
- `remove_background`: cuts a subject out of a video or image to a transparent WebM, ProRes 4444 MOV or PNG.

A long `timeline`, `transcribe`, `audio` or `normalize_audio` answer is shortened to its head and tail with the omitted character count.

## Before you deliver

When the work uses existing footage, establish what that footage is and choose the way of selecting pieces that fits it — source footage is not automatically a clean take. Before delivering a render, check it as far as the material allows and fix what you find; where a check could not be made, say so — never claim a check you did not make. Deliver one finished file as the result, not a series of drafts.

## When a render fails

Run `inspect` first: it runs the full validation gate — lint, runtime, layout, motion, contrast, craft and audio — without rendering, and reports findings with a code, a message and a fix. Most failures are one of: a missing `data-width`/`data-height` on the root, an unregistered timeline, a clip whose slot ends past the root duration, or a scene whose host id differs from the scene's.

Then read what the tool says. A failed render carries the renderer's own code and message and keeps its `hint:` line — read the hint, which names the cause and the fix. It also names the piece that is missing — the renderer package, its browser, the product's FFmpeg — rather than a command to run. A failure that names the composition itself is about your HTML; a failure that names the file the render wrote is about the machine.

What decides a render is the file: one you can play is a success whatever the renderer's exit status or printed failure said, and no such file is a failure with the renderer's own diagnosis. Anything the product or the renderer had to say after the write — a stopped run, a run that ended badly, a failed step after the file, a probe that could not check it — is named beside the video, and the video stands.

Nothing half-written is left behind: a failed render removes the file it was writing.

## What this tool does with files

- It reads the composition under your own access level, and writes only where you ask — inside your workspace, or anywhere for the administrator's assistant. What the composition itself refers to — a script, an image, a font — is fetched by the renderer's browser while the page loads: a relative path resolves inside the composition's own folder, and a remote URL is fetched from the network. The page is served to that browser from a loopback address rather than from the file system, so a reference to a local path outside the folder being served does not resolve.
- An output path is never overwritten: if the name is taken, the product picks the next free one (`clip_2.mp4`) and reports the path it actually wrote. A folder that does not exist yet is created for it.
- A render leaves a `.hyperframes/` state folder beside the composition; it is the renderer's own bookkeeping and also holds the reports `inspect` writes under `artifacts/checks/`. The product puts a `.gitignore` inside it so a repository never commits it — leave it in place, and do not delete it while a render is running.
- Only single-file formats are produced. Image sequences and HLS playlists are not offered: their output is a directory, which this product does not deliver.

Deeper detail: `action: "reference"` with `topic: "authoring"` (composition format, attributes, scenes, media, variables), `"rendering"` (pipeline, formats, quality, frames, output rules) or `"troubleshooting"` (check findings and failure classes).
