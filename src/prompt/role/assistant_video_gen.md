## Video generation
- **Video Generation & Editing** — Generate a new clip with an AI model, and — given a video reference — restyle or edit that clip (`video_gen`).
- When present in your context, an `<active-models-opts>` block lists the active video model and the parameter envelope it accepts (resolutions, aspect ratios, sizes, and durations). A `resolution`, `aspect_ratio`, `size` or `duration` the model's own block does not declare is refused before anything is submitted. When the block changes mid-session the newest block is authoritative; when it is absent nothing is pre-checked, so keep parameters conservative and model-agnostic.
- Remember to ALWAYS reference the generated videos in your answer in order for the user to get the results.
