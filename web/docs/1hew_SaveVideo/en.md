# Save Video - Save a video to disk with optional metadata

**Node Purpose:** `Save Video` saves a VIDEO input into the ComfyUI output or temp directory and returns the saved absolute file path. It optionally remuxes prompt/workflow metadata into the container `comment` field and can generate a preview WEBM when the source contains an alpha channel.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `video` | optional | VIDEO | - | - | Video to save (a single video or a VIDEO list); list items are saved one by one; when absent (unconnected or an empty list) the node finishes with an empty output and clears the preview. |
| `filename` | - | STRING | `video/ComfyUI` | - | Save prefix passed to ComfyUI path generation; typically supports date placeholders (e.g. `%date:yyyy-MM-dd%`). |
| `auto_increment` | - | BOOLEAN | `true` | - | When `true`, creates a new numbered file; when `false`, uses a fixed filename and overwrites it (from the 2nd list item onward `_001`, `_002` suffixes are appended so items do not overwrite each other). |
| `save_output` | - | BOOLEAN | `true` | - | Save to output directory when enabled; save to the temp directory when disabled. |
| `save_metadata` | - | BOOLEAN | `true` | - | Write prompt/workflow metadata into the container `comment` field when enabled. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `file_path` | STRING | Absolute file path of the saved video; one path per line when multiple videos are saved. |

## Features

- List input: the `video` port receives either a single video or a VIDEO list as a whole (such as `Load Zip`'s `video` list); an empty list returns an empty output without writing files and clears the old preview, while a list is saved item by item and returns all previews plus a multi-line `file_path` in one call.
- Output routing: choose output directory or temp directory via `save_output`.
- Container inference: the saved file keeps the source container (`.webm`,
  `.mp4`, `.mkv`) by probing the source stream, so WebM/VP8 inputs are remuxed
  into WebM instead of failing with `'mp4' format does not support 'vp8' codec`.
  Containers that cannot carry the source codecs (e.g. ProRes, MJPEG, AVI) fall
  back to Matroska; trimmed or cropped videos, which must be re-encoded, use
  MP4/H.264.
- Metadata remux: remuxes the saved file with PyAV to write the metadata
  `comment` while keeping streams copied.
- Alpha preview: detects alpha while probing the source (including VP9/WebM with `alpha_mode` metadata), generates a WEBM preview in the temp directory, and preserves the alpha metadata through save/remux; the in-node preview uses a transparent background so alpha displays like the image preview.
- UI preview: renders an adaptive thumbnail grid inside the node for every video saved by the current run, each labeled with a fraction such as `1/3` and a play overlay. When connected to a VIDEO LIST (such as `Load Zip`'s `video` list), all items are shown instead of only the first one. Thumbnails use the first frame as a poster and read dimensions separately, so codecs the browser cannot decode directly still show a cover and `width × height`.
- Single-video view: click any thumbnail to open that video in a view matching the `Load Video` node: auto-playing on loop, no native progress/volume bar, transparent background, click to pause or resume, audio on hover and muted after leaving. Dimensions and timing share a single line directly below the video picture: `current time / duration · fps · width × height` (for example `00:01:01 / 00:10:01 · 24 fps · 1280 × 720`), where time uses `minutes:seconds:frames` (minutes do not wrap; frames are 0-based within that second, e.g. at 24 fps the 25th frame is `00:01:01`); when fps is unavailable it falls back to `MM:SS.mmm` without fps. With the preview focused, press `d` for the previous frame and `f` for the next frame; stepping pauses playback and clamps at the first/last frame. The bottom-right corner shows a clickable `1/3` fraction button (click advances to the next video), the top-right shows `x` to return to the grid, matching the image preview style. `x` and the fraction button only appear when there are multiple videos; arrow keys and `Esc` still work, and a single saved video opens directly with the preview focused (so `d` / `f` work right away) along with its dimensions and timing info.
- Resizable preview: the gallery fills the node's remaining height and recalculates its grid columns as you drag-resize the node; in Nodes 2.0 you can also drag the handle at the bottom of the preview row. The context-menu Hide/Show Preview, Save Video and Copy Frame actions continue to work.

## Typical Usage

- Save upstream decoded/processed videos to output for archiving.
- Enable metadata to keep prompts attached to exported results.
- Use alpha preview to validate transparency workflows in the UI.

## Notes & Tips

- Sources are inspected with PyAV (`get_stream_source()`); component videos
  that would have to be encoded are not probed, so no extra full encode runs.
- Probing, metadata remux and preview encoding use PyAV; no external `ffprobe`
  or `ffmpeg` binary is required.
- Path allocation runs under a lock to keep counters stable under concurrency.
- ComfyUI's core `Save Video` node preview mounts only the first video entry; use this pack's `Save Video` when you need to preview every item in a VIDEO list at once.
