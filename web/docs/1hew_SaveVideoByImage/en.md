# Save Video by Image - Encode an image batch into a video

**Node Purpose:** `Save Video by Image` encodes an IMAGE batch as video frames and optionally muxes an AUDIO input. It returns the saved absolute file path and provides a UI preview entry. For alpha sequences, it uses WEBM (VP9) for preview, and can also export a high-quality MOV (ProRes) when saving to the output directory.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `image` | optional | IMAGE | - | - | Image batch interpreted as frames in time order; a list output (such as `Load Zip`'s `image`) is received whole and merged into one video (mismatched sizes are padded to the largest width/height); when absent, an empty list or a zero-length batch, the node passes through with an empty output. |
| `audio` | optional | AUDIO | - | - | Optional audio input; muxed into the output when provided. |
| `fps` | - | FLOAT | `8.0` | 0.01-120.0 | Frame rate used when writing the video. |
| `filename` | - | STRING | `video/ComfyUI` | - | Save prefix passed to ComfyUI path generation; typically supports date placeholders (e.g. `%date:yyyy-MM-dd%`). |
| `auto_increment` | - | BOOLEAN | `true` | - | When `true`, creates a new numbered file; when `false`, uses a fixed filename and overwrites it. |
| `save_output` | - | BOOLEAN | `true` | - | Save to output directory when enabled; save to the temp directory when disabled. |
| `save_metadata` | - | BOOLEAN | `true` | - | Write prompt/workflow metadata into the container `comment` field when enabled. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `file_path` | STRING | Absolute file path of the saved video. |

## Features

- Frame pipeline: streams raw frames to `ffmpeg` via stdin for video writing.
- List input: the node receives list outputs whole, so an image list from `Load Zip` and similar upstreams is merged in order into a single video instead of saving one single-frame video per image; an empty list passes through without aborting the workflow.
- Audio muxing: converts the AUDIO input to a temporary WAV and muxes it into
  the output.
- Even-size alignment: ensures width/height are even for stable video writing.
- Alpha-aware outputs:
  - When frames include alpha: exports WEBM (VP9 + yuva420p) by default.
  - When frames include alpha and `save_output=true`: exports a preview WEBM to
    temp and a MOV (ProRes 4444) to output.
- Metadata embedding: writes prompt/workflow JSON into the `comment` field.
- UI preview: uses the same single-video preview style as `Save Video`: a line below the picture shows `minutes:seconds:frames current time / duration · fps · width × height`; auto-loops, click to pause/resume with sound, audio on hover and muted after leaving; a single video result focuses the preview automatically so `d` / `f` step to the previous/next frame right away (also works after clicking the picture); alpha sequences preview over a transparent background. The context-menu Hide/Show Preview, Save Video (downloads the MOV export for alpha sequences) and Copy Frame actions remain available.

## Typical Usage

- Encode a generated frame batch into an MP4 for sharing.
- Encode an RGBA sequence with transparency; use preview WEBM for playback and
  MOV (ProRes) for high-quality export.
- Attach an audio track to the video output for final delivery.

## Notes & Tips

- The node calls `ffmpeg` for video writing and muxing.
- When `audio` is provided, an intermediate WAV is created in temp and removed
  after video writing completes.
