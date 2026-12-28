# Video to Image - Extract image and video metadata

**Node Purpose:** `Video to Image` extracts image frames, audio, FPS, and frame count from a ComfyUI `VIDEO` object (a single video or a video list), returning one list entry per video.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `video` | optional | VIDEO/LIST | - | - | Input ComfyUI video object or video list (e.g. `Load Zip`'s `video` output). |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE_LIST | Image frame batch for each video, in input order. |
| `audio` | AUDIO_LIST | Audio data for each video. |
| `fps` | FLOAT_LIST | Frame rate for each video. |
| `frame_count` | INT_LIST | Number of image frames batch for each video. |

## Features

- Extracts image frames without decoding the video again.
- Preserves the image batch, audio data, and frame rate provided by the video object.
- List batching: `video` accepts a single video or a list; every output is a list aligned one-to-one with the input, and an empty list or unconnected video returns four empty lists.
- A single video now emits a one-item list; non-list downstream nodes auto-map per item, matching the old single-video behavior.
- When a video has no valid frames, its `image` is `None` and `fps` / `frame_count` are `0.0` / `0`.

## Typical Usage

- Connect `Load Video` to `Video to Image` to process video frames with image nodes.
- Connect `URL to Video` to `Video to Image` to extract frames from a downloaded video.
- Use `fps` and `frame_count` for timing and batch-size calculations.

## Notes & Tips

- The input must be a ComfyUI `VIDEO` object with a `get_components()` method.
- The node does not change the frame rate, frame selection, or image format.
- Audio can be unavailable for videos without an audio stream.
