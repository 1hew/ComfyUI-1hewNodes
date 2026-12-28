# Load Video - Load a video object from file or folder

**Node Purpose:** `Load Video` selects a video file and returns a VIDEO object that can be consumed by downstream nodes. It supports folder scanning, indexed selection, and frame settings applied during decoding.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `file` | - | STRING | `""` | - | Video file, folder, `.zip` archive, or `archive.zip::member` path. Supports absolute paths and paths relative to the ComfyUI input directory. |
| `frame_limit` | - | INT | `0` | 0-100000 | Maximum output frame count; `0` keeps all frames after other settings. |
| `fps` | - | FLOAT | `0.0` | 0-120 | Target FPS used for resampling; `0` keeps source FPS. |
| `start_skip` | - | INT | `0` | 0-100000 | Number of frames to skip from the start. |
| `end_skip` | - | INT | `0` | 0-100000 | Number of frames to skip from the end. |
| `format` | - | COMBO | `4n+1` | `n` / `2n+1` / `4n+1` / `6n+1` / `8n+1` | Frame-count constraint pattern applied after resampling. |
| `video_index` | - | INT | `0` | -8192-8192 | Selection index when `file` is a folder; supports negative indices via modulo selection. |
| `include_subdir` | - | BOOLEAN | `false` | - | Include subfolders when scanning a folder. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `video` | VIDEO | Video object that decodes frames/audio with the given settings. |
| `filename` | STRING | Filename stem of the selected video. |

## Features

- File or folder input: accepts a single video file or a directory of videos.
- Archive input: reads videos from `.zip` archives; `include_subdir` controls subfolder scanning inside the archive, and `archive.zip::member` selects one member directly. Upload and drag-and-drop accept `.zip` files, stored under `input/1hew_uploads_archives/`.
- Indexed selection: stable path sorting plus modulo selection for robust indexing.
- Frame settings: start/end skip, FPS resampling, format constraint, then frame limit.
- Alpha-aware decoding: prefers RGBA when the source stream indicates alpha support.
- Audio passthrough: decodes an audio stream when present and returns it as part of the video object.
- Preview info line: the line below the preview shows `minutes:seconds:frames current time / duration · fps · width × height` (matching `Save Video`; falls back to `MM:SS.mmm` without fps when fps is unavailable) and updates live during playback; upload status (`uploading...` / `upload failed`) is shown in the same slot. The preview still plays only the single video selected by `video_index`.
- Frame stepping: click the preview picture to focus it, then press `d` for the previous frame and `f` for the next frame (same as `Save Video`); stepping pauses playback and clamps at the first/last frame, and clicking the picture again resumes playback.

## Typical Usage

- Select a clip from a folder and route the VIDEO output into `Save Video`.
- Apply frame trimming and FPS normalization before converting to images.

## Notes & Tips

- When the video container fails to decode via PyAV, decoding falls back to ffmpeg for frames.
- Archive videos are extracted on demand into the `1hew_archive_cache` folder under ComfyUI's temp directory; preview, frame extraction, and download routes also accept `archive.zip::member` references. `__MACOSX`, hidden entries, and system junk files are ignored.

