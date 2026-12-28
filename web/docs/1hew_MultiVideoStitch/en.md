# Multi Video Stitch - Stitch Videos End to End

**Node Purpose:** Multi Video Stitch concatenates multiple videos end to end. Every `video_X` port accepts either a single video or a VIDEO list (such as `Load Zip`'s `video` output); lists are stitched item by item per batch index and returned as a VIDEO LIST. Every segment is first aligned to one target size with crop, pad or stretch, so videos with different resolutions can be stitched together. The target size comes from the optional get_video_size reference video, or from the first segment of that batch item when it is not connected.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| fps | - | STRING | video_1 | video_N / vN / a number | Output frame rate. video_1 (default) reuses the first segment frame rate; video_2 / v2 / v_2 target that segment; a number like 8 or 29.5 sets an explicit rate. |
| fit | - | COMBO | pad | crop / pad / stretch | Size alignment mode. |
| pad_color | - | STRING | 1.0 | color name/HEX/RGB/transparent/edge/average/extend/mirror | Padding color or strategy used by pad; empty or transparent outputs RGBA with transparent padding (3-channel segments expanded to 4 channels). |
| video_1 | optional | VIDEO | - | - | First segment or VIDEO list (such as Load Zip's video output); extra segments arrive through the dynamic video_2...video_N ports. |
| get_video_size | optional | VIDEO | - | - | Reference video or list; its width/height become the target size. Pinned below every video port; lists align by batch index and a single reference broadcasts to every batch item. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| video | VIDEO LIST | Batch of videos: item i is the single video formed by stitching each port's i-th video in port order; a single-video input still returns a one-item list. |

## Features

- Dynamic segments: collects video_* inputs by numeric suffix so video_1, video_2, ... keep their order.
- List batching: every video_x port accepts a single video or a VIDEO list with no extra port required. The batch size is the longest list; length-1 ports broadcast to every batch item and lists between 2 and the batch size are tiled cyclically (the same broadcast rule as Multi Image Stitch). Output item i only stitches each port's i-th video, e.g. video_1=[a,b,c] with video_2=d yields [a+d, b+d, c+d].
- Empty inputs: no valid videos or an empty list returns an empty list, instead of ComfyUI's per-item mapping hitting v[-1] and raising IndexError on an empty list.
- Target size: get_video_size wins when connected (using its matching or broadcast index for lists), otherwise the first valid segment of that batch item defines the size.
- Fit modes: stretch resizes directly; crop scales to cover then center-crops; pad scales to fit then pads with pad_color.
- Padding strategies: explicit colors plus extend, mirror, edge and average.
- Transparent padding: an empty pad_color (or transparent) outputs RGBA (WebM/VP9) with opaque content and (0,0,0,0) padding; 3-channel segments are expanded to 4 channels.
- Frame rate: video_1 (default) follows the first segment; video_N / vN / v_N reuse another segment's rate; a numeric fps is used directly and every segment is resampled to it while keeping its duration; each batch item resolves its own frame rate, so list items may differ.
- Alpha: if any segment has alpha, all segments are promoted to RGBA and the result is written as WebM/VP9 so the bundled encoder can carry alpha where it is supported; otherwise MP4/H.264.
- Audio: segments with audio are resampled and concatenated, missing tracks become silence so the timeline stays aligned; a video without any audio keeps no audio track.

## Typical Usage

- Join clips with different resolutions or aspect ratios into one continuous video.
- Connect `Load Zip`'s `video` list to `video_1` and a shared intro or outro to `video_2`, then send the stitched item list to `Save Video` to save and preview every result.
- Normalize a mixed set of clips before saving or feeding downstream video nodes.

## Notes & Tips

- get_video_size only provides the target size; it is never stitched into the output, and lists follow the same index alignment and broadcast rule.
- The `video` output is a VIDEO LIST: a single-video input still yields a one-item list; downstream nodes process it item by item and `Save Video` saves and previews every result.
- Every batch item is decoded, aligned, stitched and encoded independently, so batch items may have different resolutions and frame rates; segments or batch items that cannot be decoded are skipped.
- When fps references a segment (video_1 ...) and segments disagree, each segment keeps its own duration; in batch mode each batch item resolves its own reference.
- The result is encoded to a temporary MP4/WebM file and returned as a video object.
