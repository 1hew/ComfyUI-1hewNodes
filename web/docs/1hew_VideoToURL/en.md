# Video to URL - Convert video to URL

**Node Purpose:** `Video to URL` uploads a ComfyUI `VIDEO` object (a single video or a video list) to `kefan.cn` and returns a list of public URLs that can be passed to downstream nodes or external APIs.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `video` | - | VIDEO/LIST | - | - | Input video or video list; optional. Unconnected returns `[""]`, an empty list returns `[]`. |
| `timeout` | - | INT | 30 | 5-300 | Per-upload timeout in seconds. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `url` | STRING_LIST | Public URLs in input order; `[""]` when no video is connected. |

## Features

- Uploads videos to `kefan.cn` and returns their public URLs; list inputs are uploaded one by one in order.
- Reuses upload cache: repeated uploads of the same video content reuse the cached URL mapping when available.
- Optional input: returns `[""]` when `video` is not connected and `[]` for an empty list, without raising an error.
- Raises an error when an upload fails (for example, due to network issues or service unavailability).

## Typical Usage

- Convert a loaded or generated `VIDEO` object into a public URL for downstream services that only accept public video links.
- Chain with `Load Video` or `Save Video` workflows to hand off videos to external APIs.

## Notes & Tips

- Uploading depends on external network access and third-party service availability.
- Video files are usually much larger than images, so uploading may take longer; the `timeout` control lets you adjust the limit.
