# Image Main Stitch - Main-image anchored stitching

**Node Purpose:** `Image Main Stitch` stitches `image_2..image_N` into a group, then attaches the group to `image_1` along a chosen direction with optional spacing. It outputs a mask that marks the `image_1` region as `1` and the stitched-group/spacing region as `0`. If any input has alpha, the node switches to RGBA processing and automatically outputs RGBA.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `image_1` | - | IMAGE/LIST | - | - | Main image, batch, or list used as the anchor. |
| `image_2` | optional | IMAGE/LIST | - | - | Additional image, batch, or list; stitched into the group. |
| `image_3` | optional | IMAGE/LIST | - | - | Additional image, batch, or list; stitched into the group. |
| `image_4..image_N` | optional | IMAGE/LIST | - | - | Dynamic extra inputs (image/batch/list); discovered by name and appended in numeric order. |
| `direction` | - | COMBO | `left` | `top` / `bottom` / `left` / `right` | Side on which the stitched group is placed relative to `image_1`. |
| `match_image_size` | - | BOOLEAN | True | - | When True, uses aspect-preserving resize to match edge length for stitching; when False, uses centered padding to reconcile sizes. |
| `spacing_width` | - | INT | 10 | 0–1000 | Spacing strip width/height between the main image and the group, and between images inside the group. |
| `spacing_color` | - | STRING | `1.0` | Gray/HEX/RGB | Spacing strip color. |
| `pad_color` | - | STRING | `1.0` | Gray/HEX/RGB/`transparent`/`edge`/`average`/`extend`/`mirror` | Padding strategy used when reconciling sizes; empty or `transparent` outputs RGBA with transparent padding (3-channel input expanded to 4 channels). |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE | Stitched image batch. |
| `mask` | MASK | Region mask: `image_1` area is `1`, other areas are `0`. |

## Features

- Dynamic inputs: accepts `image_2..image_N` and stitches them in ascending index order.
- Two-stage layout: builds the group first, then attaches it to `image_1` based on `direction`.
- Batch broadcasting: repeats smaller batches to the maximum batch size across all inputs.
- Whole-list input: the node declares `is_input_list`; any port accepts a list (e.g. `Load Zip`). List items are first merged into that port's batch using `Image List to Batch` rules (mismatched sizes padded at right/bottom with zeros), then participate in batch broadcasting. Empty-list ports are ignored; an empty `image_1` returns zero-frame image and mask outputs.
- Channel rule: if any input has alpha, the main image, stitched group, spacing strips, and padded areas are all handled in RGBA and the output preserves alpha automatically.
- Size reconciliation:
  - `match_image_size=True`: resizes with bicubic interpolation while preserving aspect ratio.
  - `match_image_size=False`: uses centered padding with `pad_color` for size alignment.
- Color parsing:
  - `spacing_color`: grayscale, HEX, RGB, and named colors.
  - `pad_color`: adds `edge`, `average`, `extend`, `mirror` strategies; empty or `transparent` outputs RGBA with `(0,0,0,0)` padding, expanding 3-channel input to 4 channels.

## Typical Usage

- Build a main canvas with reference strips: use `direction=left/right` to attach a vertical reference group.
- Create a top/bottom comparison panel: use `direction=top/bottom` to attach a horizontal group.
- Produce a “main region mask” for downstream compositing: use the `mask` output as a selector for operations applied only to `image_1`.

## Notes & Tips

- When only `image_1` is provided, the node returns `image_1` and a full-white mask.
- `spacing_width=0` yields a direct adjacency between regions.
- When the output is RGBA, explicit `spacing_color` and `pad_color` values are automatically extended with opaque alpha; only empty / `transparent` pads transparency.
