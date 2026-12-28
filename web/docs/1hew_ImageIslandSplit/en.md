# Image Island Split - Transparent canvas split (island type)

**Node Purpose:** `Image Island Split` splits a transparent image into alpha-connected islands, each on a separate RGBA canvas. It brings the original Particle Reorder's relative spacing control into the same node as `spacing_scale`.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `image` | required | IMAGE | - | - | Input image, batch supported; a 3-channel image without alpha is treated as fully opaque |
| `mask` | optional | MASK | - | - | Transparency mask (connect `Load Image`'s `MASK`; white is transparent). A differently sized mask is resized bilinearly and a shorter batch is tiled; leave empty when the image already carries alpha |
| `alpha_threshold` | - | INT | 193 | 1–255 | Alpha threshold for 8-neighbour island seeds; raise it to separate regions joined by semi-transparent pixels |
| `spacing_scale` | - | FLOAT | 1.0 | 0.0–10.0 (step 0.05) | Full canvas only. Relative spacing multiplier: `1` keeps original positions, `0.5` brings islands closer, and `2` spreads them out |
| `output_crop` | - | BOOLEAN | True | - | On: tightly crop each island. Off: position islands using `spacing_scale` on full canvases, expanding as needed. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE (list) | One RGBA canvas per island: a tight crop when `output_crop=True`, or a full canvas containing only that island at its adjusted position when `output_crop=False` |

## Features

- Island detection: Find 8-connected cores at the selected threshold. Soft edges stay within their own component; shared edges follow the nearest core in that component. Up to two connected rings of faint fringe are retained.
- For transparent margins, connect `Image Edge Crop/Pad` after this node.
- Relative spacing: take the center of the bounding box of all island centers as the anchor, then multiply each island center's offset from that anchor by `spacing_scale`. The islands themselves are not resized.
- Spacing scope: when `output_crop=False`, `spacing_scale` moves the islands within their output canvases and expands the canvases as needed. When `output_crop=True`, it has no effect.
- Output order: Group by center height, then sort each row left to right. The row tolerance is half the shorter height of the first and candidate islands.
- Batch handling: split frame by frame; islands from all frames are flattened into the same list output in frame order.
- Empty input / no foreground: an unconnected `image` or an empty batch returns an empty list; a non-empty input with no foreground pixels raises `ValueError` — check the transparency mask or lower `alpha_threshold`.

## Typical Usage

- Split freely placed transparent assets (separate icons, stickers, character parts) into an independent layer list for per-item processing or saving.
- Disable `output_crop` with `spacing_scale=1.0` to keep each island at its original position. Set the multiplier to `1.5` to spread the islands or `0.5` to bring them closer.
- Build sprite sheets / layer sheets: take the full canvases downstream, or gather them with relative spacing before rearranging or stitching.
- For regular equal-cell grids or sheets separated by transparent gutters, use `Image Sheet Split` (grid type).

## Notes & Tips

- When migrating, invert the old `full_canvas` value for `output_crop` and copy `spacing` to `spacing_scale`.
- The output is an IMAGE list socket (`is_output_list`); connect `Image List to Batch` downstream when a batch is needed.
