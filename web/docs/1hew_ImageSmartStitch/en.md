# Image Smart Stitch - Size-preserving smart stitching

**Node Purpose:** `Image Smart Stitch` stitches multiple images of different sizes into one rectangular image at their **original pixel sizes** — no scaling, cropping, or stretching. Based on each image's actual width/height and the `aspect_ratio` target, the node compares candidate row/column layouts and picks the one with the least empty space and closest aspect ratio, while preserving input order.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `image_1` | required | IMAGE/LIST | - | - | First image or image list; its content is flattened into tiles |
| `image_2` | optional | IMAGE/LIST | - | - | Second image or image list |
| `image_2…image_N` | optional | IMAGE/LIST | - | - | Dynamic input ports collected by numeric suffix; frames from every input (including lists) are flattened in port and item/frame order |
| `aspect_ratio` | - | COMBO | `1:1` | `8:1`/`4:1`/`21:9`/`16:9`/`3:2`/`4:3`/`5:4`/`1:1`/`4:5`/`3:4`/`2:3`/`9:16`/`1:4`/`1:8` | Target canvas aspect ratio, used only to rank candidate layouts; images are never resized. The option list and order match the Gemini ratio table (widest to tallest) |
| `align` | - | COMBO | `center` | `center`/`start`/`end` | Cross-axis alignment within a line: vertical for row layouts (`start`=top, `end`=bottom), horizontal for column layouts (`start`=left, `end`=right) |
| `spacing` | - | INT | 0 | 0–1000 | Gap between images, rows, and columns |
| `background_color` | - | STRING | `1.0` | Gray/HEX/RGB/RGBA/color name/`transparent` | Background for empty areas; blank or `transparent` outputs RGBA with transparent gaps |
| `reorder` | - | BOOLEAN | False | - | Whether reordering is allowed: off keeps input order; on also tries candidate orders sorted by height, width, area, and aspect ratio, then ranks them together with the original order |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE | Single stitched image batch (batch=1); RGB output for RGB inputs, RGBA when any input has alpha or the background is transparent |

## Features

- Original size preserved: every image is pasted at its native width and height with 1:1 pixel copy — no resampling, cropping, or stretching.
- Smart layout: candidate row/column partitions are generated from the real tile sizes and scored by empty-space ratio plus target aspect-ratio deviation; N≤12 enumerates every ordered row/column partition, while N>12 uses balanced partitions and target-width greedy partitions.
- Optional reordering: `reorder=False` strictly preserves input order; `reorder=True` also tries orders sorted by height and width (both directions), area, and aspect ratio. The original order stays in the candidate pool, so the chosen score is never worse than keeping the input order.
- Centering: each row (column) is centered in the canvas; shorter (narrower) tiles inside a line follow `align`.
- Batch flattening: all batch frames from all inputs are flattened in port and frame order before stitching.
- Whole-list input: the node declares `is_input_list`; any image port accepts a list output (e.g. `Load Zip`). List items and batch frames are flattened recursively in order; an empty list counts as no input, and all-empty returns the 1×64×64 placeholder.
- Unavoidable gaps: when original sizes cannot tile a rectangle exactly, empty areas are filled with `background_color`; the node never resizes or crops to remove them.
- Alpha rules: RGBA is output when any input carries alpha or `background_color` is transparent/has alpha; the background only fills areas outside image rectangles and never overwrites transparency inside an image.
- Color parsing: gray `0..1`, `#RRGGBB`, `#RRGGBBAA`, `R,G,B` (0..1 or 0..255), `R,G,B,A`, named colors, and single-letter aliases.
- Deterministic: no rotation or randomness; input order is kept by default, and with `reorder` enabled the fixed sorting candidates are still deterministic; ties prefer the original order.

## Typical Usage

- Automatic contact sheet: four equal tiles become 2×2, three tiles become 1 on top and 2 below.
- Mixed-aspect reference images: find the rectangular arrangement with the fewest holes for multi-image editing models or contact sheets.
- Enable `reorder` when sizes vary a lot, so tiles of similar size group into the same rows/columns for a tighter rectangle.
- Transparent asset stitching: set `background_color=transparent` for RGBA output with transparent gaps.

## Notes & Tips

- When input sizes cannot form a complete rectangle, gaps are geometrically unavoidable without resizing or cropping.
- Output canvas area equals the sum of all input areas; watch memory with many or very large images.
- An empty input batch returns a 1×64×64 black placeholder image.
