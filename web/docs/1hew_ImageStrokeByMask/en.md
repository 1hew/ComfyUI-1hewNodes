# Image Stroke by Mask - Outline mask regions

**Node Purpose:** `Image Stroke by Mask` creates an outline (stroke) around the mask region on a black canvas in the stroke color, keeping original image content inside the original mask. An RGBA input keeps an RGBA output whose alpha is the union of stroke and original mask; the output mask is the drawn stroke region.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `image` | - | IMAGE | - | - | Input image batch. |
| `mask` | - | MASK | - | - | Optional; input mask batch. When unconnected, the alpha channel of `image` is used as the mask. |
| `mode` | - | COMBO | `outside` | `outside` / `center` / `inside` | Stroke placement: outside, centered on the edge, or inside the mask. |
| `stroke_width` | - | INT | 20 | 0–1000 | Stroke width in pixels. |
| `stroke_color` | - | STRING | `1.0` | Gray/HEX/RGB/named | Stroke color; HEX accepts `#RRGGBB` or bare `RRGGBB` (3-digit shorthand also works); supports `average` (`a`) of image or `mask`-weighted (`mk`). |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE | Image with stroke and original content inside mask; RGBA input yields RGBA output whose alpha is stroke ∪ original mask. |
| `mask` | MASK | The drawn stroke region (stroke ring only). |

## Features

- Optional mask: when `mask` is not connected, the alpha channel of `image` is used; an RGB-only `image` raises an error and requires an explicit `mask`.
- Size alignment: resizes `mask` to image size (LANCZOS) to ensure consistent placement.
- Color parsing: supports gray, HEX, `R,G,B`, named colors, `average` of image, and `mask`-weighted average color.
- Stroke mode: `mode` `outside` (default) is `dilate - mask`; `inside` is `mask - erode`; `center` dilates outward by `ceil(width/2)` and erodes inward by `floor(width/2)` so the stroke is centered on the edge.
- The stroke is drawn on top of the image content, so `inside`/`center` overwrite the mask's inner edge.
- Batch support: processes batches by cycling indices when `image` and `mask` lengths differ.

## Typical Usage

- Highlight masked regions with a colored outline while keeping original content inside.
- Compute stroke color from image average or mask-weighted average (`stroke_color=mk`).

## Notes & Tips

- Output channels follow the input: RGBA in yields RGBA out (alpha = stroke ∪ original mask), RGB in yields RGB out. The canvas is black outside the stroke and mask union; content within the original mask is pasted from the input image.
- `inside`/`center` strokes may be nearly invisible on very small masks.
- Stroke kernels are `(2×width+1)`, tuned for smooth elliptical dilation/erosion.