# Image Sheet Split - Automatic transparent grid split

**Node Purpose:** `Image Sheet Split` detects a grid from transparent gaps and returns each cell as a separate RGBA canvas. No row or column counts are needed. Use `output_crop` to choose between tight crops around each cell's content and original-size layers at their original positions.

## Inputs

| Name | Port | Type | Default | Description |
| ---- | ---- | ---- | ------- | ----------- |
| `image` | required | IMAGE | - | Input image or batch. Without an alpha channel or a `mask`, the image is treated as opaque. |
| `mask` | optional | MASK | - | Connect `Load Image`'s `MASK` (white is transparent) to use `1 - mask` as alpha instead of the image's alpha. Masks are resized bilinearly to the image size and shorter batches are repeated cyclically. |
| `output_crop` | - | BOOLEAN | True | On: tightly crop each cell. Off: preserve original size and position. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE (list) | One RGBA canvas per cell in row-major order (left to right, then top to bottom). A batch is flattened in frame order. |

## Features

- The node checks both row-first and column-first layouts. For regular groups of distinct subjects, it follows their contours and assigns each small decoration by nearest-contour votes. When subject sizes or layout are ambiguous, it compares global and local cuts using alpha projections at `8/255`, cell count, regularity and foreground crossings.
- A short or centered final row can omit empty slots at its ends while retaining interior placeholders. Merged subjects or large decorations similar in size to separate sprites may be grouped incorrectly.
- The default crop removes only fully transparent margins. It preserves soft edges and keeps elements within a cell together at their original size and relative positions. Crops can have different dimensions.
- `output_crop` does not change grid detection or output order. A fully transparent cell returns a `1 × 1` transparent placeholder in cropped mode or an original-size layer in full-canvas mode.
- Use `Image Grid Split` for a fixed grid without transparent gaps, or `Image Island Split` when elements are not arranged on a grid.
- An empty image batch returns an empty list. Connect `Image List to Batch` if a downstream node needs a batch.
