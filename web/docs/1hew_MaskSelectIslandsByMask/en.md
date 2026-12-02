# Mask Select Islands by Mask - Pick Target Mask Islands Inside a Selection Mask

**Node Purpose:** `Mask Select Islands by Mask` labels the connected components of the target mask and keeps every island that shares at least one pixel with the select mask, returning those islands whole. Islands fully outside the selection, or only touching its edge, are dropped.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `target_mask` | - | MASK | - | - | Target mask batch; 2D masks are expanded to `[B,H,W]`. |
| `select_mask` | - | MASK | - | - | Selection mask; resized to the target size with nearest-neighbor when the spatial size differs. |
| `threshold` | - | FLOAT | 0.50 | 0.00-1.00 | Shared binarization threshold with 0.01 step: pixels above it are foreground in both masks. |
| `connectivity` | - | COMBO | 8 | `8` / `4` | Connected-component rule for the target mask: `8` for eight-neighborhood, `4` for four-neighborhood. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `mask` | MASK | Target mask batch containing only the islands that hit the selection mask. |

## Features

- Island detection: binarizes the target mask with `threshold` and labels components with `scipy.ndimage.label`.
- Hit rule: an island is kept when it shares at least one pixel with the binarized select mask.
- Whole-island output: a straddling island keeps its part outside the selection as well.
- Edge exclusion: islands that only touch the selection's edge without overlapping pixels are dropped.
- Batch processing: runs per item with controlled concurrency; a smaller select batch is reused cyclically.

## Typical Usage

- Region filtering: use a rough region mask to pick the wanted objects out of many separate shapes.
- Cleanup: drop fragments that fall outside a region or merely touch its edge.

## Notes & Tips

- Both masks share one `threshold`; lower it when the select mask has anti-aliased edges so boundary pixels can count as overlap.
- The output keeps the original grayscale values of the target mask instead of binarizing to 0/1.
- To keep only the overlapping area rather than whole islands, multiply the result with the select mask downstream.
