# Mask Select Island - Pick Target Mask Islands Inside a Selection Mask

**Node Purpose:** `Mask Select Island` labels the connected components of the target mask and keeps every island that shares at least one pixel with the select mask, returning those islands whole. Islands fully outside the selection, or only touching its edge, are dropped.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `target_mask` | - | MASK | - | - | Target mask batch; 2D masks are expanded to `[B,H,W]`. |
| `select_mask` | - | MASK | - | - | Selection mask; resized to the target size with nearest-neighbor when the spatial size differs. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `mask` | MASK | Target mask batch containing only the islands that hit the selection mask. |

## Features

- Island detection: binarizes the target mask at a fixed 0.5 threshold and labels components with `scipy.ndimage.label`.
- Connectivity: fixed to eight-neighborhood, so diagonally touching pixels belong to the same island.
- Hit rule: an island is kept when it shares at least one pixel with the binarized select mask.
- Whole-island output: a straddling island keeps its part outside the selection as well.
- Edge exclusion: islands that only touch the selection's edge without overlapping pixels are dropped.
- Batch processing: runs per item with controlled concurrency; a smaller select batch is reused cyclically.

## Typical Usage

- Region filtering: use a rough region mask to pick the wanted objects out of many separate shapes.
- Cleanup: drop fragments that fall outside a region or merely touch its edge.

## Notes & Tips

- Both masks are binarized at a fixed 0.5 threshold (pixels above 0.5 are foreground); for dim or soft-edged masks, brighten or normalize them upstream (e.g. with `Mask Levels`) before connecting.
- The output keeps the original grayscale values of the target mask instead of binarizing to 0/1.
- To keep only the overlapping area rather than whole islands, multiply the result with the select mask downstream.
