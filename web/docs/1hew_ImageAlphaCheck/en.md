# Image Alpha Check - Detect Whether Alpha Is Actually Useful

**Node Purpose:** `Image Alpha Check` reports an IMAGE's channel count and whether its 4th (alpha) channel is actually useful — i.e. it contains at least one pixel whose alpha is below `threshold` and therefore changes how the image composites. A 4-channel image whose alpha stays at `1.0` is just an opaque placeholder that looks identical to its RGB version.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `mode` | - | COMBO | `all` | `any`, `all` | How to combine frames in a batch: `any` = at least one frame has a non-opaque pixel, `all` = every frame does. |
| `threshold` | - | FLOAT | `0.996078` (254/255) | 0–1 (step 0.001) | Alpha values below this threshold count as a visually useful transparent pixel. The default ignores 8-bit / float round-trip noise near `1.0`; lower it to ignore faint semi-transparency. |
| `image` | - | IMAGE | - | - | Input image, single or batch. Only the channel count and the 4th channel are inspected. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `bool` | BOOLEAN | `true` when the input has at least 4 channels and the alpha contains a pixel below `threshold` (combined across frames by `mode`); otherwise `false`. |
| `channel` | INT | Number of channels in the input image (e.g. 1 / 3 / 4); `0` when the input is not a valid image. |

## Features

- Placeholder detection: distinguishes a real cutout alpha from an all-opaque 4th channel produced by RGB→RGBA conversion.
- Threshold-aware: ignores tiny float deviations near `1.0` by default, so a round-tripped opaque alpha is still treated as opaque.
- Uniform translucency counts as useful: an alpha that is uniformly e.g. `0.5` or all `0` does change the composite, so it reports `bool = true`.
- Batch-aware: checks every frame and aggregates with `mode` (`any` / `all`).
- Channel count output: `channel >= 4` directly tells whether the input carries an alpha channel.
- Robust fallback: a non-image input outputs `(false, 0)`; an empty batch or a 3-channel image outputs `(false, channel)`.

## Typical Usage

- Branch control: connect `bool` to `Any Switch Bool` — use the alpha path (`Image Alpha Split` / `Image Alpha Edge`) only when the alpha really carries transparency, otherwise skip straight to RGB processing.
- Cleanup gating: before `Image Alpha Clean`, skip images whose 4th channel is just an opaque placeholder.
- Save decisions: determine whether an output can be saved as RGB without losing visible transparency.

## Notes & Tips

- Only the channel count and the 4th channel are inspected; the RGB values are irrelevant to the result.
- A 3-channel (or 1/2-channel) image always reports `bool = false`.
- For an all-zero alpha the node reports `bool = true` because the image is fully transparent and composites differently from RGB.
