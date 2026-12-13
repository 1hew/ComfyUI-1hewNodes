# Image Resize Gemini Nano Banana 3 - Gemini Nano Banana 3 Size Adapter

**Node Purpose:** `Image Resize Gemini Nano Banana 3` reuses the Gemini 3.0 resizing behavior and provides Gemini Nano Banana 3's official `1k` / `2k` / `4k` / `8k` tiers across 14 supported aspect ratios (including extreme `8:1`, `4:1`, `1:4`, `1:8`). It is intended for image/mask size normalization before Gemini Nano Banana 3 workflows.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `preset_size` | - | COMBO | `auto (2k \| 4k)` | `auto` / `auto (1k)` / `auto (2k)` / `auto (4k)` / `auto (8k)` / `auto (1k \| 2k)` / `auto (2k \| 4k)` / `auto (4k \| 8k)` / preset resolution entries | Target size selector; `auto` picks the tier by input area, then the closest-aspect preset within it; `auto (8k)` etc. fix the tier. |
| `fit` | - | COMBO | `crop` | `crop` / `pad` / `stretch` | Fit mode: crop, pad, or stretch. |
| `pad_color` | - | STRING | `1.0` | grayscale/HEX/RGB/color name/`edge`/`average`/`extend`/`mirror` | Background fill strategy for `pad` mode. |
| `image` | optional | IMAGE | - | - | Input image batch. |
| `mask` | optional | MASK | - | - | Input mask batch. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE | Resized image batch. |
| `mask` | MASK | Output mask batch aligned to output size. |
| `native_image` | IMAGE | Native-resolution copy of the main output; identical content/crop/padding, different resolution (longest edge capped at 8192). |
| `native_mask` | MASK | Mask aligned with `native_image`. |

## Size Tiers

| Tier | 1:1 | 21:9 | 16:9 | 9:16 |
| ---- | --- | ---- | ---- | ---- |
| `1k` | `1024x1024` | `1493x640` | `1344x756` | `756x1344` |
| `2k` | `2048x2048` | `3061x1312` | `2720x1530` | `1530x2720` |
| `4k` | `4096x4096` | `6122x2624` | `5440x3060` | `3060x5440` |
| `8k` | `8192x8192` | `12244x5248` | `10880x6120` | `6120x10880` |

## Features

- Official presets: four tiers (`1k` / `2k` / `4k` / `8k`), each covering 14 ratios: `8:1` / `4:1` / `21:9` / `16:9` / `3:2` / `4:3` / `5:4` / `1:1` / `4:5` / `3:4` / `2:3` / `9:16` / `1:4` / `1:8`.
- Auto selection: `auto` picks a tier by input area, then the nearest-aspect preset within it; combined tiers such as `auto (4k | 8k)` search only the listed tiers.
- Same fit behavior: `crop` / `pad` / `stretch` remain consistent, including synchronized mask transforms.
- Flexible inputs: supports image-only, mask-only, and no-input fallback.

## Typical Usage

- Regular preprocessing: `preset_size=auto (2k | 4k)` with `fit=crop`.
- High-resolution alignment: `preset_size=auto (8k)` or a specific 8k preset.
- Preserve full composition: use `fit=pad` and choose an appropriate `pad_color`.

## Notes & Tips

- 8k outputs are memory-heavy (1:1 is about 8192×8192); pick tiers according to available VRAM.
- `native_image`'s longest edge is capped at 8192; the main output keeps the selected preset size.
- For extreme ratios such as `8:1` / `1:8`, prefer `pad` or verify the composition to avoid `crop` cutting the subject.
