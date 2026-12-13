# String Ratio Gemini Nano Banana 3 - Gemini Nano Banana 3 Ratio Selector

**Node Purpose:** `String Ratio Gemini Nano Banana 3` outputs the nearest Gemini Nano Banana 3 supported aspect ratio string for each input image; when no image is connected, it passes through the selected ratio directly.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `selection` | - | COMBO | `1:1` | `8:1` / `4:1` / `21:9` / `16:9` / `3:2` / `4:3` / `5:4` / `1:1` / `4:5` / `3:4` / `2:3` / `9:16` / `1:4` / `1:8` | Manually selected Gemini Nano Banana 3 ratio preset; output as-is when `image` is not connected. |
| `image` | optional | IMAGE | - | - | Input image batch used to infer the nearest supported ratio per image. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `string` | STRING | Ratio string result; batches are joined line by line in input order. |

## Features

- Gemini Nano Banana 3 preset set: uses the same 14 supported ratios as `Image Resize Gemini Nano Banana 3`.
- Image-driven inference: picks the nearest preset aspect ratio by logarithmic ratio difference.
- Manual fallback: passes through the selected ratio when no image is connected.
- Batch friendly: emits one ratio string per image in the batch.

## Typical Usage

- Place before a Gemini Nano Banana 3 image node that takes an aspect-ratio string input.
- Pair with `Image Resize Gemini Nano Banana 3` to keep size presets and ratio strings consistent.
- Disconnect `image` to use it as a fixed ratio selector.

## Notes & Tips

- This node only emits ratio strings; it does not resize images.
- The ratio set includes Gemini Nano Banana 3's extreme ratios such as `1:8`, `4:1`, and `8:1`.
