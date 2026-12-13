# String Resolution Gemini Nano Banana 3 - Gemini Nano Banana 3 Resolution Selector

**Node Purpose:** `String Resolution Gemini Nano Banana 3` outputs the nearest Gemini Nano Banana 3 resolution tier label (`1k` / `2k` / `4k` / `8k`) based on input image area; when no image is connected, it passes through the selected label. It is designed to pair with the 1hewOffice Gemini Nano Banana 3 node.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `selection` | - | COMBO | `1k` | `1k` / `2k` / `4k` / `8k` | Manually selected Gemini Nano Banana 3 resolution label; output as-is when `image` is not connected. |
| `image` | optional | IMAGE | - | - | Input image batch used to infer the nearest tier per image. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `string` | STRING | Resolution label string; batches are joined line by line in input order. |

## Tiers and Target Areas

| Tier | 1:1 Official Size | Target Area (pixels) |
| ---- | ----------------- | -------------------- |
| `1k` | `1024x1024` | 1,048,576 |
| `2k` | `2048x2048` | 4,194,304 |
| `4k` | `4096x4096` | 16,777,216 |
| `8k` | `8192x8192` | 67,108,864 |

## Features

- Gemini Nano Banana 3 tiers: `1k` / `2k` / `4k` / `8k`, each using the 1:1 official size as its target area.
- Area matching: chooses the nearest tier target area by logarithmic distance of total pixel count.
- Manual fallback: passes through the selected label when no image is connected.
- Batch friendly: emits one resolution label per image in the batch.

## Typical Usage

- Convert an image size into a resolution label before a Gemini Nano Banana 3 image node that takes a `resolution` string input.
- Disconnect `image` to use it as a fixed resolution string selector.

## Notes & Tips

- Matching uses total pixel area only and ignores aspect ratio.
- Target areas correspond to the 1:1 official sizes of each tier (1k is 1024x1024, the others scale by 2/4/8); that source lives in 1hewOffice and is not part of this repository.
- This node only emits string labels; it does not resize images.
