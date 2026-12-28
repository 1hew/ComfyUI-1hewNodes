# Save SVG - Save SVG

**Node Purpose:** `Save SVG` writes a ComfyUI `SVG` value to disk, automatically fixes two Illustrator-incompatible constructs (expanding a `<use>` that points into `<defs>`, and rewriting `<image>` SVG2 `href` to `xlink:href`), and writes optional prompt/workflow metadata. Embedded base64 rasters are not downscaled or re-encoded: whatever the upstream returns is what gets saved.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `svg` | optional | SVG | - | - | SVG value or SVG list to save (list items are saved one by one); when absent (unconnected or an empty list) the node finishes with an empty output. |
| `filename` | - | STRING | `svg/ComfyUI` | - | Save prefix or absolute path; auto-increment numbering is appended when enabled. |
| `auto_increment` | - | BOOLEAN | `true` | - | When true, uses ComfyUI numbering (highest same-prefix number +1); when false, uses a fixed filename and overwrites (from the 2nd SVG list item onward `_001`, `_002` suffixes are appended). |
| `save_output` | - | BOOLEAN | `true` | - | Write files when enabled; when disabled, writes only a temp preview and returns an empty path. |
| `save_metadata` | - | BOOLEAN | `true` | - | When true, replaces any existing ComfyUI metadata block with this run's prompt/workflow; when false, removes it. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `file_path` | STRING | Absolute path of each saved file, one per line for multiple SVGs (batch or list). |

## Features

- Embedded rasters preserved as-is: `data:image/jpeg|png|webp;base64,...` payloads are not downscaled or re-encoded; they are written at the upstream's original resolution.
- Metadata: prompt/workflow JSON is written as a `<metadata>` CDATA block right after the opening `<svg>` tag; an upstream ComfyUI metadata block is replaced with the current run's content, while non-ComfyUI metadata (RDF, licensing) is kept.
- Drag-back compatibility: a `<desc>{workflow JSON}</desc>` block is also appended before `</svg>`, because ComfyUI-Custom-Scripts (pysssss) intercepts every SVG drop and only reads `<desc>`; native ComfyUI still reads `<metadata>`.
- Use expansion (automatic): internal `<use>` references are cloned in place (presentation attributes such as `fill` / `style` inherited, `x` / `y` turned into a translate), so Illustrator imports the text and group content instead of an empty group.
- Raster reference compatibility (automatic): `<image href>` becomes `xlink:href` with `xmlns:xlink` declared; Illustrator 2024 creates a placed item for plain `href` but renders no pixels.
- Other vector content untouched: `<g>` / `<text>` / `<path>` / `<style>` layers and the root `viewBox` are never altered.
- Batch and paths: each SVG in a batch or list is saved separately and returns multi-line paths; an empty list returns an empty output without writing files and clears the old preview; absolute filename prefixes bypass the output directory.

## Typical Usage

- Save Gemini `svg_layering` output before opening it in Illustrator or Figma.
- Keep the upstream bitmap at its original resolution without a second compression pass in the save node.

## Notes & Tips

- Embedded rasters are written at their original resolution; the file size is whatever the upstream produced. This node offers no compression option.
- Whole-canvas base64 SVGs can make Illustrator slow to open when they are large; that is the cost of keeping the original pixels.
- Illustrator's SVG import always creates a single AI layer; top-level `<g>` elements become named groups inside it. That is expected — the layer names are the group `id`s (e.g. `layer-background` / `layer-typography`).
