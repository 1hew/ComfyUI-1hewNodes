# Load PS - Load PSD/PSB layers

**Node Purpose:** `Load PS` loads one PSD/PSB file as a selected layer, an all-layer image batch, or the merged document image. It also outputs matching alpha masks, the source filename, and layer names. `layer_name` is returned as a string list aligned with the image batch order. The node supports drag-and-drop/file-picker upload and shows a preview for the current mode.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `file` | - | STRING | `""` | - | PSD/PSB file, `.zip` archive, or `archive.zip::member` path. Supports paths relative to the ComfyUI input directory or absolute paths. |
| `index` | - | INT | `0` | -8192-8192 | Layer/group index used when `output_mode=single_layer`; supports negative indices via modulo selection. |
| `include_hidden` | - | BOOLEAN | `false` | - | Include hidden Photoshop layers or hidden groups. |
| `group_mode` | - | COMBO | `layer` | `layer`, `merged` | `layer` expands group children; `merged` treats each group as one composited image. |
| `output_mode` | - | COMBO | `all_layers` | `single_layer`, `all_layers`, `merged` | Output one indexed layer, all valid layers as a batch, or the merged PSD image. |
| `preview` | - | BOOLEAN | `true` | - | Show a node preview (enabled by default). When disabled, drag-and-drop upload only fills `file` and does not trigger PSD compositing for preview. |
| `file_index` | - | INT | `0` | -8192-8192 | Index of the PSD/PSB file to use when `file` points to a `.zip` archive; supports negative indices via modulo selection. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE | Loaded RGBA image. `all_layers` returns a batch; other modes return one image. |
| `mask` | MASK | Alpha mask aligned to `image`; visible pixels are 1 and transparent pixels are 0. |
| `filename` | STRING | PSD/PSB filename stem. |
| `layer_name` | STRING LIST | Current layer/group names. Single-layer mode returns a one-item list; batch mode matches the batch order. |

## Features

- Single-file input: loads one explicit PSD/PSB file without scanning folders; also reads PSD/PSB files from a `.zip` archive selected by `file_index`.
- Archive input: lists `.psd` / `.psb` entries inside the archive in case-insensitive order; `archive.zip::member` selects one member directly. `__MACOSX`, hidden entries, and system junk files are ignored.
- Drag-and-drop upload: drop `.psd` / `.psb` / `.zip` files onto the node, or use the `choose psd/zip to upload` button.
- Node preview: when `preview` is enabled, `merged` and `single_layer` show one preview image; in classic mode `all_layers` uses ComfyUI's native batch preview (grid/single, `x`, `1 / N`, dimensions), while Nodes 2.0 uses the single-layer viewer (arrows, layer name, dimensions). The node frame expands/collapses with the image aspect ratio.
- Layer modes: `single_layer` selects one layer/group by `index`; `all_layers` outputs all valid layers/groups as a batch.
- Layer-name output: `layer_name` stays aligned with the output images, so downstream nodes can consume names directly as a list.
- Merged mode: `merged` outputs the full PSD composite and ignores `index` and `group_mode`.
- Group handling: `group_mode=layer` expands group children; `group_mode=merged` outputs each group as one image.
- Empty filtering: empty layers and empty group composites are skipped.

## Typical Usage

- Load rasterized PSD layers as an IMAGE batch for per-layer processing in ComfyUI.
- Use `single_layer` plus `index` to load one specific layer or group.
- Use `merged` to quickly get the full PSD preview image.

## Notes & Tips

- This node requires `psd-tools`; make sure dependencies are installed.
- Rasterized PSD layers are recommended. Complex layer styles, smart objects, and adjustment layers depend on what the PSD file and parser can provide.
- Previews are enabled by default; turn `preview` off for large or layer-heavy PSD files to skip compositing and thumbnail work, and enable it again only when needed. Layer previews are loaded on demand and cached, so switching layers does not recomposite the whole PSD.
- psd_tools INFO messages about unknown image resources or tagged blocks are suppressed; WARNING and ERROR remain visible.
- Archive members are extracted on demand into the `1hew_archive_cache` folder under ComfyUI's temp directory; member count and per-file size are capped.
- Front-end previews and the layer viewer pass `file_index` to the preview routes, so change `file_index` together when switching PSDs inside an archive.
