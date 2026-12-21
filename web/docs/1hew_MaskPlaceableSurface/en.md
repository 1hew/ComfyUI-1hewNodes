# Mask Placeable Surface - Extract Upward-Facing Placeable Surface Masks (MoGe + WeVisOne-VL)

**Node Purpose:** `Mask Placeable Surface` extracts horizontal, upward-facing surfaces where items can be placed (floors, rugs, tabletops, shelf boards, chair seats, countertops, etc.) from a background image, returning a merged mask, per-region surface masks, an overlay preview and JSON region data. MoGe normals (recommended MoGe-3 ViT-L `moge_3_vitl_fp16.safetensors`; MoGe-2 normal weights also supported) from the core `LoadMoGeModel` identify upward-facing pixels, and a WeVisOne-VL CLIP loaded by the core `CLIPLoader` runs one comma-separated multi-category `segmentation` query; the returned alpha mattes are thresholded and intersected with the up-normal map to produce binary surface masks.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `image` | required | IMAGE | - | - | Background image to analyze, `[B,H,W,3]`; MoGe normals run once over the whole batch (VRAM grows with B), WeVisOne segmentation and assembly run per frame |
| `moge_model` | required | MOGE_MODEL | - | - | MoGe weights loaded by the core `LoadMoGeModel`: recommended MoGe-3 ViT-L (`moge_3_vitl_fp16.safetensors`), or MoGe-2 weights with the normal head (`moge_2_vitl_normal_fp16.safetensors`) |
| `wevisone_clip` | required | CLIP | - | - | WeVisOne-VL CLIP loaded by the core `CLIPLoader` (keep `type` at the default `stable_diffusion`, e.g. `wevisone_vl_4b_int8_convrot.safetensors`); any non-WeVisOne CLIP fails fast with a clear error |
| `wevisone_prompts` | - | STRING | see below | - | Query categories (comma/newline-separated short category names, one `segmentation` call; do not write natural-language sentences; empty raises an error; region labels come from the categories returned by the model) |
| `wevisone_alpha_threshold` | - | FLOAT | 0.5 | 0.05–0.95 | Alpha matte binarization threshold (outputs are binary 0/1 masks; soft alpha is not preserved) |
| `up_threshold` | - | FLOAT | 0.72 | 0.30–0.95 | Up threshold: `-n_y` above this value counts as horizontal-facing up; higher is stricter; intersected directly with the up-normal map |
| `min_area` | - | INT | 1200 | 1–100000000 | Minimum pixel area of a single surface; smaller fragments are dropped (instances are also pre-filtered at a fixed 300 px floor) |
| `resolution_level` | - | INT | 9 | 0–9 | MoGe inference fineness; 0 is fastest, 9 is finest |
| `use_cache` | - | BOOLEAN | true | true / false | Content-addressed disk cache over the image and all parameters; identical inputs are reused directly and skip MoGe and WeVisOne inference; changing the image, prompts, thresholds, parameters or models invalidates automatically; turn off to force recalculation |

Default prompts:

- `wevisone_prompts`: `floor, rug, tabletop, desk surface, shelf board, seat cushion, chair seat, sofa seat, bed, countertop, cabinet top, oven top`

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `mask` | MASK | Union mask of all placeable surfaces, `[B,H,W]` |
| `region_mask` | MASK | Per-surface masks, `[N,H,W]`, numbered top-to-bottom then left-to-right, matching `regions` ids |
| `preview` | IMAGE | Overlay preview: translucent fill + white/colored outline + id label, `[B,H,W,3]` |
| `count` | INT | Total number of surfaces found across the batch |
| `regions` | STRING | JSON: per-surface `image` / `id` / `label` / `source` / `area` / `up_mean` / `bbox` / `centroid` / `polygon`; `source` is always `direct` |

## Features

- Up-normal map: MoGe (MoGe-3 ViT-L / MoGe-2) predicts camera-space surface normals; `-n_y` after a light Gaussian smoothing is the upward score (camera Y points down, so larger `-n_y` faces up). MoGe-3 ViT-L runs with `refine_steps=0` automatically (normals come from `normal_head` and do not depend on the sparse refiner, avoiding its huge VRAM and runtime cost at high resolution).
- Single multi-category query: `wevisone_prompts` is split on commas / newlines into categories and joined with `", "` into one `segmentation` query; the core `WeVisOneDetect` is called per frame. Each returned instance alpha matte is binarized with `wevisone_alpha_threshold` (strictly greater than the threshold counts as foreground; NaN maps to 0, +inf to 1) and intersected with the up-normal map using `up_threshold`, then goes through morphology cleanup, sliver filtering, dedupe, hole filling, polygons and ordering. Each instance matte is pre-filtered at a fixed 300 px floor, and final surfaces are filtered by `min_area`.
- Result and cleanup rules: fragments below `min_area` are dropped; thin slivers under 5000 pixels whose bbox fill ratio is below 0.18 (edge lines, shadow seams) are dropped; candidates more than 55% covered by accepted surfaces, mostly contained in one, or with IoU above 0.45 are dropped; enclosed holes under 4000 pixels inside a surface are filled; surfaces are finally sorted top-to-bottom then left-to-right by bounding box.
- Model management: the node does not load weights, download models or keep a global model cache. `wevisone_clip` and `moge_model` come from the core ComfyUI loaders and are moved in and out by `comfy.model_management` and `ModelPatcher`; no GPU tensors are retained after execution and all outputs are built on CPU. MoGe normal inference runs once over the whole batch `[B,H,W,3]`, so VRAM grows with batch size B (RTX 5090, 1329×1440, `resolution_level=9`: about 14–15GB peak for a single image with MoGe-2 or about 12GB with MoGe-3 ViT-L, about 32GB for B=2 with MoGe-2); split large images or batches. WeVisOne segmentation calls the core `WeVisOneDetect` once per frame (B=1); model swapping and quantized contexts inside `tokenize` / `generate` / `decode_masks` are handled by the core.
- Result cache: with `use_cache` enabled, the cache key is derived from the per-frame content SHA-256, normalized `wevisone_prompts`, `wevisone_alpha_threshold` / `up_threshold` / `min_area` / `resolution_level`, and MoGe / WeVisOne model fingerprints (version, weight names/shapes/dtypes/quantization layout signatures). Frames that hit skip MoGe and WeVisOne inference and only rebuild the preview and batch outputs. Cache files live under `<temp>/1hew_mask_placeable_surface_cache/v1/` with a default LRU limit of 128 entries (override with `HEW_PLACEABLE_SURFACE_CACHE_DIR` / `HEW_PLACEABLE_SURFACE_CACHE_MAX_ENTRIES`); corrupt cache files are deleted and recomputed. Batches hit/miss per frame, so only missing frames run inference.
- Attention compatibility: on new architectures such as RTX 50, xformers may lack the required kernel; the node switches the detector attention to PyTorch SDPA only while calling the segmentation backend and restores it afterwards, leaving model weights and VRAM management untouched. When running the core `WeVisOneDetect` standalone in the ComfyUI UI, start with `--use-pytorch-cross-attention` or `--disable-xformers` instead.

## Typical Usage

- Placement zones: feed `mask` into the game as clickable / item-placement hotspots.
- Per-region interaction: use each channel of `region_mask` to highlight one surface, and `polygon`, `bbox` and `area` in `regions` for labels or alignment.
- Tuning feedback: inspect ids and outlines in `preview` and compare with the `regions` JSON when adjusting prompts or thresholds.

## Notes & Tips

- Requires `models/text_encoders/wevisone_vl_4b_int8_convrot.safetensors` (4.93GB) and MoGe weights: recommended `models/geometry_estimation/moge_3_vitl_fp16.safetensors` (MoGe-3 ViT-L), or MoGe-2 weights with a normal head (`models/geometry_estimation/moge_2_vitl_normal_fp16.safetensors`).
- Wiring: load the WeVisOne-VL weights with `CLIPLoader` (keep `type` at `stable_diffusion`) into `wevisone_clip`, and load the MoGe-3 ViT-L (or MoGe-2) weights with `LoadMoGeModel` into `moge_model`.
- WeVisOne mattes are per category, not "placeable surfaces only": categories like `sofa seat` / `bed` may cover a whole piece of furniture, so after intersection upward-facing small faces such as the top of a sofa backrest or armrest may appear as separate regions; tune the vocabulary, `min_area` and thresholds to reduce such small regions.
- Recall depends on the vocabulary: the default list covers common indoor surfaces; arcade rooms and similar scenes need extra words in `wevisone_prompts` such as `arcade machine`, `air hockey table`, `claw machine`, `pinball machine`, `stool`, `bench`. More categories and instances mean longer text generation (the comparison script's 14-category probe list grew to 20 categories: 8.5s → 17.6s on an arcade scene; this node's default 12 categories measured about 8.2s on the same arcade scene). `wevisone_prompts` only accepts comma/newline-separated short category names; long phrases or natural-language descriptions such as `flat upward-facing surfaces where objects can be placed` are treated as a single intent and return only 0–2 mattes or malformed output.
- The default vocabulary targets indoor scenes: outdoor, beach or boat-cabin scenes may misdetect sand and roofs as `floor` / `bed` while missing real surfaces such as wooden decks; rewrite the vocabulary for such scenes and expect both large false positives and misses.
- Labels come from category names returned by the model and may be misclassified (measured: the whole boho sofa labeled `bed`, arcade cabinet tops labeled `chair seat`, and `mattress` appearing with the 14-category probe list), so treat them as coarse hints only.
- An empty `wevisone_prompts` (or only commas / whitespace) raises an error; it only accepts comma/newline-separated short category names, not natural-language sentences.
- The soft alpha from WeVisOne is binarized inside this node, so only binary masks are returned; if smooth / translucent edges are needed, feather the output afterwards or use the core `WeVisOneDetect` directly to keep the mattes.
- Due to segmentation granularity, seats of densely repeated small objects (such as rows of classroom chairs) may split into two adjacent pieces; raise `min_area` or adjust the prompts when needed.
- Repeated runs over the same batch reuse models already loaded upstream; with `use_cache` enabled the node caches final per-frame surface results and region metadata on disk (no model weights, prompt embeddings or GPU intermediates are cached), skipping MoGe and WeVisOne inference on hits; turn `use_cache` off to force recalculation.
- Peak VRAM is dominated by MoGe (about 14–15GB for a single image with MoGe-2, about 12GB with MoGe-3 ViT-L, about 32GB for B=2 with MoGe-2); split batches or lower `resolution_level` when VRAM is tight. Per-image time is roughly 8–19s with the default 12 categories (the first call may be slower while loading models).
