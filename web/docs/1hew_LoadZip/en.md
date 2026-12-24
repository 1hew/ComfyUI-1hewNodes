# Load Zip - Read images, masks, videos, audio, text and JSON from a zip archive

**Node Purpose:** `Load Zip` opens a `.zip` archive and exposes its readable contents by type as lists: `image` / `mask` lists, `video` / `audio` lists, `text` / `json` lists, and a list of loaded `filename`s. Archive members are safely extracted into ComfyUI's temp archive cache before decoding, with hidden/system-junk filtering, path-safety checks, member limits, and archive-fingerprint change tracking.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `file` | - | STRING | `""` | - | Path of the `.zip` archive. Relative paths resolve against ComfyUI's `input` directory (falling back to `output`, `temp`, and the working directory); absolute paths are also accepted. Use the node's upload button or drop a `.zip` onto the node to upload it to `input/1hew_uploads_archives/` and fill this field automatically. |
| `include_subdir` | - | BOOLEAN | `true` | - | Include members inside subfolders. When `false`, only root-level archive members are read. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `image` | IMAGE LIST | List of decoded images in deterministic relative-path order, one `[1, H, W, C]` tensor per image with its original dimensions preserved (no resizing or cropping between images, so mixed-size archives stay lossless). Sidecar files ending with `_mask.png` or `.mask.png` are treated as masks, not images. |
| `mask` | MASK LIST | List of masks aligned by index with `image`, one `[1, H, W]` tensor per image. For each image, combines image alpha/transparency with a matching sidecar mask file ending in `_mask.png` or `.mask.png` converted from its black-and-white/grayscale pixels to `[0, 1]`; sidecar masks are resized to their image size when needed. |
| `video` | VIDEO LIST | One video wrapper per supported video member, in deterministic relative-path order. Wrappers reference the extracted cache files. |
| `audio` | AUDIO LIST | One decoded audio object (`waveform` + `sample_rate`) per supported audio member, in deterministic relative-path order. |
| `text` | STRING LIST | Decoded contents of `.txt` / `.md` members in deterministic relative-path order; UTF-16 BOM, UTF-8 (with or without BOM), and GBK are detected, newlines are normalized, and trailing Save Text metadata blocks are stripped. |
| `json` | STRING LIST | Decoded contents of `.json` members in deterministic relative-path order, returned as JSON text (not parsed); connect it to a JSON/data-path node when structured access is needed. |
| `filename` | STRING LIST | Relative member paths (POSIX-style) of the successfully loaded primary files (images, videos, audio, text, JSON), in deterministic order. Sidecar mask files and skipped/unreadable files are not included. |

## Features

- Supported member types: images `.png` / `.jpg` / `.jpeg` / `.bmp` / `.tiff` / `.webp`; videos `.avi` / `.mkv` / `.mov` / `.mp4` / `.webm` / `.wmv` / `.flv` / `.gif` / `.m4v` / `.qt`; audio `.wav` / `.mp3` / `.flac` / `.ogg` / `.opus` / `.m4a` / `.aac` / `.wma` / `.aiff` / `.aif`; text `.txt` / `.md`; JSON `.json`.
- Sidecar masks: images whose basename ends with `_mask.png` or `.mask.png` are excluded from `image` and used as masks for the same-stem image in the same folder. Unmatched mask files are ignored; an image without a sidecar still gets its alpha-derived mask (or a zero mask).
- Per-image dimensions: `image` and `mask` are list outputs, so each pair keeps its own width, height, and channel count instead of being forced into one batch. Use `Image List to Batch` / list-aware nodes when a downstream node needs a batch.
- Filtering and safety: skips `__MACOSX`, dot-prefixed hidden entries, `Thumbs.db`, `desktop.ini`, `.DS_Store`, and Windows-reserved names; rejects `..`, absolute paths, drive letters, colons, and invalid Windows trailing characters; skips symlinked or encrypted members instead of extracting them.
- Limits: at most 8192 archive members, 512 MB declared/actual extracted size per member, 2 GB total extraction per run (shared with other archive readers), and 32 MB per text/JSON file. Oversized or corrupt members are skipped individually without dropping other valid members.
- Stable cache: extracted files are written atomically under `temp/1hew_archive_cache/<archive_key>/extracted/`, preserving relative paths and Unicode names; the key comes from the archive's real path, size, and modification time. Cache folders unused for 7 days are pruned periodically. Files are reused only when their stored size matches.
- Change tracking: `IS_CHANGED` hashes the archive path/size/mtime fingerprint plus `include_subdir`, so replacing the archive or toggling the subfolder option refreshes outputs on the next run.
- Empty result: missing files, non-`.zip` inputs, empty archives, or archives with no supported/readable members return empty lists for all outputs, with a console notice.

## Typical Usage

- Upload or drop a `.zip` containing images plus `_mask.png` / `.mask.png` files, then connect the image/mask lists to list-aware image workflows (`Image List to Batch` converts to a batch when needed).
- Read mixed media packs: images, videos, audio, text, and JSON arrive on their own typed ports without manually pointing a loader at each member.
- Use the `filename` list to keep track of original archive paths when saving or pairing outputs.

## Notes & Tips

- Only `.zip` is supported; `.7z`, `.rar`, and encrypted members are not decrypted.
- All seven outputs (`image`, `mask`, `video`, `audio`, `text`, `json`, `filename`) are ComfyUI list outputs; downstream nodes that expect a single object or batch should use list-aware/selector/convert nodes.
- `json` returns raw JSON text in list form; use a JSON parsing/data-path node for structured access.
- `Load Image`, `Load Text`, `Load Video`, `Load Video to Image`, `Load PS`, and `Get File Count` can still read a `.zip` path directly as a read-only folder; `Load Zip` is the one-stop multi-type loader.
- Video/audio list previews: connect `video` to this pack's `Save Video` to save and display every video result together, and connect `audio` to this pack's `Save Audio` to save and display every audio player (core `Preview Audio` can also audition audio).
- Extracted files live in ComfyUI's temp directory and are treated as disposable cache; clearing `temp` only removes the cache and the next run recreates it.
