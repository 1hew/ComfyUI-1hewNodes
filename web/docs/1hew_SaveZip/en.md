# Save Zip - Package output files or folders into a zip archive

**Node Purpose:** `Save Zip` packages files or folders inside ComfyUI's `output` directory into a standard `.zip` archive and returns the absolute zip path plus the number of files written. It pairs naturally with the `file_path` outputs of `Save Image`, `Save Video`, `Save SVG`, and `Save Text`.

## Inputs

| Name | Port | Type | Default | Range | Description |
| ---- | ---- | ---- | ------- | ----- | ----------- |
| `source_path` | - | STRING | `""` | - | Files or folders to package, one per line; a STRING list can also be connected directly (its items are joined into one multi-line value and packed into the same zip). Relative paths resolve against ComfyUI's `output` directory; absolute paths inside `output` are also accepted. Connect the `file_path` output of `Save Image` / `Save Video` / `Save SVG` / `Save Text` directly (multi-line values are processed line by line). Folders are scanned recursively. |
| `filename` | - | STRING | `zip/ComfyUI` | - | Zip filename prefix resolved against ComfyUI's `output` directory; `.zip` is appended automatically. Absolute paths inside `output` are also accepted. |
| `auto_increment` | - | BOOLEAN | `true` | - | When `true`, writes `prefix_00001_.zip` style auto-incremented files; when `false`, writes `prefix.zip` and overwrites an existing file. |
| `compression_level` | - | INT | `6` | 0-9 | ZIP compression level: `0` stores files without compression, `9` applies maximum compression. |

## Outputs

| Name | Type | Description |
|------|------|-------------|
| `file_path` | STRING | Absolute path of the generated zip, or an empty string when nothing was packaged. |
| `count` | INT | Number of files actually written into the zip, or `0` when nothing was packaged. |

## Features

- Output-only path allowlist: both `source_path` and `filename` must resolve inside ComfyUI's `output` directory. Paths such as `../outside.txt` or absolute paths outside `output` raise an error so arbitrary local files cannot be packed accidentally.
- Multi-path input: `source_path` accepts one file or folder per line, and also a STRING list (list items are joined into a multi-line value and packed into the same zip); duplicate paths are de-duplicated and packed once.
- Recursive folders: directories are walked recursively. Symlinked folders are not followed, and symlinked files pointing outside `output` are skipped.
- Archive member names: members are stored relative to the `output` directory (for example `images/a.png`), preserving subfolder structure and matching the `Load Image` / `Load Video` / `Load PS` / `Load Text` archive readers.
- Filtering: matches the archive reader and skips `__MACOSX`, dot-prefixed hidden entries, `Thumbs.db`, `desktop.ini`, `.DS_Store`, and Windows-reserved names, along with paths containing `..`, colons, or invalid Windows trailing characters.
- Target exclusion: the target zip itself is always skipped, so packaging the whole `output` directory does not read the previous/overwritten archive back into itself.
- Deterministic order: entries are sorted case-insensitively by archive path before writing, matching the reader ordering.
- Atomic write: the archive is written to a same-folder temporary file and moved into place with `os.replace`; a failed write cleans up the temporary file and leaves any existing target intact.
- Encoding: member names are written as UTF-8, so non-ASCII filenames round-trip correctly.
- Member limit: at most 8192 files per archive (the same limit as the archive readers); exceeding it raises an error suggesting a narrower `source_path`.
- Empty result: when `source_path` is empty (empty string, empty list, or unconnected), the folder contains only filtered files, or only the target zip is present, no zip is created and `("", 0)` is returned with a console notice.

## Typical Usage

- Connect `Save Image.file_path` to `source_path` to bundle all saved images into one zip.
- Package an `output/images` folder or a selection of files while keeping their subfolder layout.
- Join several `Save Text` / `Save SVG` output paths into a multi-line `source_path` and archive them together.

## Notes & Tips

- Only paths inside the `output` directory are accepted; do not pass `input`, `temp`, or arbitrary local directories.
- When packing folders, prefer a specific subfolder over the entire `output` directory, which may contain many historical files or other zips.
- A `.zip` extension in `filename` is normalized so the final file always ends with `.zip` exactly once.
- Only regular files are written; empty folders are not stored as explicit zip directory entries.
- When round-tripping through this pack's loaders, keep in mind their per-member limit (512 MB) and member-count limit (8192).
