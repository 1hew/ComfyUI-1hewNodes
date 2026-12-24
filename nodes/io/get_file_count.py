from __future__ import annotations

import hashlib
import os

from comfy_api.latest import io

from ...utils import make_ui_text
from ...utils._archive_io import (
    ARCHIVE_EXTENSIONS,
    ArchiveError,
    ArchiveReader,
    archive_fingerprint,
    archive_member_basename,
    join_archive_spec,
    split_archive_spec,
)

FILE_TYPE_EXTENSIONS = {
    "image": {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"},
    "video": {".webm", ".mp4", ".mkv", ".gif", ".mov", ".avi"},
    "psd": {".psd"},
    "txt": {".txt"},
}


class GetFileCount(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_GetFileCount",
            display_name="Get File Count",
            category="1hewNodes/io",
            inputs=[
                io.String.Input("folder", default=""),
                io.Combo.Input(
                    "type",
                    default="image",
                    options=["image", "video", "psd", "txt"],
                ),
                io.Boolean.Input("filename_suffix", default=False),
                io.Boolean.Input("include_subdir", default=True),
            ],
            outputs=[
                io.Int.Output(display_name="count"),
                io.String.Output(display_name="folder"),
                io.String.Output(display_name="filename", is_output_list=True),
                io.String.Output(display_name="file_path", is_output_list=True),
                io.Boolean.Output(display_name="include_subdir"),
            ],
        )

    @staticmethod
    def _resolve_archive_path(folder: str) -> str:
        raw = str(folder or "").strip().strip('"').strip("'")
        if not raw:
            return ""
        if os.path.isfile(raw) or os.path.isabs(raw):
            return os.path.abspath(raw)
        try:
            import folder_paths

            get_input_dir = getattr(folder_paths, "get_input_directory", None)
            if callable(get_input_dir):
                base_dir = get_input_dir()
            else:
                base_dir = folder_paths.get_temp_directory()
        except Exception:
            base_dir = ""
        if base_dir:
            candidate = os.path.abspath(os.path.join(base_dir, raw))
            if os.path.isfile(candidate):
                return candidate
        return os.path.abspath(raw)

    @classmethod
    def get_paths(cls, folder, include_subdir, extensions):
        raw = str(folder or "").strip().strip('"').strip("'")
        if not raw:
            return []
        try:
            archive_part, member = split_archive_spec(raw)
        except ArchiveError as exc:
            print(f"[1hewNodes] {exc}")
            return []

        archive_path = ""
        if member:
            archive_path = cls._resolve_archive_path(archive_part)
            if not os.path.isfile(archive_path):
                return []
            try:
                with ArchiveReader(archive_path) as reader:
                    entry = reader.find_entry(member)
                    if entry is None or entry.extension not in extensions:
                        return []
                    return [join_archive_spec(archive_path, entry.rel_path)]
            except ArchiveError as exc:
                print(f"[1hewNodes] {exc}")
                return []

        candidate = cls._resolve_archive_path(archive_part)
        is_zip = (
            bool(candidate)
            and os.path.isfile(candidate)
            and os.path.splitext(candidate)[1].lower() in ARCHIVE_EXTENSIONS
        )
        if is_zip:
            try:
                with ArchiveReader(candidate) as reader:
                    entries = reader.entries_for(
                        extensions,
                        bool(include_subdir),
                    )
                    return [
                        join_archive_spec(candidate, entry.rel_path)
                        for entry in entries
                    ]
            except ArchiveError as exc:
                print(f"[1hewNodes] {exc}")
                return []

        if not os.path.isdir(folder):
            return []

        paths = []
        if include_subdir:
            for root, _dirs, files in os.walk(folder):
                for file in files:
                    if os.path.splitext(file)[1].lower() in extensions:
                        paths.append(os.path.join(root, file))
        else:
            for file in os.listdir(folder):
                path = os.path.join(folder, file)
                if (
                    os.path.isfile(path)
                    and os.path.splitext(file)[1].lower() in extensions
                ):
                    paths.append(path)

        # 确保排序一致，避免不同平台/文件系统顺序差异
        paths.sort(key=lambda x: x.lower())
        return paths

    @staticmethod
    def get_filename(path: str, filename_suffix: bool) -> str:
        name = archive_member_basename(path)
        if filename_suffix:
            return name
        return os.path.splitext(name)[0]

    @classmethod
    def IS_CHANGED(
        cls,
        folder: str,
        type: str,
        filename_suffix: bool,
        include_subdir: bool,
        **kwargs,
    ):
        extensions = FILE_TYPE_EXTENSIONS.get(str(type or "").strip().lower(), set())

        raw = str(folder or "").strip().strip('"').strip("'")
        try:
            archive_part, member = split_archive_spec(raw)
        except ArchiveError:
            return float("nan")
        candidate = cls._resolve_archive_path(archive_part)
        is_zip_input = bool(member) or (
            bool(candidate)
            and os.path.isfile(candidate)
            and os.path.splitext(candidate)[1].lower() in ARCHIVE_EXTENSIONS
        )
        if is_zip_input:
            paths = cls.get_paths(folder, include_subdir, extensions)
            if not paths:
                return float("nan")
            m = hashlib.sha256()
            m.update(archive_fingerprint(candidate).encode())
            m.update(
                (
                    f"|type:{str(type or '').strip().lower()}"
                    f"|include_subdir:{bool(include_subdir)}"
                    f"|filename_suffix:{bool(filename_suffix)}"
                ).encode()
            )
            for path in paths:
                m.update(f"|{path}".encode())
            return m.hexdigest()

        if not os.path.isdir(folder):
            return float("nan")

        paths = cls.get_paths(folder, include_subdir, extensions)
        m = hashlib.sha256()
        # 这里对文件“路径列表”做哈希，作为 IS_CHANGED 的变化依据：
        # - 计数的变化通常来自文件新增/删除
        # - 只哈希路径比哈希 mtime 更轻量，适合本节点用途
        # - 下游如按 index 加载图片/视频，一般会自行处理内容变化

        for path in paths:
            m.update(path.encode())

        return m.hexdigest()

    @classmethod
    def execute(
        cls,
        folder: str,
        type: str,
        filename_suffix: bool,
        include_subdir: bool,
    ) -> io.NodeOutput:
        extensions = FILE_TYPE_EXTENSIONS.get(str(type or "").strip().lower(), set())

        paths = cls.get_paths(folder, include_subdir, extensions)
        count = len(paths)
        filename = [cls.get_filename(path, filename_suffix) for path in paths]
        file_path = list(paths)
        return io.NodeOutput(
            count,
            folder,
            filename,
            file_path,
            include_subdir,
            ui=make_ui_text(str(count)),
        )
