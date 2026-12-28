# 保存路径说明：
# - 默认文件名 "zip/ComfyUI"（相对路径）会在 ComfyUI 的 output 目录下创建 zip；
# - source_path 可填 output 目录下的相对路径或 output 内的绝对路径，每行一个；
# - 相对路径会按 output 目录解析，绝对路径必须仍位于 output 目录内。
from __future__ import annotations

import asyncio
import os
import time
import zipfile
from typing import Optional

import folder_paths
from comfy_api.latest import io

from ...utils._archive_io import (
    ArchiveError,
    MAX_ARCHIVE_MEMBERS,
    is_ignored_archive_member,
    normalize_member_path,
)
from ...utils._file_ops import (
    is_absolute_like,
    sanitize_filename_prefix,
    split_prefix_to_dir_and_stem,
)
from ...utils._list_inputs import first_input

_PATH_LOCK: Optional[asyncio.Lock] = None


def _next_increment_path(directory: str, stem: str) -> str:
    counter = 1
    while True:
        candidate = os.path.join(directory, f"{stem}_{counter:05}_.zip")
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def _norm_case(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _root_real(output_root: str) -> str:
    return os.path.normcase(os.path.realpath(output_root))


def _is_within_root(path: str, root_real: str) -> bool:
    try:
        candidate = os.path.normcase(os.path.realpath(path))
        return os.path.commonpath((root_real, candidate)) == root_real
    except ValueError:
        return False


def _resolve_source_token(token: str, output_root: str, root_real: str) -> str:
    raw = str(token or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    normalized = raw.replace("\\", os.sep).replace("/", os.sep)
    if os.path.isabs(normalized) or os.path.splitdrive(normalized)[0]:
        candidate = os.path.abspath(normalized)
    else:
        candidate = os.path.abspath(os.path.join(output_root, normalized))
    if not _is_within_root(candidate, root_real):
        raise ValueError(f"source_path 超出输出目录: {token!r}")
    if not os.path.exists(candidate):
        raise ValueError(f"source_path 不存在: {token!r}")
    return candidate


def _resolve_target_path(
    filename: str,
    auto_increment: bool,
    output_root: str,
    root_real: str,
) -> str:
    raw = str(filename or "").strip().strip('"').strip("'")
    if not raw:
        raw = "zip/ComfyUI"

    if is_absolute_like(raw):
        dir_part, stem = split_prefix_to_dir_and_stem(raw)
        target_dir = (
            os.path.abspath(dir_part)
            if dir_part
            else os.path.abspath(output_root)
        )
    else:
        safe_prefix = sanitize_filename_prefix(raw, "zip")
        dir_part, stem = split_prefix_to_dir_and_stem(safe_prefix)
        target_dir = (
            os.path.abspath(os.path.join(output_root, dir_part.replace("/", os.sep)))
            if dir_part
            else os.path.abspath(output_root)
        )

    if not _is_within_root(target_dir, root_real):
        raise ValueError(f"filename 超出输出目录: {filename!r}")
    os.makedirs(target_dir, exist_ok=True)
    if not _is_within_root(target_dir, root_real):
        raise ValueError(f"filename 超出输出目录: {filename!r}")

    if auto_increment:
        out_path = _next_increment_path(target_dir, stem)
    else:
        out_path = os.path.join(target_dir, f"{stem}.zip")
    if not _is_within_root(out_path, root_real):
        raise ValueError(f"filename 超出输出目录: {filename!r}")
    return os.path.abspath(out_path)


def _collect_source_files(
    sources: list[str],
    output_root: str,
    target_path: str,
    root_real: str,
) -> list[tuple[str, str]]:
    entries: dict[str, str] = {}
    target_norm = _norm_case(target_path)

    def add_candidate(path: str) -> None:
        if not os.path.isfile(path):
            return
        if _norm_case(path) == target_norm:
            return
        if os.path.islink(path) and not _is_within_root(path, root_real):
            return
        try:
            rel = os.path.relpath(path, output_root).replace(os.sep, "/")
            arcname = normalize_member_path(rel)
        except (ValueError, ArchiveError):
            return
        if is_ignored_archive_member(arcname):
            return
        if arcname in entries:
            return
        entries[arcname] = path
        if len(entries) > MAX_ARCHIVE_MEMBERS:
            raise ValueError(
                f"可打包文件数量超过上限 {MAX_ARCHIVE_MEMBERS}，请缩小 source_path"
            )

    for source in sources:
        if os.path.isfile(source):
            add_candidate(source)
            continue
        for root, dirs, files in os.walk(source, followlinks=False):
            kept_dirs: list[str] = []
            for name in sorted(dirs):
                dir_path = os.path.join(root, name)
                if os.path.islink(dir_path):
                    continue
                rel_dir = os.path.relpath(dir_path, output_root).replace(os.sep, "/")
                if is_ignored_archive_member(rel_dir):
                    continue
                kept_dirs.append(name)
            dirs[:] = kept_dirs
            for name in sorted(files):
                add_candidate(os.path.join(root, name))

    return sorted(entries.items(), key=lambda item: (item[0].casefold(), item[0]))


def _write_zip_file(
    target_path: str,
    entries: list[tuple[str, str]],
    compression_level: int,
) -> None:
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    tmp_path = os.path.join(
        target_dir,
        f".{os.path.basename(target_path)}.{time.time_ns()}.{os.getpid()}.tmp",
    )
    level = max(0, min(9, int(compression_level)))
    compression = zipfile.ZIP_STORED if level == 0 else zipfile.ZIP_DEFLATED
    try:
        with zipfile.ZipFile(
            tmp_path,
            "w",
            compression=compression,
            compresslevel=level if compression == zipfile.ZIP_DEFLATED else None,
            strict_timestamps=False,
        ) as archive:
            for arcname, source in entries:
                archive.write(source, arcname)
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


class SaveZip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_SaveZip",
            display_name="Save Zip",
            category="1hewNodes/io",
            # source_path 若接列表输出（如 Get File Count 的 file_path 列表）必须整包
            # 接收：否则空列表会让 ComfyUI 逐项映射取 v[-1] 抛 IndexError。
            is_input_list=True,
            inputs=[
                io.String.Input(
                    "source_path",
                    default="",
                    tooltip=(
                        "要打包的文件或目录，每行一个；相对路径按 ComfyUI output "
                        "目录解析，也接受 output 目录内的绝对路径。可直接连接 "
                        "Save Image/Video/SVG/Text 的 file_path 输出；接列表输出时"
                        "各项合并为一个 zip。"
                    ),
                ),
                io.String.Input(
                    "filename",
                    default="zip/ComfyUI",
                    tooltip=(
                        "zip 保存前缀，按 ComfyUI output 目录解析；"
                        "自动追加 .zip 后缀。"
                    ),
                ),
                io.Boolean.Input(
                    "auto_increment",
                    default=True,
                    tooltip="为 True 时自动编号；为 False 时固定文件名并覆盖。",
                ),
                io.Int.Input(
                    "compression_level",
                    default=6,
                    min=0,
                    max=9,
                    step=1,
                    tooltip="ZIP 压缩级别：0 为仅存储，9 为最高压缩。",
                ),
            ],
            outputs=[
                io.String.Output(display_name="file_path"),
                io.Int.Output(display_name="count"),
            ],
            is_output_node=True,
        )

    @staticmethod
    def _source_path_text(source_path) -> str:
        """把 is_input_list 下的 source_path（字符串或字符串列表）归一化为多行文本。"""
        if source_path is None:
            return ""
        if isinstance(source_path, (list, tuple)):
            lines: list[str] = []
            for item in source_path:
                text = SaveZip._source_path_text(item)
                if text:
                    lines.append(text)
            return "\n".join(lines)
        return str(source_path)

    @classmethod
    async def execute(
        cls,
        source_path: str = "",
        filename: str = "zip/ComfyUI",
        auto_increment: bool = True,
        compression_level: int = 6,
    ) -> io.NodeOutput:
        source_path = cls._source_path_text(source_path)
        filename_value = first_input(filename, "")
        filename = "" if filename_value is None else str(filename_value)
        auto_increment = bool(first_input(auto_increment, True))
        compression_level = int(first_input(compression_level, 6))

        raw_sources = [
            line.strip()
            for line in source_path.splitlines()
            if line.strip()
        ]
        if not raw_sources:
            return io.NodeOutput("", 0)

        output_root = os.path.abspath(folder_paths.get_output_directory())
        os.makedirs(output_root, exist_ok=True)
        root_real = _root_real(output_root)
        sources = [
            resolved
            for resolved in (
                _resolve_source_token(token, output_root, root_real)
                for token in raw_sources
            )
            if resolved
        ]
        if not sources:
            return io.NodeOutput("", 0)

        global _PATH_LOCK
        if _PATH_LOCK is None:
            _PATH_LOCK = asyncio.Lock()

        async with _PATH_LOCK:
            target_path = _resolve_target_path(
                filename, auto_increment, output_root, root_real
            )
            entries = await asyncio.to_thread(
                _collect_source_files,
                sources,
                output_root,
                target_path,
                root_real,
            )
            if not entries:
                print(
                    "[1hewNodes][Save Zip] 未找到可打包的文件，"
                    f"source_path={source_path!r}"
                )
                return io.NodeOutput("", 0)
            await asyncio.to_thread(
                _write_zip_file,
                target_path,
                entries,
                compression_level,
            )

        return io.NodeOutput(target_path, len(entries))
