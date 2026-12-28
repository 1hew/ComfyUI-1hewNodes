# 保存路径说明：
# - 默认文件名 "text/ComfyUI"（相对路径）会将文本保存到 ComfyUI 配置的 output 目录下。
# - output 目录由 folder_paths.get_output_directory() 决定：
#   * 无 --output-directory 参数 → 默认 <comfyui_root>/output
#   * 带 --output-directory <路径> 参数 → 自定义路径
# - 输入绝对路径时会跳过 output 目录，直接保存到指定位置。
from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Optional

import folder_paths
from comfy_api.latest import io, ui

from ...utils._json_ops import pretty_json_text

from ...utils._text_metadata import build_metadata_block

from ...utils._file_ops import (
    is_absolute_like,
    sanitize_filename_prefix,
    split_prefix_to_dir_and_stem,
)
from ...utils._list_inputs import first_input

_PATH_LOCK: Optional[asyncio.Lock] = None


def _next_increment_path(directory: str, stem: str, extension: str = "txt") -> str:
    counter = 1
    while True:
        candidate = os.path.join(directory, f"{stem}_{counter:05}_.{extension}")
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def _format_payload(text: str, file_format: str) -> str:
    """json 格式在内容合法时做缩进格式化，其它格式原样保存。"""
    if file_format != "json":
        return text
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (TypeError, ValueError):
        return text


def _collect_workflow_metadata(cls: type) -> dict:
    """Collect the UI workflow and API prompt for drag-and-drop replay."""
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return {}

    metadata: dict = {}
    extra = getattr(hidden, "extra_pnginfo", None)
    if isinstance(extra, dict):
        workflow = extra.get("workflow")
        if isinstance(workflow, str):
            try:
                workflow = json.loads(workflow)
            except ValueError:
                pass
        if workflow is not None:
            metadata["workflow"] = workflow

    prompt = getattr(hidden, "prompt", None)
    if prompt is not None:
        metadata["prompt"] = prompt
    return metadata


def _coerce_text(value, file_format: str) -> str:
    """Turn the wildcard input into the text that is written to disk.

    str/bytes pass through; JSON-safe containers become pretty JSON text;
    scalars become their JSON or plain-text form depending on the target
    format. Python-only values (set, complex, tensors) are rejected instead
    of being silently stringified, so a .json file can never contain garbage.
    """
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return ("true" if value else "false") if file_format == "json" else str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Save Text 不支持非有限浮点数 {value!r}")
        return json.dumps(value) if file_format == "json" else str(value)
    if isinstance(value, (dict, list, tuple)):
        if file_format == "csv":
            raise ValueError(
                "Save Text 的 csv 格式只接受文本；dict/list 请改用 json 格式"
            )
        return pretty_json_text(value)
    raise ValueError(
        "Save Text 只接受 JSON 安全类型"
        "（str/bytes/dict/list/int/float/bool/None），"
        f"收到 {type(value).__name__}"
    )


class SaveText(io.ComfyNode):
    FORMAT_EXTENSIONS = {
        "txt": "txt",
        "csv": "csv",
        "md": "md",
        "json": "json",
    }
    DEFAULT_FORMAT = "txt"

    @staticmethod
    def _text_items(text) -> list:
        """把 is_input_list 下的 text 输入归一化为待保存的内容列表。

        - None / (None,) / [] → 空（未连接或空列表直通）
        - list（Load Zip 的 text / json、Data Path Extract 等列表输出）→ 逐项保存
        - 其它单值（str / bytes / dict / tuple / 数字 / 布尔）→ 作为一个文件保存
        """
        if text is None:
            return []
        if isinstance(text, list):
            return [item for item in text if item is not None]
        if isinstance(text, tuple) and len(text) == 1 and text[0] is None:
            return []
        return [text]

    @classmethod
    def _preview_ui(
        cls,
        texts,
        output_paths: Optional[list[str]] = None,
        base_dir: Optional[str] = None,
    ) -> dict:
        text_values = [str(item) for item in texts]
        ui_data: dict = {
            "text": list(text_values),
            "output": list(text_values),
        }
        abs_paths = [os.path.abspath(path) for path in (output_paths or []) if path]
        if not abs_paths:
            return ui_data

        ui_data["file_path"] = abs_paths
        if not base_dir:
            return ui_data

        saved: list = []
        for abs_output in abs_paths:
            try:
                rel_path = os.path.relpath(abs_output, os.path.abspath(base_dir))
                if rel_path.startswith("..") or os.path.isabs(rel_path):
                    continue
                rel_path = rel_path.replace("\\", "/")
                subfolder, filename = os.path.split(rel_path)
                if filename:
                    saved.append(
                        ui.SavedResult(
                            filename,
                            "" if subfolder == "." else subfolder,
                            io.FolderType.output,
                        )
                    )
            except Exception:
                continue
        if saved:
            ui_data["texts"] = saved
        return ui_data

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_SaveText",
            display_name="Save Text",
            category="1hewNodes/io",
            # 列表输入（如 Load Zip 的 text / json 输出）必须整包接收：否则空列表会让
            # ComfyUI 逐项映射取 v[-1] 抛 IndexError，中止整条 prompt。
            is_input_list=True,
            inputs=[
                io.Custom("*").Input(
                    "text",
                    optional=True,
                    tooltip=(
                        "要保存的内容；支持 JSON 安全类型（str/dict/list/int/float/bool）。"
                        "接列表输出（如 Load Zip 的 text/json）时逐项各存一个文件；"
                        "单个 dict/list 会按 JSON 文本写入；csv 格式只接受文本。"
                        "不连接或空列表时为空，节点预览会同步清空。"
                    ),
                ),
                io.String.Input("filename", default="text/ComfyUI"),
                io.Combo.Input(
                    "format",
                    default=cls.DEFAULT_FORMAT,
                    options=list(cls.FORMAT_EXTENSIONS),
                    tooltip=(
                        "输出格式：txt / csv / md / json，默认 txt。"
                        "json 会在内容合法时自动缩进格式化；csv/json 不追加元数据。"
                    ),
                ),
                io.Boolean.Input(
                    "auto_increment",
                    default=True,
                    tooltip="为 True 时自动编号；为 False 时固定文件名并覆盖。",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=True,
                    tooltip="为 True 时写入文件；为 False 时不保存到磁盘。",
                ),
                io.Boolean.Input(
                    "save_metadata",
                    default=True,
                    tooltip=(
                        "为 True 时将 workflow/prompt 元数据写入文件末尾；"
                        "把生成的文件拖入 ComfyUI 即可复现工作流。"
                        "csv/json 格式会跳过元数据，避免破坏文件结构。"
                    ),
                ),
            ],
            outputs=[
                io.String.Output(display_name="file_path"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def validate_inputs(cls, **kwargs):
        return True

    @classmethod
    async def execute(
        cls,
        text=None,
        filename: str = "text/ComfyUI",
        format: str = DEFAULT_FORMAT,
        auto_increment: bool = True,
        save_output: bool = True,
        save_metadata: bool = True,
    ) -> io.NodeOutput:
        items = cls._text_items(text)
        if not items:
            # 显式发送空 UI，前端 onExecuted 会清空上一次的预览内容。
            return io.NodeOutput("", ui={"text": [""], "output": [""]})

        filename_value = first_input(filename, "")
        filename = "" if filename_value is None else str(filename_value)
        format_value = first_input(format, cls.DEFAULT_FORMAT)
        final_format = str(format_value or cls.DEFAULT_FORMAT).strip().lower()
        if final_format not in cls.FORMAT_EXTENSIONS:
            raise ValueError(
                f"format 仅支持 {', '.join(cls.FORMAT_EXTENSIONS)}，收到 {format_value!r}"
            )
        extension = cls.FORMAT_EXTENSIONS[final_format]
        auto_increment = bool(first_input(auto_increment, True))
        save_output = bool(first_input(save_output, True))
        save_metadata = bool(first_input(save_metadata, True))

        text_values = [_coerce_text(item, final_format) for item in items]
        if not save_output:
            return io.NodeOutput("", ui=cls._preview_ui(text_values))

        metadata_block = None
        if save_metadata:
            if final_format in {"txt", "md"}:
                metadata_block = _collect_workflow_metadata(cls)
            else:
                print(
                    f"[1hewNodes][Save Text] format={final_format} 时跳过元数据，"
                    "避免破坏文件结构"
                )

        safe_filename_prefix = sanitize_filename_prefix(filename, "text")

        global _PATH_LOCK
        if _PATH_LOCK is None:
            _PATH_LOCK = asyncio.Lock()

        raw_prefix = str(filename or "").strip()
        abs_prefix = is_absolute_like(raw_prefix)
        base_dir = folder_paths.get_output_directory()

        if abs_prefix:
            target_dir_raw, stem = split_prefix_to_dir_and_stem(raw_prefix)
            target_dir = (
                os.path.abspath(target_dir_raw)
                if target_dir_raw
                else os.path.abspath(base_dir)
            )
        else:
            rel_dir_raw, stem = split_prefix_to_dir_and_stem(safe_filename_prefix)
            rel_dir = rel_dir_raw.replace("/", os.sep) if rel_dir_raw else ""
            target_dir = os.path.abspath(os.path.join(base_dir, rel_dir))

        os.makedirs(target_dir, exist_ok=True)

        file_paths: list[str] = []
        async with _PATH_LOCK:
            for index, text_value in enumerate(text_values):
                file_text = _format_payload(text_value, final_format)
                if metadata_block is not None:
                    file_text = build_metadata_block(file_text, metadata_block)
                if auto_increment:
                    out_path = _next_increment_path(target_dir, stem, extension)
                elif index == 0:
                    out_path = os.path.join(target_dir, f"{stem}.{extension}")
                else:
                    out_path = os.path.join(
                        target_dir, f"{stem}_{index:03d}.{extension}"
                    )
                await asyncio.to_thread(cls._write_text_file, out_path, file_text)
                file_paths.append(os.path.abspath(out_path))

        return io.NodeOutput(
            "\n".join(file_paths),
            ui=cls._preview_ui(
                text_values,
                output_paths=file_paths,
                base_dir=base_dir,
            ),
        )

    @staticmethod
    def _write_text_file(path: str, text: str) -> None:
        # 与 ComfyUI 原生 Save Text 一致，固定 UTF-8。
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
