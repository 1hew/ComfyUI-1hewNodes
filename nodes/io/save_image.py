# 保存路径说明：
# - 默认文件名 "image/ComfyUI"（相对路径）会将图片保存到 ComfyUI 配置的 output 目录下。
# - output 目录由 folder_paths.get_output_directory() 决定：
#   * 无 --output-directory 参数 → 默认 <comfyui_root>/output
#   * 带 --output-directory <路径> 参数 → 自定义路径
# - 输入绝对路径时会跳过 output 目录，直接保存到指定位置。
from __future__ import annotations

import asyncio
import json
import os
from typing import Optional

import folder_paths
import numpy as np
import torch
from comfy_api.latest import io, ui
from PIL import Image, PngImagePlugin

from ...utils._file_ops import (
    is_absolute_like,
    sanitize_filename_prefix,
    split_prefix_to_dir_and_stem,
)
from ...utils._list_inputs import first_input, list_input_items

_PATH_LOCK: Optional[asyncio.Lock] = None


def _tensor_to_pil(image_tensor: torch.Tensor) -> Image.Image:
    img = image_tensor.detach().to(torch.float32).cpu().clamp(0.0, 1.0).numpy()
    if img.ndim != 3:
        raise ValueError("Save Image expects [H, W, C] tensor per image.")
    channels = int(img.shape[2])
    if channels >= 4:
        arr = np.clip(img[:, :, :4] * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGBA")
    if channels == 3:
        arr = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    if channels == 1:
        arr = np.clip(img[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="L")
    raise ValueError(f"Unsupported image channel count: {channels}")


def _to_batch(image: torch.Tensor) -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise ValueError(
            "Save Image expects IMAGE tensor with shape [B,H,W,C] or [H,W,C]."
        )
    if image.ndim == 4:
        return image
    if image.ndim == 3:
        return image.unsqueeze(0)
    raise ValueError("Save Image expects IMAGE tensor with shape [B,H,W,C] or [H,W,C].")


def _collect_png_text_metadata(cls: type) -> dict[str, str]:
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return {}
    out: dict[str, str] = {}
    extra = getattr(hidden, "extra_pnginfo", None)
    prompt = getattr(hidden, "prompt", None)
    if isinstance(extra, dict):
        for k, v in extra.items():
            out[str(k)] = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    if prompt is not None:
        out["prompt"] = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    return out


def _build_pnginfo(metadata: dict[str, str]) -> Optional[PngImagePlugin.PngInfo]:
    if not metadata:
        return None
    pnginfo = PngImagePlugin.PngInfo()
    for key, value in metadata.items():
        pnginfo.add_text(str(key), str(value))
    return pnginfo


def _next_increment_path(directory: str, stem: str) -> str:
    counter = 1
    while True:
        candidate = os.path.join(directory, f"{stem}_{counter:05}_.png")
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def _preview_filename_prefix(filename_prefix: str) -> str:
    prefix = sanitize_filename_prefix(filename_prefix, "image")
    dir_part, stem = split_prefix_to_dir_and_stem(prefix)
    preview_dir = "1hew_preview"
    if dir_part:
        preview_dir = f"{preview_dir}/{dir_part}"
    return f"{preview_dir}/{stem}"


class SaveImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_SaveImage",
            display_name="Save Image",
            category="1hewNodes/io",
            # 列表输入（如 Load Zip 的 image 输出）必须整包接收：否则空列表会让
            # ComfyUI 逐项映射取 v[-1] 抛 IndexError，中止整条 prompt。
            is_input_list=True,
            inputs=[
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip="要保存的图像；接列表输出（如 Load Zip）时逐项保存；为空或空列表时直接通过。",
                ),
                io.String.Input("filename", default="image/ComfyUI"),
                io.Boolean.Input(
                    "auto_increment",
                    default=True,
                    tooltip="为 True 时使用 ComfyUI 自动编号规则；为 False 时固定文件名并覆盖。",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=True,
                    tooltip="为 True 时写入文件；为 False 时不保存到磁盘并返回空路径。",
                ),
                io.Boolean.Input("save_metadata", default=True),
            ],
            outputs=[
                io.String.Output(display_name="file_path"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    async def execute(
        cls,
        image: Optional[torch.Tensor] = None,
        filename: str = "image/ComfyUI",
        auto_increment: bool = True,
        save_output: bool = True,
        save_metadata: bool = True,
    ) -> io.NodeOutput:
        images = list_input_items(image)
        if not images:
            # 空 UI 让前端清空上一次的图片预览。
            return io.NodeOutput(ui=ui.SavedImages([]))

        filename_value = first_input(filename, "")
        filename = "" if filename_value is None else str(filename_value)
        auto_increment = bool(first_input(auto_increment, True))
        save_output = bool(first_input(save_output, True))
        save_metadata = bool(first_input(save_metadata, True))

        folder_type = io.FolderType.output
        safe_filename_prefix = sanitize_filename_prefix(filename, "image")

        global _PATH_LOCK
        if _PATH_LOCK is None:
            _PATH_LOCK = asyncio.Lock()

        class _Hidden:
            prompt = None
            extra_pnginfo = None

        class _NoMetadataNode:
            hidden = _Hidden()

        effective_cls = cls if save_metadata else _NoMetadataNode

        if not save_output:
            results: list = []
            async with _PATH_LOCK:
                for item in images:
                    results.extend(
                        ui.ImageSaveHelper.save_images(
                            _to_batch(item),
                            filename_prefix=safe_filename_prefix,
                            folder_type=io.FolderType.temp,
                            cls=effective_cls,
                            compress_level=4,
                        )
                    )
            return io.NodeOutput("", ui=ui.SavedImages(results))

        use_helper = (not is_absolute_like(filename)) and bool(auto_increment)

        if use_helper:
            results = []
            async with _PATH_LOCK:
                for item in images:
                    results.extend(
                        ui.ImageSaveHelper.save_images(
                            _to_batch(item),
                            filename_prefix=safe_filename_prefix,
                            folder_type=folder_type,
                            cls=effective_cls,
                            compress_level=4,
                        )
                    )

            file_paths = []
            if results:
                base_dir = (
                    folder_paths.get_output_directory()
                    if folder_type == io.FolderType.output
                    else folder_paths.get_temp_directory()
                )
                for result in results:
                    file_paths.append(
                        os.path.abspath(
                            os.path.join(base_dir, result.subfolder, result.filename)
                        )
                    )
            return io.NodeOutput("\n".join(file_paths), ui=ui.SavedImages(results))

        metadata = _collect_png_text_metadata(cls) if save_metadata else {}
        pnginfo = _build_pnginfo(metadata)

        raw_prefix = str(filename or "").strip()
        abs_prefix = is_absolute_like(raw_prefix)
        base_dir = (
            folder_paths.get_output_directory()
            if folder_type == io.FolderType.output
            else folder_paths.get_temp_directory()
        )

        if abs_prefix:
            target_dir_raw, stem = split_prefix_to_dir_and_stem(raw_prefix)
            target_dir = os.path.abspath(target_dir_raw) if target_dir_raw else os.path.abspath(base_dir)
        else:
            rel_dir_raw, stem = split_prefix_to_dir_and_stem(safe_filename_prefix)
            rel_dir = rel_dir_raw.replace("/", os.sep) if rel_dir_raw else ""
            target_dir = os.path.abspath(os.path.join(base_dir, rel_dir))

        os.makedirs(target_dir, exist_ok=True)

        file_paths: list[str] = []
        preview_results: list = []
        async with _PATH_LOCK:
            frame_index = 0
            for item in images:
                image_batch = _to_batch(item)
                for i in range(int(image_batch.shape[0])):
                    pil_img = _tensor_to_pil(image_batch[i])
                    if auto_increment:
                        out_path = _next_increment_path(target_dir, stem)
                    elif frame_index == 0:
                        out_path = os.path.join(target_dir, f"{stem}.png")
                    else:
                        out_path = os.path.join(
                            target_dir, f"{stem}_{frame_index:03d}.png"
                        )
                    frame_index += 1

                    pil_img.save(out_path, format="PNG", compress_level=4, pnginfo=pnginfo)
                    file_paths.append(os.path.abspath(out_path))

                preview_results.extend(
                    ui.ImageSaveHelper.save_images(
                        image_batch,
                        filename_prefix=_preview_filename_prefix(safe_filename_prefix),
                        folder_type=io.FolderType.temp,
                        cls=effective_cls,
                        compress_level=4,
                    )
                )

        return io.NodeOutput(
            "\n".join(file_paths),
            ui=ui.SavedImages(preview_results),
        )
