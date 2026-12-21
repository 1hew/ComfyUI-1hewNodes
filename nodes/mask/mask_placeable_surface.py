"""Mask Placeable Surface：用 MoGe 朝上法线与 WeVisOne-VL 分割提取可放置表面遮罩。

- MOGE_MODEL（核心 LoadMoGeModel 输出）预测每像素表面法线，-n_y 大于 threshold 的像素视为朝上；
- wevisone_clip（核心 CLIPLoader 加载 WeVisOne-VL 权重）做单次逗号多类 segmentation，
  实例 alpha matte 二值化后与朝上法线求交、清理、去重，得到逐块可放表面。

模型加载、显存换入换出全部由 comfy.model_management 与 ModelPatcher 管理：
本节点不加载权重、不做全局模型缓存、执行结束后不持有 GPU 张量。
可选的磁盘结果缓存由 use_cache 控制，按图像内容与全部参数哈希命中。
"""

from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io

from ...utils import make_ui_text
from ...utils._placeable_surface import (
    DEFAULT_WEVISONE_ALPHA_THRESHOLD,
    DEFAULT_WEVISONE_PROMPTS,
    _validate_wevisone_clip,
    _wevisone_query,
    empty_surface_tensors,
    extract_wevisone_surfaces,
    require_moge_model,
)


class MaskPlaceableSurface(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_MaskPlaceableSurface",
            display_name="Mask Placeable Surface",
            category="1hewNodes/mask",
            description=(
                "用 MoGe 表面法线找“朝上”的面，再结合 WeVisOne-VL 分割确认/拆分可放物品的表面"
                "（桌面、隔板、椅座、地面等），输出合并遮罩与逐块表面遮罩。"
                "模型由核心加载器提供（LoadMoGeModel 与 CLIPLoader），节点内部只按 ComfyUI 的模型管理换入执行。"
            ),
            inputs=[
                io.Image.Input("image"),
                io.Custom("MOGE_MODEL").Input(
                    "moge_model",
                    display_name="moge_model",
                    tooltip="核心 LoadMoGeModel 输出的 MOGE_MODEL（推荐 MoGe-3 ViT-L：moge_3_vitl_fp16.safetensors；兼容带 normal 头的 MoGe-2 权重）。",
                ),
                io.Clip.Input(
                    "wevisone_clip",
                    display_name="wevisone_clip",
                    tooltip="WeVisOne-VL 的 CLIP：核心 CLIPLoader（type 保持 stable_diffusion）加载 wevisone_vl_4b/2b 权重。",
                ),
                io.String.Input(
                    "wevisone_prompts",
                    default=DEFAULT_WEVISONE_PROMPTS,
                    multiline=True,
                    tooltip="查询类别（逗号分隔的短类别名，单次 segmentation 调用；不要写自然语言句子；区域标签取自模型返回的类别名）。",
                ),
                io.Float.Input(
                    "wevisone_alpha_threshold",
                    default=DEFAULT_WEVISONE_ALPHA_THRESHOLD,
                    min=0.05,
                    max=0.95,
                    step=0.01,
                    tooltip="alpha matte 二值化阈值（只输出二值 mask，不保留软 alpha）。",
                ),
                io.Float.Input(
                    "up_threshold",
                    default=0.72,
                    min=0.30,
                    max=0.95,
                    step=0.01,
                    tooltip="朝上阈值：-n_y 大于该值视为水平朝上，越大越严格；与朝上法线图求交。",
                ),
                io.Int.Input(
                    "min_area",
                    default=1200,
                    min=1,
                    max=100000000,
                    step=1,
                    tooltip="单块表面的最小像素面积，小于它的碎片丢弃。",
                ),
                io.Int.Input(
                    "resolution_level",
                    default=9,
                    min=0,
                    max=9,
                    step=1,
                    tooltip="MoGe 推理细度：0 最快，9 最细。",
                ),
                io.Boolean.Input(
                    "use_cache",
                    default=True,
                    tooltip="按图像内容与全部参数做磁盘缓存；相同输入再次执行时直接复用结果，跳过 MoGe 与 WeVisOne 推理。",
                ),
            ],
            outputs=[
                io.Mask.Output(
                    display_name="mask",
                    tooltip="所有可放表面的合并遮罩，[B,H,W]。",
                ),
                io.Mask.Output(
                    display_name="region_mask",
                    tooltip="逐块表面遮罩，[N,H,W]（按 上→下、左→右 排序，与 regions 的 id 对应）。",
                ),
                io.Image.Output(
                    display_name="preview",
                    tooltip="叠加预览图：半透明色块 + 轮廓 + 编号，[B,H,W,3]。",
                ),
                io.Int.Output(
                    display_name="count",
                    tooltip="识别出的表面块数（整个批次合计）。",
                ),
                io.String.Output(
                    display_name="regions",
                    tooltip="JSON：每块表面的 id / label / source / area / up_mean / bbox / centroid / polygon；source 恒为 direct。",
                ),
            ],
            is_output_node=False,
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        moge_model=None,
        wevisone_clip=None,
        wevisone_prompts: str = DEFAULT_WEVISONE_PROMPTS,
        wevisone_alpha_threshold: float = DEFAULT_WEVISONE_ALPHA_THRESHOLD,
        up_threshold: float = 0.72,
        min_area: int = 1200,
        resolution_level: int = 9,
        use_cache: bool = True,
    ) -> io.NodeOutput:
        if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.numel() == 0:
            return cls._empty_output(64, 64)

        frames = image[..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
        batch, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        if batch == 0 or height == 0 or width == 0:
            return cls._empty_output(max(height, 64), max(width, 64))

        _validate_wevisone_clip(wevisone_clip)
        query = _wevisone_query(wevisone_prompts)
        if not query:
            raise ValueError(
                "wevisone_prompts 为空：至少需要一个逗号分隔的类别名"
                "（例如 floor, tabletop, chair seat）。"
            )
        require_moge_model(moge_model)

        up_threshold_value = float(np.clip(up_threshold, 0.30, 0.95))
        min_area_value = max(1, int(min_area))
        resolution = max(0, min(9, int(resolution_level)))
        alpha_threshold_value = float(np.clip(wevisone_alpha_threshold, 0.05, 0.95))

        # 核心模块延迟导入，保持顶层 import 可被无 ComfyUI 环境单测。
        try:
            from comfy_extras.nodes_wevisone import WeVisOneDetect as wevisone_detect_cls
        except ImportError as exc:
            raise RuntimeError(
                "当前 ComfyUI 核心不包含 WeVisOne 节点（comfy_extras.nodes_wevisone），"
                "请升级 ComfyUI 后再使用 Mask Placeable Surface。"
            ) from exc

        result = extract_wevisone_surfaces(
            frames=frames,
            moge_model=moge_model,
            wevisone_clip=wevisone_clip,
            wevisone_detect_cls=wevisone_detect_cls,
            query=query,
            alpha_threshold=alpha_threshold_value,
            up_threshold=up_threshold_value,
            min_area=min_area_value,
            resolution=resolution,
            use_cache=bool(use_cache),
        )
        return io.NodeOutput(
            result["mask"],
            result["region_mask"],
            result["preview"],
            result["count"],
            result["regions"],
            ui=make_ui_text(str(result["count"])),
        )

    @staticmethod
    def _empty_output(height: int, width: int) -> io.NodeOutput:
        mask_out, region_out, preview_out, count, regions_json = empty_surface_tensors(height, width)
        return io.NodeOutput(
            mask_out,
            region_out,
            preview_out,
            count,
            regions_json,
            ui=make_ui_text("0"),
        )
