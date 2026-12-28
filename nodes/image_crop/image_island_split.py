from __future__ import annotations

import asyncio

import torch
from comfy_api.latest import io

from ...utils._canvas_split import split_islands, with_alpha


class ImageIslandSplit(io.ComfyNode):
    """透明图拆分（独立岛型）：按 Alpha 连通区域拆分，并合并相对间距布局。"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageIslandSplit",
            display_name="Image Island Split",
            category="1hewNodes/image/crop",
            description=(
                "透明图拆分（独立岛型）：按 Alpha 连通区域（独立岛）拆分透明图像，每个结果都是带透明通道的独立画布。"
                "已合并原「粒子重组」的相对间距参数，可在同一节点内按相对间距调整各岛位置。"
            ),
            search_aliases=[
                "透明图拆分",
                "透明图层拆分",
                "独立岛",
                "独立岛型",
                "粒子拆分",
                "粒子重组",
                "相对间距",
                "canvas split",
                "connected components",
                "split sprite sheet",
            ],
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="输入图像，支持批次；无 Alpha 的 3 通道图像视为整张不透明。",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="接 Load Image 的 MASK，白色为透明。输入图像自带 Alpha 时可以留空。",
                ),
                io.Int.Input(
                    "alpha_threshold",
                    default=193,
                    min=1,
                    max=255,
                    tooltip="按 8 邻域确定各岛。提高阈值可分开由半透明像素相连的区域。",
                ),
                io.Float.Input(
                    "spacing_scale",
                    default=1.0,
                    min=0.0,
                    max=10.0,
                    step=0.05,
                    tooltip="相对间距倍率：1 保持原位，0.5 收拢，2 拉开。"
                    "仅在 output_crop 关闭时生效。",
                ),
                io.Boolean.Input(
                    "output_crop",
                    default=True,
                    tooltip="关闭时每张图都按相对间距放置并输出完整画布（画布会扩展到包含所有岛）；"
                    "开启时输出每个岛裁切后的小画布。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    is_output_list=True,
                    tooltip="拆分后的 RGBA 画布列表；从上到下分行，同行从左到右排列，每张对应一个独立岛。",
                )
            ],
        )

    @classmethod
    async def execute(
        cls,
        image: torch.Tensor,
        alpha_threshold: int = 193,
        spacing_scale: float = 1.0,
        output_crop: bool = True,
        mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        rgba = with_alpha(image, mask)
        if rgba is None:
            return io.NodeOutput([])
        pieces = await asyncio.to_thread(
            split_islands,
            rgba,
            int(alpha_threshold),
            float(spacing_scale),
            bool(output_crop),
        )
        return io.NodeOutput(pieces)
