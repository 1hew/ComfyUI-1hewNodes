from __future__ import annotations

import asyncio

import torch
from comfy_api.latest import io

from ...utils._canvas_split import split_sheet, with_alpha


class ImageSheetSplit(io.ComfyNode):
    """透明图拆分（宫格型）：自动按透明区域识别宫格，每个结果都是带透明通道的独立画布。"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageSheetSplit",
            display_name="Image Sheet Split",
            category="1hewNodes/image/crop",
            description=(
                "透明图拆分（宫格型）：自动根据透明区域估计行列分割线，按网格拆分透明图像，"
                "每个结果都是带透明通道的独立画布。"
            ),
            search_aliases=[
                "透明图拆分",
                "透明图层拆分",
                "宫格型",
                "网格拆分",
                "canvas split",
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
                io.Boolean.Input(
                    "output_crop",
                    default=True,
                    tooltip="开启时裁到每格内容的最小外接矩形，去掉外圈透明留白，不缩放内容；"
                    "关闭时每张输出都与原图同尺寸，内容保留在原图对应位置。",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    is_output_list=True,
                    tooltip="拆分后的 RGBA 画布列表；每个元素是一张独立的透明画布。",
                )
            ],
        )

    @classmethod
    async def execute(
        cls,
        image: torch.Tensor,
        output_crop: bool = True,
        mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        rgba = with_alpha(image, mask)
        if rgba is None:
            return io.NodeOutput([])
        pieces = await asyncio.to_thread(split_sheet, rgba, bool(output_crop))
        return io.NodeOutput(pieces)
