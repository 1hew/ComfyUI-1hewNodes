"""Gemini Nano Banana 3 专用分辨率标签节点。

与 1hewOffice 的 Gemini Nano Banana 3 图像节点成对使用：按图像面积推断出 API
节点 resolution 支持的档位之一（1k / 2k / 4k / 8k），未连接图像时直接透传手动
选择的标签。

目标面积取自各档 1:1 官方尺寸：1k = 1024x1024，2k = 2048x2048，
4k = 4096x4096，8k = 8192x8192。
"""


import torch
from comfy_api.latest import io

from ....utils._text_ops import (
    match_resolution,
)
from ....utils._gemini_nano_banana_3 import (
    RESOLUTION_OPTIONS as NB3_RESOLUTION_OPTIONS,
)


class StringResolutionGeminiNanoBanana3(io.ComfyNode):
    # 各档位目标面积取该模型 1:1 官方尺寸的面积，与 API 节点的分辨率档位一一对应。
    RESOLUTION_OPTIONS = NB3_RESOLUTION_OPTIONS
    RESOLUTION_LABELS = [label for label, _ in RESOLUTION_OPTIONS]

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_StringResolutionGeminiNanoBanana3",
            display_name="String Resolution Gemini Nano Banana 3",
            category="1hewNodes/model/resolution",
            description=(
                "从输入图像推断最接近的 Gemini Nano Banana 3 分辨率档位（1k / 2k / 4k / 8k）；未连接图像时透传所选标签。与 1hewOffice 的 Gemini Nano Banana 3 节点成对使用。"
            ),
            inputs=[
                io.Combo.Input("selection", options=cls.RESOLUTION_LABELS, default="1k"),
                io.Image.Input("image", optional=True),
            ],
            outputs=[
                io.String.Output(display_name="string"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        selection: str,
        image: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        if not isinstance(image, torch.Tensor) or image.ndim != 4:
            return io.NodeOutput(selection if selection in cls.RESOLUTION_LABELS else "1k")

        labels = []
        batch = int(image.shape[0])
        for index in range(batch):
            height = max(int(image[index].shape[0]), 1)
            width = max(int(image[index].shape[1]), 1)
            labels.append(match_resolution(cls, width, height))

        return io.NodeOutput("\n".join(labels))
