from __future__ import annotations

import torch
from comfy_api.latest import io

from ...utils import first_torch_tensor


class ImageAlphaCheck(io.ComfyNode):
    """Check whether an IMAGE's fourth channel is a real, visually useful alpha.

    ``channel`` reports the input's channel count; ``bool`` reports whether an
    image with a fourth channel has any pixel whose alpha is below
    ``threshold`` (combined across batch frames via ``mode``). A 4th channel
    that stays fully opaque is just a placeholder and looks identical to RGB.
    """

    MODES = ["any", "all"]
    DEFAULT_THRESHOLD = round(254.0 / 255.0, 6)

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageAlphaCheck",
            display_name="Image Alpha Check",
            category="1hewNodes/logic",
            inputs=[
                io.Combo.Input(
                    "mode",
                    options=cls.MODES,
                    default="all",
                    tooltip="Combine frames across the batch: any frame with a "
                    "non-opaque pixel, or every frame",
                ),
                io.Float.Input(
                    "threshold",
                    default=cls.DEFAULT_THRESHOLD,
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    tooltip="Alpha values below this threshold count as a "
                    "visually useful transparent pixel; default is 254/255",
                ),
                io.Image.Input("image"),
            ],
            outputs=[
                io.Boolean.Output(display_name="bool"),
                io.Int.Output(display_name="channel"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        image: torch.Tensor,
        mode: str = "all",
        threshold: float = DEFAULT_THRESHOLD,
    ) -> io.NodeOutput:
        tensor = first_torch_tensor(image)
        if tensor is None or getattr(tensor, "ndim", 0) not in (3, 4):
            return io.NodeOutput(False, 0)
        channels = int(tensor.shape[-1])
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if int(tensor.shape[0]) <= 0 or channels < 4:
            return io.NodeOutput(False, channels)

        alpha = tensor[..., 3].detach().to(torch.float32).clamp(0.0, 1.0)
        cutoff = min(max(float(threshold), 0.0), 1.0)
        per_frame = alpha.amin(dim=(1, 2)) < cutoff
        if str(mode).strip().lower() == "all":
            useful = bool(per_frame.all().item())
        else:
            useful = bool(per_frame.any().item())
        return io.NodeOutput(useful, channels)
