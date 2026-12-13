from comfy_api.latest import io
import torch

from .image_resize_gemini_30_pro_image import ImageResizeGemini30ProImage
from ...utils._gemini_nano_banana_3 import (
    PRESET_RESOLUTIONS as NB3_PRESET_RESOLUTIONS,
    RESOLUTION_OPTIONS as NB3_RESOLUTION_OPTIONS,
)


class ImageResizeGeminiNanoBanana3(ImageResizeGemini30ProImage):
    PRESET_RESOLUTIONS = NB3_PRESET_RESOLUTIONS
    PRESET_OPTIONS = [
        "auto",
        "auto (1k)",
        "auto (2k)",
        "auto (4k)",
        "auto (8k)",
        "auto (1k | 2k)",
        "auto (2k | 4k)",
        "auto (4k | 8k)",
    ] + [name for name, _, _ in PRESET_RESOLUTIONS]
    MAX_EDGE = 8192
    TARGET_PIXELS = dict(NB3_RESOLUTION_OPTIONS)

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageResizeGeminiNanoBanana3",
            display_name="Image Resize Gemini Nano Banana 3",
            category="1hewNodes/image/resize",
            inputs=[
                io.Combo.Input("preset_size", options=cls.PRESET_OPTIONS, default="auto (2k | 4k)"),
                io.Combo.Input("fit", options=["crop", "pad", "stretch"], default="crop"),
                io.String.Input("pad_color", default="1.0"),
                io.Image.Input("image", optional=True),
                io.Mask.Input("mask", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Mask.Output(display_name="mask"),
                io.Image.Output(display_name="native_image"),
                io.Mask.Output(display_name="native_mask"),
            ],
        )

    @classmethod
    def _auto_candidates(cls, iw: int, ih: int, preset_size: str) -> list:
        if preset_size == "auto":
            prefix = f"[{cls._auto_tier(iw, ih)}]"
            return [r for r in cls.PRESET_RESOLUTIONS if r[0].startswith(prefix)]
        tiers = [t.strip() for t in preset_size[len("auto ("):-1].split("|")]
        prefixes = tuple(f"[{t}]" for t in tiers)
        return [r for r in cls.PRESET_RESOLUTIONS if r[0].startswith(prefixes)]

    @classmethod
    async def execute(
        cls,
        preset_size,
        fit,
        pad_color,
        image=None,
        mask=None,
    ):
        preset_size = cls._normalize_preset_size(preset_size)
        if preset_size not in cls.PRESET_OPTIONS:
            return await super().execute(preset_size, fit, pad_color, image=image, mask=mask)
        if preset_size.startswith("auto"):
            if isinstance(image, torch.Tensor):
                iw = max(int(image.shape[2]), 1)
                ih = max(int(image.shape[1]), 1)
            elif isinstance(mask, torch.Tensor):
                iw = max(int(mask.shape[2]), 1)
                ih = max(int(mask.shape[1]), 1)
            else:
                iw, ih = 1024, 1024
            candidates = cls._auto_candidates(iw, ih, preset_size)
            width, height = cls._find_best_resolution(iw, ih, candidates)
            matched = [name for name, w, h in candidates if w == width and h == height]
            if matched:
                preset_size = matched[0]
        return await super().execute(preset_size, fit, pad_color, image=image, mask=mask)
