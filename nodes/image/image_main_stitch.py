import asyncio
import math
import torch
import torch.nn.functional as F
from comfy_api.latest import io

from ...utils._image_ops import (
    adapt_fill_to_channels,
    ensure_channels,
    pad_color_is_transparent,
    pad_to_rgb,
    parse_pad_color,
    parse_spacing_color,
    resolve_pad_fill,
)
from ...utils._list_inputs import first_input
from ...utils._media_batch_ops import image_input_to_batch


class ImageMainStitch(io.ComfyNode):
    """
    ImageMainStitch：主画面拼接。支持 image_2..image_N 动态输入；
    先将 image_2..image_N 顺序拼成组合，再按 direction 与 image_1 合并。
    """
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageMainStitch",
            display_name="Image Main Stitch",
            category="1hewNodes/image",
            is_input_list=True,
            accept_all_inputs=True,
            inputs=[
                io.Image.Input("image_1"),
                io.Image.Input("image_2", optional=True),
                io.Image.Input("image_3", optional=True),
                io.Combo.Input("direction", options=["top", "bottom", "left", "right"], default="left"),
                io.Boolean.Input("match_image_size", default=True),
                io.Int.Input("spacing_width", default=10, min=0, max=1000, step=1),
                io.String.Input("spacing_color", default="1.0"),
                io.String.Input("pad_color", default="1.0"),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.Mask.Output(display_name="mask"),
            ],
        )

    @classmethod
    async def execute(
        cls,
        image_1=None,
        direction=None,
        match_image_size=None,
        spacing_width=None,
        spacing_color=None,
        pad_color=None,
        image_2=None,
        image_3=None,
        **kwargs,
    ) -> io.NodeOutput:
        direction = first_input(direction, "left")
        match_image_size = bool(first_input(match_image_size, True))
        spacing_width = int(first_input(spacing_width, 10))
        spacing_color = first_input(spacing_color, "1.0")
        pad_color = first_input(pad_color, "1.0")
        a = image_input_to_batch(image_1)
        if a is None:
            return io.NodeOutput(
                torch.zeros((0, 64, 64, 3), dtype=torch.float32),
                torch.zeros((0, 64, 64), dtype=torch.float32),
            )
        a = a.to(dtype=torch.float32).clamp(0.0, 1.0)
        device = a.device
        others = []
        for value in (image_2, image_3):
            batch = image_input_to_batch(value)
            if batch is not None:
                others.append(
                    batch.to(dtype=torch.float32, device=device).clamp(0.0, 1.0)
                )
        ordered = []
        for k in kwargs.keys():
            if k.startswith("image_"):
                suf = k[len("image_") :]
                if suf.isdigit():
                    idx = int(suf)
                    if idx >= 4:
                        ordered.append((idx, k))
        ordered.sort(key=lambda x: x[0])
        for _, key in ordered:
            batch = image_input_to_batch(kwargs.get(key))
            if batch is None:
                continue
            others.append(
                batch.to(dtype=torch.float32, device=device).clamp(0.0, 1.0)
            )

        target_channels = 4 if (
            pad_color_is_transparent(pad_color)
            or any(int(t.shape[3]) == 4 for t in [a, *others])
        ) else 3
        a = ensure_channels(a, target_channels)
        others = [ensure_channels(t, target_channels) for t in others]

        if len(others) == 0:
            image = a.to(dtype=torch.float32).clamp(0.0, 1.0)
            mask = torch.ones(
                (image.shape[0], image.shape[1], image.shape[2]),
                dtype=torch.float32,
                device=image.device,
            )
            return io.NodeOutput(image, mask)

        bs = a.shape[0]
        for t in others:
            bs = max(bs, t.shape[0])
        a = cls._broadcast_image(a, bs)
        others = [cls._broadcast_image(t, bs) for t in others]

        space_rgb = parse_spacing_color(spacing_color)
        pad_rgb = parse_pad_color(pad_color)

        if direction in ("top", "bottom"):

            def build_pair_h():
                cur = others[0]
                for t in others[1:]:
                    cur = cls._combine_horizontal(
                        cur,
                        t,
                        match_image_size,
                        spacing_width,
                        space_rgb,
                        pad_rgb,
                        bs,
                    )
                return cur

            pair = await asyncio.to_thread(build_pair_h)
            out, mask = await asyncio.to_thread(
                cls._stack_vertical,
                a,
                pair,
                direction,
                match_image_size,
                spacing_width,
                space_rgb,
                pad_rgb,
                bs,
            )
        else:

            def build_pair_v():
                cur = others[0]
                for t in others[1:]:
                    cur = cls._combine_vertical(
                        cur,
                        t,
                        match_image_size,
                        spacing_width,
                        space_rgb,
                        pad_rgb,
                        bs,
                    )
                return cur

            pair = await asyncio.to_thread(build_pair_v)
            out, mask = await asyncio.to_thread(
                cls._stack_horizontal,
                a,
                pair,
                direction,
                match_image_size,
                spacing_width,
                space_rgb,
                pad_rgb,
                bs,
            )

        image = torch.clamp(out, min=0.0, max=1.0).to(torch.float32)
        return io.NodeOutput(image, mask)

    # --- 合并 2 与 3 ---
    @classmethod
    def _combine_horizontal(
        cls, img2, img3, match, spacing_width, space_rgb, pad_rgb, batch_size
    ):
        _, h2, w2, _ = img2.shape
        _, h3, w3, _ = img3.shape
        # 合并阶段：
        # - match=True 按较大高度等比缩放；
        # - match=False 统一到较大高度，使用居中填充保持原图尺寸不变。
        if match:
            target_h = max(h2, h3)
            img2 = cls._resize_keep_ratio(img2, None, target_h)
            img3 = cls._resize_keep_ratio(img3, None, target_h)
        else:
            target_h = max(h2, h3)
            img2 = pad_to_rgb(img2, target_h, w2, pad_rgb)
            img3 = pad_to_rgb(img3, target_h, w3, pad_rgb)

        _, hh2, ww2, _ = img2.shape
        _, hh3, ww3, _ = img3.shape
        strip = cls._make_strip(
            hh2, spacing_width, space_rgb, axis="v", channels=int(img2.shape[3]), dtype=img2.dtype,
            device=img2.device, batch_size=batch_size,
        )

        return torch.cat([img2, strip, img3], dim=2)

    @classmethod
    def _combine_vertical(
        cls, img2, img3, match, spacing_width, space_rgb, pad_rgb, batch_size
    ):
        _, h2, w2, _ = img2.shape
        _, h3, w3, _ = img3.shape
        # 合并阶段：
        # - match=True 按较大宽度等比缩放；
        # - match=False 统一到较大宽度，使用居中填充保持原图尺寸不变。
        if match:
            target_w = max(w2, w3)
            img2 = cls._resize_keep_ratio(img2, target_w, None)
            img3 = cls._resize_keep_ratio(img3, target_w, None)
        else:
            target_w = max(w2, w3)
            img2 = pad_to_rgb(img2, h2, target_w, pad_rgb)
            img3 = pad_to_rgb(img3, h3, target_w, pad_rgb)

        _, hh2, ww2, _ = img2.shape
        _, hh3, ww3, _ = img3.shape
        strip = cls._make_strip(
            spacing_width, ww2, space_rgb, axis="h", channels=int(img2.shape[3]), dtype=img2.dtype,
            device=img2.device, batch_size=batch_size,
        )

        return torch.cat([img2, strip, img3], dim=1)

    # --- 将 (2,3) 组合贴到 1 ---
    @classmethod
    def _stack_vertical(
        cls,
        img1,
        pair,
        direction,
        match,
        spacing_width,
        space_rgb,
        pad_rgb,
        batch_size,
    ):
        _, h1, w1, _ = img1.shape
        _, hp, wp, _ = pair.shape
        # 外部贴合：以 image_1 的宽度为基准
        target_w = w1

        if match:
            img1 = cls._resize_keep_ratio(img1, target_w, None)
            pair = cls._resize_keep_ratio(pair, target_w, None)
        else:
            unified_w = max(w1, wp)
            img1 = pad_to_rgb(img1, h1, unified_w, pad_rgb)
            pair = pad_to_rgb(pair, hp, unified_w, pad_rgb)

        _, h1, w1, _ = img1.shape
        _, hp, wp, _ = pair.shape
        # 间隔条宽度与最终统一宽度一致
        strip = cls._make_strip(spacing_width, w1 if match else unified_w, space_rgb, axis="h", channels=int(img1.shape[3]), dtype=img1.dtype, device=img1.device, batch_size=batch_size)

        # mask
        b = img1.shape[0]
        mask_1 = torch.ones((b, h1, w1), dtype=torch.float32, device=img1.device)
        mask_p = torch.zeros((b, hp, wp), dtype=torch.float32, device=img1.device)
        mask_s = torch.zeros((b, strip.shape[1], strip.shape[2]), dtype=torch.float32, device=img1.device)

        if direction == "bottom":
            return (
                torch.cat([img1, strip, pair], dim=1),
                torch.cat([mask_1, mask_s, mask_p], dim=1),
            )
        return (
            torch.cat([pair, strip, img1], dim=1),
            torch.cat([mask_p, mask_s, mask_1], dim=1),
        )

    @classmethod
    def _stack_horizontal(
        cls,
        img1,
        pair,
        direction,
        match,
        spacing_width,
        space_rgb,
        pad_rgb,
        batch_size,
    ):
        _, h1, w1, _ = img1.shape
        _, hp, wp, _ = pair.shape
        # 外部贴合：以 image_1 的高度为基准
        target_h = h1

        if match:
            img1 = cls._resize_keep_ratio(img1, None, target_h)
            pair = cls._resize_keep_ratio(pair, None, target_h)
        else:
            unified_h = max(h1, hp)
            img1 = pad_to_rgb(img1, unified_h, w1, pad_rgb)
            pair = pad_to_rgb(pair, unified_h, wp, pad_rgb)

        _, h1, w1, _ = img1.shape
        _, hp, wp, _ = pair.shape
        # 间隔条高度与最终统一高度一致
        strip = cls._make_strip(h1 if match else unified_h, spacing_width, space_rgb, axis="v", channels=int(img1.shape[3]), dtype=img1.dtype, device=img1.device, batch_size=batch_size)

        # mask
        b = img1.shape[0]
        mask_1 = torch.ones((b, h1, w1), dtype=torch.float32, device=img1.device)
        mask_p = torch.zeros((b, hp, wp), dtype=torch.float32, device=img1.device)
        mask_s = torch.zeros((b, strip.shape[1], strip.shape[2]), dtype=torch.float32, device=img1.device)

        if direction == "right":
            return (
                torch.cat([img1, strip, pair], dim=2),
                torch.cat([mask_1, mask_s, mask_p], dim=2),
            )
        return (
            torch.cat([pair, strip, img1], dim=2),
            torch.cat([mask_p, mask_s, mask_1], dim=2),
        )

    # --- 工具函数 ---

    @staticmethod
    def _resize_keep_ratio(img, target_w, target_h):
        """按目标宽或高等比缩放，另一维自适应；不拉伸。"""
        _, h, w, _ = img.shape
        if target_w is None:
            scale = target_h / max(h, 1)
            new_w = max(int(round(w * scale)), 1)
            new_h = target_h
        elif target_h is None:
            scale = target_w / max(w, 1)
            new_h = max(int(round(h * scale)), 1)
            new_w = target_w
        else:
            new_w, new_h = target_w, target_h

        nchw = img.permute(0, 3, 1, 2)
        out = F.interpolate(
            nchw, size=(new_h, new_w), mode="bicubic", align_corners=False
        ).permute(0, 2, 3, 1)
        return out


    @staticmethod
    def _pad_or_crop_to_rgb(img, target_h, target_w, fill_rgb):
        """居中对齐到指定尺寸：
        - 若源尺寸小于目标尺寸，则填充居中；
        - 若源尺寸大于目标尺寸，则居中裁剪到目标尺寸；
        使用 RGB 填充颜色处理需要填充的区域。
        """
        b, h, w, c = img.shape
        out = torch.zeros(
            (b, target_h, target_w, c), dtype=img.dtype, device=img.device
        )
        fill_value = resolve_pad_fill(fill_rgb, c)
        fill_t = torch.tensor(fill_value, dtype=img.dtype, device=img.device)
        out[:] = fill_t

        # 计算源裁剪窗口（居中裁剪）
        src_top = max((h - target_h) // 2, 0)
        src_left = max((w - target_w) // 2, 0)
        copy_h = min(h, target_h)
        copy_w = min(w, target_w)

        # 计算目标粘贴位置（居中填充）
        dst_top = max((target_h - h) // 2, 0)
        dst_left = max((target_w - w) // 2, 0)

        out[:, dst_top : dst_top + copy_h, dst_left : dst_left + copy_w, :] = (
            img[:, src_top : src_top + copy_h, src_left : src_left + copy_w, :]
        )
        return out

    @staticmethod
    def _make_strip(h, w, fill_rgb, axis, channels, dtype, device, batch_size=1):
        """生成间隔条：axis='v' 垂直条，axis='h' 水平条。"""
        if w <= 0:
            return torch.zeros((batch_size, h, 0, channels), dtype=dtype, device=device)
        fill_value = adapt_fill_to_channels(fill_rgb, channels)
        fill_t = torch.tensor(fill_value, dtype=dtype, device=device)
        if axis == "v":
            out = torch.zeros((batch_size, h, w, channels), dtype=dtype, device=device)
            out[:] = fill_t
            return out
        out = torch.zeros((batch_size, w, h, channels), dtype=dtype, device=device)
        out[:] = fill_t
        return out.permute(0, 2, 1, 3)

    @staticmethod
    def _broadcast_image(img, batch_size):
        b = img.shape[0]
        if b == batch_size:
            return img
        if b == 1:
            return img.repeat(batch_size, 1, 1, 1)
        reps = int(math.ceil(batch_size / b))
        tiled = img.repeat(reps, 1, 1, 1)[:batch_size]
        return tiled
