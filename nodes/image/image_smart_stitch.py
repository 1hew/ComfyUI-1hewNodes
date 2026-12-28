from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

import numpy as np
import torch
from comfy_api.latest import io
from PIL import Image

from ...utils._image_ops import pad_color_is_transparent, parse_spacing_color
from ...utils._list_inputs import first_input


def _as_int(value, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    try:
        return int(float(value))
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None


@dataclass
class _Placement:
    index: int
    x: int
    y: int
    width: int
    height: int


@dataclass
class _Layout:
    width: int
    height: int
    placements: list[_Placement]
    lines: tuple[int, ...]
    kind: str


class ImageSmartStitch(io.ComfyNode):
    """
    保持每张输入图原始尺寸，按实际宽高自动选择行列排布并拼接为一张矩形图。
    """

    _ASPECT_RATIO_OPTIONS = [
        "8:1",
        "4:1",
        "21:9",
        "16:9",
        "3:2",
        "4:3",
        "5:4",
        "1:1",
        "4:5",
        "3:4",
        "2:3",
        "9:16",
        "1:4",
        "1:8",
    ]
    _ALIGN_OPTIONS = ["center", "start", "end"]
    _ASPECT_WEIGHT = 0.35
    _EXHAUSTIVE_LIMIT = 12

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_ImageSmartStitch",
            display_name="Image Smart Stitch",
            category="1hewNodes/image",
            is_input_list=True,
            accept_all_inputs=True,
            inputs=[
                io.Image.Input("image_1"),
                io.Image.Input("image_2", optional=True),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(cls._ASPECT_RATIO_OPTIONS),
                    default="1:1",
                ),
                io.Combo.Input(
                    "align",
                    options=list(cls._ALIGN_OPTIONS),
                    default="center",
                ),
                io.Int.Input("spacing", default=0, min=0, max=1000, step=1),
                io.String.Input("background_color", default="1.0"),
                io.Boolean.Input("reorder", default=False),
            ],
            outputs=[io.Image.Output(display_name="image")],
        )

    @classmethod
    async def execute(
        cls,
        image_1=None,
        aspect_ratio=None,
        align=None,
        spacing=None,
        background_color=None,
        reorder=None,
        image_2=None,
        **kwargs,
    ) -> io.NodeOutput:
        aspect_ratio = first_input(aspect_ratio, "1:1")
        align = first_input(align, "center")
        spacing = first_input(spacing, 0)
        background_color = first_input(background_color, "1.0")
        reorder = first_input(reorder, False)
        ordered: list[tuple[int, object]] = []
        if image_1 is not None:
            ordered.append((1, image_1))
        if image_2 is not None:
            ordered.append((2, image_2))
        extra: list[tuple[int, object]] = []
        for key, value in kwargs.items():
            if value is None or not isinstance(key, str) or not key.startswith("image_"):
                continue
            suffix = key[len("image_") :]
            if suffix.isdigit():
                index = int(suffix)
                if index > 2:
                    extra.append((index, value))
        extra.sort(key=lambda item: item[0])
        ordered.extend(extra)

        frames: list[torch.Tensor] = []
        for _, value in ordered:
            frames.extend(cls._iter_frames(value))

        spacing_value = max(0, _as_int(spacing, "spacing"))
        target_ar = cls._parse_aspect_ratio(aspect_ratio)
        align_value = str(align).strip().lower() if align is not None else "center"
        if align_value not in cls._ALIGN_OPTIONS:
            align_value = "center"
        reorder_value = reorder if isinstance(reorder, bool) else str(reorder).strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

        result = await asyncio.to_thread(
            cls._compose_frames,
            frames,
            spacing_value,
            align_value,
            background_color,
            target_ar,
            reorder_value,
        )
        return io.NodeOutput(result)

    @classmethod
    def _iter_frames(cls, value) -> list[torch.Tensor]:
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            if value.ndim == 4:
                if (
                    int(value.shape[1]) <= 0
                    or int(value.shape[2]) <= 0
                    or int(value.shape[3]) <= 0
                ):
                    return []
                return [value[i] for i in range(value.shape[0])]
            if value.ndim == 3:
                if (
                    int(value.shape[0]) > 0
                    and int(value.shape[1]) > 0
                    and int(value.shape[2]) > 0
                ):
                    return [value]
                return []
            return []
        if isinstance(value, (list, tuple)):
            frames: list[torch.Tensor] = []
            for item in value:
                frames.extend(cls._iter_frames(item))
            return frames
        return []

    @classmethod
    def _compose_frames(
        cls,
        frames: list[torch.Tensor],
        spacing: int,
        align: str,
        background_color: str,
        target_ar: float,
        reorder: bool = False,
    ) -> torch.Tensor:
        if not frames:
            return torch.zeros((1, 64, 64, 3), dtype=torch.float32)

        tiles = [(int(frame.shape[1]), int(frame.shape[0])) for frame in frames]
        layout = cls._choose_layout(tiles, spacing, align, target_ar, reorder)
        canvas = cls._render_canvas(frames, layout, background_color)
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        result = torch.from_numpy(arr).unsqueeze(0).clamp(0.0, 1.0)
        device = frames[0].device if isinstance(frames[0], torch.Tensor) else torch.device("cpu")
        return result.to(device=device, dtype=torch.float32)

    @classmethod
    def _choose_layout(
        cls,
        tiles: list[tuple[int, int]],
        spacing: int,
        align: str,
        target_ar: float,
        reorder: bool = False,
    ) -> _Layout:
        count = len(tiles)
        if count == 1:
            return cls._build_rows(tiles, (1,), spacing, align)

        orders = [tuple(range(count))]
        if reorder and count > 1:
            orders.extend(cls._candidate_orders(tiles))

        best_key = None
        best_layout = None
        for order_rank, order in enumerate(orders):
            ordered_tiles = [tiles[index] for index in order]
            layout = cls._best_layout_for_order(ordered_tiles, spacing, align, target_ar)
            key = cls._layout_key(layout, ordered_tiles, target_ar) + (order_rank,)
            if best_key is None or key < best_key:
                best_key = key
                best_layout = cls._remap_layout(layout, order)
        return best_layout

    @classmethod
    def _best_layout_for_order(
        cls,
        tiles: list[tuple[int, int]],
        spacing: int,
        align: str,
        target_ar: float,
    ) -> _Layout:
        count = len(tiles)
        if count <= cls._EXHAUSTIVE_LIMIT:
            partitions = cls._compositions(count)
        else:
            partitions = cls._heuristic_partitions(tiles, target_ar, spacing)

        best_key = None
        best_layout = None
        for partition in partitions:
            candidates = (
                cls._build_rows(tiles, partition, spacing, align),
                cls._build_columns(tiles, partition, spacing, align),
            )
            for layout in candidates:
                key = cls._layout_key(layout, tiles, target_ar)
                if best_key is None or key < best_key:
                    best_key = key
                    best_layout = layout
        return best_layout

    @staticmethod
    def _candidate_orders(tiles: list[tuple[int, int]]) -> list[tuple[int, ...]]:
        count = len(tiles)
        keys = (
            lambda index: (-tiles[index][1], -tiles[index][0]),
            lambda index: (tiles[index][1], tiles[index][0]),
            lambda index: (-tiles[index][0], -tiles[index][1]),
            lambda index: (tiles[index][0], tiles[index][1]),
            lambda index: (-(tiles[index][0] * tiles[index][1]), -tiles[index][1]),
            lambda index: (-(tiles[index][0] / tiles[index][1]), -tiles[index][1]),
            lambda index: (tiles[index][0] / tiles[index][1], -tiles[index][1]),
        )
        seen = {tuple(range(count))}
        orders: list[tuple[int, ...]] = []
        for key in keys:
            order = tuple(sorted(range(count), key=key))
            if order not in seen:
                seen.add(order)
                orders.append(order)
        return orders

    @staticmethod
    def _remap_layout(layout: _Layout, order: tuple[int, ...]) -> _Layout:
        placements = [
            _Placement(
                order[placement.index],
                placement.x,
                placement.y,
                placement.width,
                placement.height,
            )
            for placement in layout.placements
        ]
        return _Layout(
            width=layout.width,
            height=layout.height,
            placements=placements,
            lines=layout.lines,
            kind=layout.kind,
        )

    @classmethod
    def _layout_key(
        cls,
        layout: _Layout,
        tiles: list[tuple[int, int]],
        target_ar: float,
    ) -> tuple:
        total_area = sum(width * height for width, height in tiles)
        canvas_area = layout.width * layout.height
        waste = 1.0 - total_area / canvas_area if canvas_area > 0 else 1.0
        aspect_error = abs(math.log((layout.width / layout.height) / target_ar))
        score = round(waste + cls._ASPECT_WEIGHT * aspect_error, 12)
        single_lines = sum(1 for line in layout.lines if line == 1)
        return (
            score,
            single_lines,
            len(layout.lines),
            layout.lines,
            0 if layout.kind == "rows" else 1,
        )

    @staticmethod
    def _compositions(count: int) -> list[tuple[int, ...]]:
        results: list[tuple[int, ...]] = []

        def build(remaining: int, current: list[int]) -> None:
            if remaining == 0:
                results.append(tuple(current))
                return
            for take in range(1, remaining + 1):
                current.append(take)
                build(remaining - take, current)
                current.pop()

        build(count, [])
        return results

    @classmethod
    def _heuristic_partitions(
        cls,
        tiles: list[tuple[int, int]],
        target_ar: float,
        spacing: int,
    ) -> list[tuple[int, ...]]:
        count = len(tiles)
        partitions: set[tuple[int, ...]] = set()
        for line_count in range(1, count + 1):
            base, remainder = divmod(count, line_count)
            partitions.add(
                tuple([base + 1] * remainder + [base] * (line_count - remainder))
            )
        total_area = sum(width * height for width, height in tiles)
        base_width = math.sqrt(max(float(total_area), 1.0) * target_ar)
        for factor in (0.5, 0.65, 0.8, 1.0, 1.25, 1.6, 2.0):
            partitions.add(cls._greedy_partition(tiles, base_width * factor, spacing))
        return sorted(partitions)

    @staticmethod
    def _greedy_partition(
        tiles: list[tuple[int, int]],
        target_width: float,
        spacing: int,
    ) -> tuple[int, ...]:
        counts: list[int] = []
        row_width = 0.0
        row_count = 0
        for width, _height in tiles:
            candidate = float(width) if row_count == 0 else row_width + spacing + width
            if row_count > 0 and candidate > target_width + 1e-9:
                counts.append(row_count)
                row_width = float(width)
                row_count = 1
            else:
                row_width = candidate
                row_count += 1
        if row_count > 0:
            counts.append(row_count)
        return tuple(counts)

    @classmethod
    def _build_rows(
        cls,
        tiles: list[tuple[int, int]],
        partition: tuple[int, ...],
        spacing: int,
        align: str,
    ) -> _Layout:
        lines: list[list[int]] = []
        start = 0
        for count in partition:
            lines.append(list(range(start, start + count)))
            start += count

        line_widths = [
            sum(tiles[index][0] for index in line) + spacing * (len(line) - 1)
            for line in lines
        ]
        line_heights = [max(tiles[index][1] for index in line) for line in lines]
        canvas_width = max(line_widths)
        canvas_height = sum(line_heights) + spacing * (len(lines) - 1)

        placements: list[_Placement] = []
        y = 0
        for line, line_width, line_height in zip(lines, line_widths, line_heights):
            x = (canvas_width - line_width) // 2
            for index in line:
                width, height = tiles[index]
                if align == "start":
                    offset_y = 0
                elif align == "end":
                    offset_y = line_height - height
                else:
                    offset_y = (line_height - height) // 2
                placements.append(
                    _Placement(index, x, y + offset_y, width, height)
                )
                x += width + spacing
            y += line_height + spacing

        return _Layout(
            width=canvas_width,
            height=canvas_height,
            placements=placements,
            lines=tuple(partition),
            kind="rows",
        )

    @classmethod
    def _build_columns(
        cls,
        tiles: list[tuple[int, int]],
        partition: tuple[int, ...],
        spacing: int,
        align: str,
    ) -> _Layout:
        swapped = [(height, width) for width, height in tiles]
        layout = cls._build_rows(swapped, partition, spacing, align)
        placements = [
            _Placement(
                placement.index,
                placement.y,
                placement.x,
                placement.height,
                placement.width,
            )
            for placement in layout.placements
        ]
        return _Layout(
            width=layout.height,
            height=layout.width,
            placements=placements,
            lines=layout.lines,
            kind="columns",
        )

    @classmethod
    def _render_canvas(
        cls,
        frames: list[torch.Tensor],
        layout: _Layout,
        background_color: str,
    ) -> Image.Image:
        has_alpha = any(int(frame.shape[-1]) == 4 for frame in frames) or cls._background_needs_alpha(
            background_color
        )
        channels = 4 if has_alpha else 3
        background = cls._parse_color(background_color, has_alpha=has_alpha)
        size = (layout.width, layout.height)
        pil_frames = [cls._frame_to_pil(frame, channels) for frame in frames]

        if has_alpha:
            canvas = Image.new("RGBA", size, (0, 0, 0, 0))
            for placement in layout.placements:
                canvas.paste(pil_frames[placement.index], (placement.x, placement.y))
            fill_mask = Image.new("L", size, 255)
            for placement in layout.placements:
                fill_mask.paste(
                    0,
                    (
                        placement.x,
                        placement.y,
                        placement.x + placement.width,
                        placement.y + placement.height,
                    ),
                )
            canvas.paste(Image.new("RGBA", size, background), (0, 0), fill_mask)
            return canvas

        canvas = Image.new("RGB", size, background)
        for placement in layout.placements:
            canvas.paste(pil_frames[placement.index], (placement.x, placement.y))
        return canvas

    @staticmethod
    def _frame_to_pil(frame: torch.Tensor, channels: int) -> Image.Image:
        if isinstance(frame, torch.Tensor):
            arr = frame.detach().cpu().float().numpy()
        else:
            arr = np.asarray(frame, dtype=np.float32)
        arr = np.clip(arr, 0.0, 1.0)
        color_channels = int(arr.shape[2])
        if color_channels == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif color_channels == 2:
            gray = np.repeat(arr[..., :1], 3, axis=2)
            arr = np.concatenate([gray, arr[..., 1:2]], axis=2)
            color_channels = 4

        if channels == 4:
            if arr.shape[2] == 3:
                alpha = np.ones(arr.shape[:2] + (1,), dtype=arr.dtype)
                arr = np.concatenate([arr, alpha], axis=2)
            elif arr.shape[2] > 4:
                arr = arr[..., :4]
        elif arr.shape[2] > 3:
            arr = arr[..., :3]

        uint8_arr = (arr * 255.0).astype(np.uint8)
        mode = "RGBA" if channels == 4 else "RGB"
        return Image.fromarray(uint8_arr, mode=mode)

    @staticmethod
    def _parse_aspect_ratio(value) -> float:
        text = str(value if value is not None else "").strip().lower()
        try:
            if ":" in text:
                left, right = text.split(":", 1)
                ratio = float(left) / float(right)
            elif "/" in text:
                left, right = text.split("/", 1)
                ratio = float(left) / float(right)
            else:
                ratio = float(text)
            if math.isfinite(ratio) and ratio > 0.0:
                return ratio
        except (TypeError, ValueError, ZeroDivisionError):
            pass
        return 1.0

    @classmethod
    def _background_needs_alpha(cls, value) -> bool:
        if pad_color_is_transparent(value):
            return True
        text = str(value).strip().lower()
        hex_text = text[1:] if text.startswith("#") else text
        if len(hex_text) == 8:
            try:
                int(hex_text, 16)
                return True
            except ValueError:
                pass
        if "," in text:
            try:
                parts = [part.strip() for part in text.split(",") if part.strip() != ""]
                if len(parts) >= 4:
                    [float(part) for part in parts]
                    return True
            except ValueError:
                pass
        return False

    @staticmethod
    def _parse_color(color_str, has_alpha: bool) -> tuple[int, ...]:
        if isinstance(color_str, (tuple, list)):
            values = [float(value) for value in color_str]
            if has_alpha:
                if len(values) >= 4:
                    return tuple(int(round(value * 255.0)) for value in values[:4])
                if len(values) == 3:
                    return tuple(int(round(value * 255.0)) for value in values) + (255,)
            if len(values) >= 3:
                return tuple(int(round(value * 255.0)) for value in values[:3])
            return (255, 255, 255, 255) if has_alpha else (255, 255, 255)

        text = str(color_str if color_str is not None else "").strip().lower()
        if has_alpha and pad_color_is_transparent(text):
            return (0, 0, 0, 0)

        hex_text = text[1:] if text.startswith("#") else text
        if len(hex_text) == 8:
            try:
                r = int(hex_text[0:2], 16)
                g = int(hex_text[2:4], 16)
                b = int(hex_text[4:6], 16)
                a = int(hex_text[6:8], 16)
                return (r, g, b, a) if has_alpha else (r, g, b)
            except ValueError:
                pass

        try:
            gray = float(text)
            if 0.0 <= gray <= 1.0:
                gray_int = int(round(gray * 255.0))
                return (gray_int, gray_int, gray_int, 255) if has_alpha else (
                    gray_int,
                    gray_int,
                    gray_int,
                )
        except ValueError:
            pass

        if len(hex_text) == 6:
            try:
                r = int(hex_text[0:2], 16)
                g = int(hex_text[2:4], 16)
                b = int(hex_text[4:6], 16)
                return (r, g, b, 255) if has_alpha else (r, g, b)
            except ValueError:
                pass

        if "," in text:
            try:
                parts = [float(part.strip()) for part in text.split(",") if part.strip() != ""]
                if len(parts) >= 3:
                    if max(parts[:4]) > 1.0:
                        ints = [int(round(part)) for part in parts[:4]]
                    else:
                        ints = [int(round(part * 255.0)) for part in parts[:4]]
                    if has_alpha:
                        if len(ints) >= 4:
                            return (ints[0], ints[1], ints[2], ints[3])
                        return (ints[0], ints[1], ints[2], 255)
                    return (ints[0], ints[1], ints[2])
            except ValueError:
                pass

        rgb = parse_spacing_color(text)
        ints = [int(round(max(0.0, min(1.0, float(value))) * 255.0)) for value in rgb[:3]]
        return (ints[0], ints[1], ints[2], 255) if has_alpha else (ints[0], ints[1], ints[2])
