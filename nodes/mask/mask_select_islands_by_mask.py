from __future__ import annotations

import asyncio
import os

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io
from scipy import ndimage


class MaskSelectIslandsByMask(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_MaskSelectIslandsByMask",
            display_name="Mask Select Islands by Mask",
            category="1hewNodes/mask",
            inputs=[
                io.Mask.Input("target_mask"),
                io.Mask.Input("select_mask"),
                io.Float.Input(
                    "threshold", default=0.5, min=0.0, max=1.0, step=0.01
                ),
                io.Combo.Input(
                    "connectivity",
                    options=["8", "4"],
                    default="8",
                ),
            ],
            outputs=[io.Mask.Output(display_name="mask")],
        )

    @classmethod
    async def execute(
        cls,
        target_mask: torch.Tensor,
        select_mask: torch.Tensor,
        threshold: float = 0.5,
        connectivity: str = "8",
    ) -> io.NodeOutput:
        target = cls._normalize_masks(target_mask)
        if target is None:
            return io.NodeOutput(torch.zeros((0, 64, 64), dtype=torch.float32))

        select = cls._normalize_masks(select_mask)
        batch_size = int(target.shape[0])
        if batch_size == 0 or select is None or int(select.shape[0]) == 0:
            return io.NodeOutput(torch.zeros_like(target))

        threshold_value = max(0.0, min(1.0, float(threshold)))
        connectivity_value = 2 if str(connectivity) == "8" else 1
        select_batch_size = int(select.shape[0])

        concurrency = max(1, min(batch_size, os.cpu_count() or 1))
        sem = asyncio.Semaphore(concurrency)
        tasks = []
        for b in range(batch_size):
            async def run_one(idx=b):
                async with sem:
                    select_item = select[idx % select_batch_size]
                    return await asyncio.to_thread(
                        cls._select_one,
                        target[idx],
                        select_item,
                        threshold_value,
                        connectivity_value,
                    )

            tasks.append(run_one())

        results = await asyncio.gather(*tasks)
        return io.NodeOutput(torch.stack(results))

    @staticmethod
    def _normalize_masks(mask: torch.Tensor) -> torch.Tensor | None:
        if not isinstance(mask, torch.Tensor):
            return None
        if mask.ndim == 2:
            return mask.unsqueeze(0).to(torch.float32)
        if mask.ndim == 3:
            return mask.to(torch.float32)
        if mask.ndim == 4 and int(mask.shape[-1]) >= 1:
            return mask[:, :, :, 0].to(torch.float32)
        return None

    @classmethod
    def _select_one(
        cls,
        target_2d: torch.Tensor,
        select_2d: torch.Tensor,
        threshold: float,
        connectivity: int,
    ) -> torch.Tensor:
        target_np = np.clip(
            target_2d.detach().cpu().numpy().astype(np.float32), 0.0, 1.0
        )
        select_np = np.clip(
            select_2d.detach().cpu().numpy().astype(np.float32), 0.0, 1.0
        )
        if select_np.shape != target_np.shape:
            select_np = F.interpolate(
                torch.from_numpy(select_np).unsqueeze(0).unsqueeze(0),
                size=target_np.shape,
                mode="nearest",
            )[0, 0].numpy()

        target_binary = target_np > float(threshold)
        select_binary = select_np > float(threshold)
        if not np.any(target_binary) or not np.any(select_binary):
            return torch.zeros_like(target_2d)

        structure = ndimage.generate_binary_structure(2, connectivity)
        labeled, _ = ndimage.label(target_binary, structure=structure)
        hit_labels = np.unique(labeled[select_binary])
        hit_labels = hit_labels[hit_labels != 0]
        if hit_labels.size == 0:
            return torch.zeros_like(target_2d)

        keep = np.isin(labeled, hit_labels)
        output = target_np * keep.astype(np.float32)
        return torch.from_numpy(output).to(
            dtype=target_2d.dtype, device=target_2d.device
        )
