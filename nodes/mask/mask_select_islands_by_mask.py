from __future__ import annotations

import asyncio
import os

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io
from scipy import ndimage


class MaskSelectIslandsByMask(io.ComfyNode):
    FOREGROUND_THRESHOLD = 0.5
    CONNECTIVITY = 2

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="1hew_MaskSelectIslandsByMask",
            display_name="Mask Select Island",
            category="1hewNodes/mask",
            inputs=[
                io.Mask.Input("target_mask"),
                io.Mask.Input("select_mask"),
            ],
            outputs=[io.Mask.Output(display_name="mask")],
        )

    @classmethod
    async def execute(
        cls,
        target_mask: torch.Tensor,
        select_mask: torch.Tensor,
    ) -> io.NodeOutput:
        target = cls._normalize_masks(target_mask)
        if target is None:
            return io.NodeOutput(torch.zeros((0, 64, 64), dtype=torch.float32))

        select = cls._normalize_masks(select_mask)
        batch_size = int(target.shape[0])
        if batch_size == 0 or select is None or int(select.shape[0]) == 0:
            return io.NodeOutput(torch.zeros_like(target))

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

        target_binary = target_np > cls.FOREGROUND_THRESHOLD
        select_binary = select_np > cls.FOREGROUND_THRESHOLD
        if not np.any(target_binary) or not np.any(select_binary):
            return torch.zeros_like(target_2d)

        structure = ndimage.generate_binary_structure(2, cls.CONNECTIVITY)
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
