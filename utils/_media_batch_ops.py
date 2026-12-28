"""Helpers for dynamic multi-input image/mask nodes with list inputs.

``is_input_list=True`` hands a linked input over whole: a single value arrives
as ``[value]`` (or a raw value when called directly), a list output arrives as
its list, and a missing link as ``(None,)``.  Image/mask list items are merged
into one batch tensor the same way ``Image List to Batch`` / ``Mask List to
Batch`` do: different sizes are padded on the right/bottom with zeros.
"""

from __future__ import annotations

from typing import Iterator

import torch


def iter_tensors(value) -> Iterator[torch.Tensor]:
    """Yield tensors from a value, flattening nested lists/tuples."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_tensors(item)


def _leaf_masks(value) -> Iterator[torch.Tensor]:
    for tensor in iter_tensors(value):
        if tensor.ndim == 4 and int(tensor.shape[1]) == 1:
            tensor = tensor.squeeze(1)
        if tensor.ndim == 2:
            yield tensor.unsqueeze(0)
        elif tensor.ndim == 3:
            yield tensor


def _promote_channels(tensor: torch.Tensor, target: int) -> torch.Tensor:
    channels = int(tensor.shape[3])
    if channels == target:
        return tensor
    if channels == 1 and target >= 3:
        tensor = tensor.repeat(1, 1, 1, 3)
        channels = 3
    if target == 4 and channels == 3:
        alpha = torch.ones(
            (tensor.shape[0], tensor.shape[1], tensor.shape[2], 1),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        return torch.cat([tensor, alpha], dim=3)
    if target == 3 and channels == 4:
        return tensor[:, :, :, :3]
    return tensor


def image_input_to_batch(value) -> torch.Tensor | None:
    """Normalize an IMAGE input (single, batch, list or ``(None,)``) to a batch."""
    images = []
    for tensor in iter_tensors(value):
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim == 4:
            images.append(tensor)
    if not images:
        return None
    if len(images) == 1:
        return images[0]

    base = images[0]
    images = [
        image.to(device=base.device, dtype=torch.float32) for image in images
    ]
    if any(int(image.shape[3]) == 4 for image in images):
        target_channels = 4
    elif any(int(image.shape[3]) == 3 for image in images):
        target_channels = 3
    else:
        target_channels = int(images[0].shape[3])
    images = [_promote_channels(image, target_channels) for image in images]

    max_h = max(int(image.shape[1]) for image in images)
    max_w = max(int(image.shape[2]) for image in images)
    padded = []
    for image in images:
        pad_h = max_h - int(image.shape[1])
        pad_w = max_w - int(image.shape[2])
        if pad_h > 0 or pad_w > 0:
            image = torch.nn.functional.pad(
                image, (0, 0, 0, pad_w, 0, pad_h), value=0.0
            )
        padded.append(image)
    return torch.cat(padded, dim=0)


def mask_input_to_batch(value) -> torch.Tensor | None:
    """Normalize a MASK input (single, batch, list or ``(None,)``) to a batch."""
    masks = list(_leaf_masks(value))
    if not masks:
        return None
    if len(masks) == 1:
        return masks[0]

    base = masks[0]
    masks = [
        mask.to(device=base.device, dtype=torch.float32) for mask in masks
    ]
    max_h = max(int(mask.shape[1]) for mask in masks)
    max_w = max(int(mask.shape[2]) for mask in masks)
    padded = []
    for mask in masks:
        pad_h = max_h - int(mask.shape[1])
        pad_w = max_w - int(mask.shape[2])
        if pad_h > 0 or pad_w > 0:
            mask = torch.nn.functional.pad(
                mask, (0, pad_w, 0, pad_h), value=0.0
            )
        padded.append(mask)
    return torch.cat(padded, dim=0)


def flatten_mask_items(value) -> list[torch.Tensor]:
    """Split a MASK / MASK list into individual 2D masks, dropping None."""
    items = []
    for mask in _leaf_masks(value):
        items.extend(mask[index] for index in range(int(mask.shape[0])))
    return items
