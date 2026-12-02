"""Island selection semantics for Mask Select Islands by Mask.

The node labels the target mask, keeps every island that shares at least one
foreground pixel with the select mask, and returns those islands whole.
"""

import asyncio

import torch

from _node_loader import load_node

NODE = load_node(
    "mask_select_islands_by_mask_under_test",
    "nodes/mask/mask_select_islands_by_mask.py",
    categories=["mask"],
).MaskSelectIslandsByMask


def _run(target, select, threshold=0.5, connectivity="8"):
    return asyncio.run(
        NODE.execute(
            target_mask=target,
            select_mask=select,
            threshold=threshold,
            connectivity=connectivity,
        )
    )[0]


def _scene():
    """Five islands: outside, straddling, inside, tangent, and far outside."""
    target = torch.zeros(1, 24, 24)
    target[0, 1:5, 1:5] = 1.0  # 1: left of the selection
    target[0, 1:5, 7:12] = 1.0  # 2: straddles the selection's left edge
    target[0, 1:5, 15:19] = 1.0  # 3: fully inside the selection
    target[0, 8:12, 7:12] = 1.0  # 4: touches the selection's bottom edge only
    target[0, 15:19, 15:19] = 1.0  # 5: far outside

    select = torch.zeros(1, 24, 24)
    select[0, 0:8, 9:22] = 1.0
    return target, select


def test_schema_declares_inputs():
    schema = NODE.define_schema()
    assert schema["node_id"] == "1hew_MaskSelectIslandsByMask"
    assert [item["id"] for item in schema["inputs"]] == [
        "target_mask",
        "select_mask",
        "threshold",
        "connectivity",
    ]


def test_straddling_island_is_kept_whole():
    target, select = _scene()
    out = _run(target, select)
    assert float(out[0, 2, 7]) == 1.0  # part outside the selection is kept
    assert float(out[0, 2, 9]) == 1.0  # part inside the selection
    assert float(out[0, 2, 16]) == 1.0  # fully covered island


def test_islands_outside_or_tangent_are_dropped():
    target, select = _scene()
    out = _run(target, select)
    assert float(out[0, 2, 2]) == 0.0  # island 1, outside
    assert float(out[0, 9, 8]) == 0.0  # island 4, touches the edge only
    assert float(out[0, 16, 16]) == 0.0  # island 5, outside


def test_empty_selection_returns_empty_mask():
    target, _ = _scene()
    out = _run(target, torch.zeros(1, 24, 24))
    assert float(out.max()) == 0.0
    assert tuple(out.shape) == (1, 24, 24)


def test_empty_target_returns_empty_batch():
    out = _run(torch.zeros(0, 16, 16), torch.ones(1, 16, 16))
    assert tuple(out.shape) == (0, 16, 16)


def test_grayscale_values_are_preserved():
    target = torch.zeros(1, 8, 8)
    target[0, 1:4, 1:4] = 0.75
    select = torch.zeros(1, 8, 8)
    select[0, 2:3, 2:3] = 1.0
    out = _run(target, select)
    assert float(out[0, 1, 1]) == 0.75
    assert float(out[0, 2, 2]) == 0.75


def test_threshold_controls_what_counts_as_overlap():
    target = torch.zeros(1, 8, 8)
    target[0, 1:4, 1:4] = 1.0
    select = torch.zeros(1, 8, 8)
    select[0, 1:4, 1:4] = 0.3

    assert float(_run(target, select, threshold=0.5).max()) == 0.0
    assert float(_run(target, select, threshold=0.2)[0, 1, 1]) == 1.0


def test_connectivity_controls_target_island_grouping():
    target = torch.zeros(1, 8, 8)
    target[0, 1:3, 1:3] = 1.0
    target[0, 3:5, 3:5] = 1.0  # diagonal contact with the first block
    select = torch.zeros(1, 8, 8)
    select[0, 1:3, 1:3] = 1.0

    out_8 = _run(target, select, connectivity="8")
    assert float(out_8[0, 3, 3]) == 1.0  # merged diagonal island kept whole

    out_4 = _run(target, select, connectivity="4")
    assert float(out_4[0, 3, 3]) == 0.0  # separate island not selected


def test_batch_broadcasts_single_selection_mask():
    target, select = _scene()
    batch = torch.cat([target, target], dim=0)
    out = _run(batch, select)
    assert tuple(out.shape) == (2, 24, 24)
    assert float(out[0, 2, 7]) == 1.0
    assert float(out[1, 2, 7]) == 1.0  # single selection applied to both


def test_two_dimensional_input_is_promoted_to_batch():
    target, select = _scene()
    out = _run(target[0], select[0])
    assert tuple(out.shape) == (1, 24, 24)
    assert float(out[0, 2, 7]) == 1.0


def test_select_mask_is_resized_to_target_size():
    target = torch.zeros(1, 8, 8)
    target[0, 1:4, 1:4] = 1.0
    select = torch.zeros(1, 4, 4)
    select[0, 1:2, 1:2] = 1.0
    out = _run(target, select)
    assert float(out[0, 1, 1]) == 1.0
