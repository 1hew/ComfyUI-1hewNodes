"""Tests for the transparent-canvas sheet / island split nodes."""

import asyncio

import pytest
import torch

from _comfy_stub import install

install()

from _node_loader import load_node

SHEET = load_node(
    "sheet_under_test",
    "nodes/image_crop/image_sheet_split.py",
).ImageSheetSplit
ISLAND = load_node(
    "island_under_test",
    "nodes/image_crop/image_island_split.py",
).ImageIslandSplit

RED = (1.0, 0.0, 0.0)
GREEN = (0.0, 1.0, 0.0)
BLUE = (0.0, 0.0, 1.0)
YELLOW = (1.0, 1.0, 0.0)


def _canvas(height, width):
    return torch.zeros((1, height, width, 4), dtype=torch.float32)


def _paint(image, top, bottom, left, right, color, alpha=1.0):
    image[0, top:bottom, left:right, :3] = torch.tensor(color, dtype=torch.float32)
    image[0, top:bottom, left:right, 3] = alpha
    return image


def _run(node, **kwargs):
    return asyncio.run(node.execute(**kwargs))


def test_sheet_schema_contract():
    schema = SHEET.define_schema()

    assert schema["node_id"] == "1hew_ImageSheetSplit"
    assert schema["display_name"] == "Image Sheet Split"
    assert schema["category"] == "1hewNodes/image/crop"
    assert not schema.get("is_output_node")
    assert [port["id"] for port in schema["inputs"]] == [
        "image",
        "mask",
        "output_crop",
    ]
    ports = {port["id"]: port for port in schema["inputs"]}
    assert ports["mask"].get("optional") is True
    assert ports["output_crop"]["default"] is True
    assert len(schema["outputs"]) == 1
    assert schema["outputs"][0]["type"] == "IMAGE"
    assert schema["outputs"][0]["is_output_list"] is True


def test_island_schema_contract_folds_spacing_parameter():
    schema = ISLAND.define_schema()

    assert schema["node_id"] == "1hew_ImageIslandSplit"
    assert schema["display_name"] == "Image Island Split"
    assert schema["category"] == "1hewNodes/image/crop"
    assert not schema.get("is_output_node")
    assert [port["id"] for port in schema["inputs"]] == [
        "image",
        "mask",
        "alpha_threshold",
        "spacing_scale",
        "output_crop",
    ]
    ports = {port["id"]: port for port in schema["inputs"]}
    assert ports["mask"].get("optional") is True
    assert ports["alpha_threshold"]["default"] == 193
    assert ports["spacing_scale"]["default"] == 1.0
    assert ports["spacing_scale"]["type"] == "FLOAT"
    assert ports["spacing_scale"]["min"] == 0.0
    assert ports["spacing_scale"]["max"] == 10.0
    assert ports["spacing_scale"]["step"] == 0.05
    assert ports["output_crop"]["default"] is True
    assert len(schema["outputs"]) == 1
    assert schema["outputs"][0]["is_output_list"] is True


@pytest.mark.parametrize("output_crop", [False, True])
def test_sheet_crops_to_content_or_keeps_original_positions(output_crop):
    image = _canvas(16, 16)
    # Offset the contents inside their cells to distinguish tight crops from whole cells.
    subjects = (
        (1, 4, 1, 6, RED),
        (3, 7, 10, 15, GREEN),
        (9, 13, 2, 7, BLUE),
        (11, 15, 9, 14, YELLOW),
    )
    for subject in subjects:
        _paint(image, *subject)

    pieces = _run(SHEET, image=image, output_crop=output_crop)[0]

    assert len(pieces) == 4
    for piece, (top, bottom, left, right, _) in zip(pieces, subjects):
        content = image[:, top:bottom, left:right]
        if not output_crop:
            expected = torch.zeros_like(image)
            expected[:, top:bottom, left:right] = content
        else:
            expected = content
        torch.testing.assert_close(piece, expected)


def test_sheet_crop_preserves_faint_alpha_and_internal_gaps():
    image = _canvas(12, 12)
    image[..., :3] = 1.0  # Hidden RGB is not part of the visible bounds.
    _paint(image, 4, 7, 4, 8, RED)
    _paint(image, 2, 3, 2, 3, RED, alpha=1 / 255)
    _paint(image, 8, 9, 9, 10, GREEN, alpha=2 / 255)

    pieces = _run(SHEET, image=image)[0]

    assert len(pieces) == 1
    torch.testing.assert_close(pieces[0], image[:, 2:9, 2:10])


@pytest.mark.parametrize("output_crop, side", [(True, 1), (False, 16)])
def test_sheet_empty_cell_keeps_its_slot(output_crop, side):
    image = _canvas(16, 16)
    _paint(image, 1, 5, 1, 5, RED)
    _paint(image, 1, 5, 10, 14, GREEN)
    _paint(image, 10, 14, 1, 5, BLUE)

    pieces = _run(SHEET, image=image, output_crop=output_crop)[0]

    assert len(pieces) == 4
    torch.testing.assert_close(pieces[3], image.new_zeros((1, side, side, 4)))


def test_sheet_without_alpha_gaps_returns_whole_image_as_one_tile():
    image = torch.ones((1, 8, 8, 3), dtype=torch.float32)

    pieces = _run(SHEET, image=image)[0]

    assert len(pieces) == 1
    assert pieces[0].shape == (1, 8, 8, 4)
    assert float(pieces[0][..., 3].min()) == 1.0


def test_sheet_uses_optional_mask_as_transparency():
    image = torch.ones((1, 8, 8, 3), dtype=torch.float32)
    mask = torch.zeros((1, 8, 8), dtype=torch.float32)
    mask[0, :, :4] = 1.0

    masked = _run(SHEET, image=image, mask=mask)[0][0]
    unmasked = _run(SHEET, image=image)[0][0]

    assert masked.shape == (1, 8, 4, 4)
    assert unmasked.shape == (1, 8, 8, 4)
    torch.testing.assert_close(masked, unmasked[:, :, 4:])
    assert float(unmasked[..., 3].min()) == 1.0


def test_sheet_flattens_batch_frames():
    frame_a = _canvas(16, 16)
    _paint(frame_a, 1, 7, 1, 7, RED)
    _paint(frame_a, 1, 7, 9, 15, GREEN)
    frame_b = _canvas(16, 16)
    _paint(frame_b, 1, 7, 1, 7, BLUE)
    _paint(frame_b, 1, 7, 9, 15, YELLOW)

    pieces = _run(SHEET, image=torch.cat([frame_a, frame_b], dim=0))[0]

    assert len(pieces) == 4
    for piece, color in zip(pieces, (RED, GREEN, BLUE, YELLOW)):
        assert int((piece[..., 3] > 0).sum()) == 36
        mask = piece[0, ..., 3] > 0
        torch.testing.assert_close(piece[0][mask][:, :3], torch.tensor(color).expand(36, 3))


def test_sheet_ambiguous_detail_does_not_collapse_columns():
    image = _canvas(120, 100)
    for y in (5, 45, 85):
        _paint(image, y, y + 30, 5, 30, RED)
        _paint(image, y, y + 30, 71, 95, GREEN)
    # Span the whole cut search window, only slightly closer to red.
    _paint(image, 59, 61, 35, 65, BLUE)
    pieces = _run(SHEET, image=image, output_crop=False)[0]
    assert len(pieces) == 6
    torch.testing.assert_close(torch.stack(pieces).sum(0), image)
    torch.testing.assert_close(pieces[2][:, 59:61, 35:65], image[:, 59:61, 35:65])


def test_sheet_empty_image_returns_empty_list():
    assert _run(SHEET, image=torch.zeros((0, 8, 8, 4)))[0] == []
    assert _run(SHEET, image=None)[0] == []


def test_island_split_crops_each_island():
    image = _canvas(20, 20)
    _paint(image, 2, 6, 3, 7, RED)
    _paint(image, 10, 14, 12, 16, GREEN)

    red, green = _run(ISLAND, image=image)[0]
    torch.testing.assert_close(red, image[:, 2:6, 3:7])
    torch.testing.assert_close(green, image[:, 10:14, 12:16])


def test_island_threshold_separates_soft_alpha_bridge():
    image = _canvas(12, 8)
    _paint(image, 1, 4, 1, 4, RED)
    _paint(image, 8, 11, 1, 4, GREEN)
    # Faint bridge connecting the two opaque cores.
    image[0, 4:8, 2, :3] = torch.tensor(RED)
    image[0, 4:8, 2, 3] = 0.3

    split = _run(ISLAND, image=image, alpha_threshold=193)[0]
    merged = _run(ISLAND, image=image, alpha_threshold=50)[0]

    assert len(split) == 2
    assert len(merged) == 1


def test_island_spacing_full_canvas_keeps_single_anchor_and_spreads():
    image = _canvas(20, 20)
    _paint(image, 5, 8, 2, 5, RED)
    _paint(image, 5, 8, 14, 17, GREEN)

    original = _run(ISLAND, image=image, spacing_scale=1.0, output_crop=False)[0]
    assert all(piece.shape == (1, 20, 20, 4) for piece in original)
    assert int((original[0][0, :, :, 3] > 0).sum()) == 9
    assert int((original[1][0, :, :, 3] > 0).sum()) == 9
    # spacing = 1 keeps the original positions.
    torch.testing.assert_close(original[0][0, 5:8, 2:5, :3], torch.tensor(RED).expand(3, 3, 3))
    torch.testing.assert_close(original[1][0, 5:8, 14:17, :3], torch.tensor(GREEN).expand(3, 3, 3))

    spread = _run(ISLAND, image=image, spacing_scale=2.0, output_crop=False)[0]
    # anchor x = 9.5; centers 3.5 / 15.5 at spacing 2 -> -4 / 24 .. 27, canvas 27x20.
    assert all(piece.shape == (1, 20, 27, 4) for piece in spread)
    torch.testing.assert_close(spread[0][0, 5:8, 0:3, :3], torch.tensor(RED).expand(3, 3, 3))
    torch.testing.assert_close(spread[1][0, 5:8, 24:27, :3], torch.tensor(GREEN).expand(3, 3, 3))
    assert int((spread[0][..., 3] > 0).sum()) == 9
    assert int((spread[1][..., 3] > 0).sum()) == 9

    gathered = _run(ISLAND, image=image, spacing_scale=0.5, output_crop=False)[0]
    assert all(piece.shape == (1, 20, 20, 4) for piece in gathered)
    # centers 6.5 / 12.5 -> boxes x 5..8 and 11..14.
    assert int((gathered[0][0, :, :, 3] > 0).sum()) == 9
    assert int((gathered[1][0, :, :, 3] > 0).sum()) == 9
    torch.testing.assert_close(gathered[0][0, 5:8, 5:8, :3], torch.tensor(RED).expand(3, 3, 3))
    torch.testing.assert_close(gathered[1][0, 5:8, 11:14, :3], torch.tensor(GREEN).expand(3, 3, 3))


def test_island_spacing_without_full_canvas_keeps_pieces_order_and_content():
    image = _canvas(20, 20)
    _paint(image, 5, 8, 2, 5, RED)
    _paint(image, 5, 8, 14, 17, GREEN)

    one = _run(ISLAND, image=image, spacing_scale=1.0, output_crop=True)[0]
    two = _run(ISLAND, image=image, spacing_scale=2.0, output_crop=True)[0]

    assert len(one) == len(two) == 2
    assert all(piece.shape == (1, 3, 3, 4) for piece in one + two)
    for a, b in zip(one, two):
        torch.testing.assert_close(a, b)


def test_island_uses_mask_and_flattens_batch():
    rgb = torch.full((2, 20, 20, 3), 0.5, dtype=torch.float32)
    mask = torch.ones((2, 20, 20), dtype=torch.float32)
    mask[0, 2:6, 3:7] = 0.0
    mask[0, 10:14, 12:16] = 0.0
    mask[1, 2:6, 3:7] = 0.0

    pieces = _run(ISLAND, image=rgb, mask=mask)[0]
    assert len(pieces) == 3
    assert all(piece.shape == (1, 4, 4, 4) for piece in pieces)
    assert all(float(piece[..., 3].min()) == 1.0 for piece in pieces)


def test_island_empty_and_blank_inputs():
    assert _run(ISLAND, image=torch.zeros((0, 8, 8, 4)))[0] == []
    assert _run(ISLAND, image=None)[0] == []
    with pytest.raises(ValueError):
        _run(ISLAND, image=_canvas(8, 8))


def test_island_reading_order_ignores_jitter():
    image = _canvas(30, 30)
    _paint(image, 4, 12, 1, 8, RED)
    _paint(image, 2, 10, 15, 22, GREEN)
    _paint(image, 16, 24, 1, 8, BLUE)
    _paint(image, 15, 23, 15, 22, YELLOW)
    pieces = _run(ISLAND, image=image)[0]
    assert len(pieces) == 4
    for piece, color in zip(pieces, (RED, GREEN, BLUE, YELLOW)):
        torch.testing.assert_close(piece[0, 0, 0, :3], torch.tensor(color))


def test_island_fringe_stays_with_connected_core_across_gap():
    image = _canvas(10, 20)
    _paint(image, 2, 7, 1, 4, RED)
    _paint(image, 2, 7, 4, 12, RED, alpha=0.3)
    _paint(image, 2, 7, 13, 16, GREEN)
    _paint(image, 3, 4, 16, 18, GREEN, alpha=1 / 255)
    left, right = _run(ISLAND, image=image, output_crop=False)[0]
    torch.testing.assert_close(left + right, image)
    torch.testing.assert_close(left[:, :, :12], image[:, :, :12])
    assert not right[:, :, :12].any()
