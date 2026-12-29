"""Dynamic background keywords for Image Alpha Split (e/a/ex/mr)."""

import asyncio

import torch

from _node_loader import load_node

SPLIT = load_node(
    "alpha_split_modes_test", "nodes/image/image_alpha_split.py"
).ImageAlphaSplit


def _run(image, background_color):
    return asyncio.run(
        SPLIT.execute(image=image, background_color=background_color)
    )


def _rgba_frame(height=5, width=5):
    return torch.zeros(1, height, width, 4)


def test_average_uses_alpha_weighted_foreground_color():
    frame = _rgba_frame(4, 4)
    frame[0, 0, 0, :3] = torch.tensor([1.0, 0.0, 0.0])
    frame[0, 0, 0, 3] = 1.0
    frame[0, 0, 2, :3] = torch.tensor([0.0, 1.0, 0.0])
    frame[0, 0, 2, 3] = 0.5
    frame[0, 0, 1, :3] = torch.tensor([0.0, 0.0, 1.0])
    frame[0, 0, 1, 3] = 0.0

    for keyword in ("a", "avg", "average"):
        output, _ = _run(frame, keyword)
        torch.testing.assert_close(
            output[0, 3, 3], torch.tensor([2.0 / 3.0, 1.0 / 3.0, 0.0])
        )


def test_edge_uses_opaque_inner_edge_not_the_whole_foreground():
    frame = _rgba_frame(5, 5)
    frame[0, 1:4, 1:4, :3] = torch.tensor([1.0, 0.0, 0.0])
    frame[0, 1:4, 1:4, 3] = 1.0
    frame[0, 2, 2, :3] = torch.tensor([0.0, 0.0, 1.0])

    for keyword in ("e", "edge"):
        output, _ = _run(frame, keyword)
        torch.testing.assert_close(output[0, 0, 0], torch.tensor([1.0, 0.0, 0.0]))

    averaged, _ = _run(frame, "a")
    torch.testing.assert_close(
        averaged[0, 0, 0], torch.tensor([8.0 / 9.0, 0.0, 1.0 / 9.0])
    )


def test_extend_fills_with_nearest_opaque_pixel_color():
    frame = _rgba_frame(5, 5)
    frame[0, 2, 2, :3] = torch.tensor([1.0, 0.0, 0.0])
    frame[0, 2, 2, 3] = 1.0
    frame[0, 2, 3, :3] = torch.tensor([0.0, 0.0, 1.0])
    frame[0, 2, 3, 3] = 0.0

    for keyword in ("ex", "extend"):
        output, _ = _run(frame, keyword)
        red = torch.tensor([1.0, 0.0, 0.0])
        torch.testing.assert_close(output[0, 0, 0], red)
        torch.testing.assert_close(output[0, 4, 4], red)
        torch.testing.assert_close(output[0, 2, 4], red)


def test_mirror_reflects_foreground_across_its_bounding_box():
    frame = _rgba_frame(3, 5)
    colors = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    frame[0, :, 1:4, :3] = colors.view(1, 1, 3, 3)
    frame[0, :, 1:4, 3] = 1.0

    red, green, blue = colors[0], colors[1], colors[2]
    for keyword in ("mr", "mirror"):
        output, _ = _run(frame, keyword)
        torch.testing.assert_close(
            output[0, 0], torch.stack([green, red, green, blue, green])
        )


def test_gray_alpha_input_supports_dynamic_modes():
    frame = torch.zeros(1, 4, 4, 2)
    frame[0, 1, 1, 0] = 0.6
    frame[0, 1, 1, 1] = 1.0

    output, _ = _run(frame, "a")
    torch.testing.assert_close(
        output[0, 0, 0], torch.tensor([0.6, 0.6, 0.6])
    )


def test_dynamic_modes_fall_back_to_white_without_alpha():
    frame = _rgba_frame(3, 3)
    for keyword in ("a", "e", "ex", "mr"):
        output, mask = _run(frame, keyword)
        torch.testing.assert_close(output[0, 0, 0], torch.ones(3))
        torch.testing.assert_close(mask, torch.zeros(1, 3, 3))
