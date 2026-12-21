"""Tests for Image Smart Stitch's fixed-size intelligent layout."""

import asyncio

import torch

from _comfy_stub import install

install()

from _node_loader import load_node

SMART = load_node(
    "image_smart_stitch_under_test", "nodes/image/image_smart_stitch.py"
).ImageSmartStitch


def _run(**kwargs):
    return asyncio.run(SMART.execute(**kwargs))


def _frame(height, width, color, channels=3):
    tensor = torch.zeros((height, width, channels), dtype=torch.float32)
    tensor[..., :3] = torch.tensor(color, dtype=torch.float32)
    if channels == 4:
        tensor[..., 3] = 1.0
    return tensor.unsqueeze(0)


RED = (1.0, 0.0, 0.0)
GREEN = (0.0, 1.0, 0.0)
BLUE = (0.0, 0.0, 1.0)
WHITE = (1.0, 1.0, 1.0)


def _color_at(image, y, x):
    return tuple(float(value) for value in image[0, y, x, :3])


def test_schema_contract():
    schema = SMART.define_schema()

    assert schema["node_id"] == "1hew_ImageSmartStitch"
    assert schema["display_name"] == "Image Smart Stitch"
    assert schema["category"] == "1hewNodes/image"
    assert [port["id"] for port in schema["inputs"]] == [
        "image_1",
        "image_2",
        "aspect_ratio",
        "align",
        "spacing",
        "background_color",
        "reorder",
    ]
    assert schema["inputs"][1]["optional"] is True
    assert schema["inputs"][-1]["default"] is False
    assert [port["display_name"] for port in schema["outputs"]] == ["image"]


def test_aspect_ratio_options_follow_gemini_ratio_order():
    schema = SMART.define_schema()
    ratio_input = next(
        port for port in schema["inputs"] if port["id"] == "aspect_ratio"
    )

    assert ratio_input["options"] == [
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
    assert ratio_input["default"] == "1:1"
    assert SMART._parse_aspect_ratio("8:1") == 8.0
    assert SMART._parse_aspect_ratio("1:8") == 0.125


def test_two_equal_images_stitch_side_by_side():
    first = _frame(10, 10, RED)
    second = _frame(10, 10, GREEN)

    out = _run(image_1=first, image_2=second)[0]

    assert out.shape == (1, 10, 20, 3)
    torch.testing.assert_close(out[0, :, :10], first[0])
    torch.testing.assert_close(out[0, :, 10:], second[0])


def test_four_equal_images_become_two_by_two():
    frames = [
        _frame(10, 10, RED),
        _frame(10, 10, GREEN),
        _frame(10, 10, BLUE),
        _frame(10, 10, (1.0, 1.0, 0.0)),
    ]

    out = _run(
        image_1=frames[0],
        image_2=frames[1],
        image_3=frames[2],
        image_4=frames[3],
    )[0]

    assert out.shape == (1, 20, 20, 3)
    assert _color_at(out, 5, 5) == RED
    assert _color_at(out, 5, 15) == GREEN
    assert _color_at(out, 15, 5) == BLUE
    assert _color_at(out, 15, 15) == (1.0, 1.0, 0.0)


def test_smart_layout_uses_actual_sizes_without_resizing():
    wide = _frame(90, 160, RED)
    tall_a = _frame(120, 80, GREEN)
    tall_b = _frame(120, 80, BLUE)

    out = _run(image_1=wide, image_2=tall_a, image_3=tall_b)[0]

    # [wide] on top and [tall_a, tall_b] below tile the 160x210 rectangle
    # exactly, so the smart layout picks it over a single wide row.
    assert out.shape == (1, 210, 160, 3)
    torch.testing.assert_close(out[0, 0:90, 0:160], wide[0])
    torch.testing.assert_close(out[0, 90:210, 0:80], tall_a[0])
    torch.testing.assert_close(out[0, 90:210, 80:160], tall_b[0])


def test_aspect_ratio_biases_arrangement_without_resizing():
    first = _frame(90, 160, RED)
    second = _frame(90, 160, GREEN)

    square = _run(image_1=first, image_2=second, aspect_ratio="1:1")[0]
    wide = _run(image_1=first, image_2=second, aspect_ratio="21:9")[0]

    assert square.shape == (1, 180, 160, 3)
    assert wide.shape == (1, 90, 320, 3)


def test_align_controls_cross_axis_placement():
    short = _frame(20, 40, RED)
    tall = _frame(40, 20, GREEN)

    centered = _run(image_1=short, image_2=tall, aspect_ratio="21:9", align="center")[0]
    started = _run(image_1=short, image_2=tall, aspect_ratio="21:9", align="start")[0]
    ended = _run(image_1=short, image_2=tall, aspect_ratio="21:9", align="end")[0]

    assert centered.shape == (1, 40, 60, 3)
    assert _color_at(centered, 0, 5) == WHITE
    assert _color_at(centered, 10, 5) == RED
    assert _color_at(centered, 30, 5) == WHITE
    assert _color_at(started, 0, 5) == RED
    assert _color_at(started, 20, 5) == WHITE
    assert _color_at(ended, 0, 5) == WHITE
    assert _color_at(ended, 20, 5) == RED


def test_spacing_and_transparent_background():
    first = _frame(10, 10, RED)
    second = _frame(10, 10, GREEN)

    out = _run(
        image_1=first,
        image_2=second,
        spacing=6,
        background_color="transparent",
    )[0]

    assert out.shape == (1, 10, 26, 4)
    torch.testing.assert_close(out[0, :, :10, :3], first[0])
    torch.testing.assert_close(out[0, :, 16:, :3], second[0])
    assert torch.all(out[0, :, 10:16, 3] == 0)
    assert torch.all(out[0, :, :10, 3] == 1)


def test_rgba_input_keeps_alpha_and_background_only_fills_gaps():
    first = torch.zeros((1, 4, 4, 4), dtype=torch.float32)
    first[..., :3] = torch.tensor(RED)
    first[..., 3] = 1.0
    first[0, 1, 1, 3] = 0.0
    second = _frame(4, 4, BLUE, channels=4)

    out = _run(image_1=first, image_2=second, background_color="1.0")[0]

    assert out.shape == (1, 4, 8, 4)
    assert float(out[0, 1, 1, 3]) == 0.0
    assert float(out[0, 2, 2, 3]) == 1.0
    torch.testing.assert_close(out[0, :, 4:, :3], second[0, ..., :3])


def test_batch_inputs_are_flattened_in_port_order():
    batch = torch.cat([_frame(10, 10, RED), _frame(10, 10, GREEN)], dim=0)
    appended = _frame(10, 10, BLUE)

    out = _run(image_1=batch, image_2=appended)[0]

    assert out.shape == (1, 20, 20, 3)
    assert _color_at(out, 5, 10) == RED
    assert _color_at(out, 15, 5) == GREEN
    assert _color_at(out, 15, 15) == BLUE


def test_dynamic_ports_skip_missing_indices():
    first = _frame(10, 10, RED)
    third = _frame(10, 10, BLUE)

    out = _run(image_1=first, image_2=None, image_3=third)[0]

    assert out.shape == (1, 10, 20, 3)
    torch.testing.assert_close(out[0, :, :10], first[0])
    torch.testing.assert_close(out[0, :, 10:], third[0])


def test_single_image_passthrough_keeps_shape_and_pixels():
    frame = torch.linspace(0.0, 1.0, 7 * 5 * 3, dtype=torch.float32).reshape(
        1, 7, 5, 3
    )

    out = _run(image_1=frame)[0]

    assert out.shape == frame.shape
    torch.testing.assert_close(out, frame, atol=1.0 / 255.0 + 1e-6, rtol=0.0)


def test_large_counts_use_balanced_layout():
    frames = [_frame(10, 10, RED) for _ in range(16)]

    out = _run(
        image_1=frames[0],
        image_2=frames[1],
        **{f"image_{index + 1}": frames[index] for index in range(2, 16)},
    )[0]

    assert out.shape == (1, 40, 40, 3)
    assert _color_at(out, 35, 35) == RED


def test_reorder_finds_tighter_layout():
    frames = [
        _frame(20, 10, RED),
        _frame(10, 40, GREEN),
        _frame(40, 20, BLUE),
        _frame(40, 20, (1.0, 1.0, 0.0)),
    ]
    kwargs = {
        "image_1": frames[0],
        "image_2": frames[1],
        "image_3": frames[2],
        "image_4": frames[3],
    }

    kept = _run(**kwargs)[0]
    reordered = _run(reorder=True, **kwargs)[0]

    assert kept.shape == (1, 60, 50, 3)
    assert reordered.shape == (1, 50, 50, 3)
    # Reordering puts the 40x10 tile above a 50-pixel row of the other tiles.
    assert _color_at(reordered, 5, 25) == GREEN
    assert _color_at(reordered, 30, 5) == RED
    assert _color_at(reordered, 30, 20) == BLUE
    assert _color_at(reordered, 30, 40) == (1.0, 1.0, 0.0)


def test_reorder_never_scores_worse_than_input_order():
    frames = [
        _frame(50, 120, RED),
        _frame(90, 60, GREEN),
        _frame(40, 40, BLUE),
        _frame(70, 100, (1.0, 1.0, 0.0)),
        _frame(30, 80, (0.0, 1.0, 1.0)),
    ]
    kwargs = {"image_1": frames[0]}
    for index, frame in enumerate(frames[1:], start=2):
        kwargs[f"image_{index}"] = frame

    kept = _run(**kwargs)[0]
    reordered = _run(reorder=True, **kwargs)[0]

    assert reordered.shape[1] * reordered.shape[2] <= kept.shape[1] * kept.shape[2]


def test_empty_batch_returns_empty_canvas():
    out = _run(image_1=torch.zeros((0, 8, 8, 3), dtype=torch.float32))[0]

    assert out.shape == (1, 64, 64, 3)
    assert torch.all(out == 0)
