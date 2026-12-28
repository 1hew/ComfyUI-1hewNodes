"""Regression tests for Image Alpha Check's useful-alpha detection."""

import asyncio

import torch

from _node_loader import load_node

NODE = load_node(
    "image_alpha_check_under_test", "nodes/logic/image_alpha_check.py"
).ImageAlphaCheck


def _rgba(alpha):
    height, width = alpha.shape[0], alpha.shape[1]
    image = torch.zeros((height, width, 4), dtype=torch.float32)
    image[:, :, :3] = 0.25
    image[:, :, 3] = alpha
    return image


def test_schema_exposes_node_metadata_and_order():
    schema = NODE.define_schema()
    assert schema["node_id"] == "1hew_ImageAlphaCheck"
    assert schema["display_name"] == "Image Alpha Check"
    assert schema["category"] == "1hewNodes/logic"
    assert [item["id"] for item in schema["inputs"]] == ["mode", "threshold", "image"]
    assert schema["inputs"][0]["default"] == "all"
    assert [item["display_name"] for item in schema["outputs"]] == [
        "bool",
        "channel",
    ]


def test_rgb_input_has_no_useful_alpha_but_reports_channels():
    image = torch.zeros((1, 8, 8, 3))
    assert asyncio.run(NODE.execute(image)) == (False, 3)


def test_fully_opaque_fourth_channel_is_a_placeholder():
    image = _rgba(torch.ones((8, 8))).unsqueeze(0)
    assert asyncio.run(NODE.execute(image)) == (False, 4)


def test_round_trip_float_noise_counts_as_opaque():
    image = _rgba(torch.full((8, 8), 0.999)).unsqueeze(0)
    assert asyncio.run(NODE.execute(image)) == (False, 4)


def test_transparent_pixel_makes_alpha_useful():
    alpha = torch.ones((8, 8))
    alpha[3, 4] = 0.0
    image = _rgba(alpha).unsqueeze(0)
    assert asyncio.run(NODE.execute(image)) == (True, 4)


def test_uniform_translucent_alpha_is_useful():
    image = _rgba(torch.full((8, 8), 0.5)).unsqueeze(0)
    assert asyncio.run(NODE.execute(image)) == (True, 4)


def test_threshold_controls_the_opaque_cutoff():
    image = _rgba(torch.full((8, 8), 0.99)).unsqueeze(0)
    assert asyncio.run(NODE.execute(image, threshold=254 / 255)) == (True, 4)
    assert asyncio.run(NODE.execute(image, threshold=0.95)) == (False, 4)


def test_batch_modes_combine_frames():
    opaque = _rgba(torch.ones((8, 8)))
    alpha = torch.ones((8, 8))
    alpha[0, 0] = 0.4
    cutout = _rgba(alpha)
    batch = torch.stack([opaque, cutout], dim=0)

    assert asyncio.run(NODE.execute(batch, mode="any")) == (True, 4)
    assert asyncio.run(NODE.execute(batch, mode="all")) == (False, 4)
    assert asyncio.run(NODE.execute(batch)) == (False, 4)
    assert asyncio.run(NODE.execute(torch.stack([cutout, cutout]), mode="all")) == (
        True,
        4,
    )


def test_three_dimensional_and_list_inputs_are_accepted():
    alpha = torch.ones((8, 8))
    alpha[0, 0] = 0.0
    image = _rgba(alpha)
    assert asyncio.run(NODE.execute(image)) == (True, 4)
    assert asyncio.run(NODE.execute([image])) == (True, 4)


def test_invalid_and_empty_inputs_return_false_with_channel_count():
    assert asyncio.run(NODE.execute(None)) == (False, 0)
    assert asyncio.run(NODE.execute(torch.zeros((8, 8)))) == (False, 0)
    assert asyncio.run(NODE.execute(torch.zeros((0, 8, 8, 4)))) == (False, 4)
    assert asyncio.run(NODE.execute(torch.zeros((1, 8, 8, 1)))) == (False, 1)
