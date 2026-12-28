"""Channel, mask and mode behaviour of Image Stroke by Mask.

- Without a connected mask, the input image's alpha channel is used.
- RGBA input keeps an RGBA output whose alpha covers stroke + original mask.
- The output mask is the drawn stroke ring only.
- mode selects outside / center / inside strokes.
"""

import asyncio
import sys
import types

import torch

from _node_loader import load_node


def _install_comfy_stub():
    class _PortType:
        def __init__(self, name):
            self.name = name

        def Input(self, id, *args, **kwargs):
            return {"kind": "input", "type": self.name, "id": id, **kwargs}

        def Output(self, *args, **kwargs):
            return {"kind": "output", "type": self.name, **kwargs}

    io = types.SimpleNamespace(
        ComfyNode=object,
        Schema=lambda **kwargs: kwargs,
        NodeOutput=lambda *values, **kwargs: values,
    )
    for name, io_type in {
        "Image": "IMAGE",
        "Mask": "MASK",
        "Int": "INT",
        "String": "STRING",
        "Combo": "COMBO",
    }.items():
        setattr(io, name, _PortType(io_type))
    latest = types.ModuleType("comfy_api.latest")
    latest.io = io
    latest.ui = types.SimpleNamespace()
    latest.ComfyExtension = object
    package = types.ModuleType("comfy_api")
    package.latest = latest
    sys.modules["comfy_api"] = package
    sys.modules["comfy_api.latest"] = latest


_install_comfy_stub()

NODE = load_node(
    "stroke_by_mask_under_test",
    "nodes/image/image_stroke_by_mask.py",
).ImageStrokeByMask


def _run(**kwargs):
    return asyncio.run(NODE.execute(**kwargs))


def _rgba_image():
    image = torch.zeros(1, 16, 16, 4)
    image[0, :, :, :3] = 0.5
    image[0, 6:11, 6:11, 3] = 1.0
    return image


def _rgb_image():
    image = torch.full((1, 16, 16, 3), 0.5)
    return image


def _block_mask():
    mask = torch.zeros(1, 16, 16)
    mask[0, 6:11, 6:11] = 1.0
    return mask


def test_schema_mask_is_optional_and_position_combo():
    schema = NODE.define_schema()
    inputs = {item["id"]: item for item in schema["inputs"]}
    assert inputs["mask"].get("optional") is True
    assert inputs["mode"]["type"] == "COMBO"
    assert inputs["mode"]["default"] == "outside"
    assert inputs["mode"]["options"] == ["outside", "center", "inside"]
    ids = [item["id"] for item in schema["inputs"]]
    assert ids == ["image", "mask", "mode", "stroke_width", "stroke_color"]


def test_rgba_without_mask_uses_alpha():
    rgba = _rgba_image()
    alpha = rgba[..., 3].clone()

    out_from_alpha = _run(
        image=rgba.detach().clone(),
        stroke_width=2,
        stroke_color="1.0",
    )
    out_from_rgb_mask = _run(
        image=rgba[..., :3].clone(),
        mask=alpha,
        stroke_width=2,
        stroke_color="1.0",
    )

    assert out_from_alpha[0].shape[-1] == 4
    assert out_from_rgb_mask[0].shape[-1] == 3
    assert torch.allclose(out_from_alpha[0][..., :3], out_from_rgb_mask[0])
    assert torch.allclose(out_from_alpha[1], out_from_rgb_mask[1])


def test_rgb_without_mask_raises():
    image = _rgb_image()
    try:
        _run(image=image, stroke_width=2, stroke_color="1.0")
    except ValueError as exc:
        assert "alpha" in str(exc)
    else:
        raise AssertionError("expected ValueError for RGB image without mask")


def test_rgba_output_alpha_is_stroke_union_mask():
    image, mask = _run(
        image=_rgba_image(), stroke_width=2, stroke_color="1.0"
    )
    assert image.shape == (1, 16, 16, 4)
    assert float(image[0, 8, 8, 3]) == 1.0  # inside original mask
    assert float(image[0, 8, 4, 3]) == 1.0  # outer stroke ring
    assert float(image[0, 1, 8, 3]) == 0.0  # far background stays transparent
    assert abs(float(image[0, 8, 8, 0]) - 0.5) < 0.01  # original RGB inside mask
    assert float(image[0, 8, 4, 0]) == 1.0  # stroke color on ring


def test_output_mask_is_stroke_ring_only():
    _, mask = _run(image=_rgba_image(), stroke_width=2, stroke_color="1.0")
    assert float(mask[0, 8, 4]) == 1.0  # stroke ring
    assert float(mask[0, 8, 8]) == 0.0  # original mask is not in output mask


def test_outside_stroke_is_default():
    default_out = _run(image=_rgb_image(), mask=_block_mask(), stroke_width=2)
    explicit_out = _run(
        image=_rgb_image(),
        mask=_block_mask(),
        stroke_width=2,
        mode="outside",
    )
    assert all(torch.allclose(a, b) for a, b in zip(default_out, explicit_out))


def test_inside_stroke_stays_within_mask():
    image, mask = _run(
        image=_rgba_image(),
        stroke_width=1,
        stroke_color="1.0",
        mode="inside",
    )
    assert float(mask[0, 6, 8]) == 1.0  # inner edge is stroked
    assert float(mask[0, 5, 8]) == 0.0  # nothing outside
    assert float(mask[0, 8, 8]) == 0.0  # center untouched
    assert float(image[0, 8, 8, 3]) == 1.0
    assert float(image[0, 5, 8, 3]) == 0.0  # alpha not extended
    assert float(image[0, 6, 8, 0]) == 1.0  # stroke drawn over mask edge
    assert abs(float(image[0, 8, 8, 0]) - 0.5) < 0.01  # original content intact


def test_center_stroke_straddles_boundary():
    image, mask = _run(
        image=_rgba_image(),
        stroke_width=4,
        stroke_color="1.0",
        mode="center",
    )
    assert float(mask[0, 8, 4]) == 1.0  # 2px outside
    assert float(mask[0, 8, 6]) == 1.0  # 2px inside
    assert float(mask[0, 8, 8]) == 0.0  # center untouched
    assert float(image[0, 8, 4, 3]) == 1.0  # alpha extends with outer half
    assert float(image[0, 3, 8, 3]) == 0.0  # beyond outer half stays transparent


def test_hex_stroke_color_with_and_without_hash():
    for color in ("ff0000", "FF0000", "#ff0000", "f00", "#f00"):
        assert NODE.parse_color(color) == (255, 0, 0) == NODE.parse_color(
            color.strip().upper()
        )
    assert NODE.parse_color("#00ff00") == (0, 255, 0)
    assert NODE.parse_color("0000ff") == (0, 0, 255)
    # Non-hex inputs keep their previous meaning.
    assert NODE.parse_color("0.5") == (127, 127, 127)
    assert NODE.parse_color("red") == (255, 0, 0)
    assert NODE.parse_color("255, 0, 0") == (255, 0, 0)

    image, _ = _run(
        image=_rgba_image(),
        stroke_width=2,
        stroke_color="ff0000",
    )
    ring = image[0, 8, 4]
    assert torch.allclose(ring[:3], torch.tensor([1.0, 0.0, 0.0]))
    assert float(ring[3]) == 1.0
