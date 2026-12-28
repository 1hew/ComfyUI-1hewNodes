"""Bare HEX colours (e.g. `ff0000`, `f00`) work in every colour parser.

Pillow's `ImageColor.getrgb` only understands `#`-prefixed hex, so each
parser has to accept the optional `#` itself. Before this fix, bare
6-digit values silently fell back to white.
"""

import importlib

import pytest

from _node_loader import install_package, load_node


def _class_attr(relative_path, attr):
    package = "hex_color_test_" + relative_path.replace("/", "_").replace(".", "_")
    module = load_node(package, relative_path)
    return getattr(module, attr)


install_package("hex_color_utils_test", [])
_ALPHA_OPS = importlib.import_module("hex_color_utils_test.utils._alpha_ops")
_IMAGE_OPS = importlib.import_module("hex_color_utils_test.utils._image_ops")

FLOAT_PARSERS = {
    "ImageSolid": lambda value: _class_attr(
        "nodes/image/image_solid.py", "ImageSolid"
    ).parse_color(value),
    "MaskToImage": lambda value: _class_attr(
        "nodes/conversion/mask_to_image.py", "MaskToImage"
    ).parse_color(value),
    "ImageMaskBlend": lambda value: _class_attr(
        "nodes/image_blend/image_mask_blend.py", "ImageMaskBlend"
    )._parse_color_advanced(value),
    "ImageEdgeCropPad": lambda value: _class_attr(
        "nodes/image_crop/image_edge_crop_pad.py", "ImageEdgeCropPad"
    )._parse_pad_color(value, channels=3),
    "alpha_ops.parse_color": _ALPHA_OPS.parse_color,
    "image_ops.parse_spacing_color": _IMAGE_OPS.parse_spacing_color,
    "image_ops.parse_pad_color": _IMAGE_OPS.parse_pad_color,
    "ImagePadByBBoxMask": lambda value: _class_attr(
        "nodes/image_crop/image_pad_by_bbox_mask.py", "ImagePadByBBoxMask"
    )._parse_pad_color(value),
    "MultiImageOverlay": lambda value: _class_attr(
        "nodes/multi/multi_image_overlay.py", "MultiImageOverlay"
    )._parse_color_rgb(value),
}

INT_PARSERS = {
    "ImageStrokeByMask": lambda value: _class_attr(
        "nodes/image/image_stroke_by_mask.py", "ImageStrokeByMask"
    ).parse_color(value),
    "ImageRotateWithMask": lambda value: _class_attr(
        "nodes/image/image_rotate_with_mask.py", "ImageRotateWithMask"
    )._parse_color_advanced(value),
    "ImageCropSquare": lambda value: _class_attr(
        "nodes/image_crop/image_crop_square.py", "ImageCropSquare"
    )._parse_color(value),
    "ImageBatchGroup": lambda value: _class_attr(
        "nodes/batch/image_batch_group.py", "ImageBatchGroup"
    ).parse_color(value),
    "ImageResizeArea": lambda value: _class_attr(
        "nodes/image_resize/image_resize_area.py", "ImageResizeArea"
    ).parse_color(value),
    "ImagePlot": lambda value: _class_attr(
        "nodes/image/image_plot.py", "ImagePlot"
    )._parse_color(value),
    "ImageSmartStitch": lambda value: _class_attr(
        "nodes/image/image_smart_stitch.py", "ImageSmartStitch"
    )._parse_color(value, has_alpha=False),
    "image_ops.parse_color": _IMAGE_OPS.parse_color,
}


@pytest.mark.parametrize("name", sorted(FLOAT_PARSERS))
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ff0000", (1.0, 0.0, 0.0)),
        ("FF0000", (1.0, 0.0, 0.0)),
        ("#ff0000", (1.0, 0.0, 0.0)),
        ("f00", (1.0, 0.0, 0.0)),
        ("#f00", (1.0, 0.0, 0.0)),
        ("00ff00", (0.0, 1.0, 0.0)),
        ("0000ff", (0.0, 0.0, 1.0)),
    ],
)
def test_float_parsers_accept_bare_hex(name, value, expected):
    assert FLOAT_PARSERS[name](value) == pytest.approx(expected)


@pytest.mark.parametrize("name", sorted(INT_PARSERS))
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("ff0000", (255, 0, 0)),
        ("FF0000", (255, 0, 0)),
        ("#ff0000", (255, 0, 0)),
        ("f00", (255, 0, 0)),
        ("#f00", (255, 0, 0)),
        ("00ff00", (0, 255, 0)),
        ("0000ff", (0, 0, 255)),
    ],
)
def test_int_parsers_accept_bare_hex(name, value, expected):
    assert INT_PARSERS[name](value) == pytest.approx(expected)


def test_named_and_gray_colors_are_unchanged():
    for parser in FLOAT_PARSERS.values():
        assert parser("red") == pytest.approx((1.0, 0.0, 0.0))
    for name in ("ImageSolid", "MaskToImage", "ImageMaskBlend", "alpha_ops.parse_color"):
        assert FLOAT_PARSERS[name]("0.5") == pytest.approx((0.5, 0.5, 0.5))


def test_invalid_hex_still_falls_back_to_white():
    stroke = _class_attr(
        "nodes/image/image_stroke_by_mask.py", "ImageStrokeByMask"
    ).parse_color
    assert stroke("gggggg") == (255, 255, 255)
