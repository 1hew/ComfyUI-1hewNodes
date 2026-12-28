"""Dynamic multi-input image/mask/string nodes: list inputs, batching, empty safety."""

import asyncio
import sys
import types

import torch

from _comfy_stub import install

install()

from _node_loader import load_node

MULTI_IMAGE_BATCH = load_node(
    "multi_image_batch_list_under_test", "nodes/multi/multi_image_batch.py"
).MultiImageBatch
MULTI_MASK_BATCH = load_node(
    "multi_mask_batch_list_under_test", "nodes/multi/multi_mask_batch.py"
).MultiMaskBatch
MASK_MATH = load_node(
    "multi_mask_math_list_under_test", "nodes/multi/multi_mask_math_ops.py"
).MultiMaskMathOps
IMAGE_STITCH = load_node(
    "multi_image_stitch_list_under_test", "nodes/multi/multi_image_stitch.py"
).MultiImageStitch
OVERLAY = load_node(
    "multi_image_overlay_list_under_test", "nodes/multi/multi_image_overlay.py"
).MultiImageOverlay
SMART = load_node(
    "image_smart_stitch_list_under_test", "nodes/image/image_smart_stitch.py"
).ImageSmartStitch
MAIN_STITCH = load_node(
    "image_main_stitch_list_under_test", "nodes/image/image_main_stitch.py"
).ImageMainStitch
EDIT_STITCH = load_node(
    "image_edit_stitch_list_under_test", "nodes/image/image_edit_stitch.py"
).ImageEditStitch
STRING_JOIN = load_node(
    "multi_string_join_list_under_test", "nodes/multi/multi_string_join.py"
).MultiStringJoin
ANY_SWITCH = load_node(
    "any_switch_select_list_under_test", "nodes/logic/any_switch_select.py"
).AnySwitchSelect


def _img(color, batch=1, h=4, w=4, channels=3):
    tensor = torch.zeros((batch, h, w, channels), dtype=torch.float32)
    tensor[..., :3] = torch.tensor(color, dtype=torch.float32)
    if channels == 4:
        tensor[..., 3] = 1.0
    return tensor


def _mask(value=1.0, batch=1, h=4, w=4):
    return torch.full((batch, h, w), float(value), dtype=torch.float32)


def test_dynamic_nodes_declare_list_input():
    for node in (
        MULTI_IMAGE_BATCH,
        MULTI_MASK_BATCH,
        MASK_MATH,
        IMAGE_STITCH,
        OVERLAY,
        SMART,
        MAIN_STITCH,
        EDIT_STITCH,
        STRING_JOIN,
        ANY_SWITCH,
    ):
        schema = node.define_schema()
        assert schema["is_input_list"] is True, node

    for node in (
        MULTI_IMAGE_BATCH,
        MULTI_MASK_BATCH,
        MASK_MATH,
        IMAGE_STITCH,
        OVERLAY,
        SMART,
        MAIN_STITCH,
        STRING_JOIN,
    ):
        assert node.define_schema().get("accept_all_inputs") is True, node

    any_outputs = ANY_SWITCH.define_schema()["outputs"]
    assert [out["is_output_list"] for out in any_outputs] == [True, True]


# --------------------------------------------------------------- multi batch


def test_multi_image_batch_merges_lists_and_is_empty_safe():
    a = _img((0.2, 0.2, 0.2), h=4, w=4)
    b = _img((0.4, 0.4, 0.4), h=4, w=2)
    c = _img((0.6, 0.6, 0.6), h=4, w=4)

    out = asyncio.run(
        MULTI_IMAGE_BATCH.execute(
            fit=["pad"], pad_color=["1.0"], image_1=[a, b], image_2=[c]
        )
    )[0]

    assert out.shape == (3, 4, 4, 3)
    assert float(out[0].mean()) == pytest_approx(0.2)
    assert float(out[2].mean()) == pytest_approx(0.6)
    assert float(out[1, 0, 0, 0]) == pytest_approx(1.0)

    empty = asyncio.run(
        MULTI_IMAGE_BATCH.execute(fit=["pad"], pad_color=["1.0"], image_1=[], image_2=[])
    )[0]
    assert empty.shape == (0, 64, 64, 3)


def pytest_approx(value):
    import pytest

    return pytest.approx(value)


def test_multi_mask_batch_merges_lists_and_is_empty_safe():
    a = _mask(1.0, h=4, w=4)
    b = _mask(0.5, h=4, w=2)
    c = _mask(0.0, h=4, w=4)

    out = asyncio.run(
        MULTI_MASK_BATCH.execute(
            fit=["pad"], pad_color=[0.0], mask_1=[a, b], mask_2=[c]
        )
    )[0]

    assert out.shape == (3, 4, 4)
    assert float(out[0].mean()) == pytest_approx(1.0)
    assert float(out[2].mean()) == pytest_approx(0.0)

    empty = asyncio.run(
        MULTI_MASK_BATCH.execute(fit=["pad"], pad_color=[0.0], mask_1=[], mask_2=[])
    )[0]
    assert empty.shape == (0, 64, 64)


# ----------------------------------------------------------- mask math ops


def test_mask_math_ops_batches_lists_and_broadcasts():
    ones = _mask(1.0)
    zeros = _mask(0.0)

    out = asyncio.run(
        MASK_MATH.execute(
            mask_1=[ones, zeros],
            mask_2=[torch.ones(4, 4)],
            operation=["and"],
        )
    )[0]

    assert out.shape == (2, 4, 4)
    assert float(out[0].mean()) == pytest_approx(1.0)
    assert float(out[1].mean()) == pytest_approx(0.0)

    out = asyncio.run(
        MASK_MATH.execute(
            mask_1=[ones],
            mask_2=[zeros, ones],
            operation=["or"],
        )
    )[0]
    assert out.shape == (2, 4, 4)
    assert float(out[0].mean()) == pytest_approx(1.0)
    assert float(out[1].mean()) == pytest_approx(1.0)


def test_mask_math_ops_keeps_batch_semantics_and_empty_safety():
    out = asyncio.run(
        MASK_MATH.execute(
            mask_1=torch.stack([_mask(1.0)[0], _mask(0.0)[0]]),
            mask_2=torch.ones(4, 4),
            operation=["xor"],
        )
    )[0]
    assert out.shape == (2, 4, 4)
    assert float(out.max()) == pytest_approx(1.0)

    empty = asyncio.run(
        MASK_MATH.execute(mask_1=[], mask_2=[], operation=["or"])
    )[0]
    assert empty.shape == (0, 64, 64)


# ---------------------------------------------------------------- stitch/overlay


def test_multi_image_stitch_merges_list_ports_into_batch():
    red = _img((1.0, 0.0, 0.0), h=4, w=4)
    green = _img((0.0, 1.0, 0.0), h=4, w=4)
    blue = _img((0.0, 0.0, 1.0), h=4, w=4)

    out = asyncio.run(
        IMAGE_STITCH.execute(
            direction=["right"],
            match_image_size=[True],
            spacing_width=[0],
            spacing_color=["1.0"],
            pad_color=["1.0"],
            image_1=[red, green],
            image_2=[blue],
        )
    )[0]

    assert out.shape == (2, 4, 8, 3)
    assert out[0, 0, 0, 0].item() == pytest_approx(1.0)
    assert out[0, 0, 4, 2].item() == pytest_approx(1.0)
    assert out[1, 0, 0, 1].item() == pytest_approx(1.0)
    assert out[1, 0, 4, 2].item() == pytest_approx(1.0)

    empty = asyncio.run(
        IMAGE_STITCH.execute(
            direction=["right"],
            match_image_size=[True],
            spacing_width=[0],
            spacing_color=["1.0"],
            pad_color=["1.0"],
            image_1=[],
            image_2=[],
        )
    )[0]
    assert empty.shape == (0, 64, 64, 3)


def test_multi_image_overlay_parallel_and_stack_with_lists():
    red = _img((1.0, 0.0, 0.0))
    green = _img((0.0, 1.0, 0.0))
    blue = _img((0.0, 0.0, 1.0))

    parallel = asyncio.run(
        OVERLAY.execute(
            fit_mode=["center"],
            color=["1.0"],
            batch_mode=["parallel"],
            image_1=[red, green],
            image_2=[blue],
        )
    )[0]
    assert parallel.shape == (2, 4, 4, 3)
    assert parallel[0, 0, 0, 0].item() == pytest_approx(1.0)
    assert parallel[1, 0, 0, 1].item() == pytest_approx(1.0)

    stacked = asyncio.run(
        OVERLAY.execute(
            fit_mode=["center"],
            color=["1.0"],
            batch_mode=["stack"],
            image_1=[red, green],
            image_2=[blue],
        )
    )[0]
    assert stacked.shape == (1, 4, 4, 3)
    # image_1 is the top layer, so the first red frame wins.
    assert stacked[0, 0, 0, 0].item() == pytest_approx(1.0)


# --------------------------------------------------------------- image stitch family


def test_image_smart_stitch_collects_list_frames():
    red = _img((1.0, 0.0, 0.0), h=4, w=4)
    green = _img((0.0, 1.0, 0.0), h=4, w=4)

    out = asyncio.run(
        SMART.execute(
            image_1=[red, green],
            aspect_ratio=["2:1"],
            align=["center"],
            spacing=["0"],
            background_color=["1.0"],
            reorder=[False],
        )
    )[0]

    assert out.shape == (1, 4, 8, 3)
    assert out[0, 0, 0, 0].item() == pytest_approx(1.0)
    assert out[0, 0, 4, 1].item() == pytest_approx(1.0)

    empty = asyncio.run(
        SMART.execute(
            image_1=[],
            aspect_ratio=["1:1"],
            align=["center"],
            spacing=["0"],
            background_color=["1.0"],
            reorder=[False],
        )
    )[0]
    assert empty.shape == (1, 64, 64, 3)


def test_image_main_stitch_batches_lists_and_empty_primary():
    red = _img((1.0, 0.0, 0.0))
    green = _img((0.0, 1.0, 0.0))
    blue = _img((0.0, 0.0, 1.0))

    image, mask = asyncio.run(
        MAIN_STITCH.execute(
            image_1=[red, green],
            direction=["right"],
            match_image_size=[True],
            spacing_width=[0],
            spacing_color=["1.0"],
            pad_color=["1.0"],
            image_2=[blue],
        )
    )
    assert image.shape == (2, 4, 8, 3)
    assert mask.shape == (2, 4, 8)
    assert image[0, 0, 0, 0].item() == pytest_approx(1.0)
    assert image[1, 0, 0, 1].item() == pytest_approx(1.0)

    empty_image, empty_mask = asyncio.run(
        MAIN_STITCH.execute(
            image_1=[],
            direction=["right"],
            match_image_size=[True],
            spacing_width=[0],
            spacing_color=["1.0"],
            pad_color=["1.0"],
        )
    )
    assert empty_image.shape == (0, 64, 64, 3)
    assert empty_mask.shape == (0, 64, 64)


def test_image_edit_stitch_batches_lists_and_handles_wrapped_widgets():
    red = _img((1.0, 0.0, 0.0))
    green = _img((0.0, 1.0, 0.0))
    blue = _img((0.0, 0.0, 1.0))
    mask = [_mask(1.0), _mask(1.0)]

    image, combined_mask, split_mask = asyncio.run(
        EDIT_STITCH.execute(
            reference_image=[red, green],
            edit_image=[blue],
            edit_image_position=["right"],
            match_edit_size=[True],
            spacing=[0],
            spacing_color=["1.0"],
            pad_color=["1.0"],
            edit_mask=[mask],
        )
    )
    assert image.shape == (2, 4, 8, 3)
    assert combined_mask.shape == (2, 4, 8)
    assert split_mask.shape == (2, 4, 8)

    default_image, default_mask, _ = asyncio.run(
        EDIT_STITCH.execute(
            reference_image=[],
            edit_image=[],
            edit_image_position=["right"],
            match_edit_size=[False],
            spacing=[0],
            spacing_color=["1.0"],
            pad_color=["1.0"],
        )
    )
    assert default_image.shape == (1, 512, 512, 3)
    assert default_mask.shape == (1, 512, 512)


def test_image_edit_stitch_validation_and_fingerprint_accept_wrapped_inputs():
    assert EDIT_STITCH.validate_inputs(
        edit_image_position=["right"], spacing=[0]
    ) is True
    assert EDIT_STITCH.validate_inputs(
        edit_image_position=["sideways"], spacing=[0]
    ) == "invalid edit_image_position"
    assert EDIT_STITCH.validate_inputs(
        edit_image_position=["right"], spacing=[-1]
    ) == "invalid spacing"

    fp = EDIT_STITCH.fingerprint_inputs(
        reference_image=[_img((1.0, 0.0, 0.0)), _img((0.0, 1.0, 0.0))],
        edit_image=[_img((0.0, 0.0, 1.0))],
        edit_image_position=["left"],
        match_edit_size=[True],
        spacing=[4],
        spacing_color=["1.0"],
        pad_color=["1.0"],
    )
    assert fp == "rb=2|eb=1|pos=left|match=True|sp=4|sc=1.0|pc=1.0"


# ---------------------------------------------------------------- strings


def test_multi_string_join_flattens_list_inputs_and_unwraps_widgets():
    out = asyncio.run(
        STRING_JOIN.execute(
            filter_empty_line=[False],
            filter_comment=[False],
            separator=["|"],
            input=["X"],
            string_1=["{input}"],
            string_2=[["a", "b"], "c"],
        )
    )[0]
    assert out == "X|a|b|c"

    empty = asyncio.run(
        STRING_JOIN.execute(
            filter_empty_line=[True],
            filter_comment=[True],
            separator=["|"],
            input=[""],
            string_1=[""],
            string_2=[[]],
        )
    )[0]
    assert empty == ""


# ---------------------------------------------------------------- any switch


def test_any_switch_select_list_passthrough_and_empty_safety():
    out = asyncio.run(ANY_SWITCH.execute(select=[2], input_1=["a"], input_2=["x", "y"]))
    assert out == (["x", "y"], [2, 2])

    missing = asyncio.run(ANY_SWITCH.execute(select=["3"], input_1=["a"]))
    assert missing == ([None], [3])

    empty = asyncio.run(ANY_SWITCH.execute(select=["1"], input_1=[]))
    assert empty == ([], [])

    assert ANY_SWITCH.check_lazy_status(select=["1"], input_1=(None,)) == ["input_1"]
    assert ANY_SWITCH.check_lazy_status(select=["1"], input_1=["resolved"]) == []
    assert ANY_SWITCH.check_lazy_status(select=["1"], input_1=[]) == []


# ------------------------------------------------------- text encode qwen


def _load_qwen_module():
    # Other test modules install minimal stubs during collection; restore the
    # full one right before loading this node.
    install()
    comfy_pkg = sys.modules.get("comfy") or types.ModuleType("comfy")
    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.common_upscale = lambda samples, width, height, method, crop: samples
    comfy_pkg.utils = comfy_utils
    sys.modules["comfy"] = comfy_pkg
    sys.modules["comfy.utils"] = comfy_utils
    helpers = types.ModuleType("node_helpers")
    helpers.conditioning_set_values = lambda conditioning, values, append=False: {
        "conditioning": conditioning,
        "values": values,
    }
    sys.modules["node_helpers"] = helpers
    return load_node(
        "qwen_image_edit_list_under_test",
        "nodes/condition/text_encode_qwen_image_edit.py",
    ).TextEncodeQwenImageEdit


def test_text_encode_qwen_flattens_lists_and_unwraps_non_media_links():
    node = _load_qwen_module()
    schema = node.define_schema()
    assert schema["is_input_list"] is True
    assert schema["accept_all_inputs"] is True

    tokens = {}
    encoded = []

    class _Clip:
        def tokenize(self, text, images=None, llama_template=None):
            tokens["text"] = text
            tokens["images"] = list(images)
            return "tokens"

        def encode_from_tokens_scheduled(self, value):
            encoded.append(value)
            return ["cond"]

    class _Vae:
        def encode(self, image):
            tokens.setdefault("vae", []).append(tuple(image.shape))
            return "latent"

    image_a = _img((1.0, 0.0, 0.0), h=64, w=64)
    image_b = _img((0.0, 1.0, 0.0), h=64, w=64)

    conditioning = asyncio.run(
        node.execute(
            clip=[_Clip()],
            vae=[_Vae()],
            prompt=["draw"],
            reference_skip_prep=["all"],
            vision_embed=["stretch"],
            reference_sq_area=["1024"],
            image_1=[image_a, image_b],
            image_2=[[]],
        )
    )[0]

    assert tokens["text"] == "Picture 1: <|vision_start|><|image_pad|><|vision_end|>Picture 2: <|vision_start|><|image_pad|><|vision_end|>draw"
    assert len(tokens["images"]) == 2
    assert len(tokens["vae"]) == 2
    assert tokens["vae"][0] == (1, 64, 64, 3)
    assert encoded == ["tokens"]
    assert conditioning["conditioning"] == ["cond"]
    assert len(conditioning["values"]["reference_latents"]) == 2
