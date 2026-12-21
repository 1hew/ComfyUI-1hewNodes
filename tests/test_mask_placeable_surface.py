"""Tests for the Mask Placeable Surface node."""

import json
import sys
import types

import numpy as np
import torch

from _placeable_surface_common import (
    H,
    SIZE,
    NODE,
    _near,
    _rect,
)


def test_schema_contract():
    schema = NODE.define_schema()
    assert schema["node_id"] == "1hew_MaskPlaceableSurface"
    assert schema["display_name"] == "Mask Placeable Surface"
    assert schema["category"] == "1hewNodes/mask"

    input_names = [item["id"] for item in schema["inputs"]]
    assert input_names == [
        "image",
        "moge_model",
        "wevisone_clip",
        "wevisone_prompts",
        "wevisone_alpha_threshold",
        "up_threshold",
        "min_area",
        "resolution_level",
        "use_cache",
    ]
    inputs_by_id = {item["id"]: item for item in schema["inputs"]}
    assert inputs_by_id["image"]["type"] == "IMAGE"
    assert inputs_by_id["moge_model"]["type"] == "MOGE_MODEL"
    assert inputs_by_id["moge_model"].get("optional") is not True
    assert inputs_by_id["wevisone_clip"]["type"] == "CLIP"
    assert inputs_by_id["wevisone_clip"].get("optional") is not True
    assert inputs_by_id["wevisone_prompts"]["type"] == "STRING"
    assert inputs_by_id["wevisone_prompts"].get("optional") is not True
    assert inputs_by_id["wevisone_prompts"]["default"] == H.DEFAULT_WEVISONE_PROMPTS
    assert inputs_by_id["wevisone_prompts"].get("multiline") is True
    assert inputs_by_id["wevisone_alpha_threshold"]["type"] == "FLOAT"
    assert inputs_by_id["wevisone_alpha_threshold"]["min"] == 0.05
    assert inputs_by_id["wevisone_alpha_threshold"]["max"] == 0.95
    assert inputs_by_id["wevisone_alpha_threshold"]["step"] == 0.01
    assert inputs_by_id["wevisone_alpha_threshold"]["default"] == H.DEFAULT_WEVISONE_ALPHA_THRESHOLD
    assert inputs_by_id["up_threshold"]["default"] == 0.72
    assert inputs_by_id["min_area"]["default"] == 1200
    assert inputs_by_id["resolution_level"]["default"] == 9
    assert inputs_by_id["use_cache"]["type"] == "BOOLEAN"
    assert inputs_by_id["use_cache"]["default"] is True
    assert not any(name.startswith("sam3_") for name in input_names)
    assert not any(name in inputs_by_id for name in ("surface_prompts", "object_prompts", "exclude_prompts"))

    output_types = [item["type"] for item in schema["outputs"]]
    assert output_types == ["MASK", "MASK", "IMAGE", "INT", "STRING"]
    wevisone_terms = H._parse_prompt_list(H.DEFAULT_WEVISONE_PROMPTS)
    assert wevisone_terms == [
        "floor",
        "rug",
        "tabletop",
        "desk surface",
        "shelf board",
        "seat cushion",
        "chair seat",
        "sofa seat",
        "bed",
        "countertop",
        "cabinet top",
        "oven top",
    ]


def test_empty_output_shapes():
    mask, regions, preview, count, regions_json = NODE._empty_output(32, 48)
    assert tuple(mask.shape) == (1, 32, 48)
    assert tuple(regions.shape) == (0, 32, 48)
    assert tuple(preview.shape) == (1, 32, 48, 3)
    assert count == 0
    assert regions_json == '{"regions": []}'


def test_validate_wevisone_clip_checks_decode_masks():
    good = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(decode_masks=lambda *a, **k: None))
    H._validate_wevisone_clip(good)
    for bad in (object(), types.SimpleNamespace(cond_stage_model=object()), None):
        try:
            H._validate_wevisone_clip(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("non-WeVisOne clip should be rejected")


def test_wevisone_query_joins_cleaned_categories():
    assert H._wevisone_query(" Tabletop，sofa seat\nfloor, TABLETOP ") == "Tabletop, sofa seat, floor"
    assert H._wevisone_query("") == ""
    assert H._wevisone_query(" , \n ") == ""


def test_wevisone_instances_from_output_pairs_nested_boxes_and_drops_bad_rows():
    size = SIZE
    alpha = np.zeros((3, size, size), dtype=np.float32)
    alpha[0, 20:70, 20:80] = 0.9  # 3000 px
    alpha[1, 0:4, 0:4] = 0.9  # 16 px < 300，丢弃
    alpha[2, :, :] = np.nan
    boxes = [[{"label": "tabletop"}, {"label": "floor"}, {"label": "bed"}]]
    instances = H._wevisone_instances_from_output((alpha, boxes, "[]", "<ref>tabletop</ref>"), (size, size))
    assert len(instances) == 1
    label, mask = instances[0]
    assert label == "tabletop" and mask.dtype == bool and _near(mask.sum(), 3000)

    # 阈值可调：0.95 会把 0.9 的 matte 判为背景。
    assert H._wevisone_instances_from_output((alpha, boxes, "[]", ""), (size, size), alpha_threshold=0.95) == []
    # 行数多于 boxes 时只取对齐部分；缺失/空 label 回退 object。
    fewer_boxes = [{"label": ""}]
    instances = H._wevisone_instances_from_output((alpha, fewer_boxes), (size, size), min_instance_area=10)
    assert len(instances) == 1 and instances[0][0] == "object"
    # 2D matte 自动升维。
    instances = H._wevisone_instances_from_output((alpha[0], fewer_boxes), (size, size), min_instance_area=10)
    assert len(instances) == 1 and instances[0][0] == "object"
    # 空 boxes / 非张量畸形输出的兜底
    assert H._wevisone_instances_from_output((alpha, [], "[]", ""), (size, size)) == []
    assert H._wevisone_instances_from_output((alpha, None, "[]", ""), (size, size)) == []
    assert H._wevisone_instances_from_output((None, boxes), (size, size)) == []
    assert H._wevisone_instances_from_output((), (size, size)) == []

    # 4D 多帧输出无法与单帧 boxes 对齐；0 行 mask 返回空。
    multi_frame = torch.stack([torch.from_numpy(alpha[0:1]), torch.from_numpy(alpha[0:1])])
    assert H._wevisone_instances_from_output((multi_frame, boxes), (size, size)) == []
    assert H._wevisone_instances_from_output((np.zeros((0, size, size), np.float32), []), (size, size)) == []

    # alpha == 阈值不算前景（严格大于）；posinf/neginf 先归一化为前景/背景。
    edge = np.zeros((1, size, size), dtype=np.float32)
    edge[0, 20:70, 20:80] = 0.5
    assert H._wevisone_instances_from_output((edge, [{"label": "floor"}]), (size, size)) == []
    edge[0, :, :] = np.nan
    edge[0, 20:70, 20:80] = np.inf
    edge[0, 0:5, 0:5] = -np.inf
    instances = H._wevisone_instances_from_output((edge, [{"label": "floor"}]), (size, size))
    assert len(instances) == 1 and _near(instances[0][1].sum(), 3000)

    # 预过滤门槛边界：16px 实例在 min_instance_area=16 时保留。
    instances = H._wevisone_instances_from_output(
        (alpha, boxes), (size, size), min_instance_area=16
    )
    assert [label for label, _ in instances] == ["tabletop", "floor"]

    # 顶层 dict / tuple / 垃圾项展平。
    assert H._flatten_wevisone_boxes({"label": "floor"}) == [{"label": "floor"}]
    assert H._flatten_wevisone_boxes(([{"label": "a"}], None, "junk", ({"label": "b"},))) == [
        {"label": "a"},
        {"label": "b"},
    ]

    # 核心节点返回的 NodeOutput 风格对象（只有 .args 与 __getitem__，没有 len）。
    class _NodeOutputLike:
        def __init__(self, *args):
            self.args = args

        def __getitem__(self, index):
            return self.args[index]

    wrapped = _NodeOutputLike(alpha, boxes, "[]", "")
    assert len(H._wevisone_instances_from_output(wrapped, (size, size))) == 1


def test_wevisone_instances_accepts_torch_and_single_frame_4d_masks():
    size = SIZE
    raw = np.zeros((size, size), dtype=np.float32)
    raw[20:70, 20:80] = 0.8
    tensor = torch.from_numpy(raw)[None, None]  # [1,1,H,W]
    instances = H._wevisone_instances_from_output((tensor, [{"label": "floor"}]), (size, size))
    assert len(instances) == 1 and instances[0][0] == "floor" and _near(instances[0][1].sum(), 3000)
    wrong_shape = torch.zeros((1, 1, 10, 10))
    assert H._wevisone_instances_from_output((wrong_shape, [{"label": "floor"}]), (size, size)) == []


def test_assemble_surfaces_uses_up_threshold_as_intersection_floor():
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask = _rect(20, 70, 20, 80)
    up[mask] = 0.65
    assert H._assemble_surfaces(up=up, valid=np.ones_like(mask), instances=[("floor", mask)]) == []
    relaxed = H._assemble_surfaces(
        up=up, valid=np.ones_like(mask), instances=[("floor", mask)], up_threshold=0.60
    )
    assert len(relaxed) == 1 and _near(relaxed[0]["area"], 3000)
    assert relaxed[0]["source"] == "direct" and relaxed[0]["label"] == "floor"


def test_execute_guards_invalid_image_and_missing_moge():
    out = NODE.execute(image=None)
    assert int(out[3]) == 0 and out[4] == '{"regions": []}'

    tiny = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    try:
        NODE.execute(image=tiny)
    except ValueError as error:
        assert "wevisone_clip" in str(error)
    else:
        raise AssertionError("missing wevisone_clip should raise ValueError")

    class _FakeWeVisOneClip:
        class _Model:
            def decode_masks(self, *args, **kwargs):
                raise AssertionError("should not be reached")

        cond_stage_model = _Model()

    fake_clip = _FakeWeVisOneClip()
    try:
        NODE.execute(image=tiny, wevisone_clip=fake_clip, moge_model=None)
    except ValueError as error:
        assert "MoGe" in str(error)
    else:
        raise AssertionError("missing moge_model should raise ValueError")

    try:
        NODE.execute(image=tiny, wevisone_clip=fake_clip, moge_model=object())
    except ValueError as error:
        assert "MoGe" in str(error)
    else:
        raise AssertionError("moge_model without infer should raise ValueError")

    try:
        NODE.execute(image=tiny, wevisone_clip=object(), moge_model=object())
    except ValueError as error:
        assert "wevisone_clip" in str(error)
    else:
        raise AssertionError("invalid wevisone_clip should raise ValueError")

    for empty_prompts in ("", " , \n "):
        try:
            NODE.execute(image=tiny, wevisone_clip=fake_clip, wevisone_prompts=empty_prompts)
        except ValueError as error:
            assert "wevisone_prompts" in str(error)
        else:
            raise AssertionError("empty wevisone_prompts should raise ValueError")


def test_run_wevisone_prompts_calls_core_node_and_parses_output():
    size = SIZE
    alpha = np.zeros((2, size, size), dtype=np.float32)
    alpha[0, 20:70, 20:80] = 0.9
    alpha[1, 70:120, 20:80] = 0.9
    calls = []

    class _FakeDetect:
        @staticmethod
        def execute(**kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                args=(
                    torch.from_numpy(alpha.copy()),
                    [[{"label": "tabletop"}, {"label": "floor"}]],
                    "[]",
                    "<ref>",
                )
            )

    class _NoCallDetect:
        @staticmethod
        def execute(**kwargs):
            raise AssertionError("detect should not be called")

    frame = torch.zeros((1, size, size, 3), dtype=torch.float32)
    clip = object()
    assert H._run_wevisone_prompts(None, clip, frame, "floor") == []
    assert H._run_wevisone_prompts(_NoCallDetect, clip, frame, "   ") == []
    assert H._run_wevisone_prompts(_NoCallDetect, clip, frame, "") == []
    instances = H._run_wevisone_prompts(_FakeDetect, clip, frame, "tabletop, floor", 0.5, min_instance_area=100)
    assert [label for label, _ in instances] == ["tabletop", "floor"]
    assert all(mask.dtype == bool and mask.shape == (size, size) for _, mask in instances)
    assert len(calls) == 1
    call = calls[0]
    assert call["clip"] is clip and call["image"] is frame
    assert call["task"] == "segmentation"
    assert call["query"] == "tabletop, floor"
    assert call["individual_masks"] is True


def test_pytorch_attention_context_switches_and_restores_detector_attention():
    def attention_xformers(*args, **kwargs):
        return None

    def attention_pytorch(*args, **kwargs):
        return None

    attention_module = types.ModuleType("comfy.ldm.modules.attention")
    attention_module.attention_xformers = attention_xformers
    attention_module.attention_pytorch = attention_pytorch
    detector_module = types.ModuleType("comfy.ldm.sam3.detector")
    detector_module.optimized_attention = attention_xformers
    model_management = types.ModuleType("comfy.model_management")
    enabled = {"value": True}
    model_management.xformers_enabled = lambda: enabled["value"]

    comfy_pkg = types.ModuleType("comfy")
    ldm_pkg = types.ModuleType("comfy.ldm")
    modules_pkg = types.ModuleType("comfy.ldm.modules")
    sam3_pkg = types.ModuleType("comfy.ldm.sam3")
    comfy_pkg.ldm = ldm_pkg
    comfy_pkg.model_management = model_management
    ldm_pkg.modules = modules_pkg
    ldm_pkg.sam3 = sam3_pkg
    modules_pkg.attention = attention_module
    sam3_pkg.detector = detector_module

    names = {
        "comfy": comfy_pkg,
        "comfy.ldm": ldm_pkg,
        "comfy.ldm.modules": modules_pkg,
        "comfy.ldm.modules.attention": attention_module,
        "comfy.ldm.sam3": sam3_pkg,
        "comfy.ldm.sam3.detector": detector_module,
        "comfy.model_management": model_management,
    }
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules.update(names)
    try:
        with H._pytorch_attention_for_xformers():
            assert detector_module.optimized_attention is attention_pytorch
        assert detector_module.optimized_attention is attention_xformers

        try:
            with H._pytorch_attention_for_xformers():
                assert detector_module.optimized_attention is attention_pytorch
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert detector_module.optimized_attention is attention_xformers

        enabled["value"] = False
        with H._pytorch_attention_for_xformers():
            assert detector_module.optimized_attention is attention_xformers
        assert detector_module.optimized_attention is attention_xformers
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def test_execute_batch_with_fake_backends():
    size = SIZE

    class _FakeMoGe:
        def __init__(self):
            self.shapes = []

        def infer(self, bchw, **kwargs):
            self.shapes.append(tuple(bchw.shape))
            batch, _, height, width = bchw.shape
            normal = torch.zeros((batch, height, width, 3), dtype=torch.float32)
            normal[..., 1] = -0.9
            return {
                "normal": normal,
                "mask": torch.ones((batch, height, width), dtype=torch.float32),
            }

    alpha = np.zeros((1, size, size), dtype=np.float32)
    alpha[0, 20:70, 20:80] = 0.9
    calls = []

    class _FakeWeVisOneDetect:
        @staticmethod
        def execute(**kwargs):
            calls.append(kwargs)
            return types.SimpleNamespace(
                args=(
                    torch.from_numpy(alpha.copy()),
                    [[{"label": "tabletop"}]],
                    "[]",
                    "<ref>tabletop</ref>",
                )
            )

    fake_clip = types.SimpleNamespace(
        cond_stage_model=types.SimpleNamespace(decode_masks=lambda *args, **kwargs: None)
    )
    fake_module = types.ModuleType("comfy_extras.nodes_wevisone")
    fake_module.WeVisOneDetect = _FakeWeVisOneDetect
    saved = {
        name: sys.modules.get(name)
        for name in ("comfy_extras", "comfy_extras.nodes_wevisone")
    }
    sys.modules.setdefault("comfy_extras", types.ModuleType("comfy_extras"))
    sys.modules["comfy_extras.nodes_wevisone"] = fake_module
    moge = _FakeMoGe()
    try:
        image = torch.rand((2, size, size, 3), dtype=torch.float32)
        out = NODE.execute(
            image=image,
            moge_model=moge,
            wevisone_clip=fake_clip,
            wevisone_prompts="tabletop, floor",
            up_threshold=0.72,
            min_area=500,
            use_cache=False,
        )
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    assert moge.shapes == [(2, 3, size, size)]
    assert len(calls) == 2
    for call in calls:
        assert call["clip"] is fake_clip
        assert call["task"] == "segmentation"
        assert call["query"] == "tabletop, floor"
        assert call["individual_masks"] is True
        assert tuple(call["image"].shape) == (1, size, size, 3)

    mask, region_mask, preview, count, regions_json = out[:5]
    assert tuple(mask.shape) == (2, size, size)
    assert tuple(region_mask.shape) == (2, size, size)
    assert tuple(preview.shape) == (2, size, size, 3)
    assert int(count) == 2
    assert int(mask.sum()) > 0
    records = json.loads(regions_json)["regions"]
    assert [record["id"] for record in records] == [1, 2]
    assert [record["image"] for record in records] == [0, 1]
    assert [record["source"] for record in records] == ["direct", "direct"]
    assert [record["label"] for record in records] == ["tabletop", "tabletop"]


def test_execute_use_cache_reuses_and_invalidates(monkeypatch, tmp_path):
    monkeypatch.setenv("HEW_PLACEABLE_SURFACE_CACHE_DIR", str(tmp_path / "surface_cache"))
    size = SIZE

    class _FakeMoGe:
        version = "v2"

        def __init__(self):
            self.shapes = []

        def infer(self, bchw, **kwargs):
            self.shapes.append(tuple(bchw.shape))
            batch, _, height, width = bchw.shape
            normal = torch.zeros((batch, height, width, 3), dtype=torch.float32)
            normal[..., 1] = -0.9
            return {
                "normal": normal,
                "mask": torch.ones((batch, height, width), dtype=torch.float32),
            }

    alpha = np.zeros((1, size, size), dtype=np.float32)
    alpha[0, 20:70, 20:80] = 0.9

    class _FakeWeVisOneDetect:
        calls = 0

        @staticmethod
        def execute(**kwargs):
            _FakeWeVisOneDetect.calls += 1
            return types.SimpleNamespace(
                args=(
                    torch.from_numpy(alpha.copy()),
                    [[{"label": "tabletop"}]],
                    "[]",
                    "<ref>tabletop</ref>",
                )
            )

    class _Model:
        def decode_masks(self, *args, **kwargs):
            return None

    class _FakeClip:
        cond_stage_model = _Model()

    class _OtherClip:
        cond_stage_model = _Model()

    fake_module = types.ModuleType("comfy_extras.nodes_wevisone")
    fake_module.WeVisOneDetect = _FakeWeVisOneDetect
    saved = {
        name: sys.modules.get(name)
        for name in ("comfy_extras", "comfy_extras.nodes_wevisone")
    }
    sys.modules.setdefault("comfy_extras", types.ModuleType("comfy_extras"))
    sys.modules["comfy_extras.nodes_wevisone"] = fake_module
    moge = _FakeMoGe()
    clip = _FakeClip()
    try:
        image = torch.rand((1, size, size, 3), dtype=torch.float32)
        kwargs = dict(
            moge_model=moge,
            wevisone_clip=clip,
            wevisone_prompts="tabletop, floor",
            up_threshold=0.72,
            min_area=500,
        )
        first = NODE.execute(image=image, **kwargs)
        second = NODE.execute(image=image.clone(), **kwargs)
        assert moge.shapes == [(1, 3, size, size)]
        assert _FakeWeVisOneDetect.calls == 1
        assert first[4] == second[4] and int(first[3]) == int(second[3]) == 1
        assert torch.equal(first[0], second[0]) and torch.equal(first[2], second[2])

        # 词表变化 → miss
        NODE.execute(image=image, **{**kwargs, "wevisone_prompts": "tabletop"})
        assert len(moge.shapes) == 2 and _FakeWeVisOneDetect.calls == 2
        # 阈值变化 → miss
        NODE.execute(image=image, **{**kwargs, "up_threshold": 0.80})
        assert len(moge.shapes) == 3 and _FakeWeVisOneDetect.calls == 3
        # 模型变化 → miss（clip 类型不同；MoGe 版本不同）
        NODE.execute(image=image, **{**kwargs, "wevisone_clip": _OtherClip()})
        assert len(moge.shapes) == 4 and _FakeWeVisOneDetect.calls == 4
        other_moge = _FakeMoGe()
        other_moge.version = "v3"
        NODE.execute(image=image, **{**kwargs, "moge_model": other_moge})
        assert len(moge.shapes) == 4 and len(other_moge.shapes) == 1
        assert _FakeWeVisOneDetect.calls == 5
        # 关闭缓存 → 始终重算
        NODE.execute(image=image, **{**kwargs, "use_cache": False})
        NODE.execute(image=image, **{**kwargs, "use_cache": False})
        assert len(moge.shapes) == 6 and _FakeWeVisOneDetect.calls == 7

        # 批量里只有一帧命中时，只对该帧未命中的子集跑 MoGe/WeVisOne，并保持顺序与 id。
        image2 = torch.rand((1, size, size, 3), dtype=torch.float32)
        batch_out = NODE.execute(image=torch.cat([image, image2], dim=0), **kwargs)
        assert moge.shapes[-1] == (1, 3, size, size)
        assert _FakeWeVisOneDetect.calls == 8
        assert int(batch_out[3]) == 2
        records = json.loads(batch_out[4])["regions"]
        assert [record["image"] for record in records] == [0, 1]
        assert [record["id"] for record in records] == [1, 2]
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
