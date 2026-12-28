"""Regression tests for Multi Video Stitch frame/audio/batch logic."""

import asyncio
import sys
import types

import torch

from _comfy_stub import install
from _node_loader import load_node

install()


def _load_node():
    try:
        from comfy_api.latest import io  # noqa: F401
    except Exception:
        io = types.SimpleNamespace(
            ComfyNode=object,
            Schema=lambda **kwargs: kwargs,
            NodeOutput=lambda *values, **kwargs: values,
        )
        latest = types.ModuleType("comfy_api.latest")
        latest.io = io
        latest.ui = types.SimpleNamespace()
        latest.ComfyExtension = object
        package = types.ModuleType("comfy_api")
        package.latest = latest
        sys.modules["comfy_api"] = package
        sys.modules["comfy_api.latest"] = latest
    return load_node(
        "multi_video_stitch_under_test",
        "nodes/multi/multi_video_stitch.py",
    )


MVS = _load_node().MultiVideoStitch


class _FakeVideo:
    def __init__(self, width, height):
        self._width = width
        self._height = height

    def get_dimensions(self):
        return self._width, self._height


class _Clip:
    """Video stand-in whose first-frame pixel value identifies the clip."""

    def __init__(self, value, *, frames=2, frame_rate=8.0, width=4, height=4):
        self._images = torch.full(
            (frames, height, width, 3), value, dtype=torch.float32
        )
        self._frame_rate = frame_rate
        self._width = width
        self._height = height

    def get_components(self):
        return types.SimpleNamespace(
            images=self._images,
            audio=None,
            frame_rate=self._frame_rate,
        )

    def get_dimensions(self):
        return self._width, self._height


def _schema_value(schema, name):
    if isinstance(schema, dict):
        return schema.get(name)
    return getattr(schema, name, None)


def _output_args(output):
    if isinstance(output, tuple):
        return output
    result = getattr(output, "result", None)
    if result is not None:
        return result
    args = getattr(output, "args", None)
    return output if args is None else args


def _patch_encoder(monkeypatch):
    encoded = []

    def fake_encode(cls, images, audio, fps):
        item = {"images": images.clone(), "audio": audio, "fps": fps}
        encoded.append(item)
        return item

    monkeypatch.setattr(MVS, "_encode_video", classmethod(fake_encode))
    return encoded


def test_collect_ordered_videos_ignores_non_suffixed_inputs():
    first, second = object(), object()
    kwargs = {
        "video_2": second,
        "get_video_size": object(),
        "video_1": first,
        "video_x": object(),
    }
    ordered = MVS._collect_ordered_videos(kwargs)
    assert [index for index, _ in ordered] == [1, 2]
    assert ordered[0][1] is first
    assert ordered[1][1] is second


def test_collect_ordered_videos_skips_unconnected():
    ordered = MVS._collect_ordered_videos({"video_1": None, "video_2": object()})
    assert [index for index, _ in ordered] == [2]


def test_resolve_target_fps_by_video_reference():
    decoded = [{"index": 1, "frame_rate": 30.0}, {"index": 2, "frame_rate": 24.0}]
    assert MVS._resolve_target_fps("video_1", decoded) == 30.0
    assert MVS._resolve_target_fps("video_2", decoded) == 24.0
    assert MVS._resolve_target_fps("video2", decoded) == 24.0
    assert MVS._resolve_target_fps("v2", decoded) == 24.0
    assert MVS._resolve_target_fps("V_2", decoded) == 24.0
    assert MVS._resolve_target_fps("video 2", decoded) == 24.0
    assert MVS._resolve_target_fps("video_3", decoded) == 30.0
    assert (
        MVS._resolve_target_fps(
            "video_2",
            [{"index": 1, "frame_rate": 30.0}, {"index": 2, "frame_rate": 0.0}],
        )
        == 30.0
    )


def test_resolve_target_fps_by_number():
    decoded = [{"index": 1, "frame_rate": 30.0}, {"index": 2, "frame_rate": 24.0}]
    assert MVS._resolve_target_fps("29.5", decoded) == 29.5
    assert MVS._resolve_target_fps("8", decoded) == 8.0
    assert MVS._resolve_target_fps("24", decoded) == 24.0


def test_resolve_target_fps_auto_alias_and_fallback():
    decoded = [{"index": 1, "frame_rate": 30.0}, {"index": 2, "frame_rate": 24.0}]
    assert MVS._resolve_target_fps("auto", decoded) == 30.0
    assert MVS._resolve_target_fps("", decoded) == 30.0
    assert MVS._resolve_target_fps("0", decoded) == 30.0
    assert MVS._resolve_target_fps("abc", decoded) == 30.0
    assert MVS._resolve_target_fps("auto", [{"index": 1, "frame_rate": 0.0}]) == 8.0


def test_resolve_target_size_prefers_reference_video():
    decoded = [{"images": torch.zeros(2, 10, 20, 3)}]
    assert MVS._resolve_target_size(None, decoded) == (10, 20)
    assert MVS._resolve_target_size(_FakeVideo(64, 48), decoded) == (48, 64)


def test_fit_frames_pad_uses_target_size_and_color():
    frames = torch.rand(3, 10, 20, 3)
    out = MVS._fit_frames(frames, 20, 20, "pad", (1.0, 0.0, 0.0), 3)
    assert tuple(out.shape) == (3, 20, 20, 3)
    assert torch.allclose(out[:, 0, 0, :], torch.tensor([1.0, 0.0, 0.0]).expand(3, 3))


def test_fit_frames_stretch_and_crop():
    frames = torch.rand(2, 8, 12, 3)
    assert tuple(MVS._fit_frames(frames, 16, 16, "stretch", (1.0, 1.0, 1.0), 3).shape) == (2, 16, 16, 3)
    assert tuple(MVS._fit_frames(frames, 16, 16, "crop", (1.0, 1.0, 1.0), 3).shape) == (2, 16, 16, 3)


def test_fit_frames_promotes_to_rgba():
    frames = torch.rand(2, 4, 4, 3)
    out = MVS._fit_frames(frames, 4, 4, "pad", (1.0, 1.0, 1.0), 4)
    assert tuple(out.shape) == (2, 4, 4, 4)
    assert torch.allclose(out[..., 3], torch.ones(2, 4, 4))


def test_resample_frames_keeps_duration():
    frames = torch.arange(30, dtype=torch.float32).view(30, 1, 1, 1)
    assert tuple(MVS._resample_frames(frames, 30.0, 15.0).shape) == (15, 1, 1, 1)
    assert tuple(MVS._resample_frames(frames, 30.0, 30.0).shape) == (30, 1, 1, 1)
    assert tuple(MVS._resample_frames(frames, 0.0, 24.0).shape) == (30, 1, 1, 1)


def test_concat_audio_pads_silence_for_missing_tracks():
    audio = {"waveform": torch.ones(1, 2, 100), "sample_rate": 100}
    merged = MVS._concat_audio([audio, None], [1.0, 2.0])
    assert merged is not None
    assert merged["sample_rate"] == 100
    assert tuple(merged["waveform"].shape) == (1, 2, 300)
    assert torch.allclose(merged["waveform"][0, :, :100], torch.ones(2, 100))
    assert torch.allclose(merged["waveform"][0, :, 100:], torch.zeros(2, 200))


def test_concat_audio_returns_none_without_any_track():
    assert MVS._concat_audio([None, None], [1.0, 1.0]) is None


def test_schema_receives_and_emits_video_lists():
    schema = MVS.define_schema()
    assert _schema_value(schema, "is_input_list") is True
    assert _schema_value(schema, "accept_all_inputs") is True
    outputs = _schema_value(schema, "outputs")
    assert len(outputs) == 1
    assert _schema_value(outputs[0], "display_name") == "video"
    assert _schema_value(outputs[0], "is_output_list") is True


def test_normalize_video_items_flattens_lists_and_drops_empty():
    first, second, third = object(), object(), object()
    assert MVS._normalize_video_items(None) == []
    assert MVS._normalize_video_items((None,)) == []
    assert MVS._normalize_video_items([]) == []
    assert MVS._normalize_video_items(first) == [first]
    assert MVS._normalize_video_items([first, second]) == [first, second]
    assert MVS._normalize_video_items(
        [first, (None, [second, None]), third]
    ) == [first, second, third]


def test_broadcast_items_matches_image_batch_semantics():
    first, second = object(), object()
    assert MVS._broadcast_items([], 3) == []
    assert MVS._broadcast_items([first], 3) == [first, first, first]
    assert MVS._broadcast_items([first, second], 2) == [first, second]
    assert MVS._broadcast_items([first, second], 3) == [first, second, first]
    assert MVS._broadcast_items([first, second], 5) == [
        first, second, first, second, first
    ]


def test_execute_stitches_each_batch_item_with_broadcast(monkeypatch):
    encoded = _patch_encoder(monkeypatch)
    first, second, third = _Clip(0.1), _Clip(0.2), _Clip(0.3)
    tail = _Clip(0.9)

    output = asyncio.run(
        MVS.execute(
            fps=["video_1"],
            fit=["pad"],
            pad_color=["1.0"],
            video_1=[first, second, third],
            video_2=tail,
            video_3=(None,),
        )
    )
    results = _output_args(output)[0]
    assert len(results) == 3
    assert len(encoded) == 3
    expected_heads = (0.1, 0.2, 0.3)
    for result, head in zip(results, expected_heads):
        frames = result["images"]
        assert tuple(frames.shape) == (4, 4, 4, 3)
        values = [round(float(frames[i, 0, 0, 0]), 1) for i in range(4)]
        assert values == [head, head, 0.9, 0.9]
        assert result["fps"] == 8.0


def test_execute_tiles_shorter_multi_item_lists(monkeypatch):
    encoded = _patch_encoder(monkeypatch)
    first, second = _Clip(0.1), _Clip(0.2)
    third, fourth, fifth = _Clip(0.7), _Clip(0.8), _Clip(0.9)

    output = asyncio.run(
        MVS.execute(
            fps=["video_1"],
            fit=["pad"],
            pad_color=["1.0"],
            video_1=[first, second],
            video_2=[third, fourth, fifth],
        )
    )
    results = _output_args(output)[0]
    assert len(results) == 3
    expected = [(0.1, 0.7), (0.2, 0.8), (0.1, 0.9)]
    for result, (head, tail) in zip(results, expected):
        frames = result["images"]
        values = [round(float(frames[i, 0, 0, 0]), 1) for i in range(4)]
        assert values == [head, head, tail, tail]


def test_execute_resolves_fps_and_size_per_batch_item(monkeypatch):
    encoded = _patch_encoder(monkeypatch)
    first = _Clip(0.1, frame_rate=8.0)
    second = _Clip(0.2, frame_rate=12.0)
    ref_wide = _Clip(0.5, width=8, height=4)
    ref_square = _Clip(0.6, width=4, height=4)

    output = asyncio.run(
        MVS.execute(
            fps=["video_1"],
            fit=["stretch"],
            pad_color=["1.0"],
            video_1=[first, second],
            get_video_size=[ref_wide, ref_square],
        )
    )
    results = _output_args(output)[0]
    assert len(results) == 2
    assert tuple(results[0]["images"].shape) == (2, 4, 8, 3)
    assert results[0]["fps"] == 8.0
    assert tuple(results[1]["images"].shape) == (2, 4, 4, 3)
    assert results[1]["fps"] == 12.0


def test_execute_single_video_returns_one_item_list(monkeypatch):
    encoded = _patch_encoder(monkeypatch)
    only = _Clip(0.4)

    output = asyncio.run(
        MVS.execute(
            fps=["video_1"],
            fit=["pad"],
            pad_color=["1.0"],
            video_1=[only],
        )
    )
    results = _output_args(output)[0]
    assert len(results) == 1
    assert len(encoded) == 1
    frames = results[0]["images"]
    assert [
        round(float(frames[i, 0, 0, 0]), 1) for i in range(frames.shape[0])
    ] == [0.4, 0.4]


def test_execute_returns_empty_list_for_empty_video_lists(monkeypatch):
    encoded = _patch_encoder(monkeypatch)
    output = asyncio.run(
        MVS.execute(
            fps=["video_1"],
            fit=["pad"],
            pad_color=["1.0"],
            video_1=[],
            video_2=(None,),
        )
    )
    assert _output_args(output)[0] == []
    assert encoded == []

    output = asyncio.run(
        MVS.execute(fps=["video_1"], fit=["pad"], pad_color=["1.0"])
    )
    assert _output_args(output)[0] == []
    assert encoded == []


def test_execute_decodes_broadcast_video_once_and_evicts_cache(monkeypatch):
    _patch_encoder(monkeypatch)
    decode_calls = []
    original_decode = MVS._decode_video

    def counting_decode(cls, video):
        decode_calls.append(id(video))
        return original_decode(video)

    monkeypatch.setattr(MVS, "_decode_video", classmethod(counting_decode))
    first, second, third = _Clip(0.1), _Clip(0.2), _Clip(0.3)
    tail = _Clip(0.9)

    output = asyncio.run(
        MVS.execute(
            fps=["video_1"],
            fit=["pad"],
            pad_color=["1.0"],
            video_1=[first, second, third],
            video_2=tail,
        )
    )
    assert len(_output_args(output)[0]) == 3
    assert decode_calls.count(id(tail)) == 1
    assert sorted(decode_calls) == sorted([id(first), id(second), id(third), id(tail)])


def test_stitch_videos_evicts_decoded_video_after_last_use(monkeypatch):
    _patch_encoder(monkeypatch)
    clip = _Clip(0.5)
    cache = {}
    remaining_uses = {id(clip): 2}
    first = MVS._stitch_videos(
        [(1, clip)], None, "video_1", "pad", "1.0", cache, remaining_uses
    )
    assert first is not None
    assert id(clip) in cache
    second = MVS._stitch_videos(
        [(1, clip)], None, "video_1", "pad", "1.0", cache, remaining_uses
    )
    assert second is not None
    assert id(clip) not in cache
    assert remaining_uses == {}
