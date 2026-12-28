"""Save Video must keep the source container instead of always writing MP4.

ComfyUI's file-backed videos (VideoFromFile) expose the original stream via
'get_stream_source()' and have no 'path'/'source_path' attribute. Save Video
used to fall back to a '.mp4' name for every such input, so a WebM/VP8 source
was remuxed into an MP4 container and FFmpeg failed with
"'mp4' format does not support 'vp8' codec".
"""

import asyncio
import io
import os
import sys
import types
from pathlib import Path

import av
import numpy as np
import pytest

from _node_loader import load_node

ROOT = Path(__file__).parents[1]


class _NodeOutput:
    def __init__(self, *values, ui=None, **kwargs):
        self.values = values
        self.ui = ui


class _Port:
    def __init__(self, name):
        self.name = name

    def Input(self, *args, **kwargs):
        return ("input", self.name, args, kwargs)

    def Output(self, *args, **kwargs):
        return ("output", self.name, args, kwargs)


class _VideoInput:
    """Stand-in for comfy_api.input.VideoInput and its default methods."""

    def get_stream_source(self):
        raise NotImplementedError

    def get_container_format(self):
        raise NotImplementedError


class _VideoContainer:
    AUTO = "auto"
    MP4 = "mp4"
    MKV = "mkv"
    WEBM = "webm"

    @classmethod
    def get_extension(cls, value):
        return {
            "auto": "mp4",
            "mp4": "mp4",
            "mkv": "mkv",
            "webm": "webm",
        }.get(value, "")


def _load_node(directory):
    folders = types.ModuleType("folder_paths")
    folders.get_output_directory = lambda: directory
    folders.get_temp_directory = lambda: directory

    def _get_save_image_path(prefix, output_dir, *args, **kwargs):
        subfolder = os.path.dirname(os.path.normpath(prefix))
        filename = os.path.basename(os.path.normpath(prefix)) or "ComfyUI"
        full_folder = os.path.join(output_dir, subfolder)
        os.makedirs(full_folder, exist_ok=True)
        counter = 1
        for entry in os.listdir(full_folder):
            stem = os.path.splitext(entry)[0]
            if not stem.startswith(filename + "_"):
                continue
            digits = stem[len(filename) + 1 :].split("_")[0]
            if digits.isdigit():
                counter = max(counter, int(digits) + 1)
        return full_folder, filename, counter, subfolder, prefix

    folders.get_save_image_path = _get_save_image_path

    cli = types.ModuleType("comfy.cli_args")
    # Skips the hidden prompt/extra_pnginfo access, which the stub class lacks.
    cli.args = types.SimpleNamespace(disable_metadata=True)

    io_module = types.SimpleNamespace(
        ComfyNode=object,
        Schema=lambda **kwargs: kwargs,
        NodeOutput=_NodeOutput,
        FolderType=types.SimpleNamespace(output="output", temp="temp"),
        Hidden=types.SimpleNamespace(prompt="prompt", extra_pnginfo="extra_pnginfo"),
        Video=_Port("VIDEO"),
        String=_Port("STRING"),
        Boolean=_Port("BOOLEAN"),
    )
    ui = types.SimpleNamespace(
        PreviewVideo=lambda values: values,
        SavedResult=lambda filename, subfolder, folder_type: {
            "filename": filename,
            "subfolder": subfolder,
            "type": folder_type,
        },
    )
    latest = types.ModuleType("comfy_api.latest")
    latest.io = io_module
    latest.ui = ui
    inputs = types.ModuleType("comfy_api.input")
    inputs.VideoInput = _VideoInput
    util = types.ModuleType("comfy_api.util")
    util.VideoContainer = _VideoContainer

    managed = [
        "folder_paths",
        "comfy",
        "comfy.cli_args",
        "comfy_api",
        "comfy_api.latest",
        "comfy_api.input",
        "comfy_api.util",
    ]
    previous = {name: sys.modules.get(name) for name in managed}
    sys.modules["folder_paths"] = folders
    sys.modules["comfy"] = types.ModuleType("comfy")
    sys.modules["comfy.cli_args"] = cli
    sys.modules["comfy_api"] = types.ModuleType("comfy_api")
    sys.modules["comfy_api.latest"] = latest
    sys.modules["comfy_api.input"] = inputs
    sys.modules["comfy_api.util"] = util
    try:
        module = load_node("save_video_container_test", "nodes/io/save_video.py")
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return module


def _write_video(path, codec="libvpx", container_format=None):
    """Encode a tiny 16x16 clip so the node can probe real stream metadata."""
    try:
        av.codec.Codec(codec, "w")
    except Exception:  # pragma: no cover - encoder missing in this build
        pytest.skip(f"{codec} encoder is unavailable")
    with av.open(str(path), "w", format=container_format) as output:
        stream = output.add_stream(codec, rate=10)
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "yuv420p"
        for _ in range(3):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame.reformat(format="yuv420p")):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


class _FileVideo(_VideoInput):
    """Mimics ComfyUI's VideoFromFile: a source stream, but no path attribute."""

    def __init__(self, path, width=16, height=16, trim=(0.0, 0.0)):
        # Deliberately no 'path' attribute: ComfyUI's VideoFromFile has none.
        self.source = Path(path)
        self.width = width
        self.height = height
        self.trim = trim
        self.saved = []

    def get_dimensions(self):
        return self.width, self.height

    def get_stream_source(self):
        return str(self.source)

    def get_container_format(self):
        with av.open(str(self.source)) as container:
            return container.format.name

    def get_active_trim_window(self):
        return self.trim

    def save_to(self, path, format="auto", codec="auto", metadata=None):
        self.saved.append((path, format, codec))
        with open(path, "wb") as handle:
            handle.write(b"saved")


class _ComponentVideo(_VideoInput):
    """Mimics VideoFromComponents: streaming would encode the whole video."""

    def __init__(self):
        self.stream_source_calls = 0
        self.saved = []

    def get_dimensions(self):
        return 16, 16

    def get_stream_source(self):
        self.stream_source_calls += 1
        raise AssertionError("component videos must not be streamed for probing")

    def save_to(self, path, format="auto", codec="auto", metadata=None):
        self.saved.append((path, format, codec))
        with open(path, "wb") as handle:
            handle.write(b"saved")


def test_webm_source_is_saved_with_webm_extension(tmp_path):
    _write_video(tmp_path / "source.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    video = _FileVideo(tmp_path / "source.webm")

    result = asyncio.run(
        module.SaveVideo.execute(
            video=video,
            filename="video/ComfyUI",
            auto_increment=True,
            save_output=True,
            save_metadata=False,
        )
    )

    saved_path = result.values[0]
    assert saved_path.endswith(".webm")
    assert video.saved and video.saved[0][0].endswith(".webm")


def _write_alpha_video(path):
    """Encode a tiny MOV with a real alpha channel for preview tests."""
    with av.open(path, "w") as out:
        stream = out.add_stream("qtrle")
        stream.width = 16
        stream.height = 16
        stream.pix_fmt = "argb"
        stream.rate = 10
        frame = av.VideoFrame.from_ndarray(
            np.zeros((16, 16, 4), dtype=np.uint8),
            format="rgba",
        ).reformat(format="argb")
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)


def test_mp4_source_keeps_mp4_extension(tmp_path):
    _write_video(tmp_path / "source.mp4", "libx264")
    module = _load_node(str(tmp_path))
    video = _FileVideo(tmp_path / "source.mp4")

    result = asyncio.run(
        module.SaveVideo.execute(
            video=video,
            filename="video/ComfyUI",
            auto_increment=True,
            save_output=True,
            save_metadata=False,
        )
    )

    assert result.values[0].endswith(".mp4")


def test_preview_payload_is_a_video_list(tmp_path):
    _write_video(tmp_path / "source.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))

    first = asyncio.run(
        module.SaveVideo.execute(
            video=_FileVideo(tmp_path / "source.webm"),
            filename="video/first",
            auto_increment=True,
            save_output=True,
            save_metadata=False,
        )
    )
    second = asyncio.run(
        module.SaveVideo.execute(
            video=_FileVideo(tmp_path / "source.webm"),
            filename="video/second",
            auto_increment=True,
            save_output=True,
            save_metadata=False,
        )
    )

    entry = first.ui["video"][0]
    assert entry["filename"] == os.path.basename(first.values[0])
    assert entry["type"] == "output"
    assert entry["path"] == first.values[0]
    assert entry["has_alpha"] is False

    merged = {}
    for result in (first, second):
        for key, entries in result.ui.items():
            merged.setdefault(key, []).extend(entries)
    assert [item["path"] for item in merged["video"]] == [
        first.values[0],
        second.values[0],
    ]


def test_alpha_preview_payload_marks_alpha_and_uses_temp_preview(tmp_path):
    _write_alpha_video(tmp_path / "source.mov")
    module = _load_node(str(tmp_path))
    video = _FileVideo(tmp_path / "source.mov")

    result = asyncio.run(
        module.SaveVideo.execute(
            video=video,
            filename="video/alpha",
            auto_increment=True,
            save_output=True,
            save_metadata=False,
        )
    )

    entry = result.ui["video"][0]
    assert entry["has_alpha"] is True
    assert entry["type"] == "temp"
    assert entry["filename"].endswith(".webm")
    assert entry["path"] == result.values[0]
    assert os.path.isfile(
        os.path.join(tmp_path, entry["subfolder"], entry["filename"])
    )


def test_alpha_mode_webm_is_detected_and_restored_after_remux(tmp_path):
    source = tmp_path / "source.webm"
    _write_video(source, "libvpx", "webm")
    tagged = tmp_path / "tagged.webm"
    with av.open(str(source)) as inp, av.open(str(tagged), "w") as out:
        stream_map = {}
        for stream in inp.streams:
            out_stream = out.add_stream_from_template(template=stream, opaque=True)
            out_stream.metadata["alpha_mode"] = "1"
            stream_map[stream] = out_stream
        for packet in inp.demux():
            if packet.stream in stream_map and packet.dts is not None:
                packet.stream = stream_map[packet.stream]
                out.mux(packet)

    module = _load_node(str(tmp_path))
    assert asyncio.run(module.SaveVideo.check_has_alpha(str(tagged))) is True

    plain = tmp_path / "plain.webm"
    _write_video(plain, "libvpx", "webm")
    asyncio.run(
        module.SaveVideo._remux_metadata(
            str(plain), None, force_alpha_mode=True
        )
    )
    with av.open(str(plain)) as container:
        meta = container.streams.video[0].metadata
        assert any(
            str(key).lower().lstrip("_") == "alpha_mode"
            for key in meta
        )


def test_extension_falls_back_to_matroska_for_unsupported_codecs(tmp_path):
    module = _load_node(str(tmp_path))
    probe = module._StreamProbe(
        container_names=("mov", "mp4", "m4a", "3gp", "3g2", "mj2"),
        video_codecs=("prores",),
        audio_codecs=(),
        subtitle_codecs=(),
        width=16,
        height=16,
    )

    assert module._probe_extension(probe) == "mkv"


def test_component_video_is_not_probed(tmp_path):
    module = _load_node(str(tmp_path))
    video = _ComponentVideo()

    assert module.SaveVideo._stream_source(video) is None
    extension = asyncio.run(
        module.SaveVideo._resolve_extension(video, 16, 16, None, None)
    )

    assert extension == "mp4"
    assert video.stream_source_calls == 0


def test_trimmed_source_uses_mp4_because_it_is_re_encoded(tmp_path):
    _write_video(tmp_path / "source.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    video = _FileVideo(tmp_path / "source.webm", trim=(0.0, 0.5))

    extension = asyncio.run(
        module.SaveVideo._resolve_extension(
            video, 16, 16, None, video.get_stream_source()
        )
    )

    assert extension == "mp4"


def test_cropped_source_uses_mp4_because_it_is_re_encoded(tmp_path):
    _write_video(tmp_path / "source.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    video = _FileVideo(tmp_path / "source.webm", width=8, height=8)

    extension = asyncio.run(
        module.SaveVideo._resolve_extension(
            video, 8, 8, None, video.get_stream_source()
        )
    )

    assert extension == "mp4"


def test_path_backed_video_keeps_its_extension(tmp_path):
    _write_video(tmp_path / "source.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    video = _FileVideo(tmp_path / "source.webm")

    extension = asyncio.run(
        module.SaveVideo._resolve_extension(
            video, 16, 16, str(video.source), video.get_stream_source()
        )
    )

    assert extension == "webm"


def test_alpha_probe_accepts_a_stream(tmp_path):
    _write_video(tmp_path / "source.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    stream = io.BytesIO((tmp_path / "source.webm").read_bytes())

    assert asyncio.run(module.SaveVideo.check_has_alpha(stream)) is False
    assert stream.tell() == 0


def test_video_list_is_saved_in_one_call(tmp_path):
    _write_video(tmp_path / "a.webm", "libvpx", "webm")
    _write_video(tmp_path / "b.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    videos = [_FileVideo(tmp_path / "a.webm"), _FileVideo(tmp_path / "b.webm")]

    result = asyncio.run(
        module.SaveVideo.execute(
            video=videos,
            filename="video/batch",
            auto_increment=True,
            save_output=True,
            save_metadata=False,
        )
    )

    paths = result.values[0].split("\n")
    assert [Path(path).name for path in paths] == [
        "batch_00001_.webm",
        "batch_00002_.webm",
    ]
    assert [entry["path"] for entry in result.ui["video"]] == paths
    assert all(os.path.isfile(path) for path in paths)


def test_empty_video_list_is_a_noop_with_empty_preview(tmp_path):
    module = _load_node(str(tmp_path))
    result = asyncio.run(module.SaveVideo.execute(video=[]))
    assert result.values == ()
    assert result.ui == {"video": []}
    assert list(tmp_path.iterdir()) == []


def test_none_wrapped_video_input_is_a_noop(tmp_path):
    module = _load_node(str(tmp_path))
    result = asyncio.run(module.SaveVideo.execute(video=(None,)))
    assert result.values == ()
    assert result.ui == {"video": []}


def test_wrapped_widget_inputs_are_unwrapped(tmp_path):
    _write_video(tmp_path / "a.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    result = asyncio.run(
        module.SaveVideo.execute(
            video=[_FileVideo(tmp_path / "a.webm")],
            filename=["wrapped"],
            auto_increment=[True],
            save_output=[True],
            save_metadata=[False],
        )
    )
    path = Path(result.values[0])
    assert path.name == "wrapped_00001_.webm"
    assert path.is_file()


def test_video_list_without_auto_increment_uses_suffixes(tmp_path):
    _write_video(tmp_path / "a.webm", "libvpx", "webm")
    _write_video(tmp_path / "b.webm", "libvpx", "webm")
    module = _load_node(str(tmp_path))
    videos = [_FileVideo(tmp_path / "a.webm"), _FileVideo(tmp_path / "b.webm")]

    result = asyncio.run(
        module.SaveVideo.execute(
            video=videos,
            filename="video/fixed",
            auto_increment=False,
            save_output=True,
            save_metadata=False,
        )
    )

    paths = result.values[0].split("\n")
    assert [Path(path).name for path in paths] == ["fixed.webm", "fixed_001.webm"]
    assert all(os.path.isfile(path) for path in paths)
