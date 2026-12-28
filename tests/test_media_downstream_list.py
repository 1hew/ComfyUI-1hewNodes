"""Video downstream nodes and Audio Duration: list inputs, list outputs, empty safety."""

import asyncio
import importlib
from types import SimpleNamespace

import torch

from _comfy_stub import install

install()

from _node_loader import load_node

VIDEO_TO_IMAGE = load_node(
    "video_to_image_list_under_test", "nodes/conversion/video_to_image.py"
).VideoToImage
VIDEO_TO_URL_MODULE = load_node(
    "video_to_url_list_under_test", "nodes/conversion/video_to_url.py"
)
VIDEO_TO_URL = VIDEO_TO_URL_MODULE.VideoToURL
SEEDANCE = load_node(
    "seedance_resolution_list_under_test",
    "nodes/model/resolution/string_resolution_seedance_25_multimodal_video.py",
    categories=["model", "model/resolution"],
).StringResolutionSeedance25MultimodalVideo
AUDIO_DURATION = load_node(
    "audio_duration_list_under_test", "nodes/audio/audio_duration.py"
).AudioDuration


class _Video:
    def __init__(self, size=(64, 48), frames=2, fps=24.0, with_components=True):
        self.size = size
        self.images = torch.ones(frames, size[1], size[0], 3)
        self.audio = {"sample_rate": 44100, "waveform": torch.zeros(1, 1, 10)}
        self.frame_rate = fps
        self.with_components = with_components

    def get_components(self):
        if not self.with_components:
            return None
        return SimpleNamespace(
            images=self.images,
            audio=self.audio,
            frame_rate=self.frame_rate,
        )

    def get_dimensions(self):
        return self.size


def _audio(samples, sr=100):
    return {"sample_rate": sr, "waveform": torch.zeros(1, 1, samples)}


def test_schemas_declare_list_in_and_list_out():
    v2i = VIDEO_TO_IMAGE.define_schema()
    assert v2i["is_input_list"] is True
    assert all(o["is_output_list"] is True for o in v2i["outputs"])

    v2u = VIDEO_TO_URL.define_schema()
    assert v2u["is_input_list"] is True
    assert v2u["outputs"][0]["is_output_list"] is True

    seedance = SEEDANCE.define_schema()
    assert seedance["is_input_list"] is True
    assert seedance["outputs"][0]["is_output_list"] is True

    duration = AUDIO_DURATION.define_schema()
    assert duration["is_input_list"] is True
    assert duration["outputs"][0]["is_output_list"] is True


def test_video_to_image_single_and_list_inputs():
    a = _Video((64, 48), frames=2)
    b = _Video((32, 24), frames=3, fps=12.0)

    images, audio, fps, counts = asyncio.run(VIDEO_TO_IMAGE.execute(video=a))
    assert len(images) == 1 and images[0] is a.images
    assert audio == [a.audio] and fps == [24.0] and counts == [2]

    images, audio, fps, counts = asyncio.run(VIDEO_TO_IMAGE.execute(video=[a, None, [b]]))
    assert images == [a.images, b.images]
    assert audio == [a.audio, b.audio]
    assert fps == [24.0, 12.0]
    assert counts == [2, 3]


def test_video_to_image_empty_and_componentless():
    assert asyncio.run(VIDEO_TO_IMAGE.execute(video=[])) == ([], [], [], [])
    assert asyncio.run(VIDEO_TO_IMAGE.execute()) == ([], [], [], [])

    empty = _Video(frames=0)
    images, audio, fps, counts = asyncio.run(VIDEO_TO_IMAGE.execute(video=empty))
    assert images == [None] and audio == [empty.audio] and fps == [0.0] and counts == [0]

    no_components = _Video(with_components=False)
    assert asyncio.run(VIDEO_TO_IMAGE.execute(video=no_components)) == (
        [None],
        [None],
        [0.0],
        [0],
    )


def test_video_to_url_single_list_empty_and_widget_unwrap(monkeypatch):
    seen = []
    monkeypatch.setattr(
        VIDEO_TO_URL_MODULE,
        "_video_to_bytes",
        lambda video: (video.encode() if isinstance(video, str) else b"bytes:" + video, ".mp4"),
    )

    def fake_upload(data, ext, timeout):
        seen.append((data, ext, timeout))
        return "https://example.test/" + data.decode(errors="ignore")

    monkeypatch.setattr(VIDEO_TO_URL_MODULE, "_upload_bytes_to_kefan", fake_upload)

    assert asyncio.run(VIDEO_TO_URL.execute(video=None))[0] == [""]
    assert asyncio.run(VIDEO_TO_URL.execute(video=[]))[0] == []

    urls = asyncio.run(
        VIDEO_TO_URL.execute(video=["a", ["b"]], timeout=[7])
    )[0]
    assert len(urls) == 2 and all(url.startswith("https://example.test/") for url in urls)
    assert [timeout for _, _, timeout in seen] == [7, 7]


def test_seedance_resolution_single_list_fallback_and_empty():
    hd = _Video((1920, 1080))
    sd = _Video((640, 360))
    no_size = SimpleNamespace()

    assert asyncio.run(SEEDANCE.execute(selection=["720p"]))[0] == ["720p"]

    labels = asyncio.run(
        SEEDANCE.execute(selection=["720p"], video=[hd, [sd], no_size])
    )[0]
    assert labels[0] == "1080p"
    assert labels[1] == "480p"
    assert labels[2] == "720p"

    assert asyncio.run(SEEDANCE.execute(selection=["2k"], video=hd))[0] == ["1080p"]
    assert asyncio.run(SEEDANCE.execute(selection=["2k"], video=[]))[0] == []


def test_audio_duration_single_list_empty_and_invalid():
    audio = _audio(441)
    assert asyncio.run(AUDIO_DURATION.execute(audio=audio))[0] == [4.41]

    seconds = asyncio.run(
        AUDIO_DURATION.execute(audio=[_audio(100), [_audio(200, sr=50)], None])
    )[0]
    assert seconds == [1.0, 4.0]

    assert asyncio.run(AUDIO_DURATION.execute(audio=[]))[0] == []
    assert asyncio.run(AUDIO_DURATION.execute(audio=[None, {}, "bad"]))[0] == [0.0, 0.0]
