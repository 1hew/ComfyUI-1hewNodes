"""Tests for the standalone multi-type Load Zip node."""

from __future__ import annotations

import asyncio
import io as pyio
import os
import stat
import sys
import tempfile
import types
import unittest
import uuid
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

import av
import _node_loader


class _NodeOutput:
    def __init__(self, *values, ui=None, **kwargs):
        self.values = values
        self.ui = ui


class _Port:
    def __init__(self, type_name):
        self.type_name = type_name

    def Input(self, name, **kwargs):
        return {"kind": "input", "type": self.type_name, "id": name, **kwargs}

    def Output(self, **kwargs):
        return {"kind": "output", "type": self.type_name, **kwargs}


class _Routes:
    def get(self, _path):
        return lambda handler: handler

    def post(self, _path):
        return lambda handler: handler


class _Web:
    @staticmethod
    def json_response(data=None, status=200, **kwargs):
        return {"json": data, "status": status}

    @staticmethod
    def Response(status=200, body=None, text=None, **kwargs):
        return {"status": status, "body": body, "text": text}

    @staticmethod
    def FileResponse(path, headers=None, **kwargs):
        return {"file": str(path), "headers": headers}


def _png_bytes(color, size=(2, 2), mode="RGB"):
    buffer = pyio.BytesIO()
    Image.new(mode, size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _rgba_bytes(color=(255, 0, 0, 0), size=(2, 2)):
    buffer = pyio.BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _mask_png(value=128, size=(2, 2)):
    buffer = pyio.BytesIO()
    Image.new("L", size, value).save(buffer, format="PNG")
    return buffer.getvalue()


def _wav_bytes(channels, frames):
    buffer = pyio.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(np.asarray(frames, dtype="<i2").tobytes())
    return buffer.getvalue()


def _mp4_bytes(frame_count=5):
    buffer = pyio.BytesIO()
    container = av.open(buffer, "w", format="mp4")
    try:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width = 32
        stream.height = 24
        stream.pix_fmt = "yuv420p"
        for index in range(frame_count):
            array = np.zeros((24, 32, 3), dtype=np.uint8)
            array[:, :, 0] = index * 40
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return buffer.getvalue()


def _decode_video_frames(path):
    with av.open(path) as container:
        return sum(1 for _ in container.decode(video=0))


class LoadZipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "input"
        self.output_dir = self.root / "output"
        self.temp_dir = self.root / "temp"
        for path in (self.input_dir, self.output_dir, self.temp_dir):
            path.mkdir()

        self.folders = types.ModuleType("folder_paths")
        self.folders.get_input_directory = lambda: str(self.input_dir)
        self.folders.get_output_directory = lambda: str(self.output_dir)
        self.folders.get_temp_directory = lambda: str(self.temp_dir)
        self.folders.get_absolute_path = lambda p: str(self.input_dir / p)

        io = SimpleNamespace(
            ComfyNode=object,
            Schema=lambda **kwargs: kwargs,
            NodeOutput=_NodeOutput,
            Custom=_Port,
            String=_Port("STRING"),
            Int=_Port("INT"),
            Float=_Port("FLOAT"),
            Boolean=_Port("BOOLEAN"),
            Image=_Port("IMAGE"),
            Mask=_Port("MASK"),
            Video=_Port("VIDEO"),
            Audio=_Port("AUDIO"),
        )
        latest = types.ModuleType("comfy_api.latest")
        latest.io = io
        latest.ui = SimpleNamespace()
        latest.ComfyExtension = object
        comfy_api = types.ModuleType("comfy_api")
        comfy_api.latest = latest

        aiohttp = types.ModuleType("aiohttp")
        aiohttp.web = _Web
        server = types.ModuleType("server")
        server.PromptServer = SimpleNamespace(
            instance=SimpleNamespace(routes=_Routes())
        )

        self.package = f"load_zip_test_{uuid.uuid4().hex}"
        self.module_patcher = patch.dict(
            sys.modules,
            {
                "folder_paths": self.folders,
                "comfy_api": comfy_api,
                "comfy_api.latest": latest,
                "aiohttp": aiohttp,
                "server": server,
            },
        )
        self.module_patcher.start()
        self.addCleanup(self.module_patcher.stop)
        self.module = _node_loader.load_node(
            self.package, "nodes/io/load_zip.py"
        )
        self.LoadZip = self.module.LoadZip

    def execute(self, **kwargs):
        return asyncio.run(self.LoadZip.execute(**kwargs)).values

    def write_zip(self, name: str, members: dict[str, bytes | str]) -> Path:
        path = self.input_dir / name
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, data in members.items():
                if isinstance(data, str):
                    data = data.encode("utf-8")
                zf.writestr(arcname, data)
        return path

    def test_schema(self):
        schema = self.LoadZip.define_schema()
        self.assertEqual(schema["node_id"], "1hew_LoadZip")
        self.assertEqual(schema["display_name"], "Load Zip")
        self.assertEqual(schema["category"], "1hewNodes/io")
        self.assertEqual(
            [port["id"] for port in schema["inputs"]],
            ["file", "include_subdir"],
        )
        self.assertEqual(
            [port["type"] for port in schema["outputs"]],
            ["IMAGE", "MASK", "VIDEO", "AUDIO", "STRING", "STRING", "STRING"],
        )
        self.assertEqual(
            [port.get("display_name") for port in schema["outputs"]],
            ["image", "mask", "video", "audio", "text", "json", "filename"],
        )
        for port in schema["outputs"]:
            self.assertTrue(port.get("is_output_list"))

    def test_images_and_sidecar_masks(self):
        self.write_zip(
            "images.zip",
            {
                "imgs/a.png": _png_bytes((255, 0, 0), (2, 2)),
                "imgs/a_mask.png": _mask_png(128, (2, 2)),
                "imgs/sub/b.png": _png_bytes((0, 255, 0), (4, 3)),
                "imgs/sub/b.mask.png": _mask_png(64, (4, 3)),
                "imgs/sub/orphan_mask.png": _mask_png(200, (2, 2)),
                "__MACOSX/._a.png": _png_bytes((1, 1, 1), (2, 2)),
                ".hidden/c.png": _png_bytes((1, 1, 1), (2, 2)),
            },
        )

        values = self.execute(file="images.zip")
        image, mask, video, audio, text, json_values, filename = values
        self.assertEqual(len(image), 2)
        self.assertEqual(len(mask), 2)
        self.assertEqual(tuple(image[0].shape), (1, 2, 2, 3))
        self.assertEqual(tuple(image[1].shape), (1, 3, 4, 3))
        self.assertEqual(tuple(mask[0].shape), (1, 2, 2))
        self.assertEqual(tuple(mask[1].shape), (1, 3, 4))
        self.assertAlmostEqual(float(image[0][0, 0, 0, 0]), 1.0, places=3)
        self.assertAlmostEqual(float(image[1][0, 0, 0, 1]), 1.0, places=3)
        self.assertAlmostEqual(float(mask[0][0, 0, 0]), 128 / 255, places=3)
        self.assertAlmostEqual(float(mask[1][0, 0, 0]), 64 / 255, places=3)
        self.assertEqual(video, [])
        self.assertEqual(audio, [])
        self.assertEqual(text, [])
        self.assertEqual(json_values, [])
        self.assertEqual(filename, ["imgs/a.png", "imgs/sub/b.png"])

    def test_alpha_becomes_mask(self):
        self.write_zip(
            "alpha.zip",
            {"rgba.png": _rgba_bytes((255, 0, 0, 0), (2, 2))},
        )
        image, mask, *_rest, filename = self.execute(file="alpha.zip")
        self.assertEqual(len(image), 1)
        self.assertEqual(tuple(image[0].shape), (1, 2, 2, 4))
        self.assertEqual(tuple(mask[0].shape), (1, 2, 2))
        self.assertAlmostEqual(float(mask[0][0, 0, 0]), 1.0, places=3)
        self.assertEqual(filename, ["rgba.png"])

    def test_text_json_and_encoding(self):
        self.write_zip(
            "texts.zip",
            {
                "a.txt": "hello",
                "gbk.txt": "中文测试".encode("gbk"),
                "utf16.txt": "utf16".encode("utf-16"),
                "docs/note.md": "markdown",
                "data.json": '{"a": 1}',
                "sub/data2.json": '{"b": 2}',
                "ignore.bin": b"\x00\x01",
            },
        )
        image, mask, video, audio, text, json_values, filename = self.execute(
            file="texts.zip"
        )
        self.assertEqual(image, [])
        self.assertEqual(mask, [])
        self.assertEqual(video, [])
        self.assertEqual(audio, [])
        self.assertEqual(text, ["hello", "markdown", "中文测试", "utf16"])
        self.assertEqual(json_values, ['{"a": 1}', '{"b": 2}'])
        self.assertEqual(
            filename,
            [
                "a.txt",
                "data.json",
                "docs/note.md",
                "gbk.txt",
                "sub/data2.json",
                "utf16.txt",
            ],
        )

    def test_video_and_audio_are_lists(self):
        mono = np.full(100, 16384, dtype="<i2")
        stereo = np.empty(100, dtype="<i2")
        stereo[0::2] = 16384
        stereo[1::2] = -16384
        self.write_zip(
            "media.zip",
            {
                "videos/clip.mp4": _mp4_bytes(),
                "videos/sub/clip2.webm": _mp4_bytes(),
                "audio/a_mono.wav": _wav_bytes(1, mono),
                "audio/b_stereo.wav": _wav_bytes(2, stereo),
            },
        )
        image, mask, video, audio, text, json_values, filename = self.execute(
            file="media.zip"
        )
        self.assertEqual(image, [])
        self.assertEqual(mask, [])
        self.assertEqual(len(video), 2)
        video_names = [Path(item.path).name for item in video]
        self.assertEqual(video_names, ["clip.mp4", "clip2.webm"])
        for item in video:
            self.assertTrue(os.path.isfile(item.path))
            self.assertEqual(_decode_video_frames(item.path), 5)

        self.assertEqual(len(audio), 2)
        mono_audio, stereo_audio = audio
        self.assertEqual(mono_audio["sample_rate"], 8000)
        self.assertEqual(tuple(mono_audio["waveform"].shape), (1, 1, 100))
        self.assertAlmostEqual(float(mono_audio["waveform"].mean()), 0.5, places=2)
        self.assertEqual(stereo_audio["sample_rate"], 8000)
        self.assertEqual(tuple(stereo_audio["waveform"].shape), (1, 2, 50))
        self.assertAlmostEqual(float(stereo_audio["waveform"][0, 0, 0]), 0.5, places=2)
        self.assertAlmostEqual(float(stereo_audio["waveform"][0, 1, 0]), -0.5, places=2)
        self.assertEqual(
            filename,
            [
                "audio/a_mono.wav",
                "audio/b_stereo.wav",
                "videos/clip.mp4",
                "videos/sub/clip2.webm",
            ],
        )

    def test_mixed_archive_outputs_all_types(self):
        self.write_zip(
            "mixed.zip",
            {
                "img/cat.png": _png_bytes((255, 0, 0), (2, 2)),
                "img/cat_mask.png": _mask_png(200, (2, 2)),
                "img/wide.png": _png_bytes((0, 255, 0), (4, 3)),
                "video/clip.mp4": _mp4_bytes(),
                "audio/tone.wav": _wav_bytes(1, np.full(50, 16384, dtype="<i2")),
                "prompt.txt": "hello",
                "meta.json": '{"x": 1}',
            },
        )
        image, mask, video, audio, text, json_values, filename = self.execute(
            file="mixed.zip"
        )
        self.assertEqual(len(image), 2)
        self.assertEqual(tuple(image[0].shape), (1, 2, 2, 3))
        self.assertEqual(tuple(image[1].shape), (1, 3, 4, 3))
        self.assertEqual(len(mask), 2)
        self.assertAlmostEqual(float(mask[0][0, 0, 0]), 200 / 255, places=3)
        self.assertEqual(tuple(mask[1].shape), (1, 3, 4))
        self.assertEqual(len(video), 1)
        self.assertEqual(_decode_video_frames(video[0].path), 5)
        self.assertEqual(len(audio), 1)
        self.assertEqual(tuple(audio[0]["waveform"].shape), (1, 1, 50))
        self.assertEqual(text, ["hello"])
        self.assertEqual(json_values, ['{"x": 1}'])
        self.assertEqual(
            filename,
            [
                "audio/tone.wav",
                "img/cat.png",
                "img/wide.png",
                "meta.json",
                "prompt.txt",
                "video/clip.mp4",
            ],
        )

    def test_include_subdir_false_only_reads_root_members(self):
        self.write_zip(
            "rooted.zip",
            {
                "root.png": _png_bytes((255, 0, 0), (2, 2)),
                "sub/child.png": _png_bytes((0, 255, 0), (2, 2)),
                "root.txt": "root",
                "sub/child.txt": "child",
            },
        )
        image, mask, video, audio, text, json_values, filename = self.execute(
            file="rooted.zip",
            include_subdir=False,
        )
        self.assertEqual(len(image), 1)
        self.assertEqual(tuple(image[0].shape), (1, 2, 2, 3))
        self.assertEqual(len(mask), 1)
        self.assertEqual(tuple(mask[0].shape), (1, 2, 2))
        self.assertEqual(text, ["root"])
        self.assertEqual(filename, ["root.png", "root.txt"])

    def test_empty_or_invalid_inputs_return_empty_outputs(self):
        empty = ([], [], [], [], [], [], [])
        self.assertEqual(self.execute(file=""), empty)
        self.assertEqual(self.execute(file="missing.zip"), empty)
        (self.input_dir / "not_zip.txt").write_text("x", encoding="utf-8")
        self.assertEqual(self.execute(file="not_zip.txt"), empty)
        self.write_zip("empty.zip", {})
        self.assertEqual(self.execute(file="empty.zip"), empty)
        self.write_zip(
            "junk.zip",
            {
                "__MACOSX/._a.png": b"x",
                ".DS_Store": b"x",
                "desktop.ini": b"x",
                "notes.bin": b"x",
            },
        )
        self.assertEqual(self.execute(file="junk.zip"), empty)

    def test_unsafe_and_hidden_members_are_ignored(self):
        self.write_zip(
            "unsafe.zip",
            {
                "../escape.txt": "bad",
                ".hidden/h.txt": "bad",
                "Thumbs.db": "bad",
                "a.txt": "ok",
            },
        )
        _image, _mask, _video, _audio, text, _json, filename = self.execute(
            file="unsafe.zip"
        )
        self.assertEqual(text, ["ok"])
        self.assertEqual(filename, ["a.txt"])
        self.assertFalse((self.root / "escape.txt").exists())

    def test_corrupt_member_is_skipped_without_dropping_valid_members(self):
        path = self.input_dir / "corrupt.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("a.txt", b"AAAA")
            zf.writestr("b.txt", b"BBBB")
        path.write_bytes(path.read_bytes().replace(b"BBBB", b"CCCC"))

        _image, _mask, _video, _audio, text, _json, filename = self.execute(
            file="corrupt.zip"
        )
        self.assertEqual(text, ["AAAA"])
        self.assertEqual(filename, ["a.txt"])

    def test_symlinked_extraction_root_is_rejected(self):
        path = self.write_zip("symlink.zip", {"a.txt": "A"})
        with self.module.ArchiveReader(str(path)) as reader:
            archive_key = reader.archive_key
        archive_dir = self.temp_dir / "1hew_archive_cache" / archive_key
        archive_dir.mkdir(parents=True)
        outside = self.root / "outside"
        outside.mkdir()
        link_path = archive_dir / "extracted"
        try:
            os.symlink(outside, link_path, target_is_directory=True)
        except (OSError, NotImplementedError):
            if os.name != "nt":
                self.skipTest("directory symlinks are not available")
            import subprocess

            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_path), str(outside)],
                capture_output=True,
            )
            if result.returncode != 0:
                self.skipTest("directory links are not available")

        self.assertEqual(
            self.execute(file=str(path)),
            ([], [], [], [], [], [], []),
        )
        self.assertEqual(list(outside.iterdir()), [])

    def test_is_changed_tracks_archive_content_and_include_subdir(self):
        path = self.write_zip("fingerprint.zip", {"a.txt": "A"})
        first = self.LoadZip.IS_CHANGED(file="fingerprint.zip")
        self.assertIsInstance(first, str)
        self.assertTrue(first)
        self.assertEqual(first, self.LoadZip.IS_CHANGED(file=str(path)))
        self.assertNotEqual(
            first,
            self.LoadZip.IS_CHANGED(file="fingerprint.zip", include_subdir=False),
        )

        self.write_zip("fingerprint.zip", {"a.txt": "longer content"})
        second = self.LoadZip.IS_CHANGED(file="fingerprint.zip")
        self.assertNotEqual(first, second)

        missing = self.LoadZip.IS_CHANGED(file="missing.zip")
        self.assertNotEqual(missing, missing)
