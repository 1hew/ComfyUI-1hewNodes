"""Integration tests for ZIP archive support in 1hewNodes io loaders."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import types
import unittest
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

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
        return {"json": data, "status": status, **kwargs}

    @staticmethod
    def Response(status=200, body=None, text=None, content_type=None, headers=None, **kwargs):
        return {
            "status": status,
            "body": body,
            "text": text,
            "content_type": content_type,
            "headers": headers,
        }

    @staticmethod
    def FileResponse(path, headers=None, **kwargs):
        return {"file": str(path), "headers": headers}


def _png_bytes(color, size=(2, 2)):
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _mask_bytes(value=128, size=(4, 3)):
    buffer = BytesIO()
    Image.new("L", size, value).save(buffer, format="PNG")
    return buffer.getvalue()


class ArchiveNodeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "input"
        self.temp_dir = self.root / "temp"
        self.input_dir.mkdir()
        self.temp_dir.mkdir()

        self.zip_path = self.input_dir / "bundle.zip"
        with zipfile.ZipFile(self.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("a.png", _png_bytes((0, 0, 255)))
            zf.writestr("dir/sub.png", _png_bytes((0, 255, 0)))
            zf.writestr("imgs/z.png", _png_bytes((255, 0, 0), (4, 3)))
            zf.writestr("clip.mp4", b"clip")
            zf.writestr("videos/b.mp4", b"b")
            zf.writestr("videos/sub/c.mp4", b"c")
            zf.writestr("psd/a.psd", b"PSDA")
            zf.writestr("psd/z.psd", b"PSDZ")
            zf.writestr("notes.txt", b"hello")
            zf.writestr("notes2.txt", "中文测试".encode("gbk"))
            zf.writestr("docs/b.txt", "utf16".encode("utf-16"))
            zf.writestr("__MACOSX/._a.png", b"junk")
            zf.writestr(".hidden/h.png", _png_bytes((1, 1, 1)))
            zf.writestr("Thumbs.db", b"junk")

        self.masked_zip = self.input_dir / "masked.zip"
        with zipfile.ZipFile(self.masked_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("imgs/z.png", _png_bytes((255, 0, 0), (4, 3)))
            zf.writestr("imgs/z_mask.png", _mask_bytes(128, (4, 3)))

        self.folders = types.ModuleType("folder_paths")
        self.folders.get_input_directory = lambda: str(self.input_dir)
        self.folders.get_output_directory = lambda: str(self.input_dir)
        self.folders.get_temp_directory = lambda: str(self.temp_dir)
        self.folders.get_absolute_path = lambda p: str(self.input_dir / p)

        io = types.SimpleNamespace(
            ComfyNode=object,
            Schema=lambda **kwargs: kwargs,
            NodeOutput=_NodeOutput,
            Custom=_Port,
            String=_Port("STRING"),
            Combo=_Port("COMBO"),
            Boolean=_Port("BOOLEAN"),
            Int=_Port("INT"),
            Float=_Port("FLOAT"),
            Image=_Port("IMAGE"),
            Mask=_Port("MASK"),
            Video=_Port("VIDEO"),
            Audio=_Port("AUDIO"),
        )
        latest = types.ModuleType("comfy_api.latest")
        latest.io = io
        latest.ui = types.SimpleNamespace()
        latest.ComfyExtension = object
        comfy_api = types.ModuleType("comfy_api")
        comfy_api.latest = latest

        aiohttp = types.ModuleType("aiohttp")
        aiohttp.web = _Web
        server = types.ModuleType("server")
        server.PromptServer = SimpleNamespace(
            instance=SimpleNamespace(routes=_Routes())
        )

        self.package = f"archive_nodes_test_{uuid.uuid4().hex}"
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

        self.load_image = self._load("nodes/io/load_image.py")
        self.load_text = self._load("nodes/io/load_text.py")
        self.get_file_count = self._load("nodes/io/get_file_count.py")
        self.load_ps = self._load("nodes/io/load_ps.py")
        self.load_video = self._load("nodes/io/load_video.py")
        self.load_video_to_image = self._load("nodes/io/load_video_to_image.py")
        self.video_io = self.load_video.get_video_paths.__globals__

    def _load(self, rel_path):
        return _node_loader.load_node(self.package, rel_path)

    def _spec(self, member):
        return f"{self.zip_path.resolve()}::{member}"

    def test_load_image_lists_archive_and_ignores_junk(self):
        LoadImage = self.load_image.LoadImage
        paths = LoadImage.get_image_paths("bundle.zip", True)
        self.assertEqual(
            [p.rsplit("::", 1)[-1] for p in paths],
            ["a.png", "dir/sub.png", "imgs/z.png"],
        )
        self.assertTrue(all(p.startswith(str(self.zip_path.resolve()) + "::") for p in paths))
        root_only = LoadImage.get_image_paths("bundle.zip", False)
        self.assertEqual([p.rsplit("::", 1)[-1] for p in root_only], ["a.png"])

        member_paths = LoadImage.get_image_paths("bundle.zip::imgs/z.png", True)
        self.assertEqual(member_paths, [self._spec("imgs/z.png")])
        self.assertEqual(LoadImage.get_image_paths("bundle.zip::notes.txt", True), [])

    def test_load_image_execute_from_archive_and_sidecar_mask(self):
        LoadImage = self.load_image.LoadImage
        result = asyncio.run(
            LoadImage.execute(
                file="bundle.zip",
                index=0,
                all=False,
                include_subdir=True,
            )
        )
        image, mask, filenames = result.values
        self.assertEqual(tuple(image.shape), (1, 2, 2, 3))
        self.assertEqual(filenames, ["a"])

        sidecar_result = asyncio.run(
            LoadImage.execute(
                file="masked.zip::imgs/z.png",
                index=0,
                all=False,
                include_subdir=True,
            )
        )
        sidecar_image, sidecar_mask, sidecar_names = sidecar_result.values
        self.assertEqual(tuple(sidecar_image.shape), (1, 3, 4, 3))
        self.assertEqual(sidecar_names, ["z"])
        mask_value = float(sidecar_mask[0, 0, 0])
        self.assertAlmostEqual(mask_value, 128 / 255, places=3)

        all_result = asyncio.run(
            LoadImage.execute(
                file="bundle.zip",
                index=0,
                all=True,
                include_subdir=True,
            )
        )
        all_images, _, all_names = all_result.values
        self.assertEqual(tuple(all_images.shape)[0:2], (3, 2))
        self.assertEqual(all_names, ["a", "sub", "z"])

    def test_load_image_directory_sidecar_mask_still_works(self):
        LoadImage = self.load_image.LoadImage
        plain_dir = self.root / "plain"
        plain_dir.mkdir()
        (plain_dir / "z.png").write_bytes(_png_bytes((255, 0, 0), (4, 3)))
        (plain_dir / "z_mask.png").write_bytes(_mask_bytes(128, (4, 3)))

        result = asyncio.run(
            LoadImage.execute(
                file=str(plain_dir),
                index=0,
                all=False,
                include_subdir=False,
            )
        )
        image, mask, names = result.values
        self.assertEqual(tuple(image.shape), (1, 3, 4, 3))
        self.assertEqual(names, ["z"])
        self.assertAlmostEqual(float(mask[0, 0, 0]), 128 / 255, places=3)

    def test_load_image_preview_and_resolve_routes(self):
        module = self.load_image
        request = SimpleNamespace(
            query={
                "file": "bundle.zip",
                "index": "2",
                "include_subdir": "true",
            }
        )
        resolved = asyncio.run(module.resolve_image_from_folder(request))
        self.assertEqual(resolved["status"], 200)
        self.assertEqual(resolved["json"]["count"], 3)
        self.assertTrue(resolved["json"]["path"].endswith("::imgs/z.png"))

        preview = asyncio.run(module.view_image_from_folder(request))
        self.assertTrue(Path(preview["file"]).is_file())
        self.assertEqual(Path(preview["file"]).name, "z.png")

        masked_spec = f"{self.masked_zip.resolve()}::imgs/z.png"
        materialized = module.LoadImage._materialize_image_ref(masked_spec)
        self.assertTrue((Path(materialized).parent / "z_mask.png").is_file())

        list_request = SimpleNamespace(
            query={"file": "bundle.zip", "include_subdir": "true", "return_list": "true"}
        )
        listing = asyncio.run(module.view_image_from_folder(list_request))
        self.assertEqual(listing["json"]["count"], 3)

    def test_load_image_is_changed_tracks_archive(self):
        LoadImage = self.load_image.LoadImage
        first = LoadImage.IS_CHANGED("bundle.zip", True, index=0, all=False)
        self.assertIsInstance(first, str)
        os.utime(self.zip_path, (1_000_000_000, 1_000_000_000))
        second = LoadImage.IS_CHANGED("bundle.zip", True, index=0, all=False)
        self.assertNotEqual(first, second)
        self.assertNotEqual(
            second, LoadImage.IS_CHANGED("bundle.zip", True, index=1, all=False)
        )
        missing = LoadImage.IS_CHANGED("missing.zip", True, index=0, all=False)
        self.assertNotEqual(missing, missing)  # NaN

    def test_load_text_reads_archive_encodings(self):
        LoadText = self.load_text.LoadText
        paths = LoadText.get_text_paths("bundle.zip", True)
        self.assertEqual(
            [p.rsplit("::", 1)[-1] for p in paths],
            ["docs/b.txt", "notes.txt", "notes2.txt"],
        )
        root_only = LoadText.get_text_paths("bundle.zip", False)
        self.assertEqual(
            [p.rsplit("::", 1)[-1] for p in root_only],
            ["notes.txt", "notes2.txt"],
        )

        texts = {}
        for index in range(3):
            output = LoadText.execute(
                file="bundle.zip", index=index, include_subdir=True
            )
            texts[output.values[1]] = output.values[0]
        self.assertEqual(texts, {"b": "utf16", "notes": "hello", "notes2": "中文测试"})

        changed = LoadText.IS_CHANGED("bundle.zip", 0, True)
        self.assertIsInstance(changed, str)
        os.utime(self.zip_path, (1_000_000_000, 1_000_000_000))
        self.assertNotEqual(changed, LoadText.IS_CHANGED("bundle.zip", 0, True))

    def test_get_file_count_lists_archive_by_type(self):
        GetFileCount = self.get_file_count.GetFileCount
        image_out = GetFileCount.execute(
            folder="bundle.zip",
            type="image",
            filename_suffix=True,
            include_subdir=True,
        )
        count, folder, filenames, file_path, include_subdir = image_out.values
        self.assertEqual(count, 3)
        self.assertEqual(folder, "bundle.zip")
        self.assertEqual(filenames, ["a.png", "sub.png", "z.png"])
        self.assertTrue(all("::" in p for p in file_path))
        self.assertTrue(include_subdir)

        text_out = GetFileCount.execute(
            folder="bundle.zip",
            type="txt",
            filename_suffix=False,
            include_subdir=True,
        )
        self.assertEqual(text_out.values[0], 3)
        self.assertEqual(text_out.values[2], ["b", "notes", "notes2"])

        video_out = GetFileCount.execute(
            folder="bundle.zip",
            type="video",
            filename_suffix=True,
            include_subdir=False,
        )
        self.assertEqual(video_out.values[0], 1)
        self.assertEqual(video_out.values[2], ["clip.mp4"])

        psd_out = GetFileCount.execute(
            folder="bundle.zip",
            type="psd",
            filename_suffix=True,
            include_subdir=True,
        )
        self.assertEqual(psd_out.values[0], 2)

        self.assertEqual(
            GetFileCount.get_filename(self._spec("videos/sub/c.mp4"), True),
            "c.mp4",
        )
        self.assertEqual(
            GetFileCount.get_filename(self._spec("videos/sub/c.mp4"), False),
            "c",
        )
        changed = GetFileCount.IS_CHANGED("bundle.zip", "image", True, True)
        self.assertIsInstance(changed, str)

    def test_load_ps_lists_and_selects_archive_member(self):
        LoadPS = self.load_ps.LoadPS
        schema = LoadPS.define_schema()
        self.assertEqual(schema["inputs"][-1]["id"], "file_index")

        paths = LoadPS._list_ps_paths("bundle.zip")
        self.assertEqual(
            [p.rsplit("::", 1)[-1] for p in paths],
            ["psd/a.psd", "psd/z.psd"],
        )
        self.assertEqual(
            LoadPS._list_ps_paths("bundle.zip::psd/z.psd"),
            [self._spec("psd/z.psd")],
        )
        self.assertEqual(LoadPS._list_ps_paths("bundle.zip::notes.txt"), [])

        ref, real_path = LoadPS._resolve_file_for_index("bundle.zip", 1)
        self.assertTrue(ref.endswith("::psd/z.psd"))
        self.assertTrue(Path(real_path).is_file())
        self.assertEqual(Path(real_path).read_bytes(), b"PSDZ")

        ref_neg, real_neg = LoadPS._resolve_file_for_index("bundle.zip", -1)
        self.assertTrue(ref_neg.endswith("::psd/z.psd"))
        self.assertEqual(Path(real_neg).read_bytes(), b"PSDZ")

        request = SimpleNamespace(query={"file_index": "0"})
        request_path = self.load_ps._resolve_ps_request_path(request, "bundle.zip")
        self.assertEqual(Path(request_path).read_bytes(), b"PSDA")

        changed = LoadPS.IS_CHANGED(
            "bundle.zip",
            index=0,
            include_hidden=False,
            group_mode="layer",
            output_mode="all_layers",
            preview=True,
            file_index=0,
        )
        self.assertIsInstance(changed, str)
        os.utime(self.zip_path, (1_000_000_000, 1_000_000_000))
        self.assertNotEqual(
            changed,
            LoadPS.IS_CHANGED(
                "bundle.zip",
                index=0,
                include_hidden=False,
                group_mode="layer",
                output_mode="all_layers",
                preview=True,
                file_index=0,
            ),
        )

    def test_video_paths_and_archive_routes(self):
        self.load_video  # module import
        resolve_video_path = self.video_io["resolve_video_path"]
        get_video_paths = self.video_io["get_video_paths"]

        resolved_zip = resolve_video_path("bundle.zip")
        self.assertEqual(resolved_zip, str(self.zip_path.resolve()))
        resolved_member = resolve_video_path("bundle.zip::videos/sub/c.mp4")
        self.assertEqual(resolved_member, self._spec("videos/sub/c.mp4"))

        paths = get_video_paths("bundle.zip", True)
        self.assertEqual(
            [p.rsplit("::", 1)[-1] for p in paths],
            ["clip.mp4", "videos/b.mp4", "videos/sub/c.mp4"],
        )
        root_only = get_video_paths("bundle.zip", False)
        self.assertEqual([p.rsplit("::", 1)[-1] for p in root_only], ["clip.mp4"])

        request = SimpleNamespace(
            query={"file": "bundle.zip", "index": "1", "include_subdir": "true", "raw": "true"}
        )
        raw_response = asyncio.run(
            self.load_video.view_video_from_folder(request)
        )
        self.assertTrue(Path(raw_response["file"]).is_file())
        self.assertEqual(Path(raw_response["file"]).name, "b.mp4")

        semantic = self.load_video._get_video_path_from_request(request)
        self.assertTrue(Path(semantic).is_file())
        self.assertEqual(Path(semantic).name, "b.mp4")

        download_request = SimpleNamespace(
            query={"path": self._spec("videos/sub/c.mp4")}
        )
        download = asyncio.run(
            self.load_video.download_video_by_path(download_request)
        )
        self.assertTrue(Path(download["file"]).is_file())
        self.assertIn('filename="c.mp4"', download["headers"]["Content-Disposition"])

        changed = self.load_video.LoadVideo.IS_CHANGED(
            "bundle.zip",
            True,
            video_index=0,
            start_skip=0,
            end_skip=0,
            fps=0,
            frame_limit=0,
            format="4n+1",
        )
        self.assertIsInstance(changed, str)
        changed_to_image = self.load_video_to_image.LoadVideoToImage.IS_CHANGED(
            "bundle.zip",
            True,
            video_index=0,
            frame_limit=0,
            fps=0,
            start_skip=0,
            end_skip=0,
            format="4n+1",
        )
        self.assertIsInstance(changed_to_image, str)
        os.utime(self.zip_path, (1_000_000_000, 1_000_000_000))
        self.assertNotEqual(
            changed,
            self.load_video.LoadVideo.IS_CHANGED(
                "bundle.zip",
                True,
                video_index=0,
                start_skip=0,
                end_skip=0,
                fps=0,
                frame_limit=0,
                format="4n+1",
            ),
        )


if __name__ == "__main__":
    unittest.main()
