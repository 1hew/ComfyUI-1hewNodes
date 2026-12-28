"""Tests for the Save Zip node."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import types
import unittest
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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


class SaveZipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output_dir = self.root / "output"
        self.output_dir.mkdir()

        self.folders = types.ModuleType("folder_paths")
        self.folders.get_output_directory = lambda: str(self.output_dir)
        self.folders.get_temp_directory = lambda: str(self.output_dir)
        self.folders.get_input_directory = lambda: str(self.output_dir)

        io = SimpleNamespace(
            ComfyNode=object,
            Schema=lambda **kwargs: kwargs,
            NodeOutput=_NodeOutput,
            Custom=_Port,
            String=_Port("STRING"),
            Int=_Port("INT"),
            Boolean=_Port("BOOLEAN"),
            Float=_Port("FLOAT"),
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
        aiohttp.web = SimpleNamespace(json_response=lambda *a, **k: {})
        server = types.ModuleType("server")

        class _Routes:
            def get(self, _path):
                return lambda handler: handler

        server.PromptServer = SimpleNamespace(
            instance=SimpleNamespace(routes=_Routes())
        )

        self.package = f"save_zip_test_{uuid.uuid4().hex}"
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
            self.package, "nodes/io/save_zip.py"
        )
        self.SaveZip = self.module.SaveZip

    def execute(self, **kwargs):
        return asyncio.run(self.SaveZip.execute(**kwargs))

    def write(self, rel: str, data: bytes | str) -> Path:
        path = self.output_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, str):
            path.write_text(data, encoding="utf-8")
        else:
            path.write_bytes(data)
        return path

    def test_schema(self):
        schema = self.SaveZip.define_schema()
        self.assertEqual(schema["node_id"], "1hew_SaveZip")
        self.assertEqual(schema["display_name"], "Save Zip")
        self.assertTrue(schema["is_output_node"])
        input_ids = [port["id"] for port in schema["inputs"]]
        self.assertEqual(
            input_ids,
            ["source_path", "filename", "auto_increment", "compression_level"],
        )
        output_types = [port["type"] for port in schema["outputs"]]
        self.assertEqual(output_types, ["STRING", "INT"])

    def test_packs_files_and_directories_with_output_relative_names(self):
        self.write("images/a.txt", "A")
        self.write("images/sub/b.bin", b"\x00\x01B")
        self.write("notes.md", "N")
        self.write("__MACOSX/._a.txt", "junk")
        self.write("images/.hidden", "junk")
        self.write("Thumbs.db", "junk")
        notes_abs = str(self.output_dir / "notes.md")

        result = self.execute(
            source_path=f"images\n{notes_abs}\nimages",
            filename="zips/bundle",
            auto_increment=False,
            compression_level=6,
        )
        zip_path, count = result.values
        self.assertEqual(count, 3)
        self.assertEqual(Path(zip_path), self.output_dir / "zips" / "bundle.zip")

        with zipfile.ZipFile(zip_path) as zf:
            self.assertIsNone(zf.testzip())
            self.assertEqual(
                zf.namelist(),
                ["images/a.txt", "images/sub/b.bin", "notes.md"],
            )
            self.assertEqual(zf.read("images/a.txt"), b"A")
            self.assertEqual(zf.read("images/sub/b.bin"), b"\x00\x01B")
            self.assertEqual(zf.read("notes.md"), b"N")
            self.assertEqual(
                zf.getinfo("images/a.txt").compress_type,
                zipfile.ZIP_DEFLATED,
            )

    def test_auto_increment_and_zip_extension(self):
        self.write("a.txt", "A")
        first = self.execute(
            source_path="a.txt",
            filename="zips/bundle.zip",
            auto_increment=True,
        )
        second = self.execute(
            source_path="a.txt",
            filename="zips/bundle.zip",
            auto_increment=True,
        )
        self.assertEqual(Path(first.values[0]).name, "bundle_00001_.zip")
        self.assertEqual(Path(second.values[0]).name, "bundle_00002_.zip")

        fixed = self.execute(
            source_path="a.txt",
            filename="other/out.zip",
            auto_increment=False,
        )
        self.assertEqual(Path(fixed.values[0]), self.output_dir / "other" / "out.zip")

    def test_excludes_target_zip_and_deduplicates_sources(self):
        self.write("a.txt", "A")
        (self.output_dir / "bundle.zip").write_bytes(b"old zip")
        self.write("old.zip", b"old archive")

        result = self.execute(
            source_path=".\na.txt",
            filename="bundle",
            auto_increment=False,
        )
        zip_path, count = result.values
        self.assertEqual(count, 2)
        self.assertEqual(Path(zip_path), self.output_dir / "bundle.zip")
        with zipfile.ZipFile(zip_path) as zf:
            self.assertEqual(zf.namelist(), ["a.txt", "old.zip"])

    def test_unicode_members_and_empty_sources(self):
        self.write("中文/说明.txt", "内容")
        result = self.execute(
            source_path="中文",
            filename="zip/中文包",
            auto_increment=False,
        )
        zip_path, count = result.values
        self.assertEqual(count, 1)
        self.assertEqual(Path(zip_path).name, "中文包.zip")
        with zipfile.ZipFile(zip_path) as zf:
            self.assertEqual(zf.namelist(), ["中文/说明.txt"])
            self.assertEqual(zf.read("中文/说明.txt").decode("utf-8"), "内容")
            self.assertTrue(zf.getinfo("中文/说明.txt").flag_bits & 0x800)

        empty = self.execute(source_path="", filename="zip/empty")
        self.assertEqual(empty.values, ("", 0))
        self.assertFalse((self.output_dir / "zip" / "empty.zip").exists())

        self.write("hidden_only/.secret", "x")
        hidden_only = self.execute(
            source_path="hidden_only",
            filename="zip/hidden",
            auto_increment=False,
        )
        self.assertEqual(hidden_only.values, ("", 0))
        self.assertFalse((self.output_dir / "zip" / "hidden.zip").exists())

    def test_compression_level_zero_uses_stored(self):
        self.write("a.bin", b"A" * 1024)
        result = self.execute(
            source_path="a.bin",
            filename="zips/stored",
            auto_increment=False,
            compression_level=0,
        )
        with zipfile.ZipFile(result.values[0]) as zf:
            self.assertEqual(
                zf.getinfo("a.bin").compress_type,
                zipfile.ZIP_STORED,
            )

    def test_member_limit(self):
        self.write("a.txt", "A")
        self.write("b.txt", "B")
        with patch.object(self.module, "MAX_ARCHIVE_MEMBERS", 1):
            with self.assertRaises(ValueError):
                self.execute(
                    source_path=".",
                    filename="zips/limited",
                    auto_increment=False,
                )

    def test_rejects_sources_and_targets_outside_output(self):
        outside = self.root / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        self.write("a.txt", "A")

        for source_path in ("../outside.txt", str(outside), "missing.txt"):
            with self.subTest(source_path=source_path):
                with self.assertRaises(ValueError):
                    self.execute(source_path=source_path, filename="zips/x")

        with self.assertRaises(ValueError):
            self.execute(
                source_path="a.txt",
                filename=str(self.root / "outside.zip"),
                auto_increment=False,
            )

        safe = self.execute(
            source_path="a.txt",
            filename="../escape",
            auto_increment=False,
        )
        self.assertEqual(
            Path(safe.values[0]),
            self.output_dir / "escape.zip",
        )

    def test_absolute_source_inside_output_is_allowed(self):
        self.write("a.txt", "A")
        result = self.execute(
            source_path=str(self.output_dir / "a.txt"),
            filename="zips/abs",
            auto_increment=False,
        )
        self.assertEqual(result.values[1], 1)


    def test_source_path_list_packs_into_one_zip(self):
        self.write("images/a.txt", "A")
        self.write("notes.md", "N")
        result = self.execute(
            source_path=["images", "notes.md"],
            filename="zips/list",
            auto_increment=False,
            compression_level=6,
        )
        zip_path, count = result.values
        self.assertEqual(count, 2)
        self.assertEqual(Path(zip_path), self.output_dir / "zips" / "list.zip")
        with zipfile.ZipFile(zip_path) as zf:
            self.assertEqual(zf.namelist(), ["images/a.txt", "notes.md"])

    def test_empty_source_path_list_is_noop(self):
        result = self.execute(source_path=[], filename="zips/empty")
        self.assertEqual(result.values, ("", 0))
        self.assertEqual(list(self.output_dir.iterdir()), [])

    def test_none_wrapped_source_path_is_noop(self):
        result = self.execute(source_path=(None,))
        self.assertEqual(result.values, ("", 0))

    def test_wrapped_widget_inputs_are_unwrapped(self):
        self.write("a.txt", "A")
        result = self.execute(
            source_path=["a.txt"],
            filename=["zips/wrapped"],
            auto_increment=[False],
            compression_level=[0],
        )
        zip_path, count = result.values
        self.assertEqual(count, 1)
        self.assertEqual(Path(zip_path).name, "wrapped.zip")
        with zipfile.ZipFile(zip_path) as zf:
            self.assertEqual(zf.getinfo("a.txt").compress_type, zipfile.ZIP_STORED)

if __name__ == "__main__":
    unittest.main()
