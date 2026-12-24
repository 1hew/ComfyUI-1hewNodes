"""Unit tests for utils/_archive_io.py: safe ZIP listing and caching."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import stat
import sys
import tempfile
import types
import unittest
import unittest.mock
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parents[1]


def _load_archive_module():
    path = ROOT / "utils" / "_archive_io.py"
    spec = importlib.util.spec_from_file_location("archive_io_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


archive_io = _load_archive_module()


def _write_zip(path, members, *, symlinks=()):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            if isinstance(data, str):
                data = data.encode("utf-8")
            zf.writestr(name, data)
        for name in symlinks:
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, b"target")


class ArchivePathTests(unittest.TestCase):
    def test_normalize_member_path(self):
        self.assertEqual(archive_io.normalize_member_path("a//b/./c.png"), "a/b/c.png")
        self.assertEqual(archive_io.normalize_member_path(r"dir\sub\a.png"), "dir/sub/a.png")

    def test_rejects_traversal_and_absolute_paths(self):
        for bad in (
            "../evil.txt",
            "a/../../evil.txt",
            "/etc/passwd",
            r"C:\evil.txt",
            "a:b",
            "",
            ".",
            ".. ",
            "dir/a.",
            "dir/a /b",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(archive_io.ArchiveError):
                    archive_io.normalize_member_path(bad)

    def test_spec_split_and_join(self):
        joined = archive_io.join_archive_spec("/tmp/a.zip", r"dir\b.png")
        self.assertTrue(archive_io.is_archive_spec(joined))
        archive, member = archive_io.split_archive_spec(joined)
        self.assertEqual(os.path.abspath(archive), os.path.abspath("/tmp/a.zip"))
        self.assertEqual(member, "dir/b.png")
        self.assertEqual(archive_io.archive_member_basename(joined), "b.png")

        ordinary = "C:/folder::name/file.png"
        self.assertEqual(archive_io.split_archive_spec(ordinary), (ordinary, ""))
        self.assertFalse(archive_io.is_archive_spec(ordinary))

        with self.assertRaises(archive_io.ArchiveError):
            archive_io.split_archive_spec("/tmp/a.zip::../evil.txt")

    def test_is_archive_path(self):
        self.assertTrue(archive_io.is_archive_path("input/test.zip"))
        self.assertTrue(archive_io.is_archive_path("input/test.ZIP"))
        self.assertFalse(archive_io.is_archive_path("input/test.png"))

    def test_decode_legacy_zip_names(self):
        gbk_name = "中文.txt"
        raw = gbk_name.encode("gbk")
        legacy = SimpleNamespace(filename=raw.decode("cp437"), flag_bits=0)
        self.assertEqual(archive_io._decode_member_name(legacy), gbk_name)

        utf8_raw = gbk_name.encode("utf-8")
        legacy_utf8 = SimpleNamespace(filename=utf8_raw.decode("cp437"), flag_bits=0)
        self.assertEqual(archive_io._decode_member_name(legacy_utf8), gbk_name)

        flagged = SimpleNamespace(filename=gbk_name, flag_bits=0x800)
        self.assertEqual(archive_io._decode_member_name(flagged), gbk_name)

    def test_hidden_member_rules(self):
        hidden = (
            "__MACOSX/a.png",
            "folder/__MACOSX/b.png",
            ".hidden/a.png",
            "folder/.DS_Store",
            "folder/Thumbs.db",
            "folder/desktop.ini",
            "folder/CON.txt",
        )
        for name in hidden:
            with self.subTest(name=name):
                self.assertTrue(archive_io._is_hidden_member(name))
        self.assertFalse(archive_io._is_hidden_member("folder/a.png"))

    def test_encrypted_member_detection(self):
        self.assertTrue(
            archive_io._is_encrypted_member(
                SimpleNamespace(flag_bits=0x1, compress_type=zipfile.ZIP_DEFLATED)
            )
        )
        self.assertTrue(
            archive_io._is_encrypted_member(
                SimpleNamespace(flag_bits=0, compress_type=99)
            )
        )
        self.assertFalse(
            archive_io._is_encrypted_member(
                SimpleNamespace(flag_bits=0x800, compress_type=zipfile.ZIP_DEFLATED)
            )
        )

    def test_sanitize_archive_filename(self):
        self.assertEqual(archive_io.sanitize_archive_filename("../evil.zip"), "evil.zip")
        self.assertEqual(archive_io.sanitize_archive_filename("a b!.ZIP"), "a_b.zip")
        self.assertEqual(archive_io.sanitize_archive_filename("noext"), "noext.zip")
        self.assertEqual(archive_io.sanitize_archive_filename("中文.zip"), "archive.zip")
        self.assertEqual(archive_io.sanitize_archive_filename("CON.zip"), "archive.zip")


class ArchiveReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.zip_path = self.root / "sample.zip"
        _write_zip(
            self.zip_path,
            [
                ("B.JPG", b"upper"),
                ("a.png", b"lower"),
                ("sub/c.png", b"nested"),
                ("sub/a.txt", b"text"),
                ("__MACOSX/._a.png", b"junk"),
                (".hidden.png", b"junk"),
                ("Thumbs.db", b"junk"),
                ("../evil.txt", b"junk"),
                ("dup.txt", b"first"),
                ("dup.txt", b"second"),
            ],
            symlinks=("sub/link.png",),
        )
        self.cache_patcher = unittest.mock.patch.object(
            archive_io, "_get_temp_directory", return_value=str(self.root / "cache")
        )
        self.cache_patcher.start()
        self.addCleanup(self.cache_patcher.stop)

    def test_entries_filter_sort_and_skip_unsafe(self):
        with archive_io.ArchiveReader(self.zip_path) as reader:
            names = [entry.rel_path for entry in reader.entries_for({".png", ".jpg"})]
            self.assertEqual(names, ["a.png", "B.JPG", "sub/c.png"])

            root_only = [entry.rel_path for entry in reader.entries_for({".png"}, False)]
            self.assertEqual(root_only, ["a.png"])

            self.assertIsNone(reader.find_entry("../evil.txt"))
            self.assertIsNone(reader.find_entry("sub/link.png"))
            self.assertEqual(reader.get_entry("dup.txt").info.file_size, 5)
            reasons = {name: reason for name, reason in reader.skipped}
            self.assertIn("../evil.txt", reasons)
            self.assertIn("sub/link.png", reasons)
            self.assertIn("dup.txt", reasons)

    def test_read_bytes_and_limits(self):
        with archive_io.ArchiveReader(self.zip_path) as reader:
            self.assertEqual(reader.read_bytes("sub/a.txt"), b"text")
            with self.assertRaises(archive_io.ArchiveError):
                reader.read_bytes("sub/a.txt", limit=2)
            reader._budget_remaining = 2
            with self.assertRaises(archive_io.ArchiveError):
                reader.read_bytes("sub/a.txt")

    def test_materialize_cache_and_siblings(self):
        with archive_io.ArchiveReader(self.zip_path) as reader:
            entry = reader.get_entry("sub/c.png")
            target = reader.materialize(entry)
            target_path = Path(target)
            self.assertTrue(target_path.is_file())
            self.assertEqual(target_path.read_bytes(), b"nested")
            self.assertEqual(target_path.name, "c.png")
            self.assertIn("1hew_archive_cache", target_path.parts)

            siblings = reader.materialize_siblings(
                entry, ["sub/a.txt", "missing.txt"]
            )
            self.assertEqual(len(siblings), 1)
            sibling_path = Path(siblings[0])
            self.assertEqual(sibling_path.parent, target_path.parent)
            self.assertEqual(sibling_path.read_bytes(), b"text")

            old_mtime = 1_000_000_000
            os.utime(target_path, (old_mtime, old_mtime))
            again = reader.materialize(entry)
            self.assertEqual(again, target)
            self.assertEqual(int(os.path.getmtime(target_path)), old_mtime)

    def test_materialize_media_path_and_fingerprint(self):
        spec = archive_io.join_archive_spec(str(self.zip_path), "a.png")
        materialized = archive_io.materialize_media_path(spec)
        self.assertTrue(os.path.isfile(materialized))
        self.assertEqual(Path(materialized).read_bytes(), b"lower")
        self.assertEqual(archive_io.materialize_media_path("/tmp/plain.png"), "/tmp/plain.png")

        fp1 = archive_io.archive_fingerprint(str(self.zip_path))
        self.assertTrue(fp1)
        os.utime(self.zip_path, (1_000_000_000, 1_000_000_000))
        fp2 = archive_io.archive_fingerprint(str(self.zip_path))
        self.assertNotEqual(fp1, fp2)

    def test_bad_zip_raises(self):
        bad = self.root / "bad.zip"
        bad.write_bytes(b"not a zip")
        with self.assertRaises(archive_io.ArchiveError):
            with archive_io.ArchiveReader(bad) as reader:
                _ = reader.entries

    def test_prune_archive_cache(self):
        cache_root = self.root / "prune_root"
        old_dir = cache_root / "old"
        new_dir = cache_root / "new"
        old_dir.mkdir(parents=True)
        new_dir.mkdir(parents=True)
        old_time = 1_000_000_000
        os.utime(old_dir, (old_time, old_time))
        removed = archive_io.prune_archive_cache(
            max_age_seconds=60, cache_root=str(cache_root)
        )
        self.assertEqual(removed, 1)
        self.assertFalse(old_dir.exists())
        self.assertTrue(new_dir.exists())

    def test_entries_for_rejects_member_count_limit(self):
        many = self.root / "many.zip"
        with zipfile.ZipFile(many, "w") as zf:
            for i in range(3):
                zf.writestr(f"f{i}.txt", b"x")
        with unittest.mock.patch.object(archive_io, "MAX_ARCHIVE_MEMBERS", 2):
            with self.assertRaises(archive_io.ArchiveError):
                with archive_io.ArchiveReader(many) as reader:
                    _ = reader.entries

    def test_list_archive_entries_helper(self):
        entries = archive_io.list_archive_entries(str(self.zip_path), {".txt"})
        self.assertEqual([e.rel_path for e in entries], ["dup.txt", "sub/a.txt"])


class _FakeField:
    def __init__(self, filename, data, chunk_size=64):
        self.filename = filename
        self._chunks = [
            data[i:i + chunk_size] for i in range(0, len(data), chunk_size)
        ]

    async def read_chunk(self, size=64):
        return self._chunks.pop(0) if self._chunks else b""


class _FakeMultipart:
    def __init__(self, fields):
        self._fields = list(fields)

    async def next(self):
        return self._fields.pop(0) if self._fields else None


class _FakeRequest:
    def __init__(self, fields, content_length=0):
        self._fields = fields
        self.headers = {"Content-Length": str(content_length)}

    async def multipart(self):
        return _FakeMultipart(self._fields)


class ArchiveUploadRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input_dir = self.root / "input"
        self.input_dir.mkdir()
        self.handlers = {}

        folders = types.ModuleType("folder_paths")
        folders.get_input_directory = lambda: str(self.input_dir)
        folders.get_temp_directory = lambda: str(self.root)
        aiohttp = types.ModuleType("aiohttp")
        aiohttp.web = SimpleNamespace(
            json_response=lambda data=None, status=200, **kwargs: {
                "data": data,
                "status": status,
            }
        )
        server = types.ModuleType("server")

        class _Routes:
            def __init__(self, handlers):
                self.handlers = handlers

            def post(self, path):
                def decorator(handler):
                    self.handlers[path] = handler
                    return handler

                return decorator

        server.PromptServer = SimpleNamespace(
            instance=SimpleNamespace(routes=_Routes(self.handlers))
        )
        self.sys_modules_patch = unittest.mock.patch.dict(
            sys.modules,
            {
                "folder_paths": folders,
                "aiohttp": aiohttp,
                "server": server,
            },
        )
        self.sys_modules_patch.start()
        self.addCleanup(self.sys_modules_patch.stop)

        self.installed_patch = unittest.mock.patch.object(
            archive_io, "_ARCHIVE_UPLOAD_ROUTE_INSTALLED", False
        )
        self.installed_patch.start()
        self.addCleanup(self.installed_patch.stop)
        archive_io._install_archive_upload_route()
        self.handler = self.handlers.get("/1hew/upload_archive")
        self.assertIsNotNone(self.handler)

    def _zip_bytes(self):
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("a.txt", b"hello")
        return buffer.getvalue()

    def test_valid_upload_saves_zip(self):
        data = self._zip_bytes()
        response = asyncio.run(
            self.handler(
                _FakeRequest(
                    [_FakeField("bundle name.zip", data)],
                    content_length=len(data),
                )
            )
        )
        self.assertEqual(response["status"], 200)
        body = response["data"]
        self.assertEqual(body["count"], 1)
        self.assertTrue(Path(body["path"]).is_file())
        self.assertTrue(body["path"].startswith(str(self.input_dir.resolve())))
        self.assertEqual(Path(body["path"]).name, "bundle_name.zip")

    def test_invalid_zip_is_rejected(self):
        response = asyncio.run(
            self.handler(_FakeRequest([_FakeField("bad.zip", b"not a zip")]))
        )
        self.assertEqual(response["status"], 400)
        uploads = self.input_dir / "1hew_uploads_archives"
        self.assertFalse(uploads.exists() and any(uploads.iterdir()))

    def test_content_length_limit_is_rejected_early(self):
        old_limit = archive_io.MAX_ARCHIVE_UPLOAD_BYTES
        self.addCleanup(setattr, archive_io, "MAX_ARCHIVE_UPLOAD_BYTES", old_limit)
        archive_io.MAX_ARCHIVE_UPLOAD_BYTES = 8
        response = asyncio.run(
            self.handler(_FakeRequest([], content_length=9))
        )
        self.assertEqual(response["status"], 413)

    def test_stream_limit_enforced_without_content_length(self):
        old_limit = archive_io.MAX_ARCHIVE_UPLOAD_BYTES
        self.addCleanup(setattr, archive_io, "MAX_ARCHIVE_UPLOAD_BYTES", old_limit)
        archive_io.MAX_ARCHIVE_UPLOAD_BYTES = 8
        response = asyncio.run(
            self.handler(
                _FakeRequest([_FakeField("big.zip", b"x" * 32)], content_length=0)
            )
        )
        self.assertEqual(response["status"], 413)
        uploads = self.input_dir / "1hew_uploads_archives"
        self.assertFalse(uploads.exists() and any(uploads.iterdir()))


if __name__ == "__main__":
    unittest.main()
