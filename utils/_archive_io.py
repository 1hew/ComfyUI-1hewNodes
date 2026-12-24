"""Shared ZIP archive helpers for 1hewNodes io loaders.

A .zip is treated as a read-only folder: members are listed with the same
extension/sorting rules as ordinary folders, and only the members a node
actually needs are materialised into a temp cache when a real file path is
required (Pillow sidecar masks, ffmpeg/ffprobe, psd-tools, preview routes).

This module is a library helper, not a node.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import tempfile
import time
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass
from typing import Iterable, Optional

ARCHIVE_EXTENSIONS = {".zip"}
ARCHIVE_CACHE_DIR = "1hew_archive_cache"
SPEC_SEPARATOR = "::"

MAX_ARCHIVE_MEMBERS = 8192
MAX_ENTRY_BYTES = 512 * 1024 * 1024
MAX_TOTAL_READ_BYTES = 2 * 1024 * 1024 * 1024
MAX_TEXT_BYTES = 32 * 1024 * 1024
CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
CACHE_PRUNE_INTERVAL_SECONDS = 60 * 60

_IGNORED_BASENAMES = {".ds_store", "thumbs.db", "desktop.ini"}
_READ_CHUNK_SIZE = 1024 * 1024
_WINDOWS_RESERVED_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}
_LAST_CACHE_PRUNE = 0.0


class ArchiveError(RuntimeError):
    """Raised when an archive cannot be read safely."""


def is_archive_path(path: str) -> bool:
    raw = str(path or "").strip().strip('"').strip("'")
    if not raw:
        return False
    prefix = raw
    if SPEC_SEPARATOR in raw:
        prefix, _member = raw.rsplit(SPEC_SEPARATOR, 1)
    return bool(prefix) and os.path.splitext(prefix)[1].lower() in ARCHIVE_EXTENSIONS


def split_archive_spec(path: str) -> tuple[str, str]:
    """Split ``archive.zip::member`` into ``(archive, member)``.

    Only splits when the left side ends with a .zip extension so ordinary
    paths containing ``::`` keep working. Raises ArchiveError when the member
    path itself is unsafe.
    """
    raw = str(path or "").strip().strip('"').strip("'")
    if SPEC_SEPARATOR in raw:
        prefix, member = raw.rsplit(SPEC_SEPARATOR, 1)
        if prefix and os.path.splitext(prefix)[1].lower() in ARCHIVE_EXTENSIONS:
            return prefix, normalize_member_path(member)
    return raw, ""


def join_archive_spec(archive_path: str, member_path: str) -> str:
    return f"{os.path.abspath(archive_path)}{SPEC_SEPARATOR}{normalize_member_path(member_path)}"


def is_archive_spec(path: str) -> bool:
    raw = str(path or "").strip().strip('"').strip("'")
    if SPEC_SEPARATOR not in raw:
        return False
    prefix, _member = raw.rsplit(SPEC_SEPARATOR, 1)
    return bool(prefix) and os.path.splitext(prefix)[1].lower() in ARCHIVE_EXTENSIONS


def archive_member_basename(path: str) -> str:
    """Return the basename for both ordinary paths and archive specs."""
    raw = str(path or "").strip().strip('"').strip("'")
    if is_archive_spec(raw):
        try:
            _archive, member = split_archive_spec(raw)
            return member.rsplit("/", 1)[-1]
        except ArchiveError:
            raw = raw.rsplit(SPEC_SEPARATOR, 1)[-1].replace("\\", "/")
    return os.path.basename(raw)


def normalize_member_path(name: str) -> str:
    raw = str(name or "").replace("\\", "/").strip()
    if not raw or "\x00" in raw:
        raise ArchiveError("压缩包成员路径为空或非法")

    drive, _tail = os.path.splitdrive(raw)
    if drive or raw.startswith("/") or os.path.isabs(raw):
        raise ArchiveError(f"压缩包成员使用了绝对路径: {name!r}")

    parts: list[str] = []
    for part in raw.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            raise ArchiveError(f"压缩包成员路径包含 '..': {name!r}")
        if part.endswith((" ", ".")):
            raise ArchiveError(f"压缩包成员路径含有 Windows 非法结尾: {name!r}")
        if ":" in part:
            raise ArchiveError(f"压缩包成员路径包含冒号: {name!r}")
        parts.append(part)

    if not parts:
        raise ArchiveError(f"压缩包成员路径非法: {name!r}")

    return "/".join(parts)


def _decode_member_name(info: zipfile.ZipInfo) -> str:
    name = info.filename or ""
    if info.flag_bits & 0x800:
        return name
    try:
        raw = name.encode("cp437")
    except UnicodeEncodeError:
        return name
    for encoding in ("utf-8", "gb18030"):
        try:
            decoded = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        if decoded:
            return decoded
    return name


def _is_hidden_member(rel_path: str) -> bool:
    parts = rel_path.split("/")
    if any(part.casefold() == "__macosx" for part in parts):
        return True
    if any(part.startswith(".") for part in parts):
        return True
    basename = parts[-1]
    if basename.casefold() in _IGNORED_BASENAMES:
        return True
    for part in parts:
        stem = os.path.splitext(part)[0].casefold()
        if stem in _WINDOWS_RESERVED_NAMES:
            return True
    return False


def is_ignored_archive_member(rel_path: str) -> bool:
    """Whether a member path should be skipped by archive listing/writing."""
    try:
        normalized = normalize_member_path(rel_path)
    except ArchiveError:
        return True
    return _is_hidden_member(normalized)


def _is_symlink_member(info: zipfile.ZipInfo) -> bool:
    try:
        mode = (int(info.external_attr) >> 16) & 0xFFFF
        return bool(mode) and stat.S_ISLNK(mode)
    except Exception:
        return False


def _is_encrypted_member(info: zipfile.ZipInfo) -> bool:
    return bool(info.flag_bits & 0x1) or int(info.compress_type) == 99


def _get_temp_directory() -> str:
    try:
        import folder_paths

        temp_dir = folder_paths.get_temp_directory()
        if temp_dir:
            return temp_dir
    except Exception:
        pass
    return tempfile.gettempdir()


def _cache_root() -> str:
    return os.path.join(_get_temp_directory(), ARCHIVE_CACHE_DIR)


def _touch_dir(path: str) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def prune_archive_cache(
    max_age_seconds: float = CACHE_TTL_SECONDS,
    cache_root: Optional[str] = None,
) -> int:
    """Remove stale archive cache directories. Best effort, returns count."""
    root = cache_root or _cache_root()
    if not os.path.isdir(root):
        return 0
    now = time.time()
    removed = 0
    try:
        entries = list(os.scandir(root))
    except OSError:
        return 0
    for item in entries:
        if not item.is_dir(follow_symlinks=False):
            continue
        try:
            if now - item.stat(follow_symlinks=False).st_mtime > max_age_seconds:
                shutil.rmtree(item.path, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def _maybe_prune_cache() -> None:
    global _LAST_CACHE_PRUNE
    now = time.time()
    if now - _LAST_CACHE_PRUNE < CACHE_PRUNE_INTERVAL_SECONDS:
        return
    _LAST_CACHE_PRUNE = now
    try:
        prune_archive_cache()
    except Exception:
        pass


@dataclass(frozen=True)
class ArchiveEntry:
    archive_path: str
    rel_path: str
    info: zipfile.ZipInfo
    size: int

    @property
    def extension(self) -> str:
        return os.path.splitext(self.rel_path)[1].lower()

    @property
    def basename(self) -> str:
        return self.rel_path.rsplit("/", 1)[-1]

    @property
    def spec(self) -> str:
        return f"{self.archive_path}{SPEC_SEPARATOR}{self.rel_path}"


class ArchiveReader:
    """Open a zip, enumerate safe readable members and extract on demand."""

    def __init__(self, archive_path: str):
        raw = str(archive_path or "").strip().strip('"').strip("'")
        if not raw:
            raise ArchiveError("压缩包路径为空")
        self.archive_path = os.path.abspath(raw)
        if not os.path.isfile(self.archive_path):
            raise ArchiveError(f"找不到压缩包: {raw}")
        if os.path.splitext(self.archive_path)[1].lower() not in ARCHIVE_EXTENSIONS:
            raise ArchiveError(f"不支持的压缩包格式: {raw}")
        try:
            st = os.stat(self.archive_path)
        except OSError as exc:
            raise ArchiveError(f"无法读取压缩包信息: {raw} ({exc})") from exc
        self._mtime_ns = int(st.st_mtime_ns)
        self._mtime = float(st.st_mtime)
        self._size = int(st.st_size)
        identity = (
            f"{os.path.normcase(os.path.realpath(self.archive_path))}"
            f"|{self._mtime_ns}|{self._size}"
        )
        self.archive_key = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]
        self._zf: Optional[zipfile.ZipFile] = None
        self._all_entries: Optional[list[ArchiveEntry]] = None
        self._by_rel: Optional[dict[str, ArchiveEntry]] = None
        self._budget_remaining = MAX_TOTAL_READ_BYTES
        self.skipped: list[tuple[str, str]] = []
        _maybe_prune_cache()

    def __enter__(self) -> "ArchiveReader":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def open(self) -> None:
        if self._zf is not None:
            return
        try:
            self._zf = zipfile.ZipFile(self.archive_path, "r")
        except zipfile.BadZipFile as exc:
            raise ArchiveError(f"ZIP 文件损坏或格式不正确: {self.archive_path}") from exc
        except OSError as exc:
            raise ArchiveError(f"无法打开 ZIP: {self.archive_path} ({exc})") from exc

    def close(self) -> None:
        if self._zf is not None:
            try:
                self._zf.close()
            finally:
                self._zf = None

    def _ensure_entries(self) -> None:
        if self._all_entries is not None:
            return
        self.open()
        assert self._zf is not None
        infos = self._zf.infolist()
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            raise ArchiveError(
                f"压缩包成员数 {len(infos)} 超过上限 {MAX_ARCHIVE_MEMBERS}: "
                f"{self.archive_path}"
            )
        file_infos = [info for info in infos if not info.is_dir()]

        all_entries: list[ArchiveEntry] = []
        by_rel: dict[str, ArchiveEntry] = {}
        skipped: list[tuple[str, str]] = []
        for info in file_infos:
            raw_name = _decode_member_name(info)
            if info.is_dir() or not raw_name or raw_name.endswith("/"):
                continue
            try:
                rel = normalize_member_path(unicodedata.normalize("NFC", raw_name))
            except ArchiveError as exc:
                skipped.append((raw_name, str(exc)))
                continue
            if _is_hidden_member(rel):
                continue
            if _is_encrypted_member(info):
                skipped.append((rel, "加密成员不支持"))
                continue
            if _is_symlink_member(info):
                skipped.append((rel, "符号链接成员不支持"))
                continue
            if rel in by_rel:
                skipped.append((rel, "重复成员名，已忽略后续条目"))
                continue
            try:
                size = max(0, int(info.file_size or 0))
            except Exception:
                size = 0
            entry = ArchiveEntry(
                archive_path=self.archive_path,
                rel_path=rel,
                info=info,
                size=size,
            )
            all_entries.append(entry)
            by_rel[rel] = entry

        self._all_entries = all_entries
        self._by_rel = by_rel
        self.skipped = skipped

    @property
    def entries(self) -> list[ArchiveEntry]:
        self._ensure_entries()
        assert self._all_entries is not None
        return list(self._all_entries)

    def get_entry(self, rel_path: str) -> ArchiveEntry:
        self._ensure_entries()
        assert self._by_rel is not None
        try:
            key = normalize_member_path(str(rel_path or ""))
        except ArchiveError:
            raise
        entry = self._by_rel.get(key)
        if entry is None:
            if any(name == key or name == str(rel_path) for name, _why in self.skipped):
                reason = next(
                    (why for name, why in self.skipped if name == key or name == str(rel_path)),
                    "成员不可用",
                )
                raise ArchiveError(f"压缩包成员不可用: {key} ({reason})")
            raise ArchiveError(f"压缩包中不存在成员: {key}")
        return entry

    def find_entry(self, rel_path: str) -> Optional[ArchiveEntry]:
        try:
            return self.get_entry(rel_path)
        except ArchiveError:
            return None

    def entries_for(
        self,
        extensions: Iterable[str],
        include_subdir: bool = True,
    ) -> list[ArchiveEntry]:
        normalized_exts = {
            str(ext).lower() if str(ext).startswith(".") else f".{str(ext).lower()}"
            for ext in extensions
        }
        self._ensure_entries()
        assert self._all_entries is not None
        result: list[ArchiveEntry] = []
        for entry in self._all_entries:
            if not include_subdir and "/" in entry.rel_path:
                continue
            ext = entry.extension
            if ext not in normalized_exts:
                continue
            result.append(entry)
        result.sort(key=lambda e: (e.rel_path.casefold(), e.rel_path))
        return result

    def _charge_budget(self, amount: int) -> None:
        if amount > self._budget_remaining:
            raise ArchiveError(
                f"压缩包读取超过总量上限 {MAX_TOTAL_READ_BYTES} 字节: "
                f"{self.archive_path}"
            )
        self._budget_remaining -= amount

    def _open_member(self, entry: ArchiveEntry):
        self.open()
        assert self._zf is not None
        if _is_encrypted_member(entry.info):
            raise ArchiveError(f"压缩包成员已加密，无法读取: {entry.rel_path}")
        declared = max(0, int(entry.info.file_size or 0))
        if declared > MAX_ENTRY_BYTES:
            raise ArchiveError(
                f"压缩包成员解压后大小 {declared} 超过上限 {MAX_ENTRY_BYTES}: "
                f"{entry.rel_path}"
            )
        try:
            return self._zf.open(entry.info, "r")
        except (RuntimeError, NotImplementedError, zipfile.BadZipFile) as exc:
            raise ArchiveError(f"无法读取压缩包成员 {entry.rel_path}: {exc}") from exc

    def read_bytes(
        self,
        entry_or_rel: ArchiveEntry | str,
        *,
        limit: int = MAX_ENTRY_BYTES,
    ) -> bytes:
        entry = (
            entry_or_rel
            if isinstance(entry_or_rel, ArchiveEntry)
            else self.get_entry(entry_or_rel)
        )
        effective_limit = min(int(limit), MAX_ENTRY_BYTES)
        declared = max(0, int(entry.info.file_size or 0))
        if declared > effective_limit:
            raise ArchiveError(
                f"压缩包成员大小超过上限 {effective_limit}: {entry.rel_path}"
            )
        chunks: list[bytes] = []
        total = 0
        try:
            with self._open_member(entry) as stream:
                while True:
                    chunk = stream.read(min(_READ_CHUNK_SIZE, effective_limit - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > effective_limit:
                        raise ArchiveError(
                            f"压缩包成员实际解压大小超过上限 {effective_limit}: "
                            f"{entry.rel_path}"
                        )
                    self._charge_budget(len(chunk))
                    chunks.append(chunk)
        except ArchiveError:
            raise
        except (
            RuntimeError,
            NotImplementedError,
            zipfile.BadZipFile,
            zlib.error,
            OSError,
            EOFError,
        ) as exc:
            raise ArchiveError(f"读取压缩包成员失败 {entry.rel_path}: {exc}") from exc
        return b"".join(chunks)

    def _member_cache_dir(self, entry: ArchiveEntry) -> str:
        member_key = hashlib.sha256(entry.rel_path.encode("utf-8")).hexdigest()[:16]
        return os.path.join(_cache_root(), self.archive_key, member_key)

    def _safe_cache_target(self, cache_dir: str, filename: str) -> str:
        root = os.path.realpath(_cache_root())
        target = os.path.abspath(os.path.join(cache_dir, filename))
        target_real = os.path.realpath(target)
        try:
            if os.path.commonpath((root, target_real)) != root:
                raise ArchiveError(f"缓存路径越界: {filename}")
        except ValueError as exc:
            raise ArchiveError(f"缓存路径越界: {filename}") from exc
        if os.path.islink(target):
            raise ArchiveError(f"缓存路径是符号链接: {target}")
        return target

    def _write_entry_file(
        self,
        entry: ArchiveEntry,
        target: str,
        effective_limit: int,
    ) -> str:
        parent = os.path.dirname(target) or os.curdir
        os.makedirs(parent, exist_ok=True)
        tmp_path = f"{target}.{time.time_ns()}.{os.getpid()}.tmp"
        total = 0
        try:
            with self._open_member(entry) as stream:
                with open(tmp_path, "wb") as out:
                    while True:
                        chunk = stream.read(_READ_CHUNK_SIZE)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > effective_limit:
                            raise ArchiveError(
                                f"压缩包成员实际解压大小超过上限 {effective_limit}: "
                                f"{entry.rel_path}"
                            )
                        self._charge_budget(len(chunk))
                        out.write(chunk)
            os.replace(tmp_path, target)
            try:
                os.utime(target, ns=(self._mtime_ns, self._mtime_ns))
            except OSError:
                pass
            return target
        except ArchiveError:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
        except (
            RuntimeError,
            NotImplementedError,
            zipfile.BadZipFile,
            zlib.error,
            OSError,
            EOFError,
        ) as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise ArchiveError(f"解压压缩包成员失败 {entry.rel_path}: {exc}") from exc

    def materialize(
        self,
        entry_or_rel: ArchiveEntry | str,
        *,
        limit: int = MAX_ENTRY_BYTES,
        target_dir: Optional[str] = None,
    ) -> str:
        entry = (
            entry_or_rel
            if isinstance(entry_or_rel, ArchiveEntry)
            else self.get_entry(entry_or_rel)
        )
        cache_dir = target_dir or self._member_cache_dir(entry)
        filename = entry.basename
        target = self._safe_cache_target(cache_dir, filename)
        if os.path.isfile(target):
            try:
                if not os.path.islink(target):
                    expected = max(0, int(entry.info.file_size or 0))
                    if expected <= 0 or os.path.getsize(target) == expected:
                        _touch_dir(cache_dir)
                        _touch_dir(os.path.dirname(cache_dir))
                        return target
            except OSError:
                pass

        effective_limit = min(int(limit), MAX_ENTRY_BYTES)
        declared = max(0, int(entry.info.file_size or 0))
        if declared > effective_limit:
            raise ArchiveError(
                f"压缩包成员大小超过上限 {effective_limit}: {entry.rel_path}"
            )
        os.makedirs(cache_dir, exist_ok=True)
        _touch_dir(cache_dir)
        _touch_dir(os.path.dirname(cache_dir))
        return self._write_entry_file(entry, target, effective_limit)

    def extraction_root(self) -> str:
        return os.path.join(_cache_root(), self.archive_key, "extracted")

    def _safe_tree_target(
        self,
        root_abs: str,
        root_real: str,
        rel_path: str,
    ) -> str:
        normalized = normalize_member_path(rel_path)
        target = os.path.abspath(
            os.path.join(root_abs, normalized.replace("/", os.sep))
        )
        try:
            if os.path.commonpath((root_abs, target)) != root_abs:
                raise ArchiveError(f"解压路径越界: {normalized}")
            target_real = os.path.realpath(target)
            if os.path.commonpath((root_real, target_real)) != root_real:
                raise ArchiveError(f"解压路径越界: {normalized}")
        except ValueError as exc:
            raise ArchiveError(f"解压路径越界: {normalized}") from exc
        if os.path.islink(target):
            raise ArchiveError(f"解压目标是符号链接: {normalized}")
        return target

    def extract_all(
        self,
        entries: Optional[Iterable[ArchiveEntry]] = None,
        *,
        limit: int = MAX_ENTRY_BYTES,
    ) -> tuple[str, list[str]]:
        """Extract safe readable members under a stable cache tree.

        Relative member paths are preserved. Existing files with the same
        declared size are reused, and case-insensitive or file/directory
        conflicts keep the first deterministic entry and skip the later one.
        Returns ``(extraction_root, extracted_file_paths)``.
        """
        target_entries = list(self.entries if entries is None else entries)
        cache_root_abs = os.path.abspath(_cache_root())
        try:
            os.makedirs(cache_root_abs, exist_ok=True)
        except OSError as exc:
            raise ArchiveError(f"无法创建解压缓存目录: {exc}") from exc
        cache_root_real = os.path.realpath(cache_root_abs)
        archive_dir = os.path.abspath(
            os.path.join(cache_root_abs, self.archive_key)
        )
        root_abs = os.path.join(archive_dir, "extracted")
        for candidate in (archive_dir, root_abs):
            if os.path.islink(candidate):
                raise ArchiveError(f"解压缓存路径是符号链接: {candidate}")
            if os.path.lexists(candidate):
                try:
                    candidate_real = os.path.realpath(candidate)
                    if (
                        os.path.commonpath((cache_root_real, candidate_real))
                        != cache_root_real
                    ):
                        raise ArchiveError(f"解压缓存路径越界: {candidate}")
                except ValueError as exc:
                    raise ArchiveError(
                        f"解压缓存路径越界: {candidate}"
                    ) from exc
        try:
            os.makedirs(root_abs, exist_ok=True)
        except OSError as exc:
            raise ArchiveError(f"无法创建解压缓存目录: {exc}") from exc
        try:
            root_real = os.path.realpath(root_abs)
            if os.path.commonpath((cache_root_real, root_real)) != cache_root_real:
                raise ArchiveError(f"解压缓存路径越界: {root_abs}")
        except ValueError as exc:
            raise ArchiveError(f"解压缓存路径越界: {root_abs}") from exc
        root_real = cache_root_real
        _touch_dir(root_abs)
        _touch_dir(archive_dir)
        effective_limit = min(int(limit), MAX_ENTRY_BYTES)

        extracted: list[str] = []
        seen_casefold: set[str] = set()
        ordered = sorted(
            target_entries,
            key=lambda item: (item.rel_path.casefold(), item.rel_path),
        )
        for entry in ordered:
            key = entry.rel_path.casefold()
            if key in seen_casefold:
                self.skipped.append(
                    (entry.rel_path, "大小写冲突成员，已忽略后续条目")
                )
                continue

            declared = max(0, int(entry.info.file_size or 0))
            if declared > effective_limit:
                self.skipped.append(
                    (entry.rel_path, f"成员大小超过上限 {effective_limit}")
                )
                continue

            try:
                target = self._safe_tree_target(
                    root_abs, root_real, entry.rel_path
                )
            except ArchiveError as exc:
                self.skipped.append((entry.rel_path, str(exc)))
                continue

            if os.path.isdir(target):
                self.skipped.append(
                    (entry.rel_path, "目标路径已被目录占用")
                )
                continue
            parent = os.path.dirname(target) or root_abs
            if os.path.isfile(parent):
                self.skipped.append(
                    (entry.rel_path, "目标父路径已被文件占用")
                )
                continue
            try:
                os.makedirs(parent, exist_ok=True)
            except OSError as exc:
                self.skipped.append(
                    (entry.rel_path, f"无法创建解压目录: {exc}")
                )
                continue
            try:
                parent_real = os.path.realpath(parent)
                if os.path.commonpath((root_real, parent_real)) != root_real:
                    self.skipped.append(
                        (entry.rel_path, "解压路径越界")
                    )
                    continue
            except ValueError:
                self.skipped.append((entry.rel_path, "解压路径越界"))
                continue

            if os.path.isfile(target):
                try:
                    if not os.path.islink(target) and (
                        declared <= 0 or os.path.getsize(target) == declared
                    ):
                        seen_casefold.add(key)
                        extracted.append(target)
                        continue
                except OSError:
                    pass
                if os.path.islink(target):
                    self.skipped.append(
                        (entry.rel_path, "目标路径是符号链接")
                    )
                    continue

            try:
                self._write_entry_file(entry, target, effective_limit)
            except ArchiveError as exc:
                self.skipped.append((entry.rel_path, str(exc)))
                continue
            seen_casefold.add(key)
            extracted.append(target)

        _touch_dir(root_abs)
        _touch_dir(archive_dir)
        return root_abs, extracted

    def materialize_siblings(
        self,
        entry: ArchiveEntry,
        sibling_rel_paths: Iterable[str],
    ) -> list[str]:
        """Materialise sidecar members into the same member cache dir."""
        cache_dir = self._member_cache_dir(entry)
        os.makedirs(cache_dir, exist_ok=True)
        written: list[str] = []
        for rel in sibling_rel_paths:
            sibling = self.find_entry(rel)
            if sibling is None:
                continue
            path = self.materialize(sibling, target_dir=cache_dir)
            written.append(path)
        return written


def materialize_media_path(path: str) -> str:
    """Turn an ``archive.zip::member`` reference into a cached real path.

    Ordinary file/folder paths are returned unchanged.
    """
    raw = str(path or "").strip().strip('"').strip("'")
    if not raw or not is_archive_spec(raw):
        return raw
    archive_path, member = split_archive_spec(raw)
    with ArchiveReader(archive_path) as reader:
        entry = reader.get_entry(member)
        return reader.materialize(entry)


def archive_fingerprint(archive_path: str) -> str:
    """Stable fingerprint of an archive file for IS_CHANGED/cache decisions."""
    raw = str(archive_path or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    path = os.path.abspath(raw)
    try:
        st = os.stat(path)
    except OSError:
        return ""
    identity = (
        f"{os.path.normcase(os.path.realpath(path))}"
        f"|{int(st.st_mtime_ns)}|{int(st.st_size)}"
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def list_archive_entries(
    archive_path: str,
    extensions: Iterable[str],
    include_subdir: bool = True,
) -> list[ArchiveEntry]:
    with ArchiveReader(archive_path) as reader:
        return reader.entries_for(extensions, include_subdir)


def resolve_media_spec(raw_path: str, resolver) -> str:
    """Resolve archive specs relative to a node's own path resolver.

    ``raw_path`` may be ``archive.zip`` or ``archive.zip::member``.
    Returns a real path for ordinary inputs or an absolute ``archive::member``
    spec for archive members; returns "" when the archive itself cannot be
    resolved.
    """
    raw = str(raw_path or "").strip().strip('"').strip("'")
    if not raw:
        return ""
    archive_part, member = split_archive_spec(raw)
    resolved = resolver(archive_part)
    if not resolved:
        return ""
    if member:
        return join_archive_spec(os.path.abspath(resolved), member)
    return resolved


_SAFE_UPLOAD_STEM_RE = re.compile(r"[^0-9A-Za-z._\-]+")
MAX_ARCHIVE_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024
_ARCHIVE_UPLOAD_ROUTE_INSTALLED = False


def sanitize_archive_filename(name: str) -> str:
    base = os.path.basename(str(name or "").replace("\\", "/")).strip()
    stem, ext = os.path.splitext(base)
    if ext.lower() != ".zip":
        stem, ext = base, ".zip"
    stem = _SAFE_UPLOAD_STEM_RE.sub("_", stem).strip(" ._") or "archive"
    if stem.casefold() in _WINDOWS_RESERVED_NAMES:
        stem = "archive"
    return f"{stem}{ext.lower()}"


def _install_archive_upload_route() -> None:
    global _ARCHIVE_UPLOAD_ROUTE_INSTALLED
    if _ARCHIVE_UPLOAD_ROUTE_INSTALLED:
        return
    try:
        from aiohttp import web
        from server import PromptServer

        routes = getattr(PromptServer.instance, "routes", None)
        post = getattr(routes, "post", None)
        if post is None:
            return
    except Exception:
        return

    _ARCHIVE_UPLOAD_ROUTE_INSTALLED = True

    @post("/1hew/upload_archive")
    async def upload_archive(request):
        try:
            import folder_paths

            get_input_dir = getattr(folder_paths, "get_input_directory", None)
            base_dir = (
                get_input_dir()
                if callable(get_input_dir)
                else folder_paths.get_temp_directory()
            )
        except Exception:
            base_dir = _get_temp_directory()

        target_root = os.path.join(base_dir, "1hew_uploads_archives")
        target_dir = os.path.abspath(os.path.join(target_root, str(time.time_ns())))

        try:
            content_length = int(request.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            content_length = 0
        if content_length > MAX_ARCHIVE_UPLOAD_BYTES:
            return web.json_response(
                {"error": "archive too large"}, status=413
            )

        reader = await request.multipart()
        saved: list[str] = []
        total_bytes = 0
        try:
            while True:
                field = await reader.next()
                if field is None:
                    break
                filename = getattr(field, "filename", None)
                if not filename:
                    continue
                base_name = os.path.basename(str(filename).replace("\\", "/")).strip()
                if os.path.splitext(base_name)[1].lower() != ".zip":
                    continue
                safe_name = sanitize_archive_filename(base_name)
                out_path = os.path.abspath(os.path.join(target_dir, safe_name))
                try:
                    common = os.path.commonpath([target_dir, out_path])
                except ValueError:
                    continue
                if common != target_dir:
                    continue
                os.makedirs(target_dir, exist_ok=True)
                too_large = False
                with open(out_path, "wb") as output:
                    while True:
                        chunk = await field.read_chunk(size=_READ_CHUNK_SIZE)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > MAX_ARCHIVE_UPLOAD_BYTES:
                            too_large = True
                            break
                        output.write(chunk)
                if too_large:
                    shutil.rmtree(target_dir, ignore_errors=True)
                    return web.json_response(
                        {"error": "archive too large"}, status=413
                    )
                if (
                    os.path.getsize(out_path) <= 0
                    or not zipfile.is_zipfile(out_path)
                ):
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
                    continue
                saved.append(out_path)
        except Exception:
            try:
                shutil.rmtree(target_dir, ignore_errors=True)
            except OSError:
                pass
            raise

        if not saved:
            try:
                if os.path.isdir(target_dir):
                    shutil.rmtree(target_dir, ignore_errors=True)
            except OSError:
                pass
            return web.json_response({"error": "no valid zip files"}, status=400)

        return web.json_response(
            {
                "path": saved[0],
                "name": os.path.basename(saved[0]),
                "files": saved,
                "count": len(saved),
            }
        )


_install_archive_upload_route()
