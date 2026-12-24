from __future__ import annotations

import asyncio
import hashlib
import os

import av
import folder_paths
import numpy as np
import torch
from comfy_api.latest import io

from ...utils._archive_io import (
    ARCHIVE_EXTENSIONS,
    ArchiveError,
    ArchiveReader,
    MAX_TEXT_BYTES,
    archive_fingerprint,
    split_archive_spec,
)
from ...utils._text_metadata import strip_metadata
from ...utils._video_io import VALID_VIDEO_EXTENSIONS, VideoFromFile
from .load_image import LoadImage, VALID_IMAGE_EXTENSIONS

try:
    from comfy_api.input_impl.video_types import VideoFromFile as ComfyVideoFromFile
except Exception:
    ComfyVideoFromFile = None

AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".opus",
    ".m4a",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
}
TEXT_EXTENSIONS = {".txt", ".md"}
JSON_EXTENSIONS = {".json"}


def _candidate_paths(file: str) -> list[str]:
    raw = str(file or "").strip().strip('"').strip("'")
    if not raw:
        return []

    normalized = raw.replace("\\", os.sep).replace("/", os.sep)
    if os.path.isabs(normalized) or os.path.splitdrive(normalized)[0]:
        return [os.path.abspath(normalized)]

    candidates: list[str] = []
    for getter_name in (
        "get_input_directory",
        "get_output_directory",
        "get_temp_directory",
    ):
        getter = getattr(folder_paths, getter_name, None)
        if not callable(getter):
            continue
        try:
            base_dir = getter()
        except Exception:
            continue
        if base_dir:
            candidates.append(os.path.abspath(os.path.join(base_dir, normalized)))
    candidates.append(os.path.abspath(normalized))
    return candidates


def _is_mask_member(rel_path: str) -> bool:
    base_name = rel_path.rsplit("/", 1)[-1].lower()
    return base_name.endswith("_mask.png") or base_name.endswith(".mask.png")


def _decode_text_bytes(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            text = raw.decode("utf-16")
            return text.replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            pass
    for candidate_encoding in ("utf-8-sig", "gbk"):
        try:
            text = raw.decode(candidate_encoding)
            return text.replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")


def _read_text_file(path: str) -> str:
    if os.path.getsize(path) > MAX_TEXT_BYTES:
        raise ArchiveError(f"文本文件超过大小上限 {MAX_TEXT_BYTES}: {path}")
    with open(path, "rb") as handle:
        return strip_metadata(_decode_text_bytes(handle.read()))


def _normalize_audio_samples(data: np.ndarray) -> np.ndarray:
    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        if np.issubdtype(data.dtype, np.unsignedinteger):
            return (data.astype(np.float32) - float(info.max) / 2.0) / (
                float(info.max) / 2.0
            )
        scale = float(max(abs(info.min), info.max))
        return data.astype(np.float32) / scale
    return data.astype(np.float32)


def _decode_audio_file(path: str):
    container = None
    try:
        container = av.open(path)
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        chunks: list[np.ndarray] = []
        sample_rate = int(getattr(stream, "rate", 0) or 0)
        for frame in container.decode(stream):
            data = _normalize_audio_samples(np.asarray(frame.to_ndarray()))
            planar = bool(getattr(frame.format, "is_planar", False))
            channels = int(
                getattr(frame.layout, "nb_channels", 0)
                or getattr(stream, "channels", 0)
                or 1
            )
            if planar:
                if data.ndim == 1:
                    data = data[None, :]
            else:
                flat = data.reshape(-1)
                data = flat.reshape(-1, channels).T
            if data.ndim == 1:
                data = data[None, :]
            chunks.append(data)
            if sample_rate <= 0:
                sample_rate = int(getattr(frame, "sample_rate", 0) or 0)
        if not chunks:
            return None
        waveform = np.concatenate(chunks, axis=1)
        if sample_rate <= 0:
            sample_rate = 44100
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(waveform))
            .float()
            .unsqueeze(0),
            "sample_rate": sample_rate,
        }
    except Exception:
        return None
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def _build_image_batch(image_paths: list[str]):
    images: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    loaded_paths: list[str] = []

    for path in image_paths:
        try:
            image, mask = LoadImage.load_image(path)
            tensor = LoadImage.pil2tensor(image)
            mask_tensor = mask.unsqueeze(0)
        except Exception as exc:
            print(f"[1hewNodes][Load Zip] 跳过无法读取的图片 {path}: {exc}")
            continue

        images.append(tensor)
        masks.append(mask_tensor)
        loaded_paths.append(os.path.abspath(path))

    return images, masks, loaded_paths


def _empty_output():
    return [], [], [], [], [], [], []


def _extract_outputs(archive_path: str, include_subdir: bool):
    with ArchiveReader(archive_path) as reader:
        entries = [
            entry
            for entry in reader.entries
            if include_subdir or "/" not in entry.rel_path
        ]
        entries.sort(key=lambda entry: (entry.rel_path.casefold(), entry.rel_path))
        if not entries:
            return _empty_output()

        image_entries = [
            entry for entry in entries if entry.extension in VALID_IMAGE_EXTENSIONS
        ]
        base_images = [
            entry for entry in image_entries if not _is_mask_member(entry.rel_path)
        ]
        video_entries = [
            entry for entry in entries if entry.extension in VALID_VIDEO_EXTENSIONS
        ]
        audio_entries = [
            entry
            for entry in entries
            if entry.extension in AUDIO_EXTENSIONS
            and entry.extension not in VALID_VIDEO_EXTENSIONS
        ]
        text_entries = [
            entry for entry in entries if entry.extension in TEXT_EXTENSIONS
        ]
        json_entries = [
            entry for entry in entries if entry.extension in JSON_EXTENSIONS
        ]

        relevant_entries = (
            image_entries
            + video_entries
            + audio_entries
            + text_entries
            + json_entries
        )
        if not relevant_entries:
            return _empty_output()

        folder, extracted_paths = reader.extract_all(relevant_entries)
        extracted_set = {os.path.abspath(path) for path in extracted_paths}

        def path_for(entry) -> str:
            candidate = os.path.abspath(
                os.path.join(folder, *entry.rel_path.split("/"))
            )
            return candidate if candidate in extracted_set else ""

    loaded_names: list[str] = []

    image_paths: list[str] = []
    loaded_image_entries = []
    for entry in base_images:
        path = path_for(entry)
        if path:
            image_paths.append(path)
            loaded_image_entries.append(entry)
    image_batch, mask_batch, valid_image_paths = _build_image_batch(image_paths)
    if valid_image_paths:
        valid_names = {
            os.path.abspath(path) for path in valid_image_paths
        }
        for entry, path in zip(loaded_image_entries, image_paths):
            if os.path.abspath(path) in valid_names:
                loaded_names.append(entry.rel_path)

    video_list = []
    for entry in video_entries:
        path = path_for(entry)
        if not path:
            continue
        try:
            if ComfyVideoFromFile is not None:
                video_list.append(ComfyVideoFromFile(path))
            else:
                video_list.append(VideoFromFile(path))
            loaded_names.append(entry.rel_path)
        except Exception as exc:
            print(f"[1hewNodes][Load Zip] 跳过无法读取的视频 {path}: {exc}")

    audio_list = []
    for entry in audio_entries:
        path = path_for(entry)
        if not path:
            continue
        audio = _decode_audio_file(path)
        if audio is None:
            print(f"[1hewNodes][Load Zip] 跳过无法解码的音频 {path}")
            continue
        audio_list.append(audio)
        loaded_names.append(entry.rel_path)

    text_list = []
    for entry in text_entries:
        path = path_for(entry)
        if not path:
            continue
        try:
            text_list.append(_read_text_file(path))
            loaded_names.append(entry.rel_path)
        except Exception as exc:
            print(f"[1hewNodes][Load Zip] 跳过无法读取的文本 {path}: {exc}")

    json_list = []
    for entry in json_entries:
        path = path_for(entry)
        if not path:
            continue
        try:
            json_list.append(_read_text_file(path))
            loaded_names.append(entry.rel_path)
        except Exception as exc:
            print(f"[1hewNodes][Load Zip] 跳过无法读取的 JSON {path}: {exc}")

    loaded_names = sorted(set(loaded_names), key=lambda item: (item.casefold(), item))
    return (
        image_batch,
        mask_batch,
        video_list,
        audio_list,
        text_list,
        json_list,
        loaded_names,
    )


class LoadZip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_LoadZip",
            display_name="Load Zip",
            category="1hewNodes/io",
            inputs=[
                io.String.Input(
                    "file",
                    default="",
                    tooltip=(
                        "要读取的 .zip 压缩包路径；相对路径按 ComfyUI input "
                        "目录解析，也可以直接上传或拖入 .zip。"
                    ),
                ),
                io.Boolean.Input(
                    "include_subdir",
                    default=True,
                    tooltip="包含压缩包内子目录中的文件；关闭后只读取根目录成员。",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image", is_output_list=True),
                io.Mask.Output(display_name="mask", is_output_list=True),
                io.Video.Output(display_name="video", is_output_list=True),
                io.Audio.Output(display_name="audio", is_output_list=True),
                io.String.Output(display_name="text", is_output_list=True),
                io.String.Output(display_name="json", is_output_list=True),
                io.String.Output(display_name="filename", is_output_list=True),
            ],
        )

    @classmethod
    def _resolve_zip_path(cls, file: str) -> str:
        raw = str(file or "").strip().strip('"').strip("'")
        if not raw:
            return ""
        try:
            archive_part, _member = split_archive_spec(raw)
        except ArchiveError:
            return ""
        for candidate in _candidate_paths(archive_part):
            if (
                os.path.isfile(candidate)
                and os.path.splitext(candidate)[1].lower() in ARCHIVE_EXTENSIONS
            ):
                return candidate
        return ""

    @classmethod
    def IS_CHANGED(cls, file: str = "", include_subdir: bool = True, **kwargs):
        del kwargs
        resolved = cls._resolve_zip_path(file)
        if not resolved:
            return float("nan")
        fingerprint = archive_fingerprint(resolved)
        if not fingerprint:
            return float("nan")
        digest = hashlib.sha256()
        digest.update(fingerprint.encode("utf-8"))
        digest.update(f"|include_subdir:{bool(include_subdir)}".encode("utf-8"))
        return digest.hexdigest()

    @classmethod
    async def execute(
        cls,
        file: str = "",
        include_subdir: bool = True,
    ) -> io.NodeOutput:
        resolved = cls._resolve_zip_path(file)
        if not resolved:
            print(f"[1hewNodes][Load Zip] 找不到 .zip 压缩包: {file!r}")
            return io.NodeOutput(*_empty_output())

        try:
            outputs = await asyncio.to_thread(
                _extract_outputs,
                resolved,
                bool(include_subdir),
            )
        except ArchiveError as exc:
            print(f"[1hewNodes][Load Zip] {exc}")
            return io.NodeOutput(*_empty_output())
        return io.NodeOutput(*outputs)
