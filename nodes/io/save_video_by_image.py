# 保存路径说明：
# - 默认文件名 "video/ComfyUI"（相对路径）会将视频保存到 ComfyUI 配置的 output 目录下。
# - output 目录由 folder_paths.get_output_directory() 决定：
#   * 无 --output-directory 参数 → 默认 <comfyui_root>/output
#   * 带 --output-directory <路径> 参数 → 自定义路径
# - 输入绝对路径时会跳过 output 目录，直接保存到指定位置。
import asyncio
from fractions import Fraction
import json
import os
import tempfile
from typing import Optional

import av
import folder_paths
from comfy.cli_args import args
import torch
import torch.nn.functional as functional
import torchaudio
from comfy_api.latest import io, ui

from ...utils._audio_ops import libopus_sample_rate, make_audio_resampler
from ...utils._file_ops import (
    is_absolute_like,
    sanitize_filename_prefix,
    split_prefix_to_dir_and_stem,
    remove_file_with_retries,
)
from ...utils._list_inputs import first_input

try:
    from comfy.utils import ProgressBar
except Exception:
    ProgressBar = None

_PATH_LOCK: Optional[asyncio.Lock] = None


def _relative_subfolder(path: str, base_dir: str) -> str:
    try:
        rel = os.path.relpath(os.path.dirname(path), base_dir)
    except ValueError:
        return ""
    if rel in {".", ""}:
        return ""
    return rel


def _new_progress_bar(total: int):
    if ProgressBar is None:
        return None
    if int(total or 0) <= 0:
        return None
    try:
        return ProgressBar(int(total))
    except Exception:
        return None


def _torchcodec_missing(exc: BaseException) -> bool:
    seen = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ImportError) and "torchcodec" in str(current).lower():
            return True
        current = current.__cause__ or current.__context__
    return "torchcodec" in str(exc).lower()


def _save_waveform_wav(path: str, waveform: torch.Tensor, sample_rate) -> None:
    """Write PCM16 WAV without torchaudio's torchcodec backend."""
    import wave

    import numpy as np

    data = waveform.detach().to(dtype=torch.float32, device="cpu")
    if data.dim() == 1:
        data = data.unsqueeze(0)
    if data.dim() != 2:
        raise ValueError(f"waveform must be 1D or 2D, got shape {tuple(data.shape)}")
    channels = int(data.shape[0])
    pcm = np.clip(data.numpy().T, -1.0, 1.0)
    pcm = np.rint(pcm * 32767.0).astype("<i2")
    with wave.open(path, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(round(float(sample_rate)))
        handle.writeframes(pcm.tobytes())


def _first_audio(value):
    """从列表或单值形式的 audio 输入中取出第一个可用音频。"""
    if isinstance(value, (list, tuple)):
        for item in value:
            audio = _first_audio(item)
            if audio is not None:
                return audio
        return None
    return value


def _combine_images(image) -> Optional[torch.Tensor]:
    """把 image 输入（单个批次或列表输出的多项）合并为一个帧批次张量。

    列表输出的上游（例如 Load Zip 的 image 输出）在 is_input_list 下会整包传入；
    这里按顺序拼接为一整段视频，空列表返回 None，避免触发 ComfyUI 对空列表做
    逐项映射时抛出的 IndexError。
    """
    if image is None:
        return None
    if isinstance(image, torch.Tensor):
        if image.ndim == 3:
            return image.unsqueeze(0)
        return image
    if not isinstance(image, (list, tuple)):
        return None

    frames: list[torch.Tensor] = []
    for item in image:
        tensor = _combine_images(item)
        if tensor is None or tensor.numel() == 0:
            continue
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4:
            raise ValueError(
                f"image 必须是 [帧, 高, 宽, 通道] 的批次张量，收到形状 {tuple(tensor.shape)}"
            )
        frames.append(tensor)

    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]

    channels = {int(frame.shape[-1]) for frame in frames}
    if len(channels) > 1:
        raise ValueError(f"图像列表的通道数不一致: {sorted(channels)}")

    max_height = max(int(frame.shape[-3]) for frame in frames)
    max_width = max(int(frame.shape[-2]) for frame in frames)
    padded: list[torch.Tensor] = []
    for frame in frames:
        pad_h = max_height - int(frame.shape[-3])
        pad_w = max_width - int(frame.shape[-2])
        if pad_h > 0 or pad_w > 0:
            # 4D 张量 [帧, 高, 宽, 通道] 的最后三维依次为 通道 / 宽 / 高
            frame = functional.pad(
                frame,
                (0, 0, 0, pad_w, 0, pad_h),
                mode="constant",
                value=0,
            )
        padded.append(frame)
    return torch.cat(padded, dim=0)


class SaveVideoByImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_SaveVideoByImage",
            display_name="Save Video by Image",
            category="1hewNodes/io",
            # 列表输入（如 Load Zip 的 image 输出）必须整包接收：否则 ComfyUI 会逐项
            # 映射调用，空列表时在 slice_dict 取 v[-1] 抛 IndexError，导致整条 prompt 中止。
            is_input_list=True,
            inputs=[
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip=(
                        "要保存为视频的图像批次；接列表输出（如 Load Zip）时按顺序合并为"
                        "一个视频；为空时节点直接通过。"
                    ),
                ),
                io.Audio.Input("audio", optional=True),
                io.Float.Input("fps", default=8.0, min=0.01, max=120.0, step=0.01),
                io.String.Input("filename", default="video/ComfyUI"),
                io.Boolean.Input(
                    "auto_increment",
                    default=True,
                    tooltip="为 True 时自动编号；为 False 时固定文件名并覆盖。",
                ),
                io.Boolean.Input("save_output", default=True),
                io.Boolean.Input("save_metadata", default=True),
            ],
            outputs=[
                io.String.Output(display_name="file_path"),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    async def execute(
        cls,
        image: Optional[torch.Tensor] = None,
        fps: float = 8.0,
        filename: str = "video/ComfyUI",
        auto_increment: bool = True,
        save_output: bool = True,
        save_metadata: bool = True,
        audio: Optional[dict] = None,
    ) -> io.NodeOutput:
        image = _combine_images(image)
        if image is None or int(image.shape[0]) == 0:
            # Same empty payload as Save Video so the in-node gallery clears
            # any video left over from the previous run.
            return io.NodeOutput(ui={"video": []})

        fps_value = first_input(fps, 8.0)
        fps = 8.0 if fps_value is None else float(fps_value)
        filename_value = first_input(filename, "")
        filename = "" if filename_value is None else str(filename_value)
        auto_increment = bool(first_input(auto_increment, True))
        save_output = bool(first_input(save_output, True))
        save_metadata = bool(first_input(save_metadata, True))
        audio = _first_audio(audio)

        images = image
        height, width, channels = images.shape[1:]
        has_alpha = channels == 4

        if height % 2 != 0 or width % 2 != 0:
            new_height = height - (height % 2)
            new_width = width - (width % 2)
            images = cls._resize_images(images, new_height, new_width)
            height, width = new_height, new_width

        output_dir = folder_paths.get_output_directory()
        output_type = io.FolderType.output
        if not save_output:
            output_dir = folder_paths.get_temp_directory()
            output_type = io.FolderType.temp

        global _PATH_LOCK
        if _PATH_LOCK is None:
            _PATH_LOCK = asyncio.Lock()

        raw_prefix = str(filename or "").strip()
        safe_filename_prefix = sanitize_filename_prefix(filename, "video")
        preview_file = ""
        preview_path = ""
        preview_subfolder = ""
        counter = 0

        async with _PATH_LOCK:
            if auto_increment:
                if is_absolute_like(raw_prefix):
                    target_dir_raw, filename = split_prefix_to_dir_and_stem(raw_prefix)
                    full_output_folder = (
                        os.path.abspath(target_dir_raw)
                        if target_dir_raw
                        else os.path.abspath(output_dir)
                    )
                    os.makedirs(full_output_folder, exist_ok=True)
                    subfolder = ""
                    extension = "mov" if (has_alpha and save_output) else (
                        "webm" if has_alpha else "mp4"
                    )
                    counter = 1
                    while os.path.exists(
                        os.path.join(
                            full_output_folder,
                            f"{filename}_{counter:05}_.{extension}",
                        )
                    ):
                        counter += 1
                else:
                    (
                        full_output_folder,
                        filename,
                        counter,
                        subfolder,
                        _resolved_prefix,
                    ) = folder_paths.get_save_image_path(
                        safe_filename_prefix, output_dir, width, height
                    )

                if has_alpha and save_output:
                    output_file = f"{filename}_{counter:05}_.mov"
                    path = os.path.join(full_output_folder, output_file)

                    preview_dir = os.path.join(
                        folder_paths.get_temp_directory(),
                        subfolder,
                    )
                    os.makedirs(preview_dir, exist_ok=True)
                    preview_file = f"{filename}_{counter:05}_.webm"
                    preview_path = os.path.join(preview_dir, preview_file)
                    preview_subfolder = subfolder
                else:
                    extension = "webm" if has_alpha else "mp4"
                    output_file = f"{filename}_{counter:05}_.{extension}"
                    path = os.path.join(full_output_folder, output_file)
                    preview_file = output_file
                    preview_path = path
                    preview_subfolder = subfolder
            else:
                if is_absolute_like(raw_prefix):
                    target_dir_raw, filename = split_prefix_to_dir_and_stem(raw_prefix)
                    full_output_folder = (
                        os.path.abspath(target_dir_raw)
                        if target_dir_raw
                        else os.path.abspath(output_dir)
                    )
                else:
                    rel_dir_raw, filename = split_prefix_to_dir_and_stem(
                        safe_filename_prefix
                    )
                    rel_dir = rel_dir_raw.replace("/", os.sep) if rel_dir_raw else ""
                    full_output_folder = os.path.abspath(
                        os.path.join(output_dir, rel_dir)
                    )

                os.makedirs(full_output_folder, exist_ok=True)
                if has_alpha and save_output:
                    output_file = f"{filename}.mov"
                    path = os.path.join(full_output_folder, output_file)
                    preview_subfolder = _relative_subfolder(path, output_dir)
                    preview_dir = os.path.join(
                        folder_paths.get_temp_directory(),
                        preview_subfolder,
                    )
                    os.makedirs(preview_dir, exist_ok=True)
                    preview_file = f"{filename}.webm"
                    preview_path = os.path.join(preview_dir, preview_file)
                    preview_subfolder = _relative_subfolder(
                        preview_path, folder_paths.get_temp_directory()
                    )
                else:
                    extension = "webm" if has_alpha else "mp4"
                    output_file = f"{filename}.{extension}"
                    path = os.path.join(full_output_folder, output_file)
                    preview_file = output_file
                    preview_path = path
                    preview_subfolder = _relative_subfolder(path, output_dir)

            if not os.path.exists(path):
                with open(path, "wb"):
                    pass

            if preview_path and preview_path != path:
                if not os.path.exists(preview_path):
                    with open(preview_path, "wb"):
                        pass

        audio_path = None
        try:
            if audio is not None:
                fd, audio_path = tempfile.mkstemp(
                    prefix=f"{filename}_{counter:05}_",
                    suffix="_audio.wav",
                    dir=folder_paths.get_temp_directory(),
                )
                os.close(fd)
                try:
                    waveform = audio.get("waveform")
                    sample_rate = audio.get("sample_rate")
                    if waveform is None or not sample_rate:
                        raise ValueError("AUDIO requires waveform and sample_rate")
                    if waveform.dim() == 3:
                        waveform = waveform.squeeze(0)
                    try:
                        torchaudio.save(audio_path, waveform, sample_rate)
                    except Exception as exc:
                        # torchaudio>=2.9 needs torchcodec to encode WAV; some
                        # ComfyUI runtimes omit it, so write PCM16 directly.
                        if not _torchcodec_missing(exc):
                            raise
                        _save_waveform_wav(audio_path, waveform, sample_rate)
                except Exception as exc:
                    raise RuntimeError(f"Failed to prepare video audio: {exc}") from exc

            frame_count = int(images.shape[0])
            encode_passes = 2 if (has_alpha and save_output) else 1
            progress_bar = _new_progress_bar(frame_count * encode_passes)
            metadata_comment = None
            if save_metadata and not args.disable_metadata:
                metadata: dict[str, object] = {}
                if cls.hidden.extra_pnginfo is not None:
                    metadata.update(cls.hidden.extra_pnginfo)
                if cls.hidden.prompt is not None:
                    metadata["prompt"] = cls.hidden.prompt
                if metadata:
                    metadata_comment = json.dumps(
                        metadata,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
            if has_alpha and save_output:
                await cls.ffmpeg_encode(
                    images=images,
                    path=preview_path,
                    fps=fps,
                    audio_path=audio_path,
                    width=width,
                    height=height,
                    input_pix_fmt="rgba",
                    video_codec="libvpx-vp9",
                    output_pix_fmt="yuva420p",
                    video_args=["-auto-alt-ref", "0", "-b:v", "0", "-crf", "30"],
                    audio_codec="libopus",
                    progress_bar=progress_bar,
                    metadata_comment=metadata_comment,
                )
                await cls.ffmpeg_encode(
                    images=images,
                    path=path,
                    fps=fps,
                    audio_path=audio_path,
                    width=width,
                    height=height,
                    input_pix_fmt="rgba",
                    video_codec="prores_ks",
                    output_pix_fmt="yuva444p10le",
                    video_args=["-profile:v", "4"],
                    audio_codec="aac",
                    progress_bar=progress_bar,
                    metadata_comment=metadata_comment,
                )
            else:
                await cls.ffmpeg_encode(
                    images=images,
                    path=path,
                    fps=fps,
                    audio_path=audio_path,
                    width=width,
                    height=height,
                    input_pix_fmt="rgba" if has_alpha else "rgb24",
                    video_codec="libvpx-vp9" if has_alpha else "libx264",
                    output_pix_fmt="yuva420p" if has_alpha else "yuv420p",
                    video_args=(
                        ["-auto-alt-ref", "0", "-b:v", "0", "-crf", "30"]
                        if has_alpha
                        else [
                            "-preset",
                            "medium",
                            "-crf",
                            "23",
                            "-movflags",
                            "+faststart",
                        ]
                    ),
                    audio_codec="libopus" if has_alpha else "aac",
                    progress_bar=progress_bar,
                    metadata_comment=metadata_comment,
                )
        except Exception:
            # Do not leave placeholders or a partial alpha preview after a failed save.
            for failed_path in {path, preview_path}:
                if failed_path and os.path.exists(failed_path):
                    await remove_file_with_retries(failed_path)
            raise
        finally:
            if audio_path and os.path.exists(audio_path):
                await remove_file_with_retries(audio_path)

        file_path = os.path.abspath(path)
        preview_path_abs = os.path.abspath(preview_path or path)
        frame_total = int(images.shape[0])
        preview = ui.SavedResult(
            preview_file,
            preview_subfolder,
            (
                io.FolderType.temp
                if (has_alpha and save_output)
                else output_type
            ),
        )
        if isinstance(preview, dict):
            # The custom "video" list feeds the shared Save Video gallery, so
            # this node shows the same single-video view (dimensions · timecode
            # · fps, D/F frame stepping, click pause/resume, hover audio).
            preview["path"] = preview_path_abs
            preview["download_path"] = file_path
            preview["has_alpha"] = bool(has_alpha)
            preview["metadata"] = {
                "width": int(width),
                "height": int(height),
                "fps": float(fps),
                "frame_count": frame_total,
                "duration": (float(frame_total) / float(fps)) if fps > 0 else 0.0,
            }
        return io.NodeOutput(file_path, ui={"video": [preview]})

    @classmethod
    async def ffmpeg_encode(
        cls,
        images: torch.Tensor,
        path: str,
        fps: float,
        audio_path: Optional[str],
        width: int,
        height: int,
        input_pix_fmt: str,
        video_codec: str,
        output_pix_fmt: str,
        video_args: list[str],
        audio_codec: str,
        progress_bar: Optional[object] = None,
        metadata_comment: Optional[str] = None,
    ):
        def _parse_video_args(args_list: list[str]) -> tuple[dict, dict]:
            codec_opts: dict[str, str] = {}
            container_opts: dict[str, str] = {}
            i = 0
            while i < len(args_list):
                arg = args_list[i]
                if not arg.startswith("-"):
                    i += 1
                    continue
                key = arg.lstrip("-")
                value = ""
                if i + 1 < len(args_list) and not args_list[i + 1].startswith("-"):
                    value = args_list[i + 1]
                    i += 2
                else:
                    i += 1
                if key == "movflags":
                    container_opts["movflags"] = value
                elif key == "b:v":
                    codec_opts["b"] = value
                elif key == "profile:v":
                    codec_opts["profile"] = value
                else:
                    codec_opts[key] = value
            return codec_opts, container_opts

        def _encode():
            codec_opts, container_opts = _parse_video_args(video_args)

            with av.open(path, "w", options=container_opts) as output:
                out_video = output.add_stream(video_codec)
                out_video.width = width
                out_video.height = height
                out_video.pix_fmt = output_pix_fmt
                out_video.rate = Fraction(fps).limit_denominator(10001)
                out_video.options = codec_opts

                out_audio = None
                audio_container = None
                audio_resampler = None
                try:
                    if audio_path:
                        audio_container = av.open(audio_path)
                        if not audio_container.streams.audio:
                            raise RuntimeError("Prepared audio file has no audio stream")
                        in_audio = audio_container.streams.audio[0]
                        audio_rate = (
                            libopus_sample_rate(in_audio.rate)
                            if audio_codec == "libopus"
                            else int(in_audio.rate or 44100)
                        )
                        out_audio = output.add_stream(
                            audio_codec, rate=audio_rate,
                        )
                        if int(in_audio.rate or 0) != audio_rate:
                            audio_resampler = make_audio_resampler(audio_rate)

                    if metadata_comment:
                        output.metadata["comment"] = metadata_comment

                    av_input_fmt = "rgba" if input_pix_fmt == "rgba" else "rgb24"
                    total_frames = int(images.shape[0])
                    update_every = max(1, int(total_frames // 200) or 1)
                    last_reported = 0
                    frames_written = 0

                    for i in range(total_frames):
                        frame_np = (images[i] * 255).byte().cpu().numpy()
                        av_frame = av.VideoFrame.from_ndarray(frame_np, format=av_input_fmt)
                        av_frame = av_frame.reformat(format=output_pix_fmt)

                        for pkt in out_video.encode(av_frame):
                            output.mux(pkt)

                        frames_written += 1
                        if (
                            progress_bar is not None
                            and frames_written - last_reported >= update_every
                        ):
                            delta = frames_written - last_reported
                            try:
                                progress_bar.update(int(delta))
                            except Exception:
                                pass
                            last_reported = frames_written

                    for pkt in out_video.encode(None):
                        output.mux(pkt)

                    if progress_bar is not None and frames_written > last_reported:
                        delta = frames_written - last_reported
                        try:
                            progress_bar.update(int(delta))
                        except Exception:
                            pass

                    if out_audio and audio_container:
                        try:
                            in_audio_stream = audio_container.streams.audio[0]
                            video_duration = total_frames / fps if fps > 0 else 0.0
                            max_samples = (
                                int(video_duration * (in_audio_stream.rate or 44100))
                                if video_duration > 0
                                else 0
                            )
                            samples_encoded = 0
                            for packet in audio_container.demux(in_audio_stream):
                                for frame in packet.decode():
                                    if max_samples > 0 and samples_encoded >= max_samples:
                                        break
                                    samples_encoded += frame.samples
                                    frames = (
                                        audio_resampler.resample(frame)
                                        if audio_resampler is not None
                                        else [frame]
                                    )
                                    for resampled in frames:
                                        resampled.pts = None
                                        for pkt in out_audio.encode(resampled):
                                            output.mux(pkt)
                                if max_samples > 0 and samples_encoded >= max_samples:
                                    break
                            if audio_resampler is not None:
                                for resampled in audio_resampler.resample(None) or []:
                                    resampled.pts = None
                                    for pkt in out_audio.encode(resampled):
                                        output.mux(pkt)
                            for pkt in out_audio.encode(None):
                                output.mux(pkt)
                        except Exception as exc:
                            raise RuntimeError(f"Failed to encode video audio: {exc}") from exc
                finally:
                    if audio_container is not None:
                        audio_container.close()

        try:
            await asyncio.to_thread(_encode)
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            raise e

    @staticmethod
    def _resize_images(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
        images_nchw = images.permute(0, 3, 1, 2).to(torch.float32)
        resized = functional.interpolate(
            images_nchw,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        return resized.permute(0, 2, 3, 1).clamp(0.0, 1.0)
