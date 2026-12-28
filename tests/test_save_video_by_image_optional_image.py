"""Save Video by Image must accept an empty image input.

The image port is optional, so ComfyUI never forwards the keyword when it is
unconnected (see execution.get_input_data). The node must therefore default the
argument and return an empty output instead of raising.
"""

import asyncio
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

from _node_loader import load_node

ROOT = Path(__file__).parents[1]
_MODULES = (
    "folder_paths",
    "comfy",
    "comfy.cli_args",
    "comfy_api",
    "comfy_api.latest",
    "torchaudio",
)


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


def _load_node(directory):
    folders = types.ModuleType("folder_paths")
    folders.get_output_directory = lambda: directory
    folders.get_temp_directory = lambda: directory
    folders.get_save_image_path = lambda prefix, *args, **kwargs: (
        directory,
        os.path.basename(prefix) or "ComfyUI",
        1,
        "",
        prefix,
    )

    cli = types.ModuleType("comfy.cli_args")
    # Skips the hidden prompt/extra_pnginfo access, which the stub class lacks.
    cli.args = types.SimpleNamespace(disable_metadata=True)

    io = types.SimpleNamespace(
        ComfyNode=object,
        Schema=lambda **kwargs: kwargs,
        NodeOutput=_NodeOutput,
        FolderType=types.SimpleNamespace(output="output", temp="temp"),
        Hidden=types.SimpleNamespace(prompt="prompt", extra_pnginfo="extra_pnginfo"),
        Image=_Port("IMAGE"),
        Audio=_Port("AUDIO"),
        Float=_Port("FLOAT"),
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
    latest.io = io
    latest.ui = ui

    # The node imports torchaudio at module level; audio encoding never runs here.
    torchaudio = types.ModuleType("torchaudio")
    torchaudio.save = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("torchaudio must not be used without an audio input")
    )

    previous = {name: sys.modules.get(name) for name in _MODULES}
    sys.modules["folder_paths"] = folders
    sys.modules.setdefault("comfy", types.ModuleType("comfy"))
    sys.modules["comfy.cli_args"] = cli
    sys.modules.setdefault("comfy_api", types.ModuleType("comfy_api"))
    sys.modules["comfy_api.latest"] = latest
    sys.modules["torchaudio"] = torchaudio
    try:
        module = load_node(
            "save_video_by_image_optional_test",
            "nodes/io/save_video_by_image.py",
        )
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return module


class SaveVideoByImageOptionalImageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.module = _load_node(self.temp.name)

    def _execute(self, **kwargs):
        arguments = {
            "fps": 8.0,
            "filename": "video/ComfyUI",
            "auto_increment": True,
            "save_output": True,
            "save_metadata": True,
        }
        arguments.update(kwargs)
        return asyncio.run(self.module.SaveVideoByImage.execute(**arguments))

    def test_schema_marks_image_optional(self):
        schema = self.module.SaveVideoByImage.define_schema()
        image = next(
            item
            for item in schema["inputs"]
            if item[0] == "input" and item[1] == "IMAGE"
        )
        self.assertIs(image[3]["optional"], True)

    def test_unconnected_image_returns_empty_output(self):
        result = self._execute()
        self.assertEqual(result.values, ())
        self.assertEqual(result.ui, {"video": []})
        self.assertEqual(os.listdir(self.temp.name), [])

    def test_zero_frame_batch_returns_empty_output(self):
        result = self._execute(image=torch.zeros((0, 8, 8, 3), dtype=torch.float32))
        self.assertEqual(result.values, ())
        self.assertEqual(result.ui, {"video": []})
        self.assertEqual(os.listdir(self.temp.name), [])

    def test_bare_execute_call_does_not_raise(self):
        result = asyncio.run(self.module.SaveVideoByImage.execute())
        self.assertEqual(result.values, ())

    def test_schema_receives_inputs_as_list(self):
        schema = self.module.SaveVideoByImage.define_schema()
        self.assertIs(schema.get("is_input_list"), True)

    def test_empty_image_list_returns_empty_output(self):
        result = self._execute(image=[])
        self.assertEqual(result.values, ())
        self.assertEqual(result.ui, {"video": []})
        self.assertEqual(os.listdir(self.temp.name), [])

    def test_none_wrapped_image_list_returns_empty_output(self):
        result = self._execute(image=(None,))
        self.assertEqual(result.values, ())
        self.assertEqual(result.ui, {"video": []})
        self.assertEqual(os.listdir(self.temp.name), [])

    def test_saved_video_returns_video_gallery_payload(self):
        result = self._execute(
            image=torch.zeros((3, 8, 12, 3), dtype=torch.float32),
            fps=4.0,
            filename="clip",
            auto_increment=False,
            save_metadata=False,
        )
        expected_path = os.path.abspath(os.path.join(self.temp.name, "clip.mp4"))
        self.assertEqual(result.values, (expected_path,))
        self.assertEqual(list(result.ui.keys()), ["video"])
        entries = result.ui["video"]
        self.assertEqual(len(entries), 1)
        entry = entries[0]
        self.assertEqual(entry["filename"], "clip.mp4")
        self.assertEqual(entry["subfolder"], "")
        self.assertEqual(entry["type"], "output")
        self.assertEqual(entry["path"], expected_path)
        self.assertEqual(entry["download_path"], expected_path)
        self.assertIs(entry["has_alpha"], False)
        self.assertEqual(
            entry["metadata"],
            {
                "width": 12,
                "height": 8,
                "fps": 4.0,
                "frame_count": 3,
                "duration": 0.75,
            },
        )

    def test_alpha_video_preview_points_at_temp_webm(self):
        result = self._execute(
            image=torch.zeros((2, 8, 8, 4), dtype=torch.float32),
            fps=8.0,
            filename="alpha",
            auto_increment=False,
            save_output=True,
            save_metadata=False,
        )
        entry = result.ui["video"][0]
        self.assertEqual(entry["filename"], "alpha.webm")
        self.assertEqual(entry["type"], "temp")
        self.assertTrue(entry["path"].endswith("alpha.webm"))
        self.assertTrue(entry["download_path"].endswith("alpha.mov"))
        self.assertIs(entry["has_alpha"], True)
        self.assertEqual(entry["metadata"]["frame_count"], 2)
        self.assertEqual(entry["metadata"]["fps"], 8.0)

    def test_wrapped_batch_and_frame_list_merge_into_one_video(self):
        import av

        frame = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        cases = {
            "wrapped_batch": ([torch.zeros((2, 8, 8, 3), dtype=torch.float32)], 2),
            "frame_list": ([frame, frame, frame], 3),
        }
        for name, (image, expected_frames) in cases.items():
            with self.subTest(name=name):
                result = self._execute(
                    image=image,
                    fps=8.0,
                    filename=name,
                    auto_increment=False,
                    save_metadata=False,
                )
                self.assertEqual(len(result.values), 1)
                path = os.path.join(self.temp.name, f"{name}.mp4")
                self.assertTrue(os.path.isfile(path))
                with av.open(path) as container:
                    frames = sum(1 for _ in container.decode(video=0))
                self.assertEqual(frames, expected_frames)

    def test_image_list_with_different_sizes_pads_to_largest(self):
        import av

        small = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
        large = torch.zeros((1, 10, 12, 3), dtype=torch.float32)
        result = self._execute(
            image=[small, large],
            fps=8.0,
            filename="mixed",
            auto_increment=False,
            save_metadata=False,
        )
        self.assertEqual(len(result.values), 1)
        path = os.path.join(self.temp.name, "mixed.mp4")
        with av.open(path) as container:
            stream = container.streams.video[0]
            self.assertEqual((stream.height, stream.width), (10, 12))
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 2)

    def test_wrapped_widget_inputs_are_unwrapped(self):
        import av

        result = asyncio.run(
            self.module.SaveVideoByImage.execute(
                image=[torch.zeros((2, 8, 8, 3), dtype=torch.float32)],
                fps=[8.0],
                filename=["wrapped"],
                auto_increment=[False],
                save_output=[True],
                save_metadata=[False],
            )
        )
        self.assertEqual(len(result.values), 1)
        path = os.path.join(self.temp.name, "wrapped.mp4")
        self.assertTrue(os.path.isfile(path))
        with av.open(path) as container:
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 2)

    def test_none_wrapped_widgets_fall_back_to_defaults(self):
        result = asyncio.run(
            self.module.SaveVideoByImage.execute(
                image=[torch.zeros((1, 8, 8, 3), dtype=torch.float32)],
                fps=[None],
                filename=[None],
                auto_increment=[None],
                save_output=[None],
                save_metadata=[None],
            )
        )
        self.assertEqual(len(result.values), 1)
        self.assertEqual(os.listdir(self.temp.name), ["ComfyUI_00001_.mp4"])

    def test_direct_3d_tensor_is_a_single_frame(self):
        import av

        result = self._execute(
            image=torch.zeros((8, 8, 3), dtype=torch.float32),
            fps=8.0,
            filename="single3d",
            auto_increment=False,
            save_metadata=False,
        )
        self.assertEqual(len(result.values), 1)
        path = os.path.join(self.temp.name, "single3d.mp4")
        with av.open(path) as container:
            self.assertEqual(sum(1 for _ in container.decode(video=0)), 1)


if __name__ == "__main__":
    unittest.main()
