"""Save SVG output.

Gemini svg_layering returns SVGs whose single <image> carries a multi-MB
base64 bitmap. These tests pin the save path, the Illustrator compatibility
fixes and metadata injection, and that the embedded bitmap is written as-is.
"""

import asyncio
import base64
import io as std_io
import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path

from PIL import Image

from _node_loader import load_node


class _PortType:
    def __init__(self, type_name):
        self.type_name = type_name

    def Input(self, name, **kwargs):
        return {"kind": "input", "type": self.type_name, "id": name, **kwargs}

    def Output(self, **kwargs):
        return {"kind": "output", "type": self.type_name, **kwargs}


class _SavedResult:
    def __init__(self, filename, subfolder, folder_type):
        self.filename = filename
        self.subfolder = subfolder
        self.folder_type = folder_type


_SAVED = []


def _save_result(filename, subfolder, folder_type):
    result = _SavedResult(filename, subfolder, folder_type)
    _SAVED.append(result)
    return result


def _install_stubs(directory):
    io = types.SimpleNamespace(
        ComfyNode=object,
        Schema=lambda **kwargs: kwargs,
        NodeOutput=lambda *values, **kwargs: values,
        SVG=_PortType("SVG"),
        String=_PortType("STRING"),
        Boolean=_PortType("BOOLEAN"),
        Int=_PortType("INT"),
        FolderType=types.SimpleNamespace(output="output", temp="temp"),
        Hidden=types.SimpleNamespace(prompt="prompt", extra_pnginfo="EXTRA"),
    )
    ui = types.SimpleNamespace(SavedResult=_save_result)
    latest = types.ModuleType("comfy_api.latest")
    latest.io = io
    latest.ui = ui
    package = types.ModuleType("comfy_api")
    package.latest = latest
    sys.modules["comfy_api"] = package
    sys.modules["comfy_api.latest"] = latest

    folders = types.ModuleType("folder_paths")
    folders.get_output_directory = lambda: directory
    folders.get_temp_directory = lambda: directory
    folders.get_save_image_path = _get_save_image_path
    sys.modules["folder_paths"] = folders


def _get_save_image_path(prefix, output_dir, *args):
    subfolder = os.path.dirname(os.path.normpath(prefix))
    filename = os.path.basename(os.path.normpath(prefix))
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


def _load(directory):
    _SAVED.clear()
    _install_stubs(directory)
    return load_node("test_save_svg_pkg", "nodes/io/save_svg.py")


def _jpeg(size, quality=95, color=(30, 90, 160)):
    buf = std_io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _svg_with_image(raw: bytes, sub="jpeg", attr="href", quote='"', mime=None):
    payload = base64.b64encode(raw).decode("ascii")
    mime = mime or f"image/{sub}"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        'xmlns:xlink="http://www.w3.org/1999/xlink" '
        'viewBox="0 0 900 1200" width="900" height="1200">'
        f'<image {attr}={quote}data:{mime};base64,{payload}{quote} '
        'x="0" y="0" width="900" height="1200" />'
        "</svg>"
    )


def _decode_first_image(svg_text):
    import re

    match = re.search(
        r"data:image/(?P<sub>[A-Za-z0-9.+-]+);base64,(?P<payload>[^\"']+)",
        svg_text,
    )
    return Image.open(std_io.BytesIO(base64.b64decode(match.group("payload"))))


class OptimizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.node = _load(self.tmp.name)

    def test_inlines_use_reference_into_layer(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
            '<defs><g id="title-group"><text x="50" y="50">HELLO</text></g></defs>'
            '<g id="layer-typography"><use href="#title-group" fill="#ffffff" /></g>'
            "</svg>"
        )
        out, count = self.node._inline_use_references(svg)
        self.assertEqual(count, 1)
        self.assertNotIn("<use", out)
        self.assertIn("HELLO", out)
        self.assertIn('fill="#ffffff"', out)
        self.assertIn('id="layer-typography"', out)
        self.assertIn("<text", out)

    def test_inlines_xlink_use_and_translate(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            'xmlns:xlink="http://www.w3.org/1999/xlink">'
            '<defs><g id="shape"><rect width="10" height="10" /></g></defs>'
            '<g><use xlink:href="#shape" x="5" y="7" fill="#000" /></g>'
            "</svg>"
        )
        out, count = self.node._inline_use_references(svg)
        self.assertEqual(count, 1)
        self.assertIn("translate(5,7)", out)
        self.assertIn("<rect", out)

    def test_unresolved_use_is_left_alone(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><use href="#missing" /></svg>'
        out, count = self.node._inline_use_references(svg)
        self.assertEqual(count, 0)
        self.assertEqual(out, svg)

    def test_image_href_becomes_xlink(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">'
            '<image href="data:image/png;base64,AAAA" width="10" height="10" />'
            "</svg>"
        )
        out, count = self.node._add_xlink_href(svg)
        self.assertEqual(count, 1)
        self.assertIn('xlink:href="data:image/png;base64,AAAA"', out)
        self.assertIn('xmlns:xlink="http://www.w3.org/1999/xlink"', out)
        self.assertNotIn(' href="data:', out)

    def test_existing_xlink_and_anchor_href_untouched(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            'xmlns:xlink="http://www.w3.org/1999/xlink">'
            '<a href="https://example.com">'
            '<image xlink:href="data:image/png;base64,AA" />'
            "</a></svg>"
        )
        out, count = self.node._add_xlink_href(svg)
        self.assertEqual(count, 0)
        self.assertEqual(out, svg)

    def test_metadata_injected_once(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
        once = self.node._inject_metadata(svg, {"prompt": {"1": {}}})
        twice = self.node._inject_metadata(once, {"prompt": {"1": {}}})
        self.assertIn("<metadata>", once)
        self.assertEqual(once, twice)

    def test_workflow_desc_for_custom_scripts(self):
        meta = {
            "prompt": {"1": {}},
            "workflow": {"nodes": [{"id": 1, "type": "KSampler"}], "links": []},
        }
        svg = '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
        out = self.node._inject_workflow_desc(svg, meta)
        match = re.search(r"<desc>(.*?)</desc>", out, re.S)
        self.assertIsNotNone(match)
        payload = (
            match.group(1)
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
        )
        self.assertEqual(json.loads(payload)["nodes"][0]["type"], "KSampler")
        self.assertLess(out.index("<desc>"), out.rindex("</svg>"))

    def test_workflow_desc_replaces_previous_comfy_desc(self):
        meta = {"workflow": {"nodes": [{"id": 2, "type": "SaveImage"}], "links": []}}
        first = self.node._inject_workflow_desc(
            '<svg xmlns="http://www.w3.org/2000/svg"></svg>', meta
        )
        second = self.node._inject_workflow_desc(first, meta)
        self.assertEqual(second.count("<desc>"), 1)

    def test_workflow_desc_skipped_without_workflow(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
        out = self.node._inject_workflow_desc(svg, {"prompt": {"1": {}}})
        self.assertEqual(out, svg)


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.node = _load(self.tmp.name)

    def test_writes_file_and_preserves_bitmap_size(self):
        svg = _svg_with_image(_jpeg((400, 400)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input,
                filename="svg/ComfyUI",
            )
        )
        path = Path(values[0])
        self.assertTrue(path.exists())
        self.assertEqual(path.parent, Path(self.tmp.name) / "svg")
        text = path.read_text(encoding="utf-8")
        self.assertEqual(_decode_first_image(text).size, (400, 400))
        self.assertEqual(len(_SAVED), 1)
        self.assertEqual(_SAVED[0].filename, path.name)
        self.assertEqual(_SAVED[0].subfolder, "svg")

    def test_absolute_path_bypasses_output_dir(self):
        outside = tempfile.TemporaryDirectory()
        self.addCleanup(outside.cleanup)
        target = Path(outside.name) / "poster"
        svg = _svg_with_image(_jpeg((120, 120)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input,
                filename=str(target),
                auto_increment=False,
            )
        )
        path = Path(values[0])
        self.assertEqual(path, target.with_suffix(".svg"))
        self.assertTrue(path.exists())
        self.assertEqual(len(_SAVED), 1)
        self.assertEqual(_SAVED[0].folder_type, "temp")

    def test_empty_input_is_a_noop(self):
        values = asyncio.run(self.node.SaveSVG.execute(svg=None))
        self.assertEqual(values[0], "")
        self.assertEqual(_SAVED, [])

    def test_empty_svg_list_is_a_noop(self):
        values = asyncio.run(self.node.SaveSVG.execute(svg=[]))
        self.assertEqual(values[0], "")
        self.assertEqual(_SAVED, [])

    def test_none_wrapped_svg_is_a_noop(self):
        values = asyncio.run(self.node.SaveSVG.execute(svg=(None,)))
        self.assertEqual(values[0], "")
        self.assertEqual(_SAVED, [])

    def test_svg_list_saves_every_item(self):
        svg_a = _svg_with_image(_jpeg((64, 64)))
        svg_b = _svg_with_image(_jpeg((80, 80)))
        svg_list = [
            types.SimpleNamespace(data=[std_io.BytesIO(svg_a.encode("utf-8"))]),
            types.SimpleNamespace(data=[std_io.BytesIO(svg_b.encode("utf-8"))]),
        ]
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_list,
                filename="svg/batch",
                auto_increment=True,
                save_output=True,
                save_metadata=False,
            )
        )
        paths = values[0].split("\n")
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(Path(path).is_file() for path in paths))
        self.assertEqual(len(_SAVED), 2)

    def test_wrapped_widget_inputs_are_unwrapped(self):
        svg = _svg_with_image(_jpeg((64, 64)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=[svg_input],
                filename=["wrapped"],
                auto_increment=[False],
                save_output=[True],
                save_metadata=[False],
            )
        )
        self.assertEqual(Path(values[0]).name, "wrapped.svg")

    def test_save_output_false_writes_temp_preview_only(self):
        svg = _svg_with_image(_jpeg((200, 200)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input,
                filename="svg/disabled",
                save_output=False,
            )
        )
        self.assertEqual(values[0], "")
        self.assertFalse((Path(self.tmp.name) / "svg" / "disabled_00001_.svg").exists())
        preview = (
            Path(self.tmp.name)
            / "1hew_preview"
            / "svg"
            / "disabled_00001_.svg"
        )
        self.assertTrue(preview.exists())
        self.assertEqual(len(_SAVED), 1)
        self.assertEqual(_SAVED[0].folder_type, "temp")

    def test_save_metadata_toggle(self):
        self.node.SaveSVG.hidden = types.SimpleNamespace(
            prompt={"1": {"class_type": "Stub"}},
            extra_pnginfo={"workflow": {"nodes": []}},
        )
        self.addCleanup(delattr, self.node.SaveSVG, "hidden")
        svg = _svg_with_image(_jpeg((200, 200)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])

        with_meta = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input, filename="svg/with_meta", save_metadata=True
            )
        )
        text = Path(with_meta[0]).read_text(encoding="utf-8")
        self.assertIn("<metadata>", text)
        self.assertIn('"prompt"', text)
        self.assertIn('"workflow"', text)

        without_meta = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input, filename="svg/no_meta", save_metadata=False
            )
        )
        text = Path(without_meta[0]).read_text(encoding="utf-8")
        self.assertNotIn("<metadata", text)
        self.assertNotIn('"prompt"', text)

    def test_execute_embeds_workflow_desc(self):
        self.node.SaveSVG.hidden = types.SimpleNamespace(
            prompt={"1": {"class_type": "Stub"}},
            extra_pnginfo={
                "workflow": {"nodes": [{"id": 1, "type": "KSampler"}], "links": []}
            },
        )
        self.addCleanup(delattr, self.node.SaveSVG, "hidden")
        svg = _svg_with_image(_jpeg((120, 120)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(svg=svg_input, filename="svg/desc")
        )
        text = Path(values[0]).read_text(encoding="utf-8")
        self.assertIn("<metadata>", text)
        match = re.search(r"<desc>(.*?)</desc>", text, re.S)
        self.assertIsNotNone(match)
        payload = (
            match.group(1)
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&")
        )
        self.assertEqual(json.loads(payload)["nodes"][0]["type"], "KSampler")

    def test_save_metadata_replaces_upstream_comfy_block(self):
        self.node.SaveSVG.hidden = types.SimpleNamespace(
            prompt={"2": {"class_type": "Current"}},
            extra_pnginfo={"workflow": {"nodes": [{"id": 2}]}},
        )
        self.addCleanup(delattr, self.node.SaveSVG, "hidden")
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<metadata><![CDATA[{"prompt": {"1": {"class_type": "Stale"}}}]]>'
            "</metadata>"
            '<rect width="1" height="1" /></svg>'
        )
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input, filename="svg/replaced", save_metadata=True
            )
        )
        text = Path(values[0]).read_text(encoding="utf-8")
        self.assertEqual(text.count("<metadata"), 1)
        self.assertIn("Current", text)
        self.assertNotIn("Stale", text)

    def test_save_metadata_false_strips_comfy_block_only(self):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<metadata><![CDATA[{"prompt": {"1": {"class_type": "Stale"}}}]]>'
            "</metadata>"
            "<metadata><dc:title>keep me</dc:title></metadata>"
            '<rect width="1" height="1" /></svg>'
        )
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input, filename="svg/stripped", save_metadata=False
            )
        )
        text = Path(values[0]).read_text(encoding="utf-8")
        self.assertNotIn("Stale", text)
        self.assertIn("keep me", text)

    def test_auto_increment_uses_highest_existing_number(self):
        out_dir = Path(self.tmp.name) / "svg"
        out_dir.mkdir()
        (out_dir / "ComfyUI_00001_.svg").write_text("<svg/>", encoding="utf-8")
        (out_dir / "ComfyUI_00005_.svg").write_text("<svg/>", encoding="utf-8")
        svg = _svg_with_image(_jpeg((80, 80)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input,
                filename="svg/ComfyUI",
                auto_increment=True,
            )
        )
        self.assertEqual(Path(values[0]).name, "ComfyUI_00006_.svg")

    def test_execute_applies_illustrator_fixes_by_default(self):
        raw = _jpeg((80, 80))
        payload = base64.b64encode(raw).decode("ascii")
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
            '<defs><g id="shape"><rect width="10" height="10" fill="#333" /></g></defs>'
            '<use href="#shape" />'
            f'<image href="data:image/jpeg;base64,{payload}" width="10" height="10" />'
            "</svg>"
        )
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(
                svg=svg_input,
                filename="svg/illustrator",
            )
        )
        text = Path(values[0]).read_text(encoding="utf-8")
        self.assertNotIn("<use", text)
        self.assertIn('<rect width="10" height="10" fill="#333" />', text)
        self.assertIn("xlink:href=\"data:image/jpeg;base64,", text)
        self.assertIn('xmlns:xlink="http://www.w3.org/1999/xlink"', text)

    def test_schema_exposes_only_save_options(self):
        schema = self.node.SaveSVG.define_schema()
        names = [item["id"] for item in schema["inputs"]]
        self.assertEqual(
            names,
            ["svg", "filename", "auto_increment", "save_output", "save_metadata"],
        )

    def test_execute_default_keeps_bitmap_size(self):
        svg = _svg_with_image(_jpeg((400, 400)))
        svg_input = types.SimpleNamespace(data=[std_io.BytesIO(svg.encode("utf-8"))])
        values = asyncio.run(
            self.node.SaveSVG.execute(svg=svg_input, filename="svg/raw")
        )
        text = Path(values[0]).read_text(encoding="utf-8")
        self.assertEqual(_decode_first_image(text).size, (400, 400))


if __name__ == "__main__":
    unittest.main(verbosity=2)
