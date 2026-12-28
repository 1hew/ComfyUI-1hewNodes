# 保存路径说明：
# - 默认文件名 "svg/ComfyUI"（相对路径）会将 SVG 保存到 ComfyUI 配置的 output 目录下。
# - 输入绝对路径时会跳过 output 目录，直接保存到指定位置。
# - 内嵌的 base64 位图原样写入，不缩放也不重编码：
#   Gemini svg_layering 等上游常把整张位图塞进单个 <image>，本节点只做
#   Illustrator 兼容修正与元数据写入，像素内容保持上游输出。
from __future__ import annotations

import asyncio
import json
import os
import re
import xml.etree.ElementTree as ET
from typing import Optional

import folder_paths
from comfy_api.latest import io, ui

from ...utils._file_ops import (
    is_absolute_like,
    sanitize_filename_prefix,
    split_prefix_to_dir_and_stem,
)
from ...utils._list_inputs import first_input, list_input_items

_PATH_LOCK: Optional[asyncio.Lock] = None

_SVG_NS = "http://www.w3.org/2000/svg"
_XLINK_NS = "http://www.w3.org/1999/xlink"
_INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"

for _prefix, _uri in (("", _SVG_NS), ("xlink", _XLINK_NS), ("inkscape", _INKSCAPE_NS)):
    try:
        ET.register_namespace(_prefix, _uri)
    except ValueError:
        pass

_SVG_TAG_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_IMAGE_TAG_RE = re.compile(r"<image\b[^>]*>", re.IGNORECASE)
_PLAIN_HREF_RE = re.compile(r"(?<!:)\bhref\s*=", re.IGNORECASE)
_METADATA_BLOCK_RE = re.compile(
    r"(?:[ \t]*\r?\n)?[ \t]*<metadata\b[^>]*>.*?</metadata>[ \t]*(?:\r?\n)?",
    re.IGNORECASE | re.DOTALL,
)
_METADATA_COMFY_KEY_RE = re.compile(r'"(?:prompt|workflow)"\s*:')
_DESC_BLOCK_RE = re.compile(
    r"(?:[ \t]*\r?\n)?[ \t]*<desc\b[^>]*>.*?</desc>[ \t]*(?:\r?\n)?",
    re.IGNORECASE | re.DOTALL,
)


def _tag_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _href_value(element: ET.Element) -> str:
    return (
        element.get("href")
        or element.get(f"{{{_XLINK_NS}}}href")
        or ""
    )


def _clone_with_expanded_uses(
    element: ET.Element,
    id_map: dict[str, ET.Element],
    stack: tuple[str, ...],
    counter: list[int],
) -> ET.Element:
    if _tag_name(element.tag) == "use":
        href = _href_value(element).strip()
        target_id = href[1:] if href.startswith("#") else ""
        target = id_map.get(target_id)
        if target is not None and target_id not in stack:
            counter[0] += 1
            wrapper = ET.Element(f"{{{_SVG_NS}}}g")
            for key, value in element.attrib.items():
                if _tag_name(key) in ("href", "x", "y", "width", "height"):
                    continue
                wrapper.set(key, value)
            x = (element.get("x") or "0").strip() or "0"
            y = (element.get("y") or "0").strip() or "0"
            if x != "0" or y != "0":
                translate = f"translate({x},{y})"
                existing = wrapper.get("transform")
                wrapper.set(
                    "transform",
                    f"{existing} {translate}" if existing else translate,
                )
            child = _clone_with_expanded_uses(
                target, id_map, stack + (target_id,), counter
            )
            child.attrib.pop("id", None)
            wrapper.append(child)
            wrapper.text = element.text
            wrapper.tail = element.tail
            return wrapper

    clone = ET.Element(element.tag, dict(element.attrib))
    clone.text = element.text
    clone.tail = element.tail
    for child in list(element):
        clone.append(_clone_with_expanded_uses(child, id_map, stack, counter))
    return clone


def _inline_use_references(svg_text: str) -> tuple[str, int]:
    """Expand internal <use href="#id"> so Illustrator keeps the content.

    Illustrator drops a <use> that points into <defs>, which leaves the
    typography layer empty even though browsers render it. Expanding the
    reference in place (with the use element's presentation attributes
    inherited through a wrapper <g>) keeps the text editable.
    """
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return svg_text, 0
    if not any(_tag_name(el.tag) == "use" for el in root.iter()):
        return svg_text, 0

    id_map = {el.get("id"): el for el in root.iter() if el.get("id")}
    counter = [0]
    new_root = _clone_with_expanded_uses(root, id_map, (), counter)
    if counter[0] == 0:
        return svg_text, 0

    serialized = ET.tostring(new_root, encoding="unicode")
    if svg_text.lstrip().startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    return serialized, counter[0]


def _add_xlink_href(svg_text: str) -> tuple[str, int]:
    """Use xlink:href on <image>; Illustrator 2024 ignores SVG2 href.

    With plain href Illustrator still creates a placed item but renders
    nothing, so the background layer looks empty/transparent.
    """
    root_tag = _SVG_TAG_RE.search(svg_text)
    changed = [0]

    def fix_image(match: re.Match) -> str:
        tag = match.group(0)
        if "xlink:href" in tag:
            return tag
        new_tag, count = _PLAIN_HREF_RE.subn("xlink:href=", tag, count=1)
        changed[0] += count
        return new_tag

    result = _IMAGE_TAG_RE.sub(fix_image, svg_text)
    if not changed[0] or root_tag is None:
        return result, changed[0]

    def declare_namespace(match: re.Match) -> str:
        tag = match.group(0)
        if "xmlns:xlink" in tag:
            return tag
        cut = len(tag) - (2 if tag.endswith("/>") else 1)
        return (
            tag[:cut]
            + ' xmlns:xlink="http://www.w3.org/1999/xlink"'
            + tag[cut:]
        )

    result = _SVG_TAG_RE.sub(declare_namespace, result, count=1)
    return result, changed[0]


def _inject_metadata(svg_text: str, metadata: dict) -> str:
    """Replace the ComfyUI prompt/workflow metadata block.

    Upstream nodes (Gemini svg_layering, ComfyUI's own SaveSVGNode) already
    embed a <metadata> block. Skipping injection whenever one existed left
    save_metadata with no effect, so the ComfyUI block is replaced with the
    current run's prompt while foreign metadata (RDF, licensing) is kept.
    """

    def drop_comfy_block(match: re.Match) -> str:
        if _METADATA_COMFY_KEY_RE.search(match.group(0)):
            return ""
        return match.group(0)

    cleaned = _METADATA_BLOCK_RE.sub(drop_comfy_block, svg_text)
    if not metadata:
        return cleaned

    metadata_json = json.dumps(metadata, indent=2)
    block = (
        "  <metadata>\n"
        "    <![CDATA[\n"
        f"{metadata_json}\n"
        "    ]]>\n"
        "  </metadata>\n"
    )
    match = _SVG_TAG_RE.search(cleaned)
    if match is None:
        return cleaned
    return cleaned[: match.end()] + "\n" + block + cleaned[match.end() :]


def _collect_metadata(cls: type) -> dict:
    hidden = getattr(cls, "hidden", None)
    if hidden is None:
        return {}
    metadata: dict = {}
    prompt = getattr(hidden, "prompt", None)
    if prompt is not None:
        metadata["prompt"] = prompt
    extra = getattr(hidden, "extra_pnginfo", None)
    if isinstance(extra, dict):
        metadata.update(extra)
    return metadata


def _inject_workflow_desc(svg_text: str, metadata: dict) -> str:
    """Append a <desc> workflow block for ComfyUI-Custom-Scripts.

    Its SvgWorkflowImage override intercepts every dropped .svg and only
    looks for <desc>{workflow json}</desc>; without one it swallows the file
    and ComfyUI's native <metadata> loader never runs.
    """
    workflow = metadata.get("workflow")
    if not isinstance(workflow, dict) or not workflow.get("nodes"):
        return svg_text

    def is_previous_comfy_desc(match: re.Match) -> bool:
        inner = re.sub(r"^[^>]*>|</desc>.*$", "", match.group(0), flags=re.DOTALL)
        try:
            data = json.loads(inner.strip())
        except Exception:
            return False
        return isinstance(data, dict) and "nodes" in data

    cleaned = _DESC_BLOCK_RE.sub(
        lambda m: "" if is_previous_comfy_desc(m) else m.group(0), svg_text
    )

    payload = json.dumps(workflow, ensure_ascii=False, separators=(",", ":"))
    payload = (
        payload.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    block = f"<desc>{payload}</desc>"
    end = cleaned.rfind("</svg>")
    if end == -1:
        return cleaned
    return cleaned[:end] + block + cleaned[end:]


def _next_increment_path(directory: str, stem: str) -> str:
    counter = 1
    while True:
        candidate = os.path.join(directory, f"{stem}_{counter:05}_.svg")
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def _preview_filename_prefix(safe_filename_prefix: str) -> str:
    dir_part, stem = split_prefix_to_dir_and_stem(safe_filename_prefix)
    preview_dir = "1hew_preview"
    if dir_part:
        preview_dir = f"{preview_dir}/{dir_part}"
    return f"{preview_dir}/{stem}"


class SaveSVG(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="1hew_SaveSVG",
            display_name="Save SVG",
            category="1hewNodes/io",
            # 列表输入（SVG 列表输出）必须整包接收：否则空列表会让 ComfyUI 逐项映射
            # 取 v[-1] 抛 IndexError，中止整条 prompt。
            is_input_list=True,
            inputs=[
                io.SVG.Input(
                    "svg",
                    optional=True,
                    tooltip="要保存的 SVG；接列表输出时逐项保存；为空或空列表时直接通过。",
                ),
                io.String.Input("filename", default="svg/ComfyUI"),
                io.Boolean.Input(
                    "auto_increment",
                    default=True,
                    tooltip="为 True 时使用 ComfyUI 自动编号规则；为 False 时固定文件名并覆盖。",
                ),
                io.Boolean.Input(
                    "save_output",
                    default=True,
                    tooltip=(
                        "为 True 时写入文件；为 False 时只写临时预览、"
                        "不写入输出目录，并返回空路径。"
                    ),
                ),
                io.Boolean.Input(
                    "save_metadata",
                    default=True,
                    tooltip=(
                        "为 True 时用本次运行的 prompt/workflow 替换 SVG 里的"
                        " ComfyUI 元数据，可拖回 ComfyUI 复现；为 False 时移除。"
                    ),
                ),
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
        svg=None,
        filename: str = "svg/ComfyUI",
        auto_increment: bool = True,
        save_output: bool = True,
        save_metadata: bool = True,
    ) -> io.NodeOutput:
        svg_items = list_input_items(svg)
        if not svg_items:
            return io.NodeOutput("", ui={"images": []})

        contents: list[str] = []
        for svg_item in svg_items:
            for item in getattr(svg_item, "data", []) or []:
                item.seek(0)
                contents.append(item.read().decode("utf-8"))
        if not contents:
            return io.NodeOutput("", ui={"images": []})

        filename_value = first_input(filename, "")
        filename = "" if filename_value is None else str(filename_value)
        auto_increment = bool(first_input(auto_increment, True))
        save_output = bool(first_input(save_output, True))
        save_metadata = bool(first_input(save_metadata, True))

        metadata = _collect_metadata(cls) if save_metadata else {}

        safe_filename_prefix = sanitize_filename_prefix(filename, "svg")

        global _PATH_LOCK
        if _PATH_LOCK is None:
            _PATH_LOCK = asyncio.Lock()

        base_dir = folder_paths.get_output_directory()

        results: list[ui.SavedResult] = []
        file_paths: list[str] = []
        processed: list[str] = []

        async with _PATH_LOCK:
            for svg_text in contents:
                svg_text, inlined = _inline_use_references(svg_text)
                if inlined:
                    print(
                        f"[1hewNodes][Save SVG] 已内联 {inlined} 个 <use> 引用"
                    )
                svg_text, xlinked = _add_xlink_href(svg_text)
                if xlinked:
                    print(
                        f"[1hewNodes][Save SVG] 已将 {xlinked} 个 <image> 的 href 改为 xlink:href"
                    )
                svg_text = _inject_metadata(svg_text, metadata)
                svg_text = _inject_workflow_desc(svg_text, metadata)
                processed.append(svg_text)

            if not save_output:
                results = await cls._write_previews(processed, safe_filename_prefix)
                return io.NodeOutput("", ui={"images": results})

            raw_prefix = str(filename or "").strip()
            abs_prefix = is_absolute_like(raw_prefix)

            if abs_prefix:
                target_dir_raw, stem = split_prefix_to_dir_and_stem(raw_prefix)
                target_dir = (
                    os.path.abspath(target_dir_raw)
                    if target_dir_raw
                    else os.path.abspath(base_dir)
                )
                os.makedirs(target_dir, exist_ok=True)
                for index, optimized in enumerate(processed):
                    if auto_increment:
                        out_path = _next_increment_path(target_dir, stem)
                    elif index == 0:
                        out_path = os.path.join(target_dir, f"{stem}.svg")
                    else:
                        out_path = os.path.join(
                            target_dir, f"{stem}_{index:03d}.svg"
                        )
                    abs_out_path = await cls._write_one(out_path, optimized)
                    file_paths.append(abs_out_path)
                    saved = cls._saved_result(abs_out_path, base_dir)
                    if saved is not None:
                        results.append(saved)
            elif auto_increment:
                full_folder, name, counter, subfolder, _ = (
                    folder_paths.get_save_image_path(
                        safe_filename_prefix, base_dir
                    )
                )
                for index, optimized in enumerate(processed):
                    file = (
                        f"{name.replace('%batch_num%', str(index))}"
                        f"_{counter:05}_.svg"
                    )
                    file_paths.append(
                        await cls._write_one(
                            os.path.join(full_folder, file), optimized
                        )
                    )
                    results.append(
                        ui.SavedResult(file, subfolder, io.FolderType.output)
                    )
                    counter += 1
            else:
                rel_dir_raw, stem = split_prefix_to_dir_and_stem(
                    safe_filename_prefix
                )
                rel_dir = rel_dir_raw.replace("/", os.sep) if rel_dir_raw else ""
                target_dir = os.path.abspath(os.path.join(base_dir, rel_dir))
                os.makedirs(target_dir, exist_ok=True)
                for index, optimized in enumerate(processed):
                    if index == 0:
                        out_path = os.path.join(target_dir, f"{stem}.svg")
                    else:
                        out_path = os.path.join(
                            target_dir, f"{stem}_{index:03d}.svg"
                        )
                    abs_out_path = await cls._write_one(out_path, optimized)
                    file_paths.append(abs_out_path)
                    saved = cls._saved_result(abs_out_path, base_dir)
                    if saved is not None:
                        results.append(saved)

            if not results:
                results = await cls._write_previews(
                    processed, safe_filename_prefix
                )

        return io.NodeOutput("\n".join(file_paths), ui={"images": results})

    @staticmethod
    async def _write_one(path: str, text: str) -> str:
        await asyncio.to_thread(SaveSVG._write_svg_file, path, text)
        return os.path.abspath(path)

    @classmethod
    async def _write_previews(
        cls, texts: list[str], safe_filename_prefix: str
    ) -> list[ui.SavedResult]:
        temp_dir = folder_paths.get_temp_directory()
        full_folder, name, counter, subfolder, _ = (
            folder_paths.get_save_image_path(
                _preview_filename_prefix(safe_filename_prefix), temp_dir
            )
        )
        results: list[ui.SavedResult] = []
        for index, text in enumerate(texts):
            file = (
                f"{name.replace('%batch_num%', str(index))}"
                f"_{counter:05}_.svg"
            )
            await asyncio.to_thread(
                cls._write_svg_file, os.path.join(full_folder, file), text
            )
            results.append(ui.SavedResult(file, subfolder, io.FolderType.temp))
            counter += 1
        return results

    @staticmethod
    def _saved_result(abs_path: str, base_dir: str) -> Optional[ui.SavedResult]:
        try:
            rel_path = os.path.relpath(abs_path, os.path.abspath(base_dir))
        except ValueError:
            return None
        rel_path = rel_path.replace("\\", "/")
        if rel_path.startswith("..") or os.path.isabs(rel_path):
            return None
        subfolder, filename = os.path.split(rel_path)
        return ui.SavedResult(
            filename,
            subfolder,
            io.FolderType.output,
        )

    @staticmethod
    def _write_svg_file(path: str, text: str) -> None:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
