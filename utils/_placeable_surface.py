"""Mask Placeable Surface：用 MoGe 朝上法线与 WeVisOne-VL 分割提取可放置表面遮罩。

MoGe 朝上法线推理、WeVisOne 查询与实例解析、表面组装（求交/去重/补洞/多边形/排序）、
预览渲染与批量输出构造都在这里，节点文件只保留 schema 与执行入口。
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import time
import weakref
from collections.abc import Mapping
from contextlib import contextmanager

import cv2
import numpy as np
import torch

DEFAULT_WEVISONE_PROMPTS = (
    "floor, rug, tabletop, desk surface, shelf board, seat cushion, "
    "chair seat, sofa seat, bed, countertop, cabinet top, oven top"
)
DEFAULT_WEVISONE_ALPHA_THRESHOLD = 0.5
CACHE_SCHEMA_VERSION = "1"
DEFAULT_CACHE_MAX_ENTRIES = 128

_CACHE_LOCK = threading.RLock()
_MODEL_FINGERPRINT_CACHES = {
    "moge": weakref.WeakKeyDictionary(),
    "wevisone": weakref.WeakKeyDictionary(),
}

# 固定调色板（RGB 0-255），按区域序号循环使用。
_PALETTE = [
    (0, 200, 90),
    (0, 170, 255),
    (255, 185, 40),
    (190, 90, 255),
    (0, 210, 210),
    (255, 90, 140),
    (150, 215, 50),
    (255, 140, 50),
    (90, 130, 255),
    (230, 220, 60),
]


# ---------------------------------------------------------------------------
# 提示词与分割后端辅助
# ---------------------------------------------------------------------------


def _parse_prompt_list(text: str) -> list[str]:
    if not text:
        return []
    normalized = str(text).replace("，", ",").replace("\n", ",").replace("\r", ",")
    terms: list[str] = []
    seen: set[str] = set()
    for part in normalized.split(","):
        term = part.strip()
        if not term:
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(term)
    return terms


def require_moge_model(moge_model) -> None:
    if moge_model is None or not callable(getattr(moge_model, "infer", None)):
        raise ValueError(
            "需要连接 MoGe 模型：请使用核心 LoadMoGeModel 输出的 MOGE_MODEL"
            "（推荐 MoGe-3 ViT-L 的 moge_3_vitl_fp16.safetensors，兼容带 normal 头的 MoGe-2 权重）。"
        )


def infer_moge_geometry(
    moge_model,
    frames: torch.Tensor,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    """一次对整个批次调用 MoGe 法线推理；模型换入由 MoGe 模型内部 model_management 负责。"""
    batch, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    require_moge_model(moge_model)
    bchw = frames.movedim(-1, -3).contiguous()
    infer_extra = {}
    if getattr(moge_model, "version", None) == "v3":
        # MoGe-3 的法线来自 normal_head，不依赖稀疏 refiner；默认 refine_steps=3 在高分辨率下极慢且爆显存。
        infer_extra["refine_steps"] = 0
    geometry = moge_model.infer(
        bchw,
        resolution_level=resolution,
        force_projection=True,
        apply_mask=False,
        **infer_extra,
    )
    normal = geometry.get("normal")
    if normal is None:
        points = geometry.get("points")
        if points is None:
            raise ValueError(
                "MoGe 模型没有输出 normal/points；请使用带 normal 头的 MoGe-3 ViT-L"
                "（moge_3_vitl_fp16.safetensors）或 MoGe-2 权重"
                "（例如 moge_2_vitl_normal_fp16.safetensors）。"
            )
        normal = _normals_from_points(points.detach().to(torch.float32))
        del points
    normal_np = normal.detach().to(device="cpu", dtype=torch.float32).numpy()
    mask_t = geometry.get("mask")
    valid_np = (
        mask_t.detach().to(device="cpu", dtype=torch.float32).numpy() > 0.5
        if mask_t is not None
        else np.ones((batch, height, width), dtype=bool)
    )
    del geometry, normal, mask_t
    return normal_np, valid_np


def _validate_wevisone_clip(clip) -> None:
    model = getattr(clip, "cond_stage_model", None)
    if not callable(getattr(model, "decode_masks", None)):
        raise ValueError(
            "wevisone_clip 不是 WeVisOne-VL 的 CLIP：请用核心 CLIPLoader（type 保持 stable_diffusion）"
            "加载 wevisone_vl_4b / 2b 权重，不要接其他文本编码器。"
        )


def _wevisone_query(prompts: str) -> str:
    return ", ".join(_parse_prompt_list(prompts))


def _flatten_wevisone_boxes(bboxes) -> list[dict]:
    flat: list[dict] = []

    def visit(item) -> None:
        if isinstance(item, dict):
            flat.append(item)
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(bboxes)
    return flat


def _wevisone_instances_from_output(
    output,
    frame_shape: tuple[int, int],
    alpha_threshold: float = DEFAULT_WEVISONE_ALPHA_THRESHOLD,
    min_instance_area: int = 300,
) -> list[tuple[str, np.ndarray]]:
    if output is None:
        return []
    if not isinstance(output, (tuple, list)):
        # 核心节点返回 NodeOutput 对象（.args 元组，支持下标但不支持 len/布尔判断）。
        output = getattr(output, "args", None)
        if output is None:
            try:
                output = tuple(output)
            except TypeError:
                return []
    if len(output) < 1:
        return []
    masks = output[0]
    if isinstance(masks, torch.Tensor):
        masks_np = masks.detach().to(device="cpu", dtype=torch.float32).numpy()
    else:
        try:
            masks_np = np.asarray(masks, dtype=np.float32)
        except Exception:
            return []
    if masks_np.ndim == 2:
        masks_np = masks_np[None]
    elif masks_np.ndim == 4:
        if int(masks_np.shape[0]) != 1:
            return []
        masks_np = masks_np[0]
    if masks_np.ndim != 3:
        return []
    boxes = _flatten_wevisone_boxes(output[1] if len(output) > 1 else None)
    height, width = int(frame_shape[0]), int(frame_shape[1])
    threshold = float(np.clip(alpha_threshold, 0.0, 1.0))
    min_area = max(0, int(min_instance_area))
    instances: list[tuple[str, np.ndarray]] = []
    for index in range(min(int(masks_np.shape[0]), len(boxes))):
        alpha = masks_np[index]
        if alpha.shape != (height, width):
            continue
        alpha = np.nan_to_num(alpha, nan=0.0, posinf=1.0, neginf=0.0, copy=False)
        binary = alpha > threshold
        if int(binary.sum()) < min_area:
            continue
        label = str(boxes[index].get("label") or "").strip() or "object"
        instances.append((label, binary))
    return instances


def _run_wevisone_prompts(
    wevisone_detect_cls,
    wevisone_clip,
    frame_tensor: torch.Tensor,
    query: str,
    alpha_threshold: float = DEFAULT_WEVISONE_ALPHA_THRESHOLD,
    min_instance_area: int = 300,
) -> list[tuple[str, np.ndarray]]:
    if wevisone_detect_cls is None or not str(query or "").strip():
        return []
    # 核心节点内部完成 clip.tokenize/generate/decode_masks 的模型换入与量化上下文。
    output = wevisone_detect_cls.execute(
        clip=wevisone_clip,
        image=frame_tensor,
        task="segmentation",
        query=str(query),
        individual_masks=True,
    )
    return _wevisone_instances_from_output(
        output,
        (int(frame_tensor.shape[1]), int(frame_tensor.shape[2])),
        alpha_threshold,
        min_instance_area,
    )


@contextmanager
def _pytorch_attention_for_xformers():
    """RTX 50 等新架构上 xformers 可能缺少算子，WeVisOne 的 mask 解码会触发 NotImplementedError。

    仅在调用分割后端期间把 detector 模块的 attention 切换到 PyTorch SDPA，退出即恢复；
    WeVisOne 的 SplitMHA 复用同一模块全局名，模型权重与显存管理不受影响。
    """
    try:
        import comfy.ldm.modules.attention as attention_module
        import comfy.ldm.sam3.detector as detector_module
        import comfy.model_management as model_management
    except Exception:
        yield
        return

    original = getattr(detector_module, "optimized_attention", None)
    xformers_attention = getattr(attention_module, "attention_xformers", None)
    pytorch_attention = getattr(attention_module, "attention_pytorch", None)
    should_switch = (
        original is not None
        and pytorch_attention is not None
        and xformers_attention is not None
        and original is xformers_attention
        and model_management.xformers_enabled()
    )
    if not should_switch:
        yield
        return

    detector_module.optimized_attention = pytorch_attention
    try:
        yield
    finally:
        detector_module.optimized_attention = original


def _normals_from_points(points: torch.Tensor) -> torch.Tensor:
    """与核心 nodes_moge 相同的由点云估计法线逻辑（OpenCV 相机系，Y 向下）。"""
    finite = torch.isfinite(points).all(dim=-1)
    pts = torch.where(finite.unsqueeze(-1), points, torch.zeros_like(points))
    dx = pts[..., :, 2:, :] - pts[..., :, :-2, :]
    dy = pts[..., 2:, :, :] - pts[..., :-2, :, :]
    dx = torch.nn.functional.pad(dx.permute(0, 3, 1, 2), (1, 1, 0, 0)).permute(0, 2, 3, 1)
    dy = torch.nn.functional.pad(dy.permute(0, 3, 1, 2), (0, 0, 1, 1)).permute(0, 2, 3, 1)
    n = torch.cross(dy, dx, dim=-1)
    n = torch.nn.functional.normalize(n, dim=-1)
    return torch.where(finite.unsqueeze(-1), n, torch.zeros_like(n))


def _up_map(normal_hwc: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """相机系 Y 向下：-n_y 越大越朝上；轻微高斯平滑抑制法线噪声。"""
    up = (-normal_hwc[..., 1]).astype(np.float32)
    if sigma > 0:
        up = cv2.GaussianBlur(up, (0, 0), float(sigma))
    return up


# ---------------------------------------------------------------------------
# 表面组装（纯 NumPy/OpenCV，便于单测）
# ---------------------------------------------------------------------------


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size), int(size)))


def _components(mask: np.ndarray, close_k: int, open_k: int, min_area: int) -> list[np.ndarray]:
    binary = (mask.astype(np.uint8)) * 255
    if close_k > 0:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _ellipse(close_k))
    if open_k > 0:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _ellipse(open_k))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    components: list[np.ndarray] = []
    for index in range(1, count):
        if int(stats[index, cv2.CC_STAT_AREA]) >= int(min_area):
            components.append(labels == index)
    return components


def _fill_small_holes(mask: np.ndarray, max_hole: int = 4000) -> np.ndarray:
    binary = (mask.astype(np.uint8)) * 255
    inverse = 255 - binary
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inverse, connectivity=8)
    # 与画布边缘连通的背景不算孔洞；小图里画布外背景也可能小于 max_hole。
    border_labels = set(
        np.unique(
            np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
        ).tolist()
    )
    filled = mask.astype(bool).copy()
    for index in range(1, count):
        if index in border_labels:
            continue
        if int(stats[index, cv2.CC_STAT_AREA]) < int(max_hole):
            filled[labels == index] = True
    return filled


def _bbox(mask: np.ndarray) -> list[int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x0, y0 = int(xs.min()), int(ys.min())
    return [x0, y0, int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1]


def _polygon(mask: np.ndarray, eps_ratio: float = 0.005) -> list[list[int]]:
    contours, _ = cv2.findContours((mask.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    epsilon = float(eps_ratio) * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    return [[int(x), int(y)] for x, y in approx.tolist()]


def _centroid(mask: np.ndarray) -> list[int]:
    moments = cv2.moments(mask.astype(np.uint8))
    if moments["m00"] <= 0:
        bbox = _bbox(mask)
        return [bbox[0] + bbox[2] // 2, bbox[1] + bbox[3] // 2]
    cx = int(round(moments["m10"] / moments["m00"]))
    cy = int(round(moments["m01"] / moments["m00"]))
    return [cx, cy]


def _iou(a: np.ndarray, b: np.ndarray, bbox_a: list[int] | None = None, bbox_b: list[int] | None = None) -> float:
    if bbox_a is not None and bbox_b is not None:
        ax, ay, aw, ah = bbox_a
        bx, by, bw, bh = bbox_b
        if ax >= bx + bw or bx >= ax + aw or ay >= by + bh or by >= ay + ah:
            return 0.0
    inter = int(np.logical_and(a, b).sum())
    if inter == 0:
        return 0.0
    union = int(a.sum()) + int(b.sum()) - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _is_sliver(component: np.ndarray, max_area: int, min_fill: float) -> bool:
    area = int(component.sum())
    if area >= max_area:
        return False
    _x, _y, w, h = _bbox(component)
    box = w * h
    return box > 0 and float(area) / float(box) < min_fill


def _assemble_surfaces(
    *,
    up: np.ndarray,
    valid: np.ndarray,
    instances: list[tuple[str, np.ndarray]],
    up_threshold: float = 0.72,
    sliver_max_area: int = 5000,
    sliver_min_fill: float = 0.18,
    contain_overlap: float = 0.6,
    min_area: int = 1200,
) -> list[dict]:
    """把 WeVisOne 实例掩码与朝上法线组合成互不重叠的表面列表。

    - 每个实例 matte 先与朝上法线按 up_threshold 求交，再做形态学清理与连通域拆分；
    - 细长低填充碎片（阴影缝、边缘描边）丢弃；
    - 与已接受表面大部分重叠或高度相似的候选丢弃。
    """
    up = np.asarray(up, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)

    candidates: list[tuple[np.ndarray, str]] = []
    for label, mask in instances:
        mask = mask.astype(bool)
        if not mask.any():
            continue
        raw = mask & (up > up_threshold) & valid
        for component in _components(raw, 5, 5, min_area):
            if _is_sliver(component, sliver_max_area, sliver_min_fill):
                continue
            candidates.append((component, label))

    candidates.sort(key=lambda item: -int(item[0].sum()))
    accepted: list[tuple[np.ndarray, str, list[int], int]] = []
    covered = np.zeros(valid.shape, dtype=bool)
    for mask, label in candidates:
        area = int(mask.sum())
        if area <= 0:
            continue
        if float((mask & covered).sum()) / float(area) > 0.55:
            continue
        bbox = _bbox(mask)
        duplicate = False
        for other, _other_label, other_bbox, other_area in accepted:
            overlap = float((mask & other).sum())
            if overlap <= 0:
                continue
            smaller = min(area, other_area)
            if smaller > 0 and overlap / float(smaller) > contain_overlap:
                duplicate = True
                break
            if _iou(mask, other, bbox, other_bbox) > 0.45:
                duplicate = True
                break
        if duplicate:
            continue
        accepted.append((mask, label, bbox, area))
        covered |= mask

    surfaces: list[dict] = []
    for mask, label, _bbox_value, _area in accepted:
        filled = _fill_small_holes(mask)
        surfaces.append(
            {
                "mask": filled,
                "label": label,
                "source": "direct",
                "area": int(filled.sum()),
                "up_mean": round(float(up[filled].mean()), 3) if filled.any() else 0.0,
                "bbox": _bbox(filled),
                "centroid": _centroid(filled),
                "polygon": _polygon(filled),
            }
        )
    surfaces.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
    return surfaces


def _render_preview(
    frame_np: np.ndarray,
    surfaces: list[dict],
    records: list[dict],
) -> np.ndarray:
    preview = np.asarray(frame_np, dtype=np.float32).copy()
    if not surfaces:
        return preview
    for surface, record in zip(surfaces, records):
        color = np.array(_PALETTE[(record["id"] - 1) % len(_PALETTE)], dtype=np.float32) / 255.0
        mask = surface["mask"]
        preview[mask] = preview[mask] * 0.55 + color * 0.45
        polygon = np.array(surface["polygon"], dtype=np.int32)
        if polygon.shape[0] >= 3:
            cv2.polylines(preview, [polygon], True, (1.0, 1.0, 1.0), 3, cv2.LINE_AA)
            cv2.polylines(preview, [polygon], True, tuple(float(c) for c in color), 1, cv2.LINE_AA)
        cx, cy = surface["centroid"]
        text = str(record["id"])
        # OpenCV 5 的 putText 只接受 CV_8U 画布，先在两张 8 位层上描边/填充再合成到 float 预览。
        stroke_layer = np.zeros(preview.shape[:2], dtype=np.uint8)
        fill_layer = np.zeros(preview.shape[:2], dtype=np.uint8)
        cv2.putText(stroke_layer, text, (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 4, cv2.LINE_AA)
        cv2.putText(fill_layer, text, (cx - 8, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
        stroke_alpha = stroke_layer.astype(np.float32)[..., None] / 255.0
        fill_alpha = fill_layer.astype(np.float32)[..., None] / 255.0
        preview = preview * (1.0 - stroke_alpha)
        preview = preview * (1.0 - fill_alpha) + fill_alpha
    return preview


# ---------------------------------------------------------------------------
# 按内容寻址的帧结果磁盘缓存
# ---------------------------------------------------------------------------


def _cache_root_dir() -> str:
    override = os.environ.get("HEW_PLACEABLE_SURFACE_CACHE_DIR")
    base = override if override else os.path.join(tempfile.gettempdir(), "1hew_mask_placeable_surface_cache")
    return os.path.join(base, f"v{CACHE_SCHEMA_VERSION}")


def _cache_max_entries() -> int:
    raw = os.environ.get("HEW_PLACEABLE_SURFACE_CACHE_MAX_ENTRIES")
    if raw:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    return DEFAULT_CACHE_MAX_ENTRIES


def _state_dict_items(root):
    if root is None:
        return None
    state_dict = getattr(root, "state_dict", None)
    if not callable(state_dict):
        return None
    try:
        state = state_dict()
    except Exception:
        return None
    if not isinstance(state, Mapping):
        return None
    try:
        return sorted(state.items(), key=lambda item: str(item[0]))
    except Exception:
        return None


def _state_signature(root) -> str:
    items = _state_dict_items(root)
    if not items:
        return ""
    digest = hashlib.sha256()
    for name, value in items:
        try:
            shape = tuple(getattr(value, "shape", ()))
            dtype = str(getattr(value, "dtype", ""))
            layout = str(getattr(value, "_layout_cls", "") or getattr(value, "layout_type", ""))
            digest.update(f"{name}|{type(value).__name__}|{shape}|{dtype}|{layout}\n".encode("utf-8"))
        except Exception:
            digest.update(f"{name}\n".encode("utf-8"))
    return digest.hexdigest()


def _object_attr_signature(root) -> str:
    digest = hashlib.sha256()
    digest.update(type(root).__name__.encode("utf-8"))
    attrs = getattr(root, "__dict__", {})
    if isinstance(attrs, Mapping):
        for name in sorted(attrs):
            if name.startswith("_"):
                continue
            value = attrs[name]
            if isinstance(value, (str, int, float, bool, type(None))):
                digest.update(f"|{name}={value!r}".encode("utf-8"))
    return digest.hexdigest()


def _model_fingerprint(model, role: str) -> str:
    if model is None:
        return f"{role}:none"
    cache = _MODEL_FINGERPRINT_CACHES.get(role)
    if cache is not None:
        try:
            cached = cache.get(model)
            if isinstance(cached, str) and cached:
                return cached
        except TypeError:
            cache = None
    digest = hashlib.sha256()
    digest.update(f"{CACHE_SCHEMA_VERSION}|{role}|{type(model).__name__}|".encode("utf-8"))
    for attr in ("version", "mask_threshold", "num_tokens_range"):
        value = getattr(model, attr, None)
        if value is not None and not callable(value):
            digest.update(f"{attr}={value!r}|".encode("utf-8"))
    if role == "wevisone":
        inner = getattr(model, "cond_stage_model", None)
    else:
        inner = getattr(model, "model", None)
    if inner is None:
        inner = model
    digest.update(f"inner={type(inner).__name__}|".encode("utf-8"))
    signature = _state_signature(inner)
    if not signature:
        signature = _object_attr_signature(inner)
    digest.update(signature.encode("utf-8"))
    result = digest.hexdigest()
    if cache is not None:
        try:
            cache[model] = result
        except TypeError:
            pass
    return result


def _frame_content_hash(frame: torch.Tensor) -> str:
    if not isinstance(frame, torch.Tensor):
        frame = torch.as_tensor(frame)
    arr = frame.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(f"{arr.shape}|{arr.dtype}|".encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def _frame_cache_key(
    frame: torch.Tensor,
    *,
    query: str,
    alpha_threshold: float,
    up_threshold: float,
    min_area: int,
    resolution: int,
    moge_fingerprint: str,
    wevisone_fingerprint: str,
) -> str:
    payload = {
        "v": CACHE_SCHEMA_VERSION,
        "frame": _frame_content_hash(frame),
        "query": str(query),
        "alpha_threshold": float(alpha_threshold),
        "up_threshold": float(up_threshold),
        "min_area": int(min_area),
        "resolution": int(resolution),
        "moge": str(moge_fingerprint),
        "wevisone": str(wevisone_fingerprint),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_index_path(base: str) -> str:
    return os.path.join(base, "index.json")


def _load_cache_index(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _save_cache_index(path: str, index: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp_path, "w", encoding="utf-8") as file:
        json.dump(index, file, ensure_ascii=False, indent=1)
    os.replace(tmp_path, path)


def _trim_cache_index(index: dict, base: str) -> None:
    limit = _cache_max_entries()
    if len(index) <= limit:
        return
    entries = sorted(
        index.items(),
        key=lambda item: float((item[1] or {}).get("last_access", 0.0)) if isinstance(item[1], dict) else 0.0,
    )
    for key, entry in entries[: len(index) - limit]:
        filename = entry.get("file") if isinstance(entry, dict) else None
        if isinstance(filename, str) and filename:
            path = os.path.join(base, filename)
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
        index.pop(key, None)


def _cache_get_surfaces(cache_key: str):
    with _CACHE_LOCK:
        base = _cache_root_dir()
        index_path = _cache_index_path(base)
        index = _load_cache_index(index_path)
        entry = index.get(cache_key)
        if not isinstance(entry, dict):
            return None
        filename = entry.get("file")
        path = (
            os.path.join(base, filename)
            if isinstance(filename, str) and filename
            else os.path.join(base, f"{cache_key}.npz")
        )
        if not os.path.exists(path):
            index.pop(cache_key, None)
            try:
                _save_cache_index(index_path, index)
            except OSError:
                pass
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                meta_raw = data["meta_json"]
                if hasattr(meta_raw, "item"):
                    meta_raw = meta_raw.item()
                meta = json.loads(str(meta_raw))
                masks = np.asarray(data["region_masks"], dtype=np.uint8)
            if not isinstance(meta, list):
                raise ValueError("invalid cache meta")
            surfaces = []
            for i, record in enumerate(meta):
                if not isinstance(record, dict) or i >= len(masks):
                    raise ValueError("invalid cache record")
                surface = dict(record)
                surface["mask"] = masks[i].astype(bool)
                surfaces.append(surface)
            entry["last_access"] = float(time.time())
            index[cache_key] = entry
            _save_cache_index(index_path, index)
            return surfaces
        except Exception:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError:
                pass
            index.pop(cache_key, None)
            try:
                _save_cache_index(index_path, index)
            except OSError:
                pass
            return None


def _cache_put_surfaces(cache_key: str, surfaces: list[dict], height: int, width: int) -> None:
    meta = []
    for surface in surfaces:
        meta.append(
            {
                "label": surface["label"],
                "source": surface["source"],
                "area": int(surface["area"]),
                "up_mean": float(surface["up_mean"]),
                "bbox": [int(v) for v in surface["bbox"]],
                "centroid": [int(v) for v in surface["centroid"]],
                "polygon": [[int(v) for v in point] for point in surface["polygon"]],
            }
        )
    if surfaces:
        region_masks = np.stack(
            [np.asarray(surface["mask"], dtype=np.uint8) for surface in surfaces], axis=0
        )
    else:
        region_masks = np.zeros((0, int(height), int(width)), dtype=np.uint8)
    try:
        meta_json = json.dumps(meta, ensure_ascii=False)
    except Exception:
        return
    with _CACHE_LOCK:
        base = _cache_root_dir()
        filename = f"{cache_key}.npz"
        path = os.path.join(base, filename)
        tmp_path = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
        try:
            os.makedirs(base, exist_ok=True)
            with open(tmp_path, "wb") as file:
                np.savez_compressed(file, region_masks=region_masks, meta_json=np.array(meta_json))
            os.replace(tmp_path, path)
            index_path = _cache_index_path(base)
            index = _load_cache_index(index_path)
            now = float(time.time())
            index[cache_key] = {"file": filename, "created_at": now, "last_access": now}
            _trim_cache_index(index, base)
            _save_cache_index(index_path, index)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 批量输出构造
# ---------------------------------------------------------------------------


def _collect_frame_surfaces(
    frames: torch.Tensor,
    normal_np: np.ndarray,
    valid_np: np.ndarray,
    extract_frame,
) -> list[list[dict]]:
    surfaces_per_frame = []
    with _pytorch_attention_for_xformers():
        for b in range(int(frames.shape[0])):
            frame_tensor = frames[b : b + 1]
            up = _up_map(normal_np[b], sigma=1.5)
            surfaces_per_frame.append(extract_frame(frame_tensor, up, valid_np[b]))
    return surfaces_per_frame


def _build_surface_outputs(frames: torch.Tensor, surfaces_per_frame: list[list[dict]]) -> dict:
    batch, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    union_frames: list[np.ndarray] = []
    region_frames: list[np.ndarray] = []
    preview_frames: list[np.ndarray] = []
    region_records: list[dict] = []
    next_region_id = 1

    for b in range(batch):
        surfaces = surfaces_per_frame[b]
        frame_np = frames[b].numpy()
        union = np.zeros((height, width), dtype=bool)
        for surface in surfaces:
            union |= surface["mask"]
        union_frames.append(union)

        frame_records: list[dict] = []
        for surface in surfaces:
            region_frames.append(surface["mask"])
            record = {
                "image": b,
                "id": next_region_id,
                "label": surface["label"],
                "source": surface["source"],
                "area": surface["area"],
                "up_mean": surface["up_mean"],
                "bbox": surface["bbox"],
                "centroid": surface["centroid"],
                "polygon": surface["polygon"],
            }
            frame_records.append(record)
            region_records.append(record)
            next_region_id += 1

        preview_frames.append(_render_preview(frame_np, surfaces, frame_records))

    count = len(region_records)
    mask_out = torch.from_numpy(np.stack(union_frames, axis=0).astype(np.float32))
    if count > 0:
        region_out = torch.from_numpy(np.stack(region_frames, axis=0).astype(np.float32))
    else:
        region_out = torch.zeros((0, height, width), dtype=torch.float32)
    preview_out = torch.from_numpy(np.stack(preview_frames, axis=0).astype(np.float32))
    regions_json = json.dumps({"regions": region_records}, ensure_ascii=False)
    return {
        "mask": mask_out,
        "region_mask": region_out,
        "preview": preview_out,
        "count": count,
        "regions": regions_json,
    }


def extract_surfaces_for_batch(
    frames: torch.Tensor,
    normal_np: np.ndarray,
    valid_np: np.ndarray,
    extract_frame,
) -> dict:
    """逐帧调用表面提取回调，组装 mask / region_mask / preview / regions JSON。"""
    surfaces_per_frame = _collect_frame_surfaces(frames, normal_np, valid_np, extract_frame)
    return _build_surface_outputs(frames, surfaces_per_frame)


def extract_wevisone_surfaces(
    *,
    frames: torch.Tensor,
    moge_model,
    wevisone_clip,
    wevisone_detect_cls,
    query: str,
    alpha_threshold: float,
    up_threshold: float,
    min_area: int,
    resolution: int,
    use_cache: bool = True,
) -> dict:
    """逐帧运行 MoGe + WeVisOne 并组装表面输出；可按帧内容命中/写入磁盘缓存。"""
    batch, height, width = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    cache_keys: list[str | None] = [None] * batch
    surfaces_per_frame: list[list[dict] | None] = [None] * batch

    if use_cache:
        try:
            moge_fingerprint = _model_fingerprint(moge_model, "moge")
            wevisone_fingerprint = _model_fingerprint(wevisone_clip, "wevisone")
            for b in range(batch):
                key = _frame_cache_key(
                    frames[b],
                    query=query,
                    alpha_threshold=alpha_threshold,
                    up_threshold=up_threshold,
                    min_area=min_area,
                    resolution=resolution,
                    moge_fingerprint=moge_fingerprint,
                    wevisone_fingerprint=wevisone_fingerprint,
                )
                cache_keys[b] = key
                surfaces_per_frame[b] = _cache_get_surfaces(key)
        except Exception:
            cache_keys = [None] * batch
            surfaces_per_frame = [None] * batch

    miss_indices = [b for b in range(batch) if surfaces_per_frame[b] is None]
    if miss_indices:
        miss_frames = frames[miss_indices]
        normal_np, valid_np = infer_moge_geometry(moge_model, miss_frames, resolution)

        def extract_frame(frame_tensor, up, valid):
            instances = _run_wevisone_prompts(
                wevisone_detect_cls,
                wevisone_clip,
                frame_tensor,
                query,
                alpha_threshold,
                min_instance_area=min(int(min_area), 300),
            )
            return _assemble_surfaces(
                up=up,
                valid=valid,
                instances=instances,
                up_threshold=up_threshold,
                min_area=min_area,
            )

        miss_surfaces = _collect_frame_surfaces(miss_frames, normal_np, valid_np, extract_frame)
        for offset, b in enumerate(miss_indices):
            surfaces_per_frame[b] = miss_surfaces[offset]
            key = cache_keys[b]
            if use_cache and key:
                try:
                    _cache_put_surfaces(key, miss_surfaces[offset], height, width)
                except Exception:
                    pass

    return _build_surface_outputs(frames, surfaces_per_frame)


def empty_surface_tensors(height: int, width: int):
    height = max(1, int(height))
    width = max(1, int(width))
    return (
        torch.zeros((1, height, width), dtype=torch.float32),
        torch.zeros((0, height, width), dtype=torch.float32),
        torch.zeros((1, height, width, 3), dtype=torch.float32),
        0,
        json.dumps({"regions": []}, ensure_ascii=False),
    )
