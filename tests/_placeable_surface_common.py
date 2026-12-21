"""Shared pytest setup for the Mask Placeable Surface node tests."""

import sys
import types

import numpy as np
import torch

from _node_loader import load_node


def _install_comfy_stub():
    class _PortType:
        def __init__(self, name):
            self.name = name

        def Input(self, id, *args, **kwargs):
            return {"kind": "input", "type": self.name, "id": id, **kwargs}

        def Output(self, *args, **kwargs):
            return {"kind": "output", "type": self.name, **kwargs}

    class _CustomType:
        def __init__(self, name):
            self.name = name

        def Input(self, id, *args, **kwargs):
            return {"kind": "input", "type": self.name, "id": id, **kwargs}

    io = types.SimpleNamespace(
        ComfyNode=object,
        Schema=lambda **kwargs: kwargs,
        NodeOutput=lambda *values, **kwargs: values,
        NumberDisplay=types.SimpleNamespace(number="number", slider="slider"),
        Custom=_CustomType,
    )
    for name, io_type in {
        "Image": "IMAGE",
        "Mask": "MASK",
        "Model": "MODEL",
        "Clip": "CLIP",
        "Int": "INT",
        "Float": "FLOAT",
        "Boolean": "BOOLEAN",
        "String": "STRING",
        "Combo": "COMBO",
    }.items():
        setattr(io, name, _PortType(io_type))

    latest = types.ModuleType("comfy_api.latest")
    latest.io = io
    latest.ui = types.SimpleNamespace()
    latest.ComfyExtension = object
    package = types.ModuleType("comfy_api")
    package.latest = latest
    sys.modules["comfy_api"] = package
    sys.modules["comfy_api.latest"] = latest


def _load_node_module(package_name, path):
    previous = {
        name: sys.modules.get(name)
        for name in ("comfy_api", "comfy_api.latest")
    }
    _install_comfy_stub()
    try:
        return load_node(package_name, path)
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


H = _load_node_module(
    "placeable_surface_helpers_under_test",
    "utils/_placeable_surface.py",
)
_MOD = _load_node_module(
    "mask_placeable_surface_under_test",
    "nodes/mask/mask_placeable_surface.py",
)
NODE = _MOD.MaskPlaceableSurface

SIZE = 140


def _near(actual, expected, tol=16):
    # 5x5 椭圆形态学开运算会磨掉矩形四角各 1 像素，面积断言留少量容差。
    return abs(int(actual) - int(expected)) <= tol


def _rect(y0, y1, x0, x1, size=SIZE):
    mask = np.zeros((size, size), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def _assemble(up, instances=(), **kwargs):
    kwargs.setdefault("up_threshold", 0.72)
    kwargs.setdefault("min_area", 100)
    return H._assemble_surfaces(
        up=up,
        valid=np.ones(up.shape, dtype=bool),
        instances=list(instances),
        **kwargs,
    )
