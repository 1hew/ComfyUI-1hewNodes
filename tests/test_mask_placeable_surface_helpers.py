"""Surface assembly rules for Mask Placeable Surface."""

import numpy as np

from _placeable_surface_common import H, SIZE, _assemble, _near, _rect


def test_parse_prompt_list_handles_cjk_commas_newlines_and_duplicates():
    assert H._parse_prompt_list("Table, chair，floor\n rug , TABLE\r\n") == [
        "Table",
        "chair",
        "floor",
        "rug",
    ]
    assert H._parse_prompt_list("") == []


def test_instance_surface_extracts_up_region():
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask = _rect(20, 70, 20, 80)
    up[mask] = 0.9
    surfaces = _assemble(up, instances=[("tabletop", mask)])
    assert len(surfaces) == 1
    surface = surfaces[0]
    assert surface["label"] == "tabletop"
    assert surface["source"] == "direct"
    assert _near(surface["area"], 3000)
    assert surface["bbox"] == [20, 20, 60, 50]
    assert surface["up_mean"] == 0.9
    assert abs(surface["centroid"][0] - 50) <= 1 and abs(surface["centroid"][1] - 45) <= 1
    assert len(surface["polygon"]) >= 4
    assert surface["mask"].dtype == bool
    assert _near(surface["mask"].sum(), 3000)


def test_instance_surface_uses_up_threshold_as_intersection_floor():
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask = _rect(20, 70, 20, 80)
    up[mask] = 0.65
    assert _assemble(up, instances=[("tabletop", mask)]) == []
    relaxed = _assemble(up, instances=[("tabletop", mask)], up_threshold=0.60)
    assert len(relaxed) == 1 and _near(relaxed[0]["area"], 3000)


def test_sliver_fragments_are_dropped_but_compact_fragments_kept():
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    rows, cols = np.indices((SIZE, SIZE))
    diagonal = (np.abs(rows - cols) <= 4) & (rows >= 10) & (rows < 90) & (cols >= 10) & (cols < 90)
    up[diagonal] = 0.9
    assert _assemble(up, instances=[("rug", diagonal)]) == []

    compact = _rect(10, 30, 10, 30)
    up2 = np.zeros((SIZE, SIZE), dtype=np.float32)
    up2[compact] = 0.9
    surfaces = _assemble(up2, instances=[("rug", compact)])
    assert len(surfaces) == 1 and _near(surfaces[0]["area"], 400)


def test_overlapping_duplicates_are_suppressed():
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    first = _rect(20, 60, 20, 70)
    second = _rect(20, 60, 40, 90)
    up[first | second] = 0.9
    surfaces = _assemble(up, instances=[("tabletop", first), ("desk surface", second)])
    assert len(surfaces) == 1
    assert surfaces[0]["label"] == "tabletop"
    assert _near(surfaces[0]["area"], 2000)


def test_surfaces_sorted_top_to_bottom_then_left_to_right():
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    bottom_left = _rect(90, 130, 10, 50)
    top_right = _rect(20, 60, 80, 120)
    top_left = _rect(20, 60, 10, 50)
    up[bottom_left | top_right | top_left] = 0.9
    surfaces = _assemble(
        up,
        instances=[("floor", bottom_left), ("floor", top_right), ("floor", top_left)],
    )
    assert [surface["bbox"][:2] for surface in surfaces] == [[10, 20], [80, 20], [10, 90]]


def test_small_enclosed_hole_is_filled_and_border_background_is_kept():
    mask = _rect(10, 20, 10, 20, size=40)
    mask[14:16, 14:16] = False
    filled = H._fill_small_holes(mask, max_hole=4000)
    assert int(filled.sum()) == 100
    assert not filled[0, 0]
    assert filled[14, 14]

    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    holed = _rect(20, 60, 20, 60)
    holed[38:42, 38:42] = False
    up[holed] = 0.9
    surfaces = _assemble(up, instances=[("tabletop", holed)])
    assert len(surfaces) == 1 and _near(surfaces[0]["area"], 1600) and surfaces[0]["mask"][38, 38]


def test_infer_moge_geometry_passes_refine_steps_zero_for_v3_only():
    import torch

    class _FakeMoGe:
        def __init__(self, version):
            self.version = version
            self.calls = []

        def infer(self, bchw, **kwargs):
            self.calls.append(kwargs)
            batch, _, height, width = bchw.shape
            return {
                "normal": torch.zeros((batch, height, width, 3), dtype=torch.float32),
                "mask": torch.ones((batch, height, width), dtype=torch.float32),
            }

    frames = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
    moge3 = _FakeMoGe("v3")
    H.infer_moge_geometry(moge3, frames, 9)
    assert moge3.calls[0]["refine_steps"] == 0

    moge2 = _FakeMoGe("v2")
    H.infer_moge_geometry(moge2, frames, 9)
    assert "refine_steps" not in moge2.calls[0]


def test_frame_cache_key_depends_on_content_and_all_parameters():
    import torch

    frame = torch.rand((12, 12, 3), dtype=torch.float32)
    kwargs = dict(
        query="floor, tabletop",
        alpha_threshold=0.5,
        up_threshold=0.72,
        min_area=1200,
        resolution=9,
        moge_fingerprint="m1",
        wevisone_fingerprint="w1",
    )
    base = H._frame_cache_key(frame, **kwargs)
    assert H._frame_cache_key(frame.clone(), **kwargs) == base

    changed_frame = frame.clone()
    changed_frame[0, 0, 0] += 1.0
    assert H._frame_cache_key(changed_frame, **kwargs) != base
    for field, value in {
        "query": "floor, tabletop, sofa seat",
        "alpha_threshold": 0.6,
        "up_threshold": 0.8,
        "min_area": 500,
        "resolution": 8,
        "moge_fingerprint": "m2",
        "wevisone_fingerprint": "w2",
    }.items():
        assert H._frame_cache_key(frame, **{**kwargs, field: value}) != base


def test_surface_frame_cache_roundtrip_corruption_and_lru(monkeypatch, tmp_path):
    monkeypatch.setenv("HEW_PLACEABLE_SURFACE_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HEW_PLACEABLE_SURFACE_CACHE_MAX_ENTRIES", "2")
    up = np.zeros((SIZE, SIZE), dtype=np.float32)
    mask = _rect(20, 70, 20, 80)
    up[mask] = 0.9
    surfaces = _assemble(up, instances=[("tabletop", mask)])
    assert len(surfaces) == 1

    H._cache_put_surfaces("key_a", surfaces, SIZE, SIZE)
    loaded = H._cache_get_surfaces("key_a")
    assert loaded is not None and len(loaded) == 1
    assert loaded[0]["label"] == "tabletop"
    assert loaded[0]["area"] == surfaces[0]["area"]
    assert loaded[0]["bbox"] == surfaces[0]["bbox"]
    assert loaded[0]["centroid"] == surfaces[0]["centroid"]
    assert loaded[0]["polygon"] == surfaces[0]["polygon"]
    assert np.array_equal(loaded[0]["mask"], surfaces[0]["mask"])

    H._cache_put_surfaces("key_empty", [], SIZE, SIZE)
    assert H._cache_get_surfaces("key_empty") == []

    H._cache_put_surfaces("key_b", surfaces, SIZE, SIZE)
    H._cache_put_surfaces("key_c", surfaces, SIZE, SIZE)
    assert H._cache_get_surfaces("key_b") is not None
    assert H._cache_get_surfaces("key_c") is not None
    # 最大 2 条：最早写入且未被访问的 key_a 已被淘汰。
    assert H._cache_get_surfaces("key_a") is None

    base = H._cache_root_dir()
    index = H._load_cache_index(H._cache_index_path(base))
    bad_path = base + "/" + index["key_c"]["file"]
    with open(bad_path, "wb") as file:
        file.write(b"not an npz")
    assert H._cache_get_surfaces("key_c") is None
    assert "key_c" not in H._load_cache_index(H._cache_index_path(base))
