"""Known per-object masks for automatic sheet splitting, independent of local assets."""
import runpy
from pathlib import Path

import numpy as np
import pytest

SHEET = runpy.run_path(str(Path(__file__).parents[1] / 'utils/_canvas_split.py'))
CASES = ('regular', 'offset', 'interlock', 'details', 'partial', 'centered', 'jitter', 'uneven')


def sheet(case, seed, transpose=False):
    rng = np.random.default_rng(seed)
    labels = np.zeros((240, 360), dtype=np.int32)
    order = []
    for row in range(4):
        count = 4 if row == 3 and case in ('partial', 'centered') else 6
        for col in range(count):
            x, y = col * 60 + 30, row * 60 + 30
            if case == 'centered' and count == 4:
                x += 60
            if case == 'offset':
                x += (-1 if row % 2 else 1) * 14
            if case == 'jitter':
                x += int(rng.integers(-10, 11))
                y += int(rng.integers(-10, 11))
            w = int(rng.integers(13, 20))
            h = int(rng.integers(13, 20))
            if case == 'uneven':
                w = 11 if col % 2 else 23
            number = len(order) + 1
            order.append((col + (1 if case == 'centered' and count == 4 else 0), row, number))
            labels[y-h:y+h, max(0, x-w):x+w] = number
            if case == 'interlock':
                # Adjacent silhouettes overlap in projection, never in pixels.
                labels[y-10:y-4, x:min(x+36, 360)] = number
                labels[y+4:y+10, max(0,x-36):x] = number
            if case == 'details':
                labels[y-25:y-22, x-5:x+5] = number
                labels[y-24:y-21, x+9:x+12] = number
    if transpose:
        lut = np.zeros(len(order)+1, dtype=int)
        for i, (_, _, number) in enumerate(sorted(order), 1):
            lut[number] = i
        return lut[labels.T].copy()
    return labels


def exact(sheet, labels):
    rects, owner = sheet['_auto_sheet']((labels > 0).astype(np.float32))
    if len(rects) != labels.max():
        return False
    result = np.zeros_like(labels)
    for i, (t, b, l, r) in enumerate(rects):
        region = result[t:b, l:r]
        if owner is None:
            region[:] = i + 1
        else:
            region[owner[t:b, l:r] == i] = i + 1
    return np.array_equal(result[labels > 0], labels[labels > 0])


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('transpose', [False, True])
def test_sheet_object_membership(case, transpose):
    assert exact(SHEET, sheet(case, 1, transpose))
