"""Shared transparent-canvas split helpers for the sheet / island split nodes.

Ported from ComfyUI-Transparent-Canvas-Split's ``TransparentCanvasSplit``.
The sheet and island splitters are kept as library functions here so the two
independent nodes only declare their own schema and parameters. The island
splitter also folds in the source ``ParticleReorder`` relative-spacing layout.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


NEIGHBORS_8 = np.ones((3, 3), dtype=bool)
EDGE_ALPHA = 8 / 255
COMPONENT_ALPHA = 16 / 255
MAX_SHEET_COUNT = 128
SHEET_GAP_RATIO = 1 / 8


def _repeat_to_batch_size(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    if tensor.shape[0] > batch_size:
        return tensor[:batch_size]
    if tensor.shape[0] < batch_size:
        repeat = [1] * tensor.ndim
        repeat[0] = (batch_size + tensor.shape[0] - 1) // tensor.shape[0]
        return tensor.repeat(*repeat)[:batch_size]
    return tensor


def with_alpha(image: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor | None:
    """Return an RGBA batch built from ``image`` (plus optional transparency mask)."""
    if not isinstance(image, torch.Tensor):
        return None
    current = image.detach()
    if current.ndim == 3:
        current = current.unsqueeze(0)
    if current.ndim != 4 or int(current.shape[0]) <= 0 or int(current.shape[-1]) <= 0:
        return None

    channels = int(current.shape[-1])
    if channels == 1:
        current = current.expand(*current.shape[:-1], 3)
        channels = 3
    elif channels == 2:
        # Grayscale + alpha: treat the second channel as alpha when no mask is given.
        gray = current[..., :1].expand(*current.shape[:-1], 3)
        if mask is None or not isinstance(mask, torch.Tensor) or mask.numel() == 0:
            return torch.cat(
                (gray.to(torch.float32), current[..., 1:2].to(device=gray.device, dtype=torch.float32)),
                dim=-1,
            )
        current = gray
        channels = 3

    if mask is None or not isinstance(mask, torch.Tensor) or mask.numel() == 0:
        if channels == 4:
            return current
        rgb = current[..., :3].to(torch.float32)
        return torch.cat((rgb, torch.ones_like(rgb[..., :1])), dim=-1)

    alpha_mask = mask.detach().to(device=current.device, dtype=torch.float32)
    if alpha_mask.ndim == 2:
        alpha_mask = alpha_mask.unsqueeze(0)
    elif alpha_mask.ndim == 4:
        alpha_mask = alpha_mask[..., 0]
    if alpha_mask.ndim != 3 or int(alpha_mask.shape[0]) <= 0:
        return None
    if alpha_mask.shape[-2:] != current.shape[1:3]:
        alpha_mask = F.interpolate(
            alpha_mask.reshape((-1, 1, alpha_mask.shape[-2], alpha_mask.shape[-1])),
            size=tuple(int(v) for v in current.shape[1:3]),
            mode="bilinear",
        ).squeeze(1)
    batch_size = max(int(current.shape[0]), int(alpha_mask.shape[0]))
    rgb = _repeat_to_batch_size(current[..., :3].to(torch.float32), batch_size)
    alpha = _repeat_to_batch_size(1.0 - alpha_mask, batch_size).clamp(0, 1)
    return torch.cat((rgb, alpha.unsqueeze(-1)), dim=-1)


def _edge_candidates(profiles, gap_ratio, *, local=False):
    bands, length = profiles.shape
    peak = profiles.max(axis=1, keepdims=True)
    active = peak[:, 0] > 0
    active_count = np.count_nonzero(active)
    if not active_count:
        yield np.tile([0, length], (bands, 1)), 0
        return

    limit = peak * gap_ratio
    occupied = profiles > limit
    starts = occupied & ~np.pad(occupied[:, :-1], ((0, 0), (1, 0)))
    occupied_prefix = np.pad(occupied.cumsum(axis=1), ((0, 0), (1, 0)))

    # A single empty pixel is enough for a clean cut. Prefer empty space on both sides.
    before, after = profiles[:, :-1], profiles[:, 1:]
    crossing = np.minimum(before, after)
    cost = crossing + (before + after) / (4 * peak + 1)
    # A crowded band can share the sheet supported by a majority of the other bands.
    runs = starts.sum(axis=1)
    required = active_count // 2 + 1 if local and gap_ratio else active_count
    max_count = min(int(np.sort(runs[active])[-required]), MAX_SHEET_COUNT)
    band_indices = np.arange(bands)
    for count in range(max_count, 1, -1):
        step = length / count
        radius = int(step * 0.26)
        edges = np.zeros((bands, count + 1), dtype=int)
        edges[:, -1] = length
        supported = active & (runs >= count)
        ink = 0
        for index in range(1, count):
            nominal = round(index * step)
            positions = np.arange(max(1, nominal - radius), min(length - 1, nominal + radius) + 1)
            scores = cost[:, positions - 1] + np.abs(positions - nominal) / (4 * max(1, radius))
            cuts = positions[scores.argmin(axis=1)]
            cut_ink = crossing[band_indices, cuts - 1]
            supported &= cut_ink <= limit[:, 0]
            if np.count_nonzero(supported) < required:
                break
            edges[:, index] = cuts
            ink += int(cut_ink.sum())
        else:
            occupied_cells = np.diff(np.take_along_axis(occupied_prefix, edges, axis=1), axis=1)
            if (occupied_cells[active] > 0).all():
                yield edges, ink
                if supported.sum() == active_count:
                    return
                required = active_count
    yield np.tile([0, length], (bands, 1)), 0


def _sheet_cells(strips, splits, *, by_column=False):
    if by_column:
        return tuple(
            (edges[row], edges[row + 1], left, right)
            for row in range(len(splits[0]) - 1)
            for (left, right), edges in zip(strips, splits)
        )
    return tuple(
        (top, bottom, left, right)
        for (top, bottom), edges in zip(strips, splits)
        for left, right in zip(edges, edges[1:])
    )


def _sheet_candidates(foreground, gap_ratio):
    axes = []
    for plane in (foreground, foreground.T):
        (edges,), ink = next(_edge_candidates(plane.sum(axis=1)[None], gap_ratio))
        axes.append((edges, ink))
    (ys, row_ink), (xs, column_ink) = axes
    row_ranges = list(zip(ys, ys[1:]))
    yield _sheet_cells(row_ranges, [xs] * len(row_ranges)), row_ink + column_ink

    for by_column, plane, fixed_edges, fixed_ink in (
        (False, foreground, ys, row_ink),
        (True, foreground.T, xs, column_ink),
    ):
        if len(fixed_edges) <= 2:
            continue
        strips = list(zip(fixed_edges, fixed_edges[1:]))
        profiles = np.stack([plane[low:high].sum(axis=0) for low, high in strips])
        for splits, ink in _edge_candidates(profiles, gap_ratio, local=True):
            yield _sheet_cells(strips, splits, by_column=by_column), fixed_ink + ink


def _nearest_sheet_subject(labels, rectangles, neighbors, number, area, box, *, crossing_owner=None):
    distances = []
    y0, y1, x0, x1 = box
    for tile in neighbors:
        top, bottom, left, right = rectangles[tile]
        areas = np.bincount(labels[top:bottom, left:right].ravel(), minlength=number + 1)
        areas[0] = areas[number] = 0
        if areas.max() < 4 * area:
            return None
        patch = labels[min(top, y0):max(bottom, y1), min(left, x0):max(right, x1)]
        # Similar-sized nearby details can support the same tile as the main subject.
        support = np.flatnonzero(areas >= area)
        distance = ndimage.distance_transform_edt(~np.isin(patch, support))
        distances.append((np.median(distance[patch == number]), tile))
    distances.sort()
    # For a detail crossing a cut, both cells already have a much larger
    # subject (checked above). Prefer the closer one over discarding the sheet;
    # on a tie keep the majority owner. Intact details still need a clear win.
    if crossing_owner is not None:
        return distances[0][1] if distances[0][0] < distances[1][0] else crossing_owner
    if distances[0][0] < 0.8 * distances[1][0]:
        return distances[0][1]
    return None


def _keep_sheet_components(rectangles, foreground, alpha):
    original_owner = np.empty(foreground.shape, dtype=np.int32)
    bounds = [list(rectangle) for rectangle in rectangles]
    for index, (top, bottom, left, right) in enumerate(rectangles):
        original_owner[top:bottom, left:right] = index
    owner = original_owner.copy()
    populated = np.bincount(original_owner[foreground], minlength=len(bounds)) > 0
    # Faint fringes can connect two otherwise separate pieces across a cut.
    labels, _ = ndimage.label(alpha >= COMPONENT_ALPHA, structure=NEIGHBORS_8)
    height, width = labels.shape
    for number, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        top, bottom = max(0, ys.start - 2), min(height, ys.stop + 2)
        left, right = max(0, xs.start - 2), min(width, xs.stop + 2)
        region = np.s_[top:bottom, left:right]
        candidate_region = original_owner[region]
        if candidate_region.min() == candidate_region.max():
            continue
        region_labels = labels[region]
        component = region_labels == number
        tiles, counts = np.unique(candidate_region[component], return_counts=True)
        dominant = counts.argmax()
        tile = tiles[dominant]
        area = counts.sum()
        if len(tiles) == 1 or counts[dominant] * 4 < area * 3:
            # A small detached detail near a cut can follow the closer subject.
            neighbor = _nearest_sheet_subject(
                labels, rectangles, np.unique(candidate_region), number, area,
                (top, bottom, left, right),
                crossing_owner=tile if len(tiles) > 1 else None,
            )
            if neighbor is not None:
                tile = neighbor
            elif len(tiles) > 1:
                return None
        if len(tiles) == 1 and tile == tiles[0]:
            continue

        fringe = ndimage.binary_dilation(component, structure=NEIGHBORS_8, iterations=2)
        fringe &= (region_labels == 0) & (alpha[region] > 0)
        keep = component | fringe
        region_owner = owner[region]
        region_owner[keep] = tile
        moved_y, moved_x = np.where(keep)
        y0, y1, x0, x1 = bounds[tile]
        bounds[tile] = [
            min(y0, top + moved_y.min()),
            max(y1, top + moved_y.max() + 1),
            min(x0, left + moved_x.min()),
            max(x1, left + moved_x.max() + 1),
        ]
    if not np.array_equal(populated, np.bincount(owner[foreground], minlength=len(bounds)) > 0):
        return None
    return bounds, owner


def _subject_layout(centers, sizes, by_column):
    """Infer bands independently in both directions, allowing a short final band."""
    axis = int(by_column)
    along = 1 - axis
    indices = np.argsort(centers[:, axis])
    gaps = np.diff(centers[indices, axis])
    bands = np.split(indices, np.flatnonzero(gaps > 0.65 * np.median(sizes[:, axis])) + 1)
    counts = np.array([len(band) for band in bands])
    typical = int(np.bincount(counts).argmax())
    # A single band gives no independent evidence for a repeated lattice.
    if not (2 <= len(bands) <= MAX_SHEET_COUNT and 2 <= typical <= MAX_SHEET_COUNT):
        return None
    if np.count_nonzero(counts == typical) <= len(bands) / 2:
        return None
    if np.any(counts[:-1] != typical) or counts[-1] > typical:
        return None
    ordered = []
    pitches = []
    levels = []
    for band in bands:
        band = band[np.argsort(centers[band, along])]
        levels.append(np.median(centers[band, axis]))
        pitches.extend(np.diff(centers[band, along]))
        ordered.append(band)
    error = 0.0
    for steps in (np.diff(levels), np.asarray(pitches)):
        relative = np.abs(steps / np.median(steps) - 1)
        if relative.max() > 0.45:
            return None
        error += relative.mean()
    # Favor the direction with less scatter within each row/column.
    scatter = sum(np.abs(centers[b, axis] - level).sum() for b, level in zip(ordered, levels))
    error += scatter / (len(indices) * np.median(np.diff(levels)))
    if by_column:
        # Flatten back into row-major order even when columns were found first.
        start = 0
        if len(ordered[-1]) < typical:
            levels = np.median(centers[np.stack(ordered[:-1]), along], axis=0)
            start = int(np.abs(levels - centers[ordered[-1][0], along]).argmin())
            start = min(start, typical - len(ordered[-1]))
        order = []
        for i in range(typical):
            order.extend(band[i] for band in ordered[:-1])
            if start <= i < start + len(ordered[-1]):
                order.append(ordered[-1][i - start])
    else:
        order = np.concatenate(ordered)
    return error, np.asarray(order)


def _subject_sheet(alpha):
    """Use intact components as non-straight cell boundaries on regular sheets."""
    labels, count = ndimage.label(alpha >= COMPONENT_ALPHA, structure=NEIGHBORS_8)
    if count < 4:
        return None
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    areas[0] = 0
    min_area = areas.max() * 0.32
    main = np.flatnonzero(areas >= min_area)
    if not 4 <= len(main) <= MAX_SHEET_COUNT ** 2:
        return None
    # Similar-sized secondary objects may be part of a multi-piece sprite.
    # Do not override the projection sheet if their role is ambiguous.
    details = np.flatnonzero((areas > 0) & (areas < min_area))
    if len(details) > 16 * len(main) or (len(details) and areas[details].max() > areas[main].min() / 4):
        return None
    boxes = ndimage.find_objects(labels)
    sizes = np.array([[sl.stop - sl.start for sl in boxes[i-1]] for i in main])
    centers = np.array([[(sl.start + sl.stop) / 2 for sl in boxes[i-1]] for i in main])
    options = [_subject_layout(centers, sizes, direction) for direction in (False, True)]
    valid = [option for option in options if option is not None]
    if not valid:
        return None
    _, order = min(valid, key=lambda option: option[0])
    lookup = np.zeros(count + 1, dtype=np.int32)
    lookup[main[order]] = np.arange(1, len(main) + 1)
    # Assign each decoration as a whole by votes from its nearest contours.
    # Faint pixels follow the nearest labelled component, not a straight cut.
    if len(details):
        subjects = lookup[labels]
        nearest = ndimage.distance_transform_edt(subjects == 0, return_distances=False, return_indices=True)
        for number in details:
            region = boxes[number-1]
            points = labels[region] == number
            votes = subjects[tuple(coord[region][points] for coord in nearest)]
            ids, weights = np.unique(votes, return_counts=True)
            lookup[number] = ids[weights.argmax()]
        del nearest, subjects
    owner = lookup[labels]
    faint = (alpha > 0) & (owner == 0)
    if faint.any():
        nearest = ndimage.distance_transform_edt(owner == 0, return_distances=False, return_indices=True)
        owner[faint] = owner[tuple(coord[faint] for coord in nearest)]
    bounds = [(y.start, y.stop, x.start, x.stop) for y, x in ndimage.find_objects(owner)]
    owner -= 1
    return bounds, owner


def _sheet_score(option, foreground_area):
    """Rank projection sheets by resolution, cell regularity and foreground crossings."""
    rectangles, ink = option
    edges = np.asarray(rectangles, dtype=float)
    spans = edges[:, 1::2] - edges[:, ::2]
    variation = (spans.std(axis=0) / spans.mean(axis=0)).sum()
    # Normalize cut ink against a characteristic foreground length, not image area.
    crossing = ink / max(1.0, np.sqrt(foreground_area))
    return np.log(len(rectangles)) - variation - crossing


def _clean_sheet(rectangles, alpha, column_first=False):
    """Prefer broad transparent gutters over narrow gaps inside a sprite."""
    rows = {}
    for top, bottom, left, right in rectangles:
        rows.setdefault((top, bottom), []).append((left, right))
    width = alpha.shape[1]
    if not column_first and any(sum(r - l for l, r in cells) != width for cells in rows.values()):
        # Column-first candidates have independent horizontal cuts in each column.
        columns = sorted((l, r, t, b) for t, b, l, r in rectangles)
        refined = _clean_sheet(columns, alpha.T, column_first=True)
        return [(l, r, t, b) for t, b, l, r in refined]
    result = []
    for (top, bottom), cells in rows.items():
        occupied = (alpha[top:bottom] > 0).any(axis=0)
        runs = np.flatnonzero(np.diff(np.pad(~occupied, 1))).reshape(-1, 2)
        runs = runs[(runs[:, 0] > 0) & (runs[:, 1] < width)]
        centers = runs.sum(axis=1) // 2
        widths = runs[:, 1] - runs[:, 0]
        edges = [0]
        for i, (left, right) in enumerate(cells[:-1]):
            radius = min(right - left, cells[i+1][1] - right) * 0.3
            distance = np.abs(centers - right)
            scores = np.where(distance <= radius, widths - 0.6 * distance, 0)
            edges.append(centers[scores.argmax()] if scores.size and scores.max() > 0 else right)
        edges.append(width)
        line = [(top, bottom, l, r) for l, r in zip(edges, edges[1:])]
        if column_first:
            result.append(line)
            continue
        if bottom == alpha.shape[0] and len(rows) >= 3 and len(cells) >= 3:
            active = [i for i, (_, _, l, r) in enumerate(line) if occupied[l:r].any()]
            if active:
                line = line[active[0]:active[-1]+1]
        result.extend(line)
    if column_first:
        return [cell for band in zip(*result) for cell in band]
    return result


def _auto_sheet(alpha):
    foreground = alpha >= EDGE_ALPHA
    # Prefer a confirmed repeated lattice when it can keep every subject intact.
    subjects = _subject_sheet(alpha)
    if subjects is not None:
        return subjects
    tried = set()
    candidates = _sheet_candidates(foreground, SHEET_GAP_RATIO)
    area = np.count_nonzero(foreground)
    ranked = sorted(candidates, key=lambda option: _sheet_score(option, area), reverse=True)
    for rectangles, ink in ranked:
        if not ink:
            return _clean_sheet(rectangles, alpha), None
        if rectangles in tried:
            continue
        tried.add(rectangles)
        repaired = _keep_sheet_components(rectangles, foreground, alpha)
        if repaired is not None:
            return repaired
    rectangles, _ = max(_sheet_candidates(foreground, 0), key=lambda option: len(option[0]))
    return rectangles, None


def _visible_bounds(visible: np.ndarray) -> tuple[int, int, int, int] | None:
    rows = np.flatnonzero(visible.any(axis=1))
    if not rows.size:
        return None
    columns = np.flatnonzero(visible.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1


def _sheet_tiles(rgba, *, output_crop=True):
    height, width = rgba.shape[:2]
    alpha = rgba[..., 3].detach().to(device="cpu", dtype=torch.float32).numpy()
    rectangles, owner = _auto_sheet(alpha)
    for index, (top, bottom, left, right) in enumerate(rectangles):
        region = np.s_[top:bottom, left:right]
        tile = rgba[region]
        keep = owner[region] == index if owner is not None else None
        if output_crop:
            # Trim only fully transparent margins, preserving even faint alpha edges.
            visible = alpha[region] > 0
            if keep is not None:
                visible &= keep
            bounds = _visible_bounds(visible)
            if bounds is None:
                # Keep an empty cell's index without allocating a full tile.
                yield rgba.new_zeros((1, 1, 1, 4))
                continue
            y0, y1, x0, x1 = bounds
            tile = tile[y0:y1, x0:x1]
            if keep is not None:
                keep = keep[y0:y1, x0:x1]
        if keep is not None:
            tile = torch.where(torch.from_numpy(keep).to(device=rgba.device)[..., None], tile, 0)
        if not output_crop:
            yield _place_piece(tile[None], width, height, left, top)
        else:
            yield tile.clone(memory_format=torch.contiguous_format)[None]


def split_sheet(rgba: torch.Tensor, output_crop: bool = True) -> list[torch.Tensor]:
    """Split every frame on the detected sheet and trim cells when output_crop is on."""
    return [
        piece
        for frame in rgba
        for piece in _sheet_tiles(frame, output_crop=output_crop)
    ]


def _particle_regions(rgba, threshold):
    alpha = rgba[..., 3].detach().to(device="cpu", dtype=torch.float32).numpy()
    # Load Image passes 1 - alpha as float32, so inverting it can round alpha down.
    level = np.float32(threshold / 255)
    one = np.float32(1)
    level = float(min(level, one - (one - level)))
    core = alpha >= level
    labels, count = ndimage.label(core, structure=NEIGHBORS_8)
    if not count:
        return labels

    # Never assign a soft edge across a transparent gap to a closer, unrelated core.
    visible = alpha >= min(EDGE_ALPHA, level)
    if np.array_equal(core, alpha > 0):
        return labels
    edges, n = ndimage.label(visible, structure=NEIGHBORS_8)
    first = np.full(n + 1, count + 1, dtype=labels.dtype)
    last = np.zeros(n + 1, dtype=labels.dtype)
    np.minimum.at(first, edges[core], labels[core])
    np.maximum.at(last, edges[core], labels[core])
    result = last[edges]
    shared = np.flatnonzero(first < last)
    if shared.size:
        boxes = ndimage.find_objects(edges)
        for number in shared:
            box = boxes[number - 1]
            inside = edges[box] == number
            seeds = inside & core[box]
            nearest = ndimage.distance_transform_edt(~seeds, return_distances=False, return_indices=True)
            result[box][inside] = labels[box][tuple(coord[inside] for coord in nearest)]

    # Retain up to two connected pixels of very faint antialiasing.
    faint = (alpha > 0) & ~visible
    if faint.any():
        for _ in range(2):
            adjacent = ndimage.maximum_filter(result, size=3, mode='constant')
            fill = faint & (result == 0) & (adjacent > 0)
            if not fill.any():
                break
            result[fill] = adjacent[fill]
    return result


def _reading_order(tiles):
    """Use the first center in a row as anchor so jitter cannot chain rows together."""
    tiles.sort(key=lambda item: item[:2])
    row = []
    for tile in tiles:
        y, _, piece = tile
        height = piece.shape[1]
        if row and y - anchor > min(height, anchor_height) / 2:
            yield from sorted(row, key=lambda item: item[1])
            row = []
        if not row:
            anchor, anchor_height = y, height
        row.append(tile)
    yield from sorted(row, key=lambda item: item[1])


def _particle_tiles(rgba, islands):
    for number, (ys, xs) in enumerate(ndimage.find_objects(islands), 1):
        region = torch.from_numpy(islands[ys, xs] == number).to(device=rgba.device)
        piece = torch.where(region[..., None], rgba[ys, xs], 0)
        yield piece[None], xs.start, ys.start


def _place_piece(piece, width, height, x, y):
    piece_height, piece_width, channels = piece.shape[1:]
    canvas = piece.new_zeros((1, height, width, channels))
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + piece_width), min(height, y + piece_height)
    if left < right and top < bottom:
        canvas[:, top:bottom, left:right] = piece[:, top - y:bottom - y, left - x:right - x]
    return canvas


def split_islands(
    rgba: torch.Tensor,
    alpha_threshold: int = 193,
    spacing_scale: float = 1.0,
    output_crop: bool = True,
) -> list[torch.Tensor]:
    """Group islands into reading rows; only full-size layers need a shared layout."""
    pieces = []
    for frame in rgba:
        islands = _particle_regions(frame, alpha_threshold)
        tiles = []
        for piece, x, y in _particle_tiles(frame, islands):
            h, w = piece.shape[1:3]
            tiles.append((y + h / 2, x + w / 2, piece))
        tiles = list(_reading_order(tiles))
        if output_crop or not tiles:
            pieces.extend(piece for _, _, piece in tiles)
            continue

        ys, xs, _ = zip(*tiles)
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2
        bottom, right = frame.shape[:2]
        left = top = 0
        placements = []
        for mid_y, mid_x, piece in tiles:
            h, w = piece.shape[1:3]
            x = round(cx + (mid_x - cx) * spacing_scale - w / 2)
            y = round(cy + (mid_y - cy) * spacing_scale - h / 2)
            left, top = min(left, x), min(top, y)
            right, bottom = max(right, x + w), max(bottom, y + h)
            placements.append((piece, x, y))
        pieces.extend(
            _place_piece(piece, right - left, bottom - top, x - left, y - top)
            for piece, x, y in placements
        )
    if not pieces:
        raise ValueError("独立岛型没有找到前景像素。请检查透明蒙版或降低 Alpha 阈值。")
    return pieces
