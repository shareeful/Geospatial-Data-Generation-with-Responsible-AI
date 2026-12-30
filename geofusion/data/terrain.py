"""LiDAR DEM (R1): terrain-conditioned interpolation and terrain derivatives."""

from __future__ import annotations

import heapq

import numpy as np
from scipy import ndimage

NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def shift(array, dr, dc, fill):
    """Array whose cell (r, c) holds the input value at (r + dr, c + dc)."""
    out = np.full_like(array, fill)
    rows, cols = array.shape
    target = (slice(max(0, -dr), rows - max(0, dr)), slice(max(0, -dc), cols - max(0, dc)))
    source = (slice(max(0, dr), rows - max(0, -dr)), slice(max(0, dc), cols - max(0, -dc)))
    out[target] = array[source]
    return out


def fill_nearest(array):
    """Fill missing cells with the nearest valid value."""
    missing = ~np.isfinite(array)
    if missing.all():
        raise ValueError("Layer has no valid cell")
    if not missing.any():
        return array
    index = ndimage.distance_transform_edt(missing, return_distances=False, return_indices=True)
    return array[tuple(index)]


def condition_terrain(elevation, seam, resolution, spatial_sigma, elevation_sigma):
    """Fill voids and smooth resampling artefacts along ward boundaries.

    Each affected cell becomes a weighted mean of its surroundings. Weights fall
    with distance and with elevation difference, so flat seams are smoothed while
    banks and other real breaks of slope are kept.
    """
    void = ~np.isfinite(elevation)
    filled = fill_nearest(elevation).astype("float64")
    radius = int(np.ceil(2 * spatial_sigma / resolution))
    total, weight = np.zeros_like(filled), np.zeros_like(filled)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            neighbour = shift(filled, dr, dc, np.nan)
            distance = np.hypot(dr, dc) * resolution
            w = np.exp(-0.5 * (distance / spatial_sigma) ** 2)
            w = w * np.exp(-0.5 * ((neighbour - filled) / elevation_sigma) ** 2)
            usable = np.isfinite(neighbour)
            total[usable] += (w * neighbour)[usable]
            weight[usable] += w[usable]
    smooth = total / weight
    affected = seam | void
    return np.where(affected, smooth, filled)


def slope_and_aspect(elevation, resolution):
    """Slope in degrees and downslope aspect in radians clockwise from north (Horn 1981)."""
    e = {d: shift(elevation, *d, np.nan) for d in NEIGHBOURS}
    e = {d: np.where(np.isfinite(v), v, elevation) for d, v in e.items()}
    dx = ((e[-1, 1] + 2 * e[0, 1] + e[1, 1]) - (e[-1, -1] + 2 * e[0, -1] + e[1, -1])) / (8 * resolution)
    dy = ((e[-1, -1] + 2 * e[-1, 0] + e[-1, 1]) - (e[1, -1] + 2 * e[1, 0] + e[1, 1])) / (8 * resolution)
    return np.degrees(np.arctan(np.hypot(dx, dy))), np.arctan2(-dx, -dy)


def fill_depressions(elevation):
    """Priority-flood depression filling with a drainage gradient (Barnes et al. 2014)."""
    rows, cols = elevation.shape
    filled = elevation.astype("float64").copy()
    done = np.zeros((rows, cols), dtype=bool)
    heap = []
    for r in range(rows):
        for c in ((0, cols - 1) if 0 < r < rows - 1 else range(cols)):
            if not done[r, c]:
                heapq.heappush(heap, (filled[r, c], r, c))
                done[r, c] = True
    while heap:
        level, r, c = heapq.heappop(heap)
        floor = np.nextafter(level, np.inf)
        for dr, dc in NEIGHBOURS:
            i, j = r + dr, c + dc
            if 0 <= i < rows and 0 <= j < cols and not done[i, j]:
                done[i, j] = True
                if filled[i, j] < floor:
                    filled[i, j] = floor
                heapq.heappush(heap, (filled[i, j], i, j))
    return filled


def flow_accumulation(elevation):
    """Number of cells draining through each cell along the steepest descent (D8)."""
    filled = fill_depressions(elevation)
    drops = np.stack([(filled - shift(filled, dr, dc, np.inf)) / np.hypot(dr, dc) for dr, dc in NEIGHBOURS])
    direction = drops.argmax(axis=0).ravel()
    drains = (drops.max(axis=0) > 0).ravel()
    cols = elevation.shape[1]
    offsets = np.array([dr * cols + dc for dr, dc in NEIGHBOURS])
    receiver = np.arange(filled.size) + offsets[direction]
    accumulation = np.ones(filled.size)
    for cell in np.argsort(-filled, axis=None, kind="stable"):
        if drains[cell]:
            accumulation[receiver[cell]] += accumulation[cell]
    return accumulation.reshape(elevation.shape)


class Terrain:
    """Conditioned elevation model and its derivatives."""

    def __init__(self, elevation, seam, resolution, cfg):
        self.valid = np.isfinite(elevation)
        self.elevation = condition_terrain(elevation, seam, resolution, cfg.spatial_sigma_m, cfg.elevation_sigma_m)
        self.slope, self.aspect = slope_and_aspect(self.elevation, resolution)
        self.accumulation = flow_accumulation(self.elevation)

    def layer(self, op):
        layers = {
            "elevation": lambda: self.elevation,
            "slope": lambda: self.slope,
            "aspect_sin": lambda: np.sin(self.aspect),
            "aspect_cos": lambda: np.cos(self.aspect),
            "flow_accumulation": lambda: np.log1p(self.accumulation),
        }
        if op not in layers:
            raise ValueError(f"Unknown terrain operation '{op}'")
        return layers[op]()
