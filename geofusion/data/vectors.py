"""Vector sources: flood polygons (V3-V5), rivers and roads (V1, V2) and risk labels."""

from __future__ import annotations

import numpy as np
import shapely
from scipy import ndimage, signal

from ..config import ConfigError
from .grid import Grid, match_field


def flood_presence(frame, grid: Grid, filter_size: int | None):
    """Polygon cover of each cell, cleaned by morphological opening and closing if asked."""
    cover = grid.rasterise(((g, 1) for g in frame.geometry), fill=0, dtype="uint8").astype(bool)
    if filter_size:
        window = np.ones((filter_size, filter_size), dtype=bool)
        cover = ndimage.binary_opening(cover, window)
        # Pad so that closing does not erode polygons that touch the border.
        cover = np.pad(cover, filter_size, mode="edge")
        cover = ndimage.binary_closing(cover, window)[filter_size:-filter_size, filter_size:-filter_size]
    return cover.astype("float32")


class LineNetwork:
    """Proximity and density surfaces of a line network."""

    def __init__(self, frame, grid: Grid, spacing: float):
        lines = frame.geometry.explode(index_parts=False)
        lines = lines[lines.geom_type.isin(["LineString", "LinearRing"])]
        lines = lines[lines.length > 0]
        if lines.empty:
            raise ConfigError("A river or road source contains no line features")
        self.grid = grid
        self.length = self._length_per_cell(np.asarray(lines.array), spacing)
        if not self.length.any():
            raise ConfigError("A river or road source does not intersect the study area")

    def _length_per_cell(self, lines, spacing):
        """Line length in metres inside each cell, from points sampled along the lines."""
        lengths = shapely.length(lines)
        counts = np.ceil(lengths / spacing).astype(int)
        index = np.repeat(np.arange(len(lines)), counts)
        step = lengths / counts
        order = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
        points = shapely.line_interpolate_point(lines[index], (order + 0.5) * step[index])
        cols = np.floor((shapely.get_x(points) - self.grid.left) / self.grid.resolution).astype(int)
        rows = np.floor((self.grid.top - shapely.get_y(points)) / self.grid.resolution).astype(int)
        inside = (rows >= 0) & (rows < self.grid.height) & (cols >= 0) & (cols < self.grid.width)
        total = np.zeros(self.grid.shape)
        np.add.at(total, (rows[inside], cols[inside]), step[index][inside])
        return total

    def proximity(self):
        """Distance in metres to the nearest line."""
        return ndimage.distance_transform_edt(self.length == 0, sampling=self.grid.resolution)

    def density(self, radius: float):
        """Line length per unit area (km per square km) within a circular window."""
        cells = int(np.floor(radius / self.grid.resolution))
        r, c = np.ogrid[-cells:cells + 1, -cells:cells + 1]
        disk = (np.hypot(r, c) * self.grid.resolution <= radius).astype(float)
        area = signal.fftconvolve(np.ones(self.grid.shape), disk, mode="same") * self.grid.resolution ** 2
        length = signal.fftconvolve(self.length, disk, mode="same")
        return np.clip(length, 0, None) / area * 1000.0


def risk_labels(frame, grid: Grid, field: str, cfg, source: str):
    """Risk class of each cell from the EA likelihood bands. Higher risk wins on overlaps."""
    column = match_field(frame, field, source)
    lookup = {band.lower(): cfg.classes.index(name) for band, name in cfg.bands.items()}
    bands = frame[column].astype(str).str.strip().str.lower()
    unknown = sorted(set(bands) - set(lookup))
    if unknown:
        raise ConfigError(f"Risk bands {unknown} in {source} are not listed in labels.bands")
    codes = bands.map(lookup).to_numpy()
    order = np.argsort(-codes, kind="stable")            # lowest risk first, so higher risk is drawn last
    geometry = frame.geometry.to_numpy()[order]
    default = cfg.classes.index(cfg.outside_polygons)
    return grid.rasterise(zip(geometry, codes[order].tolist()), fill=default, dtype="int16")
