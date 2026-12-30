"""Reference grid shared by all modalities."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from ..config import ConfigError, expand_files


@dataclass
class Grid:
    crs: str
    resolution: float
    left: float
    top: float
    height: int
    width: int

    @property
    def transform(self):
        return from_origin(self.left, self.top, self.resolution, self.resolution)

    @property
    def shape(self):
        return self.height, self.width

    def padded(self, cells: int) -> Grid:
        margin = cells * self.resolution
        return Grid(self.crs, self.resolution, self.left - margin, self.top + margin,
                    self.height + 2 * cells, self.width + 2 * cells)

    def centres(self, rows, cols) -> np.ndarray:
        """Easting and northing of pixel centres."""
        x = self.left + (np.asarray(cols) + 0.5) * self.resolution
        y = self.top - (np.asarray(rows) + 0.5) * self.resolution
        return np.column_stack([x, y])

    def rasterise(self, shapes, fill, dtype, all_touched=False) -> np.ndarray:
        shapes = [(geometry, value) for geometry, value in shapes if geometry is not None and not geometry.is_empty]
        if not shapes:
            return np.full(self.shape, fill, dtype=dtype)
        return features.rasterize(shapes, out_shape=self.shape, transform=self.transform,
                                  fill=fill, dtype=dtype, all_touched=all_touched)

    def read_raster(self, files, resampling: Resampling, categorical=False) -> np.ndarray:
        """Mosaic one or more rasters onto the grid. Missing cells are NaN, or -1 for categories."""
        fill = -1.0 if categorical else np.nan
        target = np.full(self.shape, fill, dtype="float32")
        for name in files:
            with rasterio.open(name) as source:
                if source.crs is None:
                    raise ConfigError(f"Raster has no coordinate reference system: {name}")
                tile = np.full(self.shape, fill, dtype="float32")
                reproject(rasterio.band(source, 1), tile, dst_transform=self.transform, dst_crs=self.crs,
                          src_nodata=source.nodata, dst_nodata=fill, resampling=resampling)
            missing = target < 0 if categorical else np.isnan(target)
            target[missing] = tile[missing]
        return target


def read_vector(entry, crs: str) -> gpd.GeoDataFrame:
    """Read a vector source, apply its optional attribute filter and reproject it."""
    options = {"layer": entry["layer"]} if entry.get("layer") else {}
    frames = [gpd.read_file(name, engine="pyogrio", **options) for name in expand_files(entry["path"])]
    if any(frame.crs is None for frame in frames):
        raise ConfigError(f"Vector source has no coordinate reference system: {entry['path']}")
    frame = gpd.pd.concat([f.to_crs(crs) for f in frames], ignore_index=True)
    if entry.get("where"):
        field, values = entry["where"]["field"], {str(v).lower() for v in entry["where"]["values"]}
        column = match_field(frame, field, entry["path"])
        frame = frame[frame[column].astype(str).str.lower().isin(values)]
        if frame.empty:
            raise ConfigError(f"Filter {field} in {sorted(values)} selects nothing in {entry['path']}")
    return frame


def match_field(frame, field: str, name: str) -> str:
    for column in frame.columns:
        if column.lower() == str(field).lower():
            return column
    raise ConfigError(f"Column '{field}' not found in {name}. Columns: {list(frame.columns)}")


def build_grid(study_area: gpd.GeoDataFrame, crs: str, resolution: float) -> Grid:
    """Grid snapped to whole multiples of the resolution that covers the study area."""
    left, bottom, right, top = study_area.total_bounds
    left = np.floor(left / resolution) * resolution
    top = np.ceil(top / resolution) * resolution
    width = int(np.ceil((right - left) / resolution))
    height = int(np.ceil((top - bottom) / resolution))
    return Grid(crs, float(resolution), float(left), float(top), height, width)
