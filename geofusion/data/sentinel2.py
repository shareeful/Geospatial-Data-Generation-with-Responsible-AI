"""Sentinel-2 (R3): cloud masking, temporal median compositing and spectral indices."""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import numpy as np
from rasterio.warp import Resampling

from ..config import ConfigError
from .grid import Grid
from .ingest import ModalityRecord, ingest

PHYSICAL_BANDS = {"blue": "B2", "green": "B3", "red": "B4", "nir": "B8", "swir1": "B11", "swir2": "B12"}


def _scaling(metadata: Path) -> tuple[float, dict[str, float]]:
    """Quantification value and additive offset per band from the product metadata."""
    root = ElementTree.parse(metadata).getroot()
    quantification, offsets, names = None, {}, {}
    for element in root.iter():
        tag = element.tag.split("}")[-1]
        if tag == "BOA_QUANTIFICATION_VALUE":
            quantification = float(element.text)
        elif tag == "BOA_ADD_OFFSET":
            offsets[element.attrib["band_id"]] = float(element.text)
        elif tag == "Spectral_Information":
            names[element.attrib["bandId"]] = element.attrib["physicalBand"]
    if quantification is None:
        raise ConfigError(f"No BOA_QUANTIFICATION_VALUE in {metadata}")
    return quantification, {names.get(band, band): value for band, value in offsets.items()}


def _find(folder: Path, pattern: str) -> list[str]:
    files = sorted(str(p) for p in folder.glob(pattern))
    if not files:
        raise ConfigError(f"No file matching '{pattern}' in {folder}")
    return files


class Sentinel2:
    """Reflectance of all acquisitions, with cloud-masked pixels set to NaN."""

    def __init__(self, scenes, grid: Grid, cfg):
        bands = list(PHYSICAL_BANDS)
        self.bands = bands
        self.records: list[ModalityRecord] = []
        cube = []
        for i, scene in enumerate(scenes):
            folder = Path(scene.path).expanduser()
            files = {name: _find(folder, pattern) for name, pattern in cfg.files.items()}
            metadata = _find(folder, cfg.metadata)
            quantification, offsets = _scaling(Path(metadata[0]))
            classes = grid.read_raster(files["scl"], Resampling.nearest, categorical=True)
            masked = np.isin(classes, cfg.masked_scl_classes) | (classes < 0)
            layers = []
            for band in bands:
                digital = grid.read_raster(files[band], Resampling.bilinear)
                reflectance = (digital + offsets.get(PHYSICAL_BANDS[band], 0.0)) / quantification
                reflectance[masked] = np.nan
                layers.append(reflectance)
            cube.append(np.stack(layers))
            used = [f for name in sorted(files) for f in files[name]] + metadata
            self.records.append(ingest(f"R3.{i}", used, scene.date))
        self.cube = np.stack(cube)                            # date, band, row, col
        self.valid = np.isfinite(self.cube).all(axis=1)       # date, row, col
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # pixels with no valid date stay NaN
            self.median = np.nanmedian(self.cube, axis=0)

    @staticmethod
    def _normalised_difference(first, second):
        total = first + second
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(total) > 0, (first - second) / total, np.nan).astype("float32")

    def layer(self, spec) -> tuple[np.ndarray, np.ndarray, str]:
        """Return the layer, its validity before gap filling, and the identifiers it came from."""
        if spec.op == "composite_band":
            values = self.median[self.bands.index(spec.band)]
            return values, np.isfinite(values), self._identifiers()
        first, second = (self.bands.index(b) for b in spec.bands)
        composite = self._normalised_difference(self.median[first], self.median[second])
        if spec.op == "composite_index":
            return composite, np.isfinite(composite), self._identifiers()
        if spec.op == "index":
            scene = self.cube[spec.acquisition]
            values = self._normalised_difference(scene[first], scene[second])
            valid = np.isfinite(values)
            # Interpolation function: masked pixels take the temporal median of the clear dates.
            return np.where(valid, values, composite), valid, self._identifiers()
        raise ConfigError(f"Unknown Sentinel-2 operation '{spec.op}'")

    def _identifiers(self):
        return ";".join(record.identifier for record in self.records)
