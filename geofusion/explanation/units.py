"""Spatial units used for explanation: the k-anonymous grid cells of Phase 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..preparation.sampling import anonymise


@dataclass
class SpatialUnits:
    centres: np.ndarray           # units x 2
    features: np.ndarray          # mean component scores of the pixels in each unit
    pixel_unit: np.ndarray        # unit of every pixel
    pixels: np.ndarray            # number of pixels in each unit


def build_units(site, scores, cfg) -> SpatialUnits:
    cells = anonymise(site.coordinates, cfg.anonymity.cell_m, cfg.anonymity.k)
    centres, unit, pixels = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    unit = unit.ravel()
    total = np.zeros((len(centres), scores.shape[1]))
    np.add.at(total, unit, scores)
    return SpatialUnits(centres, (total / pixels[:, None]).astype("float32"), unit, pixels)
