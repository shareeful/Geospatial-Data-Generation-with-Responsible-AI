"""Tasks 1.2 and 1.3: geo-stratified, class-balanced and k-anonymised training matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..validation.fairness import coverage_ratio


@dataclass
class TrainingMatrix:
    index: np.ndarray             # pixel behind each record; repeated when oversampled
    features: np.ndarray
    labels: np.ndarray
    zones: np.ndarray
    cells: np.ndarray             # k-anonymous cell centre of each record

    def __len__(self):
        return len(self.labels)


def class_quota(total: int, classes: int) -> np.ndarray:
    quota = np.full(classes, total // classes)
    quota[:total % classes] += 1
    return quota


def _round_to(values, total):
    """Largest-remainder rounding of non-negative values to a fixed total."""
    base = np.floor(values).astype(int)
    short = int(total - base.sum())
    if short > 0:
        base[np.argsort(-(values - base), kind="stable")[:short]] += 1
    return base


def allocate(available, zone_pixels, raw_coverage, quota, zone_parameters, geo_stratified, cfg):
    """Number of records to draw from each ward and class.

    Classes always receive equal quotas. With geo-stratification, wards whose raw
    coverage ratio is below the study-area mean are raised to that mean, scaled by
    exp(zone parameter) from the feedback loop. Iterative proportional fitting
    finds the ward x class table that meets both margins and keeps the class mix
    of each ward as close as possible to the data.
    """
    table = available.astype("float64")
    if (table.sum(axis=0) == 0).any():
        raise ValueError("A class has no training pixel in this partition")
    if geo_stratified:
        present = available.sum(axis=1) > 0
        mean = raw_coverage[present].mean()
        target = np.where(present, np.maximum(raw_coverage, mean) * np.exp(zone_parameters) * zone_pixels, 0.0)
        target *= quota.sum() / target.sum()
        for _ in range(cfg.ipf_max_iterations):
            rows = table.sum(axis=1)
            table *= np.divide(target, rows, out=np.zeros_like(rows), where=rows > 0)[:, None]
            table *= quota / table.sum(axis=0)
            if np.abs(table.sum(axis=1) - target).max() <= cfg.ipf_tolerance * quota.sum():
                break
    table *= quota / table.sum(axis=0)
    return np.column_stack([_round_to(table[:, c], quota[c]) for c in range(len(quota))])


def draw(train, labels, zones, counts, rng):
    """Draw the allocated records; pixels repeat only when a stratum is too small."""
    chosen = []
    for zone, cls in zip(*np.nonzero(counts)):
        pool = train[(zones[train] == zone) & (labels[train] == cls)]
        repeats, rest = divmod(int(counts[zone, cls]), len(pool))
        chosen.append(np.tile(pool, repeats))
        chosen.append(rng.choice(pool, rest, replace=False))
    return rng.permutation(np.concatenate(chosen))


def anonymise(coordinates, cell_m: float, k: int):
    """Replace coordinates by the centre of a grid cell that holds at least k observations.

    Cells with fewer observations are merged into the nearest cell that has enough.
    """
    cells, inverse, counts = np.unique(np.floor(coordinates / cell_m).astype("int64"), axis=0,
                                       return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    enough = counts >= k
    if not enough.any():
        raise ValueError(f"No {cell_m} m cell holds {k} observations")
    centres = (cells + 0.5) * cell_m
    target = np.arange(len(cells))
    if not enough.all():
        _, nearest = cKDTree(centres[enough]).query(centres[~enough])
        target[~enough] = np.flatnonzero(enough)[nearest]
    return centres[target[inverse]]


def build_training_matrix(site, partition, scores, cfg, total, rng, geo_stratified=True, zone_parameters=None):
    """Phase 1 output. `scores` holds the component scores of every pixel of the site."""
    train, classes, zones = partition.train, len(site.class_names), len(site.zone_names)
    if zone_parameters is None:
        zone_parameters = np.zeros(zones)
    available = np.zeros((zones, classes), dtype=int)
    np.add.at(available, (site.zones[train], site.labels[train]), 1)
    raw = coverage_ratio(site.zones[train[site.clear[train]]], site.zone_pixels)
    counts = allocate(available, site.zone_pixels, raw, class_quota(total, classes), zone_parameters,
                      geo_stratified, cfg.fairness)
    index = draw(train, site.labels, site.zones, counts, rng)
    cells = np.zeros((len(site.labels), 2))
    cells[train] = anonymise(site.coordinates[train], cfg.anonymity.cell_m, cfg.anonymity.k)
    return TrainingMatrix(index, scores[index], site.labels[index], site.zones[index], cells[index])


def uncorrected_matrix(site, partition, scores):
    """Training data before Phase 1: cloud-free pixels with their natural class and ward mix."""
    index = partition.train[site.clear[partition.train]]
    if len(np.unique(site.labels[index])) < len(site.class_names):
        raise ValueError("The cloud-free training pixels do not contain every class")
    return TrainingMatrix(index, scores[index], site.labels[index], site.zones[index], site.coordinates[index])
