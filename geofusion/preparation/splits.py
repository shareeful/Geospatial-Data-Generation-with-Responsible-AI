"""Random split stratified by ward and class, and spatially blocked folds (Sections 5.2, 5.12)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..data.stack import SiteData


@dataclass
class Partition:
    name: str
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def stratified_share(indices, strata, share, rng):
    """Split indices so that each stratum gives `share` of its members to the second part."""
    order = rng.permutation(len(indices))
    indices, strata = indices[order], strata[order]
    order = np.argsort(strata, kind="stable")
    indices, strata = indices[order], strata[order]
    _, start, counts = np.unique(strata, return_index=True, return_counts=True)
    target = counts * share
    take = np.floor(target + rng.random(len(counts))).astype(int)      # unbiased rounding for small strata
    rank = np.arange(len(indices)) - np.repeat(start, counts)
    selected = rank < np.repeat(take, counts)
    return np.sort(indices[~selected]), np.sort(indices[selected])


def _strata(site: SiteData, indices):
    return site.zones[indices] * len(site.class_names) + site.labels[indices]


def random_partition(site: SiteData, cfg, seed: int) -> Partition:
    rng = np.random.default_rng(seed)
    everything = np.arange(len(site.labels))
    train, test = stratified_share(everything, _strata(site, everything), cfg.split.test_share, rng)
    train, validation = stratified_share(train, _strata(site, train), cfg.split.validation_share, rng)
    return Partition("random", train, validation, test)


def assign_folds(site: SiteData, folds: int, positive: int) -> np.ndarray:
    """Give each ward to one fold so that positive pixels and area are spread evenly."""
    zones = len(site.zone_names)
    positives = np.bincount(site.zones[site.labels == positive], minlength=zones)
    if (positives > 0).sum() < folds:
        raise ValueError(f"Only {(positives > 0).sum()} wards hold the positive class; {folds} folds need one each")
    pixels = site.zone_pixels
    load = np.column_stack([positives / positives.sum(), pixels / pixels.sum()])
    fold_load, assignment = np.zeros((folds, 2)), np.empty(zones, dtype=int)
    for rank, zone in enumerate(np.argsort(-positives, kind="stable")):
        # The first wards, which hold most positives, open the folds.
        fold = rank if rank < folds else int(np.argmin((fold_load + load[zone]).max(axis=1)))
        assignment[zone] = fold
        fold_load[fold] += load[zone]
    return assignment


def blocked_partitions(site: SiteData, cfg, seed: int) -> list[Partition]:
    """Hold out complete wards and remove a buffer around them from the training part."""
    settings = cfg.blocked_validation
    positive = site.class_names.index(cfg.labels.positive_class)
    fold_of_pixel = assign_folds(site, settings.folds, positive)[site.zones]
    partitions = []
    for fold in range(settings.folds):
        held_out = fold_of_pixel == fold
        away = np.ones(site.grid.shape, dtype=bool)
        away[site.rows[held_out], site.cols[held_out]] = False
        distance = ndimage.distance_transform_edt(away, sampling=site.grid.resolution)[site.rows, site.cols]
        train = np.flatnonzero(~held_out & (distance > settings.buffer_m))
        if not (site.labels[train] == positive).any():
            raise ValueError(f"Fold {fold} has no training pixel of the positive class")
        rng = np.random.default_rng([seed, fold])
        train, validation = stratified_share(train, _strata(site, train), cfg.split.validation_share, rng)
        partitions.append(Partition(f"fold{fold}", train, validation, np.flatnonzero(held_out)))
    return partitions
