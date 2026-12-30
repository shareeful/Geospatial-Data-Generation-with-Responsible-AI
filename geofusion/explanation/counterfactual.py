"""Counterfactual Spatial Distance (Eq 15) and SuDS site selection (Fig 9)."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _to_boundary(classify, start, end, target, steps):
    """Move `end` along the segment towards `start` while the prediction stays on the target class."""
    low, high = np.zeros(len(start)), np.ones(len(start))
    for _ in range(steps):
        middle = (low + high) / 2
        reached = classify(start + middle[:, None] * (end - start)) == target
        high, low = np.where(reached, middle, high), np.where(reached, low, middle)
    return start + high[:, None] * (end - start)


def _drop_changes(classify, start, point, target):
    """Undo the change of one component at a time, smallest first, when the target class is kept."""
    point = point.copy()
    order = np.argsort(np.abs(point - start), axis=1)
    rows = np.arange(len(point))
    for column in order.T:
        trial = point.copy()
        trial[rows, column] = start[rows, column]
        kept = classify(trial) == target
        point[kept] = trial[kept]
    return point


def counterfactual_distance(classify, features, target, pool, cfg):
    """Smallest found change of each row of `features` that makes the classifier predict `target`.

    A Random Forest has no gradient, so the search starts from the nearest real
    pixels that already receive the target class, moves each to the decision
    boundary by bisection and then removes the changes that are not needed. The
    result is an upper bound on the minimum in Equation 15.
    """
    candidates = pool[classify(pool) == target]
    if len(candidates) == 0:
        return np.full(len(features), np.nan)
    size = min(cfg.candidates, len(candidates))
    nearest = NearestNeighbors(n_neighbors=size).fit(candidates).kneighbors(features, return_distance=False)
    best = np.full(len(features), np.inf)
    for column in range(size):
        point = _to_boundary(classify, features, candidates[nearest[:, column]], target, cfg.bisection_steps)
        point = _drop_changes(classify, features, point, target)
        best = np.minimum(best, np.linalg.norm(point - features, axis=1))
    return best


def adjacent_class_distance(classify, features, pool, cfg, class_names):
    """CSD of every spatial unit.

    Units of the class `from_class` are moved to `to_class`, as in Figure 9. Every
    other unit is moved to the closer of its adjacent classes. The first output is
    the distance, the second the predicted class.
    """
    predicted = classify(features)
    distance = np.full(len(features), np.inf)
    source, goal = class_names.index(cfg.from_class), class_names.index(cfg.to_class)
    for current in range(len(class_names)):
        rows = np.flatnonzero(predicted == current)
        if len(rows) == 0:
            continue
        targets = [goal] if current == source else [c for c in (current - 1, current + 1) if 0 <= c < len(class_names)]
        for target in targets:
            found = counterfactual_distance(classify, features[rows], target, pool, cfg)
            distance[rows] = np.fmin(distance[rows], found)
    return np.where(np.isfinite(distance), distance, np.nan), predicted


def select_sites(centres, distance, eligible, count, spacing):
    """Most sensitive units, at least `spacing` metres apart."""
    chosen = []
    for unit in np.argsort(np.where(eligible & np.isfinite(distance), distance, np.inf), kind="stable"):
        if not eligible[unit] or not np.isfinite(distance[unit]) or len(chosen) == count:
            break
        if all(np.linalg.norm(centres[unit] - centres[other]) >= spacing for other in chosen):
            chosen.append(int(unit))
    return chosen
