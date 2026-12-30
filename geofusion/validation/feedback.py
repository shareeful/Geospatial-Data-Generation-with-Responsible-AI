"""Task 3.5: feedback loop from validation back to data preparation (Equations 12 and 13)."""

from __future__ import annotations

import math

import numpy as np


def step_size(iteration: int, cfg) -> float:
    """Cosine-annealed step eta(k), for k counted from 1."""
    progress = min(1.0, (iteration - 1) / max(1, cfg.max_iterations - 1))
    return cfg.step_min + 0.5 * (cfg.step_max - cfg.step_min) * (1 + math.cos(math.pi * progress))


def tracked_metrics(metrics: dict, sfid: float) -> dict:
    """Values followed by the loop. sFID is mapped to (0, 1] so that all share one scale."""
    return {"macro_f1": metrics["macro_f1"], "seod": metrics["seod"], "zpr": metrics["zpr"],
            "sfid": sfid, "sfid_score": 1.0 / (1.0 + sfid)}


def largest_change(current: dict, previous: dict | None, names) -> float:
    """Infinity norm of Equation 13: the largest absolute change of the tracked metrics."""
    if previous is None:
        return float("inf")
    return float(max(abs(current[name] - previous[name]) for name in names))


def _deviation(values):
    """Deviation from the mean ward, zero where a ward has no value."""
    values = np.asarray(values, dtype="float64")
    known = np.isfinite(values)
    if not known.any():
        return np.zeros(len(values))
    return np.where(known, values - values[known].mean(), 0.0)


def zone_signal(metrics: dict, zone_fidelity, budget_left: float) -> np.ndarray:
    """Joint feedback signal Delta(k), one entry per ward.

    Each part is the ward-level term of one tracked metric: the true positive
    rate (sEOD), the macro F1 (ZPR and utility) and the closeness of synthetic to
    real features (spatial fidelity). They have equal weight, so no dimension is
    favoured. A ward that does worse than the average ward gets a negative entry.
    The signal shrinks with the privacy budget, because corrections made when
    little budget is left cannot be learned any more.
    """
    parts = [_deviation(metrics["zone_tpr"]), _deviation(metrics["zone_f1"]), _deviation(zone_fidelity)]
    return budget_left * np.mean(parts, axis=0)


def update_parameters(parameters, step, signal):
    """Equation 12. Wards with a negative signal are sampled more in the next iteration."""
    return parameters - step * signal
