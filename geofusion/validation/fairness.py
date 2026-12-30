"""Spatial fairness metrics: GGI (Eq 2), ZPR (Eq 3) and sEOD (Eq 9)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def coverage_ratio(record_zones, zone_pixels):
    """Valid records drawn from each ward divided by the number of pixels of the ward."""
    return np.bincount(record_zones, minlength=len(zone_pixels)) / zone_pixels


def geographic_gini(coverage):
    """Equation 2."""
    c = np.asarray(coverage, dtype="float64")
    return float(np.abs(c[:, None] - c[None, :]).sum() / (2 * len(c) ** 2 * c.mean()))


def zone_macro_f1(truth, predicted, zones, n_zones):
    """Macro F1 inside each ward, over the classes that occur in it. NaN for wards with no pixel."""
    scores = np.full(n_zones, np.nan)
    for zone in range(n_zones):
        inside = zones == zone
        if inside.any():
            present = np.unique(truth[inside])
            scores[zone] = f1_score(truth[inside], predicted[inside], labels=present, average="macro",
                                    zero_division=0)
    return scores


def zonal_parity_ratio(zone_scores, tolerance):
    """Equation 3."""
    scores = zone_scores[np.isfinite(zone_scores)]
    return float((np.abs(scores - scores.mean()) <= tolerance).mean())


def zone_true_positive_rate(truth, predicted, zones, n_zones, positive, minimum):
    """True positive rate of the positive class in each ward. NaN where it cannot be estimated."""
    is_positive = truth == positive
    total = np.bincount(zones[is_positive], minlength=n_zones)
    found = np.bincount(zones[is_positive & (predicted == positive)], minlength=n_zones)
    return np.where(total >= minimum, found / np.maximum(total, 1), np.nan)


def spatial_equal_opportunity(zone_rates):
    """Equation 9."""
    rates = zone_rates[np.isfinite(zone_rates)]
    return float(rates.max() - rates.min()) if len(rates) else float("nan")
