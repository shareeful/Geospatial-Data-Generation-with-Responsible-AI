"""Random Forest classifier (Table 5) and classification metrics (Table 3)."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from . import fairness

log = logging.getLogger(__name__)


class Forest:
    """Random Forest with the settings of Table 5, on the GPU with cuML when it can be used.

    cuML has no class or sample weights. It is therefore used only when the
    training classes are balanced and no instance weights are given, in which
    case `class_weight=balanced` has no effect.
    """

    def __init__(self, cfg, classes: int, seed: int):
        self.settings, self.run, self.classes, self.seed = cfg.classifier, cfg.run, classes, seed

    def _use_cuml(self, labels, weights):
        choice = self.run.forest_backend
        if choice == "sklearn":
            return False
        try:
            import cuml  # noqa: F401
        except ImportError:
            if choice == "cuml":
                raise
            return False
        counts = np.bincount(labels, minlength=self.classes)
        balanced = weights is None and counts.max() - counts.min() <= 1
        if not balanced:
            log.info("Weighted training set: using scikit-learn instead of cuML")
        return balanced

    def fit(self, features, labels, weights=None):
        features, labels = np.asarray(features, dtype="float32"), np.asarray(labels)
        settings = self.settings
        if self._use_cuml(labels, weights):
            from cuml.ensemble import RandomForestClassifier as CuForest
            self.model = CuForest(n_estimators=settings.n_estimators, max_depth=settings.max_depth,
                                  random_state=self.seed)
            self.model.fit(features, labels.astype("int32"))
            self.known = np.unique(labels)
            return self
        self.model = RandomForestClassifier(n_estimators=settings.n_estimators, max_depth=settings.max_depth,
                                            class_weight=settings.class_weight, n_jobs=self.run.jobs,
                                            random_state=self.seed)
        self.model.fit(features, labels, sample_weight=weights)
        self.known = self.model.classes_
        return self

    def probabilities(self, features):
        table = np.zeros((len(features), self.classes), dtype="float32")
        table[:, self.known] = _to_numpy(self.model.predict_proba(np.asarray(features, dtype="float32")))
        return table

    def predict(self, features):
        return self.probabilities(features).argmax(axis=1)


def _to_numpy(table):
    """Host copy of a result that may be a NumPy, CuPy or data-frame object."""
    for method in ("to_numpy", "get"):
        if hasattr(table, method):
            return getattr(table, method)()
    return np.asarray(table)


def balance_weights(labels):
    """Class weights that give every class the same total weight."""
    present = np.unique(labels)
    lookup = np.zeros(present.max() + 1)
    lookup[present] = compute_class_weight("balanced", classes=present, y=labels)
    return lookup[labels]


def cohen_kappa(matrix):
    """Equation 10."""
    total = matrix.sum()
    observed = np.trace(matrix) / total
    expected = (matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / total ** 2
    return float((observed - expected) / (1 - expected))


def evaluate(truth, predicted, zones, site_zones, class_names, cfg) -> dict:
    """Classification and zone-level fairness metrics on one set of predictions."""
    labels = np.arange(len(class_names))
    matrix = confusion_matrix(truth, predicted, labels=labels)
    correct = np.diag(matrix).astype(float)
    precision = np.divide(correct, matrix.sum(axis=0), out=np.zeros(len(labels)), where=matrix.sum(axis=0) > 0)
    recall = np.divide(correct, matrix.sum(axis=1), out=np.zeros(len(labels)), where=matrix.sum(axis=1) > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros(len(labels)), where=total > 0)

    positive = class_names.index(cfg.labels.positive_class)
    zone_f1 = fairness.zone_macro_f1(truth, predicted, zones, site_zones)
    zone_tpr = fairness.zone_true_positive_rate(truth, predicted, zones, site_zones, positive,
                                                cfg.fairness.min_positives_per_zone)
    return {
        "overall_accuracy": float(correct.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()), "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "kappa": cohen_kappa(matrix),
        "seod": fairness.spatial_equal_opportunity(zone_tpr),
        "zpr": fairness.zonal_parity_ratio(zone_f1, cfg.fairness.tau_zpr),
        "positive_f1": float(f1[positive]),
        "class_pixels": matrix.sum(axis=1).tolist(), "class_precision": precision.tolist(),
        "class_recall": recall.tolist(), "class_f1": f1.tolist(),
        "zone_f1": zone_f1.tolist(), "zone_tpr": zone_tpr.tolist(),
    }
