"""Task 1.1: standardisation and PCA compression of the fused layers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class Fusion:
    """Scaler and PCA basis fitted on training pixels only."""

    layers: list[dict]
    columns: np.ndarray           # columns of the site table used by this basis
    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray        # components x layers, orthonormal rows
    explained: np.ndarray         # explained variance ratio of the retained components

    @classmethod
    def fit(cls, site, train, columns, variance: float) -> Fusion:
        table = site.features[train][:, columns].astype("float64")
        scaler = StandardScaler().fit(table)
        pca = PCA(svd_solver="full").fit(scaler.transform(table))
        keep = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), variance) + 1)
        keep = min(keep, len(columns))
        return cls([site.layers[i] for i in columns], columns, scaler.mean_, scaler.scale_,
                   pca.components_[:keep], pca.explained_variance_ratio_[:keep])

    @property
    def n_components(self):
        return len(self.components)

    @property
    def groups(self):
        return np.array([layer["group"] for layer in self.layers])

    @property
    def sources(self):
        return np.array([layer["source"] for layer in self.layers])

    @property
    def digest(self):
        """Hash that links every synthetic sample to this loading matrix."""
        digest = hashlib.sha256()
        for array in (self.mean, self.scale, self.components):
            digest.update(np.ascontiguousarray(array, dtype="float64").tobytes())
        digest.update("|".join(layer["name"] for layer in self.layers).encode())
        return digest.hexdigest()

    def standardise(self, features):
        return (features[:, self.columns] - self.mean) / self.scale

    def transform(self, features, only_sources=None):
        """Component scores. With `only_sources`, other layers are held at their training mean."""
        table = self.standardise(features)
        if only_sources is not None:
            table[:, ~np.isin(self.sources, only_sources)] = 0.0
        return (table @ self.components.T).astype("float32")

    def reconstruct(self, scores):
        """Standardised layers implied by component scores."""
        return np.asarray(scores) @ self.components
