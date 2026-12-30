"""Tasks 2.5 and 3.3: checks on the generator while it trains."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors

from ..validation.transparency import modality_shares


class Geolocator:
    """Attributes synthetic samples to wards and k-anonymous cells, for evaluation only.

    The generator produces feature vectors and no coordinates (Table 1). A sample
    is placed in the cell of the nearest training record of its own class. These
    positions use the real records, so they are never written to the synthetic
    dataset.
    """

    def __init__(self, matrix):
        self.matrix, self.search = matrix, {}
        for cls in np.unique(matrix.labels):
            rows = np.flatnonzero(matrix.labels == cls)
            rows = rows[np.unique(matrix.index[rows], return_index=True)[1]]
            self.search[cls] = rows, NearestNeighbors(n_neighbors=1).fit(matrix.features[rows])

    def locate(self, features, labels):
        nearest = np.empty(len(labels), dtype=int)
        for cls, (rows, search) in self.search.items():
            chosen = labels == cls
            if chosen.any():
                nearest[chosen] = rows[search.kneighbors(features[chosen], return_distance=False)[:, 0]]
        return self.matrix.zones[nearest], self.matrix.cells[nearest]


def integrated_gradients(model, features, labels, steps):
    """Attribution of the discriminator score to each component, from the training mean."""
    total = torch.zeros_like(features)
    for alpha in (torch.arange(steps, device=features.device) + 0.5) / steps:
        total += model.discriminator_gradient(alpha * features, labels)
    return features * total / steps


def spatial_attribution_consistency(attribution, cells, neighbours):
    """Mean cosine similarity between a sample's attribution and that of its spatial neighbours."""
    unit = attribution / np.maximum(np.linalg.norm(attribution, axis=1, keepdims=True), np.finfo(float).tiny)
    _, nearest = cKDTree(cells).query(cells, k=min(neighbours + 1, len(cells)))
    own = np.arange(len(cells))[:, None]
    similarity = np.einsum("ij,ikj->ik", unit, unit[nearest])
    others = nearest != own
    return float(similarity[others].mean())


class TrainingMonitor:
    """Tracks attribution, spatial consistency and modality use of generated batches."""

    def __init__(self, cfg, fusion, matrix):
        self.cfg, self.fusion = cfg, fusion
        self.every = cfg.every_epochs
        self.locator = Geolocator(matrix)
        self.reference = modality_shares(matrix.features, fusion)
        self.previous = None

    def check(self, model) -> dict:
        labels = np.arange(self.cfg.batch) % model.classes
        generated = model.sample(labels)
        attribution = integrated_gradients(
            model, torch.as_tensor(generated, device=model.device), torch.as_tensor(labels, device=model.device),
            self.cfg.integrated_gradient_steps).cpu().numpy()
        mass = np.abs(attribution).mean(axis=0)
        ordered = np.sort(mass / mass.sum())[::-1]
        active = int(np.searchsorted(np.cumsum(ordered), self.cfg.mass_share) + 1)
        _, cells = self.locator.locate(generated, labels)
        consistency = spatial_attribution_consistency(attribution, cells, self.cfg.sac_neighbours)
        shares = modality_shares(generated, self.fusion)
        ratio = {group: shares[group] / share for group, share in self.reference.items() if share > 0}

        sudden_drop = self.previous is not None and self.previous - consistency > self.cfg.sac_drop
        concentrated = active < min(self.cfg.min_components, len(mass))
        self.previous = consistency
        return {"sac": consistency, "active_components": active, "lowest_modality_share": min(ratio.values()),
                "missing_modality": min(ratio.values()) < self.cfg.min_modality_share,
                "collapse": bool(sudden_drop or concentrated)}
