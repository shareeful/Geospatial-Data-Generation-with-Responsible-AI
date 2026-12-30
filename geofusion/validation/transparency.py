"""Transparency metrics: Modality Contribution Traceability and Provenance Completeness."""

from __future__ import annotations

import numpy as np


def group_loadings(fusion, group_order) -> np.ndarray:
    """Absolute loading of each modality group (rows) on each component (columns), as in Fig 6a."""
    present = fusion.groups
    return np.array([np.sqrt((fusion.components[:, present == group] ** 2).sum(axis=1)) for group in group_order])


def modality_contribution_traceability(fusion) -> np.ndarray:
    """Share of each component's squared loadings that comes from its dominant modality group."""
    squared = fusion.components ** 2
    totals = np.array([squared[:, fusion.groups == group].sum(axis=1) for group in np.unique(fusion.groups)])
    return totals.max(axis=0) / squared.sum(axis=1)


def modality_shares(scores, fusion) -> dict[str, float]:
    """Share of the variance of a batch, mapped back to the input layers, held by each modality group."""
    variance = fusion.reconstruct(scores).var(axis=0)
    total = variance.sum()
    return {str(group): float(variance[fusion.groups == group].sum() / total) for group in np.unique(fusion.groups)}
