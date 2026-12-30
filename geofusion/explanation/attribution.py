"""Geographically Weighted Feature Attribution (Eq 14) and Attribution Divergence (Eq 16)."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def gaussian_weights(distance, bandwidth):
    return np.exp(-((distance / bandwidth) ** 2))


def local_coefficients(predict, fusion, coordinates, scores, anchors, cfg):
    """Importance coefficients beta_if at each anchor location.

    A ridge regression of the class probabilities on the component scores is
    fitted to the pixels around each anchor, weighted by a Gaussian kernel whose
    bandwidth is the distance to the farthest of a fixed number of neighbours.
    The PCA is linear, so the loading matrix converts the coefficients to the
    original layers exactly.
    """
    tree = cKDTree(coordinates)
    size = min(cfg.local_neighbours, len(coordinates))
    distance, nearest = tree.query(coordinates[anchors], k=size)
    used, inverse = np.unique(nearest, return_inverse=True)
    response = np.asarray(predict(scores[used]), dtype="float64")
    table = scores[used].astype("float64")
    inverse = inverse.reshape(nearest.shape)

    beta = np.empty((len(anchors), len(fusion.layers)))
    identity = cfg.ridge * np.eye(scores.shape[1])
    for i in range(len(anchors)):
        rows = inverse[i]
        weight = gaussian_weights(distance[i], max(distance[i, -1], np.finfo(float).eps))
        weight = weight / weight.sum()
        x = table[rows] - weight @ table[rows]
        y = response[rows] - weight @ response[rows]
        gram = (x * weight[:, None]).T @ x * size
        slope = np.linalg.solve(gram + identity, (x * weight[:, None]).T @ y * size)
        beta[i] = np.abs(fusion.components.T @ slope).mean(axis=1)
    return beta


def geographically_weighted_attribution(targets, anchor_coordinates, beta, neighbours):
    """Equation 14, with an adaptive bandwidth h at each target location."""
    size = min(neighbours, len(anchor_coordinates))
    distance, nearest = cKDTree(anchor_coordinates).query(targets, k=size)
    distance, nearest = distance.reshape(len(targets), size), nearest.reshape(len(targets), size)
    bandwidth = np.maximum(distance[:, -1:], np.finfo(float).eps)
    weight = gaussian_weights(distance, bandwidth)
    return np.einsum("ij,ijf->if", weight, beta[nearest]) / weight.sum(axis=1, keepdims=True)


def attribution_distribution(attribution, smoothing):
    """Normalised attribution of each location, bounded away from zero."""
    raised = attribution + smoothing * np.maximum(attribution.sum(axis=1, keepdims=True), smoothing)
    return raised / raised.sum(axis=1, keepdims=True)


def attribution_divergence(real, synthetic, smoothing):
    """Kullback-Leibler divergence at each location. Its mean is AD in Equation 16."""
    p, q = attribution_distribution(real, smoothing), attribution_distribution(synthetic, smoothing)
    return (p * np.log(p / q)).sum(axis=1)


def explain_classifier(predict, fusion, site, scores, train, units, cfg, seed):
    """GWFA of a classifier at every spatial unit, on layers (units x layers)."""
    rng = np.random.default_rng(seed)
    coordinates = site.coordinates[train]
    anchors = rng.choice(len(train), min(cfg.anchors, len(train)), replace=False)
    beta = local_coefficients(predict, fusion, coordinates, scores[train], anchors, cfg)
    return geographically_weighted_attribution(units.centres, coordinates[anchors], beta, cfg.map_neighbours)
