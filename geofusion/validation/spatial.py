"""Spatial fidelity: sFID, Variogram Fidelity and Moran's I Preservation (Table 3)."""

from __future__ import annotations

import numpy as np
from scipy import linalg, optimize, signal

from .classification import balance_weights


def _moments(features, labels):
    """Mean and covariance with every class carrying the same weight."""
    weights = balance_weights(labels)
    features = np.asarray(features, dtype="float64")
    return np.average(features, axis=0, weights=weights), np.atleast_2d(np.cov(features.T, aweights=weights))


def frechet_distance(real, real_labels, other, other_labels):
    """Frechet distance between two feature sets in the PCA space.

    Classes are weighted equally on both sides. Synthetic data is class-balanced
    by design while real pixels are not, and that intended difference should not
    count as a loss of fidelity.
    """
    mean_a, cov_a = _moments(real, real_labels)
    mean_b, cov_b = _moments(other, other_labels)
    root = linalg.sqrtm(cov_a @ cov_b)
    distance = np.sum((mean_a - mean_b) ** 2) + np.trace(cov_a + cov_b - 2 * np.real(root))
    return float(max(distance, 0.0))


def semivariogram(image, resolution, max_lag, bin_width):
    """Isotropic empirical semivariogram of a map with missing cells, from all pixel pairs.

    Pair sums are computed for every lag at once with Fourier convolutions.
    """
    valid = np.isfinite(image).astype("float64")
    values = np.where(valid > 0, image, 0.0)

    def correlate(a, b):
        return signal.fftconvolve(a, b[::-1, ::-1], mode="full")

    pairs = correlate(valid, valid)
    squares = correlate(values ** 2, valid) + correlate(valid, values ** 2) - 2 * correlate(values, values)
    rows, cols = image.shape
    lag = np.hypot(*np.ogrid[-(rows - 1):rows, -(cols - 1):cols]) * resolution
    bins = np.floor((lag - resolution / 2) / bin_width).astype(int)
    used = (lag > 0) & (lag <= max_lag)
    count = int(np.ceil(max_lag / bin_width))
    bins = np.clip(bins[used], 0, count - 1)
    pairs, squares, lag = np.round(pairs[used]), np.clip(squares[used], 0, None), lag[used]
    total = np.bincount(bins, pairs, count)
    filled = total > 0
    distance = np.bincount(bins, pairs * lag, count)[filled] / total[filled]
    return distance, np.bincount(bins, squares, count)[filled] / (2 * total[filled])


def variogram_fidelity(reference, other):
    """One minus the relative area between two semivariograms on the same lags."""
    return float(max(0.0, 1.0 - np.abs(reference - other).sum() / reference.sum()))


def variogram_range(distance, gamma):
    """Range of a spherical model fitted to a semivariogram, in the units of the distance."""
    def spherical(h, nugget, sill, reach):
        scaled = np.minimum(h / reach, 1.0)
        return nugget + sill * (1.5 * scaled - 0.5 * scaled ** 3)

    start = [gamma[0], max(gamma.max() - gamma[0], np.finfo(float).eps), distance.mean()]
    upper = [gamma.max(), 2 * gamma.max(), distance.max()]
    fitted, _ = optimize.curve_fit(spherical, distance, gamma, p0=start,
                                   bounds=([0, 0, distance.min()], upper))
    return float(fitted[2])


def morans_i(image):
    """Global Moran's I of a map with queen contiguity (Moran 1950)."""
    valid = np.isfinite(image)
    centred = np.where(valid, image - image[valid].mean(), 0.0)
    kernel = np.ones((3, 3))
    kernel[1, 1] = 0.0
    lagged = signal.convolve2d(centred, kernel, mode="same")
    links = signal.convolve2d(valid.astype("float64"), kernel, mode="same")[valid].sum()
    return float(valid.sum() / links * (centred * lagged).sum() / (centred ** 2).sum())


def map_fidelity(reference_map, predicted_map, resolution, cfg) -> dict:
    """Autocorrelation and clustering of a predicted risk map against the observed risk map."""
    lag, gamma = semivariogram(reference_map, resolution, cfg.variogram_max_lag_m, cfg.variogram_bin_m)
    _, other = semivariogram(predicted_map, resolution, cfg.variogram_max_lag_m, cfg.variogram_bin_m)
    observed, predicted = morans_i(reference_map), morans_i(predicted_map)
    return {
        "variogram_fidelity": variogram_fidelity(gamma, other),
        "moran_preservation": float(max(0.0, 1.0 - abs(predicted - observed) / abs(observed))),
        "moran_reference": observed, "moran_predicted": predicted,
        "variogram_lag": lag.tolist(), "variogram_reference": gamma.tolist(), "variogram_predicted": other.tolist(),
    }
