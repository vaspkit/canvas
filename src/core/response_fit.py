"""Scaled multivariate Taylor fits shared by opt-in response analyses."""

import numpy as np


def finite_array(values, ndim):
    """Reject nonfinite, ragged or empty experimental/simulation grids."""
    data = np.asarray(values, dtype=float)
    if data.ndim != ndim or not data.size or not np.isfinite(data).all():
        raise ValueError(f"Expected a finite, non-empty {ndim}-dimensional array")
    return data


def temperature_grid(values):
    """Validate ordered absolute temperatures for three-point derivatives."""
    t = finite_array(values, 1)
    if t.size < 3 or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Supply at least three increasing temperatures in K")
    return t


def quadratic(points, observations):
    """Fit y = a + g.x + x.H.x/2, with sample index last in y.

    Scale each coordinate before forming products. Each off-diagonal
    coefficient occurs twice in x.H.x and is therefore fitted just once.
    Return derivatives in the original units and unweighted RMS residuals.
    """
    x = finite_array(points, 2)
    y = np.asarray(observations, float)
    n, d = x.shape
    if y.shape[-1:] != (n,) or not np.isfinite(y).all():
        raise ValueError("One finite observation per coordinate is required")
    scale = np.max(np.abs(x), axis=0)
    if not scale.all():
        raise ValueError("Unsampled coordinate")
    z = x / scale
    i, j = np.triu_indices(d)
    products = z[:, i] * z[:, j] / (1 + (i == j))
    design = np.column_stack((np.ones(n), z, products))
    samples = y.reshape(-1, n)
    origin = samples[:, :1]
    fit, _, rank, singular = np.linalg.lstsq(design, (samples - origin).T, rcond=None)
    if rank != design.shape[1] or singular[-1] < 1e-10 * singular[0]:
        raise ValueError("Insufficient independent quadratic probes")
    residual = (samples - origin) - (design @ fit).T
    coefficients = fit.T.reshape(y.shape[:-1] + (-1,))
    h = np.empty(y.shape[:-1] + (d, d))
    h[..., i, j] = h[..., j, i] = coefficients[..., 1+d:] / (scale[i]*scale[j])
    rms = np.sqrt(np.mean(residual**2, axis=1)).reshape(y.shape[:-1])
    return coefficients[..., 1:d+1] / scale, h, rms
